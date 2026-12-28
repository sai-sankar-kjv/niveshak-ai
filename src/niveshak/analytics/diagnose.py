# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Actual-portfolio diagnostics: P&L, Brinson attribution, Ledoit-Wolf correlation, risk parity, drawdowns & stress."""

from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from niveshak.analytics import tax
from niveshak.config import get_settings
from niveshak.data.providers.yahoo import NIFTY500, SECTOR_INDEX
from niveshak.models import InvestmentMemo
from niveshak.reports.render import load_memo

# Named historical Indian equity stress windows (peak-to-trough calendar bounds).
# Windows are reported ONLY for holdings whose price history genuinely covers the full start..end span.
INDIA_STRESS_WINDOWS: list[tuple[str, date, date]] = [
    ("2020 COVID Crash", date(2020, 2, 19), date(2020, 3, 24)),
    ("2022 H1 Rate-Hike Selloff", date(2022, 1, 17), date(2022, 6, 17)),
    ("2024-25 Midcap Correction", date(2024, 9, 26), date(2025, 3, 4)),
]


class HoldingDiag(BaseModel):
    symbol: str
    industry: str
    qty: int
    avg_cost: float
    price: float
    cost_value: float
    market_value: float
    weight_pct: float
    pnl_rs: float
    pnl_pct: float
    held_days: int
    ltcg_status: str
    stop_price: float | None = None
    stop_gap_pct: float | None = None
    beta: float | None = None
    ann_vol_pct: float | None = None
    risk_contrib_pct: float | None = None
    risk_parity_weight_pct: float | None = None


class CorrPair(BaseModel):
    a: str
    b: str
    corr: float
    same_sector: bool


class BrinsonSectorRow(BaseModel):
    sector: str
    port_weight_pct: float
    bench_weight_pct: float
    port_ret_pct: float
    bench_ret_pct: float
    allocation_pp: float
    selection_pp: float
    interaction_pp: float
    total_pp: float


class BrinsonSummary(BaseModel):
    window_days: int
    port_return_pct: float
    bench_return_pct: float
    active_return_pp: float
    allocation_pp: float
    selection_pp: float
    interaction_pp: float
    benchmark_weight_note: str = "Nifty 500 constituent-count sector proxy + NSE sectoral indices"


class DrawdownStats(BaseModel):
    window_days: int
    max_drawdown_pct: float
    current_drawdown_pct: float
    peak_date: date | None = None
    trough_date: date | None = None
    recovery_date: date | None = None
    longest_underwater_days: int = 0
    drawdowns_gt_10pct: int = 0
    ann_return_pct: float | None = None
    ann_vol_pct: float | None = None
    sharpe: float | None = None
    sortino: float | None = None


class StressScenario(BaseModel):
    name: str
    start_date: date
    end_date: date
    portfolio_ret_pct: float
    bench_ret_pct: float | None = None
    est_rupee_impact: float
    covered_holdings: int
    total_holdings: int
    covered_weight_pct: float


class PortfolioDiagnosis(BaseModel):
    as_of: date
    capital: float
    total_cost: float
    total_value: float
    cash: float
    invested_pct: float
    unrealised_pnl_rs: float
    unrealised_pnl_pct: float
    holdings: list[HoldingDiag] = Field(default_factory=list)
    sector_weights: dict[str, float] = Field(default_factory=dict)
    portfolio_vol_pct: float | None = None
    portfolio_beta: float | None = None
    diversification_ratio: float | None = None
    effective_n_weights: float | None = None
    effective_n_eigen: float | None = None
    shrinkage_alpha: float | None = None
    high_corr_pairs: list[CorrPair] = Field(default_factory=list)
    corr_matrix: dict[str, dict[str, float]] = Field(default_factory=dict)
    brinson_sectors: list[BrinsonSectorRow] = Field(default_factory=list)
    brinson_summary: BrinsonSummary | None = None
    drawdown: DrawdownStats | None = None
    stress_scenarios: list[StressScenario] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def ledoit_wolf_cov(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) linear shrinkage covariance toward equal-variance / constant-covariance target."""
    arr = np.asarray(returns, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    t, n = arr.shape
    if n == 0:
        return np.zeros((0, 0)), 0.0
    if t < 3:
        return np.eye(n) * 1e-4, 1.0
    if n == 1:
        v = float(np.var(arr[:, 0], ddof=1))
        return np.array([[max(v, 1e-8)]]), 0.0

    x = arr - arr.mean(axis=0, keepdims=True)
    s = (x.T @ x) / max(t - 1, 1)
    mean_var = float(np.trace(s)) / n
    off_sum = float(np.sum(s) - np.trace(s))
    avg_cov = off_sum / (n * (n - 1))
    target = np.full((n, n), avg_cov, dtype=float)
    np.fill_diagonal(target, mean_var)

    # Estimate optimal shrinkage intensity alpha in [0, 1]
    x2 = x ** 2
    s_mle = (x.T @ x) / t
    s2 = (x2.T @ x2) / t - s_mle ** 2
    delta = float(np.sum(s2)) / t
    gamma = float(np.sum((s_mle - target) ** 2))
    alpha = max(0.0, min(1.0, delta / gamma)) if gamma > 1e-12 else 1.0
    shrunk = alpha * target + (1.0 - alpha) * s
    # Symmetrize & enforce tiny positive floor on diagonal for numerical stability
    shrunk = 0.5 * (shrunk + shrunk.T)
    diag = np.diag(shrunk).copy()
    np.fill_diagonal(shrunk, np.maximum(diag, 1e-8))
    return shrunk, round(alpha, 3)


def cov_to_corr(cov: np.ndarray) -> np.ndarray:
    if cov.size == 0:
        return cov
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = cov / np.outer(sd, sd)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def risk_parity_weights(cov: np.ndarray, max_weight: float = 1.0, max_iter: int = 200) -> np.ndarray:
    """Pure-numpy Equal Risk Contribution (risk-parity) weights via multiplicative fixed-point iteration."""
    n = cov.shape[0]
    if n == 0:
        return np.array([])
    if n == 1:
        return np.array([1.0])
    inv_vol = 1.0 / np.sqrt(np.maximum(np.diag(cov), 1e-10))
    w = inv_vol / inv_vol.sum()
    target = 1.0 / n
    for _ in range(max_iter):
        port_var = float(w @ cov @ w)
        if port_var <= 1e-14:
            break
        mrc = cov @ w
        rc = (w * mrc) / port_var
        if np.max(np.abs(rc - target)) < 1e-6:
            break
        ratio = np.where(rc > 1e-12, target / rc, 1.0)
        w = w * np.sqrt(np.clip(ratio, 0.25, 4.0))
        if max_weight < 1.0:
            w = np.minimum(w, max_weight)
        w = w / w.sum()
    return w


def brinson_fachler(
    portfolio: list[dict], benchmark: list[dict], window_days: int
) -> tuple[list[BrinsonSectorRow], BrinsonSummary]:
    """Exact single-period Brinson-Fachler attribution: allocation + selection + interaction == Rp - Rb."""
    p_tot = sum(float(d["weight"]) for d in portfolio) or 1.0
    b_tot = sum(float(d["weight"]) for d in benchmark) or 1.0
    p_map = {d["sector"]: (float(d["weight"]) / p_tot, float(d["return"])) for d in portfolio}
    b_map = {d["sector"]: (float(d["weight"]) / b_tot, float(d["return"])) for d in benchmark}

    rb_total = sum(w * r for w, r in b_map.values())
    rp_total = sum(w * r for w, r in p_map.values())
    all_sectors = sorted(set(p_map) | set(b_map))

    rows: list[BrinsonSectorRow] = []
    tot_alloc = tot_sel = tot_inter = 0.0
    for sec in all_sectors:
        wp, rp = p_map.get(sec, (0.0, 0.0))
        wb, rb = b_map.get(sec, (0.0, rb_total))
        alloc = (wp - wb) * (rb - rb_total)
        sel = wb * (rp - rb) if wp > 0 else 0.0
        inter = (wp - wb) * (rp - rb) if wp > 0 else 0.0
        tot = alloc + sel + inter
        tot_alloc += alloc
        tot_sel += sel
        tot_inter += inter
        if wp > 0 or abs(tot) > 1e-4:
            rows.append(BrinsonSectorRow(
                sector=sec,
                port_weight_pct=round(wp * 100, 1),
                bench_weight_pct=round(wb * 100, 1),
                port_ret_pct=round(rp * 100, 2),
                bench_ret_pct=round(rb * 100, 2),
                allocation_pp=round(alloc * 100, 2),
                selection_pp=round(sel * 100, 2),
                interaction_pp=round(inter * 100, 2),
                total_pp=round(tot * 100, 2),
            ))
    rows.sort(key=lambda r: (-r.port_weight_pct, -abs(r.total_pp)))
    summary = BrinsonSummary(
        window_days=window_days,
        port_return_pct=round(rp_total * 100, 2),
        bench_return_pct=round(rb_total * 100, 2),
        active_return_pp=round((rp_total - rb_total) * 100, 2),
        allocation_pp=round(tot_alloc * 100, 2),
        selection_pp=round(tot_sel * 100, 2),
        interaction_pp=round(tot_inter * 100, 2),
    )
    return rows, summary


def drawdown_stats(equity: pd.Series, rf_pct: float = 7.27) -> DrawdownStats | None:
    """Compute max/current drawdown, underwater durations, Sharpe, and Sortino from a daily equity curve."""
    s = equity.dropna()
    if len(s) < 5:
        return None
    roll_max = s.cummax()
    dd = s / roll_max - 1.0
    trough_idx = dd.idxmin()
    max_dd = float(dd.loc[trough_idx]) * 100.0
    peak_slice = s.loc[:trough_idx]
    peak_idx = peak_slice.idxmax()
    after_trough = s.loc[trough_idx:]
    recovered = after_trough[after_trough >= float(s.loc[peak_idx])]
    rec_date = recovered.index[0].date() if not recovered.empty and recovered.index[0] > trough_idx else None

    # Longest underwater streak & count of distinct >=10% drawdowns
    longest = cur = 0
    in_dd10 = False
    dd10_count = 0
    for val in dd.values:
        if val < -1e-9:
            cur += 1
            longest = max(longest, cur)
            if val <= -0.10 and not in_dd10:
                dd10_count += 1
                in_dd10 = True
        else:
            cur = 0
            in_dd10 = False

    rets = s.pct_change().dropna()
    ann_ret = ((float(s.iloc[-1]) / float(s.iloc[0])) ** (252.0 / max(len(rets), 1)) - 1.0) * 100.0
    ann_vol = float(rets.std(ddof=1)) * math.sqrt(252.0) * 100.0 if len(rets) >= 2 else 0.0
    rf = rf_pct / 100.0
    sharpe = round((ann_ret / 100.0 - rf) / (ann_vol / 100.0), 2) if ann_vol > 1e-6 else None
    # Standard downside semi-deviation averages squared negative returns across ALL N trading days (not only down days).
    down_vals = np.minimum(rets.values, 0.0)
    down_vol = float(np.sqrt(np.mean(down_vals ** 2))) * math.sqrt(252.0) if len(rets) >= 2 else 0.0
    sortino = round((ann_ret / 100.0 - rf) / down_vol, 2) if down_vol > 1e-6 else None

    return DrawdownStats(
        window_days=len(rets),
        max_drawdown_pct=round(max_dd, 2),
        current_drawdown_pct=round(float(dd.iloc[-1]) * 100.0, 2),
        peak_date=peak_idx.date() if hasattr(peak_idx, "date") else None,
        trough_date=trough_idx.date() if hasattr(trough_idx, "date") else None,
        recovery_date=rec_date,
        longest_underwater_days=longest,
        drawdowns_gt_10pct=dd10_count,
        ann_return_pct=round(ann_ret, 2),
        ann_vol_pct=round(ann_vol, 2),
        sharpe=sharpe,
        sortino=sortino,
    )


def _latest_memo(reports_root: Path, sym: str) -> InvestmentMemo | None:
    if not reports_root.exists():
        return None
    for folder in sorted((p for p in reports_root.iterdir() if p.is_dir()), reverse=True):
        p = folder / f"{sym}.json"
        if p.exists():
            try:
                return load_memo(p)
            except Exception:  # noqa: BLE001
                continue
    return None


def _window_return(df: pd.DataFrame | None, days: int) -> float | None:
    if df is None or len(df) < 2:
        return None
    c = df["Close"].dropna()
    if len(c) < 2:
        return None
    idx = max(0, len(c) - 1 - days)
    base = float(c.iloc[idx])
    return (float(c.iloc[-1]) / base - 1.0) if base > 0 else None


def _stress_replay(
    weights: dict[str, float],
    total_value: float,
    price_map: dict[str, pd.DataFrame],
    bench_df: pd.DataFrame | None,
) -> list[StressScenario]:
    out: list[StressScenario] = []
    tot_n = len(weights)
    if not weights or total_value <= 0:
        return out

    # Named India historical crash regimes (require full start..end date coverage; never mislabel truncated history)
    for name, d0, d1 in INDIA_STRESS_WINDOWS:
        t0, t1 = pd.Timestamp(d0), pd.Timestamp(d1)
        start_tol, end_tol = d0 + timedelta(days=10), d1 - timedelta(days=10)
        w_cov = 0.0
        n_cov = 0
        w_ret = 0.0
        for sym, w in weights.items():
            df = price_map.get(sym)
            if df is None or df.empty:
                continue
            sub = df.loc[(df.index >= t0) & (df.index <= t1), "Close"].dropna()
            if len(sub) < 5 or sub.index[0].date() > start_tol or sub.index[-1].date() < end_tol:
                continue
            r = float(sub.iloc[-1]) / float(sub.iloc[0]) - 1.0
            w_ret += w * r
            w_cov += w
            n_cov += 1
        if n_cov == 0 or w_cov <= 1e-6:
            continue
        port_ret = w_ret / w_cov
        bench_ret = None
        if bench_df is not None and not bench_df.empty:
            bsub = bench_df.loc[(bench_df.index >= t0) & (bench_df.index <= t1), "Close"].dropna()
            if len(bsub) >= 5 and bsub.index[0].date() <= start_tol and bsub.index[-1].date() >= end_tol:
                bench_ret = round((float(bsub.iloc[-1]) / float(bsub.iloc[0]) - 1.0) * 100.0, 2)
        out.append(StressScenario(
            name=name, start_date=d0, end_date=d1,
            portfolio_ret_pct=round(port_ret * 100.0, 2),
            bench_ret_pct=bench_ret,
            est_rupee_impact=round(total_value * port_ret, 0),
            covered_holdings=n_cov, total_holdings=tot_n,
            covered_weight_pct=round(w_cov * 100.0, 1),
        ))

    # Empirical worst 20-day (1m) and 63-day (3m) rolling windows over available joint history
    closes = {s: df["Close"].dropna() for s, df in price_map.items() if s in weights and not df.empty}
    if closes:
        panel = pd.DataFrame(closes).sort_index().ffill().dropna(how="all")
        rets = panel.pct_change().dropna(how="all")
        if len(rets) >= 21:
            w_ser = pd.Series(weights).reindex(rets.columns).fillna(0.0)
            # Re-normalize daily weights over symbols trading on each date
            avail = rets.notna().astype(float)
            w_mat = avail.mul(w_ser, axis=1)
            denom = w_mat.sum(axis=1).replace(0.0, np.nan)
            port_daily = (rets.fillna(0.0).mul(w_mat)).sum(axis=1) / denom
            eq = (1.0 + port_daily.dropna()).cumprod()
            for label, win in (("Worst 1-Month (20d) Rolling", 20), ("Worst 3-Month (63d) Rolling", 63)):
                if len(eq) <= win:
                    continue
                roll = eq / eq.shift(win) - 1.0
                worst_end = roll.idxmin()
                worst_val = float(roll.loc[worst_end])
                pos = eq.index.get_loc(worst_end)
                worst_start = eq.index[max(0, pos - win)]
                bret = None
                if bench_df is not None and not bench_df.empty:
                    bsub = bench_df.loc[(bench_df.index >= worst_start) & (bench_df.index <= worst_end), "Close"].dropna()
                    if len(bsub) >= 2:
                        bret = round((float(bsub.iloc[-1]) / float(bsub.iloc[0]) - 1.0) * 100.0, 2)
                n_at = int(avail.loc[worst_end].sum()) if worst_end in avail.index else tot_n
                w_at = float(denom.loc[worst_end]) if worst_end in denom.index and pd.notna(denom.loc[worst_end]) else 1.0
                out.append(StressScenario(
                    name=label, start_date=worst_start.date(), end_date=worst_end.date(),
                    portfolio_ret_pct=round(worst_val * 100.0, 2),
                    bench_ret_pct=bret,
                    est_rupee_impact=round(total_value * worst_val, 0),
                    covered_holdings=n_at, total_holdings=tot_n,
                    covered_weight_pct=round(min(w_at, 1.0) * 100.0, 1),
                ))
    return out


def diagnose_portfolio(
    portfolio: dict,
    ds,
    settings: dict | None = None,
    *,
    lookback_days: int = 126,
    corr_threshold: float = 0.60,
    today: date | None = None,
    reports_root: Path | None = None,
) -> PortfolioDiagnosis:
    """Run full actual-portfolio X-ray: P&L, Brinson attribution, Ledoit-Wolf correlation, risk parity, drawdowns & stress."""
    s = settings or get_settings()
    today = today or date.today()
    rep_root = reports_root or Path(s["reports_dir"])
    capital = float(portfolio.get("capital") or (s.get("risk") or {}).get("capital") or 1_000_000)
    rf_pct = float((s.get("valuation") or {}).get("risk_free_pct", 7.27))

    # Consolidate lots by symbol
    grouped: dict[str, list[dict]] = {}
    for h in portfolio.get("holdings") or []:
        sym = str(h.get("symbol") or "").upper().strip()
        if sym and int(h.get("qty") or 0) > 0:
            grouped.setdefault(sym, []).append(h)

    if not grouped:
        return PortfolioDiagnosis(
            as_of=today, capital=capital, total_cost=0.0, total_value=0.0, cash=capital,
            invested_pct=0.0, unrealised_pnl_rs=0.0, unrealised_pnl_pct=0.0,
            warnings=["No holdings found in portfolio.yaml."],
        )

    bench_env = ds.index_prices(NIFTY500)
    bench_df = (
        bench_env.data
        if (bench_env.ok and isinstance(bench_env.data, pd.DataFrame) and not bench_env.data.empty)
        else None
    )

    price_map: dict[str, pd.DataFrame] = {}
    memos: dict[str, InvestmentMemo | None] = {}
    for sym in grouped:
        env = ds.prices(sym)
        if env.ok and isinstance(env.data, pd.DataFrame) and not env.data.empty:
            price_map[sym] = env.data
        memos[sym] = _latest_memo(rep_root, sym)

    # First pass: compute market values & P&L
    raw_rows: list[dict] = []
    tot_cost = tot_val = 0.0
    for sym, lots in grouped.items():
        qty = sum(int(h["qty"]) for h in lots)
        cost_val = sum(int(h["qty"]) * float(h["avg_cost"]) for h in lots)
        avg_cost = cost_val / max(qty, 1)
        df = price_map.get(sym)
        memo = memos.get(sym)
        px = float(df["Close"].iloc[-1]) if df is not None else (float(memo.price) if memo and memo.price else avg_cost)
        mkt_val = qty * px
        tot_cost += cost_val
        tot_val += mkt_val
        ind = (memo.industry if memo and memo.industry else None) or lots[0].get("sector") or "Unknown"
        earliest_bd = min(
            h["buy_date"] if isinstance(h["buy_date"], date) else date.fromisoformat(str(h["buy_date"]))
            for h in lots
        )
        held_days = max(0, (today - earliest_bd).days)
        qdate = tax.ltcg_qualifies_date(earliest_bd)
        ltcg_status = "LTCG" if today >= qdate else f"STCG ({(qdate - today).days}d)"
        stop_px = float(memo.invalidation_price) if (memo and memo.invalidation_price) else None
        stop_gap = round((px / stop_px - 1.0) * 100.0, 1) if stop_px and stop_px > 0 else None
        raw_rows.append({
            "symbol": sym, "industry": ind, "qty": qty, "avg_cost": round(avg_cost, 2), "price": round(px, 2),
            "cost_value": round(cost_val, 2), "market_value": round(mkt_val, 2),
            "pnl_rs": round(mkt_val - cost_val, 2),
            "pnl_pct": round((mkt_val / cost_val - 1.0) * 100.0, 2) if cost_val > 0 else 0.0,
            "held_days": held_days, "ltcg_status": ltcg_status,
            "stop_price": round(stop_px, 2) if stop_px else None, "stop_gap_pct": stop_gap,
        })

    # Weights relative to invested equity (for correlation/attribution) and capital (for cash/invested_pct)
    eq_weights = {r["symbol"]: r["market_value"] / tot_val for r in raw_rows} if tot_val > 0 else {}
    sector_weights: dict[str, float] = {}
    for r in raw_rows:
        r["weight_pct"] = round(r["market_value"] / tot_val * 100.0, 2) if tot_val > 0 else 0.0
        sector_weights[r["industry"]] = sector_weights.get(r["industry"], 0.0) + r["market_value"]
    sector_weights = {
        k: round(v / tot_val * 100.0, 1)
        for k, v in sorted(sector_weights.items(), key=lambda kv: -kv[1])
        if tot_val > 0
    }

    # --- Ledoit-Wolf shrinkage covariance, correlations, risk contributions, beta & risk-parity ---
    syms = [r["symbol"] for r in raw_rows if r["symbol"] in price_map]
    ind_map = {r["symbol"]: r["industry"] for r in raw_rows}
    port_vol = port_beta = div_ratio = eff_n_w = eff_n_eig = shrink_alpha = None
    high_corr_pairs: list[CorrPair] = []
    corr_dict: dict[str, dict[str, float]] = {}
    beta_map: dict[str, float] = {}
    vol_map: dict[str, float] = {}
    rc_map: dict[str, float] = {}
    rp_map: dict[str, float] = {}
    excluded_ipo: list[str] = []

    w_arr_all = np.array([eq_weights[r["symbol"]] for r in raw_rows], dtype=float)
    if w_arr_all.size and np.sum(w_arr_all ** 2) > 0:
        eff_n_w = round(float(1.0 / np.sum(w_arr_all ** 2)), 2)

    if syms:
        # Per-stock vol & beta over trailing ~252d
        b_rets = bench_df["Close"].pct_change().dropna().tail(252) if bench_df is not None else None
        for sym in syms:
            sr = price_map[sym]["Close"].pct_change().dropna().tail(252)
            if len(sr) >= 15:
                vol_map[sym] = round(float(sr.std(ddof=1)) * math.sqrt(252.0) * 100.0, 1)
            if b_rets is not None and len(sr) >= 20:
                joined = pd.concat([sr.rename("s"), b_rets.rename("b")], axis=1, sort=True).dropna()
                if len(joined) >= 20 and float(joined["b"].var(ddof=1)) > 1e-10:
                    beta_map[sym] = round(float(joined["s"].cov(joined["b"]) / joined["b"].var(ddof=1)), 2)

        # Joint return panel for Ledoit-Wolf shrinkage covariance on genuine overlapping bars (never fillna(0.0) for IPOs).
        cov_syms = list(syms)
        raw_rets = pd.DataFrame({s: price_map[s]["Close"] for s in cov_syms}).sort_index().pct_change().tail(252)
        panel = raw_rets.dropna(how="any")
        while len(panel) < 20 and len(cov_syms) > 2:
            # Drop the holding with the fewest valid return bars (typically a recent IPO) so real correlations stay unbiased.
            shortest = min(cov_syms, key=lambda s: int(raw_rets[s].notna().sum()))
            cov_syms.remove(shortest)
            excluded_ipo.append(shortest)
            panel = raw_rets[cov_syms].dropna(how="any")
        if len(panel) >= 10 and cov_syms:
            cov_d, shrink_alpha = ledoit_wolf_cov(panel.values)
            cov_a = cov_d * 252.0
            corr_m = cov_to_corr(cov_d)
            w_sub = np.array([eq_weights[s] for s in cov_syms], dtype=float)
            w_sub = w_sub / (w_sub.sum() or 1.0)
            p_var = float(w_sub @ cov_a @ w_sub)
            port_vol = round(math.sqrt(max(p_var, 0.0)) * 100.0, 2)
            indiv_vols = np.sqrt(np.maximum(np.diag(cov_a), 1e-10))
            if p_var > 1e-12:
                div_ratio = round(float((w_sub @ indiv_vols) / math.sqrt(p_var)), 2)
                mrc = cov_a @ w_sub
                rc = (w_sub * mrc) / p_var * 100.0
                for s, v in zip(cov_syms, rc, strict=True):
                    rc_map[s] = round(float(v), 1)
            rp_w = risk_parity_weights(cov_a)
            for s, v in zip(cov_syms, rp_w, strict=True):
                rp_map[s] = round(float(v) * 100.0, 1)
            eigvals = np.linalg.eigvalsh(corr_m)
            eigvals = eigvals[eigvals > 1e-10]
            if eigvals.size:
                p_eig = eigvals / eigvals.sum()
                eff_n_eig = round(float(math.exp(-np.sum(p_eig * np.log(p_eig)))), 2)
            for i, sa in enumerate(cov_syms):
                corr_dict[sa] = {sb: round(float(corr_m[i, j]), 2) for j, sb in enumerate(cov_syms)}
                for j in range(i + 1, len(cov_syms)):
                    sb = cov_syms[j]
                    cval = float(corr_m[i, j])
                    if abs(cval) >= corr_threshold:
                        high_corr_pairs.append(CorrPair(
                            a=sa, b=sb, corr=round(cval, 2), same_sector=(ind_map[sa] == ind_map[sb]),
                        ))
            high_corr_pairs.sort(key=lambda p: -abs(p.corr))

        if beta_map:
            b_w = sum(eq_weights[s] for s in beta_map)
            if b_w > 0:
                port_beta = round(sum(eq_weights[s] * beta_map[s] for s in beta_map) / b_w, 2)

    holdings_out = [
        HoldingDiag(
            **r,
            beta=beta_map.get(r["symbol"]),
            ann_vol_pct=vol_map.get(r["symbol"]),
            risk_contrib_pct=rc_map.get(r["symbol"]),
            risk_parity_weight_pct=rp_map.get(r["symbol"]),
        )
        for r in sorted(raw_rows, key=lambda x: -x["market_value"])
    ]

    # --- Brinson-Fachler attribution vs Nifty 500 over lookback_days ---
    brinson_rows: list[BrinsonSectorRow] = []
    brinson_sum: BrinsonSummary | None = None
    bench_ret_win = _window_return(bench_df, lookback_days)
    if bench_ret_win is not None and tot_val > 0:
        # Nifty 500 constituent-share proxy for benchmark sector weights
        n5_env = ds.nifty500()
        bench_sec_w: dict[str, float] = {}
        if n5_env.ok and isinstance(n5_env.data, pd.DataFrame) and "industry" in n5_env.data.columns:
            counts = n5_env.data["industry"].value_counts()
            bench_sec_w = {str(k): float(v) / float(counts.sum()) for k, v in counts.items()}

        # Portfolio sector weights & returns over lookback_days using start-of-period values (avoids overstating winners)
        port_sec_val: dict[str, float] = {}
        port_sec_wret: dict[str, float] = {}
        for r in raw_rows:
            sym, ind, mv = r["symbol"], r["industry"], r["market_value"]
            s_ret = _window_return(price_map.get(sym), lookback_days)
            if s_ret is None:
                continue
            start_val = mv / (1.0 + s_ret) if (1.0 + s_ret) > 1e-6 else mv
            port_sec_val[ind] = port_sec_val.get(ind, 0.0) + start_val
            port_sec_wret[ind] = port_sec_wret.get(ind, 0.0) + start_val * s_ret

        if port_sec_val:
            pv_tot = sum(port_sec_val.values())
            port_list = [
                {"sector": ind, "weight": mv / pv_tot, "return": port_sec_wret[ind] / mv}
                for ind, mv in port_sec_val.items()
            ]
            # Benchmark sector returns via NSE sectoral indices (Yahoo) for held sectors + residual bucket
            bench_list: list[dict] = []
            used_bw = 0.0
            for ind in sorted(port_sec_val):
                wb = bench_sec_w.get(ind, 1.0 / max(len(port_sec_val) * 3, 10))
                used_bw += wb
                ticker = SECTOR_INDEX.get(ind)
                sec_ret = bench_ret_win
                if ticker:
                    s_env = ds.index_prices(ticker)
                    if s_env.ok:
                        got = _window_return(s_env.data, lookback_days)
                        if got is not None:
                            sec_ret = got
                bench_list.append({"sector": ind, "weight": wb, "return": sec_ret})
            rem_bw = max(0.0, 1.0 - used_bw)
            if rem_bw > 1e-4:
                # Choose residual return so weighted benchmark sum matches exact Nifty 500 window return
                held_contrib = sum(d["weight"] * d["return"] for d in bench_list)
                rem_ret = (bench_ret_win - held_contrib) / rem_bw
                bench_list.append({"sector": "Other Nifty 500 sectors", "weight": rem_bw, "return": rem_ret})
            brinson_rows, brinson_sum = brinson_fachler(port_list, bench_list, lookback_days)

    # --- Drawdown / underwater stats (on current weights over trailing 252d) ---
    dd_stats: DrawdownStats | None = None
    if syms:
        closes = {s: price_map[s]["Close"].dropna() for s in syms}
        panel_c = pd.DataFrame(closes).sort_index().ffill().tail(253)
        rets_d = panel_c.pct_change().dropna(how="all")
        if len(rets_d) >= 5:
            w_ser = pd.Series(eq_weights).reindex(rets_d.columns).fillna(0.0)
            avail = rets_d.notna().astype(float)
            w_mat = avail.mul(w_ser, axis=1)
            denom = w_mat.sum(axis=1).replace(0.0, np.nan)
            p_daily = (rets_d.fillna(0.0).mul(w_mat)).sum(axis=1) / denom
            eq_curve = (1.0 + p_daily.dropna()).cumprod() * tot_val
            dd_stats = drawdown_stats(eq_curve, rf_pct=rf_pct)

    stress = _stress_replay(eq_weights, tot_val, price_map, bench_df)

    # --- Plain-English risk warnings ---
    warnings: list[str] = []
    if excluded_ipo:
        warnings.append(
            f"Excluded short-history listing(s) ({', '.join(excluded_ipo)}) from Ledoit-Wolf correlation matrix "
            "instead of zero-filling missing bars."
        )
    if high_corr_pairs:
        top_p = high_corr_pairs[0]
        cross_note = " (cross-sector!)" if not top_p.same_sector else ""
        warnings.append(
            f"{len(high_corr_pairs)} high-correlation pair(s) (r >= {corr_threshold:.2f}); "
            f"highest: {top_p.a}–{top_p.b} (r={top_p.corr:.2f}){cross_note}."
        )
    if rc_map:
        max_rc_sym = max(rc_map, key=rc_map.get)
        if rc_map[max_rc_sym] >= 35.0 and len(holdings_out) >= 3:
            warnings.append(
                f"{max_rc_sym} drives {rc_map[max_rc_sym]:.1f}% of total portfolio variance "
                f"(risk-parity weight ~{rp_map.get(max_rc_sym, 0):.1f}%)."
            )
    if port_beta is not None and port_beta >= 1.30:
        warnings.append(f"Elevated portfolio beta ({port_beta:.2f} vs Nifty 500) — expect amplified drawdowns in corrections.")
    for h in holdings_out:
        if h.stop_gap_pct is not None and h.stop_gap_pct < 0.0:
            warnings.append(
                f"{h.symbol} is {abs(h.stop_gap_pct):.1f}% BELOW its weekly stop-loss (Rs {h.stop_price:,.2f}) — review exit."
            )
        elif h.stop_gap_pct is not None and h.stop_gap_pct <= 4.0:
            warnings.append(
                f"{h.symbol} is within +{h.stop_gap_pct:.1f}% above its weekly stop-loss (Rs {h.stop_price:,.2f})."
            )

    cash = round(max(0.0, capital - tot_val), 2)
    return PortfolioDiagnosis(
        as_of=today,
        capital=capital,
        total_cost=round(tot_cost, 2),
        total_value=round(tot_val, 2),
        cash=cash,
        invested_pct=round(tot_val / capital * 100.0, 1) if capital > 0 else 0.0,
        unrealised_pnl_rs=round(tot_val - tot_cost, 2),
        unrealised_pnl_pct=round((tot_val / tot_cost - 1.0) * 100.0, 2) if tot_cost > 0 else 0.0,
        holdings=holdings_out,
        sector_weights=sector_weights,
        portfolio_vol_pct=port_vol,
        portfolio_beta=port_beta,
        diversification_ratio=div_ratio,
        effective_n_weights=eff_n_w,
        effective_n_eigen=eff_n_eig,
        shrinkage_alpha=shrink_alpha,
        high_corr_pairs=high_corr_pairs,
        corr_matrix=corr_dict,
        brinson_sectors=brinson_rows,
        brinson_summary=brinson_sum,
        drawdown=dd_stats,
        stress_scenarios=stress,
        warnings=warnings,
    )
