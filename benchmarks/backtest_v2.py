"""Point-in-time backtest v2: Nifty 200, quarterly 2019-06 .. 2026-03, dev/holdout rule selection.

Phase 1 (``collect``): for every stock x quarter-end, compute Niveshak's deterministic facts using only data public
on that date, plus forward returns and a trade simulation. Rows are cached to results/backtest_v2_rows.csv.
Phase 2 (``evaluate``): apply candidate rating rules offline, select on the dev period (<= 2022-12-31) only, and
report the untouched holdout (2023-03-31 ..). Writes results/backtest_v2_summary.json and config/calibration.json.

Point-in-time rules: quarterly results visible 45 days after quarter end (60 for March), annual statements and
year-end balance sheets 60 days, half-year balance sheet 45 days, shareholding 21 days, announcements on their
timestamp, prices / P/E / EPS history truncated at the date. Promoter pledge (no history on NSE) and macro
(CPI/IIP/RBI history not available point-in-time) are left neutral.

Run: uv run python benchmarks/backtest_v2.py collect   (≈40 min first time, Screener is throttled)
     uv run python benchmarks/backtest_v2.py evaluate
"""

from __future__ import annotations

import io
import itertools
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from niveshak.analytics import fundamentals, macro, risk, technicals
from niveshak.config import ROOT, get_settings
from niveshak.data.providers import nse, screener, yahoo
from niveshak.data.router import Provider
from niveshak.data.service import get_service
from niveshak.models import Instrument

OUT = Path(__file__).parent / "results"
DATES = [d.date() for d in pd.date_range("2019-06-30", "2026-03-31", freq="QE")]
DEV_END = date(2022, 12, 31)
FLOW_ROWS = [
    "Sales",
    "Revenue",
    "Expenses",
    "Operating Profit",
    "Financing Profit",
    "Other Income",
    "Interest",
    "Depreciation",
    "Profit before tax",
    "Net Profit",
    "EPS in Rs",
]


# ---------------------------------------------------------------- point-in-time helpers
def period_end(label: str) -> date | None:
    try:
        return (pd.Timestamp(datetime.strptime(label, "%b %Y")) + pd.offsets.MonthEnd(0)).date()
    except ValueError:
        return None


def visible(cols, d: date, lag) -> list[str]:
    keep = []
    for c in cols:
        pe = period_end(c)
        if pe is not None and pe + timedelta(days=lag(pe) if callable(lag) else lag) <= d:
            keep.append(c)
    return keep


def _bs_lag(pe: date) -> int:
    return 60 if pe.month == 3 else 45


def pit_fundamentals(f: dict, pe10: dict, d: date, price_d: float, price_now: float) -> dict | None:
    t = f.get("tables", {})
    pl = t.get("profit_loss")
    if pl is None:
        return None
    tables: dict = {}
    q = t.get("quarters")
    qcols = visible(q.columns, d, lambda pe: 60 if pe.month == 3 else 45) if q is not None else []
    if qcols:
        tables["quarters"] = q[qcols]
    acols = visible([c for c in pl.columns if c != "TTM"], d, 60)
    if len(acols) < 3:
        return None
    pl_d = pl[acols].copy()
    ttm = pd.Series(np.nan, index=pl_d.index)
    if len(qcols) >= 4:
        last4 = q[qcols[-4:]]
        for r in FLOW_ROWS:
            if r in pl_d.index and r in last4.index and last4.loc[r].notna().all():
                ttm[r] = last4.loc[r].sum()
    else:  # annual-only period: last full year stands in for TTM
        ttm = pl_d[acols[-1]]
    tables["profit_loss"] = pl_d.assign(TTM=ttm)
    for key in ("balance_sheet", "other_assets"):
        tb = t.get(key)
        if tb is not None and not tb.empty:
            tables[key] = tb[visible(tb.columns, d, _bs_lag)]
    for key in ("cash_flow", "ratios"):
        tb = t.get(key)
        if tb is not None and not tb.empty:
            tables[key] = tb[visible(tb.columns, d, 60)]
    shq = t.get("shareholding_quarterly")
    if shq is not None:
        tables["shareholding_quarterly"] = shq[visible(shq.columns, d, 21)]

    ts = pd.Timestamp(d)
    pe_s, eps_s = pe10.get("pe_series"), pe10.get("eps_ttm_series")
    pe_s = pe_s if isinstance(pe_s, pd.Series) and isinstance(pe_s.index, pd.DatetimeIndex) and len(pe_s) else None
    eps_s = eps_s if isinstance(eps_s, pd.Series) and isinstance(eps_s.index, pd.DatetimeIndex) and len(eps_s) else None
    pe_s = pe_s[(pe_s.index <= ts) & (pe_s.index > ts - pd.DateOffset(years=5))] if pe_s is not None else None
    eps_s = eps_s[eps_s.index <= ts] if eps_s is not None else None
    eps_ttm = float(eps_s.iloc[-1]) if eps_s is not None and len(eps_s) else None
    if eps_ttm is None and "EPS in Rs" in tables["profit_loss"].index:
        v = tables["profit_loss"].loc["EPS in Rs", "TTM"]
        eps_ttm = float(v) if v == v else None

    roe = roce = None
    bs = tables.get("balance_sheet")
    if bs is not None and {"Equity Capital", "Reserves"} <= set(bs.index) and "Net Profit" in pl_d.index:
        mar = [c for c in bs.columns if c.startswith("Mar")]
        if len(mar) >= 2:
            nw = (bs.loc["Equity Capital"] + bs.loc["Reserves"])[mar[-2:]].mean()
            roe = float(pl_d.loc["Net Profit", acols[-1]] / nw * 100) if nw > 0 else None
    rt = tables.get("ratios")
    if rt is not None and "ROCE %" in rt.index and rt.loc["ROCE %"].notna().any():
        roce = float(rt.loc["ROCE %"].dropna().iloc[-1])
    top = f.get("top_ratios", {})
    pe_pit = float(pe_s.iloc[-1]) if pe_s is not None and len(pe_s) else (
        price_d / eps_ttm if eps_ttm and eps_ttm > 0 else None
    )
    return {
        "basis": f.get("basis"),
        "tables": tables,
        "ranges": {},
        "cons": [],
        "pros": [],
        "valuation": {
            "pe_series": pe_s,
            "eps_ttm_series": eps_s,
            "median_pe": float(pe_s.median()) if pe_s is not None and len(pe_s) > 100 else None,
        },
        "top_ratios": {
            "price": price_d,
            "pe": pe_pit,
            "roe": roe,
            "roce": roce,
            "market_cap_cr": top["market_cap_cr"] * price_d / price_now if top.get("market_cap_cr") else None,
        },
    }


def fwd(close: pd.Series, d: date, months: int) -> float | None:
    start = close[close.index <= pd.Timestamp(d)]
    end_ts = pd.Timestamp(d) + pd.DateOffset(months=months)
    if start.empty or end_ts > close.index[-1]:
        return None
    return float((close[close.index <= end_ts].iloc[-1] / start.iloc[-1] - 1) * 100)


def _weekly_close_dates(win: pd.DataFrame) -> pd.DatetimeIndex:
    if win.empty:
        return pd.DatetimeIndex([])
    grouped = win.index.to_series().groupby(win.index.to_period("W-FRI")).last()
    return pd.DatetimeIndex(grouped.values)


def simulate(
    df: pd.DataFrame, bench: pd.Series, d: date, stop, target, horizon_months, round_trip_cost_pct: float = 0.46
) -> dict:
    """Enter at the close on d; exit at target (intraday high), a weekly close below stop (holiday-aware), or horizon end.
    Reports both gross and after-cost/STCG/LTCG net returns (STT + other + slippage + Indian capital gains tax)."""
    ts = pd.Timestamp(d)
    entry = float(df.loc[df.index <= ts, "Close"].iloc[-1])
    end_ts = ts + pd.DateOffset(months=horizon_months)
    win = df[(df.index > ts) & (df.index <= end_ts)]
    if win.empty:
        return {}
    hit_t = win.index[win["High"] >= target][0] if target and (win["High"] >= target).any() else None
    wk_dates = _weekly_close_dates(win)
    wk_bars = win.loc[wk_dates] if len(wk_dates) else win.iloc[0:0]
    hit_s_rows = wk_bars[wk_bars["Close"] < stop] if stop else wk_bars.iloc[0:0]
    hit_s = hit_s_rows.index[0] if len(hit_s_rows) else None
    cands = [(t, k) for t, k in ((hit_t, "target"), (hit_s, "stop")) if t is not None]
    if cands:
        exit_ts, reason = min(cands)
        exit_px = target if reason == "target" else float(win.loc[exit_ts, "Close"])
    else:
        exit_ts, reason = win.index[-1], ("horizon" if win.index[-1] >= end_ts - pd.Timedelta(days=7) else "open")
        exit_px = float(win["Close"].iloc[-1])
    b0, b1 = float(bench[bench.index <= ts].iloc[-1]), float(bench[bench.index <= exit_ts].iloc[-1])
    days = (exit_ts.date() - d).days
    ret = (exit_px / entry - 1) * 100
    pre_tax = ret - round_trip_cost_pct
    tax_rate = 0.208 if days < 366 else 0.13  # STCG 20%+4% cess vs LTCG 12.5%+4% cess (ignoring surcharge/exemption)
    net_ret = pre_tax * (1 - tax_rate) if pre_tax > 0 else pre_tax
    return {
        "trade_exit": reason,
        "trade_days": days,
        "trade_ret": round(ret, 2),
        "trade_net_ret": round(net_ret, 2),
        "trade_excess": round(ret - (b1 / b0 - 1) * 100, 2),
    }


# ---------------------------------------------------------------- phase 1: collect
def collect(limit: int | None = None) -> pd.DataFrame:
    s = dict(get_settings())
    s["ratings"] = {**s["ratings"], "mode": "legacy"}  # rows store legacy gate effects; v2 is applied offline
    s["gates"] = {**s["gates"], "allow_missing_pledge": True, "allow_missing_announcements": True}
    ds = get_service()
    r = ds.router
    n200 = pd.read_csv(io.StringIO(ds.http.get("https://niftyindices.com/IndexConstituent/ind_nifty200list.csv").text))
    universe = list(zip(n200["Symbol"].str.strip(), n200["Industry"], strict=False))[:limit]
    long_ttl = {"prices10y": 168, "pe10y": 168, "ann_hist": 168}
    r.ttl_hours.update(long_ttl)

    def hist(ticker):
        return r.fetch("prices10y", ticker, [Provider("yfinance", lambda: yahoo.history(ticker, period="10y"))]).data

    bench = hist(yahoo.NIFTY500)

    def fetch_inputs(sym: str) -> dict | None:
        px = hist(f"{sym}.NS")
        cached = ds.store.get(f"fundamentals:{sym}")
        stale_schema = cached is not None and "other_assets" not in cached.data.get("tables", {})
        fu = ds.fundamentals(sym, refresh=stale_schema)
        if px is None or len(px) < 400 or not fu.ok or not fu.data.get("company_id"):
            return None
        cid, basis = fu.data["company_id"], fu.data.get("basis") == "consolidated"
        pe10 = (
            r.fetch(
                "pe10y",
                sym,
                [
                    Provider(
                        "screener:chart10y",
                        lambda: screener.parse_pe_chart(
                            ds.http.get_json(
                                f"{screener.BASE}/api/company/{cid}/chart/",
                                params={"q": "Price to Earning-Median PE-EPS", "days": 3650, "consolidated": str(basis).lower()},
                            )
                        ),
                    )
                ],
            ).data
            or {}
        )
        ann = (
            r.fetch(
                "ann_hist",
                sym,
                [
                    Provider(
                        "nse_announcements",
                        lambda: nse.parse_announcements(
                            ds.http.get_json(
                                f"{nse.API}/corporate-announcements",
                                params={"index": "equities", "symbol": sym, "from_date": "01-01-2019",
                                        "to_date": f"{date.today():%d-%m-%Y}"},
                                headers=nse.REFERER,
                            ),
                            days=4000,
                        ),
                    )
                ],
            ).data
            or []
        )
        return {"px": px, "fu": fu, "pe10": pe10, "ann": ann, "sh": ds.shareholding(sym)}

    from concurrent.futures import ThreadPoolExecutor, as_completed

    inputs: dict = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_inputs, sym): sym for sym, _ in universe}
        for k, fut in enumerate(as_completed(futs), 1):
            sym = futs[fut]
            try:
                inputs[sym] = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"  fetch failed {sym}: {e}", flush=True)
                inputs[sym] = None
            print(f"[fetch {k}/{len(universe)}] {sym}{'' if inputs[sym] else ' (skipped)'}", flush=True)

    sectors: dict = {}
    rows = []
    for sym, industry in universe:
        got = inputs.get(sym)
        if not got:
            continue
        px, fu, pe10, ann, sh = got["px"], got["fu"], got["pe10"], got["ann"], got["sh"]
        tick = yahoo.SECTOR_INDEX.get(industry)
        if tick and tick not in sectors:
            sectors[tick] = hist(tick)
        sec = sectors.get(tick)
        inst = Instrument(symbol=sym, industry=industry, in_nifty500=True)
        price_now = float(px["Close"].iloc[-1])
        for d in DATES:
            ts = pd.Timestamp(d)
            p_d = px[px.index <= ts]
            if len(p_d) < 260:
                continue
            f_d = pit_fundamentals(fu.data, pe10, d, float(p_d["Close"].iloc[-1]), price_now)
            if f_d is None:
                continue
            b_d = bench[bench.index <= ts]
            sh_d = None
            if sh.ok:
                idx = pd.to_datetime(pd.Index(sh.data.index))
                sh_d = sh.data[(idx + pd.Timedelta(days=21)) <= ts]
            now = datetime.combine(d, datetime.min.time())
            ann_d = [a.model_copy() for a in ann if a.published and a.published <= now]
            facts = {
                "technical": technicals.analyze(p_d, b_d),
                "fundamental": fundamentals.analyze(f_d, inst, sh_d, None, s.get("forensic")),
                "macro_news": macro.analyze(
                    inst, b_d, sec[sec.index <= ts] if sec is not None else None, {}, {}, ann_d, [], now=now
                ),
            }
            plan = risk.decide(facts, {}, s, s["risk"]["capital"])
            fm, tm = facts["fundamental"].metrics, facts["technical"].metrics
            row = {
                "date": d,
                "symbol": sym,
                "industry": industry,
                "score": plan.composite,
                "f_score": facts["fundamental"].score,
                "t_score": facts["technical"].score,
                "m_score": facts["macro_news"].score,
                "stage": tm["trend_stage"],
                "reward_risk": plan.reward_risk,
                "veto_fail": any(not g.passed and g.effect == "veto" for g in plan.gates),
                "cap_fail": any(not g.passed and g.effect == "cap_watchlist" for g in plan.gates),
                "forensic_fail": any(not g.passed and g.name.startswith("Cash") for g in plan.gates),
                "adverse_event": bool(facts["macro_news"].metrics.get("adverse_events")),
                "gov_veto": any(
                    not g.passed and g.name in ("Promoter pledge", "Adverse regulatory/auditor events (90d)") for g in plan.gates
                ),
                "fin_veto": any(
                    not g.passed and g.name in ("Operating cash flow", "Leverage", "Interest cover") for g in plan.gates
                ),
                "pct_above_sma50": tm.get("pct_above_sma50"),
                "mansfield_rs": tm.get("mansfield_rs"),
                "has_quarters": "quarters" in f_d["tables"],
                "roe": fm.get("roe_pct"),
                "pe_vs_median": fm.get("pe_vs_median"),
                "mom_12_1": (float(p_d["Close"].iloc[-22] / p_d["Close"].iloc[-253] - 1) * 100) if len(p_d) > 253 else None,
                "price": tm["price"],
                "stop": plan.stop,
                "target": plan.target_zone[0] if plan.target_zone else None,
                "horizon_hi": plan.horizon_months[1],
            }
            for mth in (3, 6, 12):
                rr_, br_ = fwd(px["Close"], d, mth), fwd(bench["Close"], d, mth)
                row[f"ret_{mth}m"] = rr_
                row[f"excess_{mth}m"] = None if rr_ is None or br_ is None else rr_ - br_
            if plan.target_zone and plan.stop and plan.stop < tm["price"]:
                row.update(simulate(px, bench["Close"], d, plan.stop, row["target"], row["horizon_hi"]))
            rows.append(row)
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "backtest_v2_rows.csv", index=False)
    print(f"collected {len(df)} rows for {df['symbol'].nunique()} stocks")
    return df


# ---------------------------------------------------------------- phase 2: evaluate
def rate(df: pd.DataFrame, p: dict) -> pd.Series:
    r = np.select(
        [(df["score"] >= p["buy"]) & (df["stage"] == 2), df["score"] >= p["acc"], df["score"] >= p["watch"]],
        ["BUY", "ACCUMULATE ON DIPS", "WATCHLIST"],
        "AVOID" if p["avoid"] == "score" else "WATCHLIST",
    )
    r = pd.Series(r, index=df.index)
    order = {"BUY": 0, "ACCUMULATE ON DIPS": 1, "WATCHLIST": 2, "AVOID": 3}
    capped = df["cap_fail"] | df["reward_risk"].isna() | (df["reward_risk"] < p["min_rr"])
    r = r.where(~(capped & r.map(order).lt(2)), "WATCHLIST")
    return r.where(~df["veto_fail"], "AVOID")


def quintile(part: pd.DataFrame, col: str, high: bool = True) -> pd.Series:
    """Per-date top (high=True) or bottom 20% of ``col``. pct-rank 1.0 = highest value when ascending=True."""
    return part.groupby("date")[col].rank(pct=True, ascending=high) > 0.8


V2_RULES = {
    "mode": "momentum_v2",
    "momentum_pct_min": 80,
    "require_positive_rs": True,
    "vetoes": ["Promoter pledge", "Adverse regulatory/auditor events (90d)"],
    "selection": "chosen on 2019-06..2022-12 only (max per-date spread t-stat, n>=150)",
}


def rate_v2(df: pd.DataFrame) -> pd.Series:
    """Dev-selected rules: BUY = 12-1 momentum top quintile of the universe with positive relative strength and no
    governance veto; AVOID = governance veto; everything else WATCHLIST."""
    mom_pct = df.groupby("date")["mom_12_1"].rank(pct=True) * 100
    buy = (mom_pct > V2_RULES["momentum_pct_min"]) & (df["mansfield_rs"] > 0) & ~df["gov_veto"]
    out = pd.Series("WATCHLIST", index=df.index)
    out[buy] = "BUY"
    return out.where(~df["gov_veto"], "AVOID")


def resimulate(rows: pd.DataFrame, fixed_horizon_months: int | None = 12) -> pd.DataFrame:
    """Trade simulation (stop + valuation target + horizon) for rows, using cached 10y prices."""
    r = get_service().router
    bench = r.fetch("prices10y", yahoo.NIFTY500, []).data["Close"]
    out = []
    for _, x in rows.iterrows():
        px = r.fetch("prices10y", f"{x['symbol']}.NS", []).data
        stop = x["stop"] if x["stop"] == x["stop"] and x["stop"] < x["price"] else x["price"] * 0.8
        tgt = x["target"] if x["target"] == x["target"] else None
        h = fixed_horizon_months or (int(x["horizon_hi"]) if x["horizon_hi"] == x["horizon_hi"] else 12)
        out.append(simulate(px, bench, x["date"], stop, tgt, h))
    return pd.DataFrame(out, index=rows.index)


def v2_report(part: pd.DataFrame) -> dict:
    rt = rate_v2(part)
    rep = {}
    for name in ("BUY", "WATCHLIST", "AVOID"):
        m = rt == name
        rep[name] = {
            "excess_6m": stats(part.loc[m, "excess_6m"]),
            "excess_12m": stats(part.loc[m, "excess_12m"]),
            "spread_vs_universe_6m": spread_stats(per_date_spread(part, m)),
        }
    tr = resimulate(part[rt == "BUY"], fixed_horizon_months=12).dropna(subset=["trade_ret"])
    rep["trades_buy"] = {
        "n": int(len(tr)),
        "win_rate_pct": round(float((tr["trade_ret"] > 0).mean() * 100), 1),
        "mean_ret": round(float(tr["trade_ret"].mean()), 2),
        "mean_net_ret_after_tax": round(float(tr["trade_net_ret"].mean()), 2),
        "stcg_share_pct": round(float((tr["trade_days"] < 366).mean() * 100), 1),
        "mean_excess": round(float(tr["trade_excess"].mean()), 2),
        "median_excess": round(float(tr["trade_excess"].median()), 2),
        "mean_days": round(float(tr["trade_days"].mean()), 0),
        "exits": tr["trade_exit"].value_counts().to_dict(),
    }
    return rep


def per_date_spread(df: pd.DataFrame, mask: pd.Series, col: str = "excess_6m") -> pd.Series:
    d = df.dropna(subset=[col])
    out = {}
    for dt, g in d.groupby("date"):
        sel = g[mask.loc[g.index]]
        if len(sel):
            out[dt] = sel[col].mean() - g[col].mean()
    return pd.Series(out, dtype=float)


def stats(x: pd.Series) -> dict:
    x = x.dropna()
    if x.empty:
        return {"n": 0}
    return {
        "n": int(len(x)),
        "mean": round(float(x.mean()), 2),
        "median": round(float(x.median()), 2),
        "hit_rate_pct": round(float((x > 0).mean() * 100), 1),
    }


def newey_west_t(sp: pd.Series, max_lag: int = 1) -> float | None:
    """Newey-West HAC t-statistic for overlapping multi-period return spreads."""
    x = sp.sort_index().dropna().values
    n = len(x)
    if n < 3:
        return None
    mu = x.mean()
    e = x - mu
    var = float(np.sum(e * e) / n)
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1 - lag / (max_lag + 1)
        cov = float(np.sum(e[lag:] * e[:-lag]) / n)
        var += 2 * w * cov
    if var <= 0:
        return None
    return float(mu / np.sqrt(var / n))


def spread_stats(sp: pd.Series) -> dict:
    sp = sp.sort_index().dropna()
    if len(sp) < 2:
        return {"dates": int(len(sp))}
    t = sp.mean() / (sp.std(ddof=1) / np.sqrt(len(sp))) if sp.std(ddof=1) > 0 else None
    nw1 = newey_west_t(sp, 1)
    nw2 = newey_west_t(sp, 2)
    ac1 = float(sp.autocorr(lag=1)) if len(sp) >= 3 else None
    return {
        "dates": int(len(sp)),
        "mean_pp": round(float(sp.mean()), 2),
        "t_stat": round(float(t), 2) if t is not None else None,
        "nw_t_stat_lag1": round(nw1, 2) if nw1 is not None else None,
        "nw_t_stat_lag2": round(nw2, 2) if nw2 is not None else None,
        "autocorr_lag1": round(ac1, 2) if ac1 is not None and not np.isnan(ac1) else None,
        "dates_positive_pct": round(float((sp > 0).mean() * 100), 1),
    }


def bucket_report(df: pd.DataFrame, ratings: pd.Series) -> dict:
    out = {}
    for name in ("BUY", "ACCUMULATE ON DIPS", "WATCHLIST", "AVOID"):
        m = ratings == name
        out[name] = {
            "excess_6m": stats(df.loc[m, "excess_6m"]),
            "excess_12m": stats(df.loc[m, "excess_12m"]),
            "spread_vs_universe_6m": spread_stats(per_date_spread(df, m)),
        }
    pos = ratings.isin(["BUY", "ACCUMULATE ON DIPS"])
    tr = df[pos].dropna(subset=["trade_ret"]) if "trade_ret" in df else df.iloc[0:0]
    out["trades_buy_acc"] = {
        "n": int(len(tr)),
        "win_rate_pct": round(float((tr["trade_ret"] > 0).mean() * 100), 1) if len(tr) else None,
        "mean_ret": round(float(tr["trade_ret"].mean()), 2) if len(tr) else None,
        "mean_excess": round(float(tr["trade_excess"].mean()), 2) if len(tr) else None,
        "exits": tr["trade_exit"].value_counts().to_dict() if len(tr) else {},
    }
    return out


def evaluate() -> dict:
    df = pd.read_csv(OUT / "backtest_v2_rows.csv", parse_dates=["date"])
    df["date"] = df["date"].dt.date
    dev, hold = df[df["date"] <= DEV_END], df[df["date"] > DEV_END]
    s = get_settings()
    current = {
        "buy": s["ratings"]["buy"],
        "acc": s["ratings"]["accumulate"],
        "watch": s["ratings"]["watchlist"],
        "min_rr": s["gates"]["min_reward_risk"],
        "avoid": "score",
    }
    grid = [
        dict(buy=b, acc=a, watch=45, min_rr=rr, avoid=av)
        for b, a, rr, av in itertools.product((65, 70, 75), (55, 60, 65), (1.5, 2.0, 2.5), ("score", "gates_only"))
        if a < b
    ]

    def objective(part: pd.DataFrame, p: dict) -> tuple[float, int]:
        rt = rate(part, p)
        sp = per_date_spread(part, rt == "BUY")
        return (float(sp.mean()) if len(sp) else -99.0), int((rt == "BUY").sum())

    scored = []
    for p in grid:
        obj, n = objective(dev, p)
        if n >= 40:
            scored.append((obj, n, p))
    scored.sort(key=lambda x: x[0], reverse=True)
    chosen = scored[0][2] if scored else current

    report = {
        "universe": "Nifty 200 (current constituents)",
        "observations": int(len(df)),
        "stocks": int(df["symbol"].nunique()),
        "dates": [str(DATES[0]), str(DATES[-1])],
        "dev_period": f"{DATES[0]}..{DEV_END}",
        "holdout_period": f"{hold['date'].min()}..{DATES[-1]}",
        "dev_obs": int(len(dev)),
        "holdout_obs": int(len(hold)),
        "universe_excess_6m": {"dev": stats(dev["excess_6m"]), "holdout": stats(hold["excess_6m"])},
        "current_rules": current,
        "chosen_rules": chosen,
        "chosen_dev_objective": round(scored[0][0], 2) if scored else None,
        "top5_dev_candidates": [{"objective": round(o, 2), "n_buy": n, **p} for o, n, p in scored[:5]],
        "current_rules_report": {
            "dev": bucket_report(dev, rate(dev, current)),
            "holdout": bucket_report(hold, rate(hold, current)),
        },
        "chosen_rules_report": {"dev": bucket_report(dev, rate(dev, chosen)), "holdout": bucket_report(hold, rate(hold, chosen))},
    }

    # Baselines on the holdout (same rows, same metric)

    base = {}
    for name, part in (("dev", dev), ("holdout", hold)):
        base[name] = {
            "stage2_only": spread_stats(per_date_spread(part, part["stage"] == 2)),
            "momentum_12_1_top_quintile": spread_stats(per_date_spread(part, quintile(part, "mom_12_1"))),
            "quality_roe_top_quintile": spread_stats(per_date_spread(part, quintile(part, "roe"))),
            "value_pe_vs_median_bottom_quintile": spread_stats(per_date_spread(part, quintile(part, "pe_vs_median", high=False))),
            "composite_top_quintile": spread_stats(per_date_spread(part, quintile(part, "score"))),
        }
    report["baselines_spread_vs_universe_6m"] = base
    # Did the new gates earn their keep? (holdout, rows that would otherwise be BUY/ACC)
    gate_eval = {}
    for g in ("forensic_fail", "adverse_event"):
        flagged = df[df[g]]
        gate_eval[g] = {
            "rows_flagged": int(len(flagged)),
            "excess_6m_flagged": stats(flagged["excess_6m"]),
            "excess_6m_not_flagged": stats(df.loc[~df[g], "excess_6m"]),
        }
    report["gate_evaluation_all_periods"] = gate_eval
    # IC of the score by period
    for name, part in (("dev", dev), ("holdout", hold)):
        ics = [
            g["score"].rank().corr(g["excess_6m"].rank())
            for _, g in part.dropna(subset=["excess_6m"]).groupby("date")
            if len(g) > 20
        ]
        report[f"rank_ic_6m_{name}"] = round(float(np.nanmean(ics)), 3) if ics else None

    # v2 (momentum) rules: selected on dev only; holdout evaluated once.
    report["v2_rules"] = V2_RULES
    report["v2_report"] = {
        "dev": v2_report(dev.dropna(subset=["excess_6m"])),
        "holdout": v2_report(hold.dropna(subset=["excess_6m"])),
    }
    (OUT / "backtest_v2_summary.json").write_text(json.dumps(report, indent=1, default=str))
    hv = report["v2_report"]["holdout"]
    calib = {
        "generated": str(date.today()),
        "method": "point-in-time backtest, Nifty 200, rules chosen on dev, stats on holdout",
        "dev_period": report["dev_period"],
        "holdout_period": report["holdout_period"],
        "rules": V2_RULES,
        "ratings": {
            k: {
                "holdout_excess_6m": hv[k]["excess_6m"],
                "holdout_excess_12m": hv[k]["excess_12m"],
                "holdout_spread_vs_universe_6m": hv[k]["spread_vs_universe_6m"],
            }
            for k in ("BUY", "WATCHLIST", "AVOID")
        },
        "holdout_trades_buy": hv["trades_buy"],
        "caveats": [
            "survivorship: current index constituents (the universe itself beat the Nifty 500)",
            "pledge and macro neutral in backtest",
            "deterministic engine only (no LLM adjustments)",
            "one regime family (2019-2026); momentum can crash in sharp market reversals",
        ],
    }
    (ROOT / "config" / "calibration.json").write_text(json.dumps(calib, indent=1, default=str))
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("observations", "stocks", "chosen_rules", "top5_dev_candidates", "rank_ic_6m_dev", "rank_ic_6m_holdout")
            },
            indent=1,
            default=str,
        )
    )
    return report


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "evaluate"
    if cmd == "collect":
        collect(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        evaluate()
