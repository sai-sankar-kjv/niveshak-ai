"""Survivorship-mitigated, capital-constrained, lot-level after-tax portfolio backtest vs MOMENTUM.NS.

Uses archived historical Nifty 200 constituent CSVs from Wayback (2018-03, 2019-02, 2023-08, 2024-10, 2025-12,
2026-10) so historical rebalance dates include stocks that were later dropped from the Nifty 200. Simulates a real
Rs 10,00,000 portfolio with max 12 positions, 25% sector cap, delivery STT + slippage, and Indian FY (Apr-Mar) FIFO
STCG (20% + 4% cess) / LTCG (12.5% + 4% cess above Rs 1.25 lakh FY exemption), benchmarked against ^CRSLDX,
^CNX200 and MOMENTUM.NS (Nifty 200 Momentum 30 ETF).

Run: uv run python benchmarks/backtest_portfolio.py
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from niveshak.analytics.tax import ltcg_qualifies_date
from niveshak.data.providers import yahoo
from niveshak.data.router import Provider
from niveshak.data.service import get_service

OUT = Path(__file__).parent / "results"
WAYBACK_SNAPSHOTS = [
    (date(2018, 3, 15), "https://web.archive.org/web/20180315id_/https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv"),
    (date(2019, 2, 2), "https://web.archive.org/web/20190202id_/https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv"),
    (date(2023, 8, 3), "https://web.archive.org/web/20230803id_/https://archives.nseindia.com/content/indices/ind_nifty200list.csv"),
    (date(2024, 10, 5), "https://web.archive.org/web/20241005id_/https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv"),
    (date(2025, 12, 31), "https://web.archive.org/web/20251231id_/https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv"),
]


@dataclass
class Lot:
    symbol: str
    industry: str
    qty: int
    cost: float
    buy_date: date
    stop: float


def fy_of(d: date) -> int:
    """Indian Financial Year ending year (Apr 2025 - Mar 2026 -> 2026)."""
    return d.year + 1 if d.month >= 4 else d.year


def fetch_historical_constituents(ds) -> dict[date, dict[str, str]]:
    """Return {snapshot_date: {symbol: industry}} cached in Store (TTL 30 days)."""
    r = ds.router
    r.ttl_hours.setdefault("nifty200_hist", 720)
    out: dict[date, dict[str, str]] = {}
    for snap_d, url in WAYBACK_SNAPSHOTS:
        def _load(u=url):
            df = pd.read_csv(io.StringIO(ds.http.get(u, timeout=25).text))
            df.columns = [c.strip() for c in df.columns]
            sym_col = next(c for c in df.columns if c.lower() == "symbol")
            ind_col = next((c for c in df.columns if "industry" in c.lower()), None)
            return {
                str(row[sym_col]).strip().upper(): (str(row[ind_col]).strip() if ind_col else "Unknown")
                for _, row in df.iterrows()
                if pd.notna(row[sym_col])
            }

        env = r.fetch("nifty200_hist", snap_d.isoformat(), [Provider("wayback_nifty200", _load)])
        if env.ok and len(env.data) >= 100:
            out[snap_d] = env.data
    # Always include current Nifty 200 as latest fallback
    cur = ds.nifty500()
    cur_syms = set(ds.index_members("nifty200"))
    if cur.ok and cur_syms:
        sub = cur.data[cur.data["symbol"].isin(cur_syms)]
        out[date(2026, 10, 9)] = dict(zip(sub["symbol"], sub["industry"], strict=False))
    return dict(sorted(out.items()))


def constituents_for(snapshots: dict[date, dict[str, str]], d: date) -> dict[str, str]:
    prior = [sd for sd in snapshots if sd <= d]
    key = max(prior) if prior else min(snapshots)
    return snapshots[key]


def load_prices(ds, symbols: set[str]) -> dict[str, pd.DataFrame]:
    """Load 10y daily OHLCV for every symbol in the historical union (cached in Store under prices10y)."""
    r = ds.router
    r.ttl_hours.setdefault("prices10y", 720)
    prices: dict[str, pd.DataFrame] = {}
    missing = []
    for sym in sorted(symbols):
        cached = ds.store.get(f"prices10y:{sym}.NS")
        if cached and isinstance(cached.data, pd.DataFrame) and len(cached.data) > 60:
            prices[sym] = cached.data
        else:
            missing.append(sym)
    if missing:
        # Bulk download missing historical/dropped symbols in batches of 50 to avoid Yahoo rate limits.
        import yfinance as yf

        for i in range(0, len(missing), 50):
            batch = missing[i : i + 50]
            tickers = [f"{s}.NS" for s in batch]
            try:
                raw = yf.download(tickers, period="10y", auto_adjust=True, progress=False, group_by="ticker", threads=True)
            except Exception:  # noqa: BLE001
                continue
            for sym in batch:
                tk = f"{sym}.NS"
                try:
                    df = raw[tk] if len(batch) > 1 else raw
                    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                    df = df[~df.index.duplicated(keep="last")]
                    if len(df) >= 60:
                        ds.store.put(f"prices10y:{tk}", "prices10y", "yfinance:bulk10y", df, df.index[-1].date())
                        prices[sym] = df
                except Exception:  # noqa: BLE001 - delisted / unmapped symbol
                    continue
    return prices


def _regime_exposure(bench: pd.Series, d: date, enabled: bool) -> float:
    if not enabled:
        return 1.0
    b = bench[bench.index <= pd.Timestamp(d)]
    if len(b) < 225:
        return 1.0
    s200 = b.rolling(200).mean()
    above = b.iloc[-1] > s200.iloc[-1]
    rising = s200.iloc[-1] > s200.iloc[-22]
    if above and rising:
        return 1.0
    if above:
        return 0.75
    if rising:
        return 0.60
    return 0.35


def _newey_west_t(s: pd.Series, max_lag: int = 1) -> float | None:
    x = s.dropna().values
    n = len(x)
    if n < 3:
        return None
    mu = x.mean()
    e = x - mu
    var = float(np.sum(e * e) / n)
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1 - lag / (max_lag + 1)
        var += 2 * w * float(np.sum(e[lag:] * e[:-lag]) / n)
    return float(mu / np.sqrt(var / n)) if var > 0 else None


class _MarketCache:
    """Fast O(log N) / O(1) point-in-time lookup and cross-variant rebalance stats cache (zero lookahead)."""

    def __init__(self, prices: dict[str, pd.DataFrame], bench: pd.Series):
        import bisect

        self._bisect = bisect.bisect_right
        self.bench = bench
        self.bench_dates = [ts.date() for ts in bench.index]
        self.bench_vals = [float(v) for v in bench.values]
        self.bench_map = dict(zip(self.bench_dates, self.bench_vals, strict=False))
        s200 = bench.rolling(200).mean()
        self.bench_s200_map = {ts.date(): float(v) for ts, v in s200.items() if pd.notna(v)}
        self.bench_w = bench.resample("W-FRI").last().dropna()
        self.bench_w_idx = self.bench_w.index
        self.bench_w_vals = self.bench_w.values

        self.sym_dates: dict[str, list[date]] = {}
        self.sym_close: dict[str, list[float]] = {}
        self.sym_open: dict[str, list[float | None]] = {}
        self.sym_close_map: dict[str, dict[date, float]] = {}
        self.sym_mom: dict[str, list[float | None]] = {}
        self.sym_vol: dict[str, list[float | None]] = {}
        self.sym_s200: dict[str, list[float | None]] = {}
        self.sym_wk_rs: dict[str, tuple[pd.DatetimeIndex, np.ndarray]] = {}
        self.stats_cache: dict[date, dict[str, dict]] = {}

        for sym, df in prices.items():
            if df is None or df.empty:
                continue
            c = df["Close"]
            dts = [ts.date() for ts in df.index]
            cls = [float(v) for v in c.values]
            ops = [float(v) if pd.notna(v) and float(v) > 0 else None for v in df["Open"].values]
            self.sym_dates[sym] = dts
            self.sym_close[sym] = cls
            self.sym_open[sym] = ops
            self.sym_close_map[sym] = dict(zip(dts, cls, strict=False))

            mom_s = (c.shift(21) / c.shift(252) - 1.0) * 100.0
            vol_s = c.pct_change().rolling(252, min_periods=60).std(ddof=1) * math.sqrt(252) * 100.0
            s200_s = c.rolling(200).mean()
            self.sym_mom[sym] = [float(v) if pd.notna(v) else None for v in mom_s.values]
            self.sym_vol[sym] = [float(v) if pd.notna(v) else None for v in vol_s.values]
            self.sym_s200[sym] = [float(v) if pd.notna(v) else None for v in s200_s.values]

            sw = c.resample("W-FRI").last().dropna()
            rs = (sw / self.bench_w).dropna()
            if len(rs) >= 51:
                self.sym_wk_rs[sym] = (rs.index, rs.values.astype(float))

    def px_on(self, sym: str, d: date) -> float | None:
        dts = self.sym_dates.get(sym)
        if not dts:
            return None
        pos = self._bisect(dts, d) - 1
        return self.sym_close[sym][pos] if pos >= 0 else None

    def exact_close(self, sym: str, d: date) -> float | None:
        m = self.sym_close_map.get(sym)
        return m.get(d) if m else None

    def next_open(self, sym: str, signal_d: date, fallback: float) -> tuple[float, date]:
        dts = self.sym_dates.get(sym)
        if not dts:
            return fallback, signal_d
        pos = self._bisect(dts, signal_d)
        if pos >= len(dts):
            return fallback, signal_d
        op = self.sym_open[sym][pos]
        return (op if op is not None else self.sym_close[sym][pos]), dts[pos]

    def stats_for(self, d: date, snapshots: dict[date, dict[str, str]]) -> dict[str, dict]:
        cached = self.stats_cache.get(d)
        if cached is not None:
            return cached
        uni = constituents_for(snapshots, d)
        ts = pd.Timestamp(d)
        # Current week's Friday label; any weekly bar strictly before it is a completed past week (zero lookahead).
        cur_wk_end = ts.to_period("W-FRI").end_time.normalize()
        b_pos = self._bisect(self.bench_dates, d) - 1
        b_px = self.bench_vals[b_pos] if b_pos >= 0 else None
        out: dict[str, dict] = {}
        for sym, ind in uni.items():
            dts = self.sym_dates.get(sym)
            if not dts:
                continue
            pos = self._bisect(dts, d) - 1
            if pos < 253:
                continue
            mom = self.sym_mom[sym][pos]
            s200 = self.sym_s200[sym][pos]
            if mom is None or s200 is None:
                continue
            px = self.sym_close[sym][pos]
            vol = self.sym_vol[sym][pos]
            mrs = None
            wk_pair = self.sym_wk_rs.get(sym)
            if wk_pair is not None and b_px and b_px > 0:
                wk_idx, wk_vals = wk_pair
                cut = int(wk_idx.searchsorted(cur_wk_end, side="left"))
                if cut >= 51:
                    cur_rs = px / b_px
                    tail51 = wk_vals[cut - 51 : cut]
                    mean52 = (float(tail51.sum()) + cur_rs) / 52.0
                    if mean52 > 0:
                        mrs = float((cur_rs / mean52 - 1.0) * 100.0)
            stop = max(px * 0.75, min(px * 0.94, s200)) if s200 < px else px * 0.80
            out[sym] = {
                "industry": ind,
                "price": px,
                "mom": mom,
                "vol_adj": (mom / vol) if vol and vol > 0 else mom / 30.0,
                "mrs": mrs,
                "stop": stop,
            }
        self.stats_cache[d] = out
        return out


def simulate_portfolio(
    prices: dict[str, pd.DataFrame],
    bench: pd.Series,
    snapshots: dict[date, dict[str, str]],
    dates: list[date],
    *,
    market: _MarketCache | None = None,
    rank_by: str = "momentum",       # "momentum" | "vol_adj"
    regime_throttle: bool = False,
    ltcg_hysteresis: bool = False,
    max_positions: int = 12,
    max_sector_pct: float = 0.25,
    max_pos_pct: float = 0.10,
    max_single_share_pct: float = 0.25,
    initial_capital: float = 1_000_000.0,
    one_way_cost: float = 0.0023,    # 0.10% STT + 0.03% other + 0.10% slippage each side (0.46% round-trip)
    flat_brokerage: float = 0.0,     # Rs 20/order on MegaBull
    midweek_stop_breach_pct: float | None = None,  # e.g. 5.0 -> sell midweek if close >5% below stop
    trim_above_cap: bool = False,    # trim existing BUY winners back to max_pos_pct on rebalance
    t1_open_exec: bool = False,      # execute T0 close decisions at T+1 Open
    max_gap_pct: float | None = None,  # skip buys whose T+1 Open exceeds T0 Close by > max_gap_pct %
    drawdown_pause_pct: float | None = None,  # pause new buys when daily NAV falls >= N% from daily peak
    exit_rank_pct_min: float = 80.0,  # exit existing holdings when momentum percentile drops below this (80 = BUY cutoff)
) -> dict:
    """Lot-level FIFO Indian tax & cost portfolio simulation with exact daily mark-to-market NAV."""
    mc = market or _MarketCache(prices, bench)
    cash = initial_capital
    lots: list[Lot] = []
    cur_fy = fy_of(dates[0])
    fy_stcg = 0.0
    fy_ltcg = 0.0
    total_tax = 0.0
    total_costs = 0.0
    total_traded = 0.0
    rebal_nav_series: dict[date, float] = {}
    daily_nav_series: dict[date, float] = {}
    stcg_exits = ltcg_exits = 0
    order_count = 0
    skipped_gap_buys = 0
    pause_triggers = 0
    buys_paused = False
    peak_daily_nav = initial_capital

    def px_on(sym: str, d: date) -> float | None:
        return mc.px_on(sym, d)

    def exec_px_after(sym: str, signal_d: date, fallback: float) -> tuple[float, date]:
        if not t1_open_exec:
            return fallback, signal_d
        return mc.next_open(sym, signal_d, fallback)

    def mark_nav(d: date) -> float:
        return cash + sum(lot.qty * (px_on(lot.symbol, d) or lot.cost) for lot in lots)

    stt_rate = 0.001  # NSE delivery STT (non-deductible from capital gains under Income-tax Act 2025)
    deductible_one_way = max(0.0, one_way_cost - stt_rate)

    def sell_lot(lot: Lot, exit_px: float, exit_d: date, *, charge_flat_order: bool = True):
        nonlocal cash, fy_stcg, fy_ltcg, total_costs, total_traded, stcg_exits, ltcg_exits, order_count
        gross_val = lot.qty * exit_px
        brokerage = flat_brokerage if charge_flat_order else 0.0
        cost = gross_val * one_way_cost + brokerage
        cash += gross_val - cost
        total_costs += cost
        total_traded += gross_val
        if charge_flat_order:
            order_count += 1
        # Only non-STT transfer expenses, slippage, and brokerage reduce taxable gain (STT is not deductible).
        deductible = (lot.qty * lot.cost + gross_val) * deductible_one_way + brokerage
        gain = (exit_px - lot.cost) * lot.qty - deductible
        if exit_d >= ltcg_qualifies_date(lot.buy_date):
            fy_ltcg += gain
            ltcg_exits += 1
        else:
            fy_stcg += gain
            stcg_exits += 1

    def sell_symbol_lots(sym_lots: list[Lot], exit_px: float, exit_d: date):
        for idx, lot in enumerate(sym_lots):
            sell_lot(lot, exit_px, exit_d, charge_flat_order=(idx == 0))

    def settle_fy_tax(settle_d: date):
        nonlocal cash, fy_stcg, fy_ltcg, total_tax, lots
        net_st, net_lt = fy_stcg, fy_ltcg
        if net_st < 0 and net_lt > 0:
            net_lt = max(0.0, net_lt + net_st)
            net_st = 0.0
        tax_due = 0.0
        if net_st > 0:
            tax_due += net_st * 0.20 * 1.04
        if net_lt > 125_000:
            tax_due += (net_lt - 125_000) * 0.125 * 1.04
        fy_stcg = fy_ltcg = 0.0
        if tax_due <= 0:
            return
        if cash < tax_due and lots:
            still: list[Lot] = []
            for lot in lots:
                if cash >= tax_due:
                    still.append(lot)
                    continue
                px = px_on(lot.symbol, settle_d) or lot.cost
                shortfall = tax_due - cash
                net_per_sh = max(px * (1.0 - one_way_cost), 1e-6)
                sell_q = min(lot.qty, max(1, math.ceil(shortfall / net_per_sh)))
                if sell_q == lot.qty:
                    sell_lot(lot, px, settle_d)
                else:
                    sell_lot(Lot(lot.symbol, lot.industry, sell_q, lot.cost, lot.buy_date, lot.stop), px, settle_d)
                    still.append(Lot(lot.symbol, lot.industry, lot.qty - sell_q, lot.cost, lot.buy_date, lot.stop))
            lots = still
        paid = min(cash, tax_due) if cash >= 0 else 0.0
        cash = max(0.0, cash - tax_due)
        total_tax += paid

    all_days = bench.index[(bench.index >= pd.Timestamp(dates[0])) & (bench.index <= pd.Timestamp(dates[-1]))]
    # Precompute last trading day of each W-FRI calendar week across the window
    wk_end_set = set(all_days.to_series().groupby(all_days.to_period("W-FRI")).last().values)

    def update_daily_dd(day_d: date, cur_nav: float):
        nonlocal peak_daily_nav, buys_paused, pause_triggers
        if cur_nav > peak_daily_nav:
            peak_daily_nav = cur_nav
        if drawdown_pause_pct is None or peak_daily_nav <= 0:
            return
        dd = (cur_nav / peak_daily_nav - 1.0) * 100.0
        if not buys_paused and dd <= -drawdown_pause_pct:
            buys_paused = True
            pause_triggers += 1
        elif buys_paused:
            # Resume buys once Nifty 500 closes back above its 200-DMA (systematic stand-in for manual resume)
            b_val = mc.bench_map.get(day_d)
            s2_val = mc.bench_s200_map.get(day_d)
            if b_val is not None and s2_val is not None and b_val > s2_val:
                buys_paused = False
                peak_daily_nav = cur_nav

    for i, d in enumerate(dates):
        # 1. Daily stop checks, daily mark-to-market NAV, and FY tax boundary between dates[i-1] and d
        if i > 0:
            prev_ts, cur_ts = pd.Timestamp(dates[i - 1]), pd.Timestamp(d)
            win_days = all_days[(all_days > prev_ts) & (all_days <= cur_ts)]
            for day_ts in win_days:
                day_d = day_ts.date()
                if fy_of(day_d) != cur_fy:
                    settle_fy_tax(day_d)
                    cur_fy = fy_of(day_d)
                if lots:
                    is_wk_end = day_ts in wk_end_set
                    by_sym_lots: dict[str, list[Lot]] = {}
                    for lot in lots:
                        by_sym_lots.setdefault(lot.symbol, []).append(lot)
                    still: list[Lot] = []
                    for sym, sym_lots in by_sym_lots.items():
                        cl = mc.exact_close(sym, day_d)
                        if cl is None:
                            still.extend(sym_lots)
                            continue
                        stop_px = max(lt.stop for lt in sym_lots)
                        hit_wk = is_wk_end and cl < stop_px
                        hit_mid = (
                            not is_wk_end
                            and midweek_stop_breach_pct is not None
                            and cl < stop_px * (1.0 - midweek_stop_breach_pct / 100.0)
                        )
                        if hit_wk or hit_mid:
                            ex_px, ex_d = exec_px_after(sym, day_d, cl)
                            sell_symbol_lots(sym_lots, ex_px, ex_d)
                        else:
                            still.extend(sym_lots)
                    lots = still
                dnav = mark_nav(day_d)
                daily_nav_series[day_d] = dnav
                update_daily_dd(day_d, dnav)

        # Settle FY taxes when crossing April 1 (in case d had no prior daily step)
        if fy_of(d) != cur_fy:
            settle_fy_tax(d)
            cur_fy = fy_of(d)

        # 2. Mark portfolio to market on date d
        nav = mark_nav(d)
        rebal_nav_series[d] = nav
        daily_nav_series.setdefault(d, nav)
        if i == 0:
            update_daily_dd(d, nav)
        if i == len(dates) - 1:
            break

        # 3. Compute cross-sectional 12-1 momentum & Mansfield RS over PIT constituents (cached across variants)
        stats = mc.stats_for(d, snapshots)
        if len(stats) < 30:
            continue
        moms = pd.Series({k: v["mom"] for k, v in stats.items()})
        pcts = moms.rank(pct=True) * 100
        buys = {k for k, v in stats.items() if pcts[k] >= 80.0 and (v["mrs"] or 0) > 0}
        hold_ok = {k for k, v in stats.items() if pcts[k] >= exit_rank_pct_min and (v["mrs"] or 0) > 0}

        # 4. Exit holdings that fell out of BUY/hold_ok (missing rank never triggers an exit!)
        by_sym_lots = {}
        for lot in lots:
            by_sym_lots.setdefault(lot.symbol, []).append(lot)
        kept: list[Lot] = []
        for sym, sym_lots in by_sym_lots.items():
            px = px_on(sym, d) or sym_lots[0].cost
            if sym not in stats:
                # Missing data / rank never causes a sell
                kept.extend(sym_lots)
                continue
            if sym in buys or sym in hold_ok:
                new_stop = stats[sym]["stop"]
                for lot in sym_lots:
                    lot.stop = max(lot.stop, new_stop)
                kept.extend(sym_lots)
                continue
            if ltcg_hysteresis and pcts.get(sym, 0.0) >= 60.0:
                hold_ltcg = False
                for lot in sym_lots:
                    rem = (ltcg_qualifies_date(lot.buy_date) - d).days
                    if px > lot.cost and 0 < rem <= 90:
                        hold_ltcg = True
                        break
                if hold_ltcg:
                    kept.extend(sym_lots)
                    continue
            ex_px, ex_d = exec_px_after(sym, d, px)
            sell_symbol_lots(sym_lots, ex_px, ex_d)
        lots = kept

        # 4b. Optional 10% TRIM of winners that grew above max_pos_pct (matches allocate() TRIM behavior)
        if trim_above_cap and lots:
            cur_nav_pre = mark_nav(d)
            cap_amt = cur_nav_pre * max_pos_pct
            by_sym_lots = {}
            for lot in lots:
                by_sym_lots.setdefault(lot.symbol, []).append(lot)
            trimmed: list[Lot] = []
            for sym, sym_lots in by_sym_lots.items():
                px = px_on(sym, d) or sym_lots[0].cost
                tot_q = sum(lt.qty for lt in sym_lots)
                if tot_q > 1 and tot_q * px > cap_amt:
                    tgt_q = max(1, math.floor(cap_amt / px))
                    cut_q = tot_q - tgt_q
                    if cut_q > 0:
                        ex_px, ex_d = exec_px_after(sym, d, px)
                        rem_cut = cut_q
                        first_chunk = True
                        for lot in sorted(sym_lots, key=lambda x: x.buy_date):
                            if rem_cut <= 0:
                                trimmed.append(lot)
                                continue
                            take = min(lot.qty, rem_cut)
                            if take == lot.qty:
                                sell_lot(lot, ex_px, ex_d, charge_flat_order=first_chunk)
                            else:
                                sell_lot(
                                    Lot(lot.symbol, lot.industry, take, lot.cost, lot.buy_date, lot.stop),
                                    ex_px, ex_d, charge_flat_order=first_chunk,
                                )
                                trimmed.append(Lot(lot.symbol, lot.industry, lot.qty - take, lot.cost, lot.buy_date, lot.stop))
                            first_chunk = False
                            rem_cut -= take
                        continue
                trimmed.extend(sym_lots)
            lots = trimmed

        # 5. Allocate remaining deployable equity budget into top-ranked BUYs under sector & position caps
        nav = mark_nav(d)
        target_eq = nav * _regime_exposure(bench, d, regime_throttle)
        held_syms = {lot.symbol for lot in lots}
        sec_used: dict[str, float] = {}
        cur_eq = 0.0
        for lot in lots:
            v = lot.qty * (px_on(lot.symbol, d) or lot.cost)
            sec_used[lot.industry] = sec_used.get(lot.industry, 0.0) + v
            cur_eq += v

        # Trim oldest lots if bear-regime cash throttle requires de-risking
        if cur_eq > target_eq * 1.05 and lots:
            for lot in list(lots):
                if cur_eq <= target_eq:
                    break
                px = px_on(lot.symbol, d) or lot.cost
                v = lot.qty * px
                ex_px, ex_d = exec_px_after(lot.symbol, d, px)
                sell_lot(lot, ex_px, ex_d)
                lots.remove(lot)
                sec_used[lot.industry] = max(0.0, sec_used.get(lot.industry, 0.0) - v)
                cur_eq -= v
                held_syms = {x.symbol for x in lots}

        if buys_paused:
            continue

        key_field = "vol_adj" if rank_by == "vol_adj" else "mom"
        ranked = sorted([s for s in buys if s not in held_syms], key=lambda s: stats[s][key_field], reverse=True)
        slots = max(0, max_positions - len(held_syms))
        max_sec_amt = nav * max_sector_pct
        max_pos_amt = nav * max_pos_pct
        max_one_sh_amt = nav * max_single_share_pct
        for sym in ranked:
            if slots <= 0:
                break
            room_eq = min(max(0.0, (cash - flat_brokerage) / (1 + one_way_cost)), target_eq - cur_eq)
            if room_eq < nav * 0.03:
                break
            st = stats[sym]
            sec_room = max(0.0, max_sec_amt - sec_used.get(st["industry"], 0.0))
            budget = min(max_pos_amt, sec_room, room_eq, target_eq / max_positions)
            t0_px = st["price"]
            buy_px, buy_d = exec_px_after(sym, d, t0_px)
            if max_gap_pct is not None and t0_px > 0 and ((buy_px / t0_px - 1.0) * 100.0) > max_gap_pct:
                skipped_gap_buys += 1
                continue
            qty = math.floor(budget / buy_px)
            if qty == 0 and buy_px <= min(max_one_sh_amt, sec_room, room_eq):
                qty = 1
            if qty <= 0 or qty * buy_px < nav * 0.03:
                continue
            val = qty * buy_px
            cost = val * one_way_cost + flat_brokerage
            if val + cost > cash:
                qty = math.floor(max(0.0, cash - flat_brokerage) / (buy_px * (1 + one_way_cost)))
                if qty <= 0 or qty * buy_px < nav * 0.03:
                    continue
                val = qty * buy_px
                cost = val * one_way_cost + flat_brokerage
            cash -= val + cost
            total_costs += cost
            total_traded += val
            order_count += 1
            lots.append(Lot(sym, st["industry"], qty, buy_px, buy_d, st["stop"]))
            sec_used[st["industry"]] = sec_used.get(st["industry"], 0.0) + val
            cur_eq += val
            slots -= 1

    # Liquidate remaining open lots at final date and settle final FY taxes so active vs passive ETF are apples-to-apples.
    end_d = dates[-1]
    pre_liq_nav = rebal_nav_series[end_d]
    by_sym_lots = {}
    for lot in lots:
        by_sym_lots.setdefault(lot.symbol, []).append(lot)
    for sym, sym_lots in by_sym_lots.items():
        sell_symbol_lots(sym_lots, px_on(sym, end_d) or sym_lots[0].cost, end_d)
    lots = []
    settle_fy_tax(end_d)
    rebal_nav_series[end_d] = cash
    daily_nav_series[end_d] = cash

    nav_s = pd.Series(rebal_nav_series).sort_index()
    d_nav_s = pd.Series(daily_nav_series).sort_index()
    p_rets = nav_s.pct_change().dropna()
    years = max((nav_s.index[-1] - nav_s.index[0]).days / 365.25, 0.25)
    periods_per_yr = max(1.0, len(p_rets) / years)
    cagr = ((nav_s.iloc[-1] / nav_s.iloc[0]) ** (1 / years) - 1) * 100
    rebal_max_dd = float(((nav_s / nav_s.cummax()) - 1).min() * 100)
    daily_max_dd = float(((d_nav_s / d_nav_s.cummax()) - 1).min() * 100)
    sharpe = (
        float((p_rets.mean() - 0.065 / periods_per_yr) / p_rets.std(ddof=1) * math.sqrt(periods_per_yr))
        if len(p_rets) > 2 and p_rets.std(ddof=1) > 0
        else None
    )
    ann_turnover = (total_traded / 2 / float(d_nav_s.mean())) / years * 100 if d_nav_s.mean() > 0 else 0.0
    return {
        "final_nav": round(float(nav_s.iloc[-1]), 0),
        "pre_liquidation_nav": round(float(pre_liq_nav), 0),
        "total_return_pct": round(float((nav_s.iloc[-1] / nav_s.iloc[0] - 1) * 100), 1),
        "net_cagr_pct": round(float(cagr), 2),
        "max_drawdown_pct": round(rebal_max_dd, 1),
        "daily_max_drawdown_pct": round(daily_max_dd, 1),
        "sharpe": round(sharpe, 2) if sharpe is not None else None,
        "annual_turnover_pct": round(float(ann_turnover), 1),
        "total_tax_paid_rs": round(float(total_tax), 0),
        "total_costs_rs": round(float(total_costs), 0),
        "orders": order_count,
        "stcg_exits": stcg_exits,
        "ltcg_exits": ltcg_exits,
        "skipped_gap_buys": skipped_gap_buys,
        "pause_triggers": pause_triggers,
        "q_rets": p_rets,
        "daily_nav": d_nav_s,
    }


def benchmark_stats(
    series: pd.Series,
    dates: list[date],
    apply_exit_ltcg: bool = True,
    initial_capital: float = 1_000_000.0,
) -> dict:
    vals = {}
    for d in dates:
        sub = series[series.index <= pd.Timestamp(d)]
        if not sub.empty:
            vals[d] = float(sub.iloc[-1])
    s = pd.Series(vals).sort_index()
    if len(s) < 3 or (s.index[0] - dates[0]).days > 30:
        return {"unavailable": True}
    gross_ret = s.iloc[-1] / s.iloc[0] - 1
    # Passive ETF/index fund pays 0 internal tax; only 12.5%+4% LTCG on final exit (above Rs 1.25L FY exemption)
    if apply_exit_ltcg and gross_ret > 0:
        gain = initial_capital * gross_ret
        tax_due = max(0.0, gain - 125_000.0) * 0.125 * 1.04
        net_end = initial_capital + gain - tax_due
    else:
        net_end = initial_capital * (1 + gross_ret)
    years = max((s.index[-1] - s.index[0]).days / 365.25, 0.25)
    p_rets = s.pct_change().dropna()
    periods_per_yr = max(1.0, len(p_rets) / years)
    sharpe = (
        float((p_rets.mean() - 0.065 / periods_per_yr) / p_rets.std(ddof=1) * math.sqrt(periods_per_yr))
        if len(p_rets) > 2 and p_rets.std(ddof=1) > 0
        else None
    )
    daily_win = series[(series.index >= pd.Timestamp(dates[0])) & (series.index <= pd.Timestamp(dates[-1]))]
    daily_dd = float(((daily_win / daily_win.cummax()) - 1).min() * 100) if not daily_win.empty else None
    return {
        "gross_cagr_pct": round(float(((1 + gross_ret) ** (1 / years) - 1) * 100), 2),
        "net_cagr_pct": round(float(((net_end / initial_capital) ** (1 / years) - 1) * 100), 2),
        "total_return_pct": round(float(gross_ret * 100), 1),
        "max_drawdown_pct": round(float(((s / s.cummax()) - 1).min() * 100), 1),
        "daily_max_drawdown_pct": round(daily_dd, 1) if daily_dd is not None else None,
        "sharpe": round(sharpe, 2) if sharpe is not None else None,
        "q_rets": p_rets,
    }


def _offset_rebalance_dates(bench: pd.Series, start: str, end: str, cadence: str, offset_days: int) -> list[date]:
    """Build monthly or quarterly rebalance date list shifted by `offset_days` trading days within each period."""
    idx = bench.index[(bench.index >= pd.Timestamp(start)) & (bench.index <= pd.Timestamp(end))]
    if idx.empty:
        return []
    freq = "M" if cadence == "monthly" else "Q"
    out: list[date] = []
    for _, grp in idx.to_series().groupby(idx.to_period(freq)):
        pos = min(offset_days, len(grp) - 1)
        out.append(grp.iloc[pos].date())
    last_d = idx[-1].date()
    if out and out[-1] < last_d:
        out.append(last_d)
    return sorted(dict.fromkeys(out))


def _rolling_180d_win_rate(daily_nav: pd.Series, bench: pd.Series) -> float | None:
    """Fraction of 180-calendar-day windows where portfolio beat benchmark."""
    if len(daily_nav) < 130:
        return None
    nav_ts = daily_nav.copy()
    nav_ts.index = pd.to_datetime(nav_ts.index)
    aligned_b = bench.reindex(nav_ts.index, method="ffill").dropna()
    common = nav_ts.index.intersection(aligned_b.index)
    if len(common) < 130:
        return None
    nav_c = nav_ts.loc[common]
    b_c = aligned_b.loc[common]
    wins = total = 0
    for i, d0 in enumerate(common):
        target = d0 + pd.Timedelta(days=180)
        j = common.searchsorted(target)
        if j >= len(common):
            break
        p_ret = nav_c.iloc[j] / nav_c.iloc[i] - 1.0
        b_ret = b_c.iloc[j] / b_c.iloc[i] - 1.0
        total += 1
        if p_ret > b_ret:
            wins += 1
    return round(wins / total * 100.0, 1) if total > 0 else None


def run_swarm_variants(initial_capital: float = 500_000.0, flat_brokerage: float = 20.0) -> dict:
    """Step 1 decision matrix: multi-start-date daily-DD evaluation of monthly/quarterly and optional swarm rules."""
    ds = get_service()
    snapshots = fetch_historical_constituents(ds)
    all_syms = {sym for snap in snapshots.values() for sym in snap}
    prices = load_prices(ds, all_syms)
    bench = ds.router.fetch(
        "prices10y", yahoo.NIFTY500, [Provider("yfinance", lambda: yahoo.history(yahoo.NIFTY500, "10y"))]
    ).data["Close"]
    mom30 = ds.router.fetch(
        "prices10y", "MOMENTUM.NS", [Provider("yfinance", lambda: yahoo.history("MOMENTUM.NS", "10y"))]
    ).data["Close"]
    mc = _MarketCache(prices, bench)

    common = dict(
        market=mc,
        initial_capital=initial_capital,
        flat_brokerage=flat_brokerage,
        t1_open_exec=True,
        rank_by="momentum",
        regime_throttle=False,
        ltcg_hysteresis=False,
    )
    variants: dict[str, tuple[str, dict]] = {
        "quarterly_base": ("quarterly", dict(common)),
        "monthly_base": ("monthly", dict(common)),
        "monthly_midweek_stop5": ("monthly", dict(common, midweek_stop_breach_pct=5.0)),
        "monthly_trim10": ("monthly", dict(common, trim_above_cap=True)),
        "monthly_gap_skip3": ("monthly", dict(common, max_gap_pct=3.0)),
        "monthly_dd_pause20": ("monthly", dict(common, drawdown_pause_pct=20.0)),
        "monthly_dd_pause25": ("monthly", dict(common, drawdown_pause_pct=25.0)),
        "monthly_dd_pause30": ("monthly", dict(common, drawdown_pause_pct=30.0)),
        "monthly_rank_buffer60": ("monthly", dict(common, exit_rank_pct_min=60.0)),
    }
    offsets_map = {"monthly": [0, 4, 8, 12, 16], "quarterly": [0, 12, 24, 36, 48]}
    windows = (("dev_2019_2022", "2019-06-01", "2022-12-31"), ("holdout_2023_2026", "2023-03-01", "2026-03-31"))

    report: dict = {
        "initial_capital": initial_capital,
        "flat_brokerage_rs": flat_brokerage,
        "t1_open_exec": True,
        "caveats": [
            f"{len(all_syms) - len(prices)} of {len(all_syms)} historical Nifty 200 symbols lack price data "
            "(delisted/missing) — results are flattering.",
            "Nifty 500 (^CRSLDX) is a price index excluding dividends (~1.2-1.5%/yr drag vs TRI).",
        ],
        "periods": {},
    }
    for pname, start_s, end_s in windows:
        period_out: dict = {"variants": {}}
        for vname, (cadence, kw) in variants.items():
            runs = []
            for off in offsets_map[cadence]:
                dts = _offset_rebalance_dates(bench, start_s, end_s, cadence, off)
                if len(dts) < 4:
                    continue
                b_n500 = benchmark_stats(bench, dts, initial_capital=initial_capital)
                b_m30 = benchmark_stats(mom30, dts, initial_capital=initial_capital)
                res = simulate_portfolio(prices, bench, snapshots, dts, **kw)
                d_nav = res.pop("daily_nav")
                res.pop("q_rets", None)
                win180 = _rolling_180d_win_rate(d_nav, bench)
                runs.append({
                    "offset": off,
                    "net_cagr_pct": res["net_cagr_pct"],
                    "vs_n500_cagr_pp": round(res["net_cagr_pct"] - b_n500["net_cagr_pct"], 2),
                    "vs_mom30_cagr_pp": (
                        round(res["net_cagr_pct"] - b_m30["net_cagr_pct"], 2) if not b_m30.get("unavailable") else None
                    ),
                    "n500_net_cagr_pct": b_n500["net_cagr_pct"],
                    "mom30_net_cagr_pct": b_m30.get("net_cagr_pct"),
                    "daily_max_dd_pct": res["daily_max_drawdown_pct"],
                    "rebal_max_dd_pct": res["max_drawdown_pct"],
                    "turnover_pct": res["annual_turnover_pct"],
                    "stcg_exits": res["stcg_exits"],
                    "ltcg_exits": res["ltcg_exits"],
                    "total_tax_rs": res["total_tax_paid_rs"],
                    "total_costs_rs": res["total_costs_rs"],
                    "orders": res["orders"],
                    "skipped_gap_buys": res["skipped_gap_buys"],
                    "pause_triggers": res["pause_triggers"],
                    "win_180d_vs_n500_pct": win180,
                })
            def _avg(key: str, rows: list[dict] = runs) -> float | None:
                vals = [r[key] for r in rows if r[key] is not None]
                return round(float(np.mean(vals)), 2) if vals else None

            def _rng(key: str, rows: list[dict] = runs) -> list[float] | None:
                vals = [r[key] for r in rows if r[key] is not None]
                return [min(vals), max(vals)] if vals else None

            period_out["variants"][vname] = {
                "cadence": cadence,
                "runs": len(runs),
                "mean_net_cagr_pct": _avg("net_cagr_pct"),
                "cagr_range_pct": _rng("net_cagr_pct"),
                "mean_vs_n500_pp": _avg("vs_n500_cagr_pp"),
                "vs_n500_range_pp": _rng("vs_n500_cagr_pp"),
                "mean_vs_mom30_pp": _avg("vs_mom30_cagr_pp"),
                "vs_mom30_range_pp": _rng("vs_mom30_cagr_pp"),
                "mean_daily_max_dd_pct": _avg("daily_max_dd_pct"),
                "worst_daily_max_dd_pct": min(r["daily_max_dd_pct"] for r in runs),
                "mean_rebal_max_dd_pct": _avg("rebal_max_dd_pct"),
                "mean_turnover_pct": _avg("turnover_pct"),
                "mean_stcg_exits": _avg("stcg_exits"),
                "mean_ltcg_exits": _avg("ltcg_exits"),
                "mean_tax_rs": _avg("total_tax_rs"),
                "mean_costs_rs": _avg("total_costs_rs"),
                "mean_orders": _avg("orders"),
                "mean_skipped_gap": _avg("skipped_gap_buys"),
                "mean_pause_triggers": _avg("pause_triggers"),
                "mean_win_180d_vs_n500_pct": _avg("win_180d_vs_n500_pct"),
            }
        report["periods"][pname] = period_out

    OUT.mkdir(exist_ok=True)
    (OUT / "backtest_swarm_variants.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def run() -> dict:
    ds = get_service()
    snapshots = fetch_historical_constituents(ds)
    all_syms = {sym for snap in snapshots.values() for sym in snap}
    prices = load_prices(ds, all_syms)
    bench = ds.router.fetch(
        "prices10y", yahoo.NIFTY500, [Provider("yfinance", lambda: yahoo.history(yahoo.NIFTY500, "10y"))]
    ).data["Close"]
    n200_idx = ds.router.fetch(
        "prices10y", "^CNX200", [Provider("yfinance", lambda: yahoo.history("^CNX200", "10y"))]
    ).data["Close"]
    mom30 = ds.router.fetch(
        "prices10y", "MOMENTUM.NS", [Provider("yfinance", lambda: yahoo.history("MOMENTUM.NS", "10y"))]
    ).data["Close"]

    dev_dates = [d.date() for d in pd.date_range("2019-06-30", "2022-12-31", freq="QE")]
    hold_dates = [d.date() for d in pd.date_range("2023-03-31", "2026-03-31", freq="QE")]
    strategies = {
        "momentum_v2": dict(rank_by="momentum", regime_throttle=False, ltcg_hysteresis=False),
        "vol_adj_momentum": dict(rank_by="vol_adj", regime_throttle=False, ltcg_hysteresis=False),
        "regime_throttled": dict(rank_by="momentum", regime_throttle=True, ltcg_hysteresis=False),
        "ltcg_hysteresis": dict(rank_by="vol_adj", regime_throttle=False, ltcg_hysteresis=True),
        "combined_p2": dict(rank_by="vol_adj", regime_throttle=True, ltcg_hysteresis=True),
    }

    report: dict = {
        "snapshots_used": {str(k): len(v) for k, v in snapshots.items()},
        "unique_historical_symbols": len(all_syms),
        "symbols_with_price_data": len(prices),
        "symbols_missing_delisted": len(all_syms) - len(prices),
        "periods": {},
    }
    for pname, dts in (("dev_2019_2022", dev_dates), ("holdout_2023_2026", hold_dates)):
        b_n500 = benchmark_stats(bench, dts)
        b_n200 = benchmark_stats(n200_idx, dts)
        b_mom30 = benchmark_stats(mom30, dts)
        period_out: dict = {
            "benchmarks": {
                "nifty500": {k: v for k, v in b_n500.items() if k != "q_rets"},
                "nifty200": {k: v for k, v in b_n200.items() if k != "q_rets"},
                "MOMENTUM.NS": {k: v for k, v in b_mom30.items() if k != "q_rets"},
            },
            "strategies": {},
        }
        for sname, kw in strategies.items():
            res = simulate_portfolio(prices, bench, snapshots, dts, **kw)
            q_r = res.pop("q_rets")
            res.pop("daily_nav", None)
            if "q_rets" in b_n500:
                sp = (q_r - b_n500["q_rets"]).dropna() * 100
                res["vs_nifty500_qtr_pp"] = round(float(sp.mean()), 2) if len(sp) else None
                res["vs_nifty500_nw_t"] = round(_newey_west_t(sp, 1) or 0.0, 2) if len(sp) >= 3 else None
            if "q_rets" in b_mom30:
                sp_m = (q_r - b_mom30["q_rets"]).dropna() * 100
                res["vs_mom30_qtr_pp"] = round(float(sp_m.mean()), 2) if len(sp_m) else None
                res["vs_mom30_nw_t"] = round(_newey_west_t(sp_m, 1) or 0.0, 2) if len(sp_m) >= 3 else None
            period_out["strategies"][sname] = res
        report["periods"][pname] = period_out

    OUT.mkdir(exist_ok=True)
    (OUT / "backtest_portfolio_summary.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return report


def _print_swarm_table(report: dict) -> None:
    cap, brok = report["initial_capital"], report["flat_brokerage_rs"]
    print(f"\n=== Swarm Variants Backtest (Rs {cap:,.0f}, Rs {brok:.0f}/order, T+1 Open) ===")
    for c in report["caveats"]:
        print(f"  CAVEAT: {c}")
    for pname, pdata in report["periods"].items():
        print(f"\n--- {pname} ---")
        hdr = (
            f"{'Variant':<24} {'CAGR%':>7} {'vsN500':>8} {'RangeN500':>15} {'vsMOM30':>8} "
            f"{'DailyDD':>8} {'WorstDD':>8} {'Turn%':>7} {'ST/LT':>7} {'Pause':>5} {'180dW%':>6}"
        )
        print(hdr)
        print("-" * len(hdr))
        for vname, v in pdata["variants"].items():
            rng = f"[{v['vs_n500_range_pp'][0]:+.1f},{v['vs_n500_range_pp'][1]:+.1f}]" if v["vs_n500_range_pp"] else "-"
            m30 = f"{v['mean_vs_mom30_pp']:+.2f}" if v["mean_vs_mom30_pp"] is not None else "n/a"
            stlt = f"{v['mean_stcg_exits']:.0f}/{v['mean_ltcg_exits']:.0f}"
            w180 = f"{v['mean_win_180d_vs_n500_pct']:.0f}%" if v["mean_win_180d_vs_n500_pct"] is not None else "-"
            print(
                f"{vname:<24} {v['mean_net_cagr_pct']:>6.2f}% {v['mean_vs_n500_pp']:>+7.2f} {rng:>15} "
                f"{m30:>8} {v['mean_daily_max_dd_pct']:>7.1f}% {v['worst_daily_max_dd_pct']:>7.1f}% "
                f"{v['mean_turnover_pct']:>6.0f}% {stlt:>7} {v['mean_pause_triggers']:>5.1f} {w180:>6}"
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Niveshak portfolio backtest")
    parser.add_argument("--swarm-variants", action="store_true", help="Run multi-start-date Rs 5L swarm rule matrix")
    parser.add_argument("--capital", type=float, default=500_000.0)
    parser.add_argument("--brokerage", type=float, default=20.0)
    args = parser.parse_args()
    if args.swarm_variants:
        rep = run_swarm_variants(initial_capital=args.capital, flat_brokerage=args.brokerage)
        _print_swarm_table(rep)
    else:
        run()
