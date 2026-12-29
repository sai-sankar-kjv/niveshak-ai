"""2019-22 (dev) and 2023-26 (holdout) chart entry & stop rule backtest gate for Explorer.

Evaluates whether `pullback` or `breakout` entry rules beat `buy_now` (T+1 Open) AND whether daily EOD stops beat
weekly-close stops across momentum candidates. Any entry rule failing to beat `buy_now` in BOTH dev and holdout is
disabled in `sandbox/explorer/config.yaml`.

Run:
    uv run python -m sandbox.explorer.backtest_charts
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from niveshak.data.http import HttpClient
from sandbox.explorer.chart import analyze_chart, build_chart_plan

OUT_PATH = Path(__file__).parent / "chart_backtest_results.json"

DEV_START, DEV_END = date(2019, 6, 1), date(2022, 12, 31)
HOLD_START, HOLD_END = date(2023, 1, 1), date(2026, 3, 31)


@dataclass
class TradeOutcome:
    symbol: str
    signal_date: date
    filled: bool
    ret_pct: float | None = None
    hold_days: int = 0


def simulate_entry_and_stop(
    df: pd.DataFrame,
    sig_idx: int,
    *,
    entry_mode: str = "buy_now",
    stop_mode: str = "weekly",
    horizon_bars: int = 126,
    max_wait_bars: int = 10,
    round_trip_cost_pct: float = 0.46,
) -> TradeOutcome:
    """Simulate a single signal with T+1 Open entry (buy_now) vs pullback/breakout trigger, and weekly vs daily stop."""
    sym = str(getattr(df, "name", "SYM"))
    sub = df.iloc[: sig_idx + 1]
    sig_date = df.index[sig_idx].date()
    if len(sub) < 60 or sig_idx + 2 >= len(df):
        return TradeOutcome(symbol=sym, signal_date=sig_date, filled=False)

    chart = analyze_chart(sub)
    allowed = {"buy_now"} if entry_mode == "buy_now" else {"buy_now", entry_mode}
    plan = build_chart_plan(sym, chart, enabled_entries=allowed)

    entry_bar: int | None = None
    if entry_mode == "buy_now" or plan.entry_type == "buy_now":
        entry_bar = sig_idx + 1
    else:
        end_wait = min(sig_idx + max_wait_bars, len(df) - 2)
        for j in range(sig_idx + 1, end_wait + 1):
            c_j = float(df["Close"].iloc[j])
            if plan.entry_low <= c_j <= plan.entry_high:
                entry_bar = j + 1
                break
    if entry_bar is None or entry_bar >= len(df):
        return TradeOutcome(symbol=sym, signal_date=sig_date, filled=False)

    entry_px = float(df["Open"].iloc[entry_bar])
    if entry_px <= 0 or np.isnan(entry_px):
        return TradeOutcome(symbol=sym, signal_date=sig_date, filled=False)

    stop_px = plan.stop_price
    end_bar = min(entry_bar + horizon_bars, len(df) - 1)
    exit_px = float(df["Close"].iloc[end_bar])
    exit_bar = end_bar

    for k in range(entry_bar + 1, end_bar + 1):
        c_k = float(df["Close"].iloc[k])
        d_k = df.index[k].date()
        next_d = df.index[min(k + 1, len(df) - 1)].date()
        is_week_end = (k == end_bar) or (next_d.isocalendar()[:2] != d_k.isocalendar()[:2])
        if c_k > entry_px * 1.15:
            stop_px = max(stop_px, round(c_k * 0.88, 2))
        if stop_mode == "daily" and c_k < stop_px:
            exit_bar = min(k + 1, len(df) - 1)
            exit_px = float(df["Open"].iloc[exit_bar])
            break
        if stop_mode == "weekly" and is_week_end and c_k < stop_px:
            exit_bar = min(k + 1, len(df) - 1)
            exit_px = float(df["Open"].iloc[exit_bar])
            break

    gross_ret = (exit_px / entry_px - 1.0) * 100.0
    net_ret = round(gross_ret - round_trip_cost_pct, 2)
    return TradeOutcome(symbol=sym, signal_date=sig_date, filled=True, ret_pct=net_ret, hold_days=exit_bar - entry_bar)


def run_backtest(
    prices_by_sym: dict[str, pd.DataFrame],
    *,
    rebal_step_bars: int = 21,
    top_n_per_date: int = 10,
) -> dict[str, Any]:
    """Evaluate entry_mode x stop_mode on 2019-22 (dev) and 2023-26 (holdout) momentum leaders."""
    all_dates = sorted({d.date() for df in prices_by_sym.values() for d in df.index})
    if not all_dates:
        return {"error": "no price data"}
    eval_dates = all_dates[260::rebal_step_bars]

    modes = [
        ("buy_now", "weekly"),
        ("pullback", "weekly"),
        ("breakout", "weekly"),
        ("buy_now", "daily"),
    ]
    results: dict[str, dict[str, Any]] = {"dev_2019_2022": {}, "holdout_2023_2026": {}}
    buckets: dict[tuple[str, str, str], list[TradeOutcome]] = {}

    for d in eval_dates:
        if DEV_START <= d <= DEV_END:
            period = "dev_2019_2022"
        elif HOLD_START <= d <= HOLD_END:
            period = "holdout_2023_2026"
        else:
            continue
        ts = pd.Timestamp(d)
        ranked: list[tuple[float, str, int]] = []
        for sym, df in prices_by_sym.items():
            pos = int(df.index.searchsorted(ts, side="right")) - 1
            if pos < 253 or pos + 20 >= len(df):
                continue
            c = df["Close"]
            mom = float((c.iloc[pos - 21] / c.iloc[pos - 252] - 1.0) * 100.0)
            if not np.isnan(mom):
                ranked.append((mom, sym, pos))
        ranked.sort(reverse=True)
        picks = ranked[:top_n_per_date]

        for _mom, sym, pos in picks:
            df = prices_by_sym[sym]
            for em, sm in modes:
                out = simulate_entry_and_stop(df, pos, entry_mode=em, stop_mode=sm)
                buckets.setdefault((period, em, sm), []).append(out)

    for period in ("dev_2019_2022", "holdout_2023_2026"):
        for em, sm in modes:
            rows = buckets.get((period, em, sm), [])
            filled = [r for r in rows if r.filled and r.ret_pct is not None]
            rets = [r.ret_pct for r in filled if r.ret_pct is not None]
            all_rets = [r.ret_pct if (r.filled and r.ret_pct is not None) else 0.0 for r in rows]
            results[period][f"{em}_{sm}"] = {
                "signals": len(rows),
                "filled": len(filled),
                "fill_rate_pct": round(len(filled) / len(rows) * 100.0, 1) if rows else 0.0,
                "mean_filled_ret_pct": round(float(np.mean(rets)), 2) if rets else None,
                "median_filled_ret_pct": round(float(np.median(rets)), 2) if rets else None,
                "mean_all_signals_ret_pct": round(float(np.mean(all_rets)), 2) if all_rets else None,
                "hit_rate_pct": round(sum(1 for x in rets if x > 0) / len(rets) * 100.0, 1) if rets else None,
            }

    enabled_entries = ["buy_now"]
    for cand in ("pullback", "breakout"):
        dev_b = results["dev_2019_2022"].get("buy_now_weekly", {}).get("mean_all_signals_ret_pct")
        dev_c = results["dev_2019_2022"].get(f"{cand}_weekly", {}).get("mean_all_signals_ret_pct")
        hol_b = results["holdout_2023_2026"].get("buy_now_weekly", {}).get("mean_all_signals_ret_pct")
        hol_c = results["holdout_2023_2026"].get(f"{cand}_weekly", {}).get("mean_all_signals_ret_pct")
        if None not in (dev_b, dev_c, hol_b, hol_c) and dev_c > dev_b and hol_c > hol_b:
            enabled_entries.append(cand)

    dev_w = results["dev_2019_2022"].get("buy_now_weekly", {}).get("mean_all_signals_ret_pct")
    dev_d = results["dev_2019_2022"].get("buy_now_daily", {}).get("mean_all_signals_ret_pct")
    hol_w = results["holdout_2023_2026"].get("buy_now_weekly", {}).get("mean_all_signals_ret_pct")
    hol_d = results["holdout_2023_2026"].get("buy_now_daily", {}).get("mean_all_signals_ret_pct")
    chosen_stop = (
        "daily"
        if None not in (dev_w, dev_d, hol_w, hol_d) and dev_d > dev_w and hol_d > hol_w
        else "weekly"
    )

    return {
        "caveat": "Uses current index constituents — subject to survivorship bias; Nifty 200 harness is the primary filter.",
        "periods": results,
        "enabled_entries": enabled_entries,
        "chosen_stop_cadence": chosen_stop,
    }


def main() -> None:
    http = HttpClient()
    url = "https://niftyindices.com/IndexConstituent/ind_nifty200list.csv"
    df_u = pd.read_csv(io.StringIO(http.get(url).text))
    syms = df_u["Symbol"].astype(str).str.strip().str.upper().tolist()

    prices: dict[str, pd.DataFrame] = {}
    for i in range(0, len(syms), 50):
        batch = syms[i : i + 50]
        raw = yf.download(
            [f"{s}.NS" for s in batch],
            start="2018-04-01",
            end="2026-04-15",
            auto_adjust=True,
            progress=False,
            threads=False,
            group_by="ticker",
        )
        if raw is None or raw.empty:
            continue
        for s in batch:
            tkr = f"{s}.NS"
            try:
                sub = raw[tkr] if isinstance(raw.columns, pd.MultiIndex) else raw
                sub = sub[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                sub.index = pd.to_datetime(sub.index).tz_localize(None).normalize()
                sub = sub[~sub.index.duplicated(keep="last")]
                if len(sub) >= 300:
                    sub.name = s
                    prices[s] = sub
            except Exception:  # noqa: BLE001
                continue
    res = run_backtest(prices)
    res["universe"] = f"nifty200 ({len(prices)}/{len(syms)} symbols with >=300 bars)"
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
