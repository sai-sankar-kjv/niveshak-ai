"""Point-in-time backtest of Niveshak's deterministic decision engine on the Nifty 50.

For each rebalance date d, every input is restricted to what was public on d:
  * prices / benchmark / sector index truncated at d
  * quarterly results visible 45 days after quarter end (60 for the March quarter), annual statements after 60 days
  * shareholding visible 21 days after quarter end
  * P/E and TTM-EPS history truncated at d; ROE/TTM recomputed from the truncated statements
Snapshot-only inputs (promoter pledge, macro, announcements, news) are left neutral/unavailable.

Outputs results/backtest_rows.csv, results/backtest_summary.json.
Run: uv run python benchmarks/backtest.py
"""

from __future__ import annotations

import io
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from niveshak.analytics import fundamentals, macro, risk, technicals
from niveshak.config import get_settings
from niveshak.data.providers import yahoo
from niveshak.data.service import get_service
from niveshak.models import Instrument, Rating

OUT = Path(__file__).parent / "results"
DATES = [date(2024, 12, 31), date(2025, 3, 31), date(2025, 6, 30), date(2025, 9, 30), date(2025, 12, 31),
         date(2026, 3, 31)]
FLOW_ROWS = ["Sales", "Revenue", "Expenses", "Operating Profit", "Financing Profit", "Other Income", "Interest",
             "Depreciation", "Profit before tax", "Net Profit", "EPS in Rs"]


def period_end(label: str) -> date | None:
    try:
        return (pd.Timestamp(datetime.strptime(label, "%b %Y")) + pd.offsets.MonthEnd(0)).date()
    except ValueError:
        return None


def visible(cols, d: date, lag_days) -> list[str]:
    keep = []
    for c in cols:
        pe = period_end(c)
        if pe is None:
            continue
        lag = lag_days(pe) if callable(lag_days) else lag_days
        if pe + timedelta(days=lag) <= d:
            keep.append(c)
    return keep


def pit_fundamentals(f: dict, d: date, price_d: float, price_now: float) -> dict | None:
    t = f.get("tables", {})
    q = t.get("quarters")
    if q is None:
        return None
    qcols = visible(q.columns, d, lambda pe: 60 if pe.month == 3 else 45)
    if len(qcols) < 5:
        return None
    tables = {"quarters": q[qcols]}
    for key in ("profit_loss", "balance_sheet", "cash_flow", "ratios"):
        tb = t.get(key)
        if tb is not None:
            cols = [c for c in visible(tb.columns, d, 60) if c.startswith("Mar") or key != "balance_sheet"]
            tables[key] = tb[cols].copy()
    pl = tables.get("profit_loss")
    if pl is not None and len(qcols) >= 4:
        last4 = q[qcols[-4:]]
        ttm = pd.Series(np.nan, index=pl.index)
        for r in FLOW_ROWS:
            if r in pl.index and r in last4.index and last4.loc[r].notna().all():
                ttm[r] = last4.loc[r].sum()
        tables["profit_loss"] = pl.assign(TTM=ttm)
    shq = t.get("shareholding_quarterly")
    if shq is not None:
        tables["shareholding_quarterly"] = shq[visible(shq.columns, d, 21)]

    val = f.get("valuation", {})
    ts = pd.Timestamp(d)
    pe_s = val.get("pe_series")
    eps_s = val.get("eps_ttm_series")
    pe_s = pe_s[(pe_s.index <= ts) & (pe_s.index > ts - pd.DateOffset(years=5))] if pe_s is not None else None
    eps_s = eps_s[eps_s.index <= ts] if eps_s is not None else None
    eps_ttm = float(eps_s.iloc[-1]) if eps_s is not None and len(eps_s) else None

    roe = roce = None
    bs = tables.get("balance_sheet")
    if pl is not None and bs is not None and "Net Profit" in pl.index and {"Equity Capital", "Reserves"} <= set(bs.index):
        annual = [c for c in tables["profit_loss"].columns if c != "TTM"]
        bcols = list(bs.columns)
        if annual and len(bcols) >= 2:
            nw = (bs.loc["Equity Capital"] + bs.loc["Reserves"])[bcols[-2:]].mean()
            np_last = pl.loc["Net Profit", annual[-1]]
            roe = float(np_last / nw * 100) if nw > 0 else None
    rt = tables.get("ratios")
    if rt is not None and "ROCE %" in rt.index and rt.loc["ROCE %"].notna().any():
        roce = float(rt.loc["ROCE %"].dropna().iloc[-1])
    top = f.get("top_ratios", {})
    return {
        "basis": f.get("basis"),
        "tables": tables,
        "ranges": {},
        "valuation": {"pe_series": pe_s, "median_pe": float(pe_s.median()) if pe_s is not None and len(pe_s) > 20 else None,
                      "eps_ttm_series": eps_s},
        "top_ratios": {
            "price": price_d,
            "pe": price_d / eps_ttm if eps_ttm and eps_ttm > 0 else None,
            "roe": roe,
            "roce": roce,
            "market_cap_cr": top["market_cap_cr"] * price_d / price_now if top.get("market_cap_cr") else None,
        },
    }


def fwd_return(close: pd.Series, d: date, months: int) -> float | None:
    start = close[close.index <= pd.Timestamp(d)]
    end_ts = pd.Timestamp(d) + pd.DateOffset(months=months)
    if start.empty or end_ts > close.index[-1]:
        return None
    end = close[close.index <= end_ts]
    return (end.iloc[-1] / start.iloc[-1] - 1) * 100


def simulate(df: pd.DataFrame, bench: pd.Series, d: date, plan) -> dict:
    """Enter at the close on d; exit at target (intraday high), weekly close below stop, or horizon end."""
    after = df[df.index > pd.Timestamp(d)]
    entry = float(df[df.index <= pd.Timestamp(d)]["Close"].iloc[-1])
    horizon_end = pd.Timestamp(d) + pd.DateOffset(months=plan.horizon_months[1])
    tgt = plan.target_zone[0] if plan.target_zone else None
    exit_px, exit_ts, reason = None, None, "open"
    for ts, row in after.iterrows():
        if ts > horizon_end:
            break
        if tgt and row["High"] >= tgt:
            exit_px, exit_ts, reason = tgt, ts, "target"
            break
        if ts.weekday() == 4 and plan.stop and row["Close"] < plan.stop:
            exit_px, exit_ts, reason = float(row["Close"]), ts, "stop"
            break
    if exit_px is None:
        held = after[after.index <= horizon_end]
        if held.empty:
            return {}
        exit_ts = held.index[-1]
        exit_px = float(held["Close"].iloc[-1])
        reason = "horizon" if exit_ts >= horizon_end - pd.Timedelta(days=7) else "open"
    b0 = float(bench[bench.index <= pd.Timestamp(d)].iloc[-1])
    b1 = float(bench[bench.index <= exit_ts].iloc[-1])
    ret = (exit_px / entry - 1) * 100
    return {"trade_exit": reason, "trade_days": (exit_ts.date() - d).days, "trade_ret": round(ret, 2),
            "trade_excess": round(ret - (b1 / b0 - 1) * 100, 2)}


def main(limit: int | None = None) -> None:
    s = get_settings()
    ds = get_service()
    n50 = pd.read_csv(io.StringIO(ds.http.get("https://niftyindices.com/IndexConstituent/ind_nifty50list.csv").text))
    universe = list(zip(n50["Symbol"].str.strip(), n50["Industry"], strict=False))[:limit]
    bench = ds.index_prices(yahoo.NIFTY500).data
    sectors = {}
    rows = []
    for i, (sym, industry) in enumerate(universe, 1):
        print(f"[{i}/{len(universe)}] {sym}", flush=True)
        px = ds.prices(sym)
        fu = ds.fundamentals(sym)
        sh = ds.shareholding(sym)
        if not px.ok or not fu.ok:
            print(f"  skip: prices ok={px.ok} fundamentals ok={fu.ok}")
            continue
        tick = yahoo.SECTOR_INDEX.get(industry)
        if tick and tick not in sectors:
            sectors[tick] = ds.index_prices(tick).data
        inst = Instrument(symbol=sym, industry=industry, in_nifty500=True)
        price_now = float(px.data["Close"].iloc[-1])
        for d in DATES:
            ts = pd.Timestamp(d)
            p_d = px.data[px.data.index <= ts]
            if len(p_d) < 260:
                continue
            f_d = pit_fundamentals(fu.data, d, float(p_d["Close"].iloc[-1]), price_now)
            if f_d is None:
                continue
            b_d = bench[bench.index <= ts]
            sec = sectors.get(tick)
            sh_d = None
            if sh.ok:
                idx = pd.to_datetime(pd.Index(sh.data.index))
                sh_d = sh.data[(idx + pd.Timedelta(days=21)) <= ts]
            facts = {
                "technical": technicals.analyze(p_d, b_d),
                "fundamental": fundamentals.analyze(f_d, inst, sh_d, None),
                "macro_news": macro.analyze(inst, b_d, sec[sec.index <= ts] if sec is not None else None, {}, {}, [], [],
                                            now=datetime.combine(d, datetime.min.time())),
            }
            plan = risk.decide(facts, {}, s, s["risk"]["capital"])
            r6, r12 = fwd_return(px.data["Close"], d, 6), fwd_return(px.data["Close"], d, 12)
            b6, b12 = fwd_return(bench["Close"], d, 6), fwd_return(bench["Close"], d, 12)
            row = {
                "date": d, "symbol": sym, "industry": industry, "rating": plan.rating.value, "score": plan.composite,
                "f_score": facts["fundamental"].score, "t_score": facts["technical"].score,
                "m_score": facts["macro_news"].score, "stage": facts["technical"].metrics["trend_stage"],
                "reward_risk": plan.reward_risk,
                "ret_6m": r6, "excess_6m": None if r6 is None else r6 - b6,
                "ret_12m": r12, "excess_12m": None if r12 is None else r12 - b12,
            }
            if plan.rating in (Rating.BUY, Rating.ACCUMULATE):
                row.update(simulate(px.data, bench["Close"], d, plan))
            rows.append(row)
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "backtest_rows.csv", index=False)
    summary = summarize(df)
    (OUT / "backtest_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


def _stats(x: pd.Series) -> dict:
    x = x.dropna()
    if x.empty:
        return {"n": 0}
    return {"n": int(len(x)), "mean": round(float(x.mean()), 2), "median": round(float(x.median()), 2),
            "hit_rate_pct": round(float((x > 0).mean() * 100), 1)}


def spearman(a: pd.Series, b: pd.Series) -> float:
    return a.rank().corr(b.rank())


def summarize(df: pd.DataFrame) -> dict:
    out: dict = {"observations": int(len(df)), "stocks": int(df["symbol"].nunique()),
                 "dates": sorted(map(str, df["date"].unique()))}
    order = [r.value for r in Rating]
    out["by_rating_excess_6m"] = {r: _stats(df.loc[df["rating"] == r, "excess_6m"]) for r in order}
    out["by_rating_excess_12m"] = {r: _stats(df.loc[df["rating"] == r, "excess_12m"]) for r in order}
    out["all_stocks_excess_6m"] = _stats(df["excess_6m"])
    out["all_stocks_excess_12m"] = _stats(df["excess_12m"])
    pos = df[df["rating"].isin([Rating.BUY.value, Rating.ACCUMULATE.value])]
    neg = df[df["rating"].isin([Rating.WATCHLIST.value, Rating.AVOID.value])]
    out["buy_or_accumulate_minus_rest_6m_pp"] = (
        round(float(pos["excess_6m"].mean() - neg["excess_6m"].mean()), 2) if len(pos) and len(neg) else None)
    ics, spreads = [], []
    for _, g in df.dropna(subset=["excess_6m"]).groupby("date"):
        if len(g) >= 10:
            ics.append(spearman(g["score"], g["excess_6m"]))
            q = g["score"].rank(pct=True)
            spreads.append(g.loc[q >= 0.8, "excess_6m"].mean() - g.loc[q <= 0.2, "excess_6m"].mean())
    out["rank_ic_6m_by_date"] = [round(float(x), 3) for x in ics]
    out["rank_ic_6m_mean"] = round(float(np.nanmean(ics)), 3) if ics else None
    out["top_minus_bottom_quintile_6m_pp_mean"] = round(float(np.nanmean(spreads)), 2) if spreads else None
    for comp in ("f_score", "t_score", "m_score"):
        vals = [spearman(g[comp], g["excess_6m"]) for _, g in df.dropna(subset=["excess_6m"]).groupby("date")
                if len(g) >= 10]
        out[f"rank_ic_6m_{comp}"] = round(float(np.nanmean(vals)), 3) if vals else None
    if "trade_ret" in df:
        tr = df.dropna(subset=["trade_ret"])
        out["trades"] = {
            "n": int(len(tr)),
            "win_rate_pct": round(float((tr["trade_ret"] > 0).mean() * 100), 1) if len(tr) else None,
            "mean_ret_pct": round(float(tr["trade_ret"].mean()), 2) if len(tr) else None,
            "mean_excess_pct": round(float(tr["trade_excess"].mean()), 2) if len(tr) else None,
            "exit_reasons": tr["trade_exit"].value_counts().to_dict(),
            "mean_days": round(float(tr["trade_days"].mean()), 0) if len(tr) else None,
        }
    out["rating_counts"] = df["rating"].value_counts().to_dict()
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["--summarize"]:
        rows = pd.read_csv(OUT / "backtest_rows.csv", parse_dates=["date"])
        summary = summarize(rows)
        (OUT / "backtest_summary.json").write_text(json.dumps(summary, indent=1, default=str))
        print(json.dumps(summary, indent=1, default=str))
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
