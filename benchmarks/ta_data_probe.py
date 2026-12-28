"""Probe TradingAgents v0.7.1 data tools for Indian tickers (run with .venv-ta/bin/python)."""

import json
import re
import sys
import time
from pathlib import Path

from tradingagents.dataflows.config import set_config
from tradingagents.dataflows.router import route_to_vendor
from tradingagents.default_config import DEFAULT_CONFIG

set_config(DEFAULT_CONFIG)
TODAY = sys.argv[1] if len(sys.argv) > 1 else "2026-12-22"
TICKERS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["TCS", "HDFCBANK", "RELIANCE", "LODHA"]
DATE_RE = re.compile(r"20\d\d-\d\d-\d\d")


def call(name, *args):
    t = time.time()
    try:
        out = str(route_to_vendor(name, *args))
        err = None
    except Exception as e:  # noqa: BLE001
        out, err = "", f"{type(e).__name__}: {str(e)[:200]}"
    return {"tool": name, "seconds": round(time.time() - t, 2), "chars": len(out), "error": err, "text": out}


def checks(r):
    t = r["text"].lower()
    dates = sorted(d for d in DATE_RE.findall(r["text"]) if d <= TODAY)
    header = next((ln for ln in r["text"].splitlines() if ln.startswith(",")), "")
    return {
        "periods": len(DATE_RE.findall(header)),
        "latest_date": dates[-1] if dates else None,
        "has_roe": "returnonequity" in t.replace(" ", "") or "return on equity" in t,
        "has_pe": "pe ratio" in t or "trailingpe" in t.replace(" ", "") or "p/e" in t,
        "has_promoter_or_pledge": "promoter" in t or "pledge" in t,
        "mentions_india": any(k in t for k in ("india", "rbi", "nifty", "sensex", "rupee")),
        "empty_or_error": bool(r["error"]) or r["chars"] < 80 or "no data" in t[:200] or "error" in t[:120],
    }


out = []
for sym in TICKERS:
    yt = f"{sym}.NS"
    for r in (
        call("get_stock_data", yt, "2025-12-22", TODAY),
        call("get_fundamentals", yt, TODAY),
        call("get_income_statement", yt, "quarterly", TODAY),
        call("get_balance_sheet", yt, "quarterly", TODAY),
        call("get_cashflow", yt, "quarterly", TODAY),
        call("get_income_statement", yt, "annual", TODAY) | {"variant": "annual"},
        call("get_news", yt, "2026-11-22", TODAY),
        call("get_insider_transactions", yt),
    ):
        r.update(symbol=sym, **checks(r))
        r["tool"] += "_annual" if r.pop("variant", None) else ""
        r["sample"] = r.pop("text")[:600]
        out.append(r)
for r in (call("get_global_news", TODAY, 7, 10), call("get_macro_indicators", "cpi", TODAY, 365)):
    r.update(symbol="(market)", **checks(r))
    r["sample"] = r.pop("text")[:600]
    out.append(r)
json.dump(out, open(Path(__file__).parent / "results/ta_data_probe.json", "w"), indent=1)
for r in out:
    print(f"{r['symbol']:9s} {r['tool']:26s} {r['seconds']:6.2f}s {r['chars']:7d}ch latest={r['latest_date']} "
          f"empty/err={r['empty_or_error']} roe={r['has_roe']} pe={r['has_pe']} promoter={r['has_promoter_or_pledge']} "
          f"india={r['mentions_india']} {r['error'] or ''}")
