"""Probe Niveshak's data layer for the same tickers (cold cache, then warm). Run with the project venv."""

import json
import sys
import tempfile
import time
from pathlib import Path

from niveshak.data.cache import Store
from niveshak.data.service import DataService

TICKERS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["TCS", "HDFCBANK", "RELIANCE", "LODHA"]
ds = DataService(store=Store(f"sqlite:///{Path(tempfile.mkdtemp()) / 'probe.db'}"))


def coverage(d):
    f = d["fundamentals"].data or {}
    t = f.get("tables", {})
    q, pl = t.get("quarters"), t.get("profit_loss")
    cf, shq = t.get("cash_flow"), t.get("shareholding_quarterly")
    val = f.get("valuation", {})
    m = d["macro"].data or {}
    return {
        "price_bars": len(d["prices"].data) if d["prices"].ok else 0,
        "price_cross_checked": d["prices"].ok and not any("cross-check" in w for w in d["prices"].warnings),
        "sector_index": d.get("sector_index") is not None and d["sector_index"].ok,
        "quarters": 0 if q is None else q.shape[1],
        "latest_quarter": None if q is None else q.columns[-1],
        "annual_years": 0 if pl is None else len([c for c in pl.columns if c != "TTM"]),
        "cashflow_years": 0 if cf is None else cf.shape[1],
        "roe": f.get("top_ratios", {}).get("roe"),
        "pe": f.get("top_ratios", {}).get("pe"),
        "pe_history_points": len(val.get("pe_series", [])),
        "median_pe_5y": val.get("median_pe"),
        "promoter_quarters": len(d["shareholding"].data) if d["shareholding"].ok else 0,
        "pledge": (d["pledge"].data or {}).get("promoter_pledged_pct"),
        "fii_dii": shq is not None and "FIIs" in shq.index and "DIIs" in shq.index,
        "gnpa": q is not None and "Gross NPA %" in q.index,
        "announcements_120d": len(d["announcements"].data or []),
        "news": len(d["news"].data or []),
        "rbi_repo": m.get("rbi_repo_rate_pct"),
        "cpi": m.get("cpi_inflation_pct"),
        "iip": m.get("iip_growth_pct"),
        "sources": {k: e.source for k, e in d.items()},
        "warnings": [f"{k}: {w}" for k, e in d.items() for w in e.warnings],
    }


out = []
for phase in ("cold", "warm"):
    for sym in TICKERS:
        t = time.time()
        inst = ds.resolve(sym)
        d = ds.gather(inst)
        sec = round(time.time() - t, 2)
        rec = {"phase": phase, "symbol": sym, "seconds": sec}
        if phase == "cold":
            rec.update(coverage(d))
        out.append(rec)
        print(phase, sym, sec, {k: v for k, v in rec.items() if k not in ("sources", "warnings")})
json.dump(out, open(Path(__file__).parent / "results/nv_data_probe.json", "w"), indent=1, default=str)
