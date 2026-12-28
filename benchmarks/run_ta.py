"""Run TradingAgents v0.7.1 on NSE tickers through the shared LiteLLM proxy (.venv-ta/bin/python run_ta.py TCS,HDFCBANK)."""

import json
import os
import sys
import time
from pathlib import Path

KEY_FILE = Path(__file__).parent / "results" / "raw" / ".proxy_key"
os.environ["OPENAI_API_KEY"] = os.environ.get("PROXY_KEY") or KEY_FILE.read_text().strip()
from tradingagents.dataflows import router  # noqa: E402
from tradingagents.default_config import DEFAULT_CONFIG  # noqa: E402
from tradingagents.graph import trading_graph  # noqa: E402

OUT = Path(__file__).parent / "results" / "raw"
OUT.mkdir(parents=True, exist_ok=True)
TOOL_LOG: list[dict] = []
_orig = router.route_to_vendor


def logged(method, *args, **kw):
    out = _orig(method, *args, **kw)
    TOOL_LOG.append({"tool": method, "args": [str(a) for a in args], "output": str(out)})
    return out


router.route_to_vendor = logged
for mod in list(sys.modules.values()):  # tools import route_to_vendor by name
    if getattr(mod, "route_to_vendor", None) is _orig:
        mod.route_to_vendor = logged

cfg = DEFAULT_CONFIG.copy()
cfg.update(llm_provider="openai", backend_url=os.environ.get("PROXY", "http://127.0.0.1:4011") + "/v1",
           quick_think_llm="ta-quick", deep_think_llm="ta-deep", checkpoint_enabled=False)
trade_date = os.environ.get("TRADE_DATE", "2026-12-22")
run_tag = os.environ.get("RUN_TAG", "r1")
for sym in sys.argv[1].split(","):
    TOOL_LOG.clear()
    t = time.time()
    rec = {"start_ts": t, "system": "TradingAgents-v0.7.1", "symbol": sym, "trade_date": trade_date, "run": run_tag}
    try:
        ta = trading_graph.TradingAgentsGraph(debug=False, config=cfg)
        state, decision = ta.propagate(f"{sym}.NS", trade_date)
        rec.update(ok=True, decision=decision, final=str(state.get("final_trade_decision", "")),
                   trader=str(state.get("trader_investment_plan", "")),
                   reports={k: str(state.get(k, "")) for k in ("market_report", "sentiment_report", "news_report",
                                                               "fundamentals_report", "investment_plan")})
    except Exception as e:  # noqa: BLE001
        rec.update(ok=False, error=f"{type(e).__name__}: {e}")
    rec["end_ts"] = time.time()
    rec["seconds"] = round(time.time() - t, 1)
    rec["tool_calls"] = TOOL_LOG.copy()
    (OUT / f"ta_{sym}_{run_tag}.json").write_text(json.dumps(rec, indent=1, default=str))
    print(sym, rec.get("ok"), rec["seconds"], rec.get("decision") or rec.get("error"))
