"""Run Niveshak on NSE tickers through the shared LiteLLM proxy (uv run python benchmarks/run_nv.py TCS,HDFCBANK)."""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NIVESHAK_LLM_API_BASE", os.environ.get("PROXY", "http://127.0.0.1:4011"))
os.environ.setdefault("NIVESHAK_LLM_API_KEY", (Path(__file__).parent / "results/raw/.proxy_key").read_text().strip())
os.environ.setdefault("NIVESHAK_QUICK_MODEL", "openai/nv-quick")
os.environ.setdefault("NIVESHAK_DEEP_MODEL", "openai/nv-deep")
from niveshak.agents.graph import Pipeline  # noqa: E402

OUT = Path(__file__).parent / "results" / "raw"
OUT.mkdir(parents=True, exist_ok=True)
run_tag = os.environ.get("RUN_TAG", "r1")
pipe = Pipeline(checkpoint_db=OUT / "nv_ck.db")
for sym in sys.argv[1].split(","):
    t = time.time()
    rec = {"start_ts": t, "system": "Niveshak", "symbol": sym, "run": run_tag}
    try:
        st = pipe.run(sym, llm=True)
        rec.update(ok=True, memo=json.loads(st["memo"].model_dump_json()))
    except Exception as e:  # noqa: BLE001
        rec.update(ok=False, error=f"{type(e).__name__}: {e}")
    rec["end_ts"] = time.time()
    rec["seconds"] = round(time.time() - t, 1)
    (OUT / f"nv_{sym}_{run_tag}.json").write_text(json.dumps(rec, indent=1, default=str))
    print(sym, rec.get("ok"), rec["seconds"], (rec.get("memo") or {}).get("rating") or rec.get("error"))
