"""LiteLLM proxy callback: one JSON line per LLM call (alias, tokens, latency) -> results/raw/llm_usage.jsonl."""

import json
import time
from pathlib import Path

from litellm.integrations.custom_logger import CustomLogger

LOG = Path(__file__).parent / "results" / "raw" / "llm_usage.jsonl"
LOG.parent.mkdir(parents=True, exist_ok=True)


class UsageLogger(CustomLogger):
    def _write(self, kwargs, response, start, end, ok):
        usage = getattr(response, "usage", None) if ok else None
        rec = {
            "ts": time.time(),
            "alias": (kwargs.get("litellm_params") or {}).get("proxy_server_request", {}).get("body", {}).get("model")
            or kwargs.get("model_group") or kwargs.get("model"),
            "model": kwargs.get("model"),
            "ok": ok,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "latency_s": (end - start).total_seconds() if end and start else None,
        }
        with LOG.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._write(kwargs, response_obj, start_time, end_time, True)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._write(kwargs, response_obj, start_time, end_time, False)


handler = UsageLogger()
