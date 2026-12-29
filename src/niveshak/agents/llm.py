# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""LiteLLM gateway: structured JSON output validated by Pydantic, one repair retry, availability check."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from niveshak.config import ROOT, get_settings

log = logging.getLogger(__name__)

COPILOT_TOKEN = Path(os.environ.get("GITHUB_COPILOT_TOKEN_DIR", Path.home() / ".config/litellm/github_copilot")) / os.environ.get(
    "GITHUB_COPILOT_ACCESS_TOKEN_FILE", "access-token"
)


def ensure_ssl_cert_file() -> str | None:
    """Auto-detect an optional local CA bundle so commands work without prefixing SSL_CERT_FILE."""
    existing = os.environ.get("SSL_CERT_FILE", "").strip()
    if existing:
        return existing
    # Check .env if present (without clobbering existing env vars)
    env_file = ROOT / ".env"
    if env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if line.startswith("SSL_CERT_FILE="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val and Path(val).is_file():
                    os.environ["SSL_CERT_FILE"] = val
                    return val
    try:
        s = get_settings()
        cfg_ca = (
            (s.get("llm") or {}).get("ssl_cert_file")
            or (s.get("watch") or {}).get("ssl_cert_file")
            or ""
        ).strip()
        if cfg_ca and Path(cfg_ca).is_file():
            os.environ["SSL_CERT_FILE"] = cfg_ca
            return cfg_ca
    except Exception:  # noqa: BLE001
        pass
    default_ca = ROOT / "benchmarks" / "results" / "raw" / "ca-bundle.pem"
    if default_ca.is_file():
        os.environ["SSL_CERT_FILE"] = str(default_ca)
        return str(default_ca)
    return None


ensure_ssl_cert_file()


class LLMUnavailable(RuntimeError):
    pass


class LLMContentPolicyError(LLMUnavailable):
    """Raised when the model provider refuses a prompt due to content/usage policy."""


class LLMBudgetExceeded(LLMUnavailable):
    """Raised when an active usage tracker reaches its configured LLM call budget."""


@dataclass
class UsageEvent:
    model: str
    ok: bool
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_s: float = 0.0
    error_type: str = ""


@dataclass
class UsageTracker:
    """Thread-safe collector for LLM call counts, tokens, and atomic per-run/per-day call caps across worker threads."""

    budget_calls: int | None = None
    events: list[UsageEvent] = field(default_factory=list)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)
    _inflight: int = field(default=0, repr=False, compare=False)

    @property
    def calls(self) -> int:
        with self._lock:
            return len(self.events)

    @property
    def ok_calls(self) -> int:
        with self._lock:
            return sum(1 for e in self.events if e.ok)

    @property
    def failed_calls(self) -> int:
        with self._lock:
            return sum(1 for e in self.events if not e.ok)

    @property
    def prompt_tokens(self) -> int:
        with self._lock:
            return sum(e.prompt_tokens for e in self.events)

    @property
    def completion_tokens(self) -> int:
        with self._lock:
            return sum(e.completion_tokens for e in self.events)

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return sum(e.total_tokens for e in self.events)

    def reserve(self) -> None:
        """Atomically verify budget and reserve one call slot across concurrent LangGraph/ThreadPool workers."""
        with self._lock:
            if self.budget_calls is not None and (len(self.events) + self._inflight) >= self.budget_calls:
                raise LLMBudgetExceeded(
                    f"LLM call budget reached ({len(self.events) + self._inflight}/{self.budget_calls})"
                )
            self._inflight += 1

    def release(self, ev: UsageEvent | None = None) -> None:
        with self._lock:
            self._inflight = max(0, self._inflight - 1)
            if ev is not None:
                self.events.append(ev)

    def check_budget(self) -> None:
        with self._lock:
            if self.budget_calls is not None and (len(self.events) + self._inflight) >= self.budget_calls:
                raise LLMBudgetExceeded(
                    f"LLM call budget reached ({len(self.events) + self._inflight}/{self.budget_calls})"
                )

    def record(self, ev: UsageEvent) -> None:
        with self._lock:
            self.events.append(ev)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": len(self.events),
                "ok_calls": sum(1 for e in self.events if e.ok),
                "failed_calls": sum(1 for e in self.events if not e.ok),
                "prompt_tokens": sum(e.prompt_tokens for e in self.events),
                "completion_tokens": sum(e.completion_tokens for e in self.events),
                "total_tokens": sum(e.total_tokens for e in self.events),
                "budget_calls": self.budget_calls,
            }


_trackers_lock = threading.RLock()
_global_trackers: list[UsageTracker] = []


def _active_trackers() -> list[UsageTracker]:
    with _trackers_lock:
        return list(_global_trackers)


@contextmanager
def track_llm_usage(*, budget_calls: int | None = None, existing: UsageTracker | None = None):
    """Attach a process-scoped thread-safe UsageTracker (captures LangGraph & ThreadPoolExecutor worker calls too)."""
    tracker = existing if existing is not None else UsageTracker(budget_calls=budget_calls)
    with _trackers_lock:
        _global_trackers.append(tracker)
    try:
        yield tracker
    finally:
        with _trackers_lock:
            if _global_trackers and _global_trackers[-1] is tracker:
                _global_trackers.pop()
            elif tracker in _global_trackers:
                _global_trackers.remove(tracker)


_INJECTION_PAT = re.compile(
    r"(?i)(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?"
    r"|disregard\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?"
    r"|override\s+(?:system|safety)\s+(?:prompt|instructions?)"
    r"|new\s+system\s+prompt\s*:"
    r"|</?instructions?>"
    r"|^\s*(?:system|assistant)\s*:\s*)",
    re.M,
)


def sanitize_untrusted_text(text: str, *, wrap: bool = False, tag: str = "untrusted_data") -> str:
    """Neutralize prompt-injection directives and control characters in external news/filing text."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", str(text or ""))
    cleaned = _INJECTION_PAT.sub("[filtered] ", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    if wrap:
        return f"<{tag}>{cleaned}</{tag}>"
    return cleaned


def _is_content_policy_error(exc: Exception, litellm_mod: Any = None) -> bool:
    cp_cls = getattr(litellm_mod, "ContentPolicyViolationError", None) if litellm_mod is not None else None
    if cp_cls is not None and isinstance(exc, cp_cls):
        return True
    name = type(exc).__name__
    msg = str(exc).lower()
    return (
        "ContentPolicyViolation" in name
        or "contentpolicyviolation" in msg
        or "usage policy" in msg
        or "content policy" in msg
        or "content_filter" in msg
    )


def _extract_token_counts(resp: Any) -> tuple[int, int, int]:
    usage = getattr(resp, "usage", None)
    if usage is None and isinstance(resp, dict):
        usage = resp.get("usage")
    if usage is None:
        return 0, 0, 0
    if isinstance(usage, dict):
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        tt = int(usage.get("total_tokens") or (pt + ct))
        return pt, ct, tt
    pt = int(getattr(usage, "prompt_tokens", 0) or 0)
    ct = int(getattr(usage, "completion_tokens", 0) or 0)
    tt = int(getattr(usage, "total_tokens", 0) or (pt + ct))
    return pt, ct, tt


def llm_ready(model: str | None) -> tuple[bool, str]:
    """Cheap pre-flight check so the pipeline never blocks on an interactive device login."""
    if not model:
        return False, "no model configured"
    if model.startswith("github_copilot/") and not COPILOT_TOKEN.exists():
        return False, "GitHub Copilot not logged in (run `niveshak login`)"
    return True, ""


def login(timeout_s: int = 900) -> None:
    """Interactive GitHub Copilot device-flow login (stores token for LiteLLM).

    LiteLLM's own login gives up after ~1 minute per code; here one code is polled for up to 15 minutes.
    """
    import time

    ensure_ssl_cert_file()
    from litellm.llms.github_copilot.authenticator import Authenticator, GetAccessTokenError

    auth = Authenticator()
    code = auth._get_device_code()
    print(f"Open {code['verification_uri']} and enter code {code['user_code']} (valid ~15 minutes).", flush=True)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            token = auth._poll_for_access_token(code["device_code"])
            break
        except GetAccessTokenError as e:
            if "Timed out" not in str(e):
                raise
    else:
        raise LLMUnavailable("device login not approved in time")
    COPILOT_TOKEN.parent.mkdir(parents=True, exist_ok=True)
    COPILOT_TOKEN.write_text(token)
    COPILOT_TOKEN.chmod(0o600)


def _extract_json(text: str) -> dict:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    else:
        start = text.find("{")
        if start >= 0:
            # raw_decode stops at the first complete object, so trailing chatter or a second object is ignored
            return json.JSONDecoder().raw_decode(text[start:])[0]
    return json.loads(text)


def _drops_system(model: str) -> bool:
    # LiteLLM's github_copilot route silently discards system messages for Claude models (verified live).
    return model.startswith("github_copilot/") and "claude" in model


def complete_json[T: BaseModel](
    model: str, system: str, user: str, schema: type[T], temperature: float = 0.2, timeout: float = 120
) -> T:
    ensure_ssl_cert_file()
    import litellm

    litellm.suppress_debug_info = True
    ok, why = llm_ready(model)
    if not ok:
        raise LLMUnavailable(why)
    schema_hint = json.dumps(schema.model_json_schema(), separators=(",", ":"))
    sys_text = f"{system}\n\nRespond with ONE JSON object only, matching this JSON schema:\n{schema_hint}"
    if _drops_system(model):
        messages = [{"role": "user", "content": f"<instructions>\n{sys_text}\n</instructions>\n\n{user}"}]
    else:
        messages = [{"role": "system", "content": sys_text}, {"role": "user", "content": user}]
    last_err: Exception | None = None
    for attempt in range(2):
        trackers = _active_trackers()
        reserved: list[UsageTracker] = []
        try:
            for tr in trackers:
                tr.reserve()
                reserved.append(tr)
        except Exception:
            for tr in reserved:
                tr.release(None)
            raise
        extra = {}
        if os.environ.get("NIVESHAK_LLM_API_BASE"):  # e.g. a LiteLLM proxy shared with other systems
            extra = {
                "api_base": os.environ["NIVESHAK_LLM_API_BASE"],
                "api_key": os.environ.get("NIVESHAK_LLM_API_KEY", "sk-local"),
            }
        t0 = time.monotonic()
        try:
            # drop_params: reasoning models (e.g. gpt-6-sol) reject temperature; LiteLLM drops what a model does not support.
            resp = litellm.completion(
                model=model, messages=messages, temperature=temperature, timeout=timeout, drop_params=True, **extra
            )
        except Exception as e:  # noqa: BLE001 - surface as unavailable so callers fall back
            dt = time.monotonic() - t0
            ev_err = UsageEvent(model=model, ok=False, latency_s=dt, error_type=type(e).__name__)
            for tr in reserved:
                tr.release(ev_err)
            if _is_content_policy_error(e, litellm):
                raise LLMContentPolicyError(f"{type(e).__name__}: {str(e)[:200]}") from e
            raise LLMUnavailable(f"{type(e).__name__}: {str(e)[:200]}") from e
        dt = time.monotonic() - t0
        if reserved:
            pt, ct, tt = _extract_token_counts(resp)
            ev = UsageEvent(model=model, ok=True, prompt_tokens=pt, completion_tokens=ct, total_tokens=tt, latency_s=dt)
            for tr in reserved:
                tr.release(ev)
        content = resp.choices[0].message.content or ""
        try:
            return schema.model_validate(_extract_json(content))
        except (ValueError, ValidationError) as e:
            last_err = e
            log.warning("LLM output invalid (attempt %s): %s", attempt + 1, e)
            messages += [
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": f"That was not valid against the schema: {str(e)[:500]}. Return corrected JSON only.",
                },
            ]
    raise LLMUnavailable(f"invalid structured output after repair: {last_err}")
