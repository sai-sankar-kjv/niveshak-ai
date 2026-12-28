# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""LiteLLM gateway: structured JSON output validated by Pydantic, one repair retry, availability check."""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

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
        extra = {}
        if os.environ.get("NIVESHAK_LLM_API_BASE"):  # e.g. a LiteLLM proxy shared with other systems
            extra = {
                "api_base": os.environ["NIVESHAK_LLM_API_BASE"],
                "api_key": os.environ.get("NIVESHAK_LLM_API_KEY", "sk-local"),
            }
        try:
            # drop_params: reasoning models (e.g. gpt-6-sol) reject temperature; LiteLLM drops what a model does not support.
            resp = litellm.completion(
                model=model, messages=messages, temperature=temperature, timeout=timeout, drop_params=True, **extra
            )
        except Exception as e:  # noqa: BLE001 - surface as unavailable so callers fall back
            raise LLMUnavailable(f"{type(e).__name__}: {str(e)[:200]}") from e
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
