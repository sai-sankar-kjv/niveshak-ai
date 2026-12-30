# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Notification dispatchers for `niveshak watch`: Telegram Bot API, Webex (@webex/cli + REST fallback), and macOS banner."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import shutil
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

import httpx

from niveshak.analytics.macro import incident_flag
from niveshak.config import ROOT

if TYPE_CHECKING:
    from niveshak.watch.monitor import WatchReport

log = logging.getLogger(__name__)
_IST = ZoneInfo("Asia/Kolkata")
FAILED_ALERTS_PATH = ROOT / "data" / "failed_alerts.jsonl"
_MAX_SPOOLED_ALERTS = 50

_SEV_ICON = {"critical": "🔴", "warning": "🟡", "info": "🔵"}
_SEV_ORDER = {"critical": 0, "warning": 1, "info": 2}
_SECRET_ENV_KEYS = (
    "TELEGRAM_BOT_TOKEN",
    "MEGABULL_API_KEY",
    "WEBEX_BOT_TOKEN",
    "WEBEX_WEBHOOK_URL",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "NIVESHAK_LLM_API_KEY",
)
_SECRET_HEADER_RE = re.compile(
    r"(?i)(Bearer\s+[A-Za-z0-9._\-/+=]+|api[-_]?key[\"'\s:=]+[A-Za-z0-9._\-/+=]{6,}|bot\d+:[A-Za-z0-9_\-]{10,})"
)


def _redact_secrets(text: str) -> str:
    """Scrub secret env values and auth tokens before dispatching error details to Telegram/Webex."""
    out = str(text or "")
    for key in _SECRET_ENV_KEYS:
        val = os.environ.get(key, "").strip()
        if len(val) >= 6 and val in out:
            out = out.replace(val, "<redacted>")
    return _SECRET_HEADER_RE.sub("<redacted>", out)


def load_dotenv(path: Path | None = None) -> dict[str, str]:
    """Minimal stdlib .env loader; populates unset environment variables without clobbering existing ones."""
    env_path = path or (ROOT / ".env")
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip().removeprefix("export ").strip()
        val = v.strip().strip('"').strip("'")
        if key and val and key not in os.environ:
            os.environ[key] = val
            loaded[key] = val
    return loaded


def find_webex_cli(explicit: str | None = None) -> str | None:
    """Locate the local `@webex/cli` executable, including common nvm/Homebrew paths for launchd environments."""
    if explicit and Path(explicit).is_file():
        return explicit
    found = shutil.which("webex")
    if found:
        return found
    home = Path.home()
    candidates = sorted(home.glob(".nvm/versions/node/*/bin/webex"), reverse=True)
    candidates += [Path("/opt/homebrew/bin/webex"), Path("/usr/local/bin/webex")]
    for p in candidates:
        if p.is_file():
            return str(p)
    return None


def _chunk_text(text: str, limit: int = 3900) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in text.splitlines(keepends=True):
        if cur_len + len(line) > limit and cur:
            chunks.append("".join(cur).rstrip())
            cur, cur_len = [], 0
        cur.append(line)
        cur_len += len(line)
    if cur:
        chunks.append("".join(cur).rstrip())
    return chunks


def format_report_markdown(report: WatchReport) -> str:
    """Format a WatchReport as clean Markdown readable in both Webex and Telegram."""
    crit = sum(1 for a in report.alerts if a.severity == "critical")
    warn = sum(1 for a in report.alerts if a.severity == "warning")
    info = sum(1 for a in report.alerts if a.severity == "info")
    counts = ", ".join(p for p in (
        f"{crit} critical" if crit else "",
        f"{warn} warning" if warn else "",
        f"{info} info" if info else "",
    ) if p)
    lines = [
        f"**Niveshak Watch ({report.as_of})** — {counts}",
        f"Regime: {report.market_regime or 'unknown'}"
        + (f" · VIX: {report.india_vix:.1f}" if report.india_vix is not None else "")
        + f" · Holdings checked: {report.holdings_checked}",
        "",
    ]
    ordered = sorted(report.alerts, key=lambda a: (_SEV_ORDER.get(a.severity, 9), a.symbol or "", a.category))
    for a in ordered:
        icon = _SEV_ICON.get(a.severity, "•")
        tag = f"`{a.symbol}` " if a.symbol else ""
        lines.append(f"- {icon} **{a.title}** ({tag}{a.category}): {a.detail}")
    if report.llm_notes:
        lines += ["", "**AI Deep-Check (critical alerts)**"]
        for sym, note in report.llm_notes.items():
            lines.append(f"- **`{sym}`**: {note}")
    if report.report_path:
        lines += ["", f"_Saved: `{report.report_path}`_"]
    return "\n".join(lines)


_RETRYABLE_TG_STATUS = {429, 500, 502, 503, 504}


def _send_telegram(
    message: str, timeout: float = 15.0, *, retries: int = 2, retry_delay_s: float = 0.5
) -> tuple[bool, str]:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False, "skipped (set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env)"
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    attempts = max(1, int(retries))
    try:
        with httpx.Client(timeout=timeout) as client:
            for chunk in _chunk_text(message, limit=3900):
                payload = {"chat_id": chat_id, "text": chunk.replace("**", ""), "disable_web_page_preview": True}
                sent_chunk = False
                last_err = ""
                for attempt in range(attempts):
                    try:
                        r = client.post(url, json=payload)
                        if r.status_code < 400:
                            sent_chunk = True
                            break
                        last_err = f"HTTP {r.status_code}: {r.text[:160]}"
                        if r.status_code in _RETRYABLE_TG_STATUS and attempt + 1 < attempts:
                            hdr = getattr(r, "headers", None) or {}
                            ra = hdr.get("Retry-After") if hasattr(hdr, "get") else None
                            try:
                                wait_s = min(5.0, float(ra)) if ra is not None else retry_delay_s
                            except (TypeError, ValueError):
                                wait_s = retry_delay_s
                            if wait_s > 0:
                                time.sleep(wait_s)
                            continue
                        return False, last_err
                    except (httpx.TransportError, OSError) as e:
                        last_err = f"{type(e).__name__}: {e}"
                        if attempt + 1 < attempts and retry_delay_s > 0:
                            time.sleep(retry_delay_s)
                    except Exception as e:  # noqa: BLE001
                        return False, f"{type(e).__name__}: {e}"
                if not sent_chunk:
                    return False, last_err
        return True, "sent"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def _webex_cli_space_id(raw_id: str) -> str:
    """Normalize a Webex REST base64 ID (`Y2lz...`) or space URL into the raw UUID `@webex/cli` expects."""
    s = raw_id.strip()
    m = _UUID_RE.search(s)
    if m:
        return m.group(0)
    # Base64-encoded Webex room ID decodes to `<scheme>://<cluster>/ROOM/<uuid>`
    cand = s.rstrip("/").rsplit("/", 1)[-1]
    padded = cand + "=" * (-len(cand) % 4)
    try:
        decoded = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8", errors="ignore")
        m2 = _UUID_RE.search(decoded)
        if m2:
            return m2.group(0)
    except Exception:  # noqa: BLE001
        pass
    return s


def _send_webex(message: str, watch_cfg: dict, timeout: float = 20.0) -> tuple[bool, str]:
    space_id = (os.environ.get("WEBEX_SPACE_ID") or watch_cfg.get("webex_space_id") or "").strip()
    webhook = (os.environ.get("WEBEX_WEBHOOK_URL") or "").strip()
    bot_token = (os.environ.get("WEBEX_BOT_TOKEN") or "").strip()

    # Path 1: local authenticated `@webex/cli` daemon (`webex msg send <spaceId> --markdown ...`)
    cli_bin = find_webex_cli(watch_cfg.get("webex_cli_path") or None)
    if space_id and cli_bin and not bot_token:
        cli_space_id = _webex_cli_space_id(space_id)
        try:
            env = dict(os.environ)
            bin_dir = str(Path(cli_bin).parent)
            if bin_dir not in env.get("PATH", ""):
                env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            for chunk in _chunk_text(message, limit=6000):
                proc = subprocess.run(
                    [cli_bin, "msg", "send", cli_space_id, "--markdown", chunk],
                    capture_output=True, text=True, timeout=timeout, env=env, check=False,
                )
                if proc.returncode != 0:
                    err = (proc.stderr or proc.stdout or "").strip()[:180]
                    return False, f"webex cli exit {proc.returncode}: {err}"
            return True, "sent (webex cli)"
        except Exception as e:  # noqa: BLE001
            return False, f"webex cli {type(e).__name__}: {e}"

    # Path 2: Webex REST API with bot/personal token
    if bot_token and space_id:
        try:
            with httpx.Client(timeout=timeout) as client:
                for chunk in _chunk_text(message, limit=6000):
                    r = client.post(
                        "https://webexapis.com/v1/messages",
                        headers={"Authorization": f"Bearer {bot_token}"},
                        json={"roomId": space_id, "markdown": chunk},
                    )
                    if r.status_code >= 400:
                        return False, f"HTTP {r.status_code}: {r.text[:160]}"
            return True, "sent (webex api)"
        except Exception as e:  # noqa: BLE001
            return False, f"webex api {type(e).__name__}: {e}"

    # Path 3: Incoming Webhook URL
    if webhook:
        try:
            with httpx.Client(timeout=timeout) as client:
                r = client.post(webhook, json={"markdown": message[:6000]})
                if r.status_code >= 400:
                    return False, f"HTTP {r.status_code}: {r.text[:160]}"
            return True, "sent (webex webhook)"
        except Exception as e:  # noqa: BLE001
            return False, f"webex webhook {type(e).__name__}: {e}"

    return False, "skipped (set WEBEX_SPACE_ID in .env; run `webex msg spaces` to list your space IDs)"


def _send_macos(title: str, body: str) -> tuple[bool, str]:
    osa = shutil.which("osascript")
    if not osa:
        return False, "skipped (osascript unavailable)"
    script = "on run argv\ndisplay notification (item 2 of argv) with title (item 1 of argv)\nend run"
    try:
        proc = subprocess.run(
            [osa, "-e", script, title[:120], body[:240]],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if proc.returncode != 0:
            return False, f"osascript exit {proc.returncode}: {(proc.stderr or '').strip()[:120]}"
        return True, "sent (macos)"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def _resolve_outbox_path(outbox_path: Path | None = None) -> Path:
    if outbox_path is not None:
        return Path(outbox_path)
    env_p = os.environ.get("NIVESHAK_FAILED_ALERTS_PATH", "").strip()
    return Path(env_p) if env_p else FAILED_ALERTS_PATH


@contextmanager
def _outbox_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = path.with_name(path.name + ".lock")
    fh = lock_file.open("a+", encoding="utf-8")
    try:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        if fcntl is not None:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def _read_outbox_locked(path: Path) -> list[dict]:
    if not path.exists():
        return []
    entries: list[dict] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and obj.get("message"):
                entries.append(obj)
        except ValueError:
            continue
    return entries


def _write_outbox_locked(path: Path, entries: list[dict]) -> None:
    if not entries:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    body = "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n"
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, path)


def _spool_failed_alert(
    source: str,
    error: str,
    message: str,
    reason: str,
    *,
    created_at: str,
    outbox_path: Path | None = None,
) -> Path | None:
    """Persist an undelivered (already secret-redacted) failure alert for replay on the next online run."""
    path = _resolve_outbox_path(outbox_path)
    entry = {
        "created_at": created_at,
        "source": source,
        "error": _redact_secrets(error).strip()[:500],
        "message": _redact_secrets(message),
        "last_reason": _redact_secrets(reason).strip()[:240],
    }
    try:
        with _outbox_lock(path):
            items = _read_outbox_locked(path)
            items.append(entry)
            if len(items) > _MAX_SPOOLED_ALERTS:
                items = items[-_MAX_SPOOLED_ALERTS:]
            _write_outbox_locked(path, items)
        return path
    except Exception as exc:  # noqa: BLE001 - outbox must never crash failure path
        log.error("failed to spool undelivered alert (%s): %s", source, exc)
        return None


_PERM_4XX_RE = re.compile(r"\bHTTP\s+(4\d\d)\b")


def _is_permanent_telegram_4xx(reason: str) -> bool:
    """Return True for permanent Telegram 4xx client errors (400/401/403/404), excluding rate-limit 429."""
    m = _PERM_4XX_RE.search(str(reason or ""))
    return bool(m and m.group(1) != "429")


def flush_failed_alerts(*, outbox_path: Path | None = None, max_items: int = 20) -> dict[str, int]:
    """Replay spooled offline failure alerts to Telegram without holding flock across HTTP calls.

    Transient network/5xx/429 errors stop the flush and preserve remaining entries; permanent HTTP 4xx
    entries (e.g. malformed 400 payload) are dropped/logged so they never head-of-line block later alerts.
    """
    path = _resolve_outbox_path(outbox_path)
    if not path.exists():
        return {"sent": 0, "remaining": 0}
    try:
        from niveshak.agents.llm import ensure_ssl_cert_file

        load_dotenv()
        ensure_ssl_cert_file()
        limit = max(1, int(max_items))
        with _outbox_lock(path):
            all_items = _read_outbox_locked(path)
            if not all_items:
                _write_outbox_locked(path, [])
                return {"sent": 0, "remaining": 0}
            batch = all_items[:limit]
            tail = all_items[limit:]
            _write_outbox_locked(path, tail)

        sent = 0
        dropped = 0
        retry_items: list[dict] = []
        for idx, item in enumerate(batch):
            orig_ts = item.get("created_at") or "unknown time"
            orig_why = item.get("last_reason") or "offline"
            replay_msg = (
                f"📬 Delayed message (queued at {orig_ts}; initial send failed: {orig_why})\n\n"
                f"{item['message']}"
            )
            ok, why = _send_telegram(replay_msg)
            if ok:
                sent += 1
            elif _is_permanent_telegram_4xx(why):
                dropped += 1
                log.error(
                    "DROPPING_PERMANENT_4XX_OUTBOX_ALERT (%s): %s",
                    item.get("source") or "unknown",
                    _redact_secrets(why),
                )
            else:
                # Transient network/5xx/429 error — keep this and subsequent entries intact for next online run.
                retry_items.extend(batch[idx:])
                break

        with _outbox_lock(path):
            cur = _read_outbox_locked(path)
            merged = (retry_items + cur)[-_MAX_SPOOLED_ALERTS:] if retry_items else cur
            if retry_items:
                _write_outbox_locked(path, merged)
            rem_count = len(merged)
        res = {"sent": sent, "remaining": rem_count}
        if dropped > 0:
            res["dropped"] = dropped
        return res
    except Exception as exc:  # noqa: BLE001 - replay is best-effort and must never crash caller
        log.error("flush_failed_alerts failed: %s", exc)
        return {"sent": 0, "remaining": -1}


def dispatch_markdown(
    title: str,
    message: str,
    watch_cfg: dict,
    *,
    outbox_path: Path | None = None,
    auto_flush: bool = True,
    spool_on_failure: bool = False,
    alert_source: str = "",
) -> dict[str, tuple[bool, str]]:
    """Send a Markdown digest/alert across all enabled channels independently; one failure never blocks another."""
    from niveshak.agents.llm import ensure_ssl_cert_file

    load_dotenv()
    ensure_ssl_cert_file()
    channels = watch_cfg.get("channels") or {}
    results: dict[str, tuple[bool, str]] = {}
    if channels.get("telegram", True):
        results["telegram"] = _send_telegram(message)
        if results["telegram"][0]:
            if auto_flush:
                flush_failed_alerts(outbox_path=outbox_path)
        elif spool_on_failure and not str(results["telegram"][1] or "").startswith("skipped ("):
            now_str = datetime.now(_IST).strftime("%Y-%m-%d %H:%M IST")
            src = alert_source or title
            sp = _spool_failed_alert(
                src, title, message, str(results["telegram"][1] or ""), created_at=now_str, outbox_path=outbox_path
            )
            if sp is not None:
                results["outbox"] = (True, f"spooled ({sp.name})")
            log.error("TELEGRAM_DIGEST_ALERT_UNDELIVERED (%s): %s", src, results["telegram"][1])
    if channels.get("webex", True):
        results["webex"] = _send_webex(message, watch_cfg)
    if channels.get("macos", False):
        first_body = next((ln.lstrip("-•* ").strip() for ln in message.splitlines()[1:] if ln.strip()), title)
        results["macos"] = _send_macos(title, first_body)
    return results


def dispatch_notifications(report: WatchReport, watch_cfg: dict) -> dict[str, tuple[bool, str]]:
    """Send WatchReport across all enabled channels independently; an undelivered report is queued for retry."""
    msg = format_report_markdown(report)
    top = report.alerts[0].title if report.alerts else "Portfolio alert"
    return dispatch_markdown(
        f"Niveshak Watch ({len(report.alerts)} alert(s))", msg, watch_cfg, spool_on_failure=True
    ) if msg else {
        "macos": (False, top)
    }


def notify_failure(
    source: str,
    error: str,
    *,
    detail: str = "",
    watch_cfg: dict | None = None,
    outbox_path: Path | None = None,
) -> dict[str, tuple[bool, str]]:
    """Fail-safe failure notifier: always attempts Telegram, spools to local outbox if offline, and never raises."""
    try:
        load_dotenv()
        now_str = datetime.now(_IST).strftime("%Y-%m-%d %H:%M IST")
        clean_err = _redact_secrets(error).strip()[:500]
        clean_detail = _redact_secrets(detail).strip()[:2200]
        lines = [
            f"🚨 **Niveshak Failure · {source}**",
            f"Time: {now_str}",
            f"Error: {clean_err}",
        ]
        if clean_detail:
            lines += ["", clean_detail]
        msg = "\n".join(lines)
        # Always force Telegram enabled on failures even if watch_cfg failed to load or had empty channels.
        base_cfg = dict(watch_cfg or {})
        ch = dict(base_cfg.get("channels") or {})
        ch["telegram"] = True
        base_cfg["channels"] = ch
        import inspect

        if outbox_path is not None and "outbox_path" in inspect.signature(dispatch_markdown).parameters:
            res = dispatch_markdown(f"Niveshak Failure · {source}", msg, base_cfg, outbox_path=outbox_path)
        else:
            res = dispatch_markdown(f"Niveshak Failure · {source}", msg, base_cfg)
        tg = res.get("telegram")
        if tg and not tg[0]:
            tg_reason = str(tg[1] or "")
            spooled_note = ""
            if not tg_reason.startswith("skipped ("):
                sp = _spool_failed_alert(
                    source, clean_err, msg, tg_reason, created_at=now_str, outbox_path=outbox_path
                )
                if sp is not None:
                    spooled_note = f" (spooled to {sp})"
                    res["outbox"] = (True, f"spooled ({sp.name})")
            if "macos" not in res:
                res["macos_fallback"] = _send_macos(f"Niveshak Failure · {source}", clean_err)
            log.error("TELEGRAM_FAILURE_ALERT_UNDELIVERED (%s): %s%s", source, tg_reason, spooled_note)
        return res
    except Exception as exc:  # noqa: BLE001 - failure alert path must never crash caller
        log.error("notify_failure itself failed (%s): %s", source, exc)
        return {"telegram": (False, f"{type(exc).__name__}: {exc}")}


def format_scan_digest(
    universe: str,
    rows: list[tuple],
    *,
    held_symbols: set[str] | None = None,
    watchlist_symbols: set[str] | None = None,
    crowding=None,
    ranking_metric: str = "momentum_12_1",
    top_n: int = 5,
    portfolio: dict | None = None,
    portfolio_cfg: dict | None = None,
    tax_cfg: dict | None = None,
    total_universe_size: int | None = None,
    capital: float | None = None,
) -> str | None:
    """Format a concise Telegram/Webex opportunity digest after a scheduled universe scan.

    When `portfolio` is provided, splits ideas into the two actionable paths:
      - Option 1: Buy directly using available free cash (exact shares & Rs from `allocate()`).
      - Option 2: Funded Swap — sell weakest holding(s) to fund stronger skipped BUYs (with est. tax + STT).
    """
    from niveshak.agents.graph import portfolio_symbols
    from niveshak.models import Rating

    if not rows:
        return None
    pf = portfolio or {}
    pf_held, pf_watch = portfolio_symbols(pf)
    held = {s.upper() for s in (held_symbols or set())} | set(pf_held)
    watch = ({s.upper() for s in (watchlist_symbols or set())} | set(pf_watch)) - held
    as_of = rows[0][0].as_of

    def _mom_key(m) -> float:
        tm = m.facts["technical"].metrics if "technical" in m.facts else {}
        if ranking_metric == "vol_adj_momentum" and tm.get("vol_adj_momentum") is not None:
            return float(tm["vol_adj_momentum"])
        if tm.get("momentum_12_1_pct") is not None:
            return float(tm["momentum_12_1_pct"])
        return float(m.composite_score)

    def _fmt_pick(m, prefix: str = "") -> str:
        tm = m.facts["technical"].metrics if "technical" in m.facts else {}
        mom = tm.get("momentum_12_1_pct")
        pct = tm.get("momentum_pct_rank")
        flags = [g.name for g in m.gates if not g.passed and g.effect == "flag"]
        px = f"Rs {m.price:,.2f}" if m.price is not None else "n/a"
        stop = f"stop Rs {m.invalidation_price:,.0f}" if m.invalidation_price else ""
        mom_s = f"mom {mom:+.0f}% (p{pct:.0f})" if (mom is not None and pct is not None) else ""
        flag_s = f" · ⚠️ flags: {', '.join(flags)}" if flags else ""
        incident = incident_flag(m)
        flag_s += f" · ⚠️ {incident}" if incident else ""
        tag_s = " *(held)*" if m.symbol in held else (" ⭐ *(watchlist)*" if m.symbol in watch else "")
        parts = [p for p in (m.industry or "", px, f"score {m.composite_score}", mom_s, stop) if p]
        return f"- {prefix}**`{m.symbol}`**{tag_s}: " + " · ".join(parts) + flag_s

    buys = [(m, prev) for m, prev in rows if m.rating == Rating.BUY]
    new_upgrades = sorted(
        [m for m, prev in buys if prev is not None and prev != Rating.BUY.value],
        key=_mom_key,
        reverse=True,
    )
    held_downgrades = [
        (m, prev) for m, prev in rows
        if m.symbol in held and m.rating != Rating.BUY
    ]
    upgrade_syms = {m.symbol for m in new_upgrades}

    plan = None
    if portfolio is not None and portfolio_cfg is not None:
        from niveshak.analytics.portfolio import allocate
        from niveshak.config import get_settings

        default_cap = float((get_settings().get("risk") or {}).get("capital", 1_000_000))
        cap = float(capital or pf.get("capital") or default_cap)
        eff_pcfg = dict(portfolio_cfg)
        if not int(eff_pcfg.get("max_trades_per_day") or 0) and pf.get("max_trades_per_day") is not None:
            eff_pcfg["max_trades_per_day"] = int(pf["max_trades_per_day"])
        plan = allocate([m for m, _ in rows], cap, eff_pcfg, tax_cfg or {}, pf, today=as_of)

    direct_buys = [r for r in (plan.rows if plan else []) if r.action in ("BUY", "ADD")]
    swaps = plan.swap_suggestions if plan else []
    top_unheld = sorted(
        [m for m, _ in buys if m.symbol not in held and m.symbol not in upgrade_syms],
        key=_mom_key,
        reverse=True,
    )[: max(0, int(top_n))]

    if not new_upgrades and not held_downgrades and not direct_buys and not swaps and not top_unheld:
        return None

    regime = next(
        (m.facts["macro_news"].metrics.get("market_regime") for m, _ in rows if "macro_news" in m.facts),
        "unknown",
    )
    vix = next(
        (m.facts["macro_news"].metrics.get("india_vix") for m, _ in rows
         if "macro_news" in m.facts and m.facts["macro_news"].metrics.get("india_vix") is not None),
        None,
    )
    scope_s = (
        f" · {len(rows)} finalists from {total_universe_size} stocks"
        if total_universe_size and total_universe_size > len(rows)
        else f" out of {len(rows)} stocks"
    )
    lines = [
        f"**Niveshak Opportunity Scan ({universe} · {as_of})** — "
        f"{len(buys)} BUYs ({len(new_upgrades)} new upgrade(s)){scope_s}",
        f"Regime: {regime}"
        + (f" · VIX: {vix:.1f}" if vix is not None else "")
        + (f" · Crowding: {crowding.level} ({crowding.crowding_score}/100)" if crowding is not None else ""),
    ]

    if held_downgrades:
        lines += ["", "🔴 **Your Holdings Dropped Out of BUY**"]
        for m, prev in held_downgrades:
            tm = m.facts["technical"].metrics if "technical" in m.facts else {}
            mp = tm.get("momentum_pct_rank")
            mp_s = f" · mom rank {mp:.0f}/100" if mp is not None else ""
            prev_s = f"{prev} → " if prev and prev != m.rating.value else ""
            px_s = f"Rs {m.price:,.2f}" if m.price is not None else "price n/a"
            stop_s = f"; stop Rs {m.invalidation_price:,.0f}" if m.invalidation_price is not None else ""
            lines.append(f"- **`{m.symbol}`**: {prev_s}**{m.rating.value}** ({px_s}{mp_s}{stop_s})")

    if new_upgrades:
        lines += ["", f"🟢 **New BUY Upgrades ({len(new_upgrades)})**"]
        for m in new_upgrades[:8]:
            lines.append(_fmt_pick(m, "🆕 "))

    if plan is not None:
        if direct_buys:
            lines += [
                "",
                f"💰 **Option 1 — Buy Directly with Available Cash ({len(direct_buys)} pick(s))**:",
            ]
            for r in direct_buys[: max(1, int(top_n))]:
                stop_s = f" · stop Rs {r.stop_price:,.0f}" if r.stop_price else ""
                note_s = f" · {r.reason}" if r.reason else ""
                w_tag = " ⭐" if r.symbol in watch else ""
                lines.append(
                    f"- **{r.action} `{r.symbol}`**{w_tag}: {r.delta_qty:+d} sh @ Rs {r.price:,.2f} "
                    f"(Rs {r.target_amount:,.0f}, {r.target_pct:.1f}% cap · rank {r.rank_score}{stop_s}){note_s}"
                )
        else:
            lines += [
                "",
                f"💰 **Option 1 — Buy Directly:** Portfolio is at its deployment/position limit "
                f"({plan.deployed_pct}% deployed, Rs {plan.cash_amount:,.0f} cash left) — no room for a direct buy.",
            ]

        if swaps:
            lines += [
                "",
                f"🔄 **Option 2 — Swap Ideas (Sell weaker holding → Buy stronger pick)** ({len(swaps)}):",
            ]
            for sw in swaps:
                fric = sw.est_sell_tax + sw.est_switch_costs
                topup = f" + Rs {sw.cash_topup_needed:,.0f} cash" if sw.cash_topup_needed > 0 else ""
                note_s = f" · {sw.note}" if sw.note else ""
                lines.append(
                    f"- **SELL `{sw.sell_symbol}`** ({sw.sell_qty} sh, rank {sw.sell_rank:g}, "
                    f"net Rs {sw.sell_proceeds_net:,.0f}) → **BUY `{sw.buy_symbol}`** "
                    f"({sw.buy_qty} sh, Rs {sw.buy_amount:,.0f}{topup}, rank {sw.buy_rank:g}, "
                    f"upgrade +{sw.rank_upgrade:g} · est. tax+STT Rs {fric:,.0f}){note_s}"
                )
        elif not direct_buys:
            lines += [
                "",
                "🔄 **Option 2 — Swap Ideas:** None clear the minimum momentum-upgrade bar after tax & STT — stay invested.",
            ]
    elif top_unheld:
        lines += ["", f"⭐ **Top Unheld BUY Opportunities (top {len(top_unheld)})**"]
        for m in top_unheld:
            lines.append(_fmt_pick(m))

    lines += [
        "",
        "_Next step: run `uv run niveshak allocate --portfolio portfolio.yaml` to size & LLM-audit any picks before trading._",
    ]
    return "\n".join(lines)


def send_test_notification(watch_cfg: dict) -> dict[str, tuple[bool, str]]:
    """Send a short test ping to every enabled channel to verify credentials and delivery."""
    ping = "**Niveshak Watch — Test Ping**\nNotifications are wired up. Quiet days stay silent; alerts fire only when triggered."
    return dispatch_markdown("Niveshak Watch", ping, watch_cfg)
