# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Shared HTTP session: browser-like headers, thread-local sessions, per-host throttling, retry with back-off."""

from __future__ import annotations

import ipaddress
import random
import socket
import threading
import time
from urllib.parse import urljoin, urlparse

import requests
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0 Safari/537.36"
)
DEFAULT_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept-Language": "en-IN,en;q=0.9",
    "Accept": "text/html,application/json,application/xml;q=0.9,*/*;q=0.8",
}


class HttpError(RuntimeError):
    def __init__(self, url: str, status: int):
        super().__init__(f"HTTP {status} for {url}")
        self.status = status


def validate_public_url(url: str) -> str:
    """Reject non-HTTP(S) URLs and hosts resolving to loopback/private/link-local addresses (SSRF guard)."""
    u = (url or "").strip()
    parsed = urlparse(u)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"invalid URL: {url!r}")
    host = parsed.hostname
    if host.lower() in ("localhost", "localhost.localdomain"):
        raise ValueError(f"disallowed local host: {host!r}")
    try:
        ip = ipaddress.ip_address(host)
        addrs = [ip]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
            addrs = [ipaddress.ip_address(info[4][0]) for info in infos]
        except OSError:
            return u  # let requests handle DNS errors / test monkeypatches cleanly
    for addr in addrs:
        if (
            addr.is_private or addr.is_loopback or addr.is_link_local
            or addr.is_multicast or addr.is_reserved or addr.is_unspecified
        ):
            raise ValueError(f"disallowed non-public address for {host!r}: {addr}")
    return u


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, HttpError):
        return exc.status == 429 or exc.status >= 500
    return isinstance(exc, (requests.ConnectionError, requests.Timeout))


class HttpClient:
    def __init__(self, min_interval_s: dict[str, float] | None = None, timeout: float = 20.0):
        self._local = threading.local()
        self.min_interval = min_interval_s or {}
        self.timeout = timeout
        self._next_slot: dict[str, float] = {}
        self._cooldown_until: dict[str, float] = {}
        self._lock = threading.Lock()

    @property
    def session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update(DEFAULT_HEADERS)
            self._local.session = sess
        return sess

    def _throttle(self, host: str) -> None:
        interval = self.min_interval.get(host, 0.0)
        with self._lock:
            now = time.monotonic()
            cooldown = self._cooldown_until.get(host, 0.0)
            if not interval and cooldown <= now:
                return
            slot = max(now, self._next_slot.get(host, 0.0), cooldown)
            jitter = random.uniform(0.0, min(0.5, interval * 0.2)) if interval else 0.0
            self._next_slot[host] = slot + interval + jitter
        wait = slot - now
        if wait > 0:
            time.sleep(wait)

    def _note_429(self, host: str, resp: requests.Response) -> None:
        """Pause all concurrent requests to ``host`` on HTTP 429, honoring ``Retry-After`` with jitter."""
        ra = (resp.headers.get("Retry-After") or "").strip() if hasattr(resp, "headers") else ""
        try:
            delay = float(ra)
        except ValueError:
            delay = max(5.0, self.min_interval.get(host, 0.0) * 2.0)
        delay = min(max(delay, 1.0), 60.0) + random.uniform(0.0, 1.0)
        until = time.monotonic() + delay
        with self._lock:
            self._cooldown_until[host] = max(self._cooldown_until.get(host, 0.0), until)

    @retry(
        retry=retry_if_exception(_retryable),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1.5, min=1, max=10),
        reraise=True,
    )
    def get(self, url: str, **kwargs) -> requests.Response:
        host = urlparse(url).netloc
        self._throttle(host)
        kwargs.setdefault("timeout", self.timeout)
        resp = self.session.get(url, **kwargs)
        if resp.status_code == 429:
            self._note_429(host, resp)
        if resp.status_code >= 400:
            raise HttpError(url, resp.status_code)
        return resp

    def get_bytes_limited(self, url: str, max_bytes: int = 15 * 1024 * 1024, max_redirects: int = 5, **kwargs) -> bytes:
        """Stream a public HTTP(S) resource up to ``max_bytes``, re-validating every redirect hop against SSRF."""
        cur = validate_public_url(url)
        kwargs.setdefault("timeout", self.timeout)
        kwargs["stream"] = True
        kwargs["allow_redirects"] = False
        for _ in range(max_redirects + 1):
            host = urlparse(cur).netloc
            self._throttle(host)
            with self.session.get(cur, **kwargs) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("Location")
                    if not loc:
                        raise HttpError(cur, resp.status_code)
                    cur = validate_public_url(urljoin(cur, loc))
                    continue
                if resp.status_code == 429:
                    self._note_429(host, resp)
                if resp.status_code >= 400:
                    raise HttpError(cur, resp.status_code)
                cl = resp.headers.get("Content-Length")
                if cl and cl.isdigit() and int(cl) > max_bytes:
                    raise ValueError(f"response too large ({int(cl)} > {max_bytes} bytes)")
                chunks = []
                total = 0
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(f"response exceeded {max_bytes} byte limit")
                    chunks.append(chunk)
                return b"".join(chunks)
        raise ValueError(f"too many redirects (>{max_redirects}) for {url}")

    def get_json(self, url: str, **kwargs):
        resp = self.get(url, **kwargs)
        try:
            return resp.json()
        except ValueError as e:
            raise ValueError(f"Non-JSON response from {url}: {resp.text[:120]!r}") from e
