# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""MegaBull virtual paper-trading REST client (host strictly pinned to https://api.megabull.in)."""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re
from datetime import date, datetime
from typing import Any

import httpx

from niveshak.broker.base import (
    AccountBalance,
    AuthExpiredError,
    BrokerError,
    BrokerHolding,
    BrokerOrder,
    BrokerPosition,
    BrokerTimeoutError,
    BrokerValidationError,
    CancelResult,
    DayClosedPosition,
    InstrumentAmbiguousError,
    InstrumentNotFoundError,
    InstrumentSpec,
    MarketClosedError,
    OrderRequest,
)

# Hardcoded paper-trading simulator host — never configurable so this client cannot target a real-money broker.
MEGABULL_HOST = "https://api.megabull.in"

_FNO_SUFFIX_RE = re.compile(r"\d{2}(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\d*(?:FUT|CE|PE)$", re.IGNORECASE)
_FNO_NAME_RE = re.compile(r"\b(?:FUT|CE|PE)\b", re.IGNORECASE)


def api_key_fingerprint(api_key: str) -> str:
    """Return a non-reversible SHA-256 fingerprint for key-age tracking without storing the raw secret."""
    return hashlib.sha256(api_key.strip().encode("utf-8")).hexdigest()[:24]


def _parse_dt(raw: Any) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


def _norm_equity_symbol(raw: str) -> str:
    s = raw.strip().upper()
    if s.endswith("-EQ"):
        s = s[:-3]
    return s


def _looks_like_fno(trading_symbol: str, instrument_name: str) -> bool:
    ts = trading_symbol.strip().upper()
    if _FNO_SUFFIX_RE.search(ts):
        return True
    if _FNO_NAME_RE.search(instrument_name or ""):
        return True
    return False


def _error_messages(resp: httpx.Response) -> list[str]:
    try:
        payload = resp.json()
    except Exception:  # noqa: BLE001
        return [resp.text.strip()[:300] or f"HTTP {resp.status_code}"]
    if isinstance(payload, dict):
        msgs = payload.get("message")
        if isinstance(msgs, list) and msgs:
            return [str(m) for m in msgs]
        if isinstance(msgs, str) and msgs:
            return [msgs]
        if payload.get("error"):
            return [str(payload["error"])]
    return [f"HTTP {resp.status_code}"]


class MegaBullBroker:
    """REST client for https://api.megabull.in using only the `api-key` header (never JWT Bearer)."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        timeout: float = 20.0,
        client: httpx.Client | None = None,
        mkt_send_price_zero: bool = True,
    ):
        key = (api_key if api_key is not None else os.environ.get("MEGABULL_API_KEY", "")).strip()
        if not key:
            raise AuthExpiredError("MEGABULL_API_KEY is not set in environment or .env")
        self._api_key = key
        self.key_fingerprint = api_key_fingerprint(key)
        self.timeout = float(timeout)
        self.mkt_send_price_zero = bool(mkt_send_price_zero)
        self._client = client
        self._instruments_cache: list[InstrumentSpec] | None = None
        self._token_to_symbol: dict[str, str] = {}

    def _http(self) -> httpx.Client:
        if self._client is not None:
            return self._client
        return httpx.Client(timeout=self.timeout, follow_redirects=True)

    def _request(self, method: str, path: str, *, json_body: Any = None, params: dict | None = None) -> Any:
        if not path.startswith("/"):
            raise ValueError(f"path must start with '/': {path}")
        url = f"{MEGABULL_HOST}{path}"
        headers = {"api-key": self._api_key}
        if json_body is not None:
            headers["Content-Type"] = "application/json"

        owned = self._client is None
        client = self._http()
        try:
            resp = client.request(method, url, headers=headers, json=json_body, params=params, timeout=self.timeout)
        except httpx.TimeoutException as e:
            # Never auto-retry broker requests here (especially POST /api/order/buysell which has no idempotency key).
            raise BrokerTimeoutError(f"{method} {path} timed out after {self.timeout}s: {e}") from e
        except httpx.HTTPError as e:
            raise BrokerError(f"{method} {path} transport error: {e}") from e
        finally:
            if owned:
                client.close()

        if resp.status_code == 401:
            msgs = "; ".join(_error_messages(resp))
            raise AuthExpiredError(f"MegaBull 401 on {path}: {msgs}")
        if resp.status_code == 402:
            msgs = "; ".join(_error_messages(resp))
            raise BrokerValidationError(f"MegaBull 402 access denied on {path}: {msgs}")
        if resp.status_code == 400:
            msgs = _error_messages(resp)
            joined = "; ".join(msgs)
            if any("market closed" in m.lower() for m in msgs):
                raise MarketClosedError(f"MegaBull market closed on {path}: {joined}")
            raise BrokerValidationError(f"MegaBull 400 on {path}: {joined}")
        if resp.status_code >= 500:
            msgs = "; ".join(_error_messages(resp))
            raise BrokerError(f"MegaBull {resp.status_code} on {path}: {msgs}")
        if resp.status_code >= 400:
            msgs = "; ".join(_error_messages(resp))
            raise BrokerValidationError(f"MegaBull {resp.status_code} on {path}: {msgs}")
        return resp.json()

    def _download_text(self, url: str) -> str:
        owned = self._client is None
        client = self._http()
        try:
            resp = client.get(url, timeout=max(self.timeout, 30.0))
        except httpx.TimeoutException as e:
            raise BrokerTimeoutError(f"GET {url} timed out: {e}") from e
        except httpx.HTTPError as e:
            raise BrokerError(f"GET {url} transport error: {e}") from e
        finally:
            if owned:
                client.close()
        if resp.status_code >= 400:
            raise BrokerError(f"instrument CSV download failed ({resp.status_code})")
        return resp.text

    def account(self) -> AccountBalance:
        d = self._request("GET", "/api/user/my")
        return AccountBalance(
            total_cash=float(d.get("virtualMoney") or 0.0),
            blocked_cash=float(d.get("virtualMoneyBlocked") or 0.0),
            available_cash=float(d.get("virtualMoneyLeft") or 0.0),
            brokerage_per_order=float(d.get("brokerage") if d.get("brokerage") is not None else 20.0),
            plan=str(d.get("premiumType") or "FREE"),
            email=str(d.get("emailId") or ""),
        )

    def instruments(self, *, refresh: bool = False) -> list[InstrumentSpec]:
        if self._instruments_cache is not None and not refresh:
            return list(self._instruments_cache)
        meta = self._request("GET", "/api/marketwatch/instruments")
        if not isinstance(meta, dict):
            raise BrokerError(f"unexpected instruments payload type: {type(meta).__name__}")
        dl_url = str(meta.get("downloadUrl") or "").strip()
        if not dl_url.startswith("https://"):
            raise BrokerError(f"invalid instruments downloadUrl: {dl_url!r}")
        csv_text = self._download_text(dl_url)
        reader = csv.DictReader(io.StringIO(csv_text))
        specs: list[InstrumentSpec] = []
        tok_map: dict[str, str] = {}
        for row in reader:
            tsym = str(row.get("tradingSymbol") or "").strip()
            iname = str(row.get("instrumentName") or "").strip()
            tok = str(row.get("instrumentToken") or "").strip()
            if not tsym or not tok:
                continue
            norm = _norm_equity_symbol(tsym)
            specs.append(InstrumentSpec(symbol=norm, trading_symbol=tsym, name=iname, token=tok))
            if not _looks_like_fno(tsym, iname):
                tok_map.setdefault(tok, norm)
        self._instruments_cache = specs
        self._token_to_symbol = tok_map
        return list(specs)

    def resolve_symbol(self, symbol: str, *, refresh: bool = False) -> InstrumentSpec:
        target = symbol.strip().upper().removesuffix(".NS").removesuffix(".BO")
        specs = self.instruments(refresh=refresh)
        # Prefer exact equity tradingSymbol matches (`SYM` or `SYM-EQ`) excluding F&O contracts.
        eq_exact = [
            s for s in specs
            if not _looks_like_fno(s.trading_symbol, s.name)
            and s.trading_symbol.strip().upper() in (target, f"{target}-EQ")
        ]
        # Deduplicate identical tokens if CSV repeats a row
        uniq_tokens = {s.token: s for s in eq_exact}
        if len(uniq_tokens) == 1:
            return next(iter(uniq_tokens.values()))
        if len(uniq_tokens) > 1:
            # Prefer exact `-EQ` if one is equity and another is non-EQ/index; otherwise fail closed.
            eq_only = {s.token: s for s in uniq_tokens.values() if s.trading_symbol.strip().upper() == f"{target}-EQ"}
            if len(eq_only) == 1:
                return next(iter(eq_only.values()))
            raise InstrumentAmbiguousError(
                f"symbol {target} matched multiple MegaBull tokens: "
                + ", ".join(f"{s.trading_symbol}:{s.token}" for s in uniq_tokens.values())
            )
        raise InstrumentNotFoundError(f"symbol {target} not found in MegaBull instrument list")

    def ltp(self, instrument_token: str, symbol: str = "") -> float:
        d = self._request("GET", f"/api/marketwatch/ltp/{instrument_token}")
        val = d.get("ltp")
        if val is None or float(val) <= 0:
            raise BrokerError(f"invalid LTP for token {instrument_token} ({symbol}): {d}")
        return float(val)

    def _ensure_token_map(self, token: str = "") -> None:
        """Lazily load instruments CSV so holdings()/positions()/orders_today() resolve NSE trading symbols cleanly."""
        if self._instruments_cache is not None:
            return
        if token and token in self._token_to_symbol:
            return
        try:
            self.instruments()
        except AuthExpiredError:
            raise
        except BrokerError:
            # Leave fallback to instrumentName if S3 CSV is temporarily unavailable (503).
            pass

    def _parse_order(self, d: dict, symbol_hint: str = "") -> BrokerOrder:
        tok = str(d.get("instrumentToken") or "")
        if not symbol_hint and tok:
            self._ensure_token_map(tok)
        # MegaBull quirk: OrderResponse.orderType always equals side (`type`); real execution type is `executionType`.
        exec_type = str(d.get("executionType") or "MKT").upper()
        side = str(d.get("type") or d.get("orderType") or "BUY").upper()
        sym = symbol_hint or self._token_to_symbol.get(tok) or _norm_equity_symbol(str(d.get("instrumentName") or ""))
        return BrokerOrder(
            order_id=int(d["id"]),
            instrument_token=tok,
            instrument_name=str(d.get("instrumentName") or ""),
            symbol=sym,
            side="SELL" if side == "SELL" else "BUY",
            duration=str(d.get("duration") or "CNC"),
            execution_type=exec_type,
            qty=int(d.get("qty") or 0),
            price=float(d.get("price") or 0.0),
            status=str(d.get("status") or "PENDING").upper(),
            msg=d.get("msg"),
            created_at=_parse_dt(d.get("createdTimestamp")),
            modified_at=_parse_dt(d.get("modifiedTimestamp")),
        )

    def place_order(self, req: OrderRequest) -> BrokerOrder:
        if req.duration != "CNC":
            raise BrokerValidationError("only CNC delivery orders are permitted")
        body: dict[str, Any] = {
            "instrumentToken": req.instrument_token,
            "qty": int(req.qty),
            "type": req.side,
            "duration": "CNC",
            "orderType": req.order_type,
        }
        if req.order_type == "LIMIT":
            if req.price <= 0:
                raise BrokerValidationError("LIMIT order requires positive price")
            body["price"] = float(req.price)
        elif self.mkt_send_price_zero:
            body["price"] = 0
        d = self._request("POST", "/api/order/buysell", json_body=body)
        return self._parse_order(d, symbol_hint=req.symbol)

    def cancel_orders(self, order_ids: list[int]) -> list[CancelResult]:
        if not order_ids:
            return []
        rows = self._request("PUT", "/api/order/bulk/cancel", json_body=[int(i) for i in order_ids])
        return [
            CancelResult(
                order_id=int(r["id"]),
                status="SUCCESS" if str(r.get("status")).upper() == "SUCCESS" else "FAILED",
                instrument_name=r.get("instrumentName"),
                msg=r.get("msg"),
            )
            for r in (rows or [])
        ]

    def orders_today(self) -> tuple[list[BrokerOrder], list[BrokerOrder]]:
        d = self._request("GET", "/api/order/my")
        open_orders = [self._parse_order(r) for r in (d.get("open") or [])]
        exec_orders = [self._parse_order(r) for r in (d.get("executed") or [])]
        return open_orders, exec_orders

    def holdings(self, *, include_closed_today: bool = False) -> list[BrokerHolding]:
        rows = self._request("GET", "/api/holding/my") or []
        if rows:
            self._ensure_token_map()
        out: list[BrokerHolding] = []
        for r in rows:
            qty = int(r.get("qty") or 0)
            if not include_closed_today and qty == 0:
                continue
            tok = str(r.get("instrumentToken") or "")
            iname = str(r.get("instrumentName") or "")
            sym = self._token_to_symbol.get(tok) or _norm_equity_symbol(iname)
            out.append(BrokerHolding(
                instrument_token=tok,
                instrument_name=iname,
                symbol=sym,
                qty=qty,
                side=str(r.get("type") or ("LONG" if qty > 0 else "SHORT" if qty < 0 else "NEUTRAL")),
                avg_price=float(r.get("priceAvg") or 0.0),
                avg_buy_price=float(r.get("avgBuyPrice") or 0.0),
                avg_sell_price=float(r.get("avgSellPrice") or 0.0),
                realized_pl=float(r.get("pl") or 0.0),
            ))
        return out

    def positions(self, *, include_closed_today: bool = False) -> list[BrokerPosition]:
        rows = self._request("GET", "/api/position/my") or []
        if rows:
            self._ensure_token_map()
        out: list[BrokerPosition] = []
        for r in rows:
            qty = int(r.get("qty") or 0)
            if not include_closed_today and qty == 0:
                continue
            tok = str(r.get("instrumentToken") or "")
            iname = str(r.get("instrumentName") or "")
            sym = self._token_to_symbol.get(tok) or _norm_equity_symbol(iname)
            out.append(BrokerPosition(
                instrument_token=tok,
                instrument_name=iname,
                symbol=sym,
                duration=str(r.get("duration") or "MIS"),
                qty=qty,
                side=str(r.get("type") or ("LONG" if qty > 0 else "SHORT" if qty < 0 else "NEUTRAL")),
                avg_price=float(r.get("priceAvg") or 0.0),
                realized_pl=float(r.get("pl") or 0.0),
            ))
        return out

    def day_report(self, day: date) -> list[DayClosedPosition]:
        rows = self._request("GET", f"/api/report/monthly/day/{day.isoformat()}") or []
        return [
            DayClosedPosition(
                position_id=int(r.get("id") or 0),
                duration=str(r.get("duration") or "CNC"),
                instrument_name=str(r.get("instrumentName") or ""),
                qty=int(r.get("qty") or 0),
                avg_buy_price=float(r.get("avgBuyPrice") or 0.0),
                avg_sell_price=float(r.get("avgSellPrice") or 0.0),
                realized_pl=float(r.get("pl") or 0.0),
            )
            for r in rows
        ]
