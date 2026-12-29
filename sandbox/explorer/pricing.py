"""Serial Yahoo 1-minute live pricing, 5-completed-bar volume check, no-band circuit check, and pre-Trader sell deferral."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf
from pydantic import BaseModel

from niveshak.kernel.store import BookStore

log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")


class LiveQuote(BaseModel):
    symbol: str
    ltp: float | None = None
    bar_ts_ist: datetime | None = None
    age_minutes: float | None = None
    vol_completed_bars: float = 0.0
    fresh: bool = False
    reason: str = ""


def validate_1m_bars(
    symbol: str,
    df: pd.DataFrame | None,
    *,
    now_ist: datetime,
    max_age_minutes: float = 5.0,
    min_completed_bars: int = 5,
) -> LiveQuote:
    """Validate Yahoo 1m bars: latest bar <= max_age_minutes AND cumulative volume > 0 over last N completed bars.

    Yahoo's newest (in-progress) 1m bar frequently prints Volume=0; checking the last 5 completed bars avoids
    rejecting valid live quotes while still blocking dead/frozen illiquid counters. Never falls back to daily close.
    """
    sym = symbol.strip().upper()
    if df is None or df.empty or "Close" not in df.columns:
        return LiveQuote(symbol=sym, fresh=False, reason="no 1m bars returned")

    clean = df.dropna(subset=["Close"]).copy()
    if clean.empty:
        return LiveQuote(symbol=sym, fresh=False, reason="all 1m Close values NaN")

    idx = clean.index
    if idx.tz is None:
        idx_ist = idx.tz_localize(IST)
    else:
        idx_ist = idx.tz_convert(IST)
    clean.index = idx_ist

    now_i = now_ist.astimezone(IST)
    last_ts = clean.index[-1].to_pydatetime()
    age_min = (now_i - last_ts).total_seconds() / 60.0
    ltp = float(clean["Close"].iloc[-1])

    if ltp <= 0:
        return LiveQuote(symbol=sym, bar_ts_ist=last_ts, age_minutes=round(age_min, 2), fresh=False, reason="non-positive LTP")
    if age_min > float(max_age_minutes) or age_min < -2.0:
        return LiveQuote(
            symbol=sym,
            ltp=round(ltp, 4),
            bar_ts_ist=last_ts,
            age_minutes=round(age_min, 2),
            fresh=False,
            reason=f"stale 1m quote (age {age_min:.1f}m > {max_age_minutes:g}m)",
        )

    # Exclude the newest in-progress bar when >= 2 bars exist; check cumulative volume across last N completed bars.
    completed = clean.iloc[:-1] if len(clean) >= 2 else clean
    tail = completed.iloc[-max(1, int(min_completed_bars)) :]
    vol_sum = float(tail["Volume"].fillna(0.0).sum()) if "Volume" in tail.columns else 0.0
    if vol_sum <= 0.0:
        return LiveQuote(
            symbol=sym,
            ltp=round(ltp, 4),
            bar_ts_ist=last_ts,
            age_minutes=round(age_min, 2),
            vol_completed_bars=0.0,
            fresh=False,
            reason=f"zero volume over last {min_completed_bars} completed 1m bars",
        )

    return LiveQuote(
        symbol=sym,
        ltp=round(ltp, 4),
        bar_ts_ist=last_ts,
        age_minutes=round(age_min, 2),
        vol_completed_bars=round(vol_sum, 2),
        fresh=True,
        reason="ok",
    )


def _download_1m_single(symbol: str) -> pd.DataFrame:
    return yf.Ticker(f"{symbol}.NS").history(period="1d", interval="1m", auto_adjust=False, raise_errors=False)


def fetch_serial_1m_quotes(
    symbols: list[str],
    *,
    now_ist: datetime | None = None,
    max_age_minutes: float = 5.0,
    min_completed_bars: int = 5,
    timeout_s: float = 15.0,
    retries: int = 2,
    fetcher: Callable[[str], pd.DataFrame] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, LiveQuote]:
    """Fetch Yahoo 1m quotes serially (one stock at a time with per-call timeout) to eliminate SQLite cache locks."""
    now_i = (now_ist or datetime.now(IST)).astimezone(IST)
    fn = fetcher or _download_1m_single
    out: dict[str, LiveQuote] = {}
    ordered = list(dict.fromkeys(s.strip().upper() for s in symbols if s))
    total = len(ordered)

    for idx, raw_sym in enumerate(ordered, 1):
        last_err = ""
        quote: LiveQuote | None = None
        for attempt in range(max(1, int(retries) + 1)):
            pool = ThreadPoolExecutor(max_workers=1)
            try:
                fut = pool.submit(fn, raw_sym)
                df = fut.result(timeout=float(timeout_s))
                quote = validate_1m_bars(
                    raw_sym,
                    df,
                    now_ist=now_i,
                    max_age_minutes=max_age_minutes,
                    min_completed_bars=min_completed_bars,
                )
                break
            except FuturesTimeoutError:
                last_err = f"timeout after {timeout_s:g}s"
            except Exception as e:  # noqa: BLE001
                last_err = f"{type(e).__name__}: {str(e)[:120]}"
            finally:
                # Never wait=True on timeout — avoids blocking indefinitely on a hung Yahoo socket!
                pool.shutdown(wait=False, cancel_futures=True)
            if attempt < retries:
                time.sleep(0.4 * (attempt + 1))

        final_q = quote or LiveQuote(symbol=raw_sym, fresh=False, reason=f"1m fetch failed ({last_err})")
        out[raw_sym] = final_q
        if on_progress:
            status = f"Rs {final_q.ltp:,.2f} (fresh)" if (final_q.fresh and final_q.ltp) else f"skipped: {final_q.reason}"
            on_progress(f"1m quote [{idx}/{total}] {raw_sym} -> {status}")
    return out


def is_lower_circuit_locked(ltp: float, prev_close: float | None, band_pct: float | None) -> bool:
    """Return True if a banded stock is locked at lower circuit. Skips check cleanly when band_pct is None (F&O)."""
    if band_pct is None or prev_close is None or prev_close <= 0 or ltp <= 0:
        return False
    floor_px = float(prev_close) * (1.0 - float(band_pct) / 100.0 + 0.002)
    return float(ltp) <= floor_px


def defer_unexecutable_sells(
    bs: BookStore,
    book_id: str,
    *,
    session_date,
    quotes: dict[str, LiveQuote],
    prev_closes: dict[str, float] | None = None,
    price_bands: dict[str, dict[str, Any]] | None = None,
    dry_run: bool = False,
) -> tuple[list[int], list[str]]:
    """Withhold unpriced or lower-circuit-locked SELL intents BEFORE `Trader.execute_book` so `Trader` never marks them
    `UNKNOWN` and freezes the symbol. Caller MUST call `restore_deferred_sells(bs, deferred_ids)` after `execute_book`!"""
    prev = prev_closes or {}
    bands = price_bands or {}
    deferred_ids: list[int] = []
    notes: list[str] = []

    for intent in bs.list_intents(book_id, statuses=["PLANNED"], session_date=session_date):
        if intent["side"] != "SELL":
            continue
        sym = intent["symbol"]
        q = quotes.get(sym)
        reason = ""
        if q is None or not q.fresh or q.ltp is None:
            reason = f"deferred SELL {sym}: no fresh 1m quote ({q.reason if q else 'missing'})"
        else:
            band_pct = (bands.get(sym) or {}).get("band")
            if is_lower_circuit_locked(q.ltp, prev.get(sym), band_pct):
                reason = (
                    f"deferred SELL {sym}: lower-circuit lock (LTP Rs {q.ltp:,.2f}, "
                    f"prev Rs {prev.get(sym):,.2f}, band {band_pct:g}%)"
                )
        if reason:
            deferred_ids.append(int(intent["id"]))
            notes.append(reason)
            if not dry_run:
                bs.update_intent(intent["id"], status="DEFERRED", reason=reason)
    return deferred_ids, notes


def restore_deferred_sells(bs: BookStore, deferred_ids: list[int], *, dry_run: bool = False) -> None:
    """Restore withheld SELL intents back to PLANNED so the next retry slot (11:03 / 14:03) can execute them."""
    if dry_run or not deferred_ids:
        return
    for iid in deferred_ids:
        bs.update_intent(iid, status="PLANNED")
