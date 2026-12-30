"""Explorer holiday-aware stop evaluation, code-enforced up-only trailing stops, and split/bonus freeze guard."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from niveshak.analytics import macro as macro_mod
from niveshak.kernel.cycle import next_trading_day
from niveshak.kernel.risk import OrderProposal
from niveshak.kernel.sentinel import _has_recent_split_or_bonus
from niveshak.kernel.store import BookStore
from niveshak.models import NewsItem


class StopEvaluation(BaseModel):
    exits: list[OrderProposal] = Field(default_factory=list)
    trailed_stops: list[str] = Field(default_factory=list)
    frozen_symbols: list[str] = Field(default_factory=list)
    alerts: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def is_last_trading_day_of_week(bar_date: date, holidays: set[date] | None = None) -> bool:
    """Holiday-aware week-end detector: True when the next NSE trading session falls in a later ISO week.

    Fixes Friday-holiday skip (e.g., Thursday 2027-03-25 before Good Friday 2027-03-26 returns True).
    """
    nxt = next_trading_day(bar_date, holidays or set())
    return nxt.isocalendar()[:2] != bar_date.isocalendar()[:2]


def enforce_up_only_stop(current_stop: float | None, proposed_stop: float) -> float:
    """Hard invariant: stops may only move upward, never lowered by an LLM or thesis revision."""
    if proposed_stop <= 0:
        raise ValueError(f"stop_price must be positive, got {proposed_stop}")
    if current_stop is not None and float(current_stop) > 0:
        return round(max(float(current_stop), float(proposed_stop)), 2)
    return round(float(proposed_stop), 2)


def is_valid_pyramid_add(avg_entry_price: float, current_price: float, current_stop: float | None) -> tuple[bool, str]:
    """Allow adding ONLY when the trade is working above entry and well above stop (blocks averaging down)."""
    if current_stop is not None and current_price <= current_stop:
        return False, f"blocked add: price Rs {current_price:,.2f} <= stop Rs {current_stop:,.2f}"
    if current_price < avg_entry_price * 1.02:
        return False, f"blocked averaging down: price Rs {current_price:,.2f} < entry +2% (Rs {avg_entry_price * 1.02:,.2f})"
    return True, "ok"


def evaluate_explorer_stops(
    bs: BookStore,
    book_id: str,
    *,
    latest_session: date,
    prices_map: dict[str, pd.DataFrame],
    proposed_stops: dict[str, float] | None = None,
    holidays: set[date] | None = None,
    stop_cadence: str = "weekly",
    announcements_fn: Callable[[str], list[NewsItem]] | None = None,
    corp_actions_fn: Callable[[str], list[dict[str, Any]]] | None = None,
    hard_surveillance_symbols: set[str] | None = None,
    avoid_symbols: set[str] | None = None,
    stale_symbols: set[str] | None = None,
    dry_run: bool = False,
) -> StopEvaluation:
    """Evaluate splits, AVOID memos, hard surveillance, NSE governance vetoes, up-only stops, and weekly/daily stops."""
    rep = StopEvaluation()
    proposed = proposed_stops or {}
    stale = stale_symbols or set()
    hard_surv = {s.upper() for s in (hard_surveillance_symbols or set())}
    avoid_set = {s.upper() for s in (avoid_symbols or set())}
    frozen = bs.frozen_symbols(book_id)
    hol = holidays or set()

    lots_by_sym: dict[str, list[dict[str, Any]]] = {}
    for lt in bs.open_lots(book_id):
        lots_by_sym.setdefault(lt["symbol"], []).append(lt)

    for sym, lots in sorted(lots_by_sym.items()):
        tot_qty = sum(int(lt["remaining_qty"]) for lt in lots)
        if tot_qty <= 0:
            continue
        ind = lots[0]["industry"]
        if sym in frozen:
            rep.warnings.append(f"{sym}: frozen ({frozen[sym]['reason']}); stop check skipped")
            continue

        # 1. Corporate-action split/bonus guard
        actions = corp_actions_fn(sym) if corp_actions_fn else []
        ca_hit = _has_recent_split_or_bonus(actions, latest_session)
        if ca_hit:
            msg = f"corporate action split/bonus detected: {ca_hit} — frozen pending adjustment"
            if not dry_run:
                bs.freeze_symbol(book_id, sym, msg)
            rep.frozen_symbols.append(sym)
            rep.alerts.append(f"FREEZE {sym}: {msg}")
            continue

        df = prices_map.get(sym)
        last_close = (
            float(df["Close"].iloc[-1])
            if isinstance(df, pd.DataFrame) and not df.empty and pd.notna(df["Close"].iloc[-1])
            else None
        )

        # 2. Deterministic AVOID memo veto, hard NSE surveillance (ASM Stage II+/GSM/ESM), or own NSE Reg-30 veto
        gov_reason = None
        if sym in avoid_set:
            gov_reason = f"governance veto: latest memo rated AVOID ({sym})"
        elif sym in hard_surv:
            gov_reason = f"holding entered hard NSE surveillance ({sym})"
        elif announcements_fn is not None:
            cutoff = datetime.combine(latest_session - timedelta(days=3), datetime.min.time())
            for item in announcements_fn(sym) or []:
                if item.published and item.published < cutoff:
                    continue
                _imp, veto = macro_mod.classify_event(item.title)
                if veto:
                    gov_reason = f"deterministic NSE governance veto: {item.title[:100]}"
                    break
        if gov_reason:
            px = last_close or float(lots[-1]["buy_price"])
            rep.exits.append(
                OrderProposal(
                    symbol=sym, industry=ind, side="SELL", action="EXIT",
                    qty=tot_qty, decision_price=px, reason=gov_reason,
                )
            )
            rep.alerts.append(f"EXIT {sym}: {gov_reason}")
            continue

        # 3. Missing/stale price never causes a fake stop exit
        if df is None or df.empty or last_close is None or sym in stale:
            rep.warnings.append(f"{sym}: fresh price unavailable; stop check skipped")
            continue

        # 4. Anomalous >45% single-bar drop guard (unadjusted split / bad bar)
        if len(df) >= 2:
            prev_c = float(df["Close"].iloc[-2])
            if prev_c > 0 and (last_close / prev_c - 1.0) <= -0.45:
                msg = f"anomalous single-bar drop {(last_close / prev_c - 1.0) * 100:.1f}% — frozen"
                if not dry_run:
                    bs.freeze_symbol(book_id, sym, msg)
                rep.frozen_symbols.append(sym)
                rep.alerts.append(f"FREEZE {sym}: {msg}")
                continue

        # 5. Strictly up-only trailing stop update
        cur_stops = [float(lt["stop_price"]) for lt in lots if lt.get("stop_price") is not None]
        cur_max = max(cur_stops) if cur_stops else None
        if sym in proposed and proposed[sym] and proposed[sym] > 0:
            enforced = enforce_up_only_stop(cur_max, float(proposed[sym]))
            if cur_max is None or enforced > cur_max:
                if not dry_run:
                    bs.update_trailing_stop(book_id, sym, enforced)
                    lots = bs.open_lots(book_id, sym)
                if cur_max is not None:
                    rep.trailed_stops.append(f"{sym} ({cur_max:,.2f} -> {enforced:,.2f})")
                cur_max = enforced

        if not cur_max or cur_max <= 0:
            continue

        bar_date = df.index[-1].date()
        is_week_end = is_last_trading_day_of_week(bar_date, hol)
        gap_pct = (last_close / cur_max - 1.0) * 100.0

        if stop_cadence == "daily" and last_close < cur_max:
            why = f"daily close Rs {last_close:,.2f} < stop Rs {cur_max:,.2f} ({gap_pct:+.1f}%)"
            rep.exits.append(
                OrderProposal(
                    symbol=sym, industry=ind, side="SELL", action="EXIT",
                    qty=tot_qty, decision_price=last_close, reason=why,
                )
            )
            rep.alerts.append(f"EXIT {sym}: {why}")
        elif last_close < cur_max and is_week_end:
            why = f"week-end close ({bar_date}) Rs {last_close:,.2f} < stop Rs {cur_max:,.2f} ({gap_pct:+.1f}%)"
            rep.exits.append(
                OrderProposal(
                    symbol=sym, industry=ind, side="SELL", action="EXIT",
                    qty=tot_qty, decision_price=last_close, reason=why,
                )
            )
            rep.alerts.append(f"EXIT {sym}: {why}")
        elif gap_pct <= -5.0:
            rep.alerts.append(
                f"ALERT {sym}: midweek close Rs {last_close:,.2f} is {gap_pct:+.1f}% below stop Rs {cur_max:,.2f}"
            )
    return rep
