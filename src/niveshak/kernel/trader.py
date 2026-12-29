# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Idempotent MKT CNC order executor working identically across MegaBullBroker and SimBroker."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from niveshak.broker.base import (
    AuthExpiredError,
    Broker,
    BrokerError,
    BrokerOrder,
    BrokerTimeoutError,
    BrokerValidationError,
    MarketClosedError,
    OrderRequest,
)
from niveshak.kernel.store import BookStore

IST = ZoneInfo("Asia/Kolkata")


class ExecutionSummary(BaseModel):
    book_id: str
    as_of: date
    skipped_reason: str | None = None
    market_closed: bool = False
    auth_expired: bool = False
    expired_stale: int = 0
    recovered: int = 0
    filled_sells: int = 0
    filled_buys: int = 0
    skipped_buys: int = 0
    rejected: int = 0
    unknown: int = 0
    observed_ltps: dict[str, float] = Field(default_factory=dict)
    alerts: list[str] = Field(default_factory=list)


def _in_market_window(now_ist: datetime) -> bool:
    if now_ist.weekday() >= 5:
        return False
    hm = (now_ist.hour, now_ist.minute)
    return (9, 20) <= hm <= (15, 15)


def _match_broker_order(
    intent: dict,
    orders: list[BrokerOrder],
    claimed_ids: set[int],
    *,
    skew_s: int = 180,
) -> BrokerOrder | None:
    """Match an intent against today's broker orders without relying on exact price."""
    sub_at = intent.get("submitted_at")
    if isinstance(sub_at, datetime) and sub_at.tzinfo is None:
        sub_at = sub_at.replace(tzinfo=UTC)
    cands: list[BrokerOrder] = []
    for o in orders:
        if o.order_id in claimed_ids:
            continue
        if str(o.instrument_token) != str(intent["instrument_token"]):
            continue
        if o.side != intent["side"] or o.duration != "CNC" or int(o.qty) != int(intent["qty"]):
            continue
        if sub_at is not None and o.created_at is not None:
            o_ts = o.created_at.astimezone(UTC) if o.created_at.tzinfo else o.created_at.replace(tzinfo=UTC)
            if o_ts < sub_at - timedelta(seconds=skew_s):
                continue
        cands.append(o)
    if len(cands) == 1:
        return cands[0]
    return None


class Trader:
    """Executes PLANNED intents for a book: sells first, refreshes cash, checks live LTP gap, places MKT CNC buys."""

    def __init__(
        self,
        book_store: BookStore,
        broker: Broker,
        kernel_cfg: dict | None = None,
        tax_cfg: dict | None = None,
        *,
        swarm_cfg: dict | None = None,
    ):
        self.bs = book_store
        self.broker = broker
        self.cfg = kernel_cfg if kernel_cfg is not None else (swarm_cfg or {})
        self.tax_cfg = tax_cfg or {}

    def _cost_params(self) -> dict[str, float]:
        stt = float(self.tax_cfg.get("stt_delivery", 0.001))
        other_one_way = float(self.tax_cfg.get("other_costs_pct", 0.0006)) / 2.0
        slip = float(self.cfg.get("modelled_slippage_pct", 0.001))
        return {"slippage_pct": slip, "stt_pct": stt, "other_one_way_pct": other_one_way}

    def _apply_complete_fill(
        self, book_id: str, intent: dict, fill_price: float, fill_date: date, order_id: int | None, brokerage: float
    ) -> None:
        cp = self._cost_params()
        if intent["side"] == "BUY":
            self.bs.record_buy_fill(
                book_id,
                symbol=intent["symbol"],
                industry=intent.get("industry") or "Unknown",
                qty=int(intent["qty"]),
                fill_price=fill_price,
                fill_date=fill_date,
                stop_price=intent.get("stop_price"),
                brokerage_rs=brokerage,
                intent_id=intent["id"],
                **cp,
            )
        else:
            self.bs.record_sell_fill(
                book_id,
                symbol=intent["symbol"],
                qty=int(intent["qty"]),
                fill_price=fill_price,
                fill_date=fill_date,
                brokerage_rs=brokerage,
                intent_id=intent["id"],
                **cp,
            )
        self.bs.update_intent(
            intent["id"],
            status="COMPLETE",
            broker_order_id=order_id,
            fill_price=round(float(fill_price), 4),
            fill_date=fill_date,
            brokerage_rs=float(brokerage),
            resolved_at=datetime.now(UTC),
        )

    def _recover_ambiguous_intent(self, book_id: str, intent: dict, today: date, brokerage: float) -> tuple[str, str]:
        """Attempt safe recovery of a SUBMITTED/UNKNOWN intent after timeout/transport failure.

        Returns `(resolved_status, note)` where `resolved_status` is one of:
        `"COMPLETE"`, `"CANCELLED"`, `"REJECTED"`, or `"UNKNOWN"`.
        """
        claimed = self.bs.claimed_broker_order_ids(book_id)
        try:
            open_o, exec_o = self.broker.orders_today()
            matched = _match_broker_order(intent, exec_o + open_o, claimed)
        except BrokerError:
            matched = None

        if matched is not None:
            if matched.status == "COMPLETE":
                self._apply_complete_fill(book_id, intent, matched.price, today, matched.order_id, brokerage)
                self.bs.unfreeze_symbol(book_id, intent["symbol"], f"matched broker order #{matched.order_id}")
                return "COMPLETE", f"recovered COMPLETE order #{matched.order_id} @ Rs {matched.price:,.2f}"
            if matched.status == "CANCELLED":
                self.bs.update_intent(
                    intent["id"],
                    status="CANCELLED",
                    broker_order_id=matched.order_id,
                    resolved_at=datetime.now(UTC),
                    reason="matched CANCELLED broker order after timeout",
                )
                self.bs.unfreeze_symbol(book_id, intent["symbol"], f"matched cancelled order #{matched.order_id}")
                return "CANCELLED", f"recovered CANCELLED order #{matched.order_id}"
            if matched.status == "FAILED":
                fail_msg = matched.msg or "broker reported FAILED order"
                self.bs.update_intent(
                    intent["id"],
                    status="REJECTED",
                    broker_order_id=matched.order_id,
                    resolved_at=datetime.now(UTC),
                    reason=f"matched FAILED broker order: {fail_msg}",
                )
                self.bs.unfreeze_symbol(book_id, intent["symbol"], f"matched failed order #{matched.order_id}")
                return "REJECTED", f"recovered FAILED order #{matched.order_id}: {fail_msg}"
            # Still pending on broker
            self.bs.update_intent(intent["id"], broker_order_id=matched.order_id)
            return "UNKNOWN", f"order #{matched.order_id} still PENDING on broker"

        # Next-day fallback when /api/order/my rolled over midnight: check pre_trade_qty vs broker holding delta.
        sub_at = intent.get("submitted_at")
        sub_day = sub_at.date() if isinstance(sub_at, datetime) else intent["target_session_date"]
        if sub_day < today:
            try:
                holdings = self.broker.holdings(include_closed_today=False)
                cur_qty = sum(h.qty for h in holdings if h.symbol == intent["symbol"])
                expected_qty = (
                    int(intent["pre_trade_qty"]) + int(intent["qty"])
                    if intent["side"] == "BUY"
                    else int(intent["pre_trade_qty"]) - int(intent["qty"])
                )
                if cur_qty == expected_qty:
                    fill_px = float(intent["decision_price"])
                    if intent["side"] == "BUY":
                        bh = next((h for h in holdings if h.symbol == intent["symbol"]), None)
                        if bh and (bh.avg_buy_price or bh.avg_price):
                            fill_px = float(bh.avg_buy_price or bh.avg_price)
                    else:
                        try:
                            drep = self.broker.day_report(sub_day)
                            hit = next((r for r in drep if r.instrument_name.upper() == intent["symbol"]), None)
                            if hit and hit.avg_sell_price > 0:
                                fill_px = float(hit.avg_sell_price)
                        except BrokerError:
                            pass
                    self._apply_complete_fill(book_id, intent, fill_px, sub_day, None, brokerage)
                    self.bs.unfreeze_symbol(book_id, intent["symbol"], "recovered via next-day holding delta")
                    return "COMPLETE", f"recovered via holding delta ({intent['pre_trade_qty']} -> {cur_qty}) @ Rs {fill_px:,.2f}"
            except BrokerError:
                pass

        msg = f"timeout/ambiguous state for intent #{intent['id']} ({intent['side']} {intent['qty']} {intent['symbol']})"
        self.bs.update_intent(intent["id"], status="UNKNOWN", reason=msg)
        self.bs.freeze_symbol(book_id, intent["symbol"], msg)
        return "UNKNOWN", msg

    def execute_book(
        self,
        book_id: str,
        *,
        now_ist: datetime | None = None,
        dry_run: bool = False,
        holidays: set[date] | None = None,
        shared_ltps: dict[str, float] | None = None,
        force_window: bool = False,
    ) -> ExecutionSummary:
        now_ist = (now_ist or datetime.now(IST)).astimezone(IST)
        today = now_ist.date()
        summary = ExecutionSummary(book_id=book_id, as_of=today)

        hol_set = set(holidays or ())
        for raw_h in self.cfg.get("nse_holidays") or []:
            try:
                hol_set.add(date.fromisoformat(str(raw_h)))
            except ValueError:
                continue

        if not force_window and not _in_market_window(now_ist):
            summary.skipped_reason = f"outside NSE execution window 09:20-15:15 IST ({now_ist:%H:%M} IST)"
            return summary
        if not force_window and today in hol_set:
            summary.skipped_reason = f"NSE holiday ({today})"
            return summary

        book = self.bs.get_book(book_id)
        if not book:
            raise KeyError(f"unknown book: {book_id}")
        if book["status"] == "halted":
            summary.skipped_reason = f"book halted ({book.get('status_reason') or 'manual halt'})"
            return summary

        # Expire stale PLANNED intents from earlier trading sessions before placing anything.
        for intent in self.bs.list_intents(book_id, statuses=["PLANNED"]):
            if intent["target_session_date"] < today:
                if not dry_run:
                    self.bs.update_intent(
                        intent["id"],
                        status="EXPIRED",
                        resolved_at=datetime.now(UTC),
                        reason=f"expired stale intent (target {intent['target_session_date']} < {today})",
                    )
                summary.expired_stale += 1

        # Fetch account balance & brokerage rate first (catches 401 before touching intents).
        try:
            bal = self.broker.account()
        except AuthExpiredError as e:
            if not dry_run:
                self.bs.set_book_status(book_id, "halted", f"401 API key expired: {e}")
            summary.auth_expired = True
            summary.alerts.append(f"CRITICAL: MegaBull 401 — book {book_id} halted ({e})")
            return summary

        brokerage = float(bal.brokerage_per_order or self.cfg.get("flat_brokerage_rs", 20.0))

        # Recover any prior SUBMITTED / UNKNOWN intents before submitting new orders.
        if not dry_run:
            for amb in self.bs.list_intents(book_id, statuses=["SUBMITTED", "UNKNOWN"]):
                rec_st, note = self._recover_ambiguous_intent(book_id, amb, today, brokerage)
                if rec_st != "UNKNOWN":
                    summary.recovered += 1
                    summary.alerts.append(f"RECOVERED {amb['symbol']}: {note}")
                else:
                    summary.unknown += 1
                    summary.alerts.append(f"UNKNOWN {amb['symbol']}: {note}")

        planned = self.bs.list_intents(book_id, statuses=["PLANNED"], session_date=today)
        if not planned:
            return summary

        frozen = self.bs.frozen_symbols(book_id)
        sells = [x for x in planned if x["side"] == "SELL"]
        buys = [x for x in planned if x["side"] == "BUY"]
        max_gap_pct = self.cfg.get("max_gap_pct", 3.0)
        min_pos_pct = float(self.cfg.get("min_position_pct", 3.0))
        sell_haircut = float(self.cfg.get("sell_proceeds_haircut_pct", 2.0)) / 100.0
        dry_sell_proceeds = 0.0

        # 1. Execute SELLs first (exits are never capped and never blocked by drawdown pause).
        for intent in sells:
            sym = intent["symbol"]
            if sym in frozen:
                summary.alerts.append(f"SKIPPED SELL {sym}: symbol frozen ({frozen[sym]['reason']})")
                continue
            pre_qty = self.bs.open_qty_map(book_id).get(sym, 0)
            if dry_run:
                sell_qty = min(int(intent["qty"]), pre_qty) if pre_qty > 0 else int(intent["qty"])
                dry_sell_proceeds += max(0.0, sell_qty * float(intent["decision_price"]) * (1.0 - sell_haircut) - brokerage)
                summary.filled_sells += 1
                continue
            if pre_qty <= 0:
                self.bs.update_intent(
                    intent["id"], status="SKIPPED", resolved_at=datetime.now(UTC), reason="no open local shares to sell"
                )
                continue
            sell_qty = min(int(intent["qty"]), pre_qty)
            sub_ts = datetime.now(UTC)
            self.bs.update_intent(
                intent["id"], status="SUBMITTED", qty=sell_qty, pre_trade_qty=pre_qty, submitted_at=sub_ts
            )
            intent = {**intent, "qty": sell_qty, "pre_trade_qty": pre_qty, "submitted_at": sub_ts}
            req = OrderRequest(
                symbol=sym, instrument_token=intent["instrument_token"], side="SELL", qty=sell_qty, order_type="MKT"
            )
            try:
                order = self.broker.place_order(req)
            except AuthExpiredError as e:
                self.bs.update_intent(intent["id"], status="PLANNED", submitted_at=None)
                self.bs.set_book_status(book_id, "halted", f"401 API key expired: {e}")
                summary.auth_expired = True
                summary.alerts.append(f"CRITICAL: MegaBull 401 during SELL {sym} — halted")
                return summary
            except MarketClosedError as e:
                self.bs.update_intent(intent["id"], status="PLANNED", submitted_at=None)
                summary.market_closed = True
                summary.skipped_reason = str(e)
                return summary
            except BrokerValidationError as e:
                self.bs.update_intent(intent["id"], status="REJECTED", resolved_at=datetime.now(UTC), reason=str(e))
                summary.rejected += 1
                summary.alerts.append(f"REJECTED SELL {sym}: {e}")
                continue
            except (BrokerTimeoutError, BrokerError) as e:
                rec_st, note = self._recover_ambiguous_intent(book_id, intent, today, brokerage)
                if rec_st == "COMPLETE":
                    summary.filled_sells += 1
                    summary.recovered += 1
                elif rec_st == "CANCELLED":
                    summary.recovered += 1
                elif rec_st == "REJECTED":
                    summary.recovered += 1
                    summary.rejected += 1
                else:
                    summary.unknown += 1
                    frozen = self.bs.frozen_symbols(book_id)
                tag = "TIMEOUT" if isinstance(e, BrokerTimeoutError) else "BROKER_ERR"
                summary.alerts.append(f"{tag} SELL {sym}: {note}")
                continue

            if order.status == "COMPLETE":
                self._apply_complete_fill(book_id, intent, order.price, today, order.order_id, brokerage)
                summary.filled_sells += 1
                summary.observed_ltps[sym] = order.price
            else:
                self.bs.update_intent(
                    intent["id"], status="UNKNOWN", broker_order_id=order.order_id,
                    reason=f"unexpected non-COMPLETE MKT sell status={order.status}",
                )
                self.bs.freeze_symbol(book_id, sym, f"unexpected MKT sell status={order.status}")
                frozen = self.bs.frozen_symbols(book_id)
                summary.unknown += 1
                summary.alerts.append(f"UNKNOWN SELL {sym}: status={order.status}")

        # 2. Refresh live available cash after sells complete, then place BUYs (MKT after live LTP gap check).
        book = self.bs.get_book(book_id) or book
        if book["status"] == "paused_drawdown":
            for intent in buys:
                if not dry_run:
                    self.bs.update_intent(
                        intent["id"], status="SKIPPED", resolved_at=datetime.now(UTC), reason="drawdown buy-pause active"
                    )
                summary.skipped_buys += 1
            return summary

        if not dry_run:
            try:
                bal = self.broker.account()
            except AuthExpiredError as e:
                self.bs.set_book_status(book_id, "halted", f"401 API key expired: {e}")
                summary.auth_expired = True
                summary.alerts.append(f"CRITICAL: MegaBull 401 before BUYs — halted ({e})")
                return summary
        avail_cash = min(float(bal.available_cash), float(book["cash"])) + (dry_sell_proceeds if dry_run else 0.0)
        cur_nav = float(self.bs.portfolio_dict(book_id, summary.observed_ltps, today=today)["capital"])
        min_pos_amt = max(0.0, cur_nav * min_pos_pct / 100.0)

        max_buys = int(self.cfg.get("max_buys_per_day", 12))
        # Count COMPLETE buys already filled in earlier morning slots (09:30 / 11:00) so daily cap holds across retries.
        buys_placed_today = sum(
            1
            for i in self.bs.list_intents(book_id, statuses=["COMPLETE"], session_date=today)
            if i["side"] == "BUY"
        )

        for intent in buys:
            sym = intent["symbol"]
            if sym in frozen:
                summary.alerts.append(f"SKIPPED BUY {sym}: symbol frozen ({frozen[sym]['reason']})")
                summary.skipped_buys += 1
                continue
            if buys_placed_today >= max_buys:
                if not dry_run:
                    self.bs.update_intent(
                        intent["id"], status="SKIPPED", resolved_at=datetime.now(UTC),
                        reason=f"daily buy cap ({max_buys}) reached",
                    )
                summary.skipped_buys += 1
                continue
            try:
                if shared_ltps and sym in shared_ltps:
                    live_px = float(shared_ltps[sym])
                else:
                    live_px = self.broker.ltp(intent["instrument_token"], sym)
                summary.observed_ltps[sym] = live_px
            except AuthExpiredError as e:
                if not dry_run:
                    self.bs.set_book_status(book_id, "halted", f"401 API key expired: {e}")
                summary.auth_expired = True
                summary.alerts.append(f"CRITICAL: MegaBull 401 on LTP {sym} — halted")
                return summary
            except BrokerError as e:
                summary.alerts.append(f"LTP unavailable for {sym}: {e}")
                summary.skipped_buys += 1
                continue

            dec_px = float(intent["decision_price"])
            if max_gap_pct is not None and dec_px > 0:
                gap_pct = (live_px / dec_px - 1.0) * 100.0
                if gap_pct > float(max_gap_pct):
                    if not dry_run:
                        self.bs.update_intent(
                            intent["id"], status="SKIPPED", resolved_at=datetime.now(UTC),
                            reason=(
                                f"gap +{gap_pct:.1f}% > {float(max_gap_pct):g}% cap "
                                f"(LTP Rs {live_px:,.2f} vs Rs {dec_px:,.2f})"
                            ),
                        )
                    summary.skipped_buys += 1
                    continue

            # Two-stage morning cash re-clip: may shrink qty if sell proceeds fell short, NEVER increase qty.
            orig_qty = int(intent["qty"])
            req_qty = orig_qty
            was_cash_clipped = False
            if req_qty * live_px + brokerage > avail_cash:
                clipped = math.floor(max(0.0, avail_cash - brokerage) / live_px)
                req_qty = min(req_qty, clipped)
                was_cash_clipped = req_qty < orig_qty
            # Only apply min_pos_amt rejection when cash-clipping shrunk the order (never skip a cheaper morning open!).
            if req_qty <= 0 or (was_cash_clipped and req_qty * live_px < min_pos_amt and intent["action"] == "BUY"):
                if not dry_run:
                    self.bs.update_intent(
                        intent["id"], status="SKIPPED", resolved_at=datetime.now(UTC),
                        reason=f"insufficient morning cash (avail Rs {avail_cash:,.0f}, LTP Rs {live_px:,.2f})",
                    )
                summary.skipped_buys += 1
                continue

            if dry_run:
                summary.filled_buys += 1
                buys_placed_today += 1
                avail_cash = max(0.0, avail_cash - (req_qty * live_px + brokerage))
                continue

            pre_qty = self.bs.open_qty_map(book_id).get(sym, 0)
            sub_ts = datetime.now(UTC)
            self.bs.update_intent(
                intent["id"], status="SUBMITTED", qty=req_qty, pre_trade_qty=pre_qty, submitted_at=sub_ts
            )
            intent = {**intent, "qty": req_qty, "pre_trade_qty": pre_qty, "submitted_at": sub_ts}
            req = OrderRequest(
                symbol=sym, instrument_token=intent["instrument_token"], side="BUY", qty=req_qty, order_type="MKT"
            )
            try:
                order = self.broker.place_order(req)
            except AuthExpiredError as e:
                self.bs.update_intent(intent["id"], status="PLANNED", submitted_at=None)
                self.bs.set_book_status(book_id, "halted", f"401 API key expired: {e}")
                summary.auth_expired = True
                summary.alerts.append(f"CRITICAL: MegaBull 401 during BUY {sym} — halted")
                return summary
            except MarketClosedError as e:
                self.bs.update_intent(intent["id"], status="PLANNED", submitted_at=None)
                summary.market_closed = True
                summary.skipped_reason = str(e)
                return summary
            except BrokerValidationError as e:
                self.bs.update_intent(intent["id"], status="REJECTED", resolved_at=datetime.now(UTC), reason=str(e))
                summary.rejected += 1
                summary.alerts.append(f"REJECTED BUY {sym}: {e}")
                continue
            except (BrokerTimeoutError, BrokerError) as e:
                rec_st, note = self._recover_ambiguous_intent(book_id, intent, today, brokerage)
                if rec_st == "COMPLETE":
                    summary.filled_buys += 1
                    summary.recovered += 1
                    buys_placed_today += 1
                    avail_cash = max(0.0, avail_cash - (req_qty * live_px + brokerage))
                elif rec_st == "CANCELLED":
                    summary.recovered += 1
                elif rec_st == "REJECTED":
                    summary.recovered += 1
                    summary.rejected += 1
                else:
                    summary.unknown += 1
                    frozen = self.bs.frozen_symbols(book_id)
                tag = "TIMEOUT" if isinstance(e, BrokerTimeoutError) else "BROKER_ERR"
                summary.alerts.append(f"{tag} BUY {sym}: {note}")
                continue

            if order.status == "COMPLETE":
                self._apply_complete_fill(book_id, intent, order.price, today, order.order_id, brokerage)
                summary.filled_buys += 1
                buys_placed_today += 1
                summary.observed_ltps[sym] = order.price
                avail_cash = max(0.0, avail_cash - (req_qty * order.price + brokerage))
            else:
                self.bs.update_intent(
                    intent["id"], status="UNKNOWN", broker_order_id=order.order_id,
                    reason=f"unexpected non-COMPLETE MKT buy status={order.status}",
                )
                self.bs.freeze_symbol(book_id, sym, f"unexpected MKT buy status={order.status}")
                frozen = self.bs.frozen_symbols(book_id)
                summary.unknown += 1
                summary.alerts.append(f"UNKNOWN BUY {sym}: status={order.status}")

        return summary
