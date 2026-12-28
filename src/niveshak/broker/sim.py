# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Simulated CNC broker implementing the Broker protocol for shadow books (Phase 1) and sandbox AI traders (Phase 2)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime

from niveshak.broker.base import (
    AccountBalance,
    BrokerError,
    BrokerHolding,
    BrokerOrder,
    BrokerPosition,
    BrokerValidationError,
    CancelResult,
    DayClosedPosition,
    InstrumentSpec,
    MarketClosedError,
    OrderRequest,
)


class SimBroker:
    """Deterministic all-or-nothing CNC simulator backed by a caller-provided live/cached LTP lookup.

    Reuses the exact same Trader, RiskGuard, and BookStore code paths as MegaBullBroker.
    """

    def __init__(
        self,
        *,
        initial_cash: float = 500_000.0,
        brokerage_per_order: float = 20.0,
        price_fn: Callable[[str], float | None] | None = None,
        market_open: bool = True,
        existing_holdings: dict[str, tuple[int, float]] | None = None,
    ):
        self.cash = float(initial_cash)
        self.brokerage = float(brokerage_per_order)
        self._price_fn = price_fn or (lambda _sym: None)
        self.market_open = bool(market_open)
        # symbol -> [qty, avg_buy_price, realized_pl_today]
        self._holdings: dict[str, list[float]] = {
            sym.upper(): [float(q), float(avg), 0.0]
            for sym, (q, avg) in (existing_holdings or {}).items()
            if q > 0
        }
        self._orders: list[BrokerOrder] = []
        self._next_id = 1
        self._closed_today: list[DayClosedPosition] = []

    def account(self) -> AccountBalance:
        avail = float(int(max(0.0, self.cash)))
        return AccountBalance(
            total_cash=round(self.cash, 2),
            blocked_cash=0.0,
            available_cash=avail,
            brokerage_per_order=self.brokerage,
            plan="SIM",
        )

    def instruments(self, *, refresh: bool = False) -> list[InstrumentSpec]:
        return [
            InstrumentSpec(symbol=sym, trading_symbol=sym, name=sym, token=f"SIM:{sym}")
            for sym in sorted(self._holdings)
        ]

    def resolve_symbol(self, symbol: str, *, refresh: bool = False) -> InstrumentSpec:
        sym = symbol.strip().upper().removesuffix(".NS").removesuffix(".BO")
        return InstrumentSpec(symbol=sym, trading_symbol=sym, name=sym, token=f"SIM:{sym}")

    def ltp(self, instrument_token: str, symbol: str = "") -> float:
        sym = (symbol or instrument_token.removeprefix("SIM:")).strip().upper()
        px = self._price_fn(sym)
        if px is None or px <= 0:
            raise BrokerError(f"SimBroker has no live price for {sym}")
        return float(px)

    def place_order(self, req: OrderRequest) -> BrokerOrder:
        if not self.market_open:
            raise MarketClosedError("SimBroker: Market Closed!")
        if req.duration != "CNC":
            raise BrokerValidationError("SimBroker only supports CNC delivery orders")
        px = self.ltp(req.instrument_token, req.symbol)
        now = datetime.now(UTC)
        sym = req.symbol
        if req.side == "BUY":
            needed = req.qty * px + self.brokerage
            if needed > self.cash + 1e-6:
                raise BrokerValidationError(
                    f"SimBroker insufficient funds for {sym}: need Rs {needed:,.2f}, have Rs {self.cash:,.2f}"
                )
            self.cash -= needed
            cur = self._holdings.get(sym)
            if cur and cur[0] > 0:
                new_q = cur[0] + req.qty
                cur[1] = (cur[0] * cur[1] + req.qty * px) / new_q
                cur[0] = new_q
            else:
                self._holdings[sym] = [float(req.qty), px, 0.0]
        else:
            cur = self._holdings.get(sym)
            if not cur or int(cur[0]) < req.qty:
                raise BrokerValidationError(
                    f"SimBroker cannot sell {req.qty} {sym} (held: {int(cur[0]) if cur else 0}; no short selling)"
                )
            avg_buy = cur[1]
            proceeds = req.qty * px - self.brokerage
            pl = (px - avg_buy) * req.qty
            self.cash += proceeds
            cur[0] -= req.qty
            cur[2] += pl
            if int(cur[0]) == 0:
                cur[1] = 0.0
                self._closed_today.append(DayClosedPosition(
                    position_id=self._next_id,
                    duration="CNC",
                    instrument_name=sym,
                    qty=req.qty,
                    avg_buy_price=avg_buy,
                    avg_sell_price=px,
                    realized_pl=round(pl, 2),
                ))

        oid = self._next_id
        self._next_id += 1
        order = BrokerOrder(
            order_id=oid,
            instrument_token=req.instrument_token,
            instrument_name=sym,
            symbol=sym,
            side=req.side,
            duration="CNC",
            execution_type=req.order_type,
            qty=req.qty,
            price=round(px, 4),
            status="COMPLETE",
            created_at=now,
            modified_at=now,
        )
        self._orders.append(order)
        return order

    def cancel_orders(self, order_ids: list[int]) -> list[CancelResult]:
        return [
            CancelResult(order_id=oid, status="FAILED", msg="order not in pending state")
            for oid in order_ids
        ]

    def orders_today(self) -> tuple[list[BrokerOrder], list[BrokerOrder]]:
        open_o = [o for o in self._orders if o.status == "PENDING"]
        exec_o = [o for o in self._orders if o.status != "PENDING"]
        return open_o, exec_o

    def holdings(self, *, include_closed_today: bool = False) -> list[BrokerHolding]:
        out: list[BrokerHolding] = []
        for sym, (q_f, avg, pl) in sorted(self._holdings.items()):
            q = int(q_f)
            if not include_closed_today and q == 0:
                continue
            out.append(BrokerHolding(
                instrument_token=f"SIM:{sym}",
                instrument_name=sym,
                symbol=sym,
                qty=q,
                side="LONG" if q > 0 else "NEUTRAL",
                avg_price=avg,
                avg_buy_price=avg,
                realized_pl=round(pl, 2),
            ))
        return out

    def positions(self, *, include_closed_today: bool = False) -> list[BrokerPosition]:
        return []

    def day_report(self, day: date) -> list[DayClosedPosition]:
        return list(self._closed_today)
