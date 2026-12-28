# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Broker protocol and typed Pydantic models for CNC paper trading."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, field_validator


class BrokerError(RuntimeError):
    """Base broker client error."""


class AuthExpiredError(BrokerError):
    """HTTP 401 — API key missing, invalid, or expired."""


class MarketClosedError(BrokerError):
    """Exchange/simulator rejected order because market is closed."""


class BrokerTimeoutError(BrokerError):
    """Network timeout — server state is unknown; caller MUST reconcile before retrying."""


class BrokerValidationError(BrokerError):
    """HTTP 4xx validation or business rejection; no order was created."""


class InstrumentNotFoundError(BrokerError):
    """Requested NSE symbol could not be found in broker instrument master."""


class InstrumentAmbiguousError(BrokerError):
    """Requested NSE symbol matched multiple distinct broker instrument tokens."""


class InstrumentSpec(BaseModel):
    symbol: str
    trading_symbol: str
    name: str
    token: str


class AccountBalance(BaseModel):
    total_cash: float
    blocked_cash: float = 0.0
    available_cash: float
    brokerage_per_order: float = 20.0
    plan: str = "FREE"
    email: str = ""


class OrderRequest(BaseModel):
    symbol: str
    instrument_token: str
    side: Literal["BUY", "SELL"]
    qty: int = Field(..., gt=0, lt=10_000)
    duration: Literal["CNC"] = "CNC"
    order_type: Literal["MKT", "LIMIT"] = "MKT"
    price: float = 0.0

    @field_validator("symbol")
    @classmethod
    def _norm_sym(cls, v: str) -> str:
        return v.strip().upper().removesuffix(".NS").removesuffix(".BO")


class BrokerOrder(BaseModel):
    order_id: int
    instrument_token: str
    instrument_name: str = ""
    symbol: str = ""
    side: Literal["BUY", "SELL"]
    duration: str = "CNC"
    execution_type: str = "MKT"
    qty: int
    price: float
    status: Literal["PENDING", "COMPLETE", "CANCELLED", "FAILED"]
    msg: str | None = None
    created_at: datetime | None = None
    modified_at: datetime | None = None


class BrokerHolding(BaseModel):
    instrument_token: str
    instrument_name: str = ""
    symbol: str = ""
    qty: int
    side: str = "LONG"  # LONG | SHORT | NEUTRAL
    avg_price: float = 0.0
    avg_buy_price: float = 0.0
    avg_sell_price: float = 0.0
    realized_pl: float = 0.0


class BrokerPosition(BaseModel):
    instrument_token: str
    instrument_name: str = ""
    symbol: str = ""
    duration: str = "MIS"
    qty: int
    side: str = "LONG"
    avg_price: float = 0.0
    realized_pl: float = 0.0


class CancelResult(BaseModel):
    order_id: int
    status: Literal["SUCCESS", "FAILED"]
    instrument_name: str | None = None
    msg: str | None = None


class DayClosedPosition(BaseModel):
    position_id: int
    duration: str
    instrument_name: str
    qty: int
    avg_buy_price: float
    avg_sell_price: float
    realized_pl: float


@runtime_checkable
class Broker(Protocol):
    def account(self) -> AccountBalance: ...
    def instruments(self, *, refresh: bool = False) -> list[InstrumentSpec]: ...
    def resolve_symbol(self, symbol: str, *, refresh: bool = False) -> InstrumentSpec: ...
    def ltp(self, instrument_token: str, symbol: str = "") -> float: ...
    def place_order(self, req: OrderRequest) -> BrokerOrder: ...
    def cancel_orders(self, order_ids: list[int]) -> list[CancelResult]: ...
    def orders_today(self) -> tuple[list[BrokerOrder], list[BrokerOrder]]: ...
    def holdings(self, *, include_closed_today: bool = False) -> list[BrokerHolding]: ...
    def positions(self, *, include_closed_today: bool = False) -> list[BrokerPosition]: ...
    def day_report(self, day: date) -> list[DayClosedPosition]: ...
