# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Multi-book SQLite persistence (books, intents, FIFO lots, realized tax ledger, decisions, daily NAV, state, locks)."""

from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    delete,
    insert,
    inspect,
    select,
    text,
    update,
)

from niveshak.analytics.tax import ltcg_qualifies_date
from niveshak.broker.base import Broker
from niveshak.config import ROOT
from niveshak.data.cache import Store

swarm_meta = MetaData()

swarm_books = Table(
    "swarm_books",
    swarm_meta,
    Column("book_id", String(64), primary_key=True),
    Column("kind", String(16), nullable=False),  # megabull | sim
    Column("strategy_id", String(64), nullable=False),
    Column("initial_capital", Float, nullable=False),
    Column("cash", Float, nullable=False),
    Column("modelled_cash", Float, nullable=False),
    Column("broker_cash_last", Float, nullable=True),
    Column("status", String(24), nullable=False, default="active"),  # active | halted | paused_drawdown
    Column("status_reason", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

swarm_intents = Table(
    "swarm_intents",
    swarm_meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("book_id", String(64), nullable=False, index=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("target_session_date", Date, nullable=False, index=True),
    Column("symbol", String(32), nullable=False, index=True),
    Column("instrument_token", String(64), nullable=False),
    Column("industry", String(64), nullable=True),
    Column("side", String(8), nullable=False),  # BUY | SELL
    Column("action", String(16), nullable=False),  # BUY | ADD | TRIM | EXIT
    Column("qty", Integer, nullable=False),
    Column("decision_price", Float, nullable=False),
    Column("stop_price", Float, nullable=True),
    Column("pre_trade_qty", Integer, nullable=False, default=0),
    Column("status", String(16), nullable=False, index=True),
    Column("broker_order_id", Integer, nullable=True, index=True),
    Column("fill_price", Float, nullable=True),
    Column("fill_date", Date, nullable=True),
    Column("brokerage_rs", Float, nullable=True),
    Column("submitted_at", DateTime(timezone=True), nullable=True),
    Column("resolved_at", DateTime(timezone=True), nullable=True),
    Column("reason", Text, nullable=True),
)

swarm_lots = Table(
    "swarm_lots",
    swarm_meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("book_id", String(64), nullable=False, index=True),
    Column("symbol", String(32), nullable=False, index=True),
    Column("industry", String(64), nullable=False, default="Unknown"),
    Column("qty", Integer, nullable=False),
    Column("remaining_qty", Integer, nullable=False, index=True),
    Column("buy_price", Float, nullable=False),
    Column("buy_date", Date, nullable=False, index=True),
    Column("stop_price", Float, nullable=True),
    Column("closed_at", Date, nullable=True),
    Column("intent_id", Integer, nullable=True),
)

swarm_realized = Table(
    "swarm_realized",
    swarm_meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("book_id", String(64), nullable=False, index=True),
    Column("symbol", String(32), nullable=False, index=True),
    Column("buy_date", Date, nullable=False),
    Column("sell_date", Date, nullable=False, index=True),
    Column("fy", Integer, nullable=False, index=True),
    Column("qty", Integer, nullable=False),
    Column("buy_price", Float, nullable=False),
    Column("sell_price", Float, nullable=False),
    Column("gross_gain", Float, nullable=False),
    Column("deductible_costs", Float, nullable=False),
    Column("stt_rs", Float, nullable=False),
    Column("is_ltcg", Boolean, nullable=False),
    Column("intent_id", Integer, nullable=True),
)

swarm_decisions = Table(
    "swarm_decisions",
    swarm_meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("book_id", String(64), nullable=False, index=True),
    Column("as_of", Date, nullable=False, index=True),
    Column("symbol", String(32), nullable=False, index=True),
    Column("action_proposed", String(16), nullable=False),
    Column("selected", Boolean, nullable=False, default=True),
    Column("verdict", String(16), nullable=False),  # APPROVE | HALF | DELAY | VETO
    Column("reason", Text, nullable=False),
    Column("evidence_ids_json", Text, nullable=False, default="[]"),
    Column("delay_count", Integer, nullable=False, default=0),
    Column("decision_price", Float, nullable=False),
    Column("replacement_symbol", String(32), nullable=True),
    Column("replacement_price", Float, nullable=True),
    Column("veto_exec_ltp", Float, nullable=True),
    Column("replacement_exec_ltp", Float, nullable=True),
    Column("outcome_json", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

swarm_nav = Table(
    "swarm_nav",
    swarm_meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("book_id", String(64), nullable=False, index=True),
    Column("as_of", Date, nullable=False, index=True),
    Column("raw_nav", Float, nullable=False),
    Column("modelled_nav", Float, nullable=False),
    Column("cash", Float, nullable=False),
    Column("modelled_cash", Float, nullable=False),
    Column("equity_value", Float, nullable=False),
    Column("peak_daily_nav", Float, nullable=False),
    Column("daily_drawdown_pct", Float, nullable=False),
    Column("bench_nifty500", Float, nullable=True),
    Column("bench_mom30", Float, nullable=True),
    Column("recorded_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint("book_id", "as_of", name="uq_swarm_nav_book_day"),
)

swarm_state = Table(
    "swarm_state",
    swarm_meta,
    Column("scope", String(64), primary_key=True),
    Column("key", String(64), primary_key=True),
    Column("value", Text, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

swarm_frozen = Table(
    "swarm_frozen",
    swarm_meta,
    Column("book_id", String(64), primary_key=True),
    Column("symbol", String(32), primary_key=True),
    Column("reason", Text, nullable=False),
    Column("frozen_at", DateTime(timezone=True), nullable=False),
    Column("resolved_at", DateTime(timezone=True), nullable=True),
    Column("resolution", Text, nullable=True),
)


class KernelLockError(RuntimeError):
    """Another kernel process already holds the cross-process lock."""


SwarmLockError = KernelLockError


@contextmanager
def kernel_lock(lock_path: Path | None = None):
    """Cross-process non-blocking file lock preventing concurrent launchd/CLI kernel runs."""
    path = lock_path or (ROOT / "data" / "kernel.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise KernelLockError(f"kernel lock already held: {path}") from e
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
        yield path
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


swarm_lock = kernel_lock


def fy_of(d: date) -> int:
    return d.year + 1 if d.month >= 4 else d.year


class ReconcileMismatch(BaseModel):
    symbol: str
    local_qty: int
    broker_qty: int
    detail: str


class ReconcileReport(BaseModel):
    book_id: str
    ok: bool
    broker_available_cash: float
    local_cash: float
    cash_diff_rs: float
    mismatches: list[ReconcileMismatch] = Field(default_factory=list)
    unexpected_positions: list[str] = Field(default_factory=list)
    newly_frozen: list[str] = Field(default_factory=list)


def _migrate_swarm_tables(engine) -> None:
    """Safely add newly introduced columns to existing swarm tables without touching rows."""
    insp = inspect(engine)
    if insp.has_table("swarm_decisions"):
        cols = {c["name"] for c in insp.get_columns("swarm_decisions")}
        if "selected" not in cols:
            with engine.begin() as c:
                c.execute(text("ALTER TABLE swarm_decisions ADD COLUMN selected BOOLEAN NOT NULL DEFAULT 1"))


class BookStore:
    """Multi-book SQLite ledger shared by MegaBull live book, rules_only shadow book, and future Phase 2 sandbox books."""

    def __init__(self, store: Store):
        self.store = store
        self.engine = store.engine
        swarm_meta.create_all(self.engine)
        _migrate_swarm_tables(self.engine)

    # ---------- books ----------
    def ensure_book(
        self,
        book_id: str,
        *,
        kind: str = "megabull",
        strategy_id: str = "momentum_v2",
        initial_capital: float = 500_000.0,
    ) -> dict[str, Any]:
        existing = self.get_book(book_id)
        if existing is not None:
            return existing
        now = datetime.now(UTC)
        row = {
            "book_id": book_id,
            "kind": kind,
            "strategy_id": strategy_id,
            "initial_capital": float(initial_capital),
            "cash": float(initial_capital),
            "modelled_cash": float(initial_capital),
            "broker_cash_last": None,
            "status": "active",
            "status_reason": None,
            "created_at": now,
            "updated_at": now,
        }
        with self.store._lock, self.engine.begin() as c:
            c.execute(insert(swarm_books).values(**row))
        return row

    def get_book(self, book_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            r = c.execute(select(swarm_books).where(swarm_books.c.book_id == book_id)).mappings().first()
        return dict(r) if r else None

    def list_books(self) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            rows = c.execute(select(swarm_books).order_by(swarm_books.c.created_at)).mappings().all()
        return [dict(r) for r in rows]

    def set_book_status(self, book_id: str, status: str, reason: str | None = None) -> None:
        now = datetime.now(UTC)
        with self.store._lock, self.engine.begin() as c:
            c.execute(
                update(swarm_books)
                .where(swarm_books.c.book_id == book_id)
                .values(status=status, status_reason=reason, updated_at=now)
            )

    def update_book_cash(
        self,
        book_id: str,
        *,
        cash: float | None = None,
        modelled_cash: float | None = None,
        broker_cash_last: float | None = None,
    ) -> None:
        vals: dict[str, Any] = {"updated_at": datetime.now(UTC)}
        if cash is not None:
            vals["cash"] = round(float(cash), 2)
        if modelled_cash is not None:
            vals["modelled_cash"] = round(float(modelled_cash), 2)
        if broker_cash_last is not None:
            vals["broker_cash_last"] = round(float(broker_cash_last), 2)
        with self.store._lock, self.engine.begin() as c:
            c.execute(update(swarm_books).where(swarm_books.c.book_id == book_id).values(**vals))

    # ---------- state ----------
    def get_state(self, key: str, scope: str = "global") -> str | None:
        with self.engine.connect() as c:
            r = c.execute(
                select(swarm_state.c.value).where((swarm_state.c.scope == scope) & (swarm_state.c.key == key))
            ).first()
        return str(r[0]) if r else None

    def set_state(self, key: str, value: str, scope: str = "global") -> None:
        now = datetime.now(UTC)
        with self.store._lock, self.engine.begin() as c:
            c.execute(delete(swarm_state).where((swarm_state.c.scope == scope) & (swarm_state.c.key == key)))
            c.execute(insert(swarm_state).values(scope=scope, key=key, value=str(value), updated_at=now))

    def track_api_key_age(
        self,
        fingerprint: str,
        *,
        created_override: str | None = None,
        today: date | None = None,
        warn_day: int = 25,
    ) -> tuple[int, bool]:
        """Track API key age locally since MegaBull /api/user/my does not return API key expiry."""
        today = today or date.today()
        if created_override:
            try:
                first_seen = date.fromisoformat(created_override.strip())
                age = max(0, (today - first_seen).days)
                return age, age >= warn_day
            except ValueError:
                pass
        prev_fp = self.get_state("api_key_hash")
        prev_dt = self.get_state("api_key_first_seen")
        if prev_fp != fingerprint or not prev_dt:
            self.set_state("api_key_hash", fingerprint)
            self.set_state("api_key_first_seen", today.isoformat())
            return 0, False
        first_seen = date.fromisoformat(prev_dt)
        age = max(0, (today - first_seen).days)
        return age, age >= warn_day

    # ---------- frozen symbols ----------
    def freeze_symbol(self, book_id: str, symbol: str, reason: str) -> None:
        sym = symbol.strip().upper()
        now = datetime.now(UTC)
        with self.store._lock, self.engine.begin() as c:
            existing = c.execute(
                select(swarm_frozen.c.symbol).where(
                    (swarm_frozen.c.book_id == book_id) & (swarm_frozen.c.symbol == sym)
                )
            ).first()
            if existing:
                c.execute(
                    update(swarm_frozen)
                    .where((swarm_frozen.c.book_id == book_id) & (swarm_frozen.c.symbol == sym))
                    .values(reason=reason, frozen_at=now, resolved_at=None, resolution=None)
                )
            else:
                c.execute(insert(swarm_frozen).values(
                    book_id=book_id, symbol=sym, reason=reason, frozen_at=now, resolved_at=None, resolution=None
                ))

    def unfreeze_symbol(self, book_id: str, symbol: str, resolution: str) -> bool:
        sym = symbol.strip().upper()
        now = datetime.now(UTC)
        with self.store._lock, self.engine.begin() as c:
            res = c.execute(
                update(swarm_frozen)
                .where(
                    (swarm_frozen.c.book_id == book_id)
                    & (swarm_frozen.c.symbol == sym)
                    & (swarm_frozen.c.resolved_at.is_(None))
                )
                .values(resolved_at=now, resolution=resolution)
            )
        return res.rowcount > 0

    def frozen_symbols(self, book_id: str) -> dict[str, dict[str, Any]]:
        with self.engine.connect() as c:
            rows = c.execute(
                select(swarm_frozen).where(
                    (swarm_frozen.c.book_id == book_id) & (swarm_frozen.c.resolved_at.is_(None))
                )
            ).mappings().all()
        return {str(r["symbol"]): dict(r) for r in rows}

    # ---------- FIFO lots & portfolio conversion ----------
    def open_lots(self, book_id: str, symbol: str | None = None) -> list[dict[str, Any]]:
        q = select(swarm_lots).where((swarm_lots.c.book_id == book_id) & (swarm_lots.c.remaining_qty > 0))
        if symbol:
            q = q.where(swarm_lots.c.symbol == symbol.strip().upper())
        q = q.order_by(swarm_lots.c.buy_date, swarm_lots.c.id)
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(q).mappings().all()]

    def open_qty_map(self, book_id: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for lot in self.open_lots(book_id):
            out[lot["symbol"]] = out.get(lot["symbol"], 0) + int(lot["remaining_qty"])
        return out

    def update_trailing_stop(self, book_id: str, symbol: str, new_stop: float) -> None:
        """Stops only ever move upward."""
        sym = symbol.strip().upper()
        lots = self.open_lots(book_id, sym)
        with self.store._lock, self.engine.begin() as c:
            for lot in lots:
                cur = float(lot["stop_price"]) if lot["stop_price"] is not None else 0.0
                if new_stop > cur:
                    c.execute(update(swarm_lots).where(swarm_lots.c.id == lot["id"]).values(stop_price=round(new_stop, 2)))

    def portfolio_dict(
        self,
        book_id: str,
        current_prices: dict[str, float] | None = None,
        *,
        today: date | None = None,
    ) -> dict[str, Any]:
        """Build the `portfolio` dict format expected by `niveshak.analytics.portfolio.allocate`."""
        today = today or date.today()
        book = self.get_book(book_id)
        if not book:
            return {"capital": 0.0, "holdings": [], "realised_ltcg_this_fy": 0.0}
        prices = current_prices or {}
        holdings = []
        eq_val = 0.0
        for lot in self.open_lots(book_id):
            sym = lot["symbol"]
            px = float(prices.get(sym) or lot["buy_price"])
            qty = int(lot["remaining_qty"])
            eq_val += qty * px
            holdings.append({
                "symbol": sym,
                "sector": lot["industry"],
                "qty": qty,
                "avg_cost": float(lot["buy_price"]),
                "buy_date": lot["buy_date"],
                "current_price": px,
                "stop_price": lot["stop_price"],
            })
        cur_fy = fy_of(today)
        realized = self.realized_rows(book_id, fy=cur_fy)
        ltcg_ytd = sum(
            max(0.0, float(r["gross_gain"]) - float(r["deductible_costs"]))
            for r in realized
            if r["is_ltcg"]
        )
        nav = round(float(book["cash"]) + eq_val, 2)
        return {
            "capital": nav,
            "cash": float(book["cash"]),
            "holdings": holdings,
            "realised_ltcg_this_fy": round(ltcg_ytd, 2),
        }

    def record_buy_fill(
        self,
        book_id: str,
        *,
        symbol: str,
        industry: str,
        qty: int,
        fill_price: float,
        fill_date: date,
        stop_price: float | None,
        brokerage_rs: float = 20.0,
        intent_id: int | None = None,
        slippage_pct: float = 0.001,
        stt_pct: float = 0.001,
        other_one_way_pct: float = 0.0003,
    ) -> int:
        sym = symbol.strip().upper()
        gross = qty * float(fill_price)
        raw_cost = gross + float(brokerage_rs)
        # Clean modelled cash: fill price + modelled slippage + delivery STT + exchange/stamp/GST + brokerage.
        modelled_cost = gross * (1.0 + slippage_pct + stt_pct + other_one_way_pct) + float(brokerage_rs)
        book = self.get_book(book_id)
        if not book:
            raise KeyError(f"unknown book: {book_id}")
        now = datetime.now(UTC)
        with self.store._lock, self.engine.begin() as c:
            res = c.execute(insert(swarm_lots).values(
                book_id=book_id,
                symbol=sym,
                industry=industry or "Unknown",
                qty=int(qty),
                remaining_qty=int(qty),
                buy_price=float(fill_price),
                buy_date=fill_date,
                stop_price=round(float(stop_price), 2) if stop_price is not None else None,
                closed_at=None,
                intent_id=intent_id,
            ))
            c.execute(
                update(swarm_books)
                .where(swarm_books.c.book_id == book_id)
                .values(
                    cash=round(float(book["cash"]) - raw_cost, 2),
                    modelled_cash=round(float(book["modelled_cash"]) - modelled_cost, 2),
                    updated_at=now,
                )
            )
            return int(res.inserted_primary_key[0])

    def record_sell_fill(
        self,
        book_id: str,
        *,
        symbol: str,
        qty: int,
        fill_price: float,
        fill_date: date,
        brokerage_rs: float = 20.0,
        intent_id: int | None = None,
        slippage_pct: float = 0.001,
        stt_pct: float = 0.001,
        other_one_way_pct: float = 0.0003,
    ) -> list[dict[str, Any]]:
        sym = symbol.strip().upper()
        lots = self.open_lots(book_id, sym)
        avail = sum(int(lt["remaining_qty"]) for lt in lots)
        if qty > avail:
            raise ValueError(f"cannot sell {qty} {sym} in book {book_id}: only {avail} open shares")
        book = self.get_book(book_id)
        if not book:
            raise KeyError(f"unknown book: {book_id}")

        rem = int(qty)
        realized_out: list[dict[str, Any]] = []
        gross_total = qty * float(fill_price)
        raw_proceeds = gross_total - float(brokerage_rs)
        modelled_proceeds = gross_total * (1.0 - slippage_pct - stt_pct - other_one_way_pct) - float(brokerage_rs)
        now = datetime.now(UTC)

        with self.store._lock, self.engine.begin() as c:
            for lot in lots:
                if rem <= 0:
                    break
                take = min(int(lot["remaining_qty"]), rem)
                new_rem = int(lot["remaining_qty"]) - take
                c.execute(
                    update(swarm_lots)
                    .where(swarm_lots.c.id == lot["id"])
                    .values(remaining_qty=new_rem, closed_at=fill_date if new_rem == 0 else None)
                )
                buy_px = float(lot["buy_price"])
                buy_val = take * buy_px
                sell_val = take * float(fill_price)
                gross_gain = sell_val - buy_val
                share_brok = float(brokerage_rs) * (take / qty)
                # Both-sides non-STT transfer expenses & slippage + brokerage reduce taxable capital gain; STT does not.
                deductible = (buy_val + sell_val) * (slippage_pct + other_one_way_pct) + 2.0 * share_brok
                stt_rs = (buy_val + sell_val) * stt_pct
                is_lt = fill_date >= ltcg_qualifies_date(lot["buy_date"])
                row = {
                    "book_id": book_id,
                    "symbol": sym,
                    "buy_date": lot["buy_date"],
                    "sell_date": fill_date,
                    "fy": fy_of(fill_date),
                    "qty": take,
                    "buy_price": buy_px,
                    "sell_price": float(fill_price),
                    "gross_gain": round(gross_gain, 2),
                    "deductible_costs": round(deductible, 2),
                    "stt_rs": round(stt_rs, 2),
                    "is_ltcg": is_lt,
                    "intent_id": intent_id,
                }
                c.execute(insert(swarm_realized).values(**row))
                realized_out.append(row)
                rem -= take

            c.execute(
                update(swarm_books)
                .where(swarm_books.c.book_id == book_id)
                .values(
                    cash=round(float(book["cash"]) + raw_proceeds, 2),
                    modelled_cash=round(float(book["modelled_cash"]) + modelled_proceeds, 2),
                    updated_at=now,
                )
            )
        return realized_out

    def realized_rows(self, book_id: str, fy: int | None = None) -> list[dict[str, Any]]:
        q = select(swarm_realized).where(swarm_realized.c.book_id == book_id)
        if fy is not None:
            q = q.where(swarm_realized.c.fy == fy)
        q = q.order_by(swarm_realized.c.sell_date, swarm_realized.c.id)
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(q).mappings().all()]

    # ---------- intents ----------
    def create_intent(
        self,
        book_id: str,
        *,
        target_session_date: date,
        symbol: str,
        instrument_token: str,
        industry: str,
        side: str,
        action: str,
        qty: int,
        decision_price: float,
        stop_price: float | None = None,
        reason: str = "",
    ) -> int:
        sym = symbol.strip().upper()
        # Dedup: never queue duplicate active PLANNED/SUBMITTED intents for the same (book, session, symbol, side).
        with self.engine.connect() as c:
            dup = c.execute(
                select(swarm_intents.c.id).where(
                    (swarm_intents.c.book_id == book_id)
                    & (swarm_intents.c.target_session_date == target_session_date)
                    & (swarm_intents.c.symbol == sym)
                    & (swarm_intents.c.side == side)
                    & (swarm_intents.c.status.in_(["PLANNED", "SUBMITTED", "UNKNOWN"]))
                )
            ).first()
            if dup is not None:
                return int(dup[0])
        now = datetime.now(UTC)
        pre_qty = self.open_qty_map(book_id).get(sym, 0)
        with self.store._lock, self.engine.begin() as c:
            res = c.execute(insert(swarm_intents).values(
                book_id=book_id,
                created_at=now,
                target_session_date=target_session_date,
                symbol=sym,
                instrument_token=str(instrument_token),
                industry=industry or "Unknown",
                side=side,
                action=action,
                qty=int(qty),
                decision_price=float(decision_price),
                stop_price=round(float(stop_price), 2) if stop_price is not None else None,
                pre_trade_qty=pre_qty,
                status="PLANNED",
                reason=reason,
            ))
            return int(res.inserted_primary_key[0])

    def update_intent(self, intent_id: int, **values: Any) -> None:
        with self.store._lock, self.engine.begin() as c:
            c.execute(update(swarm_intents).where(swarm_intents.c.id == intent_id).values(**values))

    def get_intent(self, intent_id: int) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            r = c.execute(select(swarm_intents).where(swarm_intents.c.id == intent_id)).mappings().first()
        return dict(r) if r else None

    def list_intents(
        self,
        book_id: str,
        *,
        statuses: list[str] | None = None,
        session_date: date | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        q = select(swarm_intents).where(swarm_intents.c.book_id == book_id)
        if statuses:
            q = q.where(swarm_intents.c.status.in_(statuses))
        if session_date is not None:
            q = q.where(swarm_intents.c.target_session_date == session_date)
        q = q.order_by(swarm_intents.c.id.asc()).limit(limit)
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(q).mappings().all()]

    def claimed_broker_order_ids(self, book_id: str) -> set[int]:
        with self.engine.connect() as c:
            rows = c.execute(
                select(swarm_intents.c.broker_order_id).where(
                    (swarm_intents.c.book_id == book_id) & (swarm_intents.c.broker_order_id.is_not(None))
                )
            ).all()
        return {int(r[0]) for r in rows if r[0] is not None}

    # ---------- decisions (Reviewer + paired veto-vs-replacement attribution) ----------
    def record_decision(
        self,
        book_id: str,
        *,
        as_of: date,
        symbol: str,
        action_proposed: str,
        verdict: str,
        reason: str,
        evidence_ids: list[str],
        decision_price: float,
        delay_count: int = 0,
        replacement_symbol: str | None = None,
        replacement_price: float | None = None,
        selected: bool = True,
    ) -> int:
        now = datetime.now(UTC)
        with self.store._lock, self.engine.begin() as c:
            res = c.execute(insert(swarm_decisions).values(
                book_id=book_id,
                as_of=as_of,
                symbol=symbol.strip().upper(),
                action_proposed=action_proposed,
                selected=bool(selected),
                verdict=verdict,
                reason=reason,
                evidence_ids_json=json.dumps(list(evidence_ids)),
                delay_count=int(delay_count),
                decision_price=float(decision_price),
                replacement_symbol=replacement_symbol.strip().upper() if replacement_symbol else None,
                replacement_price=float(replacement_price) if replacement_price is not None else None,
                created_at=now,
            ))
            return int(res.inserted_primary_key[0])

    def update_decision(self, decision_id: int, **values: Any) -> None:
        with self.store._lock, self.engine.begin() as c:
            c.execute(update(swarm_decisions).where(swarm_decisions.c.id == decision_id).values(**values))

    def list_decisions(
        self,
        book_id: str,
        *,
        verdict: str | None = None,
        selected: bool | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        q = select(swarm_decisions).where(swarm_decisions.c.book_id == book_id)
        if verdict:
            q = q.where(swarm_decisions.c.verdict == verdict)
        if selected is not None:
            q = q.where(swarm_decisions.c.selected == bool(selected))
        q = q.order_by(swarm_decisions.c.id.desc()).limit(limit)
        with self.engine.connect() as c:
            out = []
            for r in c.execute(q).mappings().all():
                d = dict(r)
                d["selected"] = True if d.get("selected") is None else bool(d["selected"])
                try:
                    d["evidence_ids"] = json.loads(d.get("evidence_ids_json") or "[]")
                except json.JSONDecodeError:
                    d["evidence_ids"] = []
                out.append(d)
            return out

    def active_delayed_symbols(self, book_id: str, *, max_delays: int = 2) -> list[dict[str, Any]]:
        """Return latest selected DELAY decisions still eligible for re-review (never shadow BUY_CANDIDATE rows)."""
        all_rows = self.list_decisions(book_id, selected=True, limit=500)
        latest_by_sym: dict[str, dict[str, Any]] = {}
        for r in all_rows:  # ordered newest-first
            sym = r["symbol"]
            if sym not in latest_by_sym:
                latest_by_sym[sym] = r
        return [
            r for r in latest_by_sym.values()
            if r["verdict"] == "DELAY"
            and r.get("action_proposed") != "BUY_CANDIDATE"
            and int(r["delay_count"]) < max_delays
        ]

    # ---------- daily NAV ----------
    def record_nav(
        self,
        book_id: str,
        *,
        as_of: date,
        raw_nav: float,
        modelled_nav: float,
        cash: float,
        modelled_cash: float,
        equity_value: float,
        bench_nifty500: float | None = None,
        bench_mom30: float | None = None,
    ) -> dict[str, Any]:
        prev_rows = self.nav_history(book_id)
        prev_peak = max((float(r["peak_daily_nav"]) for r in prev_rows if r["as_of"] < as_of), default=0.0)
        book = self.get_book(book_id)
        init_cap = float(book["initial_capital"]) if book else float(raw_nav)
        peak = max(prev_peak, init_cap, float(modelled_nav))
        dd_pct = round(((float(modelled_nav) / peak) - 1.0) * 100.0, 2) if peak > 0 else 0.0
        now = datetime.now(UTC)
        row = {
            "book_id": book_id,
            "as_of": as_of,
            "raw_nav": round(float(raw_nav), 2),
            "modelled_nav": round(float(modelled_nav), 2),
            "cash": round(float(cash), 2),
            "modelled_cash": round(float(modelled_cash), 2),
            "equity_value": round(float(equity_value), 2),
            "peak_daily_nav": round(peak, 2),
            "daily_drawdown_pct": dd_pct,
            "bench_nifty500": float(bench_nifty500) if bench_nifty500 is not None else None,
            "bench_mom30": float(bench_mom30) if bench_mom30 is not None else None,
            "recorded_at": now,
        }
        with self.store._lock, self.engine.begin() as c:
            c.execute(delete(swarm_nav).where((swarm_nav.c.book_id == book_id) & (swarm_nav.c.as_of == as_of)))
            c.execute(insert(swarm_nav).values(**row))
        return row

    def nav_history(self, book_id: str) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            rows = c.execute(
                select(swarm_nav).where(swarm_nav.c.book_id == book_id).order_by(swarm_nav.c.as_of.asc())
            ).mappings().all()
        return [dict(r) for r in rows]

    # ---------- reconciliation ----------
    def reconcile_book(self, book_id: str, broker: Broker) -> ReconcileReport:
        """Compare broker open holdings/positions against local FIFO lots; freeze any mismatched symbol."""
        book = self.get_book(book_id)
        if not book:
            raise KeyError(f"unknown book: {book_id}")
        bal = broker.account()
        self.update_book_cash(book_id, broker_cash_last=bal.available_cash)

        local_qty = self.open_qty_map(book_id)
        broker_holdings = broker.holdings(include_closed_today=False)
        broker_qty: dict[str, int] = {}
        for h in broker_holdings:
            broker_qty[h.symbol] = broker_qty.get(h.symbol, 0) + int(h.qty)

        mismatches: list[ReconcileMismatch] = []
        newly_frozen: list[str] = []
        already_frozen = self.frozen_symbols(book_id)

        for sym in sorted(set(local_qty) | set(broker_qty)):
            lq = local_qty.get(sym, 0)
            bq = broker_qty.get(sym, 0)
            if bq < 0:
                msg = f"unexpected SHORT broker holding ({bq} sh vs local {lq} sh)"
                mismatches.append(ReconcileMismatch(symbol=sym, local_qty=lq, broker_qty=bq, detail=msg))
                if sym not in already_frozen:
                    self.freeze_symbol(book_id, sym, msg)
                    newly_frozen.append(sym)
            elif lq != bq:
                msg = f"holding quantity mismatch: local {lq} sh vs broker {bq} sh (possible split/unrecorded fill)"
                mismatches.append(ReconcileMismatch(symbol=sym, local_qty=lq, broker_qty=bq, detail=msg))
                if sym not in already_frozen:
                    self.freeze_symbol(book_id, sym, msg)
                    newly_frozen.append(sym)

        unexpected_pos: list[str] = []
        for p in broker.positions(include_closed_today=False):
            unexpected_pos.append(f"{p.symbol} ({p.duration} qty={p.qty})")
            if p.symbol and p.symbol not in already_frozen:
                self.freeze_symbol(book_id, p.symbol, f"unexpected open {p.duration} position (qty={p.qty})")
                newly_frozen.append(p.symbol)

        cash_diff = round(float(bal.available_cash) - float(book["cash"]), 2)
        return ReconcileReport(
            book_id=book_id,
            ok=not mismatches and not unexpected_pos,
            broker_available_cash=float(bal.available_cash),
            local_cash=float(book["cash"]),
            cash_diff_rs=cash_diff,
            mismatches=mismatches,
            unexpected_positions=unexpected_pos,
            newly_frozen=newly_frozen,
        )

    def accept_broker_symbol(
        self,
        book_id: str,
        symbol: str,
        broker: Broker,
        *,
        today: date | None = None,
        reason: str = "operator accepted broker state",
        sync_cash: bool = False,
    ) -> dict[str, Any]:
        """Human operator recovery (split/bonus or unrecorded fill): align local lots to broker qty/avg and unfreeze."""
        sym = symbol.strip().upper()
        today = today or date.today()
        bh = next((h for h in broker.holdings(include_closed_today=False) if h.symbol == sym), None)
        old_lots = self.open_lots(book_id, sym)
        earliest_date = old_lots[0]["buy_date"] if old_lots else today
        industry = old_lots[0]["industry"] if old_lots else "Unknown"
        old_stop = max((float(lt["stop_price"]) for lt in old_lots if lt["stop_price"] is not None), default=None)
        old_qty = sum(int(lt["remaining_qty"]) for lt in old_lots)

        with self.store._lock, self.engine.begin() as c:
            c.execute(
                update(swarm_lots)
                .where((swarm_lots.c.book_id == book_id) & (swarm_lots.c.symbol == sym) & (swarm_lots.c.remaining_qty > 0))
                .values(remaining_qty=0, closed_at=today)
            )
            if bh and bh.qty > 0:
                # Scale stop proportionally if this looks like a split/bonus adjustment
                adj_stop = None
                if old_stop is not None and old_qty > 0:
                    adj_stop = round(old_stop * (old_qty / bh.qty), 2)
                c.execute(insert(swarm_lots).values(
                    book_id=book_id,
                    symbol=sym,
                    industry=industry,
                    qty=int(bh.qty),
                    remaining_qty=int(bh.qty),
                    buy_price=float(bh.avg_buy_price or bh.avg_price or 0.0),
                    buy_date=earliest_date,
                    stop_price=adj_stop,
                    closed_at=None,
                    intent_id=None,
                ))
        if sync_cash:
            bal = broker.account()
            book = self.get_book(book_id)
            if book:
                delta = float(bal.available_cash) - float(book["cash"])
                self.update_book_cash(
                    book_id,
                    cash=bal.available_cash,
                    modelled_cash=float(book["modelled_cash"]) + delta,
                    broker_cash_last=bal.available_cash,
                )
        self.unfreeze_symbol(book_id, sym, reason)
        return {
            "symbol": sym,
            "previous_qty": old_qty,
            "broker_qty": bh.qty if bh else 0,
            "avg_price": float(bh.avg_buy_price or bh.avg_price) if bh else 0.0,
            "cash_synced": bool(sync_cash),
        }
