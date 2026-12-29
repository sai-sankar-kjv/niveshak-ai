"""Explorer isolated SQLite store (events, watchlist, journal, runs, AI costs) and kernel-authoritative flock helpers."""

from __future__ import annotations

import fcntl
import json
import os
import time
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import (
    Column,
    Date,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    delete,
    insert,
    select,
    update,
)

from niveshak.config import ROOT
from niveshak.data.cache import Store
from niveshak.data.providers.events import MarketEvent
from niveshak.kernel.store import BookStore

EXPLORER_CONFIG_PATH = Path(__file__).parent / "config.yaml"

explorer_meta = MetaData()

explorer_events = Table(
    "explorer_events",
    explorer_meta,
    Column("event_id", String(64), primary_key=True),
    Column("source", String(64), nullable=False, index=True),
    Column("source_kind", String(32), nullable=False, index=True),
    Column("publisher", String(128), nullable=False),
    Column("title", Text, nullable=False),
    Column("summary", Text, nullable=False, default=""),
    Column("url", Text, nullable=True),
    Column("published_at", DateTime(timezone=True), nullable=True, index=True),
    Column("first_seen_at", DateTime(timezone=True), nullable=False, index=True),
    Column("symbols_json", Text, nullable=False, default="[]"),
    Column("sectors_json", Text, nullable=False, default="[]"),
    Column("direction", String(16), nullable=False, default="neutral"),
    Column("wire_hash", String(64), nullable=False, default="", index=True),
    Column("publishers_json", Text, nullable=False, default="[]"),
    Column("action", String(32), nullable=False, default="watch", index=True),
    Column("action_reason", Text, nullable=False, default=""),
    Column("status", String(24), nullable=False, default="new"),
)

explorer_watchlist = Table(
    "explorer_watchlist",
    explorer_meta,
    Column("symbol", String(32), primary_key=True),
    Column("industry", String(64), nullable=False, default="Unknown"),
    Column("entry_type", String(24), nullable=False, default="buy_now"),
    Column("entry_low", Float, nullable=False),
    Column("entry_high", Float, nullable=False),
    Column("stop_price", Float, nullable=False),
    Column("add_level", Float, nullable=True),
    Column("expires_on", Date, nullable=False, index=True),
    Column("conviction", Float, nullable=False, default=0.5),
    Column("source_tags_json", Text, nullable=False, default="[]"),
    Column("thesis_summary", Text, nullable=False, default=""),
    Column("plan_json", Text, nullable=False, default="{}"),
    Column("status", String(24), nullable=False, default="watching", index=True),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

explorer_journal = Table(
    "explorer_journal",
    explorer_meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("symbol", String(32), nullable=False, index=True),
    Column("industry", String(64), nullable=False, default="Unknown"),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("entry_date", Date, nullable=True, index=True),
    Column("exit_date", Date, nullable=True),
    Column("thesis", Text, nullable=False),
    Column("invalidation", Text, nullable=False),
    Column("conviction", Float, nullable=False, default=0.5),
    Column("source_tags_json", Text, nullable=False, default="[]"),
    Column("entry_plan_json", Text, nullable=False, default="{}"),
    Column("pre_event_risk_note", Text, nullable=False, default=""),
    Column("counterfactual_entry_px", Float, nullable=True),
    Column("counterfactual_qty", Integer, nullable=True),
    Column("status", String(24), nullable=False, default="open", index=True),
    Column("outcome_notes", Text, nullable=False, default=""),
)

explorer_runs = Table(
    "explorer_runs",
    explorer_meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("slot", String(24), nullable=False, index=True),
    Column("run_date", Date, nullable=False, index=True),
    Column("started_at", DateTime(timezone=True), nullable=False),
    Column("completed_at", DateTime(timezone=True), nullable=True),
    Column("mood_json", Text, nullable=False, default="{}"),
    Column("sectors_json", Text, nullable=False, default="[]"),
    Column("candidates_json", Text, nullable=False, default="[]"),
    Column("llm_calls", Integer, nullable=False, default=0),
    Column("prompt_tokens", Integer, nullable=False, default=0),
    Column("completion_tokens", Integer, nullable=False, default=0),
    Column("status", String(24), nullable=False, default="ok"),
    Column("summary", Text, nullable=False, default=""),
)

explorer_ai_costs = Table(
    "explorer_ai_costs",
    explorer_meta,
    Column("month_key", String(16), primary_key=True),  # YYYY-MM
    Column("amount_rs", Float, nullable=False),
    Column("recorded_at", DateTime(timezone=True), nullable=False),
)


class ExplorerLockError(RuntimeError):
    """Another Explorer process holds explorer.lock."""


def load_explorer_config(path: Path | None = None) -> dict[str, Any]:
    p = path or EXPLORER_CONFIG_PATH
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def is_flock_held(path: Path) -> tuple[bool, int | None]:
    """Kernel-authoritative check whether another process holds an exclusive flock on `path`.

    `kernel.lock` / `swarm.lock` remain on disk after runs (never unlinked), so `path.exists()` is invalid.
    This probes `LOCK_EX | LOCK_NB` and immediately releases (`LOCK_UN`), never holding Phase 1's lock.
    """
    if not path.exists():
        return False, None
    fd = os.open(str(path), os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pid: int | None = None
            try:
                raw = path.read_text(encoding="utf-8", errors="ignore").strip()
                if raw.isdigit():
                    pid = int(raw)
            except OSError:
                pass
            return True, pid
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False, None
    finally:
        os.close(fd)


def wait_for_phase1_locks(
    lock_paths: list[Path],
    *,
    timeout_s: float = 900.0,
    poll_s: float = 5.0,
) -> tuple[bool, str]:
    """Wait until none of the Phase 1 locks are held (never acquires them for the run duration)."""
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        held_desc: list[str] = []
        for lp in lock_paths:
            held, pid = is_flock_held(lp)
            if held:
                held_desc.append(f"{lp.name} (pid={pid or '?'})")
        if not held_desc:
            return True, "clear"
        if time.monotonic() >= deadline:
            return False, f"Phase 1 lock still held after {timeout_s:g}s: {', '.join(held_desc)}"
        time.sleep(min(poll_s, max(0.05, deadline - time.monotonic())))


@contextmanager
def explorer_lock(lock_path: Path | None = None):
    path = lock_path or (ROOT / "data" / "sandbox" / "explorer.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise ExplorerLockError(f"explorer lock already held: {path}") from e
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
        yield path
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


class ExplorerStore:
    """Isolated persistence for Explorer books, events, watchlist, journal, runs, and AI costs."""

    def __init__(self, db_path: Path | str | None = None, *, store: Store | None = None):
        if store is not None:
            self.store = store
        else:
            p = Path(db_path or (ROOT / "data" / "sandbox" / "explorer.db"))
            p.parent.mkdir(parents=True, exist_ok=True)
            self.store = Store(f"sqlite:///{p}")
        self.engine = self.store.engine
        self.books = BookStore(self.store)
        explorer_meta.create_all(self.engine)

    # ---------- events ----------
    def upsert_events(self, events: list[MarketEvent]) -> int:
        saved = 0
        with self.store._lock, self.engine.begin() as c:
            for ev in events:
                exists = c.execute(
                    select(explorer_events.c.event_id).where(explorer_events.c.event_id == ev.event_id)
                ).first()
                row = {
                    "event_id": ev.event_id,
                    "source": ev.source,
                    "source_kind": ev.source_kind,
                    "publisher": ev.publisher,
                    "title": ev.title,
                    "summary": ev.summary,
                    "url": ev.url,
                    "published_at": ev.published_at,
                    "first_seen_at": ev.first_seen_at,
                    "symbols_json": json.dumps(ev.symbols),
                    "sectors_json": json.dumps(ev.sectors),
                    "direction": ev.direction,
                    "wire_hash": ev.wire_hash,
                    "publishers_json": json.dumps(ev.corroborating_publishers),
                    "action": ev.action,
                    "action_reason": ev.action_reason,
                    "status": ev.status,
                }
                if exists:
                    upd = {k: v for k, v in row.items() if k not in ("event_id", "first_seen_at")}
                    c.execute(update(explorer_events).where(explorer_events.c.event_id == ev.event_id).values(**upd))
                else:
                    c.execute(insert(explorer_events).values(**row))
                    saved += 1
        return saved

    def recent_events(self, limit: int = 100, *, action: str | None = None) -> list[dict[str, Any]]:
        q = select(explorer_events).order_by(explorer_events.c.first_seen_at.desc()).limit(limit)
        if action:
            q = q.where(explorer_events.c.action == action)
        with self.engine.connect() as c:
            rows = c.execute(q).mappings().all()
        out = []
        for r in rows:
            d = dict(r)
            d["symbols"] = json.loads(d.pop("symbols_json", "[]"))
            d["sectors"] = json.loads(d.pop("sectors_json", "[]"))
            d["corroborating_publishers"] = json.loads(d.pop("publishers_json", "[]"))
            out.append(d)
        return out

    # ---------- watchlist ----------
    def upsert_watchlist(
        self,
        *,
        symbol: str,
        industry: str,
        entry_type: str,
        entry_low: float,
        entry_high: float,
        stop_price: float,
        add_level: float | None,
        expires_on: date,
        conviction: float,
        source_tags: list[str],
        thesis_summary: str,
        plan: dict[str, Any],
        status: str = "watching",
    ) -> None:
        sym = symbol.strip().upper()
        now = datetime.now(UTC)
        row = {
            "symbol": sym,
            "industry": industry or "Unknown",
            "entry_type": entry_type,
            "entry_low": float(entry_low),
            "entry_high": float(entry_high),
            "stop_price": float(stop_price),
            "add_level": float(add_level) if add_level is not None else None,
            "expires_on": expires_on,
            "conviction": float(conviction),
            "source_tags_json": json.dumps(source_tags),
            "thesis_summary": thesis_summary,
            "plan_json": json.dumps(plan, default=str),
            "status": status,
            "updated_at": now,
        }
        with self.store._lock, self.engine.begin() as c:
            c.execute(delete(explorer_watchlist).where(explorer_watchlist.c.symbol == sym))
            c.execute(insert(explorer_watchlist).values(**row))

    def active_watchlist(self, *, today: date | None = None) -> list[dict[str, Any]]:
        today = today or date.today()
        with self.engine.connect() as c:
            rows = (
                c.execute(
                    select(explorer_watchlist)
                    .where((explorer_watchlist.c.status == "watching") & (explorer_watchlist.c.expires_on >= today))
                    .order_by(explorer_watchlist.c.conviction.desc())
                )
                .mappings()
                .all()
            )
        out = []
        for r in rows:
            d = dict(r)
            d["source_tags"] = json.loads(d.pop("source_tags_json", "[]"))
            d["plan"] = json.loads(d.pop("plan_json", "{}"))
            out.append(d)
        return out

    def expire_watchlist(self, today: date) -> int:
        with self.store._lock, self.engine.begin() as c:
            res = c.execute(
                update(explorer_watchlist)
                .where((explorer_watchlist.c.status == "watching") & (explorer_watchlist.c.expires_on < today))
                .values(status="expired", updated_at=datetime.now(UTC))
            )
            return int(res.rowcount or 0)

    def set_watchlist_status(self, symbol: str, status: str) -> None:
        with self.store._lock, self.engine.begin() as c:
            c.execute(
                update(explorer_watchlist)
                .where(explorer_watchlist.c.symbol == symbol.strip().upper())
                .values(status=status, updated_at=datetime.now(UTC))
            )

    # ---------- journal ----------
    def add_journal_entry(
        self,
        *,
        symbol: str,
        industry: str,
        thesis: str,
        invalidation: str,
        conviction: float,
        source_tags: list[str],
        entry_plan: dict[str, Any],
        entry_date: date | None = None,
        pre_event_risk_note: str = "",
        counterfactual_entry_px: float | None = None,
        counterfactual_qty: int | None = None,
        status: str = "open",
    ) -> int:
        now = datetime.now(UTC)
        with self.store._lock, self.engine.begin() as c:
            res = c.execute(
                insert(explorer_journal).values(
                    symbol=symbol.strip().upper(),
                    industry=industry or "Unknown",
                    created_at=now,
                    updated_at=now,
                    entry_date=entry_date,
                    thesis=thesis,
                    invalidation=invalidation,
                    conviction=float(conviction),
                    source_tags_json=json.dumps(source_tags),
                    entry_plan_json=json.dumps(entry_plan, default=str),
                    pre_event_risk_note=pre_event_risk_note,
                    counterfactual_entry_px=counterfactual_entry_px,
                    counterfactual_qty=counterfactual_qty,
                    status=status,
                )
            )
            return int(res.inserted_primary_key[0])

    def list_journal(self, *, status: str | None = None, symbol: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        q = select(explorer_journal).order_by(explorer_journal.c.created_at.desc()).limit(limit)
        if status:
            q = q.where(explorer_journal.c.status == status)
        if symbol:
            q = q.where(explorer_journal.c.symbol == symbol.strip().upper())
        with self.engine.connect() as c:
            rows = c.execute(q).mappings().all()
        out = []
        for r in rows:
            d = dict(r)
            d["source_tags"] = json.loads(d.pop("source_tags_json", "[]"))
            d["entry_plan"] = json.loads(d.pop("entry_plan_json", "{}"))
            out.append(d)
        return out

    def promote_planned_journal(self, symbol: str, entry_date: date, entry_px: float, qty: int) -> None:
        """Promote a `planned` journal row to `open` once its BUY order actually fills."""
        with self.store._lock, self.engine.begin() as c:
            c.execute(
                update(explorer_journal)
                .where((explorer_journal.c.symbol == symbol.strip().upper()) & (explorer_journal.c.status == "planned"))
                .values(
                    status="open",
                    entry_date=entry_date,
                    counterfactual_entry_px=round(float(entry_px), 4),
                    counterfactual_qty=int(qty),
                    updated_at=datetime.now(UTC),
                )
            )

    def cancel_planned_journal(self, symbol: str, reason: str = "") -> None:
        """Mark a `planned` journal row as `cancelled` when its BUY order is cancelled/skipped/expired/rejected."""
        with self.store._lock, self.engine.begin() as c:
            c.execute(
                update(explorer_journal)
                .where((explorer_journal.c.symbol == symbol.strip().upper()) & (explorer_journal.c.status == "planned"))
                .values(status="cancelled", outcome_notes=reason[:200], updated_at=datetime.now(UTC))
            )

    def close_journal_for_symbol(self, symbol: str, exit_date: date, outcome_notes: str = "") -> None:
        with self.store._lock, self.engine.begin() as c:
            c.execute(
                update(explorer_journal)
                .where((explorer_journal.c.symbol == symbol.strip().upper()) & (explorer_journal.c.status == "open"))
                .values(status="closed", exit_date=exit_date, outcome_notes=outcome_notes, updated_at=datetime.now(UTC))
            )

    def stamp_counterfactual(self, symbol: str, entry_px: float, qty: int) -> None:
        with self.store._lock, self.engine.begin() as c:
            c.execute(
                update(explorer_journal)
                .where(
                    (explorer_journal.c.symbol == symbol.strip().upper())
                    & (explorer_journal.c.status == "open")
                    & (explorer_journal.c.counterfactual_entry_px.is_(None))
                )
                .values(
                    counterfactual_entry_px=round(float(entry_px), 4),
                    counterfactual_qty=int(qty),
                    updated_at=datetime.now(UTC),
                )
            )

    # ---------- runs & LLM usage ----------
    def record_run(
        self,
        *,
        slot: str,
        run_date: date,
        started_at: datetime,
        mood: dict[str, Any] | None = None,
        sectors: list[dict[str, Any]] | None = None,
        candidates: list[dict[str, Any]] | None = None,
        llm_calls: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        status: str = "ok",
        summary: str = "",
    ) -> int:
        with self.store._lock, self.engine.begin() as c:
            res = c.execute(
                insert(explorer_runs).values(
                    slot=slot,
                    run_date=run_date,
                    started_at=started_at,
                    completed_at=datetime.now(UTC),
                    mood_json=json.dumps(mood or {}, default=str),
                    sectors_json=json.dumps(sectors or [], default=str),
                    candidates_json=json.dumps(candidates or [], default=str),
                    llm_calls=int(llm_calls),
                    prompt_tokens=int(prompt_tokens),
                    completion_tokens=int(completion_tokens),
                    status=status,
                    summary=summary,
                )
            )
            return int(res.inserted_primary_key[0])

    def llm_calls_today(self, run_date: date) -> int:
        with self.engine.connect() as c:
            rows = c.execute(select(explorer_runs.c.llm_calls).where(explorer_runs.c.run_date == run_date)).all()
        return sum(int(r[0] or 0) for r in rows)

    def recent_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            rows = c.execute(select(explorer_runs).order_by(explorer_runs.c.started_at.desc()).limit(limit)).mappings().all()
        out = []
        for r in rows:
            d = dict(r)
            d["mood"] = json.loads(d.pop("mood_json", "{}"))
            d["sectors"] = json.loads(d.pop("sectors_json", "[]"))
            d["candidates"] = json.loads(d.pop("candidates_json", "[]"))
            out.append(d)
        return out

    def total_llm_usage(self) -> dict[str, int]:
        with self.engine.connect() as c:
            rows = c.execute(
                select(explorer_runs.c.llm_calls, explorer_runs.c.prompt_tokens, explorer_runs.c.completion_tokens)
            ).all()
        return {
            "calls": sum(int(r[0] or 0) for r in rows),
            "prompt_tokens": sum(int(r[1] or 0) for r in rows),
            "completion_tokens": sum(int(r[2] or 0) for r in rows),
        }

    # ---------- AI cost accounting ----------
    def record_prorated_ai_cost(self, start_date: date, as_of: date, monthly_cost_rs: float | None) -> float:
        """Record prorated cumulative AI cost (`monthly_cost_rs * elapsed_days / 30`) cleanly across month boundaries."""
        if monthly_cost_rs is not None and monthly_cost_rs > 0:
            elapsed = max(0, (as_of - start_date).days)
            accrued = round(float(monthly_cost_rs) * elapsed / 30.0, 2)
            with self.store._lock, self.engine.begin() as c:
                c.execute(delete(explorer_ai_costs))
                c.execute(
                    insert(explorer_ai_costs).values(
                        month_key="prorated_total", amount_rs=accrued, recorded_at=datetime.now(UTC)
                    )
                )
            return accrued
        return self.cumulative_ai_cost_rs()

    def record_monthly_ai_cost(self, as_of: date, monthly_cost_rs: float | None) -> float:
        """Legacy helper: prorate by elapsed days when book NAV exists, else record single month."""
        return self.record_prorated_ai_cost(as_of, as_of, monthly_cost_rs)

    def cumulative_ai_cost_rs(self) -> float:
        with self.engine.connect() as c:
            rows = c.execute(select(explorer_ai_costs.c.amount_rs)).all()
        return round(sum(float(r[0] or 0.0) for r in rows), 2)
