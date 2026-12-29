"""Adapter bridging Explorer closed BookStore trades + journal records into Niveshak's LessonStore (`L.<id>`)."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
from sqlalchemy import insert, select

from niveshak.learning.reflector import LessonStore, classify_outcome, lessons
from niveshak.research.evidence import Evidence, EvidenceStore
from sandbox.explorer.store import ExplorerStore

_REALIZED_ID_OFFSET = 1_000_000


def _compute_mfe_mae(
    df: pd.DataFrame | None, buy_date: date, sell_date: date, buy_price: float
) -> tuple[float | None, float | None]:
    if df is None or df.empty or buy_price <= 0:
        return None, None
    sub = df[(df.index >= pd.Timestamp(buy_date)) & (df.index <= pd.Timestamp(sell_date))]
    if sub.empty:
        return None, None
    hi = float(sub["High"].max()) if "High" in sub.columns else float(sub["Close"].max())
    lo = float(sub["Low"].min()) if "Low" in sub.columns else float(sub["Close"].min())
    return round((hi / buy_price - 1.0) * 100.0, 2), round((lo / buy_price - 1.0) * 100.0, 2)


def sync_closed_trade_lessons(
    estore: ExplorerStore,
    book_id: str,
    *,
    prices_map: dict[str, pd.DataFrame] | None = None,
    bench_df: pd.DataFrame | None = None,
    regime: str = "unknown",
) -> int:
    """Convert newly closed `swarm_realized` rows into point-in-time LessonStore entries inside `explorer.db`."""
    lstore = LessonStore(estore.store)
    prices = prices_map or {}
    realized = estore.books.realized_rows(book_id)
    if not realized:
        return 0

    with estore.engine.connect() as c:
        existing_ids = {int(r[0]) for r in c.execute(select(lessons.c.signal_id)).all()}

    journal_by_sym: dict[str, dict[str, Any]] = {}
    for j in estore.list_journal(limit=500):
        journal_by_sym.setdefault(j["symbol"], j)

    added = 0
    for row in realized:
        sig_id = _REALIZED_ID_OFFSET + int(row["id"])
        if sig_id in existing_ids:
            continue
        sym = str(row["symbol"]).upper()
        buy_d = row["buy_date"]
        sell_d = row["sell_date"]
        buy_px = float(row["buy_price"])
        sell_px = float(row["sell_price"])
        ret_pct = round((sell_px / buy_px - 1.0) * 100.0, 2) if buy_px > 0 else None

        bench_ret = None
        if isinstance(bench_df, pd.DataFrame) and not bench_df.empty:
            b_sub = bench_df[(bench_df.index >= pd.Timestamp(buy_d)) & (bench_df.index <= pd.Timestamp(sell_d))]
            if len(b_sub) >= 2 and float(b_sub["Close"].iloc[0]) > 0:
                bench_ret = (float(b_sub["Close"].iloc[-1]) / float(b_sub["Close"].iloc[0]) - 1.0) * 100.0
        excess_pct = round(ret_pct - bench_ret, 2) if (ret_pct is not None and bench_ret is not None) else None
        mfe, mae = _compute_mfe_mae(prices.get(sym), buy_d, sell_d, buy_px)

        j = journal_by_sym.get(sym) or {}
        ind = str(j.get("industry") or "Unknown")
        exit_reason = "stop" if (ret_pct is not None and ret_pct < 0) else "target"
        synth_sig = {
            "symbol": sym,
            "industry": ind,
            "market_regime": regime,
            "rating": "BUY",
            "as_of": buy_d,
            "exit_date": sell_d,
            "exit_reason": exit_reason,
            "ret_pct": ret_pct,
            "excess_pct": excess_pct,
            "mfe_pct": mfe,
            "mae_pct": mae,
            "risk_flags_json": "[]",
        }
        err_cls, root_cause, lesson_text, check_next = classify_outcome(synth_sig)
        if j.get("thesis"):
            root_cause = f"{root_cause} Original thesis: {str(j['thesis'])[:140]}"

        from datetime import UTC, datetime

        with estore.store._lock, lstore.engine.begin() as c:
            c.execute(
                insert(lessons).values(
                    signal_id=sig_id,
                    created_at=datetime.now(UTC),
                    resolved_at=sell_d,
                    symbol=sym,
                    industry=ind,
                    regime=regime,
                    rating="BUY",
                    exit_reason=exit_reason,
                    ret_pct=ret_pct,
                    excess_pct=excess_pct,
                    mfe_pct=mfe,
                    mae_pct=mae,
                    risk_flags_json="[]",
                    error_class=err_cls,
                    root_cause=root_cause,
                    lesson_text=lesson_text,
                    check_next_time=check_next,
                    rule_hypothesis="",
                    llm_used=0,
                )
            )
        added += 1
    return added


def inject_explorer_lessons(
    estore: ExplorerStore,
    ev_store: EvidenceStore,
    *,
    symbol: str,
    industry: str | None,
    regime: str | None,
    as_of: date,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve strictly point-in-time (`resolved_at < as_of`) Explorer lessons and expose as `L.<id>`."""
    lstore = LessonStore(estore.store)
    items = lstore.retrieve(symbol, industry, regime, [], as_of, limit=limit)
    for ls in items:
        ev_store.add(
            Evidence(
                id=f"L.{ls['id']}",
                kind="lesson",
                text=f"[{ls['error_class']}] {ls['lesson_text']} Check: {ls['check_next_time']}",
                source=f"explorer closed {ls['symbol']} post-mortem",
                as_of=str(ls["resolved_at"]),
            )
        )
    return items
