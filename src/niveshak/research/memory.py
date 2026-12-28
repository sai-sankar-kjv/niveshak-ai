# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Per-company research memory (Dexter pattern): each run stores a snapshot; the next run gets a deterministic
"what changed since the last memo" list and the previous swing factor to re-check."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

from sqlalchemy import Column, Date, DateTime, Integer, MetaData, String, Table, Text, insert, select

from niveshak.data.cache import Store

meta = MetaData()
memory = Table(
    "company_memory",
    meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("symbol", String(32), index=True),
    Column("as_of", Date, index=True),
    Column("created_at", DateTime(timezone=True)),
    Column("snapshot", Text),  # JSON
)

TRACKED = {  # metric -> (label, absolute change that counts as material)
    "technical.price": ("price", None),
    "technical.momentum_pct_rank": ("momentum percentile", 15),
    "technical.trend_stage": ("trend stage", 0.5),
    "fundamental.roe_pct": ("ROE %", 2),
    "fundamental.pe": ("P/E", 3),
    "fundamental.profit_yoy_last_q": ("last-quarter profit YoY %", 10),
    "fundamental.promoter_pct": ("promoter holding %", 0.5),
    "fundamental.promoter_pledged_pct": ("promoter pledge %", 1),
    "fundamental.debt_to_equity": ("debt/equity", 0.2),
    "fundamental.ocf_to_pat_latest": ("latest OCF/PAT", 0.2),
    "fundamental.last_quarter": ("latest reported quarter", None),
}


class CompanyMemory:
    def __init__(self, store: Store):
        self.engine = store.engine
        meta.create_all(self.engine)

    def last(self, symbol: str, before: date) -> dict | None:
        with self.engine.connect() as c:
            r = (
                c.execute(
                    select(memory)
                    .where((memory.c.symbol == symbol) & (memory.c.as_of < before))
                    .order_by(memory.c.as_of.desc())
                    .limit(1)
                )
                .mappings()
                .first()
            )
        return {**json.loads(r["snapshot"]), "as_of": str(r["as_of"])} if r else None

    def save(self, symbol: str, as_of: date, snapshot: dict) -> None:
        with self.engine.begin() as c:
            c.execute(memory.delete().where((memory.c.symbol == symbol) & (memory.c.as_of == as_of)))
            c.execute(
                insert(memory).values(
                    symbol=symbol, as_of=as_of, created_at=datetime.now(UTC), snapshot=json.dumps(snapshot, default=str)
                )
            )


def snapshot(rating: str, facts: dict, swing_factor: str | None, thesis: list[str], filings_latest: str | None) -> dict:
    flat = {}
    for key in TRACKED:
        dim, metric = key.split(".")
        f = facts.get("macro_news" if dim == "macro" else dim)
        flat[key] = f.metrics.get(metric) if f is not None else None
    return {
        "rating": rating,
        "metrics": flat,
        "swing_factor": swing_factor,
        "thesis": thesis[:3],
        "latest_filing_date": filings_latest,
    }


def what_changed(prev: dict | None, cur: dict, new_filings: list[str] | None = None) -> list[str]:
    if not prev:
        return []
    out = [f"previous memo: {prev['as_of']} rated {prev['rating']}"]
    if prev["rating"] != cur["rating"]:
        out.append(f"rating changed {prev['rating']} -> {cur['rating']}")
    for key, (label, thr) in TRACKED.items():
        a, b = prev["metrics"].get(key), cur["metrics"].get(key)
        if a is None or b is None or a == b:
            continue
        if key == "technical.price":
            out.append(f"price {a} -> {b} ({(b / a - 1) * 100:+.1f}%)")
        elif thr is None:
            out.append(f"{label}: {a} -> {b}")
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(b - a) >= thr:
            out.append(f"{label}: {a} -> {b}")
    if new_filings:
        out.append(
            f"{len(new_filings)} new exchange filing(s) since the last memo: "
            + "; ".join(t[:90] for t in new_filings[:3])
        )
    if prev.get("swing_factor"):
        out.append(f"previous swing factor to re-check: {prev['swing_factor']}")
    return out


def closed_outcomes(ledger_rows: list[dict], symbol: str, limit: int = 3) -> list[str]:
    """Closed paper-ledger outcomes for ``symbol`` (closes the feedback loop from past calls into research memory)."""
    closed = [r for r in ledger_rows if r.get("symbol") == symbol and r.get("status") == "closed"]
    closed.sort(key=lambda r: str(r.get("exit_date") or r.get("as_of") or ""), reverse=True)
    out = []
    for r in closed[:limit]:
        ret = f"{r['ret_pct']:+.1f}%" if r.get("ret_pct") is not None else "n/a"
        ex = f"{r['excess_pct']:+.1f} pp" if r.get("excess_pct") is not None else "n/a"
        out.append(
            f"past closed {r.get('rating')} ({r.get('as_of')} -> {r.get('exit_date')}, exit={r.get('exit_reason')}): "
            f"return {ret}, excess {ex} vs Nifty 500"
        )
    return out
