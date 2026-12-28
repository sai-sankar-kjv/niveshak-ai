# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Loop 1 — Episodic post-mortem reflector and point-in-time lesson memory.

Every closed signal in the paper ledger is analysed into a structured Lesson record. Future runs retrieve
relevant lessons strictly with ``resolved_at < as_of`` (zero look-ahead) and expose them as citable ``L.<id>``
evidence items in Research, Debate and Risk Manager."""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime, timedelta
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field
from sqlalchemy import Column, Date, DateTime, Float, Integer, MetaData, String, Table, Text, insert, select

from niveshak.agents.analysts import unverified_numbers
from niveshak.agents.llm import LLMUnavailable, complete_json
from niveshak.data.cache import Store
from niveshak.ledger import POSITION_RATINGS, Ledger
from niveshak.research.memory import CompanyMemory

log = logging.getLogger(__name__)

meta = MetaData()
lessons = Table(
    "lessons",
    meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("signal_id", Integer, unique=True, index=True),
    Column("created_at", DateTime(timezone=True)),
    Column("resolved_at", Date, index=True),  # strict PIT cutoff for retrieval
    Column("symbol", String(32), index=True),
    Column("industry", String(64), index=True, nullable=True),
    Column("regime", String(32), index=True, nullable=True),
    Column("rating", String(32)),
    Column("exit_reason", String(16), nullable=True),
    Column("ret_pct", Float, nullable=True),
    Column("excess_pct", Float, nullable=True),
    Column("mfe_pct", Float, nullable=True),
    Column("mae_pct", Float, nullable=True),
    Column("risk_flags_json", Text, nullable=True),
    Column("error_class", String(32), index=True),
    Column("root_cause", Text),
    Column("lesson_text", Text),
    Column("check_next_time", Text),
    Column("rule_hypothesis", Text, nullable=True),
    Column("llm_used", Integer, default=0),
)

ErrorClass = Literal[
    "premature_stop",
    "momentum_reversal",
    "fundamental_cash_miss",
    "valuation_derating",
    "governance_shock",
    "missed_winner",
    "clean_winner",
    "underperformance",
    "neutral_outcome",
]

POSTMORTEM_SYSTEM = """You are conducting a concise, objective post-mortem on a closed Indian equity paper signal.
Compare the entry snapshot (thesis, swing factor, risk flags, valuation, regime) with the realized outcome.
Rules:
- Use ONLY numbers present in the JSON payload. Never invent figures or external events.
- Be specific about what went right or wrong and what check would catch a similar failure earlier.
- Keep lesson_text <= 35 words and check_next_time <= 25 words."""


class PostMortemOut(BaseModel):
    root_cause: str = Field(description="1-2 sentences explaining why the outcome occurred")
    lesson_text: str = Field(description="<= 35 words, reusable lesson for future runs")
    check_next_time: str = Field(description="<= 25 words, concrete verification check")
    rule_hypothesis: str = Field(default="", description="optional deterministic rule hypothesis if a pattern recurs")


def _parse_flags(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        got = json.loads(raw)
        return [str(x) for x in got] if isinstance(got, list) else []
    except ValueError:
        return []


def _fmt_num(val: float | None, suffix: str = "%", signed: bool = True) -> str:
    if val is None:
        return "n/a"
    return f"{val:+.1f}{suffix}" if signed else f"{val:.1f}{suffix}"


def classify_outcome(sig: dict, post_exit_rebound_pct: float | None = None) -> tuple[ErrorClass, str, str, str]:
    """Deterministic taxonomy for any closed paper signal (works offline with --no-llm)."""
    rating = sig.get("rating") or ""
    reason = sig.get("exit_reason") or ""
    ret = sig.get("ret_pct")
    excess = sig.get("excess_pct")
    mfe = sig.get("mfe_pct")
    mae = sig.get("mae_pct")
    flags = _parse_flags(sig.get("risk_flags_json"))
    val_exp = (sig.get("valuation_expectation") or "").lower()
    sym = sig.get("symbol", "")
    ind = sig.get("industry") or "this sector"
    regime = sig.get("market_regime") or "unknown"
    as_of = sig.get("as_of")
    exit_d = sig.get("exit_date")
    days = (exit_d - as_of).days if isinstance(exit_d, date) and isinstance(as_of, date) else None
    ret_s, exc_s, mfe_s, mae_s = _fmt_num(ret), _fmt_num(excess, " pp"), _fmt_num(mfe), _fmt_num(mae)

    if rating not in POSITION_RATINGS:
        if excess is not None and excess >= 15.0:
            return (
                "missed_winner",
                f"{rating} on {sym} beat Nifty 500 by {exc_s} over 6m (return {ret_s}).",
                f"Missed winner in {ind}: {sym} ({rating}) beat Nifty 500 by {exc_s} despite missing BUY.",
                "Re-check whether momentum cutoff or cap gate filtered out an early Stage 1->2 leader.",
            )
        return (
            "neutral_outcome",
            f"{rating} on {sym} finished at {exc_s} vs Nifty 500." if excess is not None else "Observed.",
            f"Non-position {rating} on {sym}: {exc_s} vs Nifty 500 over 6m." if excess is not None else "Observed.",
            "Continue monitoring momentum percentile and governance disclosures.",
        )

    # Position signals (BUY / ACCUMULATE)
    if reason == "target" or (excess is not None and excess >= 5.0 and (ret or 0) > 0):
        return (
            "clean_winner",
            f"{sym} ({rating}, {ind}, {regime}) exited via {reason}: {ret_s} ({exc_s} vs Nifty 500).",
            f"Winning {ind} setup ({regime}): {sym} returned {ret_s} ({exc_s} excess, MFE {mfe_s}).",
            "Maintain trailing stop discipline and check LTCG window before booking early.",
        )

    if reason == "stop" and (
        (post_exit_rebound_pct is not None and post_exit_rebound_pct >= 15.0)
        or (mfe is not None and mfe >= 10.0)
    ):
        extra = f" and rebounded +{post_exit_rebound_pct:.1f}% after exit" if post_exit_rebound_pct is not None else ""
        return (
            "premature_stop",
            f"{sym} hit stop at {ret_s} after reaching MFE {mfe_s}{extra}.",
            f"Premature stop on {sym} ({ind}): reached MFE {mfe_s} before stopping out{extra}.",
            "Check ATR stop width vs normal weekly volatility and trail stop once +10% in profit.",
        )

    if reason == "stop" and days is not None and days < 60 and (mae is not None and mae <= -15.0):
        return (
            "momentum_reversal",
            f"{sym} reversed sharply within {days} days (return {ret_s}, MAE {mae_s}, {regime} regime).",
            f"Sharp momentum reversal on {sym} ({ind}, {regime} regime): stopped in {days}d at {ret_s}.",
            "Verify sector RS, India VIX, and extended distance above 50-DMA before full-size entry.",
        )

    gov_keywords = ("pledge", "adverse", "regulatory", "auditor", "surveillance", "asm", "gsm", "esm")
    if (excess or 0) < 0 and (
        bool(sig.get("human_review"))
        or any(k in " ".join(flags).lower() for k in gov_keywords)
    ):
        why = f"flags ({', '.join(flags)})" if flags else "Debate Judge human-review hold"
        return (
            "governance_shock",
            f"{sym} lagged by {exc_s} ({ret_s}) after entering with governance/review caution ({why}).",
            f"Governance/review caution ({why}) preceded {exc_s} underperformance on {sym} ({ind}).",
            "Treat surveillance/pledge flags and Debate Judge human-review holds as mandatory pre-trade checks.",
        )

    if any(k in " ".join(flags).lower() for k in ("cash", "leverage", "interest", "quality")) and (excess or 0) < 0:
        return (
            "fundamental_cash_miss",
            f"{sym} underperformed ({exc_s}) after entering with failed flags: {', '.join(flags)}.",
            f"Cash/balance-sheet flags ({', '.join(flags)}) preceded {exc_s} underperformance on {sym} ({ind}).",
            "Scrutinize OCF/PAT deterioration and net-debt rise in concalls before sizing up.",
        )

    if val_exp == "demanding" and (excess or 0) < 0:
        return (
            "valuation_derating",
            f"{sym} entered with demanding reverse-DCF expectations and lagged by {exc_s} ({ret_s}).",
            f"Demanding valuation on {sym} ({ind}) derated: return {ret_s} ({exc_s} vs Nifty 500).",
            "Compare reverse-DCF implied growth against management guidance before buying extended multiples.",
        )

    return (
        "underperformance" if (excess or 0) < 0 else "neutral_outcome",
        f"{sym} exited via {reason} with {ret_s} return ({exc_s} vs Nifty 500).",
        f"{sym} ({ind}, {regime} regime) exited on {reason} at {ret_s} ({exc_s} excess).",
        "Review whether sector relative strength faded ahead of the exit.",
    )


def _post_exit_rebound(sig: dict, df: pd.DataFrame | None) -> float | None:
    if df is None or df.empty or not sig.get("exit_date") or not sig.get("exit_price"):
        return None
    ex_ts = pd.Timestamp(sig["exit_date"])
    after = df[(df.index > ex_ts) & (df.index <= ex_ts + pd.Timedelta(days=60))]
    if after.empty:
        return None
    return round(float((after["High"].max() / float(sig["exit_price"]) - 1) * 100), 1)


class LessonStore:
    def __init__(self, store: Store):
        self.engine = store.engine
        meta.create_all(self.engine)

    def has_signal(self, signal_id: int) -> bool:
        with self.engine.connect() as c:
            return c.execute(select(lessons.c.id).where(lessons.c.signal_id == signal_id).limit(1)).first() is not None

    def save(self, row: dict) -> int:
        with self.engine.begin() as c:
            if row.get("signal_id") is not None:
                c.execute(lessons.delete().where(lessons.c.signal_id == row["signal_id"]))
            return int(c.execute(insert(lessons).values(**row)).inserted_primary_key[0])

    def all(self, limit: int = 200) -> list[dict]:
        with self.engine.connect() as c:
            rows = c.execute(
                select(lessons).order_by(lessons.c.resolved_at.desc(), lessons.c.id.desc()).limit(limit)
            ).mappings().all()
        return [dict(r) for r in rows]

    def retrieve(
        self,
        symbol: str,
        industry: str | None,
        regime: str | None,
        failed_flags: list[str] | None,
        as_of: date,
        limit: int = 5,
    ) -> list[dict]:
        """Strict point-in-time retrieval (resolved_at < as_of), ranked by relevance and recency."""
        with self.engine.connect() as c:
            rows = c.execute(select(lessons).where(lessons.c.resolved_at < as_of)).mappings().all()
        if not rows:
            return []
        flag_set = {f.lower() for f in (failed_flags or [])}
        reg_low = (regime or "").lower().split()[0] if regime else ""
        scored: list[tuple[float, dict]] = []
        for r in rows:
            d = dict(r)
            if d["error_class"] == "neutral_outcome" and d["symbol"] != symbol:
                continue
            score = 0.0
            if d["symbol"] == symbol:
                score += 4.0
            if industry and d.get("industry") == industry:
                score += 2.0
            if reg_low and d.get("regime") and d["regime"].lower().startswith(reg_low):
                score += 1.5
            lflags = {f.lower() for f in _parse_flags(d.get("risk_flags_json"))}
            overlap = len(flag_set & lflags)
            if overlap:
                score += 1.5 * overlap
            if score <= 0:
                continue
            if d["error_class"] not in ("clean_winner", "neutral_outcome"):
                score += 0.5  # slightly prioritize actionable mistakes
            age_days = max(0, (as_of - d["resolved_at"]).days)
            score *= 1.0 / (1.0 + age_days / 365.0)
            scored.append((score, d))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [d for _, d in scored[:limit]]


def run_postmortems(
    ledger: Ledger,
    store: Store,
    prices_for=None,
    use_llm: bool = False,
    model: str | None = None,
    llm_cfg: dict | None = None,
) -> list[dict]:
    """Generate and persist post-mortem lessons for all closed champion signals not yet reflected."""
    lstore = LessonStore(store)
    cmem = CompanyMemory(store)
    created: list[dict] = []
    for sig in ledger.rows("closed"):
        sid = sig["id"]
        if sig.get("postmortem_done") or lstore.has_signal(sid):
            continue
        df = prices_for(sig["symbol"]) if prices_for else None
        rebound = _post_exit_rebound(sig, df) if sig.get("exit_reason") == "stop" else None
        err_cls, root_cause, lesson_txt, check_next = classify_outcome(sig, rebound)
        rule_hyp = ""
        llm_used = 0
        if use_llm and model:
            as_of_d = date.fromisoformat(str(sig["as_of"])) if isinstance(sig["as_of"], str) else sig["as_of"]
            # Query `< as_of_d + 1 day` so the exact entry-day snapshot (as_of == sig["as_of"]) is retrieved.
            snap = cmem.last(sig["symbol"], as_of_d + timedelta(days=1))
            payload = {
                "signal": {k: sig.get(k) for k in (
                    "symbol", "industry", "rating", "as_of", "exit_date", "exit_reason", "price", "exit_price",
                    "ret_pct", "excess_pct", "mfe_pct", "mae_pct", "market_regime", "valuation_expectation",
                )},
                "risk_flags": _parse_flags(sig.get("risk_flags_json")),
                "post_exit_rebound_60d_pct": rebound,
                "deterministic_class": err_cls,
                "entry_snapshot": snap,
            }
            try:
                out = complete_json(
                    model, POSTMORTEM_SYSTEM, json.dumps(payload, default=str, indent=1),
                    PostMortemOut, (llm_cfg or {}).get("temperature", 0.2), (llm_cfg or {}).get("timeout_s", 120),
                )
                bad = unverified_numbers([out.root_cause, out.lesson_text, out.check_next_time], payload)
                if not bad:
                    root_cause, lesson_txt, check_next, rule_hyp = (
                        out.root_cause, out.lesson_text, out.check_next_time, out.rule_hypothesis
                    )
                    llm_used = 1
            except LLMUnavailable as e:
                log.warning("post-mortem LLM unavailable for %s: %s", sig["symbol"], e)
        resolved = sig.get("exit_date") or sig.get("last_review") or date.today()
        row = {
            "signal_id": sid,
            "created_at": datetime.now(UTC),
            "resolved_at": resolved,
            "symbol": sig["symbol"],
            "industry": sig.get("industry"),
            "regime": sig.get("market_regime"),
            "rating": sig["rating"],
            "exit_reason": sig.get("exit_reason"),
            "ret_pct": sig.get("ret_pct"),
            "excess_pct": sig.get("excess_pct"),
            "mfe_pct": sig.get("mfe_pct"),
            "mae_pct": sig.get("mae_pct"),
            "risk_flags_json": sig.get("risk_flags_json"),
            "error_class": err_cls,
            "root_cause": root_cause,
            "lesson_text": lesson_txt,
            "check_next_time": check_next,
            "rule_hypothesis": rule_hyp,
            "llm_used": llm_used,
        }
        lid = lstore.save(row)
        ledger.mark_postmortem_done(sid)
        created.append({**row, "id": lid})
    return created
