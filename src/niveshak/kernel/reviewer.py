# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Bounded LLM Reviewer agent: APPROVE | HALF | DELAY | VETO on proposed BUYs only, with evidence-ID verification."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field

from niveshak.agents.analysts import unverified_numbers
from niveshak.agents.claims import check_facts, contradictions
from niveshak.agents.llm import LLMUnavailable, complete_json
from niveshak.models import InvestmentMemo

REVIEWER_SYSTEM = """You are the final buy-side Reviewer for a systematic NSE Nifty 200 momentum portfolio (12-1 momentum).
Rules propose buys; you can ONLY return APPROVE, HALF, DELAY, or VETO for THIS buy candidate.
You can NEVER add a stock, increase size, or block a sell.

CRITICAL — DO NOT ANTI-SELECT MOMENTUM WINNERS:
- NEVER VETO or HALF a stock merely because its P/E looks expensive, it rallied strongly, it is extended above
  moving averages, or because of standard financial/forensic flags that Python has ALREADY halved.
- Top-quintile momentum stocks naturally look extended and richly valued; vetoing them destroys the strategy's edge.

When to act:
- APPROVE: default when there is no severe unresolved qualitative issue and no hidden theme crowding.
- HALF: meaningful hidden book crowding (e.g., adding a 3rd/4th stock tied to the exact same macro theme/customer
  like PSU defence/railways/power capex across different NSE industry labels) OR moderate unresolved debate risk.
- DELAY: material near-term binary event / temporary data ambiguity that warrants waiting 1-2 sessions.
- VETO: ONLY for severe, concrete, evidence-cited issues that Python rules missed — e.g., unresolved governance,
  accounting/cash-flow contradiction surfaced by filings/concalls or Debate Judge `human_review=true`, severe
  regulatory/promoter red flag, or extreme duplicate-theme exposure already saturating the book.

GROUNDING RULES:
- Cite 1-4 exact `evidence_ids` from the provided evidence list (or `BOOK` if citing book crowding) for HALF/DELAY/VETO.
- Every number you quote MUST appear verbatim in the provided brief or cited evidence.
- Keep `reason` under 40 words, plain English, strictly factual."""


class ReviewVerdict(BaseModel):
    verdict: Literal["APPROVE", "HALF", "DELAY", "VETO"]
    reason: str
    evidence_ids: list[str] = Field(default_factory=list)
    llm_used: bool = False
    warnings: list[str] = Field(default_factory=list)


class _ReviewerLLMOut(BaseModel):
    verdict: Literal["APPROVE", "HALF", "DELAY", "VETO"]
    reason: str
    evidence_ids: list[str] = Field(default_factory=list)


def _book_summary(open_lots: list[dict], book_nav: float) -> dict:
    by_sym: dict[str, dict] = {}
    by_ind: dict[str, float] = {}
    for lt in open_lots:
        sym = lt["symbol"]
        val = int(lt["remaining_qty"]) * float(lt.get("current_price") or lt["buy_price"])
        cur = by_sym.setdefault(sym, {"symbol": sym, "industry": lt["industry"], "value_rs": 0.0})
        cur["value_rs"] += val
        by_ind[lt["industry"]] = by_ind.get(lt["industry"], 0.0) + val
    holdings = [
        {"symbol": v["symbol"], "industry": v["industry"], "weight_pct": round(v["value_rs"] / max(book_nav, 1.0) * 100, 1)}
        for v in sorted(by_sym.values(), key=lambda x: -x["value_rs"])
    ]
    sectors = {k: round(v / max(book_nav, 1.0) * 100, 1) for k, v in sorted(by_ind.items(), key=lambda kv: -kv[1])}
    return {"nav_rs": round(book_nav, 0), "positions": len(holdings), "holdings": holdings, "sector_weights_pct": sectors}


def review_buy(
    memo: InvestmentMemo,
    *,
    proposed_qty: int,
    proposed_pct: float,
    open_lots: list[dict],
    book_nav: float,
    llm_cfg: dict,
    use_llm: bool = True,
) -> ReviewVerdict:
    """Run bounded LLM review on a proposed BUY/ADD. Degrades safely to DELAY on LLM/verification failure."""
    if not use_llm:
        return ReviewVerdict(
            verdict="APPROVE",
            reason="deterministic mode (LLM review disabled)",
            evidence_ids=[],
            llm_used=False,
        )

    model = llm_cfg.get("deep_model") or llm_cfg.get("quick_model")
    if not model:
        return ReviewVerdict(
            verdict="DELAY",
            reason="LLM unavailable (no deep_model configured); delaying buy",
            evidence_ids=[],
            llm_used=False,
            warnings=["reviewer: no model configured"],
        )

    judge = (memo.debate or {}).get("judge") if isinstance(memo.debate, dict) else {}
    ev_index = memo.evidence_index or {}
    allowed_ids = set(ev_index.keys()) | {"BOOK", "JUDGE", "MEMO"}

    payload = {
        "candidate": {
            "symbol": memo.symbol,
            "name": memo.name,
            "industry": memo.industry,
            "price": memo.price,
            "proposed_qty": proposed_qty,
            "proposed_pct_of_nav": round(proposed_pct, 1),
            "confidence": memo.confidence,
            "human_review": memo.human_review,
            "risk_flags": [g.name for g in memo.gates if not g.passed and g.effect == "flag"],
            "thesis": memo.thesis[:5],
            "bear_case": memo.bear_case[:5],
            "debate_judge": judge or None,
        },
        "current_book": _book_summary(open_lots, book_nav),
        "evidence": {k: (v.get("text") or "")[:900] for k, v in list(ev_index.items())[:16]},
        "allowed_evidence_ids": sorted(allowed_ids)[:40],
    }
    user_text = json.dumps(payload, ensure_ascii=False, default=str)
    temp = float(llm_cfg.get("temperature", 0.2))
    timeout = float(llm_cfg.get("timeout_s", 120))

    try:
        raw = complete_json(model, REVIEWER_SYSTEM, user_text, _ReviewerLLMOut, temperature=temp, timeout=timeout)
    except LLMUnavailable as e:
        return ReviewVerdict(
            verdict="DELAY",
            reason=f"LLM unavailable ({str(e)[:120]}); delaying buy",
            evidence_ids=[],
            llm_used=False,
            warnings=[f"reviewer unavailable: {e}"],
        )

    valid_ids = [i for i in raw.evidence_ids if i in allowed_ids]
    warnings: list[str] = []
    if raw.verdict != "APPROVE" and not valid_ids:
        warnings.append(f"reviewer {raw.verdict} lacked valid evidence_ids; downgraded to DELAY")
        return ReviewVerdict(
            verdict="DELAY",
            reason=f"ungrounded {raw.verdict} downgraded to DELAY: {raw.reason[:140]}",
            evidence_ids=[],
            llm_used=True,
            warnings=warnings,
        )

    # Verify numbers and directional claims against brief + evidence chunks.
    ev_texts = [user_text] + [str((ev_index.get(i) or {}).get("text") or "") for i in valid_ids]
    bad_nums = unverified_numbers([raw.reason], ev_texts)
    wrong = contradictions([raw.reason], check_facts(memo.facts)) if memo.facts else []
    if bad_nums or wrong:
        detail = "; ".join(filter(None, [
            f"unverified numbers {bad_nums[:4]}" if bad_nums else "",
            f"contradicted facts {wrong[:2]}" if wrong else "",
        ]))
        warnings.append(f"reviewer verification failed ({detail}); downgraded to DELAY")
        return ReviewVerdict(
            verdict="DELAY",
            reason=f"verification failed ({detail}); delaying buy",
            evidence_ids=valid_ids,
            llm_used=True,
            warnings=warnings,
        )

    return ReviewVerdict(
        verdict=raw.verdict,
        reason=raw.reason.strip(),
        evidence_ids=valid_ids,
        llm_used=True,
        warnings=warnings,
    )
