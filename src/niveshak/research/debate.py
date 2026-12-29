# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Bull / bear / judge debate (FinRobot pattern). Arguments must cite evidence IDs; invalid ones are dropped.
The judge names the swing factor and what would change its mind; it cannot change the rating (rules decide that),
but it can raise a human-review flag, which lowers memo confidence."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from pydantic import BaseModel, Field

from niveshak.agents.analysts import unverified_numbers
from niveshak.agents.claims import contradictions
from niveshak.agents.llm import LLMBudgetExceeded, LLMUnavailable, complete_json
from niveshak.research.evidence import EvidenceStore

SIDE = """You are the {side} analyst in an investment debate on an Indian listed company (positional investing).
Make the strongest HONEST {side} case using only the evidence provided. Rules:
- 2-5 arguments. Each must cite 1-4 evidence IDs from the evidence list; never invent an argument the evidence does not support.
- Numbers only if they appear in the cited evidence. Cite the EXACT evidence ID that contains the number you quote (do not cite P.ROCE when quoting F.fundamental.roce_pct).
- Valuation arguments must name their load-bearing assumption (e.g. growth implied by the reverse DCF, cost of equity).
- Check stock_vs_sector relative returns (whether stock strength is stock-specific or merely trailing a stronger sector), BOTH operating and free cash flow (FCF/PAT, FCF yield), working-capital swings (receivables AND payables), whether a net-debt drop reflects actual debt repayment vs restructuring/reclassification, and any peer KPIs where the company trails the peer median.
- Write for an external investor: never refer to "the brief", "the fact sheet", "the input", or "the prompt". Name the actual source instead.
- If the evidence for your side is weak, say so in fewer, narrower arguments rather than overstating.
- Respect what each metric means (see metric meanings in the brief); e.g. a low P/E percentile means cheap vs its own history.
- PDF passages (A.*.p*, D.*) lose table layout: do not tie a figure to a period unless the label is right next to it."""

JUDGE = """You are the judge of a bull vs bear debate on an Indian listed company (positional investing).
You do not set the rating (deterministic rules do). Your job:
- Decide which side's evidence is stronger or whether it is balanced; HOLD-style "balanced" only if genuinely even.
- Name the single swing factor: the one uncertainty that most determines whether the bull or bear is right.
- List 2-4 concrete, checkable things that would change your mind.
- List the key disagreements (where bull and bear read the same evidence differently).
- thesis_robustness: strong / moderate / weak.
- human_review=true only for unresolved issues the rules cannot judge (genuine governance doubts, unexplained accounting conflicts, major management-vs-numbers conflicts, or data that looks wrong), with a one-sentence reason. Do NOT set human_review=true solely because of an NSE Regulation 33 "Reply to Clarification - Financial results" title when the enclosed financial/cash-flow statement passages (A.*.p*) are present and readable (such clarifications are often routine omitted-schedule filings).
Cite evidence IDs in brackets where useful. Do not invent numbers. Write for an external investor (never say "the brief" or "the fact sheet")."""


class Argument(BaseModel):
    point: str
    evidence_ids: list[str]
    assumption: str = ""


class SideOut(BaseModel):
    arguments: list[Argument] = Field(default_factory=list)


class JudgeOut(BaseModel):
    stronger_side: Literal["bull", "bear", "balanced"]
    thesis_robustness: Literal["strong", "moderate", "weak"]
    swing_factor: str
    what_would_change_mind: list[str]
    key_disagreements: list[str] = Field(default_factory=list)
    human_review: bool = False
    human_review_reason: str = ""


class DebateResult(BaseModel):
    bull: list[Argument] = Field(default_factory=list)
    bear: list[Argument] = Field(default_factory=list)
    judge: JudgeOut | None = None
    dropped: list[dict] = Field(default_factory=list)
    llm_used: bool = False
    warnings: list[str] = Field(default_factory=list)


def _valid(
    args: list[Argument], store: EvidenceStore, allowed: set[str], tech: dict | None = None
) -> tuple[list[Argument], list[dict]]:
    ok, bad = [], []
    for a in args:
        ids = [i for i in a.evidence_ids if i in allowed and store.has(i)]
        nums = unverified_numbers([a.point], [store.get(i).text for i in ids]) if ids else []
        wrong = contradictions([a.point], tech) if tech else []
        if not ids or nums or wrong:
            reason = ("no valid evidence IDs" if not ids else f"numbers not in evidence: {nums}" if nums
                      else "contradicts facts: " + "; ".join(wrong))
            bad.append({"point": a.point, "reason": reason})
        else:
            ok.append(a.model_copy(update={"evidence_ids": ids}))
    return ok, bad


def _judge_issues(j: JudgeOut, evidence_texts: list[str], tech: dict | None) -> tuple[list[str], list[str]]:
    texts = [j.swing_factor, *j.key_disagreements, j.human_review_reason]
    nums = unverified_numbers(texts, evidence_texts)
    # Check swing_factor and key_disagreements (what_would_change_mind items are conditional future triggers).
    wrong = contradictions([j.swing_factor, *j.key_disagreements], tech) if tech else []
    return nums, wrong


def run_debate(
    store: EvidenceStore, evidence_ids: list[str], brief: str, quick: str, deep: str, llm_cfg: dict,
    tech: dict | None = None,
) -> DebateResult:
    res = DebateResult()
    allowed = set(evidence_ids)
    # Pass full evidence chunks (1600 chars) so Bull, Bear and Judge read complete concall/filing passages.
    ev_items = [store.get(i) for i in evidence_ids if store.has(i)]
    ev_text = "\n".join(e.render(1600) for e in ev_items)
    ev_texts = [e.text for e in ev_items] + [brief]
    user = f"{brief}\n\nEVIDENCE (cite these IDs):\n{ev_text}"
    t, to = llm_cfg.get("temperature", 0.2), llm_cfg.get("timeout_s", 120)
    try:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_bull = ex.submit(complete_json, quick, SIDE.format(side="bull"), user, SideOut, t, to)
            f_bear = ex.submit(complete_json, quick, SIDE.format(side="bear"), user, SideOut, t, to)
            bull, bear = f_bull.result(), f_bear.result()
        res.bull, bad_b = _valid(bull.arguments, store, allowed, tech)
        res.bear, bad_r = _valid(bear.arguments, store, allowed, tech)
        res.dropped = [{"side": "bull", **b} for b in bad_b] + [{"side": "bear", **b} for b in bad_r]
        judge_in = json.dumps(
            {"bull": [a.model_dump() for a in res.bull], "bear": [a.model_dump() for a in res.bear]}, indent=1
        )
        judge_prompt = f"{user}\n\nDEBATE\n{judge_in}"
        judge = complete_json(deep, JUDGE, judge_prompt, JudgeOut, t, to)
        j_bad, j_wrong = _judge_issues(judge, ev_texts, tech)
        if j_bad or j_wrong:
            feedback = "\n".join(
                ["Your previous judgement had verification problems. Rewrite it strictly grounded in the evidence:"]
                + [f"- figure not in evidence: {x}" for x in j_bad]
                + [f"- contradicts facts: {w}" for w in j_wrong]
            )
            try:
                retry = complete_json(deep, JUDGE, f"{judge_prompt}\n\n{feedback}", JudgeOut, t, to)
                jb2, jw2 = _judge_issues(retry, ev_texts, tech)
                if len(jb2) + len(jw2) < len(j_bad) + len(j_wrong):
                    judge, j_bad, j_wrong = retry, jb2, jw2
            except LLMBudgetExceeded:
                raise
            except LLMUnavailable:
                pass
        if j_bad:
            res.warnings.append(f"unverified figures in judge verdict: {', '.join(j_bad[:6])}")
        if j_wrong:
            res.warnings.append("contradicted claims in judge verdict: " + " | ".join(j_wrong[:2]))
        res.judge = judge
        res.llm_used = True
    except LLMBudgetExceeded:
        raise
    except LLMUnavailable as e:
        res.warnings.append(f"debate unavailable: {e}")
    if res.dropped:
        res.warnings.append(f"{len(res.dropped)} debate argument(s) dropped for invalid evidence")
    return res
