# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""The four agents. Each interprets deterministic Facts with an LLM, with a template fallback."""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from niveshak.agents.claims import check_facts, contradictions
from niveshak.agents.llm import LLMBudgetExceeded, LLMUnavailable, complete_json
from niveshak.models import AnalystReport, Facts, NewsItem, Stance
from niveshak.research.evidence import GLOSSARY

PROMPTS = Path(__file__).parent / "prompts"


@cache
def prompt(name: str) -> str:
    return (PROMPTS / "common.md").read_text() + "\n\n" + (PROMPTS / f"{name}.md").read_text()


class AnalystOut(BaseModel):
    stance: Stance
    summary: str = Field(description="2-4 sentence assessment")
    key_points: list[str] = Field(description="3-6 bullets citing fact-sheet numbers")
    risks: list[str] = Field(default_factory=list, description="1-4 key risks")
    score_adjustment: float = Field(0.0, ge=-5, le=5)
    adjustment_reason: str = ""


class HeadlineImpact(BaseModel):
    index: int
    impact: int = Field(ge=-2, le=2)


class MacroOut(AnalystOut):
    headline_impacts: list[HeadlineImpact] = Field(default_factory=list)


class RiskOut(BaseModel):
    thesis: list[str]
    bull_case: list[str]
    bear_case: list[str]
    monitoring_triggers: list[str]
    conflicts: str = ""


def _default(o: Any):
    if isinstance(o, (date, datetime)):
        return o.isoformat()
    if isinstance(o, BaseModel):
        return o.model_dump(mode="json")
    return str(o)


def fact_sheet(facts: Facts, **extra) -> str:
    payload = {
        "dimension": facts.dimension,
        "deterministic_score": facts.score,
        "score_breakdown": facts.score_breakdown,
        "metrics": facts.metrics,
        "signals": facts.signals,
        "red_flags": facts.red_flags,
        "data_gaps": facts.data_gaps,
        **extra,
    }
    return json.dumps(payload, default=_default, indent=1)


# ---------------- citation guard ----------------
# Normalise "-Rs 2,250" / "-₹2,250" / "-INR 2,250" -> "-2,250" so negative currency figures keep their sign.
_NEG_CURR = re.compile(r"-\s*(?:Rs\.?|INR|₹)\s*(\d)", re.I)
# Match integers/decimals with optional internal comma grouping (never capturing a trailing sentence comma).
_NUM_WITH_UNIT = re.compile(r"(?<!\w)(?<!\d\.)(-?\d+(?:,\d+)*(?:\.\d+)?)(\s*(?:%|pp\b|x\b))?", re.I)
_NUM = re.compile(r"(?<!\w)(?<!\d\.)-?\d+(?:,\d+)*(?:\.\d+)?")
# Labels that contain digits but are not claims: score scales, index names, indicator names, horizons, stages.
_LABELS = re.compile(
    r"/\s?100\b|nifty\s?(?:50|100|200|500)\b"
    r"|\b\d+\s*[-–]\s*\d+\s*(?:dma|day|week|month|quarter|year)s?\b"
    r"|\b\d+[- ](?:dma|day|week|month|quarter|year)s?\b|\b\d+[dwmy]\b"
    r"|\b12\s*[-–]\s*1\b"
    r"|\bstage\s?[1-4](?:\s*(?:->|→|to|-)\s*[1-4])?\b"
    r"|\b\d+(?:st|nd|rd|th)\b"
    r"|\bq[1-4]\b|\bfy\s?\d{2,4}\b|\brsi\s?\(?14\)?",
    re.I,
)


def _numbers(obj: Any, out: set[float]) -> None:
    if isinstance(obj, BaseModel):
        obj = obj.model_dump(mode="json")
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, str):
        norm = _NEG_CURR.sub(r"-\1", obj)
        for m in _NUM.findall(norm):
            try:
                out.add(float(m.replace(",", "")))
            except ValueError:
                pass
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers(v, out)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            _numbers(v, out)


def unverified_numbers(texts: list[str], *sources: Any) -> list[str]:
    """Numbers in LLM text that do not match any number in the sources (within rounding).

    Only bare small integers (<= 12 without decimal or %/pp/x unit) and calendar years (1990-2035) are exempted,
    so fabricated ratios/rates like ROE 23.9%, P/E 8.4, OCF/PAT 1.85, GNPA 0.4%, or repo 4.25% are caught."""
    known: set[float] = set()
    for s in sources:
        _numbers(s.model_dump(mode="json") if isinstance(s, BaseModel) else s, known)
    bad = []
    for t in texts:
        cleaned = _LABELS.sub(" ", _NEG_CURR.sub(r"-\1", t))
        for m in _NUM_WITH_UNIT.finditer(cleaned):
            raw, unit = m.group(1), m.group(2)
            try:
                v = float(raw.replace(",", ""))
            except ValueError:
                continue
            if 1990 <= v <= 2035 and "." not in raw and not unit:
                continue
            if "." not in raw and not unit and abs(v) <= 12:
                continue
            # Match signed value, or unsigned magnitude of a negative source figure (e.g. "lagged by 8.1 pp" for -8.1).
            if not any(
                abs(v - k) <= max(0.051, abs(k) * 0.006)
                or (k < 0 and v > 0 and abs(v - abs(k)) <= max(0.051, abs(k) * 0.006))
                for k in known
            ):
                bad.append(raw)
    return sorted(set(bad))


# ---------------- self-verification ----------------
def _issues(texts: list[str], tech: dict | None, *sources: Any) -> tuple[list[str], list[str]]:
    return unverified_numbers(texts, *sources), (contradictions(texts, tech) if tech else [])


def verified_completion(model, system, user, schema, llm_cfg, texts_of, tech, *sources):
    """LLM call + one self-repair round if the answer has unverified numbers or contradicts the facts.
    Returns (output, residual_warnings)."""
    out = complete_json(model, system, user, schema, llm_cfg.get("temperature", 0.2), llm_cfg.get("timeout_s", 120))
    bad, wrong = _issues(texts_of(out), tech, *sources)
    if bad or wrong:
        feedback = "\n".join(
            ["Your previous answer had problems. Rewrite it so every statement agrees with the fact sheet."]
            + [f"- figure not in the fact sheet: {b}" for b in bad]
            + [f"- contradicts the facts: {w}" for w in wrong])
        try:
            retry = complete_json(model, system, f"{user}\n\n{feedback}", schema, llm_cfg.get("temperature", 0.2),
                                  llm_cfg.get("timeout_s", 120))
            bad2, wrong2 = _issues(texts_of(retry), tech, *sources)
            if len(bad2) + len(wrong2) < len(bad) + len(wrong):
                out, bad, wrong = retry, bad2, wrong2
        except LLMBudgetExceeded:
            raise
        except LLMUnavailable:
            pass
    warnings = []
    if bad:
        warnings.append(f"unverified figures in LLM text: {', '.join(bad[:8])}")
    if wrong:
        warnings.append("contradicted claims after self-repair: " + " | ".join(wrong[:3]))
    return out, warnings


# ---------------- analysts ----------------
def template_report(agent: str, facts: Facts, note: str = "") -> AnalystReport:
    stance = Stance.BULLISH if facts.score >= 65 else Stance.BEARISH if facts.score < 45 else Stance.NEUTRAL
    summary = f"Deterministic {agent} score {facts.score}/100. " + (facts.signals[0] if facts.signals else "")
    return AnalystReport(
        agent=agent, stance=stance, summary=summary, key_points=facts.signals[:6], risks=facts.red_flags[:4],
        llm_used=False, warnings=[note] if note else [],
    )


def run_analyst(agent: str, facts: Facts, model: str | None, use_llm: bool, llm_cfg: dict,
                headlines: list[NewsItem] | None = None, context: dict | None = None,
                tech: dict | None = None) -> tuple[AnalystReport, list[int]]:
    """Returns (report, headline impacts aligned to ``headlines``)."""
    impacts: list[int] = []
    if not use_llm:
        return template_report(agent, facts), impacts
    extra: dict[str, Any] = dict(context or {})
    meanings = {k: v for k, v in GLOSSARY.items() if k in facts.metrics}  # prompt only, not a number source
    schema: type[AnalystOut] = AnalystOut
    if agent == "macro_news":
        schema = MacroOut
        extra["headlines"] = [{"index": i, "title": h.title, "source": h.source, "published": h.published}
                              for i, h in enumerate(headlines or [])]
    try:
        out, warnings = verified_completion(
            model, prompt(agent), fact_sheet(facts, **extra, **({"metric_meanings": meanings} if meanings else {})),
            schema, llm_cfg,
            lambda o: [o.summary, *o.key_points, *o.risks], tech, facts, extra, {"technical": tech or {}})
    except LLMBudgetExceeded:
        raise
    except LLMUnavailable as e:
        return template_report(agent, facts, f"LLM unavailable, template used: {e}"), impacts
    if isinstance(out, MacroOut) and headlines:
        impacts = [0] * len(headlines)
        for hi in out.headline_impacts:
            if 0 <= hi.index < len(headlines):
                impacts[hi.index] = hi.impact
    report = AnalystReport(
        agent=agent, stance=out.stance, summary=out.summary, key_points=out.key_points, risks=out.risks,
        score_adjustment=out.score_adjustment, adjustment_reason=out.adjustment_reason, llm_used=True,
        warnings=warnings,
    )
    return report, impacts


def template_narrative(plan, facts: dict[str, Facts]) -> RiskOut:
    f, t, m = facts["fundamental"], facts["technical"], facts["macro_news"]
    mp = t.metrics.get("momentum_pct_rank")
    in_uni = t.metrics.get("in_momentum_universe", True)
    uni_phrase = (
        "in the Nifty 200"
        if in_uni
        else "against the Nifty 200 reference distribution (non-Nifty-200 stock)"
    )
    thesis = [f"{plan.rating.value}: 12-1 month momentum percentile {mp if mp is not None else 'n/a'} {uni_phrase} "
              f"(BUY needs the top 20% with positive relative strength and no governance veto)."]
    thesis.append(f"Context score {plan.composite}/100 (fundamental {plan.components['fundamental']}, "
                  f"technical {plan.components['technical']}, macro/news {plan.components['macro_news']}).")
    flags = [g.name for g in plan.gates if not g.passed and g.effect == "flag"]
    if flags:
        thesis.append(f"Risk flags (position halved): {', '.join(flags)}.")
    thesis += [s for s in (f.signals[:2] + t.signals[:1] + m.signals[:1])]
    thesis += [f"Rating constraint: {r}" for r in plan.rating_reasons[:2]]
    bull = [s for s in f.signals + t.signals + m.signals if any(k in s for k in ("outperform", "ROE", "Stage 2", "tailwind"))][:4]
    bear = (f.red_flags + t.red_flags + m.red_flags)[:4] or [s for s in m.signals if "headwind" in s][:2] or [
        "No major red flags in the deterministic checks; the main risk is a market-wide drawdown."]
    triggers = []
    if plan.stop:
        triggers.append(f"Weekly close below {plan.stop:.2f} invalidates the thesis ({plan.stop_rule}).")
    if plan.target_zone:
        triggers.append(f"Approach to {plan.target_zone[0]:.2f}: review valuation and trail the stop.")
    triggers.append("Next quarterly result: profit YoY turning negative would downgrade the view.")
    triggers.append("Any increase in promoter pledge or adverse auditor/regulatory filing.")
    return RiskOut(thesis=thesis[:5], bull_case=bull or ["Fundamental quality metrics are supportive."],
                   bear_case=bear, monitoring_triggers=triggers, conflicts="")


def run_risk_manager(plan, facts: dict[str, Facts], reports: dict[str, AnalystReport], model: str | None,
                     use_llm: bool, llm_cfg: dict, plan_payload: dict) -> tuple[RiskOut, list[str], bool]:
    """Returns (narrative, warnings, llm_used)."""
    if not use_llm:
        return template_narrative(plan, facts), [], False
    user = json.dumps(
        {"decision": plan_payload,
         "analyst_reports": {k: r.model_dump(mode="json") for k, r in reports.items()},
         "facts": {k: {"score": f.score, "metrics": f.metrics, "red_flags": f.red_flags, "data_gaps": f.data_gaps}
                   for k, f in facts.items()},
         "metric_meanings": {k: v for k, v in GLOSSARY.items() if any(k in f.metrics for f in facts.values())}},
        default=_default, indent=1)
    tech = check_facts(facts)
    try:
        out, warnings = verified_completion(
            model, prompt("risk_manager"), user, RiskOut, llm_cfg,
            lambda o: [*o.thesis, *o.bull_case, *o.bear_case, *o.monitoring_triggers], tech, plan_payload, facts, reports)
    except LLMBudgetExceeded:
        raise
    except LLMUnavailable as e:
        return template_narrative(plan, facts), [f"risk manager LLM unavailable, template used: {e}"], False
    return out, [w.replace("LLM text", "memo narrative") for w in warnings], True
