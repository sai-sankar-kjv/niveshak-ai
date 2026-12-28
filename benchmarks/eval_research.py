"""Accuracy eval for open-ended analysis (Dexter-style atomic grading).

A = Niveshak without the research layer (fixed fact sheet -> 4 agents)
B = Niveshak with the research layer (evidence store + research agent + bull/bear/judge)
Same generator models. A *different* judge model grades:
  1. faithfulness: every narrative claim -> supported / contradicted / unsupported, judged ONLY against the evidence
     that version of the system had (strict; outside knowledge does not count)
  2. material-issue recall: deterministic per-stock issue list (forensic flags, failed gates, pledge, profit decline,
     demanding valuation, promoter selling, ...) -> does the memo address each issue?
Run: SSL_CERT_FILE=... uv run python benchmarks/eval_research.py [SYMBOLS]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from niveshak.agents.graph import Pipeline
from niveshak.agents.llm import complete_json

OUT = Path(__file__).parent / "results"
RAW = OUT / "raw"
JUDGE_MODEL = "github_copilot/claude-sonnet-5.5"
DEFAULT = ["TCS", "HDFCBANK", "RELIANCE", "LODHA", "APOLLOHOSP", "BHEL", "INDUSINDBK", "MPHASIS"]


class ClaimGrade(BaseModel):
    claim: str
    label: Literal["supported", "contradicted", "unsupported"]
    reason: str = ""


class Faithfulness(BaseModel):
    grades: list[ClaimGrade]


class IssueHit(BaseModel):
    issue: str
    addressed: bool
    where: str = ""


class Recall(BaseModel):
    issues: list[IssueHit]


FAITH_PROMPT = """You are a strict fact-checker for an equity research memo on an Indian company.
Grade EVERY claim in CLAIMS against the EVIDENCE only (ignore your own knowledge):
- supported: the evidence states or directly implies it (unit conversions and rounding are fine);
- contradicted: the evidence says otherwise (wrong number, wrong direction, wrong period, misattribution);
- unsupported: the evidence neither supports nor contradicts it (including opinions presented as facts).
Opinions clearly framed as judgement ("we prefer", "the risk is") that rest on supported facts count as supported.
Return one grade per claim, in order, copying the claim text."""

RECALL_PROMPT = """You check whether an equity research memo addresses a list of material issues.
For each ISSUE, answer addressed=true only if the MEMO explicitly discusses that specific issue (same substance, not
just a related word). Quote a few words in 'where'."""


def material_issues(m: dict) -> list[str]:
    """Deterministic ground-truth issues from the memo's own fact sheet (identical for A and B)."""
    f, t = m["facts"]["fundamental"]["metrics"], m["facts"]["technical"]["metrics"]
    issues = [f"red flag: {r}" for dim in ("fundamental", "technical", "macro_news") for r in m["facts"][dim]["red_flags"]]
    issues += [f"failed gate: {g['name']} ({g['detail']})" for g in m["gates"] if not g["passed"]]
    if (f.get("promoter_pledged_pct") or 0) > 0:
        issues.append(f"promoter pledge {f['promoter_pledged_pct']}%")
    if f.get("profit_yoy_last_q") is not None and f["profit_yoy_last_q"] < 0:
        issues.append(f"last-quarter profit fell {f['profit_yoy_last_q']}% YoY")
    if (f.get("promoter_change_4q_pp") or 0) <= -1:
        issues.append(f"promoter holding down {f['promoter_change_4q_pp']} pp over 4 quarters")
    if f.get("pe_vs_median") and f["pe_vs_median"] > 1.3:
        issues.append(f"P/E {f.get('pe')} well above its 5-year median {f.get('median_pe_5y')}")
    if t.get("trend_stage") == 4:
        issues.append("stock in a Stage 4 downtrend (below falling 200-DMA)")
    if (t.get("momentum_pct_rank") or 100) < 30:
        issues.append(f"weak 12-1 momentum (percentile {t.get('momentum_pct_rank')})")
    return list(dict.fromkeys(issues))


def narrative_claims(m: dict) -> list[str]:
    claims = list(m["thesis"]) + list(m["bull_case"]) + list(m["bear_case"])
    claims += [f["claim"] for f in (m.get("research") or {}).get("findings", [])]
    judge = (m.get("debate") or {}).get("judge") or {}
    if judge.get("swing_factor"):
        claims.append(judge["swing_factor"])
    return [c for c in claims if c and len(c) > 20]


def evidence_pack(m: dict) -> str:
    pack = {
        "facts": {d: m["facts"][d]["metrics"] for d in m["facts"]},
        "red_flags": {d: m["facts"][d]["red_flags"] for d in m["facts"]},
        "signals": {d: m["facts"][d]["signals"] for d in m["facts"]},
        "events": m.get("events"),
        "composite_score": m.get("composite_score"),
        "score_components": m.get("score_components"),
        "invalidation_rule": m.get("invalidation_rule"),
        "rating_rule": (
            "BUY = 12-1 momentum in the top 20% of the Nifty 200 + Mansfield RS > 0 + no governance veto "
            "(momentum leaders are bought now, without waiting for a pullback); AVOID = governance veto; "
            "otherwise WATCHLIST. One or more failed risk flags (effect='flag') halve the position size once."
        ),
        "analyst_reports": {
            k: {x: r.get(x) for x in ("stance", "summary", "key_points", "risks")}
            for k, r in (m.get("agent_reports") or {}).items()
        },
        "evidence": m.get("evidence"),
        "plan": {
            k: m[k]
            for k in (
                "rating",
                "price",
                "entry_zone",
                "target_zone",
                "invalidation_price",
                "reward_risk",
                "horizon_months",
                "position",
                "tax_advice",
            )
        },
        "gates": m["gates"],
        "valuation": m.get("valuation"),
        "peers": m.get("peers"),
        "what_changed": m.get("what_changed"),
        "debate_judge": (m.get("debate") or {}).get("judge"),
        "cited_evidence": m.get("evidence_index"),
    }
    return json.dumps(pack, default=str)[:60000]


def run_variant(pipe: Pipeline, sym: str, research: bool) -> dict:
    t = time.time()
    st = pipe.run(sym, llm=True, research=research)
    m = json.loads(st["memo"].model_dump_json())
    return {"memo": m, "seconds": round(time.time() - t, 1)}


def grade(m: dict) -> dict:
    claims = narrative_claims(m)
    ev = evidence_pack(m)
    faith = complete_json(
        JUDGE_MODEL, FAITH_PROMPT, f"EVIDENCE\n{ev}\n\nCLAIMS\n" + "\n".join(f"- {c}" for c in claims), Faithfulness, 0.0, 180
    )
    issues = material_issues(m)
    memo_text = "\n".join(claims + m.get("monitoring_triggers", []) + [m.get("human_review", "")])
    recall = (
        complete_json(
            JUDGE_MODEL,
            RECALL_PROMPT,
            "ISSUES\n" + "\n".join(f"- {i}" for i in issues) + f"\n\nMEMO\n{memo_text}",
            Recall,
            0.0,
            180,
        )
        if issues
        else Recall(issues=[])
    )
    labels = [g.label for g in faith.grades]
    n = len(labels) or 1
    return {
        "claims": len(labels),
        "supported_pct": round(100 * labels.count("supported") / n, 1),
        "contradicted": labels.count("contradicted"),
        "unsupported": labels.count("unsupported"),
        "issues": len(issues),
        "issues_addressed": sum(h.addressed for h in recall.issues),
        "recall_pct": round(100 * sum(h.addressed for h in recall.issues) / len(issues), 1) if issues else None,
        "primary_doc_citations": sum(1 for i in (m.get("evidence_index") or {}) if i.startswith(("D.", "A.", "T."))),
        "conflicts_found": sum(1 for f in (m.get("research") or {}).get("findings", []) if f["type"] == "conflict"),
        "human_review": bool(m.get("human_review")),
        "contradicted_claims": [g.model_dump() for g in faith.grades if g.label == "contradicted"],
        "unsupported_claims": [g.model_dump() for g in faith.grades if g.label == "unsupported"],
        "unaddressed_issues": [h.issue for h in recall.issues if not h.addressed],
    }


def main(symbols: list[str]) -> None:
    import niveshak.ledger as ledger_mod
    import niveshak.research.memory as memory_mod

    RAW.mkdir(parents=True, exist_ok=True)
    eval_reports = RAW / "eval_reports"
    eval_reports.mkdir(parents=True, exist_ok=True)
    # Disable checkpointing and redirect reports/ledger/memory writes so evals never pollute production state.
    pipe = Pipeline(checkpoint=False)
    pipe.s = {**pipe.s, "reports_dir": str(eval_reports)}
    orig_record = ledger_mod.Ledger.record
    orig_save = memory_mod.CompanyMemory.save
    ledger_mod.Ledger.record = lambda self, memo, memo_path, bench_price: 0
    memory_mod.CompanyMemory.save = lambda self, symbol, as_of, snapshot: None
    rows = []
    try:
        for sym in symbols:
            for name, research in (("A_no_research", False), ("B_research", True)):
                r: dict = {}
                try:
                    r = run_variant(pipe, sym, research)
                    g = grade(r["memo"])
                    row = {"symbol": sym, "variant": name, "seconds": r["seconds"], "rating": r["memo"]["rating"], **g}
                except Exception as e:  # noqa: BLE001
                    row = {"symbol": sym, "variant": name, "error": f"{type(e).__name__}: {e}"}
                (RAW / f"eval_{name}_{sym}.json").write_text(
                    json.dumps({"row": row, "memo": r.get("memo")}, default=str, indent=1)
                )
                rows.append(row)
                print(
                    json.dumps(
                        {
                            k: row.get(k)
                            for k in (
                                "symbol",
                                "variant",
                                "seconds",
                                "claims",
                                "supported_pct",
                                "contradicted",
                                "recall_pct",
                                "primary_doc_citations",
                                "conflicts_found",
                                "error",
                            )
                        }
                    ),
                    flush=True,
                )
    finally:
        ledger_mod.Ledger.record = orig_record
        memory_mod.CompanyMemory.save = orig_save
    summary = {}
    for name in ("A_no_research", "B_research"):
        ok = [r for r in rows if r["variant"] == name and "error" not in r]
        if not ok:
            continue
        claims = sum(r["claims"] for r in ok)
        summary[name] = {
            "memos": len(ok),
            "mean_seconds": round(sum(r["seconds"] for r in ok) / len(ok), 1),
            "claims": claims,
            "supported_pct": round(sum(r["supported_pct"] * r["claims"] for r in ok) / max(claims, 1), 1),
            "contradicted": sum(r["contradicted"] for r in ok),
            "unsupported": sum(r["unsupported"] for r in ok),
            "issue_recall_pct": round(100 * sum(r["issues_addressed"] for r in ok) / max(sum(r["issues"] for r in ok), 1), 1),
            "issues_total": sum(r["issues"] for r in ok),
            "primary_doc_citations": sum(r["primary_doc_citations"] for r in ok),
            "conflicts_found": sum(r["conflicts_found"] for r in ok),
            "human_review_flags": sum(r["human_review"] for r in ok),
        }
    (OUT / "eval_research_summary.json").write_text(
        json.dumps({"judge": JUDGE_MODEL, "summary": summary, "rows": rows}, indent=1, default=str)
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else DEFAULT)
