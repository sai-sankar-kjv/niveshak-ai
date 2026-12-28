"""Score head-to-head LLM runs in results/raw -> results/llm_summary.json (uv run python benchmarks/score_llm.py)."""

import json
import re
from collections import defaultdict
from pathlib import Path

from niveshak.agents.analysts import _LABELS, _NUM, _numbers, unverified_numbers

SCALES = (1, 1e3, 1e5, 1e7, 1e9, 1e12, 0.01)  # units, thousand, lakh, crore, billion, trillion, ratio->percent


def unverified_scaled(texts: list[str], *sources) -> list[str]:
    """Like unverified_numbers, but a figure also counts as sourced if it equals a source value re-expressed in
    thousand / lakh / crore / billion / trillion units or as a percentage (fair to both systems)."""
    known: set[float] = set()
    for src in sources:
        _numbers(src, known)
    known = {k / sc for k in known for sc in SCALES if k}
    bad = []
    for t in texts:
        for raw in _NUM.findall(_LABELS.sub(" ", t)):
            try:
                v = float(raw.replace(",", "").rstrip(","))
            except ValueError:
                continue
            if abs(v) <= 24 or 1990 <= v <= 2035:
                continue
            if not any(abs(v - k) <= max(0.051, abs(k) * 0.006) for k in known):
                bad.append(raw.rstrip(","))
    return sorted(set(bad))

RAW = Path(__file__).parent / "results" / "raw"
TA_RATING = re.compile(r"\b(BUY|OVERWEIGHT|HOLD|UNDERWEIGHT|SELL)\b")
# Map both systems onto a common 3-way view for agreement analysis.
COMPLETENESS = ("has_target", "has_horizon", "has_stop", "has_entry", "has_sizing", "mentions_indian_tax")
COARSE = {"BUY": "positive", "OVERWEIGHT": "positive", "ACCUMULATE ON DIPS": "positive", "HOLD": "neutral",
          "WATCHLIST": "neutral", "UNDERWEIGHT": "negative", "SELL": "negative", "AVOID": "negative"}


def usage(prefix: str, start: float, end: float) -> dict:
    calls = tok_in = tok_out = fails = 0
    f = RAW / "llm_usage.jsonl"
    for line in f.read_text().splitlines() if f.exists() else []:
        r = json.loads(line)
        if str(r.get("alias", "")).startswith(prefix) and start <= r["ts"] <= end + 5:
            calls += 1
            fails += not r["ok"]
            tok_in += r.get("prompt_tokens") or 0
            tok_out += r.get("completion_tokens") or 0
    return {"llm_calls": calls, "failed_calls": fails, "prompt_tokens": tok_in, "completion_tokens": tok_out}


def field(text: str, label: str) -> str | None:
    m = re.search(rf"\*\*{label}\*\*:\s*(.+)", text)
    v = m.group(1).strip() if m else None
    return None if not v or v.lower().startswith("not provided") else v


def score_ta(r: dict) -> dict:
    final, trader = r.get("final", ""), r.get("trader", "")
    text = final + "\n" + trader
    m = TA_RATING.search(str(r.get("decision", "")).upper()) or TA_RATING.search(final.upper())
    tools = [c["output"] for c in r.get("tool_calls", [])]
    low = text.lower()
    return {
        "rating": m.group(1) if m else None,
        "has_target": bool(field(final, "Price Target")),
        "has_horizon": bool(field(final, "Time Horizon")),
        "has_stop": bool(field(trader, "Stop Loss")),
        "has_entry": bool(field(trader, "Entry Price")),
        "has_sizing": bool(field(trader, "Position Sizing")),
        "mentions_indian_tax": any(k in low for k in ("stcg", "ltcg", "capital gains tax", "securities transaction tax")),
        "uses_promoter_or_pledge": "promoter" in low or "pledge" in low,
        "uses_rbi_or_india_macro": any(k in low for k in ("rbi", "repo rate", "reserve bank of india", "india cpi")),
        "tool_calls": len(tools),
        "unverified_numbers": unverified_numbers([final, trader], tools),
        "unverified_after_unit_scaling": unverified_scaled([final, trader], tools),
        "deterministic_gates": False,
        "provenance_listed": False,
    }


def score_nv(r: dict) -> dict:
    m = r["memo"]
    narrative = m["thesis"] + m["bull_case"] + m["bear_case"] + m["monitoring_triggers"]
    for rep in m["agent_reports"].values():
        narrative += [rep["summary"], *rep["key_points"], *rep["risks"]]
    plan = {k: m[k] for k in ("price", "entry_zone", "target_zone", "invalidation_price", "reward_risk", "horizon_months",
                              "position", "tax", "composite_score", "score_components", "gates")}
    low = json.dumps(m).lower()
    return {
        "rating": m["rating"],
        "has_target": bool(m["target_zone"]),
        "has_horizon": bool(m["horizon_months"]),
        "has_stop": m["invalidation_price"] is not None,
        "has_entry": bool(m["entry_zone"]),
        "has_sizing": m["position"] is not None or m["rating"] in ("WATCHLIST", "AVOID"),
        "mentions_indian_tax": bool(m["tax"] or m["tax_advice"]),
        "uses_promoter_or_pledge": "promoter_pledged_pct" in low,
        "uses_rbi_or_india_macro": "rbi_repo_rate_pct" in low,
        "llm_used_all_agents": all(a["llm_used"] for a in m["agent_reports"].values()),
        "unverified_numbers": unverified_numbers(narrative, m["facts"], plan, [e["title"] for e in m["events"]]),
        "unverified_after_unit_scaling": unverified_scaled(narrative, m["facts"], plan, [e["title"] for e in m["events"]]),
        "deterministic_gates": True,
        "provenance_listed": bool(m["data_provenance"]),
    }


def main():
    runs = defaultdict(list)
    for p in sorted(RAW.glob("*_*_*.json")):
        r = json.loads(p.read_text())
        if not r.get("ok"):
            runs[(r["system"], r["symbol"])].append({"run": r["run"], "ok": False, "error": r.get("error")})
            continue
        sc = score_ta(r) if r["system"].startswith("Trading") else score_nv(r)
        sc.update(run=r["run"], ok=True, seconds=r["seconds"],
                  **usage("ta-" if r["system"].startswith("Trading") else "nv-", r["start_ts"], r["end_ts"]))
        runs[(r["system"], r["symbol"])].append(sc)
    out = {"runs": {f"{s}|{sym}": v for (s, sym), v in runs.items()}, "per_system": {}}
    by_sys = defaultdict(list)
    for (s, _), v in runs.items():
        by_sys[s] += [x for x in v if x["ok"]]
    for s, v in by_sys.items():
        n = len(v) or 1
        out["per_system"][s] = {
            "successful_runs": len(v),
            "failed_runs": sum(1 for (ss, _), vv in runs.items() if ss == s for x in vv if not x["ok"]),
            "mean_seconds": round(sum(x["seconds"] for x in v) / n, 1),
            "mean_llm_calls": round(sum(x["llm_calls"] for x in v) / n, 1),
            "mean_tokens": round(sum(x["prompt_tokens"] + x["completion_tokens"] for x in v) / n),
            "completeness_pct": round(100 * sum(sum(x[k] for k in COMPLETENESS) for x in v) / (len(COMPLETENESS) * n), 1),
            "india_data_use_pct": round(100 * sum(x["uses_promoter_or_pledge"] + x["uses_rbi_or_india_macro"] for x in v)
                                        / (2 * n), 1),
            "mean_unverified_numbers": round(sum(len(x["unverified_numbers"]) for x in v) / n, 2),
            "mean_unverified_after_unit_scaling": round(sum(len(x["unverified_after_unit_scaling"]) for x in v) / n, 2),
            "core_levels_pct": round(100 * sum(x["has_target"] + x["has_stop"] + x["has_horizon"] for x in v) / (3 * n), 1),
        }
    agree = {}
    for (s, _), v in runs.items():
        ratings = [x["rating"] for x in v if x["ok"]]
        if len(ratings) >= 2:
            agree.setdefault(s, []).append(len(set(ratings)) == 1)
    out["self_consistency_pct"] = {s: round(100 * sum(a) / len(a), 1) for s, a in agree.items()}
    cross = {}
    for sym in {k[1] for k in runs}:
        a = [x["rating"] for x in runs.get(("TradingAgents-v0.7.1", sym), []) if x["ok"]]
        b = [x["rating"] for x in runs.get(("Niveshak", sym), []) if x["ok"]]
        if a and b:
            cross[sym] = {"tradingagents": a, "niveshak": b, "coarse_agree": COARSE.get(a[0]) == COARSE.get(b[0])}
    out["cross_system"] = cross
    (RAW.parent / "llm_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["per_system"], indent=1), json.dumps(out["self_consistency_pct"]), json.dumps(cross, indent=1))


if __name__ == "__main__":
    main()
