# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Loop 2 — Quantitative calibration, error-ledger diagnostics, and live drift/rollback detection."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

import pandas as pd


def _group_stats(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "mean_excess_pct": None, "hit_rate_pct": None, "stop_rate_pct": None, "mean_mae_pct": None}
    ex = pd.Series([r["excess_pct"] for r in rows if r.get("excess_pct") is not None], dtype=float)
    maes = pd.Series([r["mae_pct"] for r in rows if r.get("mae_pct") is not None], dtype=float)
    stops = sum(1 for r in rows if r.get("exit_reason") == "stop")
    t_stat = None
    if len(ex) >= 3 and ex.std(ddof=1) > 0:
        t_stat = round(float(ex.mean() / (ex.std(ddof=1) / math.sqrt(len(ex)))), 2)
    return {
        "n": len(rows),
        "mean_excess_pct": round(float(ex.mean()), 2) if len(ex) else None,
        "hit_rate_pct": round(float((ex > 0).mean() * 100), 1) if len(ex) else None,
        "t_stat": t_stat,
        "stop_rate_pct": round(stops / len(rows) * 100, 1),
        "mean_mae_pct": round(float(maes.mean()), 1) if len(maes) else None,
    }


def calibration_report(rows: list[dict]) -> dict:
    """Deterministic attribution of closed BUY outcomes across confidence, Judge, regime, sector, and risk flags."""
    closed_buy = [r for r in rows if r.get("status") == "closed" and r.get("rating") == "BUY"]
    out: dict = {"closed_buy_total": len(closed_buy)}
    if not closed_buy:
        return out

    by_conf: dict[str, list[dict]] = defaultdict(list)
    for r in closed_buy:
        by_conf[r.get("confidence") or "unknown"].append(r)
    out["by_confidence"] = {k: _group_stats(v) for k, v in sorted(by_conf.items())}

    by_hr = {
        "human_review_flagged": [r for r in closed_buy if r.get("human_review")],
        "clean": [r for r in closed_buy if not r.get("human_review")],
    }
    out["by_human_review"] = {k: _group_stats(v) for k, v in by_hr.items() if v}

    by_js: dict[str, list[dict]] = defaultdict(list)
    for r in closed_buy:
        if r.get("judge_side"):
            by_js[r["judge_side"]].append(r)
    out["by_judge_side"] = {k: _group_stats(v) for k, v in sorted(by_js.items())}

    by_reg: dict[str, list[dict]] = defaultdict(list)
    for r in closed_buy:
        by_reg[r.get("market_regime") or "unknown"].append(r)
    out["by_regime"] = {k: _group_stats(v) for k, v in sorted(by_reg.items())}

    by_ind: dict[str, list[dict]] = defaultdict(list)
    for r in closed_buy:
        by_ind[r.get("industry") or "Unknown"].append(r)
    out["by_industry"] = {k: _group_stats(v) for k, v in sorted(by_ind.items()) if len(v) >= 2}

    by_flag: dict[str, list[dict]] = defaultdict(list)
    for r in closed_buy:
        try:
            flags = json.loads(r.get("risk_flags_json") or "[]")
        except ValueError:
            flags = []
        if not flags:
            by_flag["(no risk flags)"].append(r)
        else:
            for fl in flags:
                by_flag[fl].append(r)
    out["by_risk_flag"] = {k: _group_stats(v) for k, v in sorted(by_flag.items())}
    return out


def error_digest(error_rows: list[dict]) -> dict:
    """Summarize recurring LLM verification & data cross-check errors for targeted prompt/parser fixes."""
    if not error_rows:
        return {"total": 0, "by_agent_kind": [], "hints": []}
    counts = Counter((r["agent"], r["kind"]) for r in error_rows)
    examples: dict[tuple[str, str], str] = {}
    for r in error_rows:
        k = (r["agent"], r["kind"])
        examples.setdefault(k, r["detail"][:120])
    ranked = [
        {"agent": a, "kind": k, "count": n, "example": examples[(a, k)]}
        for (a, k), n in counts.most_common(12)
    ]
    hints = []
    for item in ranked[:3]:
        if item["count"] >= 3:
            hints.append(
                f"{item['agent']} had {item['count']}x {item['kind']} events (e.g. '{item['example']}') — "
                f"consider adding a regression test in tests/unit/ and tightening its prompt/parser."
            )
    return {"total": len(error_rows), "by_agent_kind": ranked, "hints": hints}


def drift_status(rows: list[dict], cfg: dict | None = None) -> dict:
    """Rolling live-drift detector that fires a rollback alert if champion BUY performance deteriorates."""
    cfg = cfg or {}
    win = int(cfg.get("drift_window", 20))
    min_ex = float(cfg.get("drift_min_mean_excess_pp", -3.0))
    min_hr = float(cfg.get("drift_min_hit_rate_pct", 40.0))
    closed_buy = [
        r for r in rows if r.get("status") == "closed" and r.get("rating") == "BUY" and r.get("excess_pct") is not None
    ]
    closed_buy.sort(key=lambda r: str(r.get("exit_date") or r.get("as_of") or ""))
    recent = closed_buy[-win:]
    if len(recent) < min(10, win):
        return {
            "alert": False, "n": len(recent), "window": win,
            "rolling_mean_excess_pp": None, "rolling_hit_rate_pct": None, "reasons": [],
        }
    ex = pd.Series([r["excess_pct"] for r in recent], dtype=float)
    mean_ex = round(float(ex.mean()), 2)
    hr = round(float((ex > 0).mean() * 100), 1)
    reasons = []
    if mean_ex < min_ex:
        reasons.append(f"rolling {len(recent)}-trade BUY mean excess {mean_ex:+.2f} pp < {min_ex:+.1f} pp")
    if hr < min_hr:
        reasons.append(f"rolling {len(recent)}-trade BUY hit rate {hr:.1f}% < {min_hr:.1f}%")
    return {
        "alert": bool(reasons),
        "n": len(recent),
        "window": win,
        "rolling_mean_excess_pp": mean_ex,
        "rolling_hit_rate_pct": hr,
        "reasons": reasons,
    }
