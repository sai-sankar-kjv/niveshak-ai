# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Loop 3 — Shadow challenger engine and Guardrailed HITL promotion / rollback gate.

Shadow challengers run deterministically on every scanned/analysed memo (zero extra LLM calls) and write to
``signals`` under ``rules="shadow:<name>"``. ``niveshak learn`` compares challengers against the active champion
and writes versioned proposals; live settings ONLY change when the user explicitly runs ``niveshak promote <id>``."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import yaml
from sqlalchemy import Column, DateTime, Integer, MetaData, String, Table, Text, insert, select, update

from niveshak.config import CONFIG_DIR, get_settings
from niveshak.data.cache import Store
from niveshak.ledger import Ledger, rules_version
from niveshak.models import InvestmentMemo, Rating

meta = MetaData()
proposals = Table(
    "proposals",
    meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True)),
    Column("challenger", String(64), index=True),
    Column("status", String(16), default="pending"),  # pending | promoted | rolled_back | rejected
    Column("summary", Text),
    Column("evidence_json", Text),
    Column("config_patch_json", Text),
    Column("previous_config_json", Text, nullable=True),
    Column("promoted_at", DateTime(timezone=True), nullable=True),
)


@dataclass(frozen=True)
class ChallengerSpec:
    name: str
    description: str
    evaluate: Callable[[InvestmentMemo], tuple[str, tuple[int, int] | None]]
    config_patch: dict


def _shadow_vol_adj(m: InvestmentMemo) -> tuple[str, tuple[int, int] | None]:
    if m.rating != Rating.BUY:
        return m.rating.value, None
    tm = m.facts["technical"].metrics if "technical" in m.facts else {}
    vam = tm.get("vol_adj_momentum")
    vol = tm.get("annualized_vol_pct")
    if (vam is not None and vam < 0.75) or (vol is not None and vol > 45.0):
        return Rating.WATCHLIST.value, None
    return Rating.BUY.value, None


def _shadow_regime_throttle(m: InvestmentMemo) -> tuple[str, tuple[int, int] | None]:
    if m.rating != Rating.BUY:
        return m.rating.value, None
    mm = m.facts["macro_news"].metrics if "macro_news" in m.facts else {}
    reg = str(mm.get("market_regime") or "").lower()
    if reg.startswith("bear"):
        return Rating.WATCHLIST.value, None
    return Rating.BUY.value, None


def _shadow_judge_veto(m: InvestmentMemo) -> tuple[str, tuple[int, int] | None]:
    if m.rating != Rating.BUY:
        return m.rating.value, None
    judge = (m.debate or {}).get("judge") or {}
    if m.human_review or (judge.get("stronger_side") == "bear" and judge.get("thesis_robustness") == "weak"):
        return Rating.WATCHLIST.value, None
    return Rating.BUY.value, None


def _shadow_ltcg_hysteresis(m: InvestmentMemo) -> tuple[str, tuple[int, int] | None]:
    if m.rating != Rating.BUY:
        return m.rating.value, None
    return Rating.BUY.value, (12, 15)


def _shadow_microstructure_strict(m: InvestmentMemo) -> tuple[str, tuple[int, int] | None]:
    if m.rating != Rating.BUY:
        return m.rating.value, None
    tm = m.facts["technical"].metrics if "technical" in m.facts else {}
    deliv = tm.get("delivery_pct")
    if (deliv is not None and deliv < 30.0) or tm.get("surveillance_flags") or tm.get("ipo_lockin_cliff"):
        return Rating.WATCHLIST.value, None
    return Rating.BUY.value, None


CHALLENGERS: dict[str, ChallengerSpec] = {
    "vol_adj_momentum": ChallengerSpec(
        name="vol_adj_momentum",
        description="Require volatility-adjusted 12-1 momentum >= 0.75 and annualized volatility <= 45%",
        evaluate=_shadow_vol_adj,
        config_patch={
            "ratings": {"shadow_promoted": "vol_adj_momentum", "min_vol_adj_momentum": 0.75, "max_annualized_vol_pct": 45.0},
            "portfolio": {"ranking_metric": "vol_adj_momentum"},
        },
    ),
    "regime_throttle_v2": ChallengerSpec(
        name="regime_throttle_v2",
        description="Pause new BUY ratings during bear market regime (Nifty 500 below falling 200-DMA)",
        evaluate=_shadow_regime_throttle,
        config_patch={
            "ratings": {"shadow_promoted": "regime_throttle_v2", "pause_buy_in_bear": True},
            "portfolio": {"regime_exposure": {"bear": 0}},
        },
    ),
    "judge_veto_v2": ChallengerSpec(
        name="judge_veto_v2",
        description="Cap BUY to WATCHLIST when Debate Judge flags human_review=True or bear+weak robustness",
        evaluate=_shadow_judge_veto,
        config_patch={
            "ratings": {"shadow_promoted": "judge_veto_v2", "judge_hard_cap": True},
            "portfolio": {"exclude_human_review": True},
        },
    ),
    "ltcg_hysteresis_v2": ChallengerSpec(
        name="ltcg_hysteresis_v2",
        description="Extend BUY horizon to 12-15 months to shift profitable exits past the 366-day LTCG threshold",
        evaluate=_shadow_ltcg_hysteresis,
        config_patch={
            "ratings": {"shadow_promoted": "ltcg_hysteresis_v2", "buy_horizon_months": [12, 15]},
            "portfolio": {"ltcg_hysteresis_days": 90},
        },
    ),
    "microstructure_strict": ChallengerSpec(
        name="microstructure_strict",
        description="Require NSE delivery >= 30% and zero ASM / IPO lock-in cliff flags for BUY",
        evaluate=_shadow_microstructure_strict,
        config_patch={
            "ratings": {"shadow_promoted": "microstructure_strict", "min_delivery_pct": 30.0, "strict_microstructure": True},
        },
    ),
}


def record_shadow_signals(
    ledger: Ledger,
    memo: InvestmentMemo,
    memo_path: str | None,
    bench_price: float | None,
    enabled_names: list[str] | None = None,
) -> dict[str, str]:
    """Score and record all configured shadow challengers alongside the active champion."""
    names = enabled_names if enabled_names is not None else list(CHALLENGERS)
    recorded: dict[str, str] = {}
    for name in names:
        spec = CHALLENGERS.get(name)
        if spec is None:
            continue
        rating_val, horiz = spec.evaluate(memo)
        ledger.record(
            memo, memo_path, bench_price,
            rules_override=f"shadow:{name}",
            rating_override=rating_val,
            horizon_override=horiz,
        )
        recorded[name] = rating_val
    return recorded


def _buy_metrics(rows: list[dict]) -> dict:
    closed = [r for r in rows if r.get("status") == "closed" and r.get("rating") == "BUY" and r.get("excess_pct") is not None]
    if not closed:
        return {
            "open": sum(1 for r in rows if r.get("status") == "open" and r.get("rating") == "BUY"),
            "closed": 0, "mean_excess_pct": None, "mean_net_ret_pct": None, "hit_rate_pct": None, "t_stat": None,
            "worst_mae_pct": None, "stop_rate_pct": None, "severe_loss_rate_pct": None,
        }
    ex = pd.Series([r["excess_pct"] for r in closed], dtype=float)
    net_rets = []
    for r in closed:
        # Ledger ret_pct already reflects round-trip costs for new runs; apply tax rate cleanly.
        ret = float(r.get("ret_pct") or 0.0)
        as_of, exit_d = r.get("as_of"), r.get("exit_date")
        days = (exit_d - as_of).days if isinstance(exit_d, date) and isinstance(as_of, date) else 200
        trate = 0.208 if days < 366 else 0.13
        net_rets.append(ret * (1 - trate) if ret > 0 else ret)
    t = float(ex.mean() / (ex.std(ddof=1) / math.sqrt(len(ex)))) if len(ex) >= 3 and ex.std(ddof=1) > 0 else None
    maes = [r["mae_pct"] for r in closed if r.get("mae_pct") is not None]
    stop_rate = sum(1 for r in closed if r.get("exit_reason") == "stop") / len(closed) * 100.0
    sev_loss = sum(1 for r in closed if (r.get("ret_pct") or 0.0) <= -15.0) / len(closed) * 100.0
    return {
        "open": sum(1 for r in rows if r.get("status") == "open" and r.get("rating") == "BUY"),
        "closed": len(closed),
        "mean_excess_pct": round(float(ex.mean()), 2),
        "mean_net_ret_pct": round(float(pd.Series(net_rets).mean()), 2),
        "hit_rate_pct": round(float((ex > 0).mean() * 100), 1),
        "t_stat": round(t, 2) if t is not None else None,
        "worst_mae_pct": round(float(min(maes)), 1) if maes else None,
        "stop_rate_pct": round(stop_rate, 1),
        "severe_loss_rate_pct": round(sev_loss, 1),
    }


def compare_challengers(ledger: Ledger, cfg: dict | None = None) -> dict:
    """Compare champion vs every shadow challenger, including right-tail winner capture & left-tail stop rate."""
    cfg = cfg or get_settings().get("learning", {})
    min_n = int(cfg.get("min_closed_for_promotion", 30))
    min_imp = float(cfg.get("min_net_improvement_pp", 1.5))
    min_t = float(cfg.get("min_t_stat", 1.5))
    min_tail_ret = float(cfg.get("min_right_tail_retention_pct", 75.0))

    champ_rule = rules_version()
    champ_rows = ledger.rows(rules=champ_rule)
    champ = _buy_metrics(champ_rows)
    champ_closed = [
        r for r in champ_rows if r.get("status") == "closed" and r.get("rating") == "BUY" and r.get("excess_pct") is not None
    ]
    # Champion's top-decile right-tail winners (momentum's primary alpha source).
    top_k = max(1, math.ceil(len(champ_closed) * 0.10)) if champ_closed else 0
    top_winners = sorted(champ_closed, key=lambda r: float(r["excess_pct"]), reverse=True)[:top_k]
    top_winner_keys = {(r["symbol"], r["as_of"]) for r in top_winners}

    board = []
    for name, spec in CHALLENGERS.items():
        s_rows = ledger.rows(rules=f"shadow:{name}")
        m = _buy_metrics(s_rows)
        s_buy_keys = {(r["symbol"], r["as_of"]) for r in s_rows if r.get("rating") == "BUY"}
        if top_winner_keys:
            kept_top = len(top_winner_keys & s_buy_keys)
            tail_retained = round(kept_top / len(top_winner_keys) * 100.0, 1)
            tail_vetoed = len(top_winner_keys) - kept_top
        else:
            tail_retained = None
            tail_vetoed = 0
        stop_delta = (
            round(m["stop_rate_pct"] - champ["stop_rate_pct"], 1)
            if m["stop_rate_pct"] is not None and champ["stop_rate_pct"] is not None
            else None
        )
        sev_delta = (
            round(m["severe_loss_rate_pct"] - champ["severe_loss_rate_pct"], 1)
            if m["severe_loss_rate_pct"] is not None and champ["severe_loss_rate_pct"] is not None
            else None
        )
        delta = (
            round(m["mean_excess_pct"] - champ["mean_excess_pct"], 2)
            if m["mean_excess_pct"] is not None and champ["mean_excess_pct"] is not None
            else None
        )
        net_delta = (
            round(m["mean_net_ret_pct"] - champ["mean_net_ret_pct"], 2)
            if m["mean_net_ret_pct"] is not None and champ["mean_net_ret_pct"] is not None
            else None
        )
        checks = {
            f"closed BUY >= {min_n}": m["closed"] >= min_n,
            f"t-stat >= {min_t}": m["t_stat"] is not None and m["t_stat"] >= min_t,
            f"net return beats champion by >= {min_imp} pp": net_delta is not None and net_delta >= min_imp,
            "excess beats champion": delta is not None and delta > 0,
            f"retains >= {min_tail_ret:g}% of champion top-decile winners": (
                tail_retained is None or tail_retained >= min_tail_ret
            ),
        }
        board.append({
            "name": name,
            "description": spec.description,
            **m,
            "delta_excess_pp": delta,
            "delta_net_ret_pp": net_delta,
            "right_tail_retained_pct": tail_retained,
            "right_tail_vetoed_count": tail_vetoed,
            "stop_rate_delta_pp": stop_delta,
            "severe_loss_delta_pp": sev_delta,
            "eligible": all(checks.values()),
            "checks": checks,
        })
    return {"champion_rule": champ_rule, "champion": champ, "challengers": board}


def _deep_merge(base: dict, patch: dict) -> dict:
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _yaml_scalar(val) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, list):
        return "[" + ", ".join(_yaml_scalar(x) for x in val) + "]"
    # Serialize inside a 1-element flow list so PyYAML never emits a trailing "\n..." document-end marker.
    dumped = yaml.safe_dump([val], default_flow_style=True, width=10_000).strip()
    if dumped.startswith("[") and dumped.endswith("]"):
        return dumped[1:-1].strip()
    return dumped.splitlines()[0].strip()


def _patch_block(lines: list[str], start: int, end: int, indent: int, patch: dict) -> list[str]:
    """Update or insert keys inside a YAML mapping block [start, end) while preserving comments."""
    pad = " " * indent
    out = list(lines)
    cur_end = end
    for k, v in patch.items():
        pat = re.compile(rf"^{re.escape(pad)}{re.escape(str(k))}:(.*)$")
        hit = None
        for idx in range(start, cur_end):
            if pat.match(out[idx]):
                hit = idx
                break
        if isinstance(v, dict):
            if hit is not None:
                sub_start = hit + 1
                sub_end = sub_start
                while sub_end < cur_end:
                    ln = out[sub_end]
                    if ln.strip() and not ln.lstrip().startswith("#") and (len(ln) - len(ln.lstrip())) <= indent:
                        break
                    sub_end += 1
                before_len = len(out)
                out = _patch_block(out, sub_start, sub_end, indent + 2, v)
                cur_end += len(out) - before_len
            else:
                ins = [f"{pad}{k}:"] + [f"{pad}  {sk}: {_yaml_scalar(sv)}" for sk, sv in v.items()]
                out[cur_end:cur_end] = ins
                cur_end += len(ins)
        else:
            if hit is not None:
                m = pat.match(out[hit])
                tail = m.group(1) if m else ""
                # Preserve any trailing inline comment ("  # ...")
                cm = re.search(r"(\s+#.*)$", tail)
                comment = cm.group(1) if cm else ""
                out[hit] = f"{pad}{k}: {_yaml_scalar(v)}{comment}"
            else:
                # Insert before trailing blank lines at the end of the section
                ins_at = cur_end
                while ins_at > start and not out[ins_at - 1].strip():
                    ins_at -= 1
                out.insert(ins_at, f"{pad}{k}: {_yaml_scalar(v)}")
                cur_end += 1
    return out


def _patch_yaml_preserving_comments(raw_text: str, patch: dict) -> str:
    """Apply nested config patch to settings.yaml preserving comments; verify equivalence via yaml.safe_load."""
    current_cfg = yaml.safe_load(raw_text) or {}
    expected = _deep_merge(current_cfg, patch)
    lines = raw_text.splitlines()
    for sec, sub in patch.items():
        if not isinstance(sub, dict):
            lines = _patch_block(lines, 0, len(lines), 0, {sec: sub})
            continue
        sec_pat = re.compile(rf"^{re.escape(str(sec))}:")
        sec_idx = next((i for i, ln in enumerate(lines) if sec_pat.match(ln)), None)
        if sec_idx is None:
            if lines and lines[-1].strip():
                lines.append("")
            lines.append(f"{sec}:")
            sec_idx = len(lines) - 1
            sec_end = len(lines)
        else:
            sec_end = sec_idx + 1
            while sec_end < len(lines):
                ln = lines[sec_end]
                if ln.strip() and not ln.lstrip().startswith("#") and (len(ln) - len(ln.lstrip())) == 0:
                    break
                sec_end += 1
        lines = _patch_block(lines, sec_idx + 1, sec_end, 2, sub)
    candidate = "\n".join(lines) + ("\n" if raw_text.endswith("\n") else "")
    try:
        if yaml.safe_load(candidate) == expected:
            return candidate
    except yaml.YAMLError:
        pass
    return yaml.safe_dump(expected, sort_keys=False)


class ProposalStore:
    def __init__(self, store: Store):
        self.engine = store.engine
        meta.create_all(self.engine)

    def create_if_new(
        self,
        challenger: str,
        summary: str,
        evidence: dict,
        config_patch: dict,
        *,
        repropose_after_new_closed: int = 20,
    ) -> int | None:
        with self.engine.connect() as c:
            existing = c.execute(
                select(proposals.c.id, proposals.c.status, proposals.c.evidence_json)
                .where(
                    (proposals.c.challenger == challenger)
                    & (proposals.c.status.in_(["pending", "promoted", "rejected"]))
                )
                .order_by(proposals.c.id.desc())
            ).mappings().all()
        cur_closed = int((evidence or {}).get("closed") or 0)
        for row in existing:
            if row["status"] in ("pending", "promoted"):
                return None
            if row["status"] == "rejected":
                try:
                    prev_closed = int((json.loads(row["evidence_json"] or "{}")).get("closed") or 0)
                except (ValueError, TypeError):
                    prev_closed = 0
                if cur_closed < prev_closed + repropose_after_new_closed:
                    return None
                break
        with self.engine.begin() as c:
            return int(c.execute(insert(proposals).values(
                created_at=datetime.now(UTC),
                challenger=challenger,
                status="pending",
                summary=summary,
                evidence_json=json.dumps(evidence, default=str),
                config_patch_json=json.dumps(config_patch),
            )).inserted_primary_key[0])

    def list(self, status: str | None = None) -> list[dict]:
        q = select(proposals).order_by(proposals.c.id.desc())
        if status:
            q = q.where(proposals.c.status == status)
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(q).mappings().all()]

    def get(self, pid: int) -> dict | None:
        with self.engine.connect() as c:
            r = c.execute(select(proposals).where(proposals.c.id == pid)).mappings().first()
        return dict(r) if r else None

    def promote(self, pid: int, settings_path: Path | None = None) -> dict:
        """Apply an approved proposal's config patch to settings.yaml (preserving comments) and save rollback snapshot."""
        row = self.get(pid)
        if not row:
            raise ValueError(f"proposal #{pid} not found")
        if row["status"] != "pending":
            raise ValueError(f"proposal #{pid} is '{row['status']}', not 'pending'")
        path = settings_path or (CONFIG_DIR / "settings.yaml")
        raw_text = path.read_text(encoding="utf-8")
        current_cfg = yaml.safe_load(raw_text) or {}
        patch = json.loads(row["config_patch_json"])
        # Accumulate multiple promoted challengers as a list in `ratings.shadow_promoted` so rules_version() tracks all.
        if isinstance(patch.get("ratings"), dict) and "shadow_promoted" in patch["ratings"]:
            new_p = patch["ratings"]["shadow_promoted"]
            new_list = list(new_p) if isinstance(new_p, list) else ([str(new_p)] if new_p else [])
            prev_p = (current_cfg.get("ratings") or {}).get("shadow_promoted")
            prev_list = list(prev_p) if isinstance(prev_p, list) else ([str(prev_p)] if prev_p else [])
            merged = list(dict.fromkeys([*prev_list, *new_list]))
            patch = {**patch, "ratings": {**patch["ratings"], "shadow_promoted": merged}}
        updated_text = _patch_yaml_preserving_comments(raw_text, patch)
        path.write_text(updated_text, encoding="utf-8")
        get_settings.cache_clear()
        snapshot_blob = json.dumps({"raw_yaml": raw_text, "config": current_cfg})
        with self.engine.begin() as c:
            c.execute(update(proposals).where(proposals.c.id == pid).values(
                status="promoted",
                previous_config_json=snapshot_blob,
                promoted_at=datetime.now(UTC),
            ))
        return {"id": pid, "challenger": row["challenger"], "patch": patch, "path": str(path)}

    def rollback(self, pid: int, settings_path: Path | None = None) -> dict:
        """Restore settings.yaml to the exact snapshot saved before proposal #pid (LIFO by promoted_at)."""
        row = self.get(pid)
        if not row or row["status"] != "promoted" or not row.get("previous_config_json"):
            raise ValueError(f"proposal #{pid} cannot be rolled back")

        def _ts_key(r: dict) -> tuple[datetime, int]:
            ts = r.get("promoted_at")
            if isinstance(ts, str):
                ts = datetime.fromisoformat(ts)
            if isinstance(ts, datetime) and ts.tzinfo is None:
                ts = ts.replace(tzinfo=UTC)
            return (ts or datetime.min.replace(tzinfo=UTC), int(r["id"]))

        my_key = _ts_key(row)
        promoted_rows = self.list("promoted")
        newer = [r for r in promoted_rows if int(r["id"]) != pid and _ts_key(r) > my_key]
        if newer:
            latest = max(newer, key=_ts_key)
            raise ValueError(
                f"cannot roll back proposal #{pid}: newer proposal #{latest['id']} was promoted after it; roll it back first"
            )
        path = settings_path or (CONFIG_DIR / "settings.yaml")
        saved = json.loads(row["previous_config_json"])
        if isinstance(saved, dict) and "raw_yaml" in saved:
            path.write_text(saved["raw_yaml"], encoding="utf-8")
        else:
            path.write_text(yaml.safe_dump(saved, sort_keys=False), encoding="utf-8")
        get_settings.cache_clear()
        with self.engine.begin() as c:
            c.execute(update(proposals).where(proposals.c.id == pid).values(status="rolled_back"))
        return {"id": pid, "challenger": row["challenger"], "path": str(path)}

    def reject(self, pid: int) -> dict:
        """Dismiss a pending HITL proposal without touching settings.yaml (stops future watch reminders)."""
        row = self.get(pid)
        if not row:
            raise ValueError(f"proposal #{pid} not found")
        if row["status"] != "pending":
            raise ValueError(f"proposal #{pid} is '{row['status']}', not 'pending'")
        with self.engine.begin() as c:
            c.execute(update(proposals).where(proposals.c.id == pid).values(status="rejected"))
        return {"id": pid, "challenger": row["challenger"]}
