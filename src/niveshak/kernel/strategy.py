# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Pluggable Strategy protocol and Phase 1 momentum strategies (RulesMomentumStrategy & KernelMomentumStrategy)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol, runtime_checkable

from niveshak.analytics.portfolio import AllocationRow, allocate
from niveshak.kernel.reviewer import ReviewVerdict, review_buy
from niveshak.kernel.risk import OrderProposal
from niveshak.kernel.store import BookStore
from niveshak.models import InvestmentMemo, Rating


@dataclass
class StrategyContext:
    book_id: str
    as_of: date
    memos: list[InvestmentMemo]
    current_prices: dict[str, float]
    rebalance_due: bool
    portfolio_cfg: dict
    tax_cfg: dict
    llm_cfg: dict
    book_store: BookStore
    kernel_cfg: dict = field(default_factory=dict)
    swarm_cfg: dict | None = None
    deep_auditor: Callable[[str, float, dict], InvestmentMemo] | None = None
    reviewer_fn: Callable[..., ReviewVerdict] | None = None
    use_llm: bool = True
    sentinel_exits: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not self.kernel_cfg and self.swarm_cfg is not None:
            self.kernel_cfg = self.swarm_cfg
        elif self.swarm_cfg is None:
            self.swarm_cfg = self.kernel_cfg


_LOCKED_PORTFOLIO_RULES = {
    "ranking_metric": "momentum_12_1",
    "regime_exposure": {"bull": 100, "neutral": 100, "correction": 100, "bear": 100},
    "vix_high_threshold": 22.0,
    "vix_high_multiplier": 1.0,
    "ltcg_hysteresis_days": 0,
    "ltcg_buffer_pct_min": 60,
    "max_trades_per_day": 0,
    "audit_buys": False,
    "exclude_human_review": False,
}


def _kernel_allocate_cfg(portfolio_cfg: dict, kernel_cfg: dict) -> dict:
    """Make `kernel.*` + locked Phase 1 allocator rules the single source of truth so core tweaks never bleed in."""
    rules_pf = ((kernel_cfg.get("rules") or {}).get("portfolio") or {}) if isinstance(kernel_cfg, dict) else {}
    pcfg = {**portfolio_cfg, **_LOCKED_PORTFOLIO_RULES, **rules_pf}
    for k in ("max_positions", "min_position_pct", "max_position_pct", "max_single_share_pct", "max_sector_pct"):
        if kernel_cfg.get(k) is not None:
            pcfg[k] = kernel_cfg[k]
    pcfg["max_trades_per_day"] = 0  # RiskGuard enforces max_buys_per_day without capping exits
    pcfg["audit_buys"] = False
    pcfg["exclude_human_review"] = False
    return pcfg


_swarm_allocate_cfg = _kernel_allocate_cfg


def _effective_portfolio(ctx: StrategyContext) -> dict:
    """Build portfolio dict for allocate(), excluding Sentinel-exited holdings so their slots & cash redeploy."""
    pf = ctx.book_store.portfolio_dict(ctx.book_id, ctx.current_prices, today=ctx.as_of)
    if ctx.sentinel_exits:
        pf = dict(pf)
        pf["holdings"] = [h for h in pf.get("holdings") or [] if h["symbol"] not in ctx.sentinel_exits]
    return pf


@dataclass
class PairedDecision:
    symbol: str
    action_proposed: str
    verdict: str
    reason: str
    evidence_ids: list[str]
    decision_price: float
    delay_count: int = 0
    replacement_symbol: str | None = None
    replacement_price: float | None = None
    selected: bool = True


def _memo_rank_score(m: InvestmentMemo, metric: str) -> float:
    tm = (m.facts.get("technical").metrics if m.facts.get("technical") else {}) or {}
    if metric == "vol_adj_momentum" and tm.get("vol_adj_momentum") is not None:
        return float(tm["vol_adj_momentum"])
    if tm.get("momentum_12_1_pct") is not None:
        return float(tm["momentum_12_1_pct"])
    return float(m.composite_score)


@dataclass
class StrategyOutput:
    proposals: list[OrderProposal] = field(default_factory=list)
    decisions: list[PairedDecision] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    projected_lots: list[dict] = field(default_factory=list)


@runtime_checkable
class Strategy(Protocol):
    strategy_id: str

    def propose(self, ctx: StrategyContext) -> StrategyOutput: ...


def _rows_to_proposals(rows: list[AllocationRow], *, allow_trim: bool) -> list[OrderProposal]:
    out: list[OrderProposal] = []
    for r in rows:
        if r.delta_qty == 0:
            continue
        if r.action == "TRIM" and not allow_trim:
            continue
        if r.action in ("EXIT", "TRIM") and r.delta_qty < 0:
            out.append(OrderProposal(
                symbol=r.symbol,
                industry=r.industry,
                side="SELL",
                action=r.action,
                qty=abs(int(r.delta_qty)),
                decision_price=float(r.price),
                stop_price=r.stop_price,
                rank_score=r.rank_score,
                risk_flags=list(r.risk_flags),
                reason=r.reason or f"rebalance {r.action.lower()}",
            ))
        elif r.action in ("BUY", "ADD") and r.delta_qty > 0:
            out.append(OrderProposal(
                symbol=r.symbol,
                industry=r.industry,
                side="BUY",
                action=r.action,
                qty=int(r.delta_qty),
                decision_price=float(r.price),
                stop_price=r.stop_price,
                rank_score=r.rank_score,
                risk_flags=list(r.risk_flags),
                reason=r.reason or f"rebalance {r.action.lower()}",
            ))
    return out


class RulesMomentumStrategy:
    """Pure deterministic momentum_v2 + allocate (current book NAV) — Phase 1 shadow baseline."""

    strategy_id = "rules_momentum_v2"

    def propose(self, ctx: StrategyContext) -> StrategyOutput:
        if not ctx.rebalance_due:
            return StrategyOutput()
        pf = _effective_portfolio(ctx)
        book_nav = float(pf["capital"])
        pcfg = _kernel_allocate_cfg(ctx.portfolio_cfg, ctx.kernel_cfg)
        active_memos = [m for m in ctx.memos if m.symbol not in ctx.sentinel_exits]
        plan = allocate(active_memos, book_nav, pcfg, ctx.tax_cfg, pf, today=ctx.as_of)
        allow_trim = bool(ctx.kernel_cfg.get("trim_above_cap", True))
        return StrategyOutput(proposals=_rows_to_proposals(plan.rows, allow_trim=allow_trim))


class KernelMomentumStrategy:
    """Deterministic momentum_v2 + deep LLM audit + bounded buy-only Reviewer (max 3 veto replacement rounds)."""

    strategy_id = "swarm_momentum_v2"

    def propose(self, ctx: StrategyContext) -> StrategyOutput:
        max_delays = int(ctx.kernel_cfg.get("max_delay_sessions", 2))
        delayed_rows = ctx.book_store.active_delayed_symbols(ctx.book_id, max_delays=max_delays)
        if not ctx.rebalance_due and not delayed_rows:
            return StrategyOutput()

        pf = _effective_portfolio(ctx)
        book_nav = float(pf["capital"])
        open_lots = [dict(lt) for lt in ctx.book_store.open_lots(ctx.book_id) if lt["symbol"] not in ctx.sentinel_exits]
        for lt in open_lots:
            lt["current_price"] = float(ctx.current_prices.get(lt["symbol"]) or lt["buy_price"])
        # Track approved sibling buys in the same rebalance so the Reviewer sees cumulative theme crowding!
        running_lots = [dict(lt) for lt in open_lots]

        def _append_projected_lot(row: AllocationRow, verdict: str) -> None:
            proj_qty = int(row.delta_qty) if verdict == "APPROVE" else max(1, int(row.delta_qty) // 2)
            running_lots.append({
                "symbol": row.symbol,
                "industry": row.industry,
                "remaining_qty": proj_qty,
                "buy_price": float(row.price),
                "current_price": float(row.price),
            })

        pcfg = _kernel_allocate_cfg(ctx.portfolio_cfg, ctx.kernel_cfg)
        allow_trim = bool(ctx.kernel_cfg.get("trim_above_cap", True))
        max_rounds = int(ctx.kernel_cfg.get("max_replacement_rounds", 3))
        rev_fn = ctx.reviewer_fn or review_buy

        by_sym: dict[str, InvestmentMemo] = {m.symbol: m for m in ctx.memos if m.symbol not in ctx.sentinel_exits}
        audited: set[str] = {m.symbol for m in by_sym.values() if m.llm_models}
        excluded: set[str] = set()
        reviewed: dict[str, ReviewVerdict] = {}
        decisions: list[PairedDecision] = []
        warnings: list[str] = []
        veto_queue: list[PairedDecision] = []

        # Non-rebalance day with active DELAYed buys: only consider those delayed symbols (never touch sells here).
        delayed_map = {r["symbol"]: int(r["delay_count"]) for r in delayed_rows}
        delayed_px_map = {r["symbol"]: float(r["decision_price"]) for r in delayed_rows}
        if not ctx.rebalance_due:
            allowed_buy_syms = set(delayed_map)
            scoped_memos = [
                m for m in by_sym.values()
                if m.symbol in allowed_buy_syms or m.symbol in ctx.book_store.open_qty_map(ctx.book_id)
            ]
            plan = allocate(scoped_memos, book_nav, pcfg, ctx.tax_cfg, pf, today=ctx.as_of)
            buy_rows = [r for r in plan.rows if r.action in ("BUY", "ADD") and r.symbol in allowed_buy_syms]
            handled_syms: set[str] = set()
            proposals: list[OrderProposal] = []
            for r in buy_rows:
                memo = self._ensure_audited(r.symbol, by_sym, audited, ctx, book_nav, pf, warnings)
                if memo is None or memo.rating != Rating.BUY:
                    continue
                handled_syms.add(r.symbol)
                v = rev_fn(
                    memo,
                    proposed_qty=int(r.delta_qty),
                    proposed_pct=float(r.target_pct),
                    open_lots=running_lots,
                    book_nav=book_nav,
                    llm_cfg=ctx.llm_cfg,
                    use_llm=ctx.use_llm,
                )
                warnings.extend(v.warnings)
                dc = delayed_map[r.symbol] + 1 if v.verdict == "DELAY" else delayed_map[r.symbol]
                decisions.append(PairedDecision(
                    symbol=r.symbol,
                    action_proposed=r.action,
                    verdict=v.verdict,
                    reason=v.reason,
                    evidence_ids=v.evidence_ids,
                    decision_price=float(r.price),
                    delay_count=dc,
                ))
                if v.verdict in ("APPROVE", "HALF"):
                    _append_projected_lot(r, v.verdict)
                    proposals.append(OrderProposal(
                        symbol=r.symbol,
                        industry=r.industry,
                        side="BUY",
                        action=r.action,
                        qty=int(r.delta_qty),
                        decision_price=float(r.price),
                        stop_price=r.stop_price,
                        rank_score=r.rank_score,
                        risk_flags=list(r.risk_flags),
                        reason=r.reason or "delayed buy approved",
                        reviewer_verdict=v.verdict,
                        reviewer_reason=v.reason,
                        reviewer_evidence_ids=v.evidence_ids,
                    ))
            # Close out any DELAYed symbol that dropped out of BUY or no longer fits caps (prevents infinite rescan loop).
            for sym in sorted(allowed_buy_syms - handled_syms):
                px = float(ctx.current_prices.get(sym) or delayed_px_map.get(sym) or 0.0)
                decisions.append(PairedDecision(
                    symbol=sym,
                    action_proposed="BUY",
                    verdict="DROPPED",
                    reason="delayed buy no longer BUY or no portfolio capacity",
                    evidence_ids=[],
                    decision_price=px,
                    delay_count=delayed_map[sym],
                ))
            return StrategyOutput(proposals=proposals, decisions=decisions, warnings=warnings, projected_lots=running_lots)

        # Rebalance day: iterate up to `max_rounds` replacement passes when Reviewer vetoes a buy.
        final_rows: list[AllocationRow] = []
        initial_buy_syms: set[str] | None = None
        for _round in range(max_rounds + 1):
            active_memos = [m for sym, m in by_sym.items() if sym not in excluded]
            plan = allocate(active_memos, book_nav, pcfg, ctx.tax_cfg, pf, today=ctx.as_of)
            final_rows = plan.rows
            buy_rows = [r for r in plan.rows if r.action in ("BUY", "ADD") and r.delta_qty > 0]
            if initial_buy_syms is None:
                initial_buy_syms = {r.symbol for r in buy_rows}
            new_veto = False
            for r in buy_rows:
                if r.symbol in reviewed:
                    continue
                memo = self._ensure_audited(r.symbol, by_sym, audited, ctx, book_nav, pf, warnings)
                if memo is None or memo.rating != Rating.BUY:
                    excluded.add(r.symbol)
                    new_veto = True
                    continue
                v = rev_fn(
                    memo,
                    proposed_qty=int(r.delta_qty),
                    proposed_pct=float(r.target_pct),
                    open_lots=running_lots,
                    book_nav=book_nav,
                    llm_cfg=ctx.llm_cfg,
                    use_llm=ctx.use_llm,
                )
                warnings.extend(v.warnings)
                reviewed[r.symbol] = v
                dc = (delayed_map.get(r.symbol, 0) + 1) if v.verdict == "DELAY" else 0
                dec = PairedDecision(
                    symbol=r.symbol,
                    action_proposed=r.action,
                    verdict=v.verdict,
                    reason=v.reason,
                    evidence_ids=v.evidence_ids,
                    decision_price=float(r.price),
                    delay_count=dc,
                )
                decisions.append(dec)
                if v.verdict == "VETO":
                    excluded.add(r.symbol)
                    veto_queue.append(dec)
                    new_veto = True
                elif v.verdict in ("APPROVE", "HALF"):
                    _append_projected_lot(r, v.verdict)
                    if r.symbol not in initial_buy_syms and veto_queue:
                        # Pair the first unmatched veto with its actual replacement stock (not an original pick).
                        unmatched = next((vq for vq in veto_queue if vq.replacement_symbol is None), None)
                        if unmatched is not None:
                            unmatched.replacement_symbol = r.symbol
                            unmatched.replacement_price = float(r.price)
            if not new_veto:
                break

        proposals = []
        for p in _rows_to_proposals(final_rows, allow_trim=allow_trim):
            if p.side == "SELL":
                # Reviewer can NEVER block or alter a sell.
                proposals.append(p)
                continue
            v = reviewed.get(p.symbol)
            if v is None:
                # Hit max replacement rounds without reviewing a newly promoted symbol; persist DELAY for next session.
                dc = delayed_map.get(p.symbol, 0) + 1
                decisions.append(PairedDecision(
                    symbol=p.symbol,
                    action_proposed=p.action,
                    verdict="DELAY",
                    reason="max replacement rounds reached",
                    evidence_ids=[],
                    decision_price=float(p.decision_price),
                    delay_count=dc,
                ))
                proposals.append(p.model_copy(update={
                    "reviewer_verdict": "DELAY",
                    "reviewer_reason": "max replacement rounds reached",
                }))
            else:
                proposals.append(p.model_copy(update={
                    "reviewer_verdict": v.verdict,
                    "reviewer_reason": v.reason,
                    "reviewer_evidence_ids": v.evidence_ids,
                }))

        # Close out any prior DELAYed symbols that dropped out of BUY or no longer fit caps on rebalance day.
        handled_on_rebal = set(reviewed) | {p.symbol for p in proposals}
        for sym in sorted(set(delayed_map) - handled_on_rebal):
            px = float(ctx.current_prices.get(sym) or delayed_px_map.get(sym) or 0.0)
            decisions.append(PairedDecision(
                symbol=sym,
                action_proposed="BUY",
                verdict="DROPPED",
                reason="delayed buy no longer BUY or no portfolio capacity on rebalance",
                evidence_ids=[],
                decision_price=px,
                delay_count=delayed_map[sym],
            ))

        return StrategyOutput(proposals=proposals, decisions=decisions, warnings=warnings, projected_lots=running_lots)

    def review_unallocated_candidates(
        self,
        ctx: StrategyContext,
        *,
        already_handled: set[str],
        projected_lots: list[dict] | None = None,
        on_decision: Callable[[PairedDecision], None] | None = None,
    ) -> tuple[list[PairedDecision], list[str]]:
        """Post-commit shadow Reviewer pass over remaining unheld BUY candidates (`selected=False`).

        Runs ONLY after real rebalance intents and `last_rebalance_period` are safely persisted, so any
        rate-limit, timeout, or crash here never endangers real orders or triggers false CRITICAL alerts.
        """
        if not ctx.use_llm or not bool(ctx.kernel_cfg.get("review_all_buys", True)):
            return [], []

        pf = _effective_portfolio(ctx)
        book_nav = float(pf["capital"])
        if projected_lots is not None:
            book_lots = [dict(lt) for lt in projected_lots]
        else:
            book_lots = [dict(lt) for lt in ctx.book_store.open_lots(ctx.book_id) if lt["symbol"] not in ctx.sentinel_exits]
            for lt in book_lots:
                lt["current_price"] = float(ctx.current_prices.get(lt["symbol"]) or lt["buy_price"])

        pcfg = _kernel_allocate_cfg(ctx.portfolio_cfg, ctx.kernel_cfg)
        rev_fn = ctx.reviewer_fn or review_buy
        by_sym: dict[str, InvestmentMemo] = {m.symbol: m for m in ctx.memos if m.symbol not in ctx.sentinel_exits}
        audited: set[str] = {m.symbol for m in by_sym.values() if m.llm_models}
        held_syms = set(ctx.book_store.open_qty_map(ctx.book_id)) - ctx.sentinel_exits
        skip_syms = set(already_handled) | held_syms
        rank_metric = str(pcfg.get("ranking_metric", "momentum_12_1"))

        remaining_buys = sorted(
            [
                m for m in by_sym.values()
                if m.rating == Rating.BUY and m.price and m.price > 0 and m.symbol not in skip_syms
            ],
            key=lambda m: _memo_rank_score(m, rank_metric),
            reverse=True,
        )
        max_cands = ctx.kernel_cfg.get("review_all_buys_max")
        if max_cands is not None and int(max_cands) > 0:
            remaining_buys = remaining_buys[: int(max_cands)]

        max_pos = max(1, int(pcfg.get("max_positions", 12)))
        max_pos_pct = float(pcfg.get("max_position_pct", 10.0))
        base_slot_pct = min(max_pos_pct, 100.0 / max_pos)

        decisions: list[PairedDecision] = []
        warnings: list[str] = []
        for m in remaining_buys:
            memo = self._ensure_audited(m.symbol, by_sym, audited, ctx, book_nav, pf, warnings)
            if memo is None or memo.rating != Rating.BUY or not memo.price or memo.price <= 0:
                continue
            flags = [g.name for g in memo.gates if not g.passed and g.effect == "flag"]
            hyp_pct = base_slot_pct * (0.5 if flags else 1.0)
            hyp_qty = max(1, int(book_nav * hyp_pct / 100.0 // float(memo.price)))
            try:
                v = rev_fn(
                    memo,
                    proposed_qty=hyp_qty,
                    proposed_pct=hyp_pct,
                    open_lots=book_lots,
                    book_nav=book_nav,
                    llm_cfg=ctx.llm_cfg,
                    use_llm=ctx.use_llm,
                )
            except Exception as e:  # noqa: BLE001 - shadow review failure never breaks real rebalance
                warnings.append(f"shadow review failed for {memo.symbol}: {type(e).__name__}: {e}")
                continue
            warnings.extend(v.warnings)
            dec = PairedDecision(
                symbol=memo.symbol,
                action_proposed="BUY_CANDIDATE",
                verdict=v.verdict,
                reason=v.reason,
                evidence_ids=v.evidence_ids,
                decision_price=float(memo.price),
                delay_count=0,
                selected=False,
            )
            decisions.append(dec)
            if on_decision is not None:
                on_decision(dec)
        return decisions, warnings

    def _ensure_audited(
        self,
        sym: str,
        by_sym: dict[str, InvestmentMemo],
        audited: set[str],
        ctx: StrategyContext,
        book_nav: float,
        pf: dict,
        warnings: list[str],
    ) -> InvestmentMemo | None:
        if ctx.use_llm and ctx.deep_auditor is not None and sym not in audited:
            audited.add(sym)
            try:
                m_new = ctx.deep_auditor(sym, book_nav, pf)
                by_sym[sym] = m_new
                return m_new
            except Exception as e:  # noqa: BLE001 - degrade safely to deterministic memo / DELAY
                warnings.append(f"deep audit failed for {sym}: {type(e).__name__}: {e}")
        return by_sym.get(sym)


SwarmMomentumStrategy = KernelMomentumStrategy
