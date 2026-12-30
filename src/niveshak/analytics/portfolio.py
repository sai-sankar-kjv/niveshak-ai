# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Capital-constrained multi-stock portfolio allocator with sector caps, regime cash throttle, and LTCG exit hysteresis."""

from __future__ import annotations

import math
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from niveshak.analytics import tax
from niveshak.analytics.macro import incident_flag
from niveshak.models import InvestmentMemo, Rating


class AllocationRow(BaseModel):
    symbol: str
    industry: str
    rating: str
    action: Literal["BUY", "ADD", "HOLD", "HOLD FOR LTCG", "TRIM", "EXIT"]
    price: float
    stop_price: float | None = None
    stop_rule: str = ""
    rank_score: float | None = None
    existing_qty: int = 0
    target_qty: int = 0
    delta_qty: int = 0
    target_amount: float = 0.0
    target_pct: float = 0.0
    execute_today: bool = True
    confidence: str = ""
    llm_audited: bool = False
    judge_side: str | None = None
    report_path: str | None = None
    risk_flags: list[str] = Field(default_factory=list)
    human_review: bool = False
    reason: str = ""
    security_incident: str = ""


class SwapSuggestion(BaseModel):
    buy_symbol: str
    buy_industry: str
    buy_price: float
    buy_rank: float
    buy_qty: int
    buy_amount: float
    sell_symbol: str
    sell_industry: str
    sell_price: float
    sell_rank: float
    sell_qty: int
    sell_proceeds_net: float
    est_sell_tax: float
    est_switch_costs: float
    rank_upgrade: float
    cash_topup_needed: float = 0.0
    note: str = ""


class PortfolioPlan(BaseModel):
    as_of: date
    capital: float
    market_regime: str
    india_vix: float | None = None
    target_invested_pct: float
    deployed_amount: float
    deployed_pct: float
    cash_amount: float
    cash_pct: float
    max_trades_per_day: int | None = None
    today_trades: int = 0
    deferred_trades: int = 0
    sector_weights: dict[str, float] = Field(default_factory=dict)
    rows: list[AllocationRow] = Field(default_factory=list)
    skipped_buys: list[dict] = Field(default_factory=list)
    swap_suggestions: list[SwapSuggestion] = Field(default_factory=list)


def _regime_key(regime_text: str | None) -> str:
    low = (regime_text or "").lower()
    for k in ("bull", "neutral", "correction", "bear"):
        if low.startswith(k):
            return k
    return "bull"


def _rank_score(m: InvestmentMemo, metric: str) -> float:
    tm = (m.facts.get("technical").metrics if m.facts.get("technical") else {}) or {}
    if metric == "vol_adj_momentum" and tm.get("vol_adj_momentum") is not None:
        return float(tm["vol_adj_momentum"])
    if tm.get("momentum_12_1_pct") is not None:
        return float(tm["momentum_12_1_pct"])
    return float(m.composite_score)


def _audit_meta(m: InvestmentMemo) -> dict:
    judge = (m.debate or {}).get("judge") if isinstance(m.debate, dict) else None
    jside = judge.get("stronger_side") if isinstance(judge, dict) else None
    return {
        "confidence": m.confidence or "",
        "llm_audited": bool(m.llm_models),
        "judge_side": jside,
    }


def allocate(
    memos: list[InvestmentMemo],
    capital: float,
    cfg: dict,
    tax_cfg: dict,
    portfolio: dict | None = None,
    today: date | None = None,
) -> PortfolioPlan:
    """Turn raw BUY/WATCHLIST/AVOID memos into a bounded, sector-capped, tax-aware multi-stock portfolio."""
    today = today or date.today()
    pf = portfolio or {}
    by_sym = {m.symbol: m for m in memos}

    # Market regime & India VIX from available memos
    regime_raw = next(
        (m.facts["macro_news"].metrics.get("market_regime") for m in memos if "macro_news" in m.facts), "unknown"
    )
    vix = next(
        (m.facts["macro_news"].metrics.get("india_vix") for m in memos
         if "macro_news" in m.facts and m.facts["macro_news"].metrics.get("india_vix") is not None),
        None,
    )
    rkey = _regime_key(regime_raw)
    reg_map = cfg.get("regime_exposure") or {"bull": 100, "neutral": 75, "correction": 60, "bear": 35}
    target_inv_pct = float(reg_map.get(rkey, 100))
    if vix is not None and vix > float(cfg.get("vix_high_threshold", 22.0)):
        target_inv_pct *= float(cfg.get("vix_high_multiplier", 0.75))
    target_inv_pct = round(max(0.0, min(100.0, target_inv_pct)), 1)
    deployable = capital * target_inv_pct / 100.0

    max_pos = int(cfg.get("max_positions", 12))
    max_pos_amt = capital * float(cfg.get("max_position_pct", 10.0)) / 100.0
    max_one_share_pct = float(cfg.get("max_single_share_pct", cfg.get("max_position_pct", 10.0)))
    max_one_share_amt = capital * max(max_one_share_pct, float(cfg.get("max_position_pct", 10.0))) / 100.0
    min_pos_amt = capital * float(cfg.get("min_position_pct", 3.0)) / 100.0
    max_sec_amt = capital * float(cfg.get("max_sector_pct", 25.0)) / 100.0
    rank_metric = cfg.get("ranking_metric", "vol_adj_momentum")
    buys_check = [m for m in memos if m.rating == Rating.BUY and m.price and m.price > 0]
    # Never mix vol_adj_momentum (~1.1) and raw momentum_12_1 (~52.6) in the same ranking pass.
    if rank_metric == "vol_adj_momentum" and any(
        (m.facts["technical"].metrics.get("vol_adj_momentum") if "technical" in m.facts else None) is None
        for m in buys_check
    ):
        rank_metric = "momentum_12_1"
    ltcg_days = int(cfg.get("ltcg_hysteresis_days", 60))
    ltcg_buf = float(cfg.get("ltcg_buffer_pct_min", 60.0))
    exemption_left = max(0.0, float(tax_cfg.get("ltcg_exemption", 125000)) - float(pf.get("realised_ltcg_this_fy") or 0))
    tcfg = dict(tax_cfg, surcharge=tax.surcharge_rate(pf.get("taxable_income")))

    # Consolidate existing holdings by symbol (sorted FIFO by buy_date ascending)
    existing: dict[str, list[dict]] = {}
    for h in pf.get("holdings") or []:
        sym = str(h.get("symbol") or "").upper()
        if sym and h.get("qty", 0) > 0:
            existing.setdefault(sym, []).append(h)
    for lots in existing.values():
        lots.sort(
            key=lambda h: h["buy_date"] if isinstance(h["buy_date"], date) else date.fromisoformat(str(h["buy_date"]))
        )

    rows: list[AllocationRow] = []
    locked_holds: dict[str, AllocationRow] = {}
    sector_used: dict[str, float] = {}
    deployed = 0.0
    ltcg_min_days = int(tax_cfg.get("ltcg_min_holding_days", 366))

    # 1. Process all existing holdings first (HOLD / TRIM for BUYs; HOLD FOR LTCG / EXIT for non-BUYs; reserve unscanned)
    pending_add_holdings: dict[str, tuple[InvestmentMemo, int, float, str, list[str]]] = {}
    for sym, lots in existing.items():
        tot_qty = sum(int(h["qty"]) for h in lots)
        avg_cost = sum(int(h["qty"]) * float(h["avg_cost"]) for h in lots) / max(tot_qty, 1)
        m = by_sym.get(sym)
        if m is None or m.price is None:
            # Reserve capital, sector weight, and position slot for holdings outside the scan memos
            px = float(lots[-1].get("current_price") or avg_cost)
            ind = str(lots[0].get("sector") or "Unknown")
            amt = round(tot_qty * px, 2)
            locked_holds[sym] = AllocationRow(
                symbol=sym, industry=ind, rating="UNSCANNED", action="HOLD", price=px,
                existing_qty=tot_qty, target_qty=tot_qty, delta_qty=0,
                target_amount=amt, target_pct=round(amt / capital * 100, 2),
                reason="held outside scan memos (capital & slot reserved)",
            )
            sector_used[ind] = sector_used.get(ind, 0.0) + amt
            deployed += amt
            continue
        ind = m.industry or lots[0].get("sector") or "Unknown"
        stop_px = m.invalidation_price
        stop_rule = m.invalidation_rule or ""
        if m.rating == Rating.BUY:
            ex_amt = round(tot_qty * m.price, 2)
            flags = [g.name for g in m.gates if not g.passed and g.effect == "flag"]
            w = 0.5 if flags else 1.0
            normal_cap = max_pos_amt * w
            allowed_cap = max_one_share_amt if tot_qty == 1 else normal_cap
            if ex_amt < min_pos_amt:
                # Starter BUY position: already deployed in user's demat account -> reserve ex_amt now, allow ADD in Step 3.
                pending_add_holdings[sym] = (m, tot_qty, ex_amt, ind, flags)
                sector_used[ind] = sector_used.get(ind, 0.0) + ex_amt
                deployed += ex_amt
                continue
            notes = []
            if ex_amt > allowed_cap and tot_qty > 1:
                tgt_qty = max(1, math.floor(normal_cap / m.price))
                if tgt_qty < tot_qty:
                    tgt_amt = round(tgt_qty * m.price, 2)
                    notes.append(f"trim above {cfg.get('max_position_pct', 10) * w:g}% cap")
                    if flags:
                        notes.append("half weight (flags: " + ", ".join(flags) + ")")
                    if m.human_review:
                        notes.append("⚠️ human review hold")
                    row = AllocationRow(
                        symbol=sym, industry=ind, rating=m.rating.value, action="TRIM", price=m.price,
                        stop_price=stop_px, stop_rule=stop_rule,
                        rank_score=round(_rank_score(m, rank_metric), 2), existing_qty=tot_qty,
                        target_qty=tgt_qty, delta_qty=tgt_qty - tot_qty, target_amount=tgt_amt,
                        target_pct=round(tgt_amt / capital * 100, 2), risk_flags=flags,
                        human_review=bool(m.human_review), reason="; ".join(notes), **_audit_meta(m),
                    )
                    locked_holds[sym] = row
                    sector_used[ind] = sector_used.get(ind, 0.0) + tgt_amt
                    deployed += tgt_amt
                    continue
            if tot_qty == 1 and ex_amt > normal_cap:
                if ex_amt > max_one_share_amt:
                    notes.append(f"1-share exceeds {max_one_share_pct:g}% cap")
                else:
                    notes.append(f"1-share exception ({ex_amt / capital * 100:.1f}% > {cfg.get('max_position_pct', 10):g}% cap)")
            if flags:
                notes.append("flags: " + ", ".join(flags))
            if m.human_review:
                notes.append("⚠️ human review hold")
            row = AllocationRow(
                symbol=sym, industry=ind, rating=m.rating.value, action="HOLD", price=m.price,
                stop_price=stop_px, stop_rule=stop_rule,
                rank_score=round(_rank_score(m, rank_metric), 2), existing_qty=tot_qty, target_qty=tot_qty,
                delta_qty=0, target_amount=ex_amt, target_pct=round(ex_amt / capital * 100, 2),
                risk_flags=flags, human_review=bool(m.human_review), reason="; ".join(notes), **_audit_meta(m),
            )
            locked_holds[sym] = row
            sector_used[ind] = sector_used.get(ind, 0.0) + ex_amt
            deployed += ex_amt
            continue
        tm = m.facts["technical"].metrics if "technical" in m.facts else {}
        mp = tm.get("momentum_pct_rank")
        stage = tm.get("trend_stage")
        # Missing momentum rank (partial/failed data fetch) must NEVER trigger a forced EXIT.
        if m.rating != Rating.AVOID and mp is None:
            amt = round(tot_qty * m.price, 2)
            row = AllocationRow(
                symbol=sym, industry=ind, rating=m.rating.value, action="HOLD", price=m.price,
                stop_price=stop_px, stop_rule=stop_rule,
                rank_score=round(_rank_score(m, rank_metric), 2), existing_qty=tot_qty, target_qty=tot_qty,
                delta_qty=0, target_amount=amt, target_pct=round(amt / capital * 100, 2),
                human_review=bool(m.human_review),
                reason="momentum rank unavailable (hold; missing data never triggers exit)", **_audit_meta(m),
            )
            locked_holds[sym] = row
            sector_used[ind] = sector_used.get(ind, 0.0) + amt
            deployed += amt
            continue
        hold_for_ltcg = False
        ltcg_note = ""
        if ltcg_days > 0 and m.rating == Rating.WATCHLIST and stage != 4 and (mp is None or mp >= ltcg_buf):
            # Check earliest non-LTCG profitable lot (lots are sorted ascending by buy_date)
            for h in lots:
                bd = h["buy_date"] if isinstance(h["buy_date"], date) else date.fromisoformat(str(h["buy_date"]))
                lot_qty = int(h["qty"])
                lot_cost = float(h["avg_cost"])
                if m.price <= lot_cost:
                    continue
                qdate = tax.ltcg_qualifies_date(bd)
                rem = (qdate - today).days
                if 0 < rem <= ltcg_days:
                    st_days = min(max(1, (today - bd).days), ltcg_min_days - 1)
                    lt_days = max((qdate - bd).days, ltcg_min_days)
                    st = tax.scenario("st", lot_cost, m.price, lot_qty, st_days, tcfg, exemption_left)
                    lt = tax.scenario("lt", lot_cost, m.price, lot_qty, lt_days, tcfg, exemption_left)
                    saving = st.tax - lt.tax
                    if saving > 0:
                        hold_for_ltcg = True
                        ltcg_note = f"{rem}d to LTCG (saves ~Rs {saving:,.0f} tax on {lot_qty} sh lot; mom pct {mp})"
                        break
        if hold_for_ltcg:
            amt = round(tot_qty * m.price, 2)
            row = AllocationRow(
                symbol=sym, industry=ind, rating=m.rating.value, action="HOLD FOR LTCG", price=m.price,
                stop_price=stop_px, stop_rule=stop_rule,
                rank_score=round(_rank_score(m, rank_metric), 2), existing_qty=tot_qty, target_qty=tot_qty,
                delta_qty=0, target_amount=amt, target_pct=round(amt / capital * 100, 2),
                human_review=bool(m.human_review), reason=ltcg_note, **_audit_meta(m),
            )
            locked_holds[sym] = row
            sector_used[ind] = sector_used.get(ind, 0.0) + amt
            deployed += amt
        else:
            why = "governance veto (AVOID)" if m.rating == Rating.AVOID else f"dropped out of top momentum (pct {mp})"
            rows.append(AllocationRow(
                symbol=sym, industry=ind, rating=m.rating.value, action="EXIT", price=m.price,
                stop_price=stop_px, stop_rule=stop_rule,
                rank_score=round(_rank_score(m, rank_metric), 2), existing_qty=tot_qty, target_qty=0,
                delta_qty=-tot_qty, target_amount=0.0, target_pct=0.0,
                human_review=bool(m.human_review), reason=why, **_audit_meta(m),
            ))

    # 1b. If an explicit regime/VIX cash throttle (<100%) leaves existing BUY holdings above deployable, trim lowest-ranked BUYs
    if target_inv_pct < 100.0 and deployed > deployable * 1.02:
        trimmable = sorted(
            [r for r in locked_holds.values() if r.rating == Rating.BUY.value and r.target_qty > 0],
            key=lambda r: (r.rank_score if r.rank_score is not None else 0.0, r.target_amount),
        )
        for r in trimmable:
            if deployed <= deployable:
                break
            excess_amt = deployed - deployable
            cut_qty = min(r.target_qty, max(1, math.ceil(excess_amt / max(r.price, 1e-6))))
            new_qty = r.target_qty - cut_qty
            new_amt = round(new_qty * r.price, 2)
            freed = r.target_amount - new_amt
            deployed = max(0.0, deployed - freed)
            sector_used[r.industry] = max(0.0, sector_used.get(r.industry, 0.0) - freed)
            note = f"regime throttle ({target_inv_pct:g}% max exposure)"
            merged_reason = "; ".join(filter(None, [r.reason, note]))
            locked_holds[r.symbol] = r.model_copy(update={
                "action": "EXIT" if new_qty == 0 else "TRIM",
                "target_qty": new_qty,
                "delta_qty": new_qty - r.existing_qty,
                "target_amount": new_amt,
                "target_pct": round(new_amt / capital * 100, 2),
                "reason": merged_reason,
            })

    # 2. Rank new BUY (and starter ADD) candidates up to remaining position slots under sector & cash caps
    # Existing starter holdings already occupy slots (kept as HOLD if not topped up), so reserve their slots up front.
    exclude_hr = bool(cfg.get("exclude_human_review", False))
    buys = [m for m in memos if m.rating == Rating.BUY and m.price and m.price > 0 and m.symbol not in locked_holds]
    buys.sort(key=lambda m: _rank_score(m, rank_metric), reverse=True)
    active_locked = sum(1 for r in locked_holds.values() if r.target_qty > 0)
    new_slots_left = max(0, max_pos - active_locked - len(pending_add_holdings))
    selected: list[tuple[InvestmentMemo, float, list[str]]] = []
    new_selected_count = 0
    skipped: list[dict] = []

    # Estimate base slot amount to enforce sector and cash caps cleanly during selection
    rem_budget = max(0.0, deployable - deployed)
    est_slots = max(new_slots_left + len(pending_add_holdings), 1)
    has_slot = bool(new_slots_left or pending_add_holdings)
    est_slot = min(max_pos_amt, rem_budget / max(min(len(buys), est_slots), 1)) if has_slot else 0.0
    proj_cash_used = 0.0
    for m in buys:
        ind = m.industry or "Unknown"
        if exclude_hr and m.human_review and m.symbol not in pending_add_holdings:
            skipped.append({
                "symbol": m.symbol, "industry": ind, "price": m.price,
                "reason": "excluded: human review hold",
            })
            continue
        flags = [g.name for g in m.gates if not g.passed and g.effect == "flag"]
        w = 0.5 if flags else 1.0
        is_starter = m.symbol in pending_add_holdings
        starter_amt = pending_add_holdings[m.symbol][2] if is_starter else 0.0
        if not is_starter and new_selected_count >= new_slots_left:
            skipped.append({
                "symbol": m.symbol, "industry": ind, "price": m.price, "reason": f"max_positions ({max_pos}) reached"
            })
            continue
        sec_cap_eff = max(max_sec_amt, max_one_share_amt) if sector_used.get(ind, 0.0) == starter_amt else max_sec_amt
        sec_room = max(0.0, sec_cap_eff - sector_used.get(ind, 0.0))
        cash_room = max(0.0, rem_budget - proj_cash_used)
        if m.price > max_one_share_amt:
            skipped.append({
                "symbol": m.symbol, "industry": ind, "price": m.price,
                "reason": f"1 share (Rs {m.price:,.0f}) exceeds max_single_share_pct ({max_one_share_pct:g}%)",
            })
            continue
        if not is_starter:
            if sec_room < min(min_pos_amt, m.price) or (m.price > max_pos_amt * w and m.price > sec_room):
                skipped.append({
                    "symbol": m.symbol, "industry": ind, "price": m.price,
                    "reason": f"sector cap ({cfg.get('max_sector_pct', 25)}%) full",
                })
                continue
            if m.price > cash_room:
                skipped.append({
                    "symbol": m.symbol, "industry": ind, "price": m.price,
                    "reason": f"1 share (Rs {m.price:,.0f}) exceeds remaining cash (Rs {cash_room:,.0f})",
                })
                continue
            if m.price > max_pos_amt * w:
                add_est = m.price  # 1-share indivisible NSE lot exception
            else:
                raw_est = min(max_pos_amt * w, sec_room, cash_room, max(est_slot * w, min_pos_amt))
                add_est = math.floor(raw_est / m.price) * m.price
            if add_est < min_pos_amt:
                skipped.append({
                    "symbol": m.symbol, "industry": ind, "price": m.price,
                    "reason": (
                        f"1 share (Rs {m.price:,.0f}) exceeds remaining budget/sector room"
                        if add_est == 0 else "below min_position_pct after caps"
                    ),
                })
                continue
            new_selected_count += 1
        else:
            # Starter holding already owns starter_amt (already counted in deployed, sector_used, and position slots)
            add_room = min(max(0.0, max_pos_amt * w - starter_amt), sec_room, cash_room)
            add_est = math.floor(add_room / m.price) * m.price
            if starter_amt + add_est < min_pos_amt:
                continue
        selected.append((m, w, flags))
        sector_used[ind] = sector_used.get(ind, 0.0) + add_est
        proj_cash_used += add_est

    # 3. Exact risk-weighted capital allocation across selected BUYs (reset sector_used from locked + starter holds first)
    sector_used = {}
    for r in locked_holds.values():
        if r.target_amount > 0:
            sector_used[r.industry] = sector_used.get(r.industry, 0.0) + r.target_amount
    for _, _, st_amt, st_ind, _ in pending_add_holdings.values():
        sector_used[st_ind] = sector_used.get(st_ind, 0.0) + st_amt
    rem_budget = max(0.0, deployable - deployed)
    tot_weight = sum(w for _, w, _ in selected) or 1.0
    emitted_syms: set[str] = set(locked_holds)

    for m, w, flags in selected:
        ind = m.industry or "Unknown"
        ex_qty = sum(int(h["qty"]) for h in existing.get(m.symbol, []))
        ex_amt = pending_add_holdings[m.symbol][2] if m.symbol in pending_add_holdings else 0.0
        sec_cap_eff = max(max_sec_amt, max_one_share_amt) if sector_used.get(ind, 0.0) == ex_amt else max_sec_amt
        sec_room = max(0.0, sec_cap_eff - sector_used.get(ind, 0.0))
        ideal_add = rem_budget * (w / tot_weight)
        rem_cash = max(0.0, deployable - deployed)
        pos_cap = max_pos_amt * (0.5 if flags else 1.0)
        # Additional cash we may deploy into `m` never exceeds remaining deployable cash, sector room, or position cap.
        add_cap = min(max(0.0, pos_cap - ex_amt), sec_room, rem_cash)
        add_budget = min(ideal_add, add_cap)
        add_qty = math.floor(add_budget / m.price)
        qty = ex_qty + add_qty
        one_share_exc = False
        # Allow a 1-share exception for high-ticket indivisible NSE stocks within max_single_share_pct & remaining budget.
        if qty == 0 and m.price <= min(max_one_share_amt, sec_room, rem_cash):
            qty = 1
            add_qty = 1
            one_share_exc = True
        amt = round(qty * m.price, 2)
        if qty == 0 or amt < min_pos_amt:
            skipped.append({
                "symbol": m.symbol, "industry": ind, "price": m.price,
                "reason": (
                    f"1 share (Rs {m.price:,.0f}) exceeds remaining budget/sector room"
                    if qty == 0
                    else "remaining room below min_position_pct"
                ),
            })
            continue
        delta = qty - ex_qty
        action: Literal["BUY", "ADD", "HOLD", "TRIM"] = (
            "BUY" if ex_qty == 0 else ("ADD" if delta > 0 else "TRIM" if delta < 0 else "HOLD")
        )
        notes = []
        if one_share_exc:
            notes.append(f"1-share exception ({amt / capital * 100:.1f}% > {cfg.get('max_position_pct', 10):g}% cap)")
        if flags:
            notes.append("half weight (flags: " + ", ".join(flags) + ")")
        if m.human_review:
            notes.append("⚠️ human review hold")
        rows.append(AllocationRow(
            symbol=m.symbol, industry=ind, rating=m.rating.value, action=action, price=m.price,
            stop_price=m.invalidation_price, stop_rule=m.invalidation_rule or "",
            rank_score=round(_rank_score(m, rank_metric), 2), existing_qty=ex_qty, target_qty=qty,
            delta_qty=delta, target_amount=amt, target_pct=round(amt / capital * 100, 2),
            risk_flags=flags, human_review=bool(m.human_review), reason="; ".join(notes), **_audit_meta(m),
        ))
        emitted_syms.add(m.symbol)
        add_spent = round(amt - ex_amt, 2)
        sector_used[ind] = sector_used.get(ind, 0.0) + add_spent
        deployed += add_spent

    # Never silently drop a starter BUY holding that couldn't be topped up under caps (ex_amt already in deployed/sector_used)
    for sym, (m, tot_qty, ex_amt, ind, flags) in pending_add_holdings.items():
        if sym in emitted_syms:
            continue
        skipped = [x for x in skipped if x["symbol"] != sym]
        rows.append(AllocationRow(
            symbol=sym, industry=ind, rating=m.rating.value, action="HOLD", price=m.price,
            stop_price=m.invalidation_price, stop_rule=m.invalidation_rule or "",
            rank_score=round(_rank_score(m, rank_metric), 2), existing_qty=tot_qty, target_qty=tot_qty,
            delta_qty=0, target_amount=ex_amt, target_pct=round(ex_amt / capital * 100, 2),
            risk_flags=flags, human_review=bool(m.human_review),
            reason="starter holding kept (caps full for ADD)", **_audit_meta(m),
        ))

    rows = list(locked_holds.values()) + rows

    # 4. Schedule daily trade limit (risk-reducing EXIT/TRIM first, then highest-ranked BUY/ADD)
    raw_limit = cfg.get("max_trades_per_day")
    if raw_limit is None and pf.get("max_trades_per_day") is not None:
        raw_limit = pf.get("max_trades_per_day")
    trade_limit = int(raw_limit) if raw_limit is not None and int(raw_limit) > 0 else None
    exec_priority = {"EXIT": 0, "TRIM": 1, "BUY": 2, "ADD": 3}
    actionable = sorted(
        [r for r in rows if r.delta_qty != 0],
        key=lambda r: (exec_priority[r.action], -(r.rank_score or 0.0), -r.target_amount),
    )
    for i, r in enumerate(actionable):
        r.execute_today = trade_limit is None or i < trade_limit
    today_trades = sum(1 for r in actionable if r.execute_today)
    deferred_trades = sum(1 for r in actionable if not r.execute_today)

    action_order = {"EXIT": 0, "TRIM": 1, "BUY": 2, "ADD": 3, "HOLD": 4, "HOLD FOR LTCG": 5}
    rows.sort(
        key=lambda r: (
            0 if (r.delta_qty != 0 and r.execute_today) else 1 if r.delta_qty != 0 else 2,
            action_order[r.action],
            -(r.rank_score or 0.0) if r.delta_qty != 0 else -r.target_amount,
            -r.target_amount,
        )
    )
    cash = round(max(0.0, capital - deployed), 2)
    sec_pct = {k: round(v / capital * 100, 1) for k, v in sorted(sector_used.items(), key=lambda kv: -kv[1]) if v > 0}

    # 5. Option 2 (Funded Swap Suggestions): when strong BUYs are blocked by cash/sector/position limits,
    #    pair the strongest skipped BUYs with the weakest held BUYs to sell, showing exact Indian FIFO tax + STT.
    swap_suggestions: list[SwapSuggestion] = []
    max_swaps = int(cfg.get("swap_max_suggestions", 3))
    if max_swaps > 0 and skipped:
        min_gap = (
            float(cfg.get("swap_min_vol_adj_gap", 0.40))
            if rank_metric == "vol_adj_momentum"
            else float(cfg.get("swap_min_rank_gap", 15.0))
        )
        min_pct_gap = float(cfg.get("swap_min_pct_gap", 10.0))
        min_hold_days = int(cfg.get("swap_min_hold_days", 14))
        one_way_cost = float(tax_cfg.get("stt_delivery", 0.001)) + float(tax_cfg.get("other_costs_pct", 0.0006)) / 2.0
        free_deployable = max(0.0, deployable - deployed)

        def _mom_pct(memo_obj: InvestmentMemo | None) -> float | None:
            if memo_obj is None or "technical" not in memo_obj.facts:
                return None
            v = memo_obj.facts["technical"].metrics.get("momentum_pct_rank")
            return float(v) if v is not None else None

        def _oldest_lot_age_days(sym: str) -> int | None:
            lots_s = existing.get(sym) or []
            if not lots_s:
                return None
            bd0 = lots_s[0]["buy_date"]
            bd = bd0 if isinstance(bd0, date) else date.fromisoformat(str(bd0))
            return (today - bd).days

        held_candidates = [
            r for r in rows
            if r.existing_qty > 0 and r.target_qty > 0
            and r.action in ("HOLD", "TRIM")
            and r.rating != "UNSCANNED"
            and r.rank_score is not None
        ]
        used_sells: set[str] = set()
        seen_buys: set[str] = set()
        # Rank skipped capacity-blocked BUYs strongest-first
        cand_buys: list[tuple[InvestmentMemo, str]] = []
        for sk in skipped:
            sym = sk["symbol"]
            if sym in seen_buys:
                continue
            m = by_sym.get(sym)
            if m is None or m.rating != Rating.BUY or not m.price or m.price > max_one_share_amt:
                continue
            if exclude_hr and m.human_review:
                continue
            reason_l = str(sk.get("reason") or "").lower()
            if "exceeds max_single_share_pct" in reason_l or "excluded:" in reason_l:
                continue
            seen_buys.add(sym)
            cand_buys.append((m, str(sk.get("reason") or "")))
        cand_buys.sort(key=lambda pair: _rank_score(pair[0], rank_metric), reverse=True)

        def _fifo_sell_estimate(
            sym: str, qty_to_sell: int, sell_px: float, cur_exemption: float, *, skip_fifo_qty: int = 0
        ) -> tuple[float, float, float, str, float]:
            lots_s = existing.get(sym) or []
            skip_rem = max(0, int(skip_fifo_qty))
            rem_q = int(qty_to_sell)
            rem_ex = float(cur_exemption)
            tot_tax = tot_cost = 0.0
            ltcg_warn = ""
            for h in lots_s:
                if rem_q <= 0:
                    break
                lot_q = int(h["qty"])
                if skip_rem > 0:
                    skipped_here = min(lot_q, skip_rem)
                    lot_q -= skipped_here
                    skip_rem -= skipped_here
                    if lot_q <= 0:
                        continue
                take = min(lot_q, rem_q)
                bd = h["buy_date"] if isinstance(h["buy_date"], date) else date.fromisoformat(str(h["buy_date"]))
                lcost = float(h["avg_cost"])
                qdate = tax.ltcg_qualifies_date(bd)
                is_lt = today >= qdate
                hdays = max((qdate - bd).days, ltcg_min_days) if is_lt else min(max(1, (today - bd).days), ltcg_min_days - 1)
                sc = tax.scenario("sell", lcost, sell_px, take, hdays, tcfg, rem_ex if is_lt else 0.0)
                gross = take * sell_px
                tot_tax += sc.tax
                tot_cost += gross * one_way_cost
                if is_lt and (sell_px - lcost) * take > 0:
                    rem_ex = max(0.0, rem_ex - (sell_px - lcost) * take)
                elif not is_lt and sell_px > lcost:
                    d_left = (qdate - today).days
                    if 0 < d_left <= 60 and not ltcg_warn:
                        ltcg_warn = f"⚠️ {sym} is {d_left}d from 12m LTCG"
                rem_q -= take
            gross_tot = qty_to_sell * sell_px
            net_proc = max(0.0, gross_tot - tot_cost - tot_tax)
            return round(net_proc, 2), round(tot_tax, 2), round(tot_cost, 2), ltcg_warn, round(rem_ex, 2)

        # Track remaining free cash, sector usage, and FY LTCG exemption cumulatively across multiple swaps.
        sim_free_cash = free_deployable
        sim_sector_used = dict(sector_used)
        sim_exemption_left = exemption_left

        for m, skip_reason in cand_buys:
            if len(swap_suggestions) >= max_swaps:
                break
            buy_ind = m.industry or "Unknown"
            buy_rank = round(_rank_score(m, rank_metric), 2)
            buy_pct = _mom_pct(m)
            flags = [g.name for g in m.gates if not g.passed and g.effect == "flag"]
            w = 0.5 if flags else 1.0
            pos_cap = max_pos_amt * w

            best: tuple[float, float, SwapSuggestion, AllocationRow, float, float] | None = None
            for h_row in held_candidates:
                if h_row.symbol in used_sells:
                    continue
                age_days = _oldest_lot_age_days(h_row.symbol)
                if min_hold_days > 0 and age_days is not None and age_days < min_hold_days:
                    continue
                gap = round(buy_rank - float(h_row.rank_score), 2)
                if gap < min_gap:
                    continue
                sell_pct = _mom_pct(by_sym.get(h_row.symbol))
                if min_pct_gap > 0 and buy_pct is not None and sell_pct is not None and (buy_pct - sell_pct) < min_pct_gap:
                    continue
                # For TRIM rows, Option 1 already freed (existing_qty - target_qty) into free_deployable & sector_used;
                # only the remaining `target_qty` shares provide incremental swap proceeds and sector room.
                already_trimmed = max(0, h_row.existing_qty - h_row.target_qty)
                sell_qty = h_row.target_qty
                net_proc, sell_tax, sell_cost, ltcg_warn, ex_after = _fifo_sell_estimate(
                    h_row.symbol, sell_qty, h_row.price, sim_exemption_left, skip_fifo_qty=already_trimmed
                )
                sec_after = max(
                    0.0, sim_sector_used.get(buy_ind, 0.0) - (h_row.target_amount if h_row.industry == buy_ind else 0.0)
                )
                sec_cap_eff = max(max_sec_amt, max_one_share_amt) if sec_after <= 1e-6 else max_sec_amt
                sec_room_after = max(0.0, sec_cap_eff - sec_after)
                avail_cash = sim_free_cash + net_proc
                buy_budget = min(avail_cash, pos_cap, sec_room_after)
                buy_qty = math.floor(buy_budget / (m.price * (1.0 + one_way_cost)))
                one_sh_note = ""
                if buy_qty == 0 and m.price * (1.0 + one_way_cost) <= min(avail_cash, max_one_share_amt, sec_room_after):
                    buy_qty = 1
                    one_sh_note = "1-share exception"
                buy_amt = round(buy_qty * m.price, 2)
                if buy_qty <= 0 or buy_amt < min_pos_amt:
                    continue
                buy_cost = round(buy_amt * one_way_cost, 2)
                topup = round(max(0.0, buy_amt + buy_cost - net_proc), 2)
                notes = []
                if "sector cap" in skip_reason.lower() and h_row.industry == buy_ind:
                    notes.append(f"frees {buy_ind} sector room")
                if one_sh_note:
                    notes.append(one_sh_note)
                if flags:
                    notes.append("half weight (flags: " + ", ".join(flags) + ")")
                if m.human_review:
                    notes.append("⚠️ human review hold")
                if ltcg_warn:
                    notes.append(ltcg_warn)
                cand_swap = SwapSuggestion(
                    buy_symbol=m.symbol,
                    buy_industry=buy_ind,
                    buy_price=m.price,
                    buy_rank=buy_rank,
                    buy_qty=buy_qty,
                    buy_amount=buy_amt,
                    sell_symbol=h_row.symbol,
                    sell_industry=h_row.industry,
                    sell_price=h_row.price,
                    sell_rank=float(h_row.rank_score),
                    sell_qty=sell_qty,
                    sell_proceeds_net=net_proc,
                    est_sell_tax=sell_tax,
                    est_switch_costs=round(sell_cost + buy_cost, 2),
                    rank_upgrade=gap,
                    cash_topup_needed=topup,
                    note="; ".join(notes),
                )
                # Prefer selling the weakest-ranked holding (tie-break by lowest tax friction)
                key = (float(h_row.rank_score), sell_tax)
                if best is None or key < (best[0], best[1]):
                    best = (key[0], key[1], cand_swap, h_row, buy_cost, ex_after)
            if best is not None:
                _, _, chosen, sell_row, chosen_buy_cost, chosen_ex_after = best
                used_sells.add(chosen.sell_symbol)
                swap_suggestions.append(chosen)
                sim_sector_used[sell_row.industry] = max(
                    0.0, sim_sector_used.get(sell_row.industry, 0.0) - sell_row.target_amount
                )
                sim_sector_used[chosen.buy_industry] = sim_sector_used.get(chosen.buy_industry, 0.0) + chosen.buy_amount
                sim_free_cash = max(0.0, sim_free_cash + chosen.sell_proceeds_net - chosen.buy_amount - chosen_buy_cost)
                sim_exemption_left = chosen_ex_after

    for row in rows:
        m = by_sym.get(row.symbol)
        note = incident_flag(m) if m else ""
        if note:
            row.security_incident = note
            row.reason = "; ".join(filter(None, [row.reason, f"⚠️ {note}"]))
    for swap in swap_suggestions:
        note = incident_flag(by_sym[swap.buy_symbol])
        if note:
            swap.note = "; ".join(filter(None, [swap.note, f"⚠️ {swap.buy_symbol}: {note}"]))

    return PortfolioPlan(
        as_of=today,
        capital=capital,
        market_regime=str(regime_raw),
        india_vix=vix,
        target_invested_pct=target_inv_pct,
        deployed_amount=round(deployed, 2),
        deployed_pct=round(deployed / capital * 100, 1) if capital else 0.0,
        cash_amount=cash,
        cash_pct=round(cash / capital * 100, 1) if capital else 0.0,
        max_trades_per_day=trade_limit,
        today_trades=today_trades,
        deferred_trades=deferred_trades,
        sector_weights=sec_pct,
        rows=rows,
        skipped_buys=skipped,
        swap_suggestions=swap_suggestions,
    )


def unaudited_buy_symbols(plan: PortfolioPlan, *, today_only: bool = True) -> list[str]:
    """Return ordered unique BUY/ADD symbols in `plan` that have not yet been LLM-audited."""
    seen: set[str] = set()
    out: list[str] = []
    for r in plan.rows:
        if r.action not in ("BUY", "ADD") or r.llm_audited:
            continue
        if today_only and plan.deferred_trades > 0 and not r.execute_today:
            continue
        if r.symbol not in seen:
            seen.add(r.symbol)
            out.append(r.symbol)
    return out


def allocate_with_audit(
    memos: list[InvestmentMemo],
    capital: float,
    cfg: dict,
    tax_cfg: dict,
    portfolio: dict | None = None,
    *,
    today: date | None = None,
    auditor=None,
    audit_all: bool = False,
    max_passes: int = 6,
) -> tuple[PortfolioPlan, dict[str, InvestmentMemo], list[str], dict[str, str]]:
    """Build portfolio plan and LLM-audit only selected unaudited BUY/ADD picks via `auditor(sym) -> (memo, html_path)`.
    If `exclude_human_review` swaps out a newly flagged stock, audits the replacement in a second bounded pass."""
    by_sym = {m.symbol: m for m in memos}
    audited_memos: dict[str, InvestmentMemo] = {}
    audit_errors: list[str] = []
    report_paths: dict[str, str] = {}
    attempted: set[str] = set()

    plan = allocate(list(by_sym.values()), capital, cfg, tax_cfg, portfolio, today=today)
    if auditor is None:
        return plan, audited_memos, audit_errors, report_paths

    for _ in range(max(1, max_passes)):
        targets = [s for s in unaudited_buy_symbols(plan, today_only=not audit_all) if s not in attempted]
        if not targets:
            break
        changed = False
        for sym in targets:
            attempted.add(sym)
            try:
                new_memo, html_path = auditor(sym)
                by_sym[sym] = new_memo
                audited_memos[sym] = new_memo
                if html_path:
                    report_paths[sym] = str(html_path)
                changed = True
            except Exception as e:  # noqa: BLE001 - never crash allocation if one audit fails
                audit_errors.append(f"{sym}: {type(e).__name__}: {e}")
        if not changed:
            break
        plan = allocate(list(by_sym.values()), capital, cfg, tax_cfg, portfolio, today=today)

    for r in plan.rows:
        if r.symbol in report_paths:
            r.report_path = report_paths[r.symbol]
    return plan, audited_memos, audit_errors, report_paths

