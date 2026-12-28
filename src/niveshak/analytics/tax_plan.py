# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Portfolio-level Indian FY tax optimizer (Income-tax Act 2025 s.196 / s.198):
Rs 1.25L LTCG gain-harvesting, STCL/LTCL tax-loss harvesting, LTCG cliff calendar, and FIFO cash-raising planner."""

from __future__ import annotations

import math
from datetime import date

from pydantic import BaseModel, Field

from niveshak.analytics import tax


class LtcgHarvestItem(BaseModel):
    symbol: str
    buy_date: date
    qualifies_on: date
    ready_now: bool
    total_qty: int
    harvest_qty: int
    avg_cost: float
    price: float
    harvest_gain_rs: float
    round_trip_cost_rs: float
    future_tax_saved_rs: float
    net_benefit_rs: float


class LossHarvestItem(BaseModel):
    symbol: str
    buy_date: date
    kind: str  # STCL | LTCL
    qty: int
    avg_cost: float
    price: float
    loss_rs: float
    round_trip_cost_rs: float
    est_tax_saved_rs: float
    net_benefit_rs: float
    setoff_note: str


class LtcgCliffItem(BaseModel):
    symbol: str
    buy_date: date
    qualifies_on: date
    days_left: int
    qty: int
    unrealised_gain_rs: float
    stcg_now_rs: float
    ltcg_after_rs: float
    tax_saving_rs: float


class CashRaiseLot(BaseModel):
    symbol: str
    buy_date: date
    kind: str  # LOSS | LTCG_EXEMPT | LTCG | STCG
    sell_qty: int
    price: float
    gross_proceeds_rs: float
    gross_gain_rs: float
    est_tax_rs: float
    est_costs_rs: float
    net_proceeds_rs: float


class TaxPlan(BaseModel):
    as_of: date
    fy_label: str
    fy_end: date
    days_to_fy_end: int
    eff_stcg_rate_pct: float
    eff_ltcg_rate_pct: float
    realised_ltcg_this_fy: float
    realised_stcg_this_fy: float
    ltcg_exemption_total: float
    ltcg_exemption_left: float
    ltcg_harvest: list[LtcgHarvestItem] = Field(default_factory=list)
    ltcg_harvest_total_gain: float = 0.0
    ltcg_harvest_total_net_benefit: float = 0.0
    loss_harvest: list[LossHarvestItem] = Field(default_factory=list)
    loss_harvest_total_stcl: float = 0.0
    loss_harvest_total_ltcl: float = 0.0
    loss_harvest_total_net_benefit: float = 0.0
    ltcg_cliffs: list[LtcgCliffItem] = Field(default_factory=list)
    raise_cash_target: float = 0.0
    cash_raise_lots: list[CashRaiseLot] = Field(default_factory=list)
    cash_raise_total_net: float = 0.0
    cash_raise_total_tax: float = 0.0
    notes: list[str] = Field(default_factory=list)


def indian_fy(today: date) -> tuple[str, date, date]:
    """Return Indian fiscal year (April 1 - March 31): ('FY2026-27', start, end)."""
    y1 = today.year if today.month >= 4 else today.year - 1
    y2 = y1 + 1
    return f"FY{y1}-{str(y2)[-2:]}", date(y1, 4, 1), date(y2, 3, 31)


def _round_trip_cost(value: float, cfg: dict) -> float:
    """Estimated sell + rebuy NSE delivery cost (STT both legs + brokerage/exchange/stamp/DP)."""
    stt_both = value * float(cfg.get("stt_delivery", 0.001)) * 2.0
    other = value * float(cfg.get("other_costs_pct", 0.0006))
    return stt_both + other


def plan_taxes(
    portfolio: dict,
    prices: dict[str, float],
    tax_cfg: dict,
    *,
    today: date | None = None,
    cliff_days: int = 90,
    raise_cash: float = 0.0,
) -> TaxPlan:
    """Compute Indian FY portfolio tax-harvesting plan, LTCG cliff calendar, and optional FIFO cash-raising sequence."""
    today = today or date.today()
    pf = portfolio or {}
    fy_label, _, fy_end = indian_fy(today)
    days_to_fy_end = max(0, (fy_end - today).days)

    surcharge = tax.surcharge_rate(pf.get("taxable_income"))
    cess_mult = (1.0 + surcharge) * (1.0 + float(tax_cfg.get("cess", 0.04)))
    eff_stcg = float(tax_cfg.get("stcg_rate", 0.20)) * cess_mult
    eff_ltcg = float(tax_cfg.get("ltcg_rate", 0.125)) * cess_mult
    tcfg = dict(tax_cfg, surcharge=surcharge)

    exemption_tot = float(tax_cfg.get("ltcg_exemption", 125_000))
    realised_ltcg = float(pf.get("realised_ltcg_this_fy") or 0.0)
    realised_stcg = float(pf.get("realised_stcg_this_fy") or 0.0)
    exemption_left = max(0.0, exemption_tot - realised_ltcg)

    # Normalize & sort lots by (symbol, buy_date) for strict Indian demat FIFO (CBDT Circular 768)
    lots: list[dict] = []
    by_sym_lots: dict[str, list[dict]] = {}
    for h in pf.get("holdings") or []:
        sym = str(h.get("symbol") or "").upper().strip()
        qty = int(h.get("qty") or 0)
        if not sym or qty <= 0:
            continue
        bd = h["buy_date"] if isinstance(h["buy_date"], date) else date.fromisoformat(str(h["buy_date"]))
        avg_cost = float(h["avg_cost"])
        px = float(prices.get(sym) or h.get("current_price") or avg_cost)
        item = {"symbol": sym, "qty": qty, "avg_cost": avg_cost, "buy_date": bd, "price": px}
        lots.append(item)
        by_sym_lots.setdefault(sym, []).append(item)
    lots.sort(key=lambda x: (x["symbol"], x["buy_date"]))
    for sym_lots in by_sym_lots.values():
        sym_lots.sort(key=lambda x: x["buy_date"])

    fifo_notes: list[str] = []

    # 1. Annual Rs 1.25L LTCG gain-harvesting (strict per-symbol FIFO queues: never skip an older lot of the same symbol)
    ltcg_queues: dict[str, list[tuple[dict, date, bool, float]]] = {}
    for sym, sym_lots in by_sym_lots.items():
        q: list[tuple[dict, date, bool, float]] = []
        for idx, lot in enumerate(sym_lots):
            qdate = tax.ltcg_qualifies_date(lot["buy_date"])
            gain_per = lot["price"] - lot["avg_cost"]
            if gain_per <= 0 or qdate > fy_end:
                later_gain = any(
                    (ll["price"] > ll["avg_cost"]) and (tax.ltcg_qualifies_date(ll["buy_date"]) <= fy_end)
                    for ll in sym_lots[idx + 1 :]
                )
                if later_gain:
                    fifo_notes.append(
                        f"FIFO blocked LTCG gain-harvest on later {sym} lot(s): earlier lot bought {lot['buy_date']} "
                        "would be redeemed first under CBDT Circular 768."
                    )
                break
            q.append((lot, qdate, today >= qdate, gain_per / lot["price"]))
        if q:
            ltcg_queues[sym] = q

    rem_exempt = exemption_left
    ltcg_harvest: list[LtcgHarvestItem] = []
    while rem_exempt > 100.0 and ltcg_queues:
        # Compare ONLY the FIFO head lot of each symbol (highest ready_now, then highest gain-to-value ratio)
        best_sym, (lot, qdate, ready_now, _) = max(
            ((sym, q[0]) for sym, q in ltcg_queues.items()),
            key=lambda kv: (int(kv[1][2]), kv[1][3]),
        )
        gain_per = lot["price"] - lot["avg_cost"]
        max_qty = min(lot["qty"], math.floor(rem_exempt / gain_per))
        if max_qty <= 0:
            # Remaining exemption cannot fit even 1 share of this FIFO head lot -> cannot skip to newer lots of best_sym
            ltcg_queues.pop(best_sym, None)
            continue
        h_gain = max_qty * gain_per
        rt_cost = _round_trip_cost(max_qty * lot["price"], tax_cfg)
        future_saved = h_gain * eff_ltcg
        net_ben = future_saved - rt_cost
        if net_ben <= 0:
            # Unprofitable FIFO head lot blocks harvesting any later lot of the same symbol
            if len(ltcg_queues[best_sym]) > 1:
                fifo_notes.append(
                    f"FIFO blocked LTCG gain-harvest on newer {best_sym} lot(s): older lot bought {lot['buy_date']} "
                    "is not worth harvesting net of round-trip STT."
                )
            ltcg_queues.pop(best_sym, None)
            continue
        ltcg_harvest.append(LtcgHarvestItem(
            symbol=lot["symbol"], buy_date=lot["buy_date"], qualifies_on=qdate, ready_now=ready_now,
            total_qty=lot["qty"], harvest_qty=max_qty, avg_cost=round(lot["avg_cost"], 2),
            price=round(lot["price"], 2), harvest_gain_rs=round(h_gain, 2),
            round_trip_cost_rs=round(rt_cost, 2), future_tax_saved_rs=round(future_saved, 2),
            net_benefit_rs=round(net_ben, 2),
        ))
        rem_exempt = max(0.0, rem_exempt - h_gain)
        if max_qty < lot["qty"]:
            # Head lot only partially harvested -> cannot proceed to newer lots of this symbol
            ltcg_queues.pop(best_sym, None)
        else:
            ltcg_queues[best_sym].pop(0)
            if not ltcg_queues[best_sym]:
                ltcg_queues.pop(best_sym, None)

    # 2. STCL / LTCL tax-loss harvesting (strict per-symbol demat FIFO + Indian set-off rules)
    loss_harvest: list[LossHarvestItem] = []
    rem_stcg_offset = max(0.0, realised_stcg)
    rem_ltcg_taxable = max(0.0, realised_ltcg - exemption_tot)
    for sym, sym_lots in by_sym_lots.items():
        for idx, lot in enumerate(sym_lots):
            loss_per = lot["avg_cost"] - lot["price"]
            if loss_per <= 0:
                # Profitable older lot sits at FIFO head -> blocks standalone loss-harvest on any newer underwater lot!
                blocked_losers = [ll for ll in sym_lots[idx + 1 :] if ll["avg_cost"] > ll["price"]]
                if blocked_losers:
                    fifo_notes.append(
                        f"FIFO blocked loss-harvest on {sym} lot bought {blocked_losers[0]['buy_date']}: "
                        f"older profitable lot bought {lot['buy_date']} ({lot['qty']} sh @ Rs {lot['avg_cost']:,.2f}) "
                        "would be liquidated first under CBDT Circular 768."
                    )
                break
            loss_rs = loss_per * lot["qty"]
            qdate = tax.ltcg_qualifies_date(lot["buy_date"])
            is_lt = today >= qdate
            kind = "LTCL" if is_lt else "STCL"
            rt_cost = _round_trip_cost(lot["qty"] * lot["price"], tax_cfg)
            # Immediate FY tax reduction vs 8-AY carry-forward shield:
            if is_lt:
                imm_lt = min(loss_rs, rem_ltcg_taxable)
                carry = loss_rs - imm_lt
                est_saved = imm_lt * eff_ltcg + carry * eff_ltcg
                if imm_lt > 0:
                    note = (
                        f"Offsets Rs {imm_lt:,.0f} taxable LTCG this FY"
                        + (f" (+ Rs {carry:,.0f} carry-forward 8 AYs)." if carry > 0 else ".")
                    )
                else:
                    note = (
                        "No taxable LTCG above Rs 1.25L yet this FY — est. shield assumes future LTCG "
                        "(carries forward 8 AYs if ITR filed on time; offsets LTCG only)."
                    )
            else:
                imm_st = min(loss_rs, rem_stcg_offset)
                rem_after_st = loss_rs - imm_st
                imm_lt = min(rem_after_st, rem_ltcg_taxable)
                carry = rem_after_st - imm_lt
                # Conservative: immediate STCG offset at eff_stcg, immediate LTCG offset at eff_ltcg, carry-forward at eff_stcg
                est_saved = imm_st * eff_stcg + imm_lt * eff_ltcg + carry * eff_stcg
                if imm_st > 0 or imm_lt > 0:
                    note = (
                        f"Offsets Rs {imm_st:,.0f} STCG / Rs {imm_lt:,.0f} taxable LTCG this FY"
                        + (f" (+ Rs {carry:,.0f} carry-forward 8 AYs)." if carry > 0 else ".")
                    )
                else:
                    note = (
                        "No realised STCG recorded this FY — est. shield assumes future STCG/LTCG "
                        "(carries forward 8 AYs if ITR filed on time)."
                    )
            net_ben = est_saved - rt_cost
            if net_ben <= 0:
                # Under FIFO, cannot skip an older tiny-loss lot to harvest a newer deeper-loss lot of the same symbol.
                if any(ll["avg_cost"] > ll["price"] for ll in sym_lots[idx + 1 :]):
                    fifo_notes.append(
                        f"FIFO blocked loss-harvest on newer {sym} lot(s): older lot bought {lot['buy_date']} "
                        "has negative net benefit after round-trip STT."
                    )
                break
            if is_lt:
                rem_ltcg_taxable -= imm_lt
            else:
                rem_stcg_offset -= imm_st
                rem_ltcg_taxable -= imm_lt
            loss_harvest.append(LossHarvestItem(
                symbol=lot["symbol"], buy_date=lot["buy_date"], kind=kind, qty=lot["qty"],
                avg_cost=round(lot["avg_cost"], 2), price=round(lot["price"], 2),
                loss_rs=round(loss_rs, 2), round_trip_cost_rs=round(rt_cost, 2),
                est_tax_saved_rs=round(est_saved, 2), net_benefit_rs=round(net_ben, 2), setoff_note=note,
            ))
    loss_harvest.sort(key=lambda x: -x.net_benefit_rs)

    # 3. Upcoming 90-day LTCG cliff calendar
    cliffs: list[LtcgCliffItem] = []
    for lot in lots:
        qdate = tax.ltcg_qualifies_date(lot["buy_date"])
        days_left = (qdate - today).days
        gain = (lot["price"] - lot["avg_cost"]) * lot["qty"]
        if 0 < days_left <= cliff_days and gain > 0:
            held = max(1, (today - lot["buy_date"]).days)
            st = tax.scenario("now", lot["avg_cost"], lot["price"], lot["qty"],
                              min(held, tax_cfg.get("ltcg_min_holding_days", 366) - 1), tcfg, exemption_left)
            lt = tax.scenario("lt", lot["avg_cost"], lot["price"], lot["qty"],
                              max((qdate - lot["buy_date"]).days, 366), tcfg, exemption_left)
            saving = max(0.0, st.tax - lt.tax)
            cliffs.append(LtcgCliffItem(
                symbol=lot["symbol"], buy_date=lot["buy_date"], qualifies_on=qdate, days_left=days_left,
                qty=lot["qty"], unrealised_gain_rs=round(gain, 2),
                stcg_now_rs=round(st.tax, 2), ltcg_after_rs=round(lt.tax, 2), tax_saving_rs=round(saving, 2),
            ))
    cliffs.sort(key=lambda c: c.days_left)

    # 4. FIFO-aware tax-cheapest cash-raising planner (if raise_cash > 0)
    cash_lots: list[CashRaiseLot] = []
    if raise_cash > 0 and lots:
        # Maintain per-symbol FIFO queues; at each step pick the head lot with lowest marginal tax / rupee raised.
        queues: dict[str, list[dict]] = {}
        for lot in lots:
            queues.setdefault(lot["symbol"], []).append(dict(lot))
        need = float(raise_cash)
        rem_ex_cash = exemption_left

        def _lot_tax_per_rupee(lot: dict) -> tuple[float, float]:
            px, cost = lot["price"], lot["avg_cost"]
            gain_per = px - cost
            if gain_per <= 0:
                return (-1.0, gain_per / max(px, 1e-6))  # losses first (0 tax + creates loss shield)
            is_lt = today >= tax.ltcg_qualifies_date(lot["buy_date"])
            if is_lt and rem_ex_cash > 0:
                return (0.0, gain_per / max(px, 1e-6))  # tax-free LTCG exemption next
            rate = eff_ltcg if is_lt else eff_stcg
            return (gain_per * rate / max(px, 1e-6), rate)

        while need > 1.0:
            heads = [(sym, q[0]) for sym, q in queues.items() if q]
            if not heads:
                break
            sym, lot = min(heads, key=lambda kv: _lot_tax_per_rupee(kv[1]))
            px, cost = lot["price"], lot["avg_cost"]
            is_lt = today >= tax.ltcg_qualifies_date(lot["buy_date"])
            est_rate = (0.0 if (is_lt and rem_ex_cash > 0) else (eff_ltcg if is_lt else eff_stcg))
            sell_cost_rate = float(tax_cfg.get("stt_delivery", 0.001)) + float(tax_cfg.get("other_costs_pct", 0.0006)) / 2
            net_per_sh = max(1e-6, px * (1.0 - sell_cost_rate) - max(0.0, px - cost) * est_rate)
            sell_qty = min(lot["qty"], max(1, math.ceil(need / net_per_sh)))
            hdays = max(366 if is_lt else 1, (today - lot["buy_date"]).days)
            sc = tax.scenario("sell", cost, px, sell_qty, hdays, tcfg, rem_ex_cash if is_lt else 0.0)
            gross_proc = sell_qty * px
            gross_gain = (px - cost) * sell_qty
            sell_costs = gross_proc * sell_cost_rate
            net_proc = gross_proc - sell_costs - sc.tax
            # If exemption ran out mid-lot, bump 1 share if available and still short
            if net_proc < need and sell_qty < lot["qty"]:
                sell_qty = min(lot["qty"], sell_qty + max(1, math.ceil((need - net_proc) / max(px * 0.75, 1e-6))))
                sc = tax.scenario("sell", cost, px, sell_qty, hdays, tcfg, rem_ex_cash if is_lt else 0.0)
                gross_proc = sell_qty * px
                gross_gain = (px - cost) * sell_qty
                sell_costs = gross_proc * sell_cost_rate
                net_proc = gross_proc - sell_costs - sc.tax
            if gross_gain <= 0:
                kind = "LOSS"
            elif is_lt and sc.tax == 0:
                kind = "LTCG_EXEMPT"
            elif is_lt:
                kind = "LTCG"
            else:
                kind = "STCG"
            if is_lt and gross_gain > 0:
                rem_ex_cash = max(0.0, rem_ex_cash - gross_gain)
            cash_lots.append(CashRaiseLot(
                symbol=sym, buy_date=lot["buy_date"], kind=kind, sell_qty=sell_qty, price=round(px, 2),
                gross_proceeds_rs=round(gross_proc, 2), gross_gain_rs=round(gross_gain, 2),
                est_tax_rs=round(sc.tax, 2), est_costs_rs=round(sell_costs, 2), net_proceeds_rs=round(net_proc, 2),
            ))
            need -= net_proc
            lot["qty"] -= sell_qty
            if lot["qty"] <= 0:
                queues[sym].pop(0)

    notes: list[str] = list(fifo_notes)
    tot_stcl = sum(x.loss_rs for x in loss_harvest if x.kind == "STCL")
    tot_ltcl = sum(x.loss_rs for x in loss_harvest if x.kind == "LTCL")
    if ltcg_harvest and loss_harvest and (tot_ltcl > 0 or tot_stcl > realised_stcg):
        notes.append(
            "⚠️ Exemption-waste warning: under Indian capital-gains set-off rules, current-year losses are mandatorily "
            "set off against current-year LTCG BEFORE the Rs 1.25L exemption applies. Do NOT execute LTCG gain-harvesting "
            "and loss-harvesting together in the same FY unless realised STCG absorbs the STCL — otherwise the harvested "
            "loss wastes your tax-free Rs 1.25L exemption."
        )
    if loss_harvest and realised_stcg == 0 and realised_ltcg <= exemption_tot:
        notes.append(
            "No realised taxable gains recorded yet in portfolio.yaml (`realised_stcg_this_fy` / `realised_ltcg_this_fy`): "
            "loss-harvest tax shields are carry-forward estimates (up to 8 AYs when ITR is filed on time)."
        )
    if not ltcg_harvest and exemption_left > 0:
        notes.append(
            f"No lots qualify for LTCG on/before {fy_end} ({fy_label}); "
            f"Rs {exemption_left:,.0f} annual LTCG exemption will apply once lots cross 12 months."
        )
    if ltcg_harvest and days_to_fy_end <= 45:
        notes.append(
            f"Only {days_to_fy_end} day(s) left in {fy_label}: execute LTCG gain-harvesting at least 2 NSE trading days "
            f"before {fy_end} (T+1 delivery settlement)."
        )
    if not pf.get("taxable_income"):
        notes.append("Surcharge assumed 0% — set `taxable_income` in portfolio.yaml if total income exceeds Rs 50 lakh.")

    return TaxPlan(
        as_of=today,
        fy_label=fy_label,
        fy_end=fy_end,
        days_to_fy_end=days_to_fy_end,
        eff_stcg_rate_pct=round(eff_stcg * 100.0, 2),
        eff_ltcg_rate_pct=round(eff_ltcg * 100.0, 2),
        realised_ltcg_this_fy=round(realised_ltcg, 2),
        realised_stcg_this_fy=round(realised_stcg, 2),
        ltcg_exemption_total=round(exemption_tot, 2),
        ltcg_exemption_left=round(exemption_left, 2),
        ltcg_harvest=ltcg_harvest,
        ltcg_harvest_total_gain=round(sum(x.harvest_gain_rs for x in ltcg_harvest), 2),
        ltcg_harvest_total_net_benefit=round(sum(x.net_benefit_rs for x in ltcg_harvest), 2),
        loss_harvest=loss_harvest,
        loss_harvest_total_stcl=round(sum(x.loss_rs for x in loss_harvest if x.kind == "STCL"), 2),
        loss_harvest_total_ltcl=round(sum(x.loss_rs for x in loss_harvest if x.kind == "LTCL"), 2),
        loss_harvest_total_net_benefit=round(sum(x.net_benefit_rs for x in loss_harvest), 2),
        ltcg_cliffs=cliffs,
        raise_cash_target=round(raise_cash, 2),
        cash_raise_lots=cash_lots,
        cash_raise_total_net=round(sum(x.net_proceeds_rs for x in cash_lots), 2),
        cash_raise_total_tax=round(sum(x.est_tax_rs for x in cash_lots), 2),
        notes=notes,
    )
