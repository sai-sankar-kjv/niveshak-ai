# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Deterministic decision engine: composite score, hard gates, rating, stop, target, horizon, sizing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from niveshak.models import Facts, Gate, Position, Rating


@dataclass
class Plan:
    composite: float
    components: dict[str, float]
    gates: list[Gate]
    rating: Rating
    rating_reasons: list[str]
    entry: float | None
    entry_zone: tuple[float, float] | None
    stop: float | None
    stop_rule: str
    target_zone: tuple[float, float] | None
    target_note: str
    reward_risk: float | None
    horizon_months: tuple[int, int]
    position: Position | None
    confidence: str
    notes: list[str] = field(default_factory=list)


def composite_score(facts: dict[str, Facts], weights: dict, adjustments: dict[str, float], max_adj: float):
    comps = {}
    for dim, f in facts.items():
        adj = max(-max_adj, min(max_adj, adjustments.get(dim, 0.0)))
        comps[dim] = round(max(0.0, min(100.0, f.score + adj)), 1)
    total = sum(weights.get(d, 0) for d in comps) or 1
    return round(sum(comps[d] * weights.get(d, 0) for d in comps) / total, 1), comps


GOVERNANCE_GATES = ("Promoter pledge", "Adverse regulatory/auditor events (90d)")
CAP_GATES = ("Liquidity", "Trading series (surveillance)", "Circuit price band", "Price history (IPO)")


def reclassify_v2(gates: list[Gate]) -> list[Gate]:
    """momentum_v2: governance gates veto (missing-data caps stay caps), liquidity/surveillance/circuit bands cap,
    and financial/forensic/trend/ASM-I/IPO-lockin gates become flags that halve position size."""
    out = []
    for g in gates:
        if g.name in GOVERNANCE_GATES:
            effect = g.effect if g.effect == "cap_watchlist" else "veto"
        elif g.name in CAP_GATES or (g.name == "Surveillance (ASM/GSM/ESM)" and g.effect == "cap_watchlist"):
            effect = "cap_watchlist"
        else:
            effect = "flag"
        out.append(g.model_copy(update={"effect": effect}))
    return out


def evaluate_gates(fund: Facts, tech: Facts, macro: Facts, cfg: dict) -> list[Gate]:
    g = cfg
    fm, tm, mm = fund.metrics, tech.metrics, macro.metrics
    gates: list[Gate] = []
    pledge = fm.get("promoter_pledged_pct")
    if pledge is None and not g.get("allow_missing_pledge", False):
        gates.append(Gate(name="Promoter pledge", passed=False, effect="cap_watchlist",
                          detail="promoter pledge data unavailable (cannot clear governance gate)"))
    else:
        gates.append(Gate(name="Promoter pledge", passed=pledge is None or pledge <= g["max_pledge_pct"],
                          detail=f"{pledge}% of promoter holding pledged (max {g['max_pledge_pct']}%)"))
    ocf = fm.get("ocf_3y_cr")
    if not fm.get("is_financial"):
        gates.append(Gate(name="Operating cash flow", passed=ocf is None or ocf >= 0,
                          detail=f"cumulative 3y OCF Rs {ocf} Cr"))
        de = fm.get("debt_to_equity")
        gates.append(Gate(name="Leverage", passed=de is None or de <= g["max_debt_to_equity"],
                          detail=f"debt/equity {de} (max {g['max_debt_to_equity']})"))
        ic = fm.get("interest_cover")
        net_debt = fm.get("net_debt_cr")
        # Net-cash companies with minimal borrowings (typically Ind AS 116 leases) have no debt-solvency risk.
        ic_exempt = bool(
            fm.get("debt_free")
            or (net_debt is not None and net_debt <= 0 and de is not None and de <= 0.2)
        )
        if fm.get("debt_free"):
            ic_detail = "debt-free"
        elif ic_exempt:
            ic_detail = f"net cash (Rs {abs(net_debt):,.0f} Cr, D/E {de}; interest cover {ic}x not binding)"
        else:
            ic_detail = f"{ic}x (min {g['min_interest_cover']}x)"
        gates.append(Gate(name="Interest cover", passed=ic_exempt or ic is None or ic >= g["min_interest_cover"],
                          detail=ic_detail))
        severe = fm.get("forensic_severe") or []
        gates.append(Gate(name="Cash & balance-sheet quality", passed=len(severe) < g.get("max_forensic_severe", 2),
                          effect="cap_watchlist", detail="; ".join(severe) if severe else "no severe forensic flags"))
    adverse = mm.get("adverse_events") or []
    if mm.get("announcements_missing") and not g.get("allow_missing_announcements", False):
        gates.append(Gate(name="Adverse regulatory/auditor events (90d)", passed=False, effect="cap_watchlist",
                          detail="exchange announcements unavailable (cannot clear governance gate)"))
    else:
        gates.append(Gate(name="Adverse regulatory/auditor events (90d)", passed=not adverse,
                          detail="; ".join(adverse)[:300] if adverse else "none detected"))
    stage = tm.get("trend_stage")
    if stage is None and tm.get("short_history_ipo"):
        gates.append(Gate(
            name="Price history (IPO)",
            passed=False,
            effect="cap_watchlist",
            detail=f"recent IPO with {tm.get('bars_count')} daily bars (min 60 for technicals / 253 for momentum)",
        ))
        gates.append(Gate(name="Trend (not Stage 4)", passed=True, effect="cap_watchlist",
                          detail="Unavailable (recent IPO <60 bars)"))
    else:
        gates.append(Gate(name="Trend (not Stage 4)", passed=stage != 4, effect="cap_watchlist",
                          detail=f"Stage {stage}; price vs falling 200-DMA" if stage == 4 else f"Stage {stage}"))
    adtv = tm.get("avg_traded_value_cr_20d")
    gates.append(Gate(name="Liquidity", passed=adtv is None or adtv >= g["min_avg_traded_value_cr"],
                      effect="cap_watchlist",
                      detail=f"20-day avg traded value Rs {adtv} Cr (min {g['min_avg_traded_value_cr']})"))
    series = tm.get("trading_series")
    if series and series != "EQ":
        gates.append(Gate(name="Trading series (surveillance)", passed=False, effect="cap_watchlist",
                          detail=f"NSE {series} series (trade-to-trade / surveillance)"))
    # NSE ASM / GSM / ESM surveillance lists: GSM, ESM, or ASM Stage II/III/IV cap BUY; ASM Stage I halves size.
    surv_flags = tm.get("surveillance_flags") or []
    if surv_flags:
        from niveshak.data.providers.nse import is_hard_surveillance

        hard_surv = is_hard_surveillance({
            "asm_stage": tm.get("asm_stage"),
            "gsm": tm.get("gsm"),
            "esm": tm.get("esm"),
            "flags": surv_flags,
        })
        gates.append(Gate(
            name="Surveillance (ASM/GSM/ESM)",
            passed=False,
            effect="cap_watchlist" if hard_surv else "flag",
            detail=", ".join(surv_flags),
        ))
    band = tm.get("circuit_band_pct")
    min_band = g.get("min_circuit_band_pct", 5)
    if band is not None and band <= min_band:
        gates.append(Gate(
            name="Circuit price band",
            passed=False,
            effect="cap_watchlist",
            detail=f"tight {band:g}% daily circuit band (stop-loss execution risk <= {min_band}%)",
        ))
    if tm.get("ipo_lockin_cliff"):
        gates.append(Gate(
            name="IPO lock-in cliff",
            passed=False,
            effect="flag",
            detail=(
                f"{tm.get('next_ipo_lockin_label')} lock-in expires in {tm.get('next_ipo_lockin_days')} days "
                f"({tm.get('next_ipo_lockin_date')})"
            ),
        ))
    return gates


def stop_loss(price: float, tm: dict, rcfg: dict) -> tuple[float, str]:
    """Tighter (higher) of the 200-DMA rule and swing-low minus 1 weekly ATR, kept within [min%, max%] below price."""
    lo = price * (1 - rcfg["max_stop_pct"] / 100)
    hi = price * (1 - rcfg["min_stop_pct"] / 100)
    cands = []
    if tm.get("sma200") and tm["sma200"] < price:
        cands.append((tm["sma200"], "trailing weekly close below 200-DMA (level drifts with the 200-DMA)"))
    if tm.get("swing_low_weekly") and tm.get("atr_weekly") and tm["swing_low_weekly"] - tm["atr_weekly"] < price:
        cands.append((tm["swing_low_weekly"] - tm["atr_weekly"], "weekly close below last swing low minus 1 weekly ATR"))
    valid = [(p, r) for p, r in cands if lo <= p <= hi]
    if valid:
        p, r = max(valid)
        return round(p, 2), r
    if any(p > hi for p, _ in cands):
        return round(hi, 2), f"minimum {rcfg['min_stop_pct']}% stop (technical levels too close)"
    return round(lo, 2), f"maximum {rcfg['max_stop_pct']}% stop (technical levels too far)"


def target_zone(price: float, fm: dict, tm: dict) -> tuple[tuple[float, float] | None, str]:
    """Fair value assumes only a partial re-rating towards the 5y median P/E (halfway when cheap),
    applied to 1-year forward EPS. The first target is the nearer of that and the 52-week high."""
    eps, g = fm.get("eps_ttm"), fm.get("eps_cagr_3y")
    pe, median_pe, p75 = fm.get("pe"), fm.get("median_pe_5y"), fm.get("pe_p75_5y")
    # Guard against corporate-action / demerger share-count mismatch between raw EPS and Screener P/E (e.g. VAML).
    if eps and eps > 0 and pe and pe > 0 and abs(price / eps - pe) / pe > 0.35:
        eps = price / pe
    fair_lo = fair_hi = None
    capped_g = min(max(g or 0.0, 0.0), 25.0)
    if eps and eps > 0 and median_pe:
        fwd = eps * (1 + capped_g / 100)
        if pe and pe < median_pe:
            lo_pe, hi_pe = (pe + median_pe) / 2, median_pe
        else:
            lo_pe, hi_pe = median_pe, p75 or median_pe * 1.15
        fair_lo, fair_hi = lo_pe * fwd, hi_pe * fwd
    hi52 = tm.get("high_52w")
    # A 52-week high within 10% is a likely breakout level in an uptrend, not a target.
    cands = [x for x, min_up in ((fair_lo, 1.05), (hi52, 1.10)) if x and x > price * min_up]
    hurdles = [r for r in (tm.get("resistance_levels") or []) if r > price * 1.01]
    if cands:
        low = min(cands)
        high = max([x for x in (fair_hi, hi52) if x] + [low * 1.1])
        note = (
            f"partial re-rating fair value {fair_lo:.0f}-{fair_hi:.0f} (P/E {lo_pe:.1f}-{hi_pe:.1f} x forward EPS "
            f"{fwd:.1f} = TTM EPS {eps:g} x {1 + capped_g / 100:.2f}, growth capped at 25%)"
            if fair_lo
            else "valuation history unavailable; 52-week high only"
        )
        if hurdles:
            note += f"; overhead resistance at {', '.join(f'{r:.0f}' for r in hurdles)}"
        return (round(low, 2), round(high, 2)), note
    if fair_lo:
        return None, f"no upside to fair value ({fair_lo:.0f}-{fair_hi:.0f}) or 52-week high: valuation stretched"
    return None, "insufficient data for a target"


def horizon(price: float, target: tuple[float, float] | None, fm: dict, stage: int | None) -> tuple[int, int]:
    if not target:
        return (6, 18)
    need = target[0] / price - 1
    # Expected annual drift: earnings growth, floored at 12% (re-rating + market return), capped at 30%.
    drift = min(max((fm.get("eps_cagr_3y") or 0) / 100, 0.12), 0.30)
    if stage == 2:
        drift *= 1.3
    months = 12 * need / drift
    lo = int(max(3, min(24, round(months * 0.6))))
    hi = int(max(lo, min(24, round(months * 1.4))))
    return lo, hi


def size_position(
    entry: float, stop: float, rcfg: dict, capital: float, sector_exposure: float, liquidity_ok: bool
) -> Position:
    risk_amt = capital * rcfg["risk_per_position_pct"] / 100
    per_share = entry - stop
    qty = math.floor(risk_amt / per_share) if per_share > 0 else 0
    notes = []
    max_amt = capital * rcfg["max_position_pct"] / 100
    if qty * entry > max_amt:
        qty = math.floor(max_amt / entry)
        notes.append(f"capped at {rcfg['max_position_pct']}% of capital")
    sector_room = capital * rcfg["max_sector_pct"] / 100 - sector_exposure
    if qty * entry > sector_room:
        qty = max(0, math.floor(sector_room / entry))
        notes.append(f"limited by {rcfg['max_sector_pct']}% sector cap (existing exposure Rs {sector_exposure:,.0f})")
    if not liquidity_ok:
        qty //= 2
        notes.append("halved for low liquidity")
    amount = qty * entry
    return Position(qty=qty, amount=round(amount, 2), pct_capital=round(amount / capital * 100, 2),
                    risk_amount=round(qty * per_share, 2), note="; ".join(notes))


def decide_v2(facts: dict[str, Facts], settings: dict, capital: float, sector_exposure: float = 0.0,
              data_warnings: int = 0, adjustments: dict[str, float] | None = None) -> Plan:
    """BUY = 12-1 momentum in the top (100 - momentum_pct_min)% of the reference universe with positive relative
    strength and no governance veto. Chosen on 2019-22 and validated on 2023-26 (benchmarks/backtest_v2.py)."""
    fund, tech, mac = facts["fundamental"], facts["technical"], facts["macro_news"]
    tm, fm = tech.metrics, fund.metrics
    # Composite is context only in v2 (LLM adjustments shown, never change the rating).
    composite, comps = composite_score(facts, settings["weights"], adjustments or {}, settings["llm"].get("max_adjustment", 5))
    gates = reclassify_v2(evaluate_gates(fund, tech, mac, settings["gates"]))
    price, r = tm["price"], settings["ratings"]
    mp, rs = tm.get("momentum_pct_rank"), tm.get("mansfield_rs")
    reasons: list[str] = []
    if any(not g.passed and g.effect == "veto" for g in gates):
        rating = Rating.AVOID
        reasons += [f"governance veto: {g.name} ({g.detail})" for g in gates if not g.passed and g.effect == "veto"]
    elif mp is None:
        rating = Rating.WATCHLIST
        reasons.append("momentum percentile unavailable (universe data missing)")
    elif mp >= r.get("momentum_pct_min", 80) and (rs or 0) > 0:
        rating = Rating.BUY
    else:
        rating = Rating.WATCHLIST
        reasons.append(f"momentum percentile {mp:.0f} (needs >= {r.get('momentum_pct_min', 80)}) / Mansfield RS {rs}")
    if rating == Rating.BUY and any(not g.passed and g.effect == "cap_watchlist" for g in gates):
        rating = Rating.WATCHLIST
        reasons += [f"gate failed: {g.name} ({g.detail})" for g in gates if not g.passed and g.effect == "cap_watchlist"]

    # Promoted Loop-3 shadow-challenger rules (opt-in via `niveshak promote <id>`, inactive unless set in settings.yaml)
    if rating == Rating.BUY:
        min_vam = r.get("min_vol_adj_momentum")
        max_vol = r.get("max_annualized_vol_pct")
        vam, ann_vol = tm.get("vol_adj_momentum"), tm.get("annualized_vol_pct")
        if min_vam is not None and vam is not None and vam < float(min_vam):
            rating = Rating.WATCHLIST
            reasons.append(f"promoted rule: vol-adj momentum {vam} < {min_vam}")
        elif max_vol is not None and ann_vol is not None and ann_vol > float(max_vol):
            rating = Rating.WATCHLIST
            reasons.append(f"promoted rule: annualized volatility {ann_vol}% > {max_vol}%")
    if rating == Rating.BUY and r.get("pause_buy_in_bear"):
        reg_low = str(mac.metrics.get("market_regime") or "").lower()
        if reg_low.startswith("bear"):
            rating = Rating.WATCHLIST
            reasons.append("promoted rule: new BUYs paused during bear market regime")
    if rating == Rating.BUY:
        min_deliv = r.get("min_delivery_pct")
        deliv = tm.get("delivery_pct")
        if min_deliv is not None and deliv is not None and deliv < float(min_deliv):
            rating = Rating.WATCHLIST
            reasons.append(f"promoted rule: NSE delivery {deliv}% < {min_deliv}%")
        elif r.get("strict_microstructure") and (tm.get("surveillance_flags") or tm.get("ipo_lockin_cliff")):
            rating = Rating.WATCHLIST
            reasons.append("promoted rule: strict microstructure filter (ASM/surveillance or IPO lock-in cliff)")

    stop, stop_rule = stop_loss(price, tm, settings["risk"])
    tz, tz_note = target_zone(price, fm, tm)
    atr_w = tm.get("atr_weekly") or 0
    entry_zone = (round(max(stop, price - atr_w), 2), price) if rating == Rating.BUY else None
    rr = round((tz[0] - price) / (price - stop), 2) if tz and price > stop else None
    flags = [g for g in gates if not g.passed and g.effect == "flag"]
    gaps = len(fund.data_gaps) + len(tech.data_gaps) + len(mac.data_gaps)
    issues = gaps + data_warnings
    confidence = "high" if issues == 0 else "medium" if issues <= 2 else "low"
    position = None
    if rating == Rating.BUY and price > stop:
        liquidity_ok = all(g.passed for g in gates if g.name == "Liquidity")
        position = size_position(price, stop, settings["risk"], capital, sector_exposure, liquidity_ok)
        if flags:
            position = position.model_copy(update={
                "qty": position.qty // 2, "amount": round(position.qty // 2 * price, 2),
                "pct_capital": round(position.qty // 2 * price / capital * 100, 2),
                "risk_amount": round(position.qty // 2 * (price - stop), 2),
                "note": "; ".join(filter(None, [position.note, "halved for risk flags: " + ", ".join(g.name for g in flags)]))})
    if not tz:
        tz_note += "; momentum position: exit on the stop or review at the 6-month horizon"
    bh = r.get("buy_horizon_months")
    horiz = (int(bh[0]), int(bh[1])) if isinstance(bh, (list, tuple)) and len(bh) == 2 else (6, 12)
    return Plan(
        composite=composite, components=comps, gates=gates, rating=rating, rating_reasons=reasons,
        entry=price, entry_zone=entry_zone, stop=stop, stop_rule=stop_rule, target_zone=tz, target_note=tz_note,
        reward_risk=rr, horizon_months=horiz, position=position, confidence=confidence,
    )


def decide(
    facts: dict[str, Facts],
    adjustments: dict[str, float],
    settings: dict,
    capital: float,
    sector_exposure: float = 0.0,
    data_warnings: int = 0,
) -> Plan:
    if settings["ratings"].get("mode", "legacy") == "momentum_v2":
        return decide_v2(facts, settings, capital, sector_exposure, data_warnings, adjustments)
    fund, tech, mac = facts["fundamental"], facts["technical"], facts["macro_news"]
    tm, fm = tech.metrics, fund.metrics
    composite, comps = composite_score(facts, settings["weights"], adjustments, settings["llm"].get("max_adjustment", 5))
    gates = evaluate_gates(fund, tech, mac, settings["gates"])
    price = tm["price"]
    stage = tm.get("trend_stage")

    stop, stop_rule = stop_loss(price, tm, settings["risk"])
    tz, tz_note = target_zone(price, fm, tm)
    ez = tuple(tm["entry_zone"]) if tm.get("entry_zone") else None
    # Planned entry: current price if inside the zone, zone floor for breakouts, zone top if extended.
    entry = price if not ez else (ez[0] if price < ez[0] else min(price, ez[1]))
    rr = None
    if tz and entry > stop:
        rr = round((tz[0] - entry) / (entry - stop), 2)

    r = settings["ratings"]
    reasons = []
    if composite >= r["buy"] and stage == 2:
        rating = Rating.BUY
    elif composite >= r["accumulate"]:
        rating = Rating.ACCUMULATE
    elif composite >= r["watchlist"]:
        rating = Rating.WATCHLIST
    else:
        rating = Rating.AVOID
        reasons.append(f"composite score {composite} below {r['watchlist']}")
    if composite >= r["buy"] and stage != 2:
        reasons.append("score qualifies for BUY but trend is not Stage 2")

    order = [Rating.BUY, Rating.ACCUMULATE, Rating.WATCHLIST, Rating.AVOID]

    def cap(to: Rating, why: str):
        nonlocal rating
        if order.index(rating) < order.index(to):
            rating = to
            reasons.append(why)

    for gt in gates:
        if not gt.passed:
            cap(Rating.AVOID if gt.effect == "veto" else Rating.WATCHLIST, f"gate failed: {gt.name} ({gt.detail})")
    if rr is None:
        cap(Rating.WATCHLIST, f"no reward:risk computable ({tz_note})")
    elif rr < settings["gates"]["min_reward_risk"]:
        cap(Rating.WATCHLIST, f"reward:risk {rr} below {settings['gates']['min_reward_risk']}")

    gaps = len(fund.data_gaps) + len(tech.data_gaps) + len(mac.data_gaps)
    issues = gaps + data_warnings
    confidence = "high" if issues == 0 else "medium" if issues <= 2 else "low"

    liquidity_ok = all(g.passed for g in gates if g.name == "Liquidity")
    position = None
    if rating in (Rating.BUY, Rating.ACCUMULATE) and entry > stop:
        position = size_position(entry, stop, settings["risk"], capital, sector_exposure, liquidity_ok)
        if rating == Rating.ACCUMULATE:
            position.note = "; ".join(filter(None, ["build in 2-3 tranches on dips into entry zone", position.note]))

    return Plan(
        composite=composite,
        components=comps,
        gates=gates,
        rating=rating,
        rating_reasons=reasons,
        entry=round(entry, 2),
        entry_zone=ez,
        stop=stop,
        stop_rule=stop_rule,
        target_zone=tz,
        target_note=tz_note,
        reward_risk=rr,
        horizon_months=horizon(price, tz, fm, stage),
        position=position,
        confidence=confidence,
    )
