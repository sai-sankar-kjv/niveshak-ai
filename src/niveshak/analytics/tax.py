# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Indian capital-gains tax for listed equity (STT paid), Income-tax Act 2025 s.196 / s.198
(formerly 111A / 112A). Surcharge applies when taxable_income is provided; cess applies. Figures are estimates."""

from __future__ import annotations

import calendar
from datetime import date, timedelta

from niveshak.models import TaxScenario


def surcharge_rate(taxable_income: float | None) -> float:
    """Surcharge on STCG/LTCG of listed equity: 10% above Rs 50 lakh total income, 15% above Rs 1 crore (capped)."""
    if not taxable_income or taxable_income <= 50_00_000:
        return 0.0
    return 0.10 if taxable_income <= 1_00_00_000 else 0.15


def is_long_term(holding_days: int, cfg: dict) -> bool:
    return holding_days >= cfg.get("ltcg_min_holding_days", 366)


def ltcg_qualifies_date(buy_date: date) -> date:
    """First date on which a holding exceeds 12 calendar months (handles leap years accurately)."""
    y = buy_date.year + 1
    day = min(buy_date.day, calendar.monthrange(y, buy_date.month)[1])
    return date(y, buy_date.month, day) + timedelta(days=1)


def scenario(
    label: str,
    entry: float,
    exit_: float,
    qty: int,
    holding_days: int,
    cfg: dict,
    ltcg_exemption_left: float | None = None,
) -> TaxScenario:
    buy_val, sell_val = entry * qty, exit_ * qty
    stt = (buy_val + sell_val) * cfg.get("stt_delivery", 0.001)
    other = (buy_val + sell_val) / 2 * cfg.get("other_costs_pct", 0.0006)
    gross = sell_val - buy_val
    taxable = gross - other  # transfer expenses deductible; STT is not
    cess = (1 + cfg.get("surcharge", 0.0)) * (1 + cfg.get("cess", 0.04))
    if taxable <= 0:
        tax = 0.0
    elif is_long_term(holding_days, cfg):
        exempt = cfg.get("ltcg_exemption", 125000) if ltcg_exemption_left is None else ltcg_exemption_left
        tax = max(0.0, taxable - max(exempt, 0)) * cfg.get("ltcg_rate", 0.125) * cess
    else:
        tax = taxable * cfg.get("stcg_rate", 0.20) * cess
    net = gross - stt - other - tax
    return TaxScenario(
        label=label,
        holding_days=holding_days,
        gross_gain=round(gross, 2),
        tax=round(tax, 2),
        costs=round(stt + other, 2),
        net_gain=round(net, 2),
        net_return_pct=round(net / buy_val * 100, 2) if buy_val else 0.0,
    )


def new_position_scenarios(
    entry: float, target: float, qty: int, horizon_days: int, cfg: dict, exemption_left: float | None
) -> tuple[list[TaxScenario], str]:
    """Compare booking at target within the horizon vs holding past the 12-month LTCG threshold."""
    if qty <= 0 or target <= entry:
        return [], ""
    lt_days = cfg.get("ltcg_min_holding_days", 366)
    st_days = min(horizon_days, lt_days - 1)
    st = scenario(f"Exit at target in ~{st_days // 30} months (STCG)", entry, target, qty, st_days, cfg, exemption_left)
    lt = scenario(f"Exit at target after {lt_days} days (LTCG)", entry, target, qty, lt_days, cfg, exemption_left)
    lt_no_exempt = scenario("lt_no_exempt", entry, target, qty, lt_days, cfg, ltcg_exemption_left=0.0)
    saving = lt.net_gain - st.net_gain
    rate_saving = max(0.0, st.tax - lt_no_exempt.tax)
    exempt_avail = cfg.get("ltcg_exemption", 125000) if exemption_left is None else max(exemption_left, 0.0)
    # Break-even: how much the price could fall while waiting before the tax saving is wiped out.
    cushion = saving / (target * qty) * 100 if target * qty else 0
    if lt.tax == 0 and st.tax > 0:
        reason = (
            f"LTCG tax is Rs 0 because the gain fits inside the remaining Rs {exempt_avail:,.0f} annual LTCG exemption; "
            f"if that exemption is already used elsewhere this FY, the 12.5% vs 20% rate gap alone saves about "
            f"Rs {rate_saving:,.0f}"
        )
    elif exempt_avail > 0:
        reason = f"LTCG 12.5% above the remaining Rs {exempt_avail:,.0f} annual exemption vs STCG 20%"
    else:
        reason = "LTCG 12.5% vs STCG 20% with annual LTCG exemption already exhausted"
    if horizon_days >= lt_days:
        return [st, lt], (f"Expected horizon exceeds 12 months, so gains would normally be LTCG ({reason}). "
                          f"An early exit before day {lt_days} would cost about Rs {saving:,.0f} more in tax.")
    advice = (
        f"If the target is reached before 12 months, holding past day {lt_days} saves about Rs {saving:,.0f} in tax "
        f"({reason}), equal to a {cushion:.1f}% price cushion. Trail the stop instead of booking early "
        f"unless the price gives back more than that or the thesis breaks."
    )
    return [st, lt], advice


def holding_advice(
    symbol: str, qty: int, avg_cost: float, buy_date: date, price: float, cfg: dict, exemption_left: float | None,
    today: date | None = None,
) -> str:
    today = today or date.today()
    held = (today - buy_date).days
    qualifies_on = ltcg_qualifies_date(buy_date)
    long_term = today >= qualifies_on
    lt_days = (qualifies_on - buy_date).days
    gain = (price - avg_cost) * qty
    if gain <= 0:
        return (f"Existing holding of {qty} {symbol} is at an unrealised loss of Rs {-gain:,.0f}; booking it "
                f"would create a {'long' if long_term else 'short'}-term capital loss that can offset gains.")
    if long_term:
        return f"Existing holding ({held} days) already qualifies for LTCG; unrealised gain Rs {gain:,.0f}."
    wait = (qualifies_on - today).days
    st = scenario("now", avg_cost, price, qty, min(held, cfg.get("ltcg_min_holding_days", 366) - 1), cfg, exemption_left)
    lt = scenario("ltcg", avg_cost, price, qty, max(lt_days, cfg.get("ltcg_min_holding_days", 366)), cfg, exemption_left)
    return (f"Existing holding of {qty} {symbol}, held {held} days, has an unrealised gain of Rs {gain:,.0f}. "
            f"Selling now incurs STCG of about Rs {st.tax:,.0f}. Waiting {wait} more days for LTCG would cut the tax "
            f"to about Rs {lt.tax:,.0f}, a saving of Rs {st.tax - lt.tax:,.0f}.")
