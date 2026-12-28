from datetime import date

import pytest

from niveshak.analytics import tax

CFG = {"stcg_rate": 0.20, "ltcg_rate": 0.125, "ltcg_exemption": 125000, "cess": 0.04,
       "ltcg_min_holding_days": 366, "stt_delivery": 0.001, "other_costs_pct": 0.0}


def test_stcg_at_365_days_ltcg_at_366():
    st = tax.scenario("s", 100, 200, 1000, 365, CFG)
    lt = tax.scenario("l", 100, 200, 1000, 366, CFG)
    assert st.tax == pytest.approx(100000 * 0.20 * 1.04)
    assert lt.tax == pytest.approx((100000 - 125000 if 100000 > 125000 else 0) * 0.125 * 1.04)
    assert lt.tax == 0  # gain below exemption


def test_ltcg_exemption_applies_only_to_excess():
    lt = tax.scenario("l", 100, 400, 1000, 400, CFG)  # 3 lakh gain
    assert lt.tax == pytest.approx((300000 - 125000) * 0.125 * 1.04)


def test_partially_used_exemption():
    lt = tax.scenario("l", 100, 400, 1000, 400, CFG, ltcg_exemption_left=25000)
    assert lt.tax == pytest.approx((300000 - 25000) * 0.125 * 1.04)


def test_loss_has_no_tax_but_costs():
    s = tax.scenario("s", 200, 100, 10, 30, CFG)
    assert s.tax == 0 and s.costs == pytest.approx((2000 + 1000) * 0.001) and s.net_gain < -1000


def test_new_position_advice_quantifies_saving():
    scen, advice = tax.new_position_scenarios(100, 150, 4000, 200, CFG, None)
    st, lt = scen
    assert lt.net_gain > st.net_gain and "saves about Rs" in advice


def test_holding_advice_wait_for_ltcg():
    msg = tax.holding_advice("INFY", 100, 1000, date(2026, 1, 1), 1500, CFG, None, today=date(2026, 12, 1))
    assert "Waiting 32 more days" in msg


@pytest.mark.parametrize("income,rate", [(None, 0.0), (40_00_000, 0.0), (80_00_000, 0.10), (3_00_00_000, 0.15)])
def test_surcharge_slabs_capped_at_15pct(income, rate):
    assert tax.surcharge_rate(income) == rate


def test_surcharge_applied_before_cess():
    cfg = dict(CFG, surcharge=0.15)
    st = tax.scenario("s", 100, 200, 1000, 100, cfg)
    assert st.tax == pytest.approx(100000 * 0.20 * 1.15 * 1.04)


def test_leap_year_ltcg_boundary_requires_over_12_calendar_months():
    # 2028 is a leap year (366 days from 2028-01-01 to 2029-01-01 = exactly 12 months, still STCG).
    msg_eq = tax.holding_advice("INFY", 100, 1000, date(2028, 1, 1), 1500, CFG, None, today=date(2029, 1, 1))
    assert "Waiting 1 more days" in msg_eq
    msg_lt = tax.holding_advice("INFY", 100, 1000, date(2028, 1, 1), 1500, CFG, None, today=date(2029, 1, 2))
    assert "already qualifies for LTCG" in msg_lt


def test_exemption_driven_ltcg_saving_explains_exemption_vs_rate_gap():
    # Gain Rs 30,000 fits inside Rs 1.25L exemption -> LTCG tax is Rs 0; advice must explain exemption vs rate-only saving.
    scen, advice = tax.new_position_scenarios(1000, 1300, 100, 180, CFG, 125000)
    assert scen[1].tax == 0.0
    assert "LTCG tax is Rs 0" in advice and "125,000" in advice and "rate gap alone saves" in advice
