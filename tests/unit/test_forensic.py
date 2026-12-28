import json

import pandas as pd

from niveshak.analytics import forensic, fundamentals, risk
from niveshak.config import get_settings
from niveshak.data.providers import screener
from niveshak.models import Facts, Instrument

S = get_settings()


def load(fixtures, sym):
    d = screener.parse_company((fixtures / f"screener_{sym}.html").read_text())
    d["tables"]["other_assets"] = screener.parse_schedule(json.loads((fixtures / f"screener_sched_{sym}.json").read_text()))
    return d


def test_schedule_parser(fixtures):
    df = screener.parse_schedule(json.loads((fixtures / "screener_sched_TCS.json").read_text()))
    assert {"Inventories", "Trade receivables", "Cash Equivalents"} <= set(df.index)
    assert df.loc["Trade receivables", "Mar 2026"] == 67714


def test_lodha_blind_spot_is_caught(fixtures):
    m, red, severe = forensic.analyze(load(fixtures, "LODHA"), S["forensic"])
    assert m["ocf_to_pat_latest"] < 0.5
    assert m["net_debt_cr"] > m["net_debt_prev_cr"]
    assert len(severe) >= 2, (m, red)


def test_lodha_capped_below_buy(fixtures):
    inst = Instrument(symbol="LODHA", industry="Realty")
    ff = fundamentals.analyze(load(fixtures, "LODHA"), inst, None, {"promoter_pledged_pct": 0.0}, S["forensic"])
    gate = [g for g in risk.evaluate_gates(ff, Facts(dimension="technical", score=90, metrics={"trend_stage": 2}),
                                          Facts(dimension="macro_news", score=60, metrics={}), S["gates"])
            if g.name == "Cash & balance-sheet quality"][0]
    assert not gate.passed and gate.effect == "cap_watchlist"
    assert ff.score_breakdown["quality_cash"] <= 3


def test_tcs_is_clean(fixtures):
    m, red, severe = forensic.analyze(load(fixtures, "TCS"), S["forensic"])
    assert severe == [] and m["ocf_to_pat_latest"] > 0.8


def test_other_income_and_contingent_flags():
    pl = pd.DataFrame({"Mar 2026": [100, 50, 60], "TTM": [100, 50, 60]},
                      index=["Net Profit", "Other Income", "Profit before tax"])
    bs = pd.DataFrame({"Mar 2025": [10, 90, 0], "Mar 2026": [10, 90, 0]}, index=["Equity Capital", "Reserves", "Borrowings"])
    fund = {"tables": {"profit_loss": pl, "balance_sheet": bs}, "cons": ["Contingent liabilities of Rs.80 Cr."]}
    m, red, _ = forensic.analyze(fund, S["forensic"])
    assert m["other_income_pct_pbt"] > 30 and m["contingent_pct_networth"] == 80
    assert any("other income" in r for r in red) and any("contingent" in r for r in red)


def test_missing_cash_column_does_not_fake_net_debt_spike_and_loss_cash_burn_flagged():
    pl = pd.DataFrame({"Mar 2026": [-500]}, index=["Net Profit"])
    cf = pd.DataFrame({"Mar 2026": [-800]}, index=["Cash from Operating Activity"])
    bs = pd.DataFrame({"Mar 2026": [100, 900, 1000], "Sep 2026": [100, 900, 1000]},
                      index=["Equity Capital", "Reserves", "Borrowings"])
    # Cash present only in Mar 2026, missing in Sep 2026: must NOT treat Sep 2026 cash as 0.
    oa = pd.DataFrame({"Mar 2026": [900]}, index=["Cash Equivalents"])
    m, red, severe = forensic.analyze({"tables": {"profit_loss": pl, "cash_flow": cf, "balance_sheet": bs, "other_assets": oa}},
                                      S["forensic"])
    assert "net_debt_cr" not in m
    assert any("negative latest-year operating cash flow" in r for r in red) and severe


def test_ccc_red_flag_includes_debtor_inventory_payable_breakdown():
    ratios = pd.DataFrame(
        {
            "Mar 2023": [6.0, 67.0, 308.0, -234.0],
            "Mar 2024": [9.0, 100.0, 262.0, -153.0],
            "Mar 2025": [8.0, 87.0, 190.0, -94.0],
            "Mar 2026": [9.0, 103.0, 204.0, -93.0],
        },
        index=["Debtor Days", "Inventory Days", "Days Payable", "Cash Conversion Cycle"],
    )
    m, red, _ = forensic.analyze({"tables": {"ratios": ratios}}, S["forensic"])
    assert m["working_capital_days_change_3y"] == 141.0
    assert m["debtor_days_change_3y"] == 3.0
    assert m["inventory_days_change_3y"] == 36.0
    assert m["payable_days_change_3y"] == -104.0
    assert any("debtors +3d, inventory +36d, payables -104d" in r for r in red)
