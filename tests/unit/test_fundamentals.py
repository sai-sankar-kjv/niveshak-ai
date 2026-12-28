import pandas as pd
import pytest

from niveshak.analytics import fundamentals as fa
from niveshak.data.providers import screener
from niveshak.models import Instrument


def test_cagr_and_yoy():
    s = pd.Series([100, 110, 121, 133.1], index=["Mar 2023", "Mar 2024", "Mar 2025", "Mar 2026"])
    assert fa.cagr(s, 3) == pytest.approx(10.0)
    assert fa.cagr(pd.Series([-5, 10, 20, 30]), 3) is None
    q = pd.Series([10, 10, 10, 10, 12])
    assert fa.yoy(q) == pytest.approx(20.0)


def test_tcs_from_fixture(fixtures):
    d = screener.parse_company((fixtures / "screener_TCS.html").read_text())
    f = fa.analyze(d, Instrument(symbol="TCS", industry="Information Technology"),
                   pd.DataFrame({"promoter_pct": [72.0, 71.9, 71.8, 71.8, 71.77]}), {"promoter_pledged_pct": 0.0})
    m = f.metrics
    assert not m["is_financial"]
    assert m["debt_to_equity"] is not None and m["ocf_to_pat_3y"] > 0.5
    assert m["fcf_to_pat_3y"] is not None and m["fcf_to_pat_latest"] is not None and m["fcf_yield_pct"] is not None
    assert m["cagr_5y_base_period"] == "Mar 2021"
    assert any("COVID-affected base" in s for s in f.signals)
    assert m["sales_cagr_3y"] is not None and m["eps_cagr_3y"] is not None
    assert m["promoter_change_4q_pp"] == pytest.approx(-0.23)
    assert 0 <= f.score <= 100


def test_bank_profile_uses_bank_metrics(fixtures):
    d = screener.parse_company((fixtures / "screener_HDFCBANK.html").read_text())
    f = fa.analyze(d, Instrument(symbol="HDFCBANK", industry="Financial Services"), None, None)
    assert f.metrics["is_financial"] and "debt_to_equity" not in f.metrics
    assert "quality_asset" in f.score_breakdown
    assert any("shareholding" in g for g in f.data_gaps) and any("pledge" in g for g in f.data_gaps)


def test_missing_fundamentals_does_not_crash():
    f = fa.analyze(None, Instrument(symbol="X"), None, None)
    assert f.data_gaps and 0 <= f.score <= 100


def test_non_lender_financial_services_uses_standard_profile_and_guards_negative_pb():
    q = pd.DataFrame({"Mar 2026": [100, 40, 30]}, index=["Sales", "Operating Profit", "Net Profit"])
    bs = pd.DataFrame({"Mar 2026": [10, 90, 0]}, index=["Equity Capital", "Reserves", "Borrowings"])
    fund = {"top_ratios": {"price": 500.0, "book_value": -12.0, "roe": 25.0}, "tables": {"quarters": q, "balance_sheet": bs}}
    f = fa.analyze(fund, Instrument(symbol="BSE", industry="Financial Services"), None, {"promoter_pledged_pct": 0.0})
    assert not f.metrics["is_financial"] and f.metrics["pb"] is None
    assert any("negative book value" in r for r in f.red_flags)


def test_short_pe_history_suppresses_median_pe_5y_and_net_cash_exempts_lease_interest_cover():
    short_pe = pd.Series([110.0, 102.0, 94.6], index=pd.date_range("2025-09-19", periods=3, freq="W-FRI"))
    q = pd.DataFrame({"Sep 2026": [537.0, -196.0, -182.0]}, index=["Sales", "Operating Profit", "Net Profit"])
    pl = pd.DataFrame(
        {"Mar 2026": [1556.0, 12.0, -175.0, -235.0], "TTM": [1874.0, 13.0, -380.0, -457.0]},
        index=["Sales", "Interest", "Profit before tax", "Net Profit"],
    )
    bs = pd.DataFrame(
        {"Mar 2026": [146.0, 1997.0, 136.0], "Sep 2026": [148.0, 1832.0, 142.0]},
        index=["Equity Capital", "Reserves", "Borrowings"],
    )
    oa = pd.DataFrame({"Mar 2026": [532.0], "Sep 2026": [514.0]}, index=["Cash Equivalents"])
    fund = {
        "top_ratios": {"price": 202.0, "pe": None, "book_value": 12.8, "roe": -12.0, "roce": -7.8},
        "valuation": {"pe_series": short_pe, "median_pe": 94.6},
        "tables": {"quarters": q, "profit_loss": pl, "balance_sheet": bs, "other_assets": oa},
    }
    f = fa.analyze(fund, Instrument(symbol="URBANCO", industry="Consumer Services"), None, {"promoter_pledged_pct": 0.0})
    assert f.metrics["median_pe_5y"] is None
    assert "5-year P/E history unavailable" in f.data_gaps
    assert f.metrics["net_debt_cr"] == -372.0 and f.metrics["debt_to_equity"] < 0.2
    assert f.score_breakdown["balance_sheet"] == 15.0  # full points despite negative lease interest cover

    long_pe = pd.Series([30.0] * 25, index=pd.date_range("2025-01-03", periods=25, freq="W-FRI"))
    fund["valuation"] = {"pe_series": long_pe, "median_pe": 30.0}
    f_long = fa.analyze(fund, Instrument(symbol="URBANCO", industry="Consumer Services"), None, {"promoter_pledged_pct": 0.0})
    assert f_long.metrics["median_pe_5y"] == 30.0 and "5-year P/E history unavailable" not in f_long.data_gaps
