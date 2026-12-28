import json
from datetime import date

from niveshak.data.providers import macro, news, nse, screener


def test_screener_parses_core_tables(fixtures):
    d = screener.parse_company((fixtures / "screener_TCS.html").read_text())
    assert d["name"].startswith("Tata Consultancy")
    assert d["top_ratios"]["roe"] > 0 and d["top_ratios"]["pe"] > 0 and d["top_ratios"]["high_52w"]
    q = d["tables"]["quarters"]
    assert q.shape[1] >= 8 and {"Sales", "Net Profit", "EPS in Rs"} <= set(q.index)
    assert "Raw PDF" not in q.index
    assert {"Cash from Operating Activity", "Free Cash Flow"} <= set(d["tables"]["cash_flow"].index)
    assert "Borrowings" in d["tables"]["balance_sheet"].index
    assert "Promoters" in d["tables"]["shareholding_quarterly"].index
    assert d["company_id"] == "3365"


def test_screener_bank_layout(fixtures):
    d = screener.parse_company((fixtures / "screener_HDFCBANK.html").read_text())
    q = d["tables"]["quarters"]
    assert {"Revenue", "Financing Profit", "Gross NPA %"} <= set(q.index)
    assert "Deposits" in d["tables"]["balance_sheet"].index


def test_screener_rejects_non_company_page():
    import pytest

    with pytest.raises(screener.ScreenerParseError):
        screener.parse_company("<html><body><h1>Login</h1></body></html>")

    # Partial DOM break: quarters present, profit_loss / balance_sheet missing -> raises ScreenerParseError
    partial = (
        "<html><body><h1>Acme</h1><ul id='top-ratios'><li><span class='name'>Stock P/E</span>"
        "<span class='value'>20</span></li></ul><section id='quarters'><table class='data-table'>"
        "<thead><tr><th></th><th>Sep 2026</th></tr></thead><tbody><tr><td>Sales</td><td>100</td></tr></tbody>"
        "</table></section></body></html>"
    )
    with pytest.raises(screener.ScreenerParseError, match="profit_loss, balance_sheet"):
        screener.parse_company(partial)


def test_validate_fundamentals_checks_balance_sheet_and_non_lender_cash_flow():
    import pandas as pd

    from niveshak.data.service import validate_fundamentals

    q = pd.DataFrame({f"Q{i}": [100.0] for i in range(8)}, index=["Sales"])
    pl = pd.DataFrame({f"Y{i}": [400.0] for i in range(5)}, index=["Sales"])
    w_nonfin = validate_fundamentals({"tables": {"quarters": q, "profit_loss": pl}})
    assert any("balance sheet missing" in w for w in w_nonfin)
    assert any("cash flow statement missing" in w for w in w_nonfin)

    # Lenders with Deposits on the balance sheet must NOT be warned for lacking non-financial cash flow
    bs_bank = pd.DataFrame({"Mar 2026": [5000.0]}, index=["Deposits"])
    w_bank = validate_fundamentals({"tables": {"quarters": q, "profit_loss": pl, "balance_sheet": bs_bank}})
    assert w_bank == []


def test_screener_pe_chart(fixtures):
    v = screener.parse_pe_chart(json.loads((fixtures / "screener_pe_TCS.json").read_text()))
    assert v["median_pe"] > 0 and len(v["pe_series"]) > 100 and len(v["eps_ttm_series"]) > 8


def test_nse_shareholding(fixtures):
    df = nse.parse_shareholding(json.loads((fixtures / "nse_shareholding_TCS.json").read_text()))
    assert df.index.is_monotonic_increasing
    last = df.iloc[-1]
    assert 0 < last.promoter_pct < 100 and abs(last.promoter_pct + last.public_pct - 100) < 1


def test_nse_pledge(fixtures):
    p = nse.parse_pledge(json.loads((fixtures / "nse_pledge_ADANIENT.json").read_text()))
    assert p["as_of"] == date(2026, 9, 30) and p["promoter_pledged_pct"] == 0.79


def test_nse_announcements_window(fixtures):
    rows = json.loads((fixtures / "nse_announcements_TCS.json").read_text())
    items = nse.parse_announcements(rows, days=3650, today=date(2026, 12, 22))
    assert items and items[0].kind == "announcement" and items[0].published >= items[-1].published
    assert nse.parse_announcements(rows, days=1, today=date(2030, 1, 1)) == []


def test_bhavcopy_filters_equity_series(fixtures):
    df = nse.parse_bhavcopy((fixtures / "bhavcopy.zip").read_bytes())
    assert set(df.index) == {"TCS", "RELIANCE", "HDFCBANK", "INFY"}
    assert df.loc["TCS", "close"] == 2513.7


def test_bing_rss_unwraps_links(fixtures):
    items = news.parse_rss((fixtures / "bing_TCS.xml").read_text(), "Bing")
    assert items and items[0].url.startswith("https://") and "bing.com" not in items[0].url


def test_news_dedupe():
    from niveshak.models import NewsItem

    a = NewsItem(title="TCS wins deal!")
    b = NewsItem(title="tcs wins deal")
    assert len(news.dedupe([a, b])) == 1


def test_mospi_parsers_pick_latest_headline():
    cpi = macro.parse_cpi([
        {"sector": "Combined", "division": "CPI (General)", "month": "October", "year": "2026", "inflation": "5.9"},
        {"sector": "Combined", "division": "CPI (General)", "month": "November", "year": "2026", "inflation": "6.17"},
        {"sector": "Rural", "division": "CPI (General)", "month": "December", "year": "2026", "inflation": "9"},
    ])
    assert cpi == {"cpi_inflation_pct": 6.17, "cpi_period": "Nov 2026"}
    iip = macro.parse_iip([{"type": "General", "month": "October", "year": 2026, "growth_rate": "13.2"}])
    assert iip["iip_growth_pct"] == 13.2


def test_rbi_policy_parsing(fixtures):
    when, href = macro.latest_statement_link((fixtures / "rbi_listing.html").read_text())
    assert when == date(2026, 12, 4) and "prid=64117" in href
    p = macro.parse_policy_statement((fixtures / "rbi_statement_dec2026.txt").read_text())
    assert p == {"repo_rate_pct": 6.0, "change_bps": 50, "stance": "calibrated tightening"}
    hold = "the MPC voted to keep the policy repo rate unchanged at 5.25 per cent."
    assert macro.parse_policy_statement(hold)["change_bps"] == 0


def test_cross_check_flags_only_material_gaps():
    from niveshak.data.service import cross_check_fundamentals

    fund = {"top_ratios": {"price": 865, "pe": 16.6, "roe": 13.6}}
    assert cross_check_fundamentals(fund, {"trailingPE": 18.9, "returnOnEquity": 0.11}, 864.7) == []
    bad = cross_check_fundamentals(fund, {"trailingPE": 40.0, "returnOnEquity": 0.05}, 1000.0)
    assert len(bad) == 3 and all(b.startswith("cross-check") for b in bad)


def test_nse_uses_params_for_ampersand_symbols_and_cleans_dash_urls():
    seen = []

    class FakeHttp:
        def get_json(self, url, **kw):
            seen.append((url, kw.get("params")))
            return {"data": []} if "pledge" in url else []

    http = FakeHttp()
    nse.shareholding(http, "M&M")
    nse.pledge(http, "M&M")
    nse.announcements(http, "GVT&D")
    assert all("?" not in url for url, _ in seen)
    assert seen[0][1]["symbol"] == "M&M" and seen[1][1]["symbol"] == "M&M" and seen[2][1]["symbol"] == "GVT&D"

    items = nse.parse_announcements(
        [{"an_dt": "22-Dec-2026 10:00:00", "desc": "Update", "attchmntText": "No file", "attchmntFile": "-"}],
        days=30,
        today=date(2026, 12, 23),
    )
    assert len(items) == 1 and items[0].url is None


def test_screener_pe_chart_handles_none_and_cleans_standalone_headers():
    v = screener.parse_pe_chart({
        "datasets": [
            {"metric": "Price to Earning", "values": [["2026-01-01", None], ["2026-01-02", "25.5"]]},
            {"metric": "Median PE", "values": [["2026-01-01", None], ["2026-01-02", "22.0"]]},
            {"metric": "EPS", "values": [["2026-01-01", None], ["2026-01-02", "10.0"]]},
        ]
    })
    assert v["median_pe"] == 22.0 and len(v["eps_ttm_series"]) == 1
    assert screener._clean_header("Sep 2026\n            \n            (S)") == "Sep 2026"
    assert screener.parse_pledge_from_company({"cons": ["Promoters have pledged 40.1% of their holding."]})[
        "promoter_pledged_pct"
    ] == 40.1
    assert screener.parse_pledge_from_company({"cons": []}) is None
