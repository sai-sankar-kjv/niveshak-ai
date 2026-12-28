"""Live data retrieval for sample NSE tickers. Run with: uv run pytest -m live"""

from datetime import date

import pytest

from niveshak.data.service import DataService

pytestmark = pytest.mark.live
TICKERS = ["RELIANCE", "TCS", "HDFCBANK"]


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    from niveshak.data.cache import Store

    return DataService(store=Store(f"sqlite:///{tmp_path_factory.mktemp('live') / 'live.db'}"))


@pytest.mark.parametrize("sym", TICKERS)
def test_resolve(ds, sym):
    inst = ds.resolve(sym)
    assert inst.isin and inst.isin.startswith("INE") and inst.in_nifty500


@pytest.mark.parametrize("sym", TICKERS)
def test_prices(ds, sym):
    env = ds.prices(sym)
    assert env.ok and len(env.data) >= 200
    assert (date.today() - env.as_of).days <= 7
    assert not [w for w in env.warnings if "cross-check" in w], env.warnings


@pytest.mark.parametrize("sym", TICKERS)
def test_fundamentals(ds, sym):
    env = ds.fundamentals(sym)
    assert env.ok, env.warnings
    assert env.data["tables"]["quarters"].shape[1] >= 8
    assert env.data["top_ratios"].get("roe") is not None
    assert env.data.get("valuation", {}).get("median_pe")


@pytest.mark.parametrize("sym", TICKERS)
def test_shareholding_and_pledge(ds, sym):
    ds.fundamentals(sym)
    sh = ds.shareholding(sym)
    assert sh.ok and 0 <= sh.data.iloc[-1]["promoter_pct"] <= 100
    pl = ds.pledge(sym)
    assert pl.ok and pl.data["promoter_pledged_pct"] is not None


@pytest.mark.parametrize("sym", TICKERS)
def test_announcements(ds, sym):
    env = ds.announcements(sym)
    assert env.ok and len(env.data) > 0


def test_macro_and_benchmark(ds):
    m = ds.macro()
    assert m.data.get("cpi_inflation_pct") is not None and m.data.get("rbi_repo_rate_pct")
    b = ds.index_prices("^CRSLDX")
    assert b.ok and len(b.data) >= 200


def test_news(ds):
    env = ds.news("Reliance Industries Ltd.", "RELIANCE")
    assert env.ok and len(env.data) > 0
