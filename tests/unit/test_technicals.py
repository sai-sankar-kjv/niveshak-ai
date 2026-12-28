import numpy as np
import pandas as pd
import pytest

from niveshak.analytics import technicals as t


def series(closes, start="2023-01-02"):
    idx = pd.bdate_range(start, periods=len(closes))
    c = pd.Series(closes, index=idx, dtype=float)
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1_000_000.0})


def test_rsi_bounds_and_extremes():
    up = pd.Series(np.arange(1, 60, dtype=float))
    assert t.rsi(up).iloc[-1] == 100
    noisy = pd.Series(100 + np.sin(np.arange(200)) * 5)
    r = t.rsi(noisy).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_uptrend_is_stage2_with_entry_zone():
    df = series(np.linspace(100, 220, 400) * (1 + 0.01 * np.sin(np.arange(400) / 5)))
    bench = series(np.linspace(100, 130, 400))
    f = t.analyze(df, bench)
    assert f.metrics["trend_stage"] == 2
    assert f.metrics["mansfield_rs"] > 0
    assert f.metrics["entry_zone"] is not None
    assert f.score >= 60


def test_downtrend_is_stage4_without_entry():
    f = t.analyze(series(np.linspace(220, 100, 400)), series(np.linspace(100, 130, 400)))
    assert f.metrics["trend_stage"] == 4
    assert f.metrics["entry_zone"] is None
    assert "price below falling 200-DMA" in f.red_flags


@pytest.mark.parametrize(
    "price,s50,s200,slope,stage",
    [(120, 110, 100, 1.0, 2), (105, 110, 100, 1.0, 2), (90, 95, 100, -1.0, 4), (115, 110, 100, -0.2, 1), (95, 98, 100, 0.5, 3)],
)
def test_trend_stage_rules(price, s50, s200, slope, stage):
    assert t.trend_stage(price, s50, s200, slope)[0] == stage


def test_missing_benchmark_is_reported_as_gap():
    f = t.analyze(series(np.linspace(100, 150, 300)), None)
    assert f.metrics["mansfield_rs"] is None
    assert any("benchmark" in g for g in f.data_gaps)


def test_liquidity_in_crore():
    df = series(np.full(300, 100.0))
    df["Volume"] = 2_000_000.0  # 100 * 2,000,000 = Rs 20 Cr per day
    assert t.analyze(df).metrics["avg_traded_value_cr_20d"] == pytest.approx(20.0)


def test_stock_vs_sector_flags_sector_laggard():
    # Stock beats Nifty 500 (+20% vs +5%) but trails its own sector (+50%) -> must compute negative stock_vs_sector & flag it.
    stock = series(np.linspace(100, 120, 300))
    bench = series(np.linspace(100, 105, 300))
    sector = series(np.linspace(100, 150, 300))
    f = t.analyze(stock, bench, sector)
    assert f.metrics["rel_return_6m_pp"] > 0
    assert f.metrics["stock_vs_sector_3m_pp"] < -3 and f.metrics["stock_vs_sector_6m_pp"] < -5
    assert any("lagging its own sector" in r for r in f.red_flags)
