from datetime import date

import numpy as np
import pandas as pd
import pytest

from niveshak.ledger import Ledger, evaluate_signal, readiness, track_record
from niveshak.models import InvestmentMemo, Rating


def ohlc(closes, start="2026-01-01"):
    idx = pd.bdate_range(start, periods=len(closes))
    c = pd.Series(closes, index=idx, dtype=float)
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c})


BENCH = ohlc(np.full(400, 100.0), "2025-12-01")["Close"]


def sig(**kw):
    base = {"as_of": date(2026, 1, 1), "rating": "BUY", "price": 100.0, "stop": 90.0, "target_lo": 120.0,
            "horizon_hi": 12, "bench_price": 100.0}
    return {**base, **kw}


def test_target_hit_closes_with_target_price():
    # T+1 Open entry (~100.51 on linspace 100..130) + 0.46% round-trip cost haircut for realistic execution
    df = ohlc(np.linspace(100, 130, 60))
    out = evaluate_signal(sig(), df, BENCH, date(2026, 6, 1))
    t1_open = float(df["Open"].iloc[1])
    exp_ret = round((120.0 / t1_open - 1) * 100 - 0.46, 2)
    assert out["closed"] and out["exit_reason"] == "target" and out["exit_price"] == 120.0
    assert out["ret_pct"] == pytest.approx(exp_ret) and out["excess_pct"] == pytest.approx(exp_ret)

    # Gap-up at T+1 Open (+5%) reduces realized paper return honestly compared to T0 Close
    df_gap = ohlc(np.full(60, 105.0))
    df_gap.iloc[0] = [100.0, 101.0, 99.0, 100.0]
    df_gap.iloc[10] = [119.0, 121.0, 118.0, 120.0]
    out_gap = evaluate_signal(sig(), df_gap, BENCH, date(2026, 6, 1))
    assert out_gap["ret_pct"] == pytest.approx(round((120.0 / 105.0 - 1) * 100 - 0.46, 2))

    # T+1 Open gapping ABOVE original target_lo (112 > 105) must NOT fill a loss labeled "target"!
    df_over = ohlc(np.full(60, 115.0))
    df_over.iloc[0] = [100.0, 101.0, 99.0, 100.0]
    df_over.iloc[1] = [112.0, 116.0, 111.0, 115.0]
    out_over = evaluate_signal(sig(target_lo=105.0), df_over, BENCH, date(2026, 6, 1))
    assert not out_over.get("closed") and out_over["ret_pct"] > 0

    # Benchmark OHLC DataFrame aligns benchmark entry to T+1 Open (not T+1 Close)
    bench_df = ohlc(np.full(60, 100.0), "2026-01-01")
    bench_df.iloc[1] = [100.0, 106.0, 100.0, 105.0]  # +5% intraday market move on T+1
    bench_df.iloc[2:] = 105.0
    df_flat_t1 = ohlc(np.full(60, 105.0), "2026-01-01")
    df_flat_t1.iloc[0] = [100.0, 101.0, 99.0, 100.0]
    df_flat_t1.iloc[1] = [100.0, 106.0, 100.0, 105.0]  # stock moves identically to bench on T+1 (+5%)
    out_align = evaluate_signal(sig(target_lo=150.0), df_flat_t1, bench_df, date(2026, 2, 1))
    # Stock ret (+5% - 0.23%) vs Bench ret (+5% from T+1 Open 100 -> 105) => excess == -0.23 pp (not +4.77 pp!)
    assert out_align["excess_pct"] == pytest.approx(-0.23)


def test_weekly_close_below_stop():
    out = evaluate_signal(sig(), ohlc(np.linspace(100, 80, 30)), BENCH, date(2026, 6, 1))
    assert out["closed"] and out["exit_reason"] == "stop" and out["ret_pct"] < 0


def test_open_until_horizon_then_closed():
    flat = ohlc(np.full(300, 105.0))
    assert not evaluate_signal(sig(), flat, BENCH, date(2026, 6, 1)).get("closed")
    out = evaluate_signal(sig(horizon_hi=6), flat, BENCH, date(2026, 12, 1))
    assert out["closed"] and out["exit_reason"] == "horizon"


def test_watchlist_is_observed_for_six_months():
    out = evaluate_signal(sig(rating="WATCHLIST", stop=None, target_lo=None), ohlc(np.full(300, 110.0)), BENCH,
                          date(2026, 12, 1))
    assert out["closed"] and out["exit_reason"] == "evaluated" and out["excess_pct"] == pytest.approx(10.0)


def test_record_dedupes_same_day_and_finds_previous(store):
    led = Ledger(store)
    kw = dict(symbol="TCS", as_of=date(2026, 12, 22), price=2533.0, rating=Rating.BUY, composite_score=80,
              score_components={}, confidence="high", thesis=[], bull_case=[], bear_case=[], entry_zone=None,
              target_zone=(3000.0, 3500.0), invalidation_price=2300.0, invalidation_rule="x", reward_risk=2.0,
              horizon_months=(6, 12), position=None)
    led.record(InvestmentMemo(**kw), None, 100.0)
    led.record(InvestmentMemo(**kw), None, 100.0)
    led.record(InvestmentMemo(**{**kw, "as_of": date(2026, 12, 23), "rating": Rating.WATCHLIST}), None, 100.0)
    assert len(led.rows()) == 2
    assert led.previous("TCS", date(2026, 12, 23))["rating"] == "BUY"


def test_readiness_requires_cohorts_calendar_span_and_sector_dispersion():
    calib = {"ratings": {"BUY": {"holdout_excess_6m": {"mean": 6.0}}}}
    # 40 closed BUYs all from ONE single scan day & ONE sector -> MUST NOT graduate autonomy!
    one_day = [
        {"rating": "BUY", "status": "closed", "as_of": date(2026, 12, 22), "industry": "Healthcare",
         "excess_pct": 8.0 + (i % 3), "exit_reason": "target"}
        for i in range(40)
    ]
    r_cluster = readiness(track_record(one_day), calib)
    assert not r_cluster["ready"]
    assert any("cohorts" in k and not ok for k, ok in r_cluster["checks"].items())
    assert any("span" in k and not ok for k, ok in r_cluster["checks"].items())
    assert any("sector concentration" in k and not ok for k, ok in r_cluster["checks"].items())

    # 36 closed BUYs spread across 4 cohorts spanning 210 days and 4 balanced sectors -> graduates cleanly!
    cohort_dates = [date(2026, 1, 15), date(2026, 3, 20), date(2026, 6, 10), date(2026, 8, 25)]
    sectors = ["Healthcare", "Financial Services", "Capital Goods", "Information Technology"]
    dispersed = [
        {"rating": "BUY", "status": "closed", "as_of": cohort_dates[i % 4], "industry": sectors[i % 4],
         "excess_pct": 5.0 + (i % 4), "exit_reason": "target"}
        for i in range(36)
    ]
    r_ok = readiness(track_record(dispersed), calib)
    assert r_ok["ready"], r_ok["checks"]


def test_rule_versions_never_mix(store, monkeypatch):
    from niveshak.config import get_settings

    led = Ledger(store)
    kw = dict(symbol="X", price=100.0, rating=Rating.BUY, composite_score=80, score_components={}, confidence="high",
              thesis=[], bull_case=[], bear_case=[], entry_zone=None, target_zone=None, invalidation_price=90.0,
              invalidation_rule="x", reward_risk=None, horizon_months=(6, 12), position=None)
    monkeypatch.setitem(get_settings()["ratings"], "mode", "legacy")
    led.record(InvestmentMemo(as_of=date(2026, 1, 1), **kw), None, 100.0)
    monkeypatch.setitem(get_settings()["ratings"], "mode", "momentum_v2")
    led.record(InvestmentMemo(as_of=date(2026, 1, 2), **kw), None, 100.0)
    assert [r["rules"] for r in led.rows()] == ["momentum_v2"]
    assert len(led.rows(all_rules=True)) == 2
    assert led.previous("X", date(2026, 1, 3))["as_of"] == date(2026, 1, 2)


def test_ledger_prevents_cron_duplicate_open_buys_and_handles_holidays_and_splits(store):
    led = Ledger(store)
    kw = dict(symbol="INFY", price=100.0, rating=Rating.BUY, composite_score=80, score_components={}, confidence="high",
              thesis=[], bull_case=[], bear_case=[], entry_zone=(95.0, 100.0), target_zone=(120.0, 130.0),
              invalidation_price=90.0, invalidation_rule="x", reward_risk=2.0, horizon_months=(6, 12), position=None)
    id1 = led.record(InvestmentMemo(as_of=date(2026, 1, 1), **kw), None, 100.0)
    id2 = led.record(InvestmentMemo(as_of=date(2026, 1, 2), **kw), None, 100.0)
    id3 = led.record(InvestmentMemo(as_of=date(2026, 1, 5), **kw), None, 100.0)
    assert id1 == id2 == id3 and len(led.rows()) == 1

    # Friday NSE holiday: week ending Thu 2026-01-08 closes below stop -> closes at stop on Thursday.
    idx = pd.DatetimeIndex(["2026-01-01", "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-12"])
    df_hol = pd.DataFrame({"Open": [100, 95, 92, 91, 85, 86], "High": [101, 96, 93, 92, 86, 87],
                           "Low": [99, 94, 91, 90, 84, 85], "Close": [100, 95, 92, 91, 85, 86]}, index=idx, dtype=float)
    out_hol = evaluate_signal(sig(), df_hol, BENCH, date(2026, 2, 1))
    assert out_hol.get("closed") and out_hol["exit_reason"] == "stop" and out_hol["exit_date"] == date(2026, 1, 8)

    # 1:5 retroactive split adjusts all df prices to 20..21 (no real loss!) -> must NOT trigger fake stop at 90.
    df_split = ohlc(np.full(40, 20.5), "2026-01-01")
    df_split.iloc[0] = [20.0, 20.2, 19.8, 20.0]
    df_split.iloc[1] = [20.0, 20.6, 19.9, 20.5]
    out_split = evaluate_signal(sig(price=100.0, stop=90.0, target_lo=120.0), df_split, BENCH, date(2026, 3, 1))
    assert not out_split.get("closed") and out_split["ret_pct"] == pytest.approx(2.5 - 0.23)
