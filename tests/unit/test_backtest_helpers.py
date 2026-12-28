"""Guards for the benchmark's selection helpers (a direction bug here once inverted every baseline)."""

import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location("bt", Path(__file__).parents[2] / "benchmarks" / "backtest_v2.py")
bt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bt)


def test_rate_applies_gates_and_caps():
    df = pd.DataFrame({"score": [80, 80, 80, 62, 30], "stage": [2, 2, 2, 1, 4], "reward_risk": [3, 1, 3, 3, 3],
                       "cap_fail": [False, False, True, False, False], "veto_fail": [False, False, False, False, True]})
    r = bt.rate(df, {"buy": 70, "acc": 60, "watch": 45, "min_rr": 2.0, "avoid": "score"})
    assert list(r) == ["BUY", "WATCHLIST", "WATCHLIST", "ACCUMULATE ON DIPS", "AVOID"]


def test_quintile_direction():
    df = pd.DataFrame({"date": [1] * 10, "roe": list(range(10))})
    assert df.roe[bt.quintile(df, "roe", high=True)].tolist() == [8, 9]
    assert df.roe[bt.quintile(df, "roe", high=False)].tolist() == [0, 1]
