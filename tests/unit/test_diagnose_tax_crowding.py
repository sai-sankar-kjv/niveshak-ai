from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from niveshak.analytics.crowding import analyze_momentum_crowding
from niveshak.analytics.diagnose import (
    brinson_fachler,
    cov_to_corr,
    diagnose_portfolio,
    drawdown_stats,
    ledoit_wolf_cov,
    risk_parity_weights,
)
from niveshak.analytics.tax_plan import indian_fy, plan_taxes
from niveshak.config import get_settings
from niveshak.data.providers.yahoo import NIFTY500, SECTOR_INDEX
from niveshak.models import DataEnvelope, Facts, InvestmentMemo, Rating

S = get_settings()


def _df_from_returns(rets: np.ndarray, start_price: float = 100.0, end: date = date(2026, 12, 23)) -> pd.DataFrame:
    dates = pd.bdate_range(end=pd.Timestamp(end), periods=len(rets) + 1)
    prices = np.empty(len(rets) + 1, dtype=float)
    prices[0] = start_price
    prices[1:] = start_price * np.cumprod(1.0 + rets)
    return pd.DataFrame(
        {"Open": prices, "High": prices * 1.01, "Low": prices * 0.99, "Close": prices, "Volume": 1_000_000},
        index=dates,
    )


def _memo(sym: str, industry: str, pe: float, mom_pct: float, rating: Rating = Rating.BUY) -> InvestmentMemo:
    return InvestmentMemo(
        symbol=sym, name=sym, industry=industry, as_of=date(2026, 12, 23), price=100.0, rating=rating,
        composite_score=75.0, score_components={"fundamental": 75, "technical": 75, "macro_news": 75},
        confidence="high", thesis=["t"], bull_case=["b"], bear_case=["r"],
        entry_zone=(95.0, 100.0), target_zone=(120.0, 130.0), invalidation_price=85.0, invalidation_rule="stop",
        reward_risk=2.0, horizon_months=(6, 12), position=None, gates=[],
        facts={
            "fundamental": Facts(dimension="fundamental", score=75, metrics={"pe": pe}),
            "technical": Facts(dimension="technical", score=80, metrics={"momentum_pct_rank": mom_pct}),
        },
    )


def test_brinson_fachler_reconciles_exactly():
    port = [
        {"sector": "Healthcare", "weight": 0.60, "return": 0.25},
        {"sector": "Capital Goods", "weight": 0.40, "return": 0.10},
    ]
    bench = [
        {"sector": "Healthcare", "weight": 0.20, "return": 0.15},
        {"sector": "Capital Goods", "weight": 0.20, "return": 0.12},
        {"sector": "Other", "weight": 0.60, "return": 0.08},
    ]
    rows, summary = brinson_fachler(port, bench, window_days=126)
    assert len(rows) == 3
    # Rp = 0.6*0.25 + 0.4*0.10 = 19.0%; Rb = 0.2*0.15 + 0.2*0.12 + 0.6*0.08 = 10.2%; active = +8.80 pp
    assert summary.port_return_pct == 19.0 and summary.bench_return_pct == 10.2
    assert summary.active_return_pp == 8.8
    assert abs((summary.allocation_pp + summary.selection_pp + summary.interaction_pp) - summary.active_return_pp) <= 0.02
    assert summary.selection_pp > 0 and summary.allocation_pp > 0


def test_ledoit_wolf_risk_parity_and_drawdown_stats():
    rng = np.random.default_rng(42)
    f = rng.normal(0.0005, 0.015, 250)
    # A and B highly correlated (r > 0.85), C independent with 3x higher volatility
    r_a = f + rng.normal(0, 0.005, 250)
    r_b = f + rng.normal(0, 0.005, 250)
    r_c = rng.normal(0.0005, 0.045, 250)
    mat = np.column_stack([r_a, r_b, r_c])
    cov, alpha = ledoit_wolf_cov(mat)
    assert 0.0 <= alpha <= 1.0 and np.allclose(cov, cov.T)
    corr = cov_to_corr(cov)
    assert corr[0, 1] > 0.80 and abs(corr[0, 2]) < 0.25

    w_rp = risk_parity_weights(cov * 252.0)
    assert abs(w_rp.sum() - 1.0) < 1e-6 and w_rp[0] > w_rp[2]  # lower-vol A gets larger weight than 3x-vol C

    # Drawdown stats: 100 -> 120 -> 96 (-20% DD) -> 125 (recovered); verify exact N-observation Sortino semi-deviation
    eq = pd.Series(
        [100.0, 110.0, 120.0, 108.0, 96.0, 105.0, 115.0, 125.0],
        index=pd.bdate_range("2026-01-01", periods=8),
    )
    dd = drawdown_stats(eq, rf_pct=7.0)
    assert dd is not None and dd.max_drawdown_pct == -20.0 and dd.current_drawdown_pct == 0.0
    assert dd.longest_underwater_days == 4 and dd.drawdowns_gt_10pct == 1 and dd.recovery_date == eq.index[-1].date()
    # Downside semi-dev over all 7 returns must be smaller than std over only the 2 down days -> Sortino > Sharpe here
    assert dd.sortino is not None and dd.sharpe is not None and dd.sortino > dd.sharpe


def test_diagnose_portfolio_end_to_end_with_fake_ds(tmp_path):
    rng = np.random.default_rng(7)
    bench_r = rng.normal(0.0004, 0.01, 260)
    r1 = 1.2 * bench_r + rng.normal(0.0005, 0.006, 260)
    r2 = 1.1 * bench_r + rng.normal(0.0004, 0.006, 260)  # correlated with S1 via shared bench factor
    r3 = rng.normal(0.0003, 0.015, 60)  # recent IPO (short history -> partial stress coverage)

    class _DS:
        def index_prices(self, ticker):
            if ticker == NIFTY500:
                return DataEnvelope(dataset="prices", data=_df_from_returns(bench_r, 20000.0), source="fake")
            if ticker in SECTOR_INDEX.values():
                return DataEnvelope(dataset="prices", data=_df_from_returns(bench_r * 1.1, 10000.0), source="fake")
            return DataEnvelope(dataset="prices", data=None)

        def prices(self, sym):
            m = {"S1": _df_from_returns(r1, 500.0), "S2": _df_from_returns(r2, 200.0), "S3": _df_from_returns(r3, 300.0)}
            return DataEnvelope(dataset="prices", data=m.get(sym), source="fake")

        def nifty500(self):
            df = pd.DataFrame({"symbol": ["S1", "S2", "S3", "X1", "X2"],
                               "industry": ["Healthcare", "Capital Goods", "Consumer Services", "Financial Services", "IT"]})
            return DataEnvelope(dataset="symbols", data=df, source="fake")

    pf = {
        "capital": 100_000,
        "holdings": [
            {"symbol": "S1", "qty": 50, "avg_cost": 500.0, "buy_date": date(2026, 6, 1), "sector": "Healthcare"},
            {"symbol": "S2", "qty": 100, "avg_cost": 200.0, "buy_date": date(2026, 6, 1), "sector": "Capital Goods"},
            {"symbol": "S3", "qty": 50, "avg_cost": 300.0, "buy_date": date(2026, 11, 1), "sector": "Consumer Services"},
        ],
    }
    diag = diagnose_portfolio(
        pf, _DS(), S, lookback_days=60, corr_threshold=0.60, today=date(2026, 12, 23), reports_root=tmp_path
    )
    assert len(diag.holdings) == 3 and diag.total_value > 0 and diag.portfolio_beta is not None
    assert diag.brinson_summary is not None
    assert abs(
        (diag.brinson_summary.allocation_pp + diag.brinson_summary.selection_pp + diag.brinson_summary.interaction_pp)
        - diag.brinson_summary.active_return_pp
    ) <= 0.03
    assert any({p.a, p.b} == {"S1", "S2"} for p in diag.high_corr_pairs)
    assert diag.drawdown is not None and len(diag.stress_scenarios) >= 2


def test_indian_fy_tax_plan_ltcg_harvest_stcl_cliffs_and_fifo_cash():
    assert indian_fy(date(2026, 12, 23)) == ("FY2026-27", date(2026, 4, 1), date(2027, 3, 31))
    assert indian_fy(date(2027, 2, 15)) == ("FY2026-27", date(2026, 4, 1), date(2027, 3, 31))

    today = date(2027, 2, 15)  # 44 days left in FY2026-27
    pf = {
        "capital": 1_000_000,
        "taxable_income": 1_800_000,
        "realised_ltcg_this_fy": 45_000,  # Rs 80,000 LTCG exemption remaining
        "holdings": [
            # Eligible for LTCG gain-harvesting now (bought >12m ago, gain Rs 1,00,000 -> capped to Rs 80,000 = 80 sh)
            {"symbol": "WIN_LT", "qty": 100, "avg_cost": 1000.0, "buy_date": date(2025, 10, 1)},
            # Underwater STCL lot (-Rs 20,000 loss -> ~20.8% tax shield > RT cost)
            {"symbol": "LOSER_ST", "qty": 100, "avg_cost": 500.0, "buy_date": date(2026, 10, 1)},
            # Profitable STCG lot qualifying for LTCG in 40 days (2027-03-27 <= 31 Mar -> in both cliff calendar & FY harvest!)
            {"symbol": "CLIFF_ST", "qty": 50, "avg_cost": 400.0, "buy_date": date(2026, 3, 26)},
            # Profitable recent STCG lot (no harvest, worst for raising cash)
            {"symbol": "FRESH_ST", "qty": 100, "avg_cost": 100.0, "buy_date": date(2026, 12, 1)},
        ],
    }
    prices = {"WIN_LT": 2000.0, "LOSER_ST": 300.0, "CLIFF_ST": 600.0, "FRESH_ST": 200.0}
    tp = plan_taxes(pf, prices, S["tax"], today=today, cliff_days=90, raise_cash=45_000.0)

    assert tp.ltcg_exemption_left == 80_000.0
    # WIN_LT should harvest exactly 80 shares (Rs 80,000 gain fitting remaining exemption)
    assert len(tp.ltcg_harvest) == 1 and tp.ltcg_harvest[0].symbol == "WIN_LT" and tp.ltcg_harvest[0].harvest_qty == 80
    assert tp.ltcg_harvest_total_net_benefit > 0
    # LOSER_ST triggers STCL loss-harvesting
    assert len(tp.loss_harvest) == 1 and tp.loss_harvest[0].kind == "STCL" and tp.loss_harvest[0].loss_rs == 20_000.0
    # CLIFF_ST shows up in 90-day cliff calendar
    assert any(c.symbol == "CLIFF_ST" and c.days_left == 40 for c in tp.ltcg_cliffs)
    # FIFO raise_cash Rs 45k: sells LOSER_ST (Rs 30k loss lot, 0 tax) first, then WIN_LT (LTCG_EXEMPT, 0 tax).
    assert tp.cash_raise_lots[0].symbol == "LOSER_ST" and tp.cash_raise_lots[0].kind == "LOSS"
    assert tp.cash_raise_lots[1].symbol == "WIN_LT" and tp.cash_raise_lots[1].kind == "LTCG_EXEMPT"
    assert tp.cash_raise_total_tax == 0.0 and tp.cash_raise_total_net >= 45_000.0
    # Exemption-waste warning MUST fire because both LTCG gain-harvesting and STCL loss-harvesting are present with 0 STCG!
    assert any("Exemption-waste warning" in n for n in tp.notes)

    # CBDT Circular 768 demat FIFO: older profitable lot of SAME symbol blocks loss-harvest on newer underwater lot!
    pf_fifo = {
        "capital": 500_000,
        "holdings": [
            {"symbol": "SAME", "qty": 50, "avg_cost": 100.0, "buy_date": date(2025, 1, 1)},  # older winner
            {"symbol": "SAME", "qty": 50, "avg_cost": 300.0, "buy_date": date(2026, 11, 1)},  # newer loser
        ],
    }
    tp_fifo = plan_taxes(pf_fifo, {"SAME": 200.0}, S["tax"], today=today)
    assert tp_fifo.loss_harvest == []
    assert any("FIFO blocked loss-harvest on SAME" in n for n in tp_fifo.notes)

    # Multi-lot LTCG gain-harvesting: newer lot has higher gain_ratio, but FIFO MUST harvest older lot first!
    pf_multi_lt = {
        "capital": 1_000_000,
        "holdings": [
            {"symbol": "DUP", "qty": 100, "avg_cost": 1500.0, "buy_date": date(2024, 1, 1)},  # older, gain Rs 500/sh (25%)
            {"symbol": "DUP", "qty": 100, "avg_cost": 500.0, "buy_date": date(2025, 1, 1)},   # newer, gain Rs 1500/sh (75%)
        ],
    }
    tp_mlt = plan_taxes(pf_multi_lt, {"DUP": 2000.0}, S["tax"], today=today)
    assert tp_mlt.ltcg_harvest[0].buy_date == date(2024, 1, 1) and tp_mlt.ltcg_harvest[0].harvest_qty == 100
    assert tp_mlt.ltcg_harvest[1].buy_date == date(2025, 1, 1) and tp_mlt.ltcg_harvest[1].harvest_qty == 50  # remaining Rs 75k

    # Older tiny-loss lot (net_ben <= 0 after STT) MUST block harvesting a newer deeper-loss lot of the same symbol!
    pf_tiny_old = {
        "capital": 500_000,
        "holdings": [
            {"symbol": "TINY", "qty": 100, "avg_cost": 100.5, "buy_date": date(2026, 6, 1)},  # Rs 50 loss < RT STT -> net_ben<=0
            {"symbol": "TINY", "qty": 100, "avg_cost": 200.0, "buy_date": date(2026, 10, 1)},  # Rs 10k loss behind older lot
        ],
    }
    tp_tiny = plan_taxes(pf_tiny_old, {"TINY": 100.0}, S["tax"], today=today)
    assert tp_tiny.loss_harvest == []
    assert any("FIFO blocked loss-harvest on newer TINY" in n for n in tp_tiny.notes)


def test_momentum_crowding_distinguishes_uncrowded_vs_crowded():
    rng = np.random.default_rng(123)
    # 1. Broad, uncrowded market: similar P/E, 5 diverse sectors, low correlation
    secs = ["Healthcare", "Financial Services", "IT", "Auto", "FMCG"]
    low_memos = [_memo(f"T{i}", secs[i % 5], pe=22.0, mom_pct=85.0 + i) for i in range(10)]
    low_memos += [_memo(f"R{i}", secs[i % 5], pe=21.0, mom_pct=40.0, rating=Rating.WATCHLIST) for i in range(20)]
    low_pmap = {f"T{i}": _df_from_returns(rng.normal(0.0005, 0.015, 260)) for i in range(10)}
    cr_low = analyze_momentum_crowding(low_memos, low_pmap)
    assert cr_low.level == "LOW" and cr_low.crowding_score < 30.0

    # 2. Crowded market: 2.1x P/E froth, 80% in 1 sector, correlated 63d surge
    common_old = rng.normal(0.0004, 0.01, 197)
    common_new = rng.normal(0.001, 0.025, 63)
    hi_pmap = {}
    for i in range(10):
        r_old = 0.2 * common_old + rng.normal(0, 0.018, 197)
        r_new = 0.9 * common_new + rng.normal(0, 0.006, 63)
        hi_pmap[f"C{i}"] = _df_from_returns(np.concatenate([r_old, r_new]))
    hi_memos = [_memo(f"C{i}", "Capital Goods" if i < 8 else "Healthcare", pe=65.0, mom_pct=90.0) for i in range(10)]
    hi_memos += [_memo(f"U{i}", secs[i % 5], pe=30.0, mom_pct=40.0, rating=Rating.WATCHLIST) for i in range(20)]
    cr_hi = analyze_momentum_crowding(hi_memos, hi_pmap)
    assert cr_hi.level == "CROWDED" and cr_hi.crowding_score >= 70.0
    assert cr_hi.pe_premium_ratio >= 2.0 and cr_hi.top_sector_pct == 80.0 and cr_hi.corr_63d > 0.50
    assert len(cr_hi.reasons) == 3

    # 3. Pre-filtered scan: truncated 75-79th pct slice MUST NOT distort rest_median_pe; score rescales over HHI + corr!
    pre_memos = hi_memos[:10] + [_memo(f"B{i}", secs[i % 5], pe=70.0, mom_pct=77.0, rating=Rating.WATCHLIST) for i in range(4)]
    cr_pre = analyze_momentum_crowding(pre_memos, hi_pmap, prefiltered=True, total_universe_size=500)
    assert cr_pre.universe_size == 500 and cr_pre.rest_median_pe is None and cr_pre.pe_premium_ratio is None
    assert cr_pre.level == "CROWDED" and cr_pre.crowding_score >= 70.0  # properly rescaled beyond 65!

    cr_pre_base = analyze_momentum_crowding(
        pre_memos, hi_pmap, prefiltered=True, baseline_rest_pe=30.0, total_universe_size=500
    )
    assert cr_pre_base.rest_median_pe == 30.0 and cr_pre_base.pe_premium_ratio >= 2.0
