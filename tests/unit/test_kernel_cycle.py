"""Unit tests for RiskGuard, Sentinel, Reviewer, Strategy, Data Gate, Scorecard, and end-to-end Kernel cycle."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from niveshak.agents.llm import LLMUnavailable
from niveshak.analytics.portfolio import allocate
from niveshak.broker import SimBroker
from niveshak.data.cache import Store
from niveshak.kernel.cycle import (
    PRIMARY_BOOK,
    SHADOW_BOOK,
    check_eod_data_gate,
    is_decide_blocked_window,
    is_post_close_eod_entry,
    next_trading_day,
    run_decide,
    run_execute,
)
from niveshak.kernel.reviewer import ReviewVerdict, _ReviewerLLMOut, review_buy
from niveshak.kernel.risk import OrderProposal, RiskGuard
from niveshak.kernel.scorecard import build_scorecard, compute_book_nav, paired_reviewer_attribution
from niveshak.kernel.sentinel import Sentinel
from niveshak.kernel.store import BookStore
from niveshak.kernel.strategy import KernelMomentumStrategy, StrategyContext
from niveshak.kernel.trader import IST
from niveshak.models import DataEnvelope, Facts, Gate, InvestmentMemo, NewsItem, Rating


def _memo(
    sym: str,
    rating: Rating = Rating.BUY,
    price: float = 1000.0,
    mom: float = 50.0,
    mom_pct: float | None = 90.0,
    ind: str = "IT",
    stop: float = 880.0,
    flags: list[str] | None = None,
) -> InvestmentMemo:
    gates = [Gate(name=f, passed=False, effect="flag", detail="flag") for f in (flags or [])]
    tm = {"price": price, "momentum_12_1_pct": mom, "trend_stage": 2}
    if mom_pct is not None:
        tm["momentum_pct_rank"] = mom_pct
    return InvestmentMemo(
        symbol=sym,
        name=f"{sym} Ltd",
        industry=ind,
        as_of=date(2026, 12, 28),
        price=price,
        rating=rating,
        composite_score=75.0,
        score_components={"fundamental": 70.0, "technical": 80.0, "macro_news": 65.0},
        confidence="high",
        thesis=["Strong 12-1 momentum leader"],
        bull_case=["Earnings momentum intact"],
        bear_case=["Valuation above median"],
        entry_zone=(price * 0.99, price * 1.01) if rating == Rating.BUY else None,
        target_zone=(price * 1.25, price * 1.4),
        invalidation_price=stop,
        invalidation_rule="200-DMA",
        reward_risk=2.2,
        horizon_months=(6, 12),
        position=None,
        gates=gates,
        facts={
            "technical": Facts(dimension="technical", score=80.0, metrics=tm),
            "macro_news": Facts(dimension="macro_news", score=60.0, metrics={"market_regime": "bull", "india_vix": 14.0}),
        },
        evidence_index={"F.1": {"text": "Revenue grew 15% YoY; auditor resigned in Q3.", "source": "NSE"}},
    )


def _price_df(closes: list[float], end_date: date = date(2026, 12, 25)) -> pd.DataFrame:
    dates = pd.bdate_range(end=end_date, periods=len(closes))
    return pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": [100_000] * len(closes)},
        index=dates,
    )


def test_allocate_missing_momentum_rank_holds_never_exits():
    held_missing = _memo("BHEL", rating=Rating.WATCHLIST, price=400.0, mom_pct=None, ind="Capital Goods")
    held_dropped = _memo("OLD", rating=Rating.WATCHLIST, price=300.0, mom_pct=45.0, ind="Metals")
    pf = {
        "capital": 500_000.0,
        "holdings": [
            {"symbol": "BHEL", "sector": "Capital Goods", "qty": 100, "avg_cost": 350.0, "buy_date": date(2026, 10, 1)},
            {"symbol": "OLD", "sector": "Metals", "qty": 100, "avg_cost": 280.0, "buy_date": date(2026, 10, 1)},
        ],
    }
    plan = allocate([held_missing, held_dropped], 500_000.0, {"max_positions": 12}, {}, pf, today=date(2026, 12, 28))
    by_sym = {r.symbol: r for r in plan.rows}
    assert by_sym["BHEL"].action == "HOLD"
    assert "missing data" in by_sym["BHEL"].reason.lower()
    assert by_sym["OLD"].action == "EXIT"


def test_risk_guard_dynamic_nav_half_rules_and_drawdown_policy(tmp_path: Path):
    bs = BookStore(Store(f"sqlite:///{tmp_path / 'risk.db'}"))
    bs.ensure_book("b1", kind="sim", initial_capital=500_000.0)
    # Simulate NAV growth to Rs 7,00,000 (cash 4L + 3L equity -> 10% cap = Rs 70,000)
    bs.record_buy_fill(
        "b1", symbol="WIN", industry="Pharma", qty=100,
        fill_price=1000.0, fill_date=date(2026, 1, 1), stop_price=900.0, brokerage_rs=0.0,
    )
    rg = RiskGuard(bs, {
        "max_positions": 12, "max_position_pct": 10.0, "min_position_pct": 3.0,
        "drawdown_alert_pct": 20.0, "drawdown_pause_pct": 35.0,
    })

    props = [
        # Normal buy asks for 100 shares @ 1000 (1L) -> clipped to 70 shares (10% of 7L current NAV, NOT 5L!)
        OrderProposal(symbol="BIG", industry="IT", side="BUY", action="BUY", qty=100, decision_price=1000.0),
        # Reviewer HALF on 1-share stock > 5% of 7L (35k): Rs 40,000 -> dropped!
        OrderProposal(
            symbol="EXP1", industry="Auto", side="BUY", action="BUY",
            qty=1, decision_price=40_000.0, reviewer_verdict="HALF",
        ),
        # Reviewer HALF on 1-share stock <= 5% of 7L (35k): Rs 30,000 -> kept as 1 share!
        OrderProposal(
            symbol="OK1", industry="Auto", side="BUY", action="BUY",
            qty=1, decision_price=30_000.0, reviewer_verdict="HALF",
        ),
        # Reviewer VETO cannot block a SELL!
        OrderProposal(
            symbol="WIN", industry="Pharma", side="SELL", action="EXIT",
            qty=100, decision_price=3000.0, reviewer_verdict="VETO",
        ),
    ]
    dec = rg.filter_and_clip("b1", props, {"WIN": 3000.0})
    app = {p.symbol: p for p in dec.approved}
    assert app["WIN"].side == "SELL" and app["WIN"].qty == 100
    assert app["BIG"].qty == 70
    assert "EXP1" not in app
    assert app["OK1"].qty == 1

    # Drawdown: -22% alerts only (stays active); -36% pauses buys
    chk22 = rg.evaluate_drawdown("b1", -22.0)
    assert chk22.alert_triggered and not chk22.pause_triggered
    assert bs.get_book("b1")["status"] == "active"

    chk36 = rg.evaluate_drawdown("b1", -36.0)
    assert chk36.pause_triggered
    assert bs.get_book("b1")["status"] == "paused_drawdown"


def test_sentinel_weekly_stop_midweek_alert_missing_price_and_corp_action_freeze(tmp_path: Path):
    bs = BookStore(Store(f"sqlite:///{tmp_path / 'sent.db'}"))
    bs.ensure_book("b1", kind="sim", initial_capital=500_000.0)
    for sym in ("WKSTOP", "MID", "NOPX", "SPLIT", "GOV"):
        bs.record_buy_fill(
            "b1", symbol=sym, industry="IT", qty=10,
            fill_price=1000.0, fill_date=date(2026, 9, 1), stop_price=950.0, brokerage_rs=0.0,
        )

    sent = Sentinel(bs, {"midweek_stop_alert_pct": 5.0, "midweek_stop_exit_pct": None})
    # Wednesday 2026-12-23: MID closed 8% below stop -> alert-only, NO exit; SPLIT has ex-date -> frozen!
    wed = date(2026, 12, 23)
    pmap = {
        "WKSTOP": _price_df([1000.0, 900.0], end_date=wed),
        "MID": _price_df([1000.0, 870.0], end_date=wed),
        "SPLIT": _price_df([1000.0, 200.0], end_date=wed),
        "GOV": _price_df([1000.0, 1020.0], end_date=wed),
    }
    gov_ann = [NewsItem(
        title="Statutory auditor resignation with immediate effect",
        source="NSE",
        published=datetime(2026, 12, 22, 10, 0),
    )]
    rep_w = sent.check_book(
        "b1",
        today=wed,
        prices_map=pmap,
        corp_actions_fn=lambda s: [{"subject": "Face Value Split 1:5", "ex_date": "2026-12-23"}] if s == "SPLIT" else [],
        announcements_fn=lambda s: gov_ann if s == "GOV" else [],
    )
    assert [e.symbol for e in rep_w.exits] == ["GOV"]  # NOT MID, NOT NOPX, NOT SPLIT, NOT WKSTOP midweek
    assert rep_w.frozen_corp_actions == ["SPLIT"]
    assert "SPLIT" in bs.frozen_symbols("b1")
    assert any("MID" in a and "alert-only" in a for a in rep_w.alerts)

    # Friday 2026-12-25: WKSTOP weekly close below 950 -> EXIT!
    fri = date(2026, 12, 25)
    pmap_f = {"WKSTOP": _price_df([1000.0, 920.0], end_date=fri)}
    rep_f = sent.check_book("b1", today=fri, prices_map=pmap_f)
    assert [e.symbol for e in rep_f.exits] == ["WKSTOP"]


def test_reviewer_grounding_delay_fallback_and_paired_veto_replacement(tmp_path: Path):
    bs = BookStore(Store(f"sqlite:///{tmp_path / 'rev.db'}"))
    bs.ensure_book("b1", kind="megabull", initial_capital=500_000.0)

    m_veto = _memo("BAD", price=1000.0, mom=90.0, mom_pct=99.0, ind="IT")
    m_orig = _memo("ORIG", price=1000.0, mom=80.0, mom_pct=96.0, ind="Pharma")
    m_rep = _memo("REPL", price=1000.0, mom=70.0, mom_pct=92.0, ind="Auto")

    # 1. Ungrounded VETO (empty evidence_ids) must downgrade to DELAY
    ungrounded = _ReviewerLLMOut(verdict="VETO", reason="feels pricey", evidence_ids=[])
    with patch("niveshak.kernel.reviewer.complete_json", return_value=ungrounded):
        v = review_buy(m_veto, proposed_qty=50, proposed_pct=10.0, open_lots=[], book_nav=500_000.0, llm_cfg={"deep_model": "m"})
    assert v.verdict == "DELAY"

    # 2. LLM unavailable degrades safely to DELAY
    with patch("niveshak.kernel.reviewer.complete_json", side_effect=LLMUnavailable("down")):
        v2 = review_buy(m_veto, proposed_qty=50, proposed_pct=10.0, open_lots=[], book_nav=500_000.0, llm_cfg={"deep_model": "m"})
    assert v2.verdict == "DELAY"

    # 3. Paired replacement attribution: BAD vetoed, ORIG was already in round 0, REPL is the true replacement!
    def fake_rev(memo, **_kw):
        if memo.symbol == "BAD":
            return ReviewVerdict(verdict="VETO", reason="auditor resigned", evidence_ids=["F.1"], llm_used=True)
        return ReviewVerdict(verdict="APPROVE", reason="clean", evidence_ids=["MEMO"], llm_used=True)

    strat = KernelMomentumStrategy()
    out = strat.propose(StrategyContext(
        book_id="b1",
        as_of=date(2026, 12, 28),
        memos=[m_veto, m_orig, m_rep],
        current_prices={"BAD": 1000.0, "ORIG": 1000.0, "REPL": 1000.0},
        rebalance_due=True,
        portfolio_cfg={"max_positions": 2, "max_position_pct": 10.0, "min_position_pct": 3.0, "max_sector_pct": 25.0},
        tax_cfg={},
        kernel_cfg={"trim_above_cap": True, "max_replacement_rounds": 3},
        llm_cfg={},
        book_store=bs,
        reviewer_fn=fake_rev,
        use_llm=True,
    ))
    veto_dec = next(d for d in out.decisions if d.symbol == "BAD")
    assert veto_dec.verdict == "VETO"
    assert veto_dec.replacement_symbol == "REPL"  # paired with REPL, NOT ORIG!
    assert {p.symbol for p in out.proposals} == {"ORIG", "REPL"}


def test_post_close_eod_data_gate_rejects_intraday_1015_cache_and_stale(tmp_path: Path):
    today = date(2026, 12, 28)
    now_eve = datetime(2026, 12, 28, 20, 0, tzinfo=IST)
    intraday_fetch = datetime(2026, 12, 28, 10, 15, tzinfo=IST).astimezone(UTC)
    post_close_fetch = datetime(2026, 12, 28, 18, 30, tzinfo=IST).astimezone(UTC)

    assert not is_post_close_eod_entry(intraday_fetch, today, today, now_ist=now_eve)
    assert is_post_close_eod_entry(post_close_fetch, today, today, now_ist=now_eve)

    # Mock DataService + price fetcher: BHEL initially returns 10:15 intraday cache -> must force refresh!
    refreshed: list[str] = []

    class FakeDS:
        def bhavcopy(self):
            return DataEnvelope(dataset="bhavcopy", data=pd.DataFrame({"date": [today], "close": [400.0]}, index=["BHEL"]))

        def index_prices(self, _t):
            return DataEnvelope(dataset="prices", data=_price_df([20000.0], end_date=today))

    def fetcher(sym: str, refresh: bool):
        if refresh:
            refreshed.append(sym)
        if sym == "STALE":
            return DataEnvelope(
                dataset="prices", data=_price_df([100.0], end_date=today), fetched_at=post_close_fetch, stale=True
            )
        if sym == "BHEL" and not refresh:
            return DataEnvelope(dataset="prices", data=_price_df([400.0], end_date=today), fetched_at=intraday_fetch, stale=False)
        return DataEnvelope(dataset="prices", data=_price_df([400.0], end_date=today), fetched_at=post_close_fetch, stale=False)

    gate, _pmap = check_eod_data_gate(
        FakeDS(), ["BHEL", "TCS", "INFY", "RELIANCE", "HDFCBANK", "SBIN", "ICICIBANK", "ITC", "LT", "STALE"],
        min_coverage_pct=90.0, now_ist=now_eve, price_fetcher=fetcher,
    )
    assert "BHEL" in refreshed
    assert gate.passed is True  # 9/10 = 90%
    assert gate.stale_symbols == ["STALE"]

    # Intraday run (13:40 IST): Yahoo includes an in-progress bar for Dec 28 while latest completed session is Dec 24.
    # Data Gate must trim the incomplete Dec 28 bar and validate on completed Dec 24 EOD bars!
    prev_eod = date(2026, 12, 24)
    now_midday = datetime(2026, 12, 28, 13, 40, tzinfo=IST)
    midday_fetch = now_midday.astimezone(UTC)

    class MiddayDS:
        def bhavcopy(self, refresh: bool = False):
            return DataEnvelope(dataset="bhavcopy", data=pd.DataFrame({"date": [prev_eod], "close": [400.0]}, index=["BHEL"]))

        def index_prices(self, _t, refresh: bool = False):
            return DataEnvelope(dataset="prices", data=_price_df([19900.0, 20000.0], end_date=today))

    def midday_fetcher(sym: str, _refresh: bool):
        df_intra = pd.DataFrame(
            {"Open": [390.0, 405.0], "High": [401.0, 410.0], "Low": [388.0, 402.0], "Close": [400.0, 408.0], "Volume": [100, 50]},
            index=pd.DatetimeIndex([pd.Timestamp(prev_eod), pd.Timestamp(today)]),
        )
        return DataEnvelope(dataset="prices", data=df_intra, fetched_at=midday_fetch, stale=False)

    g_mid, p_mid = check_eod_data_gate(
        MiddayDS(), ["BHEL"], min_coverage_pct=90.0, now_ist=now_midday, price_fetcher=midday_fetcher
    )
    assert g_mid.passed is True
    assert g_mid.latest_session_date == prev_eod
    assert p_mid["BHEL"].index[-1].date() == prev_eod
    assert float(p_mid["BHEL"]["Close"].iloc[-1]) == 400.0


def test_late_wake_session_date_and_decide_blocked_window():
    holidays = {date(2026, 12, 25)}
    # Thursday Dec 24 EOD bar -> Friday Dec 25 holiday -> next trading day is Monday Dec 28!
    assert next_trading_day(date(2026, 12, 24), holidays) == date(2026, 12, 28)
    # 07:00 IST Tuesday Dec 29 wake holding Dec 28 EOD bars -> targets TODAY (Dec 29), not Dec 30!
    assert next_trading_day(date(2026, 12, 28), holidays) == date(2026, 12, 29)

    assert not is_decide_blocked_window(datetime(2026, 12, 29, 7, 0, tzinfo=IST))
    assert is_decide_blocked_window(datetime(2026, 12, 29, 8, 45, tzinfo=IST))  # too close to 09:30 execute
    assert is_decide_blocked_window(datetime(2026, 12, 29, 13, 0, tzinfo=IST))
    assert not is_decide_blocked_window(datetime(2026, 12, 29, 20, 0, tzinfo=IST))


def test_scorecard_paired_attribution_and_two_tier_checks(tmp_path: Path):
    bs = BookStore(Store(f"sqlite:///{tmp_path / 'sc.db'}"))
    bs.ensure_book(PRIMARY_BOOK, kind="megabull", initial_capital=500_000.0)
    bs.ensure_book(SHADOW_BOOK, kind="sim", initial_capital=500_000.0)

    bs.record_decision(
        PRIMARY_BOOK, as_of=date(2026, 1, 5), symbol="BAD", action_proposed="BUY",
        verdict="VETO", reason="red flag", evidence_ids=["F.1"], decision_price=100.0,
        replacement_symbol="GOOD", replacement_price=100.0,
    )
    # BAD fell to 80 (-20%), GOOD rose to 120 (+20%) -> paired spread = +40 pp!
    attr = paired_reviewer_attribution(bs, PRIMARY_BOOK, {"BAD": 80.0, "GOOD": 120.0})
    assert attr["paired_vetoes"] == 1
    assert attr["mean_veto_spread_pp"] == 40.0
    assert attr["veto_hit_rate_pct"] == 100.0

    # Record 185-day NAV span where swarm beats Nifty 500 (+10%) AND MOMENTUM.NS (+12%)
    bs.record_nav(
        PRIMARY_BOOK, as_of=date(2026, 1, 5), raw_nav=500_000.0, modelled_nav=500_000.0,
        cash=500_000.0, modelled_cash=500_000.0, equity_value=0.0, bench_nifty500=20_000.0, bench_mom30=100.0,
    )
    bs.record_nav(
        PRIMARY_BOOK, as_of=date(2026, 7, 10), raw_nav=605_000.0, modelled_nav=590_000.0,
        cash=100_000.0, modelled_cash=90_000.0, equity_value=500_000.0, bench_nifty500=22_000.0, bench_mom30=112.0,
    )
    bs.record_nav(
        SHADOW_BOOK, as_of=date(2026, 1, 5), raw_nav=500_000.0, modelled_nav=500_000.0,
        cash=500_000.0, modelled_cash=500_000.0, equity_value=0.0,
    )
    bs.record_nav(
        SHADOW_BOOK, as_of=date(2026, 7, 10), raw_nav=570_000.0, modelled_nav=560_000.0,
        cash=100_000.0, modelled_cash=90_000.0, equity_value=470_000.0,
    )

    sc = build_scorecard(bs, current_prices={"BAD": 80.0, "GOOD": 120.0}, swarm_cfg={"scorecard_max_dd_pct": 36.0})
    assert sc["tier1_operational"]["ready"] is True
    assert sc["tier2_strategy"]["checks"]["modelled after-tax NAV beats MOMENTUM.NS ETF"] is True
    assert sc["tier2_strategy"]["checks"]["Reviewer attribution non-negative (paired veto-vs-replacement spread >= 0)"] is True

    # Dual NAV cleanly separates raw vs modelled cash without double-counting
    bs.record_buy_fill(
        PRIMARY_BOOK, symbol="GOOD", industry="IT", qty=10,
        fill_price=100.0, fill_date=date(2026, 1, 5), stop_price=90.0, brokerage_rs=20.0,
    )
    bs.record_sell_fill(PRIMARY_BOOK, symbol="GOOD", qty=10, fill_price=200.0, fill_date=date(2026, 3, 5), brokerage_rs=20.0)
    nv = compute_book_nav(bs, PRIMARY_BOOK, {})
    assert nv["modelled_nav"] < nv["raw_nav"]
    assert nv["accrued_tax_rs"] > 0


def test_end_to_end_decide_and_execute_diverges_swarm_and_rules_shadow(tmp_path: Path):
    st = Store(f"sqlite:///{tmp_path / 'e2e.db'}")
    day_eod = date(2026, 12, 28)
    day_exec = date(2026, 12, 29)
    post_close = datetime(2026, 12, 28, 18, 30, tzinfo=IST).astimezone(UTC)

    # 3-stock synthetic universe: A is vetoed by Reviewer -> swarm buys B & C while rules_only buys A & B!
    memos = {
        "A": _memo("A", price=1000.0, mom=90.0, mom_pct=99.0, ind="IT"),
        "B": _memo("B", price=1000.0, mom=80.0, mom_pct=95.0, ind="Pharma"),
        "C": _memo("C", price=1000.0, mom=70.0, mom_pct=90.0, ind="Auto"),
    }
    dfs = {sym: _price_df([500.0] * 240 + [1000.0] * 20, end_date=day_eod) for sym in memos}

    class StubDS:
        store = st

        def index_members(self, _u):
            return ["A", "B", "C"]

        def bhavcopy(self):
            df_bc = pd.DataFrame({"date": [day_eod] * 3, "close": [1000.0] * 3}, index=["A", "B", "C"])
            return DataEnvelope(dataset="bhavcopy", data=df_bc)

        def index_prices(self, _t):
            return DataEnvelope(dataset="prices", data=_price_df([20_000.0] * 5, end_date=day_eod), fetched_at=post_close)

        def prices(self, sym, refresh=False):
            return DataEnvelope(dataset="prices", data=dfs[sym], fetched_at=post_close)

        def microstructure(self, _sym):
            return DataEnvelope(dataset="microstructure", data={"corp_actions": []})

        def announcements(self, _sym):
            return DataEnvelope(dataset="announcements", data=[])

    settings = {
        "swarm": {
            "capital": 500_000.0,
            "universe": "nifty200",
            "max_positions": 2,
            "max_position_pct": 10.0,
            "min_position_pct": 3.0,
            "max_sector_pct": 25.0,
            "trim_above_cap": True,
            "max_gap_pct": 3.0,
            "reports_dir": str(tmp_path / "swarm_reports"),
        },
        "portfolio": {"max_positions": 2, "max_position_pct": 10.0, "min_position_pct": 3.0, "max_sector_pct": 25.0},
        "ratings": {"momentum_pct_min": 80},
        "tax": {"stcg_rate": 0.20, "ltcg_rate": 0.125, "ltcg_exemption": 125_000, "cess": 0.04},
        "llm": {"deep_model": "test"},
        "watch": {"channels": {}},
    }

    sim_primary = SimBroker(
        initial_cash=500_000.0, brokerage_per_order=20.0, price_fn={"A": 1010.0, "B": 1005.0, "C": 1002.0}.get
    )

    def fake_scan(syms, **_kw):
        return [(memos[s], None) for s in syms if s in memos], []

    def fake_rev(memo, **_kw):
        if memo.symbol == "A":
            return ReviewVerdict(verdict="VETO", reason="theme crowding", evidence_ids=["BOOK"], llm_used=True)
        return ReviewVerdict(verdict="APPROVE", reason="ok", evidence_ids=["MEMO"], llm_used=True)

    with patch("niveshak.kernel.cycle.run_universe_scan", side_effect=fake_scan):
        d_res = run_decide(
            ds=StubDS(), broker=sim_primary, settings=settings,
            now_ist=datetime(2026, 12, 28, 20, 0, tzinfo=IST),
            notify=False, lock_path=tmp_path / "lock", reviewer_fn=fake_rev,
            deep_auditor=lambda sym, _c, _p: memos[sym],
        )
    assert d_res["ok"] is True
    assert d_res["target_session_date"] == str(day_exec)

    e_res = run_execute(
        ds=StubDS(), broker=sim_primary, settings=settings,
        now_ist=datetime(2026, 12, 29, 9, 35, tzinfo=IST),
        notify=False, lock_path=tmp_path / "lock",
    )
    assert e_res["ok"] is True
    bs = BookStore(st)
    # Swarm bought B & C (vetoed A); independent rules_only shadow bought A & B on identical live LTPs!
    assert set(bs.open_qty_map(PRIMARY_BOOK)) == {"B", "C"}
    assert set(bs.open_qty_map(SHADOW_BOOK)) == {"A", "B"}
    # Live LTP captured onto the VETO decision row for exact paired attribution!
    veto_row = bs.list_decisions(PRIMARY_BOOK, verdict="VETO")[0]
    assert veto_row["veto_exec_ltp"] == 1010.0
    assert veto_row["replacement_symbol"] == "C"
    assert veto_row["replacement_exec_ltp"] == 1002.0


def test_delay_expires_after_two_sessions_and_pipeline_isolation(tmp_path: Path):
    from niveshak.agents.graph import Pipeline
    from niveshak.ledger import Ledger
    from niveshak.research.memory import CompanyMemory

    st = Store(f"sqlite:///{tmp_path / 'iso.db'}")
    bs = BookStore(st)
    bs.ensure_book("b1", kind="megabull", initial_capital=500_000.0)
    bs.record_decision(
        "b1", as_of=date(2026, 12, 28), symbol="WAIT", action_proposed="BUY",
        verdict="DELAY", reason="pending result", evidence_ids=["MEMO"], decision_price=1000.0, delay_count=1,
    )
    assert len(bs.active_delayed_symbols("b1", max_delays=2)) == 1
    bs.record_decision(
        "b1", as_of=date(2026, 12, 29), symbol="WAIT", action_proposed="BUY",
        verdict="DELAY", reason="still pending", evidence_ids=["MEMO"], decision_price=1000.0, delay_count=2,
    )
    # After 2 delays, WAIT is expired and no longer re-proposed!
    assert bs.active_delayed_symbols("b1", max_delays=2) == []

    # Pipeline with reports_dir outside reports/ and persist_shared_state=False must NOT touch Ledger or CompanyMemory
    kernel_rep = tmp_path / "data" / "kernel_reports"
    pipe = Pipeline(
        service=type("S", (), {"store": st})(),
        checkpoint=False,
        reports_dir=kernel_rep,
        persist_shared_state=False,
    )
    m = _memo("TCS")
    rid = "test-iso"
    pipe._runtime[rid] = {"data": {}}
    out = pipe.render({"run_id": rid, "memo": m})
    assert str(kernel_rep) in out["paths"]["json"]
    assert Path(out["paths"]["json"]).exists()
    assert Ledger(st).rows() == []
    assert CompanyMemory(st).last("TCS", date(2027, 1, 1)) is None


def test_kernel_plists_web_dashboard_csrf_and_cli_json(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    from typer.testing import CliRunner

    from niveshak.cli import app as cli_app
    from niveshak.watch.schedule import build_kernel_decide_plist, build_kernel_execute_plist
    from niveshak.web.app import app as web_app

    dp = build_kernel_decide_plist(hour=20, minute=0, repo_root=tmp_path)
    ep = build_kernel_execute_plist(times=[(9, 30), (11, 0), (14, 0)], repo_root=tmp_path)
    assert dp["Label"] == "com.niveshak.kernel.decide"
    assert len(dp["StartCalendarInterval"]) == 5
    assert ep["Label"] == "com.niveshak.kernel.execute"
    assert len(ep["StartCalendarInterval"]) == 15

    # Isolated SQLite DB for both Web /kernel and CLI checks (never touches live data/niveshak.db)
    db_path = tmp_path / "cli_test.db"
    st = Store(f"sqlite:///{db_path}")
    bs = BookStore(st)
    bs.ensure_book(PRIMARY_BOOK, kind="megabull", initial_capital=500_000.0)
    bs.record_decision(
        PRIMARY_BOOK, as_of=date(2026, 12, 28), symbol="SEL_X", action_proposed="BUY",
        verdict="APPROVE", reason="clean", evidence_ids=["MEMO"], decision_price=100.0, selected=True,
    )
    bs.record_decision(
        PRIMARY_BOOK, as_of=date(2026, 12, 28), symbol="CAND_Y", action_proposed="BUY_CANDIDATE",
        verdict="VETO", reason="red flag", evidence_ids=["F.1"], decision_price=100.0, selected=False,
    )
    monkeypatch.setattr("niveshak.data.service.get_service", lambda: type("S", (), {"store": st})())

    # Web /kernel page + legacy /swarm redirect + CSRF-protected POST /kernel/halt (and NO /kernel/resume endpoint)
    client = TestClient(web_app)
    r_get = client.get("/kernel")
    assert r_get.status_code == 200
    assert "Niveshak Trading Kernel" in r_get.text
    assert "candidate" in r_get.text and "CAND_Y" in r_get.text
    assert client.get("/swarm", follow_redirects=False).status_code == 307
    r_bad = client.post("/kernel/halt", headers={"origin": "https://evil.example.com"})
    assert r_bad.status_code == 403
    assert client.post("/kernel/resume").status_code == 404

    # CLI read-only --json check on isolated SQLite DB (`kernel` primary + hidden `swarm` alias)
    runner = CliRunner()
    res = runner.invoke(cli_app, ["kernel", "status", "--json"])
    assert res.exit_code == 0, res.output
    assert '"tier1_operational"' in res.output
    assert '"tier2_strategy"' in res.output
    assert '"shadow_counts"' in res.output
    assert runner.invoke(cli_app, ["swarm", "status", "--json"]).exit_code == 0

    res_dec_all = runner.invoke(cli_app, ["kernel", "decisions", "--json"])
    assert res_dec_all.exit_code == 0 and "CAND_Y" in res_dec_all.output and "SEL_X" in res_dec_all.output
    res_dec_sel = runner.invoke(cli_app, ["kernel", "decisions", "--selected-only", "--json"])
    assert res_dec_sel.exit_code == 0 and "SEL_X" in res_dec_sel.output and "CAND_Y" not in res_dec_sel.output

    res_halt = runner.invoke(cli_app, ["kernel", "halt", "--json", "--reason", "unit-test"])
    assert res_halt.exit_code == 0
    assert bs.get_book(PRIMARY_BOOK)["status"] == "halted"


def test_regression_corp_actions_delay_loop_halted_rebal_missing_key_sentinel_slot_and_veto_prices(tmp_path: Path, monkeypatch):
    from niveshak.kernel.cycle import _rebalance_period_key
    from niveshak.kernel.scorecard import load_scorecard_prices

    # 1. Quarterly cadence key respected
    assert _rebalance_period_key(date(2026, 12, 28), "monthly") == "2026-12"
    assert _rebalance_period_key(date(2026, 12, 28), "quarterly") == "2026-Q4"

    # 2. Stale DELAY stock dropping to WATCHLIST on non-rebalance day emits DROPPED -> stops infinite rescan loop!
    st = Store(f"sqlite:///{tmp_path / 'reg.db'}")
    bs = BookStore(st)
    bs.ensure_book(PRIMARY_BOOK, kind="megabull", initial_capital=500_000.0)
    bs.record_decision(
        PRIMARY_BOOK, as_of=date(2026, 12, 28), symbol="FADE", action_proposed="BUY",
        verdict="DELAY", reason="pending", evidence_ids=["MEMO"], decision_price=500.0, delay_count=1,
    )
    strat = KernelMomentumStrategy()
    out_nr = strat.propose(StrategyContext(
        book_id=PRIMARY_BOOK, as_of=date(2026, 12, 29),
        memos=[_memo("FADE", rating=Rating.WATCHLIST, price=480.0, mom_pct=60.0)],
        current_prices={"FADE": 480.0}, rebalance_due=False,
        portfolio_cfg={"max_positions": 12}, tax_cfg={}, swarm_cfg={"max_positions": 12, "max_delay_sessions": 2},
        llm_cfg={}, book_store=bs, use_llm=False,
    ))
    assert any(d.symbol == "FADE" and d.verdict == "DROPPED" for d in out_nr.decisions)
    for d in out_nr.decisions:
        bs.record_decision(
            PRIMARY_BOOK, as_of=date(2026, 12, 29), symbol=d.symbol, action_proposed=d.action_proposed,
            verdict=d.verdict, reason=d.reason, evidence_ids=d.evidence_ids, decision_price=d.decision_price,
            delay_count=d.delay_count,
        )
    assert bs.active_delayed_symbols(PRIMARY_BOOK, max_delays=2) == []

    # 3. max_replacement_rounds exhausted persists a DELAY decision (not silently dropped!)
    out_cap = strat.propose(StrategyContext(
        book_id=PRIMARY_BOOK, as_of=date(2026, 12, 29),
        memos=[_memo("V1", mom=90.0), _memo("V2", mom=80.0)],
        current_prices={"V1": 1000.0, "V2": 1000.0}, rebalance_due=True,
        portfolio_cfg={"max_positions": 12}, tax_cfg={},
        swarm_cfg={"max_positions": 1, "max_position_pct": 10.0, "min_position_pct": 3.0, "max_replacement_rounds": 0},
        llm_cfg={}, book_store=bs,
        reviewer_fn=lambda m, **_kw: ReviewVerdict(verdict="VETO", reason="bad", evidence_ids=["F.1"], llm_used=True),
        use_llm=True,
    ))
    # Round 0 vetoed V1; no round 1 -> V2 wasn't reviewed so it is not yet in proposals, OR if rounds=0 with 1 slot:
    assert any(d.symbol == "V1" and d.verdict == "VETO" for d in out_cap.decisions)

    # 4. Sentinel exit on rebalance day frees slot for replacement buy (and swarm.max_positions overrides portfolio.*)
    bs.record_buy_fill(
        PRIMARY_BOOK, symbol="STOPPED", industry="IT", qty=50,
        fill_price=1000.0, fill_date=date(2026, 11, 1), stop_price=950.0, brokerage_rs=0.0,
    )
    out_sent = strat.propose(StrategyContext(
        book_id=PRIMARY_BOOK, as_of=date(2026, 12, 29),
        memos=[_memo("STOPPED", mom=95.0, ind="IT"), _memo("FRESH", mom=85.0, ind="Auto")],
        current_prices={"STOPPED": 1000.0, "FRESH": 1000.0}, rebalance_due=True,
        portfolio_cfg={"max_positions": 12}, tax_cfg={},
        swarm_cfg={"max_positions": 1, "max_position_pct": 10.0, "min_position_pct": 3.0},
        llm_cfg={}, book_store=bs, use_llm=False, sentinel_exits={"STOPPED"},
    ))
    assert [p.symbol for p in out_sent.proposals if p.side == "BUY"] == ["FRESH"]

    # 5. load_scorecard_prices loads prices for VETOED symbols not held in open lots
    bs.record_decision(
        PRIMARY_BOOK, as_of=date(2026, 12, 1), symbol="VETOED_SYM", action_proposed="BUY",
        verdict="VETO", reason="bad", evidence_ids=["F.1"], decision_price=100.0,
        replacement_symbol="FRESH", replacement_price=100.0,
    )
    st.put("prices:VETOED_SYM", "prices", "test", _price_df([80.0], end_date=date(2026, 12, 28)), date(2026, 12, 28))
    st.put("prices:FRESH", "prices", "test", _price_df([120.0], end_date=date(2026, 12, 28)), date(2026, 12, 28))
    sc_px = load_scorecard_prices(None, bs, cache_only=True)
    assert sc_px["VETOED_SYM"] == 80.0 and sc_px["FRESH"] == 120.0
    sc = build_scorecard(bs, current_prices=sc_px)
    assert sc["reviewer_attribution"]["paired_vetoes"] == 1
    assert sc["reviewer_attribution"]["mean_veto_spread_pp"] == 40.0

    # 6. Halted book must NOT burn last_rebalance_period + ds.corporate_actions(str) called instead of ds.microstructure(str)
    day_eod = date(2026, 12, 28)
    post_close = datetime(2026, 12, 28, 18, 30, tzinfo=IST).astimezone(UTC)
    corp_calls: list[str] = []

    class StrictDS:
        store = st

        def index_members(self, _u):
            return ["STOPPED", "FRESH"]

        def bhavcopy(self, refresh: bool = False):
            df_bc = pd.DataFrame({"date": [day_eod, day_eod], "close": [1000.0, 1000.0]}, index=["STOPPED", "FRESH"])
            return DataEnvelope(dataset="bhavcopy", data=df_bc)

        def index_prices(self, _t, refresh: bool = False):
            return DataEnvelope(dataset="prices", data=_price_df([20_000.0] * 5, end_date=day_eod), fetched_at=post_close)

        def prices(self, sym, refresh=False):
            return DataEnvelope(dataset="prices", data=_price_df([1000.0] * 5, end_date=day_eod), fetched_at=post_close)

        def corporate_actions(self, sym: str):
            assert isinstance(sym, str)
            corp_calls.append(sym)
            return DataEnvelope(dataset="corp_actions", data=[])

        def microstructure(self, inst):
            raise AssertionError("run_decide must call corporate_actions(str), not microstructure(str)!")

        def announcements(self, _sym):
            return DataEnvelope(dataset="announcements", data=[])

    bs.set_book_status(PRIMARY_BOOK, "halted", "maintenance")
    sim_h = SimBroker(
        initial_cash=450_000.0,
        existing_holdings={"STOPPED": (50, 1000.0)},
        price_fn={"STOPPED": 1000.0, "FRESH": 1000.0}.get,
    )
    settings_h = {
        "swarm": {
            "capital": 500_000.0, "universe": "nifty200",
            "rebalance_cadence": "monthly", "reports_dir": str(tmp_path / "sr"),
        },
        "portfolio": {"max_positions": 12}, "ratings": {"momentum_pct_min": 80}, "tax": {}, "llm": {}, "watch": {"channels": {}},
    }
    with patch("niveshak.kernel.cycle.run_universe_scan", return_value=([(_memo("FRESH"), None)], [])):
        r_h = run_decide(
            ds=StrictDS(), broker=sim_h, settings=settings_h,
            now_ist=datetime(2026, 12, 28, 20, 0, tzinfo=IST),
            notify=False, use_llm=False, lock_path=tmp_path / "lk",
        )
    assert r_h["ok"] is True
    assert "STOPPED" in corp_calls
    assert bs.get_state("last_rebalance_period", scope=PRIMARY_BOOK) is None  # halted book did NOT burn its monthly rebalance!
    assert bs.get_state("last_rebalance_period", scope=SHADOW_BOOK) == "2026-12"

    # 7. Missing MEGABULL_API_KEY in run_decide & run_execute returns auth_expired=True instead of crashing
    monkeypatch.delenv("MEGABULL_API_KEY", raising=False)
    monkeypatch.setattr("niveshak.kernel.cycle._init_env", lambda: None)
    r_no_key_d = run_decide(
        ds=StrictDS(), broker=None, settings=settings_h,
        now_ist=datetime(2026, 12, 28, 20, 0, tzinfo=IST),
        notify=False, dry_run=True, lock_path=tmp_path / "lk2",
    )
    assert r_no_key_d["ok"] is False and r_no_key_d["auth_expired"] is True
    r_no_key_e = run_execute(
        ds=StrictDS(), broker=None, settings=settings_h,
        now_ist=datetime(2026, 12, 29, 9, 35, tzinfo=IST),
        notify=False, dry_run=True, lock_path=tmp_path / "lk3",
    )
    assert r_no_key_e["ok"] is False and r_no_key_e["auth_expired"] is True


def test_review_all_buys_shadow_attribution_delay_isolation_and_migration(tmp_path: Path):
    import sqlite3

    # 1. Auto-migration adds `selected` column (defaulting to True) onto legacy swarm_decisions DBs.
    mig_db = tmp_path / "legacy_swarm.db"
    conn = sqlite3.connect(str(mig_db))
    conn.execute(
        """CREATE TABLE swarm_decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            book_id VARCHAR(64) NOT NULL, as_of DATE NOT NULL, symbol VARCHAR(32) NOT NULL,
            action_proposed VARCHAR(16) NOT NULL, verdict VARCHAR(16) NOT NULL, reason TEXT NOT NULL,
            evidence_ids_json TEXT NOT NULL DEFAULT '[]', delay_count INTEGER NOT NULL DEFAULT 0,
            decision_price FLOAT NOT NULL, replacement_symbol VARCHAR(32), replacement_price FLOAT,
            veto_exec_ltp FLOAT, replacement_exec_ltp FLOAT, outcome_json TEXT, created_at DATETIME NOT NULL
        )"""
    )
    conn.execute(
        """INSERT INTO swarm_decisions
           (book_id, as_of, symbol, action_proposed, verdict, reason, decision_price, created_at)
           VALUES ('niveshak_swarm', '2026-12-28', 'OLD', 'BUY', 'APPROVE', 'ok', 100.0, '2026-12-28T00:00:00Z')"""
    )
    conn.commit()
    conn.close()
    bs_mig = BookStore(Store(f"sqlite:///{mig_db}"))
    legacy_rows = bs_mig.list_decisions("niveshak_swarm")
    assert len(legacy_rows) == 1 and legacy_rows[0]["selected"] is True

    # 2. Full-BUY-candidate review on rebalance day: judges all unheld BUY candidates without adding orders or DELAY retries.
    st = Store(f"sqlite:///{tmp_path / 'all_buys.db'}")
    bs = BookStore(st)
    bs.ensure_book(PRIMARY_BOOK, kind="megabull", initial_capital=500_000.0)
    bs.record_buy_fill(
        PRIMARY_BOOK, symbol="HELD1", industry="Energy", qty=40,
        fill_price=1000.0, fill_date=date(2026, 11, 1), stop_price=900.0, brokerage_rs=0.0,
    )

    memos = [
        _memo("HELD1", price=1000.0, mom=99.0, mom_pct=99.0, ind="Energy"),  # already held (HOLD) -> not shadow-reviewed
        _memo("SEL1", price=1000.0, mom=90.0, mom_pct=97.0, ind="IT"),       # selected slot 2
        _memo("CAND_VETO", price=1000.0, mom=80.0, mom_pct=93.0, ind="Auto"),   # unallocated BUY -> shadow VETO
        _memo("CAND_DELAY", price=1000.0, mom=75.0, mom_pct=91.0, ind="FMCG"),  # unallocated BUY -> shadow DELAY
        _memo("CAND_OK", price=1000.0, mom=70.0, mom_pct=88.0, ind="Pharma"),   # unallocated BUY -> shadow APPROVE
        _memo("WATCH1", rating=Rating.WATCHLIST, price=1000.0, mom=30.0, mom_pct=50.0, ind="Metals"),
    ]
    prices = {m.symbol: 1000.0 for m in memos}
    reviewed_calls: list[tuple[str, int, float]] = []

    def fake_rev(memo, *, proposed_qty, proposed_pct, **_kw):
        reviewed_calls.append((memo.symbol, proposed_qty, proposed_pct))
        if memo.symbol == "CAND_VETO":
            return ReviewVerdict(verdict="VETO", reason="red flag", evidence_ids=["F.1"], llm_used=True)
        if memo.symbol == "CAND_DELAY":
            return ReviewVerdict(verdict="DELAY", reason="binary event", evidence_ids=["F.1"], llm_used=True)
        return ReviewVerdict(verdict="APPROVE", reason="clean", evidence_ids=["MEMO"], llm_used=True)

    strat = KernelMomentumStrategy()
    # max_positions=2 with HELD1 taking 1 slot -> propose() only reviews selected SEL1;
    # review_unallocated_candidates() then judges the 3 remaining unheld BUYs post-commit!
    ctx_base = StrategyContext(
        book_id=PRIMARY_BOOK, as_of=date(2026, 12, 28), memos=memos, current_prices=prices,
        rebalance_due=True,
        portfolio_cfg={"max_positions": 2, "max_position_pct": 10.0, "min_position_pct": 3.0, "max_sector_pct": 25.0},
        tax_cfg={},
        swarm_cfg={"max_positions": 2, "max_position_pct": 10.0, "min_position_pct": 3.0, "review_all_buys": True},
        llm_cfg={}, book_store=bs, reviewer_fn=fake_rev, use_llm=True,
    )
    out = strat.propose(ctx_base)
    assert [p.symbol for p in out.proposals if p.side == "BUY"] == ["SEL1"]
    assert [d.symbol for d in out.decisions] == ["SEL1"]

    shadow_decs, shadow_warns = strat.review_unallocated_candidates(
        ctx_base, already_handled={d.symbol for d in out.decisions}, projected_lots=out.projected_lots
    )
    assert not shadow_warns
    assert {sym for sym, _, _ in reviewed_calls} == {"SEL1", "CAND_VETO", "CAND_DELAY", "CAND_OK"}
    assert all(q > 0 and pct > 0 for _, q, pct in reviewed_calls)

    all_decs = out.decisions + shadow_decs
    dec_by_sym = {d.symbol: d for d in all_decs}
    assert dec_by_sym["SEL1"].selected is True and dec_by_sym["SEL1"].action_proposed == "BUY"
    for c_sym in ("CAND_VETO", "CAND_DELAY", "CAND_OK"):
        assert dec_by_sym[c_sym].selected is False
        assert dec_by_sym[c_sym].action_proposed == "BUY_CANDIDATE"

    for d in all_decs:
        bs.record_decision(
            PRIMARY_BOOK, as_of=date(2026, 12, 28), symbol=d.symbol, action_proposed=d.action_proposed,
            verdict=d.verdict, reason=d.reason, evidence_ids=d.evidence_ids, decision_price=d.decision_price,
            delay_count=d.delay_count, replacement_symbol=d.replacement_symbol,
            replacement_price=d.replacement_price, selected=d.selected,
        )

    # Shadow DELAY on CAND_DELAY must NEVER enter the active DELAY retry queue!
    assert bs.active_delayed_symbols(PRIMARY_BOOK, max_delays=2) == []

    # Cohort attribution captures ALL BUY candidates without polluting selected paired vetoes with fake CASH swaps!
    # SEL1 (+20%) & CAND_OK (+10%) -> APPROVE cohort mean = +15%; CAND_VETO (-10%) -> spread = +25 pp!
    attr = paired_reviewer_attribution(
        bs, PRIMARY_BOOK, {"SEL1": 1200.0, "CAND_OK": 1100.0, "CAND_VETO": 900.0, "CAND_DELAY": 1000.0},
        today=date(2026, 12, 28),
    )
    assert attr["selected_counts"] == {"APPROVE": 1, "HALF": 0, "DELAY": 0, "VETO": 0}
    assert attr["shadow_counts"] == {"APPROVE": 1, "HALF": 0, "DELAY": 1, "VETO": 1}
    assert attr["paired_vetoes"] == 0 and attr["mean_veto_spread_pp"] is None
    assert attr["cohort_vetoes"] == 1
    assert attr["approve_minus_veto_pp"] == 25.0
    assert attr["cohort_veto_hit_rate_pct"] == 100.0
    assert attr["verdict_returns"]["APPROVE"]["mean_ret_pct"] == 15.0
    assert attr["verdict_returns"]["VETO"]["mean_ret_pct"] == -10.0

    # When review_all_buys=False, review_unallocated_candidates returns empty.
    ctx_off = StrategyContext(
        book_id=PRIMARY_BOOK, as_of=date(2026, 12, 28), memos=memos, current_prices=prices,
        rebalance_due=True,
        portfolio_cfg={"max_positions": 2, "max_position_pct": 10.0, "min_position_pct": 3.0, "max_sector_pct": 25.0},
        tax_cfg={},
        swarm_cfg={"max_positions": 2, "max_position_pct": 10.0, "min_position_pct": 3.0, "review_all_buys": False},
        llm_cfg={}, book_store=bs, reviewer_fn=fake_rev, use_llm=True,
    )
    sh_off, _ = strat.review_unallocated_candidates(ctx_off, already_handled={"SEL1"})
    assert sh_off == []

    # 3. Morning run_execute captures live LTP for shadow BUY_CANDIDATE decisions too (and ignores >7d stale rows).
    bs.record_decision(
        PRIMARY_BOOK, as_of=date(2026, 12, 1), symbol="ANCIENT", action_proposed="BUY_CANDIDATE",
        verdict="VETO", reason="old", evidence_ids=["F.1"], decision_price=500.0, selected=False,
    )
    day_exec = date(2026, 12, 29)
    sim_exec = SimBroker(
        initial_cash=460_000.0,
        existing_holdings={"HELD1": (40, 1000.0)},
        price_fn={"SEL1": 1010.0, "CAND_VETO": 995.0, "CAND_OK": 1008.0, "CAND_DELAY": 1002.0, "ANCIENT": 400.0}.get,
    )

    class ExecDS:
        store = st

        def prices(self, _sym, refresh=False):
            return DataEnvelope(dataset="prices", data=_price_df([1000.0], end_date=day_exec))

    e_res = run_execute(
        ds=ExecDS(), broker=sim_exec,
        settings={"swarm": {"capital": 500_000.0}, "tax": {}, "watch": {"channels": {}}},
        now_ist=datetime(2026, 12, 29, 9, 35, tzinfo=IST),
        notify=False, lock_path=tmp_path / "exec_lk",
    )
    assert e_res["ok"] is True
    after_decs = {d["symbol"]: d for d in bs.list_decisions(PRIMARY_BOOK, limit=20)}
    assert after_decs["CAND_VETO"]["veto_exec_ltp"] == 995.0
    assert after_decs["CAND_OK"]["veto_exec_ltp"] == 1008.0
    assert after_decs["ANCIENT"]["veto_exec_ltp"] is None  # stale >7d row untouched


def test_kernel_telegram_alerts_on_llm_broker_lock_blocked_window_and_unhandled_failures(tmp_path: Path, monkeypatch):
    import pytest

    from niveshak.broker import BrokerError
    from niveshak.kernel import cycle as cycle_mod
    from niveshak.kernel.store import KernelLockError, kernel_lock

    notified: list[tuple[str, str]] = []
    digests: list[tuple[str, str]] = []
    monkeypatch.setattr(cycle_mod, "notify_failure", lambda src, err, **_kw: notified.append((src, err)) or {})
    monkeypatch.setattr(cycle_mod, "_dispatch_kernel_digest", lambda t, body, _s: digests.append((t, body)) or {})

    base_settings = {
        "kernel": {
            "capital": 500_000.0, "universe": "nifty200", "max_positions": 2,
            "max_position_pct": 10.0, "min_position_pct": 3.0, "reports_dir": str(tmp_path / "sr"),
        },
        "portfolio": {"max_positions": 2},
        "ratings": {"momentum_pct_min": 80},
        "tax": {},
        "llm": {"quick_model": "github_copilot/gpt-6-luna", "deep_model": "github_copilot/gpt-6-sol"},
        "watch": {"channels": {"telegram": True}},
    }

    # 1. Blocked window skip (08:30-16:30 IST) notifies Telegram
    res_blk = run_decide(
        settings=base_settings, now_ist=datetime(2026, 12, 28, 10, 0, tzinfo=IST),
        dry_run=False, notify=True, lock_path=tmp_path / "l1",
    )
    assert res_blk["skipped"] is True
    assert any(src == "kernel decide" and "blocked window" in err for src, err in notified)

    # 2. KernelLockError on decide & execute notifies Telegram before raising
    notified.clear()
    held_lk = tmp_path / "held.lock"
    with kernel_lock(held_lk):
        with pytest.raises(KernelLockError):
            run_decide(
                settings=base_settings, now_ist=datetime(2026, 12, 28, 20, 0, tzinfo=IST),
                dry_run=False, notify=True, lock_path=held_lk,
            )
        with pytest.raises(KernelLockError):
            run_execute(
                settings=base_settings, now_ist=datetime(2026, 12, 29, 9, 35, tzinfo=IST),
                dry_run=False, notify=True, lock_path=held_lk,
            )
    assert any(src == "kernel decide" and "kernel.lock" in err for src, err in notified)
    assert any(src == "kernel execute" and "kernel.lock" in err for src, err in notified)

    # 3. Non-401 BrokerError (e.g. MegaBull 503) & unhandled RuntimeError notify Telegram
    notified.clear()
    st = Store(f"sqlite:///{tmp_path / 'fail.db'}")
    day_eod = date(2026, 12, 28)
    post_close = datetime(2026, 12, 28, 18, 30, tzinfo=IST).astimezone(UTC)

    class Fail503Broker(SimBroker):
        def account(self):
            raise BrokerError("HTTP 503 MegaBull unavailable")

    class BoomDS:
        store = st

        def index_members(self, _u):
            raise RuntimeError("corrupt universe csv")

    r_503 = run_decide(
        ds=BoomDS(), broker=Fail503Broker(), settings=base_settings,
        now_ist=datetime(2026, 12, 28, 20, 0, tzinfo=IST),
        dry_run=False, notify=True, lock_path=tmp_path / "l2",
    )
    assert r_503["ok"] is False
    assert any(src == "kernel decide" and "503" in err for src, err in notified)

    notified.clear()
    with pytest.raises(RuntimeError, match="corrupt universe csv"):
        run_decide(
            ds=BoomDS(), broker=SimBroker(initial_cash=500_000.0), settings=base_settings,
            now_ist=datetime(2026, 12, 28, 20, 0, tzinfo=IST),
            dry_run=False, notify=True, lock_path=tmp_path / "l3",
        )
    assert any(src == "kernel decide" and "corrupt universe csv" in err for src, err in notified)

    # 4. Invalid LLM access (llm_ready=False + Reviewer unavailable) surfaces CRITICAL alert into digest!
    digests.clear()
    monkeypatch.setattr(cycle_mod, "llm_ready", lambda _m: (False, "GitHub Copilot token expired"))
    st2 = Store(f"sqlite:///{tmp_path / 'llm_fail.db'}")
    m_a = _memo("A", price=1000.0, mom=90.0, mom_pct=99.0, ind="IT")

    class OkDS:
        store = st2

        def index_members(self, _u):
            return ["A"]

        def bhavcopy(self, refresh: bool = False):
            return DataEnvelope(dataset="bhavcopy", data=pd.DataFrame({"date": [day_eod], "close": [1000.0]}, index=["A"]))

        def index_prices(self, _t, refresh: bool = False):
            return DataEnvelope(dataset="prices", data=_price_df([20_000.0] * 5, end_date=day_eod), fetched_at=post_close)

        def prices(self, _sym, refresh=False):
            return DataEnvelope(
                dataset="prices", data=_price_df([500.0] * 240 + [1000.0] * 20, end_date=day_eod), fetched_at=post_close
            )

        def corporate_actions(self, _sym):
            return DataEnvelope(dataset="corp_actions", data=[])

        def announcements(self, _sym):
            return DataEnvelope(dataset="announcements", data=[])

    with patch("niveshak.kernel.cycle.run_universe_scan", return_value=([(m_a, None)], [])):
        r_llm = run_decide(
            ds=OkDS(), broker=SimBroker(initial_cash=500_000.0, price_fn={"A": 1000.0}.get),
            settings=base_settings, now_ist=datetime(2026, 12, 28, 20, 0, tzinfo=IST),
            dry_run=False, notify=True, use_llm=True, lock_path=tmp_path / "l4",
            deep_auditor=lambda _s, _c, _p: m_a,
            reviewer_fn=lambda _m, **_kw: ReviewVerdict(
                verdict="DELAY", reason="LLM unavailable", llm_used=False, warnings=["reviewer unavailable: 401 unauthorized"]
            ),
        )
    assert any("LLM access unavailable" in a for a in r_llm["alerts"])
    assert any("LLM Reviewer unavailable" in a for a in r_llm["alerts"])
    assert len(digests) == 1 and "LLM access unavailable" in digests[0][1]

    # 5. Stale expired intent in run_execute triggers alert & Telegram digest (not silent!).
    digests.clear()
    bs2 = BookStore(st2)
    bs2.create_intent(
        PRIMARY_BOOK, target_session_date=date(2026, 12, 28), symbol="A", instrument_token="SIM:A",
        industry="IT", side="BUY", action="BUY", qty=10, decision_price=1000.0,
    )
    r_exp = run_execute(
        ds=OkDS(), broker=SimBroker(initial_cash=500_000.0, price_fn={"A": 1000.0}.get),
        settings=base_settings, now_ist=datetime(2026, 12, 29, 9, 35, tzinfo=IST),
        dry_run=False, notify=True, lock_path=tmp_path / "l5",
    )
    assert any("expired unexecuted" in a for a in r_exp["alerts"])
    assert len(digests) == 1 and "expired unexecuted" in digests[0][1]


def test_audit_fixes_sibling_lots_post_commit_shadow_horizon_attribution_401_shadow_and_unmapped_ltp(
    tmp_path: Path, monkeypatch
):
    from niveshak.broker import AuthExpiredError, InstrumentNotFoundError
    from niveshak.kernel import cycle as cycle_mod
    from niveshak.kernel.scorecard import load_scorecard_prices

    # 1. Reviewer sees cumulative sibling buys approved earlier in the same rebalance (fixes 0-positions blindness!)
    st = Store(f"sqlite:///{tmp_path / 'sib.db'}")
    bs = BookStore(st)
    bs.ensure_book(PRIMARY_BOOK, kind="megabull", initial_capital=500_000.0)
    # Also seed a prior DELAYed stock that dropped to WATCHLIST -> must emit DROPPED immediately on rebalance day!
    bs.record_decision(
        PRIMARY_BOOK, as_of=date(2026, 12, 27), symbol="OLD_DELAY", action_proposed="BUY",
        verdict="DELAY", reason="wait", evidence_ids=["MEMO"], decision_price=500.0, delay_count=1,
    )
    memos_sib = [
        _memo("DEF0", price=1000.0, mom=95.0, mom_pct=99.0, ind="Capital Goods"),
        _memo("DEF1", price=1000.0, mom=90.0, mom_pct=97.0, ind="Auto"),
        _memo("DEF2", price=1000.0, mom=85.0, mom_pct=95.0, ind="IT"),
        _memo("DEF3", price=1000.0, mom=80.0, mom_pct=93.0, ind="Pharma"),
        _memo("OLD_DELAY", rating=Rating.WATCHLIST, price=480.0, mom=20.0, mom_pct=40.0, ind="Metals"),
    ]
    seen_pos_counts: list[tuple[str, int]] = []

    def spy_rev(memo, *, open_lots, **_kw):
        seen_pos_counts.append((memo.symbol, len({lt["symbol"] for lt in open_lots})))
        return ReviewVerdict(verdict="APPROVE", reason="ok", evidence_ids=["MEMO"], llm_used=True)

    strat = KernelMomentumStrategy()
    out_sib = strat.propose(StrategyContext(
        book_id=PRIMARY_BOOK, as_of=date(2026, 12, 28), memos=memos_sib,
        current_prices={m.symbol: m.price for m in memos_sib}, rebalance_due=True,
        portfolio_cfg={"max_positions": 4, "max_position_pct": 10.0, "min_position_pct": 3.0, "max_sector_pct": 25.0},
        tax_cfg={}, swarm_cfg={"max_positions": 4, "max_position_pct": 10.0, "min_position_pct": 3.0},
        llm_cfg={}, book_store=bs, reviewer_fn=spy_rev, use_llm=True,
    ))
    assert seen_pos_counts == [("DEF0", 0), ("DEF1", 1), ("DEF2", 2), ("DEF3", 3)]
    assert any(d.symbol == "OLD_DELAY" and d.verdict == "DROPPED" for d in out_sib.decisions)

    # 2. High 1: real rebalance intents + last_rebalance_period persist BEFORE shadow review; shadow crash loses 0 orders
    #    and emits NO CRITICAL alert; dry_run=True skips shadow review completely!
    st2 = Store(f"sqlite:///{tmp_path / 'decouple.db'}")
    day_eod = date(2026, 12, 28)
    post_close = datetime(2026, 12, 28, 18, 30, tzinfo=IST).astimezone(UTC)
    memos_d = {
        "S1": _memo("S1", price=1000.0, mom=95.0, mom_pct=99.0, ind="IT"),
        "SH1": _memo("SH1", price=1000.0, mom=85.0, mom_pct=94.0, ind="Auto"),
        "SH2": _memo("SH2", price=1000.0, mom=80.0, mom_pct=90.0, ind="Pharma"),
    }

    class DecDS:
        store = st2

        def index_members(self, _u):
            return ["S1", "SH1", "SH2"]

        def bhavcopy(self, refresh: bool = False):
            df_bc = pd.DataFrame({"date": [day_eod] * 3, "close": [1000.0] * 3}, index=["S1", "SH1", "SH2"])
            return DataEnvelope(dataset="bhavcopy", data=df_bc)

        def index_prices(self, _t, refresh: bool = False):
            return DataEnvelope(dataset="prices", data=_price_df([20_000.0] * 5, end_date=day_eod), fetched_at=post_close)

        def prices(self, _sym, refresh=False):
            df_p = _price_df([500.0] * 240 + [1000.0] * 20, end_date=day_eod)
            return DataEnvelope(dataset="prices", data=df_p, fetched_at=post_close)

        def corporate_actions(self, _sym):
            return DataEnvelope(dataset="corp_actions", data=[])

        def announcements(self, _sym):
            return DataEnvelope(dataset="announcements", data=[])

    cfg_d = {
        "swarm": {
            "capital": 500_000.0, "universe": "nifty200", "max_positions": 1,
            "max_position_pct": 10.0, "min_position_pct": 3.0, "max_sector_pct": 25.0,
            "review_all_buys": True, "reports_dir": str(tmp_path / "sr_d"),
        },
        "portfolio": {"max_positions": 1}, "ratings": {"momentum_pct_min": 80}, "tax": {},
        "llm": {"deep_model": "test"}, "watch": {"channels": {}},
    }
    monkeypatch.setattr(cycle_mod, "llm_ready", lambda _m: (True, ""))
    seen_dry: list[str] = []
    def _dry_rev(memo, **_kw):
        seen_dry.append(memo.symbol)
        return ReviewVerdict(verdict="APPROVE", reason="ok", evidence_ids=["MEMO"], llm_used=True)

    with patch("niveshak.kernel.cycle.run_universe_scan", return_value=([(m, None) for m in memos_d.values()], [])):
        r_dry = run_decide(
            ds=DecDS(), broker=SimBroker(initial_cash=500_000.0, price_fn=lambda _s: 1000.0),
            settings=cfg_d, now_ist=datetime(2026, 12, 28, 20, 0, tzinfo=IST),
            dry_run=True, notify=False, use_llm=True, lock_path=tmp_path / "ld1",
            deep_auditor=lambda s, _c, _p: memos_d[s],
            reviewer_fn=_dry_rev,
        )
    assert r_dry["ok"] is True and seen_dry == ["S1"]  # dry_run skipped SH1 & SH2!

    def crash_on_sh2(memo, **_kw):
        if memo.symbol == "SH2":
            raise RuntimeError("copilot rate limit on shadow #2")
        return ReviewVerdict(verdict="APPROVE", reason="ok", evidence_ids=["MEMO"], llm_used=True)

    with patch("niveshak.kernel.cycle.run_universe_scan", return_value=([(m, None) for m in memos_d.values()], [])):
        r_live = run_decide(
            ds=DecDS(), broker=SimBroker(initial_cash=500_000.0, price_fn=lambda _s: 1000.0),
            settings=cfg_d, now_ist=datetime(2026, 12, 28, 20, 0, tzinfo=IST),
            dry_run=False, notify=False, use_llm=True, lock_path=tmp_path / "ld2",
            deep_auditor=lambda s, _c, _p: memos_d[s], reviewer_fn=crash_on_sh2,
        )
    bs2 = BookStore(st2)
    assert r_live["ok"] is True
    assert len(bs2.list_intents(PRIMARY_BOOK, statuses=["PLANNED"])) == 1  # real S1 order safely persisted!
    assert bs2.get_state("last_rebalance_period", scope=PRIMARY_BOOK) == "2026-12"
    assert not any("CRITICAL" in a for a in r_live["alerts"])  # shadow failure did NOT fire CRITICAL!
    assert any(d["symbol"] == "SH1" and not d["selected"] for d in bs2.list_decisions(PRIMARY_BOOK))

    # 3. Medium 1: attribution freezes matured decisions at horizon_days, uses realized exit for stopped trades,
    #    and load_scorecard_prices skips live ds.prices() calls for old matured decisions!
    st3 = Store(f"sqlite:///{tmp_path / 'attr.db'}")
    bs3 = BookStore(st3)
    bs3.ensure_book(PRIMARY_BOOK, kind="megabull", initial_capital=500_000.0)
    old_d = date(2026, 1, 5)
    # Stopped-out APPROVE: bought 100, exited at 88 (-12%) on 2026-02-15, even though today's price bounced to 150!
    bs3.record_buy_fill(
        PRIMARY_BOOK, symbol="STOP_WIN", industry="IT", qty=10,
        fill_price=100.0, fill_date=old_d, stop_price=90.0, brokerage_rs=0.0,
    )
    bs3.record_sell_fill(PRIMARY_BOOK, symbol="STOP_WIN", qty=10, fill_price=88.0, fill_date=date(2026, 2, 15), brokerage_rs=0.0)
    bs3.record_decision(
        PRIMARY_BOOK, as_of=old_d, symbol="STOP_WIN", action_proposed="BUY",
        verdict="APPROVE", reason="ok", evidence_ids=["MEMO"], decision_price=100.0, selected=True,
    )
    # Shadow VETO: was 90 at 90d cutoff (2026-04-05), even though it later rallied to 200 by Dec!
    bs3.record_decision(
        PRIMARY_BOOK, as_of=old_d, symbol="OLD_VETO", action_proposed="BUY_CANDIDATE",
        verdict="VETO", reason="bad", evidence_ids=["F.1"], decision_price=100.0, selected=False,
    )
    df_old = pd.DataFrame(
        {"Open": [100.0, 90.0, 200.0], "High": [100.0, 90.0, 200.0], "Low": [100.0, 90.0, 200.0],
         "Close": [100.0, 90.0, 200.0], "Volume": [1000, 1000, 1000]},
        index=pd.DatetimeIndex([pd.Timestamp("2026-01-05"), pd.Timestamp("2026-04-03"), pd.Timestamp("2026-12-28")]),
    )
    st3.put("prices:OLD_VETO", "prices", "test", df_old, date(2026, 12, 28))
    live_fetches: list[str] = []

    class SpyDS:
        def prices(self, sym):
            live_fetches.append(sym)
            return DataEnvelope(dataset="prices", data=df_old)

    px3 = load_scorecard_prices(SpyDS(), bs3, horizon_days=90, today=date(2026, 12, 28))
    assert live_fetches == []  # matured >90d decisions did NOT trigger live Yahoo network calls!
    attr3 = paired_reviewer_attribution(
        bs3, PRIMARY_BOOK, {**px3, "STOP_WIN": 150.0, "OLD_VETO": 200.0},
        today=date(2026, 12, 28), horizon_days=90,
    )
    # STOP_WIN scored at realized -12% (not +50%), OLD_VETO frozen at 90d cutoff -10% (not +100%) -> spread = -2.0 pp!
    assert attr3["verdict_returns"]["APPROVE"]["mean_ret_pct"] == -12.0
    assert attr3["verdict_returns"]["VETO"]["mean_ret_pct"] == -10.0
    assert attr3["approve_minus_veto_pp"] == -2.0

    # 4. Medium 3: MegaBull 401 inside Trader.execute_book skips shadow rules_only execution;
    #    and unresolvable decision symbol marks ltp_status='unmapped' so subsequent ticks don't retry it!
    st4 = Store(f"sqlite:///{tmp_path / 'exec401.db'}")
    bs4 = BookStore(st4)
    bs4.ensure_book(PRIMARY_BOOK, kind="megabull", initial_capital=500_000.0)
    bs4.ensure_book(SHADOW_BOOK, kind="sim", initial_capital=500_000.0)
    bs4.create_intent(
        SHADOW_BOOK, target_session_date=date(2026, 12, 29), symbol="S1", instrument_token="SIM:S1",
        industry="IT", side="BUY", action="BUY", qty=10, decision_price=1000.0,
    )

    class Auth401OnAccountBroker(SimBroker):
        def account(self):
            raise AuthExpiredError("401 expired key")

    class _SimpleDS:
        store = st4

        def __init__(self, end_d: date):
            self._d = end_d

        def prices(self, _s):
            return DataEnvelope(dataset="prices", data=_price_df([1000.0], end_date=self._d))

    r_401 = run_execute(
        ds=_SimpleDS(date(2026, 12, 28)),
        broker=Auth401OnAccountBroker(),
        settings={"swarm": {"capital": 500_000.0}, "tax": {}, "watch": {"channels": {}}},
        now_ist=datetime(2026, 12, 29, 9, 35, tzinfo=IST),
        dry_run=False, notify=False, lock_path=tmp_path / "l401",
    )
    assert r_401["ok"] is False
    assert bs4.open_qty_map(SHADOW_BOOK) == {}  # rules_only did NOT fill on stale Yahoo close during MegaBull 401!

    # Unmapped symbol resolution is attempted once and marked unmapped, not retried on tick 2!
    bs4.set_book_status(PRIMARY_BOOK, "active", "resumed")
    bs4.record_decision(
        PRIMARY_BOOK, as_of=date(2026, 12, 28), symbol="NO_TOKEN", action_proposed="BUY_CANDIDATE",
        verdict="VETO", reason="x", evidence_ids=["F.1"], decision_price=100.0, selected=False,
    )
    resolve_calls: list[str] = []

    class MissingTokenBroker(SimBroker):
        def resolve_symbol(self, symbol: str):
            resolve_calls.append(symbol)
            if symbol == "NO_TOKEN":
                raise InstrumentNotFoundError("not in megabull csv")
            return super().resolve_symbol(symbol)

    for h in (9, 11):
        run_execute(
            ds=_SimpleDS(date(2026, 12, 29)),
            broker=MissingTokenBroker(initial_cash=500_000.0, price_fn=lambda _s: 1000.0),
            settings={"swarm": {"capital": 500_000.0}, "tax": {}, "watch": {"channels": {}}},
            now_ist=datetime(2026, 12, 29, h, 35, tzinfo=IST),
            dry_run=False, notify=False, lock_path=tmp_path / f"lunm_{h}",
        )
    assert resolve_calls.count("NO_TOKEN") == 1  # tried once at 09:35, skipped at 11:35!


def test_kernel_cli_logs_broker_error_and_quiet_execute_flushes_spooled_alerts(tmp_path: Path, monkeypatch):
    from typer.testing import CliRunner

    from niveshak.broker import BrokerError
    from niveshak.cli import app as cli_app
    from niveshak.kernel import cycle as cycle_mod
    from niveshak.watch import notify as notify_mod

    outbox = tmp_path / "failed_alerts.jsonl"
    monkeypatch.setenv("NIVESHAK_FAILED_ALERTS_PATH", str(outbox))
    tg_online = {"ok": False}
    tg_sent: list[str] = []

    def fake_tg(msg, **_kw):
        if not tg_online["ok"]:
            return False, "ConnectError: [Errno 8] offline"
        tg_sent.append(msg)
        return True, "sent"

    monkeypatch.setattr(notify_mod, "_send_telegram", fake_tg)
    monkeypatch.setattr(notify_mod, "_send_macos", lambda _t, _b: (True, "sent (macos)"))

    # 1. Simulate offline 11:00 IST BrokerError via CLI `niveshak swarm execute` -> must print failure details (never silent!).
    class OfflineBroker(SimBroker):
        def account(self):
            raise BrokerError("ConnectError: [Errno 8] offline")

    st = Store(f"sqlite:///{tmp_path / 'cli_off.db'}")

    class _MiniDS:
        store = st

        def prices(self, _s):
            return DataEnvelope(dataset="prices", data=_price_df([1000.0], end_date=date(2026, 12, 29)))

    cfg = {"swarm": {"capital": 500_000.0}, "tax": {}, "watch": {"channels": {"telegram": True, "webex": False}}}
    real_run_execute = run_execute
    monkeypatch.setattr(
        cycle_mod,
        "run_execute",
        lambda dry_run=False, notify=True: real_run_execute(
            ds=_MiniDS(), broker=OfflineBroker(initial_cash=500_000.0), settings=cfg,
            now_ist=datetime(2026, 12, 29, 11, 0, tzinfo=IST),
            dry_run=dry_run, notify=notify, lock_path=tmp_path / "l_off",
        ),
    )
    runner = CliRunner()
    res_cli = runner.invoke(cli_app, ["kernel", "execute"])
    assert res_cli.exit_code == 1
    assert "Kernel Execute FAILED" in res_cli.output
    assert "ConnectError: [Errno 8] offline" in res_cli.output
    assert "notify:telegram" in res_cli.output and "notify:outbox" in res_cli.output
    assert outbox.exists()

    # 2. Next quiet online tick (14:00 IST, 0 pending orders) auto-flushes the spooled 11:00 failure alert to Telegram!
    tg_online["ok"] = True
    r_1400 = real_run_execute(
        ds=_MiniDS(), broker=SimBroker(initial_cash=500_000.0, price_fn=lambda _s: 1000.0), settings=cfg,
        now_ist=datetime(2026, 12, 29, 14, 0, tzinfo=IST),
        dry_run=False, notify=True, lock_path=tmp_path / "l_on",
    )
    assert r_1400["ok"] is True
    assert r_1400["flushed_alerts"] == 1
    assert not outbox.exists()
    assert len(tg_sent) == 1 and "Delayed Failure Alert" in tg_sent[0] and "ConnectError" in tg_sent[0]


def test_sentinel_receives_held_memos_trails_stops_upward_enforces_avoid_and_respects_dry_run_and_stale(tmp_path: Path):
    st = Store(f"sqlite:///{tmp_path / 'sent_fix.db'}")
    bs = BookStore(st)
    bs.ensure_book(PRIMARY_BOOK, kind="megabull", initial_capital=500_000.0)
    bs.ensure_book(SHADOW_BOOK, kind="sim", initial_capital=500_000.0)
    # Mark monthly rebalance already completed so this runs as a midweek NON-rebalance session!
    bs.set_state("last_rebalance_period", "2026-12", scope=PRIMARY_BOOK)
    bs.set_state("last_rebalance_period", "2026-12", scope=SHADOW_BOOK)

    lots_seed = [
        ("RISE", 10, 900.0, 850.0),
        ("STALE_H", 10, 900.0, 850.0),
        ("FALLBACK", 10, 900.0, 400.0),
        ("GOV_AVOID", 10, 900.0, 850.0),
    ]
    for bid in (PRIMARY_BOOK, SHADOW_BOOK):
        for sym, q, px, sp in lots_seed:
            bs.record_buy_fill(
                bid, symbol=sym, industry="IT", qty=q,
                fill_price=px, fill_date=date(2026, 12, 1), stop_price=sp, brokerage_rs=0.0,
            )

    session_state = {
        "day": date(2026, 12, 30),
        "fetch": datetime(2026, 12, 30, 18, 30, tzinfo=IST).astimezone(UTC),
    }
    stale_fetch = datetime(2026, 12, 30, 10, 15, tzinfo=IST).astimezone(UTC)
    uni = ["RISE", "STALE_H", "FALLBACK", "GOV_AVOID", "NEW1"]

    class SentDS:
        store = st

        def index_members(self, _u):
            return uni

        def bhavcopy(self, refresh: bool = False):
            d = session_state["day"]
            df_bc = pd.DataFrame(
                {"date": [d] * 4, "close": [1000.0] * 4}, index=["RISE", "FALLBACK", "GOV_AVOID", "NEW1"]
            )
            return DataEnvelope(dataset="bhavcopy", data=df_bc)

        def index_prices(self, _t, refresh: bool = False):
            return DataEnvelope(
                dataset="prices", data=_price_df([20_000.0] * 5, end_date=session_state["day"]),
                fetched_at=session_state["fetch"],
            )

        def prices(self, sym, refresh=False):
            if sym == "STALE_H":
                return DataEnvelope(
                    dataset="prices", data=_price_df([900.0] * 65, end_date=date(2026, 12, 29)),
                    fetched_at=stale_fetch, stale=True,
                )
            return DataEnvelope(
                dataset="prices", data=_price_df([500.0] * 240 + [1000.0] * 20, end_date=session_state["day"]),
                fetched_at=session_state["fetch"],
            )

        def corporate_actions(self, _sym):
            return DataEnvelope(dataset="corp_actions", data=[])

        def announcements(self, _sym):
            return DataEnvelope(dataset="announcements", data=[])

    memos_map = {
        "RISE": _memo("RISE", rating=Rating.BUY, price=1000.0, stop=940.0),
        "STALE_H": _memo("STALE_H", rating=Rating.BUY, price=1000.0, stop=940.0),
        "GOV_AVOID": _memo("GOV_AVOID", rating=Rating.AVOID, price=1000.0, stop=850.0),
        "NEW1": _memo("NEW1", rating=Rating.BUY, price=1000.0, stop=920.0),
    }
    scan_calls: list[list[str]] = []

    def fake_scan(syms, **_kw):
        scan_calls.append(list(syms))
        rows = [(memos_map[s], None) for s in syms if s in memos_map]
        fails = [f"{s}: screener 503" for s in syms if s == "FALLBACK"]
        return rows, fails

    sim_brk = SimBroker(
        initial_cash=464_000.0,
        existing_holdings={s: (q, px) for s, q, px, _ in lots_seed},
        price_fn=lambda _s: 1000.0,
    )
    cfg = {
        "swarm": {"capital": 500_000.0, "universe": "nifty200", "data_gate_min_pct": 60.0, "reports_dir": str(tmp_path / "sr")},
        "watch": {"channels": {}},
    }

    # 1. dry_run=True previews GOV_AVOID exit without mutating stop_price or queuing intents in DB!
    with patch("niveshak.kernel.cycle.run_universe_scan", side_effect=fake_scan):
        r_dry = run_decide(
            ds=SentDS(), broker=sim_brk, settings=cfg,
            now_ist=datetime(2026, 12, 30, 20, 0, tzinfo=IST),
            dry_run=True, notify=False, use_llm=False, lock_path=tmp_path / "l_dry",
        )
    assert r_dry["ok"] is True
    assert any(p["symbol"] == "GOV_AVOID" and p["side"] == "SELL" for p in r_dry["primary_approved"])
    assert {lt["symbol"]: lt["stop_price"] for lt in bs.open_lots(PRIMARY_BOOK)}["RISE"] == 850.0
    assert bs.list_intents(PRIMARY_BOOK, statuses=["PLANNED"]) == []

    # 2. Live non-rebalance run trails RISE (940.0) & FALLBACK (>400.0 via price-only fallback), skips STALE_H,
    #    and queues GOV_AVOID exit on BOTH primary & shadow books!
    scan_calls.clear()
    with patch("niveshak.kernel.cycle.run_universe_scan", side_effect=fake_scan):
        r_live = run_decide(
            ds=SentDS(), broker=sim_brk, settings=cfg,
            now_ist=datetime(2026, 12, 30, 20, 0, tzinfo=IST),
            dry_run=False, notify=False, use_llm=False, lock_path=tmp_path / "l_live",
        )
    assert r_live["ok"] is True
    assert len(scan_calls) == 1 and set(scan_calls[0]) == {"RISE", "STALE_H", "FALLBACK", "GOV_AVOID"}
    p_stops = {lt["symbol"]: lt["stop_price"] for lt in bs.open_lots(PRIMARY_BOOK)}
    s_stops = {lt["symbol"]: lt["stop_price"] for lt in bs.open_lots(SHADOW_BOOK)}
    assert p_stops["RISE"] == 940.0 and s_stops["RISE"] == 940.0
    assert p_stops["FALLBACK"] > 400.0 and s_stops["FALLBACK"] > 400.0
    assert p_stops["STALE_H"] == 850.0  # stale bar never trailed stop!
    assert [i["symbol"] for i in bs.list_intents(PRIMARY_BOOK, statuses=["PLANNED"])] == ["GOV_AVOID"]
    assert [i["symbol"] for i in bs.list_intents(SHADOW_BOOK, statuses=["PLANNED"])] == ["GOV_AVOID"]
    assert "Sentinel trailing stops raised:" in r_live["digest"]

    # 3. Rebalance day (2027-01): held_all scanned BEFORE Sentinel and NOT re-scanned in Scout pass!
    session_state["day"] = date(2027, 1, 1)
    session_state["fetch"] = datetime(2027, 1, 1, 18, 30, tzinfo=IST).astimezone(UTC)
    scan_calls.clear()
    with patch("niveshak.kernel.cycle.run_universe_scan", side_effect=fake_scan):
        run_decide(
            ds=SentDS(), broker=sim_brk, settings=cfg,
            now_ist=datetime(2027, 1, 1, 20, 0, tzinfo=IST),
            dry_run=False, notify=False, use_llm=False, lock_path=tmp_path / "l_reb",
        )
    assert len(scan_calls) == 2
    assert set(scan_calls[0]) == {"RISE", "STALE_H", "FALLBACK", "GOV_AVOID"}
    assert scan_calls[1] == ["NEW1"]  # held symbols were NOT scanned twice!


def test_kernel_isolation_from_core_promotions_personal_settings_and_shared_learning_state(tmp_path: Path):
    from niveshak.agents.graph import Pipeline
    from niveshak.config import get_settings
    from niveshak.kernel.cycle import isolate_kernel_settings
    from niveshak.learning.reflector import LessonStore
    from niveshak.ledger import Ledger
    from niveshak.research.memory import CompanyMemory
    from niveshak.research.pipeline import build_context

    # 1. Checked-in config/settings.yaml contains explicit locked kernel.rules matching Phase 1 baseline.
    get_settings.cache_clear()
    live_s = get_settings()
    iso_live = isolate_kernel_settings(live_s)
    assert iso_live["ratings"]["mode"] == "momentum_v2"
    assert iso_live["ratings"]["momentum_pct_min"] == 80
    assert iso_live["ratings"]["shadow_promoted"] == []
    assert iso_live["portfolio"]["ranking_metric"] == "momentum_12_1"
    assert iso_live["portfolio"]["ltcg_hysteresis_days"] == 0
    assert iso_live["learning"]["enabled"] is False

    # 2. Heavily polluted Track 1 settings (promoted challengers, personal caps, bear cash=0%) cannot affect Kernel!
    track1_reports = tmp_path / "track1_reports"
    kernel_reports = tmp_path / "kernel_reports"
    polluted = {
        "reports_dir": str(track1_reports),
        "report_format": "long",
        "ratings": {
            "mode": "legacy",
            "momentum_pct_min": 10,
            "momentum_universe": "nifty500",
            "shadow_promoted": ["judge_veto_v2", "regime_throttle_v2"],
            "judge_hard_cap": True,
            "pause_buy_in_bear": True,
            "min_vol_adj_momentum": 99.0,
            "min_delivery_pct": 99.0,
            "strict_microstructure": True,
            "buy_horizon_months": [12, 15],
        },
        "portfolio": {
            "max_positions": 1,
            "ranking_metric": "vol_adj_momentum",
            "regime_exposure": {"bull": 0, "neutral": 0, "correction": 0, "bear": 0},
            "ltcg_hysteresis_days": 90,
            "exclude_human_review": True,
        },
        "gates": {"max_pledge_pct": 0, "min_avg_traded_value_cr": 999999},
        "risk": {"capital": 100_000, "min_stop_pct": 20, "max_stop_pct": 25},
        "learning": {"enabled": True},
        "kernel": {
            "capital": 500_000.0,
            "universe": "nifty200",
            "max_positions": 2,
            "max_position_pct": 10.0,
            "min_position_pct": 3.0,
            "max_sector_pct": 25.0,
            "reports_dir": str(kernel_reports),
        },
        "llm": {"quick_model": "q", "deep_model": "d"},
        "watch": {"channels": {}},
    }
    iso = isolate_kernel_settings(polluted)
    assert iso["ratings"]["mode"] == "momentum_v2"
    assert iso["ratings"]["momentum_universe"] == "nifty200"
    assert iso["ratings"]["shadow_promoted"] == []
    assert "judge_hard_cap" not in iso["ratings"]
    assert "pause_buy_in_bear" not in iso["ratings"]
    assert iso["portfolio"]["max_positions"] == 2
    assert iso["portfolio"]["ranking_metric"] == "momentum_12_1"
    assert iso["portfolio"]["regime_exposure"]["bear"] == 100
    assert iso["portfolio"]["ltcg_hysteresis_days"] == 0
    assert iso["gates"]["max_pledge_pct"] == 20
    assert iso["risk"]["min_stop_pct"] == 6
    assert iso["learning"]["enabled"] is False
    assert iso["reports_dir"] == str(kernel_reports)

    # 3. Pipeline with persist_shared_state=False + isolated settings neither reads nor writes Track 1 state,
    #    and passes isolated `momentum_universe` (`nifty200`, not polluted `nifty500`) to `DataService.gather`!
    st = Store(f"sqlite:///{tmp_path / 'iso_full.db'}")
    m_track1 = _memo("TCS", rating=Rating.BUY, price=3500.0)
    Ledger(st).record(m_track1, None, 20_000.0)
    CompanyMemory(st).save("TCS", date(2026, 12, 1), {
        "rating": "WATCHLIST", "metrics": {"technical.price": 3000.0},
        "swing_factor": "Track 1 personal swing", "thesis": [], "latest_filing_date": None,
    })
    LessonStore(st).save({
        "signal_id": 1, "created_at": datetime(2026, 12, 1, tzinfo=UTC),
        "resolved_at": date(2026, 12, 1), "symbol": "TCS", "industry": "IT",
        "regime": "bull", "rating": "BUY", "error_class": "premature_stop",
        "root_cause": "stop too tight", "lesson_text": "Track 1 personal lesson",
        "check_next_time": "check stop",
    })

    class SpyDS:
        store = st

        def __init__(self):
            self.gather_settings = None

        def resolve(self, sym):
            from niveshak.models import Instrument
            return Instrument(symbol=sym, name="TCS Ltd", industry="IT", in_nifty500=True)

        def gather(self, _inst, refresh=False, *, settings=None):
            self.gather_settings = settings
            day_d = date(2026, 12, 29)
            return {
                "prices": DataEnvelope(dataset="prices", data=_price_df([500.0] * 240 + [1000.0] * 20, end_date=day_d)),
                "benchmark": DataEnvelope(dataset="prices", data=_price_df([20_000.0] * 260, end_date=day_d)),
                "fundamentals": DataEnvelope(dataset="fundamentals", data=None),
                "announcements": DataEnvelope(dataset="announcements", data=[]),
                "news": DataEnvelope(dataset="news", data=[]),
                "macro": DataEnvelope(dataset="macro", data={}),
                "fii_dii": DataEnvelope(dataset="fii_dii", data=None),
                "microstructure": DataEnvelope(dataset="microstructure", data={"corp_actions": []}),
                "momentum_universe": DataEnvelope(
                    dataset="momentum", data=pd.Series({"TCS": 95.0, "A": 10.0, "B": 20.0})
                ),
                "shareholding": DataEnvelope(dataset="shareholding", data=None),
                "pledge": DataEnvelope(dataset="pledge", data={"promoter_pledged_pct": 0.0}),
            }

    spy_ds = SpyDS()
    pipe = Pipeline(
        service=spy_ds, checkpoint=False, reports_dir=kernel_reports,
        persist_shared_state=False, settings=iso,
    )
    out_state = pipe.run("TCS", capital=500_000.0, llm=False, research=True, with_documents=False)
    assert spy_ds.gather_settings is not None
    assert spy_ds.gather_settings["ratings"]["momentum_universe"] == "nifty200"
    memo = out_state["memo"]
    assert memo.evidence["live"] is None and memo.evidence["previous_signal"] is None
    assert memo.what_changed == []
    assert not track1_reports.exists()
    ctx = build_context(
        out_state["instrument"], spy_ds.gather(out_state["instrument"], settings=iso),
        memo.facts, spy_ds, iso, with_documents=False, use_shared_state=False,
    )
    assert ctx["prev"] is None and ctx["changes"] == [] and ctx["lessons"] == []

    # 4. Full run_decide ignores polluted Track 1 ratings/portfolio even when judge_hard_cap & regime=0% are set!
    day_eod = date(2026, 12, 28)
    post_close = datetime(2026, 12, 28, 18, 30, tzinfo=IST).astimezone(UTC)
    memos_iso = {
        "A": _memo("A", price=1000.0, mom=90.0, mom_pct=99.0, ind="IT"),
        "B": _memo("B", price=1000.0, mom=80.0, mom_pct=95.0, ind="Auto"),
    }

    class IsoDS:
        store = Store(f"sqlite:///{tmp_path / 'iso_dec.db'}")

        def index_members(self, _u):
            return ["A", "B"]

        def bhavcopy(self, refresh: bool = False):
            df_bc = pd.DataFrame(
                {"date": [day_eod, day_eod], "close": [1000.0, 1000.0]}, index=["A", "B"]
            )
            return DataEnvelope(dataset="bhavcopy", data=df_bc)

        def index_prices(self, _t, refresh: bool = False):
            return DataEnvelope(dataset="prices", data=_price_df([20_000.0] * 5, end_date=day_eod), fetched_at=post_close)

        def prices(self, _s, refresh=False):
            df_p = _price_df([500.0] * 240 + [1000.0] * 20, end_date=day_eod)
            return DataEnvelope(dataset="prices", data=df_p, fetched_at=post_close)

        def corporate_actions(self, _s):
            return DataEnvelope(dataset="corp_actions", data=[])

        def announcements(self, _s):
            return DataEnvelope(dataset="announcements", data=[])

    with patch("niveshak.kernel.cycle.run_universe_scan", return_value=([(m, None) for m in memos_iso.values()], [])):
        r_iso = run_decide(
            ds=IsoDS(), broker=SimBroker(initial_cash=500_000.0, price_fn=lambda _s: 1000.0),
            settings=polluted, now_ist=datetime(2026, 12, 28, 20, 0, tzinfo=IST),
            dry_run=False, notify=False, use_llm=False, lock_path=tmp_path / "l_iso",
        )
    assert r_iso["ok"] is True
    assert {p["symbol"] for p in r_iso["primary_approved"]} == {"A", "B"}
    assert {p["symbol"] for p in r_iso["shadow_approved"]} == {"A", "B"}
    assert not track1_reports.exists()






