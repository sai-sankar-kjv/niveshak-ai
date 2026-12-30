from datetime import date

from niveshak.analytics.portfolio import allocate
from niveshak.config import get_settings
from niveshak.models import Facts, Gate, InvestmentMemo, Rating

S = get_settings()


def _memo(
    sym: str,
    industry: str,
    rating: Rating = Rating.BUY,
    price: float = 100.0,
    vol_adj: float = 1.5,
    mom_pct: float = 90.0,
    regime: str = "bull (Nifty 500 above rising 200-DMA)",
    vix: float = 14.0,
    flagged: bool = False,
) -> InvestmentMemo:
    gates = [Gate(name="Leverage", passed=not flagged, detail="test", effect="flag")] if flagged else []
    return InvestmentMemo(
        symbol=sym, name=sym, industry=industry, as_of=date(2026, 12, 23), price=price, rating=rating,
        composite_score=75.0, score_components={"fundamental": 75, "technical": 75, "macro_news": 75},
        confidence="high", thesis=["t"], bull_case=["b"], bear_case=["r"],
        entry_zone=(price * 0.95, price) if rating == Rating.BUY else None,
        target_zone=(price * 1.25, price * 1.4), invalidation_price=price * 0.85, invalidation_rule="stop",
        reward_risk=2.0, horizon_months=(6, 12), position=None, gates=gates,
        facts={
            "technical": Facts(dimension="technical", score=80, metrics={
                "price": price, "momentum_12_1_pct": vol_adj * 25, "vol_adj_momentum": vol_adj,
                "momentum_pct_rank": mom_pct, "trend_stage": 2,
            }),
            "macro_news": Facts(dimension="macro_news", score=70, metrics={"market_regime": regime, "india_vix": vix}),
        },
    )


def test_allocator_enforces_sector_cap_and_max_positions():
    # 8 Financial Services BUYs + 6 Healthcare BUYs + 4 Capital Goods BUYs -> must respect 25% sector cap & max 12 stocks
    memos = [_memo(f"FIN{i}", "Financial Services", vol_adj=2.0 - i * 0.05) for i in range(8)]
    memos += [_memo(f"HC{i}", "Healthcare", vol_adj=1.8 - i * 0.05) for i in range(6)]
    memos += [_memo(f"CG{i}", "Capital Goods", vol_adj=1.6 - i * 0.05) for i in range(4)]
    plan = allocate(memos, 1_000_000, S["portfolio"], S["tax"], today=date(2026, 12, 23))
    assert len(plan.rows) <= S["portfolio"]["max_positions"]
    assert plan.deployed_pct <= 100.0
    assert all(w <= S["portfolio"]["max_sector_pct"] + 0.1 for w in plan.sector_weights.values())
    assert len(plan.skipped_buys) > 0


def test_allocator_applies_bear_regime_and_high_vix_cash_throttle():
    # Default settings.yaml matches backtest winner (100% flat); test opt-in regime/VIX cash throttle & existing-holding trim.
    assert S["portfolio"]["ranking_metric"] == "momentum_12_1"
    assert S["portfolio"]["regime_exposure"]["bear"] == 100
    assert S["portfolio"]["ltcg_hysteresis_days"] == 0
    throttle_cfg = {
        **S["portfolio"],
        "regime_exposure": {"bull": 100, "neutral": 75, "correction": 60, "bear": 35},
        "vix_high_multiplier": 0.75,
    }
    memos = [_memo(f"S{i}", f"Sec{i}", vol_adj=1.5, regime="bear (Nifty 500 below falling 200-DMA)", vix=26.0) for i in range(10)]
    plan = allocate(memos, 1_000_000, throttle_cfg, S["tax"], today=date(2026, 12, 23))
    # 35% bear * 0.75 high-VIX = 26.25% max deployed
    assert plan.target_invested_pct == 26.2 and plan.deployed_pct <= 26.5 and plan.cash_pct >= 73.5

    # Existing holdings exceeding bear-regime deployable cap must be trimmed down toward deployable!
    pf_heavy = {
        "capital": 100_000,
        "holdings": [
            {"symbol": f"S{i}", "qty": 100, "avg_cost": 100.0, "buy_date": date(2026, 6, 1), "sector": f"Sec{i}"}
            for i in range(6)  # Rs 60,000 held (> Rs 26,200 deployable)
        ],
    }
    plan_trim = allocate(memos, 100_000, throttle_cfg, S["tax"], pf_heavy, today=date(2026, 12, 23))
    assert plan_trim.deployed_amount <= 26_250.0 and any(r.action in ("TRIM", "EXIT") for r in plan_trim.rows)


def test_allocator_ltcg_exit_hysteresis_and_avoid_forced_exit():
    # HOLD_ME dropped to WATCHLIST (mom pct 72) with gain and 25 days left for LTCG -> HOLD FOR LTCG (when opt-in enabled)
    # BAD_GOV hit AVOID (governance veto) even with 10 days left for LTCG -> must EXIT
    memos = [
        _memo("HOLD_ME", "Healthcare", rating=Rating.WATCHLIST, price=150.0, mom_pct=72.0),
        _memo("BAD_GOV", "Capital Goods", rating=Rating.AVOID, price=150.0, mom_pct=75.0),
        _memo("NEW_BUY", "Information Technology", rating=Rating.BUY, price=200.0, vol_adj=2.0),
    ]
    pf = {
        "capital": 1_000_000,
        "holdings": [
            # Unsorted lots: newer losing lot listed BEFORE older profitable lot near LTCG -> must still find earliest lot!
            {"symbol": "HOLD_ME", "qty": 100, "avg_cost": 180.0, "buy_date": date(2026, 10, 1), "sector": "Healthcare"},
            {"symbol": "HOLD_ME", "qty": 400, "avg_cost": 100.0, "buy_date": date(2026, 1, 15), "sector": "Healthcare"},
            {"symbol": "BAD_GOV", "qty": 500, "avg_cost": 100.0, "buy_date": date(2026, 1, 1), "sector": "Capital Goods"},
        ],
    }
    cfg_ltcg = {**S["portfolio"], "ltcg_hysteresis_days": 60}
    plan = allocate(memos, 1_000_000, cfg_ltcg, S["tax"], pf, today=date(2026, 12, 23))
    actions = {r.symbol: r.action for r in plan.rows}
    assert actions["HOLD_ME"] == "HOLD FOR LTCG"
    assert actions["BAD_GOV"] == "EXIT"
    assert actions["NEW_BUY"] == "BUY"


def test_allocator_no_starter_double_count_and_reserves_unscanned_holdings():
    # Reproduction of starter BUY double-counting under Rs 35k bear cap + unscanned smallcap holding reservation.
    bear_cfg = {**S["portfolio"], "regime_exposure": {"bull": 100, "neutral": 100, "correction": 100, "bear": 35}}
    memos = [
        _memo(f"B{i}", f"Sec{i}", price=100.0, vol_adj=2.0 - i * 0.1,
              regime="bear (Nifty 500 below falling 200-DMA)", vix=14.0)
        for i in range(6)
    ]
    pf = {
        "capital": 100_000,
        "holdings": [
            # Starter holding below 3% min_position_pct (Rs 2,500)
            {"symbol": "B0", "qty": 25, "avg_cost": 100.0, "buy_date": date(2026, 12, 1), "sector": "Sec0"},
            # Unscanned smallcap outside Nifty 200 (Rs 15,000) -> MUST reserve capital & slot!
            {"symbol": "SMALLCAP", "qty": 150, "avg_cost": 100.0, "buy_date": date(2026, 11, 1), "sector": "MicroCap"},
        ],
    }
    plan = allocate(memos, 100_000, bear_cfg, S["tax"], pf, today=date(2026, 12, 23))
    assert plan.deployed_amount <= 35_000.0  # never exceeds bear-regime deployable cap!
    by_sym = {r.symbol: r for r in plan.rows}
    assert "SMALLCAP" in by_sym and by_sym["SMALLCAP"].rating == "UNSCANNED" and by_sym["SMALLCAP"].target_amount == 15_000.0
    assert abs(sum(r.target_amount for r in plan.rows) - plan.deployed_amount) < 1.0

    # Starter holding occupies a slot against max_positions: 2 normal + 1 starter with max_positions=3 MUST NOT become 4!
    cap3_cfg = {**S["portfolio"], "max_positions": 3, "max_position_pct": 40.0, "max_sector_pct": 50.0}
    m_all = [_memo(f"P{i}", f"Sec{i}", price=100.0, vol_adj=2.0 + i * 0.2) for i in range(4)]
    pf3 = {
        "capital": 100_000,
        "holdings": [
            {"symbol": "P0", "qty": 10, "avg_cost": 100.0, "buy_date": date(2026, 12, 1), "sector": "Sec0"},   # starter (<3%)
            {"symbol": "P1", "qty": 100, "avg_cost": 100.0, "buy_date": date(2026, 12, 1), "sector": "Sec1"},  # normal
            {"symbol": "P2", "qty": 100, "avg_cost": 100.0, "buy_date": date(2026, 12, 1), "sector": "Sec2"},  # normal
        ],
    }
    plan3 = allocate(m_all, 100_000, cap3_cfg, S["tax"], pf3, today=date(2026, 12, 23))
    active_rows = [r for r in plan3.rows if r.target_qty > 0]
    assert len(active_rows) == 3 and all(r.symbol != "P3" for r in active_rows)


def test_allocator_one_share_exception_and_consistent_ranking_scale():
    # On Rs 1,00,000 capital (10% cap = Rs 10,000):
    # - SOLARINDS at Rs 19,800 (19.8% <= 25% max_single_share_pct) -> allowed as 1-share exception!
    # - MRF at Rs 1,30,000 (> 25%) -> skipped with clear reason.
    # Also mix an older memo without vol_adj_momentum -> must fall back uniformly to momentum_12_1 (no mixed units!).
    m_high = _memo("SOLARINDS", "Chemicals", price=19_800.0, vol_adj=2.0)
    m_mrf = _memo("MRF", "Automobile", price=130_000.0, vol_adj=2.5)
    m_old = _memo("OLD_MEMO", "Healthcare", price=500.0, vol_adj=1.0)
    m_old.facts["technical"].metrics.pop("vol_adj_momentum")
    m_old.facts["technical"].metrics["momentum_12_1_pct"] = 40.0
    m_high.facts["technical"].metrics["momentum_12_1_pct"] = 60.0

    cfg = {**S["portfolio"], "ranking_metric": "vol_adj_momentum", "max_position_pct": 10.0, "max_single_share_pct": 25.0}
    plan = allocate([m_old, m_high, m_mrf], 100_000, cfg, S["tax"], today=date(2026, 12, 23))
    by_sym = {r.symbol: r for r in plan.rows}
    assert "SOLARINDS" in by_sym and by_sym["SOLARINDS"].target_qty == 1
    assert "1-share exception" in by_sym["SOLARINDS"].reason
    assert by_sym["SOLARINDS"].rank_score == 60.0 and by_sym["OLD_MEMO"].rank_score == 40.0
    assert any(x["symbol"] == "MRF" and "max_single_share_pct" in x["reason"] for x in plan.skipped_buys)


def test_allocator_stop_price_existing_buy_preservation_and_daily_trade_limit():
    # Existing BUY holding (even 1-share high-ticket) must be preserved as HOLD without churn,
    # stop_price must be populated on every row, and max_trades_per_day must split actionable orders
    # (prioritising EXIT before BUY by rank_score) without counting HOLDs against the daily limit.
    memos = [
        _memo("EX_HIGH", "Capital Goods", rating=Rating.BUY, price=15_000.0, vol_adj=1.1),
        _memo("BAD_EXIT", "Metals", rating=Rating.AVOID, price=200.0, vol_adj=0.5),
        *[_memo(f"NEW{i}", f"Sec{i}", rating=Rating.BUY, price=500.0, vol_adj=3.0 - i * 0.2) for i in range(6)],
    ]
    pf = {
        "capital": 100_000,
        "max_trades_per_day": 3,
        "holdings": [
            {"symbol": "EX_HIGH", "qty": 1, "avg_cost": 15_000.0, "buy_date": date(2026, 12, 23), "sector": "Capital Goods"},
            {"symbol": "BAD_EXIT", "qty": 20, "avg_cost": 200.0, "buy_date": date(2026, 12, 1), "sector": "Metals"},
        ],
    }
    plan = allocate(memos, 100_000, {**S["portfolio"], "max_trades_per_day": 3}, S["tax"], pf, today=date(2026, 12, 23))
    by_sym = {r.symbol: r for r in plan.rows}
    assert by_sym["EX_HIGH"].action == "HOLD" and by_sym["EX_HIGH"].delta_qty == 0
    assert all(r.stop_price is not None and r.stop_price > 0 for r in plan.rows)
    assert plan.max_trades_per_day == 3
    assert plan.today_trades == 3
    assert plan.deferred_trades == 4  # 1 EXIT + 6 BUYs = 7 total orders -> 3 today, 4 deferred
    today_syms = [r.symbol for r in plan.rows if r.delta_qty != 0 and r.execute_today]
    assert today_syms == ["BAD_EXIT", "NEW0", "NEW1"]  # EXIT first, then top-ranked BUYs


def test_allocate_with_audit_smart_skip_today_batch_and_exclude_human_review():
    from niveshak.analytics.portfolio import allocate_with_audit

    # ALREADY_AUD has llm_models populated -> must NOT be re-audited!
    # B1 and B2 are unaudited today-batch BUYs; B3 is queued under max_trades_per_day=3; B4 is reserve.
    m_done = _memo("DONE_AUD", "Sec0", price=500.0, vol_adj=3.0)
    m_done.llm_models = ["copilot/gpt-4o"]
    m_b1 = _memo("B1", "Sec1", price=500.0, vol_adj=2.8)
    m_b2 = _memo("B2", "Sec2", price=500.0, vol_adj=2.6)
    m_b3 = _memo("B3", "Sec3", price=500.0, vol_adj=2.4)
    m_b4 = _memo("B4", "Sec4", price=500.0, vol_adj=2.2)
    memos = [m_done, m_b1, m_b2, m_b3, m_b4]

    audited_calls: list[str] = []

    def fake_auditor(sym: str):
        audited_calls.append(sym)
        base = next(m for m in memos if m.symbol == sym).model_copy(deep=True)
        base.llm_models = ["copilot/gpt-4o"]
        if sym == "B1":
            base.human_review = True
            base.confidence = "medium"
            base.debate = {"judge": {"stronger_side": "bear", "thesis_robustness": "moderate"}}
        else:
            base.debate = {"judge": {"stronger_side": "bull", "thesis_robustness": "strong"}}
        return base, f"/tmp/{sym}.html"

    # 1. Default mode (keep human_review visible, today_only under max_trades_per_day=3)
    cfg = {**S["portfolio"], "max_trades_per_day": 3, "exclude_human_review": False}
    plan, _, errs, _ = allocate_with_audit(memos, 100_000, cfg, S["tax"], today=date(2026, 12, 23), auditor=fake_auditor)
    assert errs == []
    # Today's 3 orders are DONE_AUD, B1, B2 -> DONE_AUD skipped (cached!), B3 queued (not audited!)
    assert audited_calls == ["B1", "B2"]
    by_sym = {r.symbol: r for r in plan.rows}
    assert by_sym["B1"].llm_audited is True and by_sym["B1"].judge_side == "bear" and by_sym["B1"].human_review is True
    assert "⚠️ human review hold" in by_sym["B1"].reason and by_sym["B1"].report_path == "/tmp/B1.html"
    assert by_sym["B3"].llm_audited is False

    # 2. exclude_human_review=True: B1 gets excluded after Pass 1 audit, B3 promotes into today's batch & gets audited in Pass 2!
    audited_calls.clear()
    cfg_ex = {**S["portfolio"], "max_trades_per_day": 3, "exclude_human_review": True}
    plan2, _, errs2, _ = allocate_with_audit(memos, 100_000, cfg_ex, S["tax"], today=date(2026, 12, 23), auditor=fake_auditor)
    assert errs2 == []
    assert audited_calls == ["B1", "B2", "B3"]
    assert all(r.symbol != "B1" for r in plan2.rows)
    assert any(x["symbol"] == "B1" and "human review hold" in x["reason"] for x in plan2.skipped_buys)
    assert next(r for r in plan2.rows if r.symbol == "B3").llm_audited is True


def test_allocator_swap_suggestions_when_fully_deployed_and_sector_capped():
    # Fully deployed portfolio (Rs 100k in 4 stocks @ Rs 25k each, max_positions=4, max_position_pct=25%, max_sector_pct=25%):
    # - WEAK_CG (Capital Goods, mom=40, p60) held at profit -> SUPER_NEW (IT, mom=95, p97) swaps WEAK_CG -> SUPER_NEW!
    # - HC_HELD (Healthcare, mom=55, p72) fills sector cap -> HC_STAR (Healthcare, mom=90, p94) swaps out HC_HELD!
    # - SMALL_UP (Chemicals, mom=48, p68) is only +8 pp above WEAK_CG (< 15 pp anti-churn threshold) -> no swap suggested.
    cfg = {
        **S["portfolio"],
        "max_positions": 4,
        "max_position_pct": 25.0,
        "max_sector_pct": 25.0,
        "ranking_metric": "momentum_12_1",
        "swap_min_rank_gap": 15.0,
        "swap_min_pct_gap": 10.0,
        "swap_min_hold_days": 14,
    }

    def _m_mom(sym, ind, px, mom, pct):
        m = _memo(sym, ind, price=px, vol_adj=mom / 25.0, mom_pct=pct)
        m.facts["technical"].metrics["momentum_12_1_pct"] = mom
        return m

    memos = [
        _m_mom("WEAK_CG", "Capital Goods", 100.0, 40.0, 60.0),
        _m_mom("HC_HELD", "Healthcare", 100.0, 55.0, 72.0),
        _m_mom("STRONG1", "Financial Services", 100.0, 80.0, 95.0),
        _m_mom("STRONG2", "Auto", 100.0, 85.0, 98.5),
        _m_mom("SUPER_NEW", "Information Technology", 100.0, 95.0, 97.0),
        _m_mom("HC_STAR", "Healthcare", 100.0, 90.0, 94.0),
        _m_mom("SMALL_UP", "Chemicals", 100.0, 48.0, 68.0),
    ]
    pf = {
        "capital": 100_000,
        "holdings": [
            {"symbol": "WEAK_CG", "qty": 250, "avg_cost": 80.0, "buy_date": date(2026, 8, 1), "sector": "Capital Goods"},
            {"symbol": "HC_HELD", "qty": 250, "avg_cost": 90.0, "buy_date": date(2026, 1, 15), "sector": "Healthcare"},
            {"symbol": "STRONG1", "qty": 250, "avg_cost": 80.0, "buy_date": date(2026, 6, 1), "sector": "Financial Services"},
            {"symbol": "STRONG2", "qty": 250, "avg_cost": 80.0, "buy_date": date(2026, 6, 1), "sector": "Auto"},
        ],
    }
    plan = allocate(memos, 100_000, cfg, S["tax"], pf, today=date(2026, 12, 24))
    assert all(r.action == "HOLD" for r in plan.rows)  # Option 1 has 0 direct buys (100% deployed)
    sw_by_buy = {s.buy_symbol: s for s in plan.swap_suggestions}
    assert "SUPER_NEW" in sw_by_buy and sw_by_buy["SUPER_NEW"].sell_symbol == "WEAK_CG"
    assert sw_by_buy["SUPER_NEW"].rank_upgrade == 55.0 and sw_by_buy["SUPER_NEW"].est_sell_tax > 0
    assert "HC_STAR" in sw_by_buy and sw_by_buy["HC_STAR"].sell_symbol == "HC_HELD"
    assert "LTCG" in sw_by_buy["HC_STAR"].note  # HC_HELD bought 2026-01-15 -> within 60d of LTCG!
    assert "SMALL_UP" not in sw_by_buy  # blocked by 15 pp anti-churn guardrail

    # A recent cyber incident on a swap target is noted, without changing what or how much is suggested.
    memos[4].facts["macro_news"].metrics["security_incident_date"] = "2026-12-19"
    flagged = allocate(memos, 100_000, cfg, S["tax"], pf, today=date(2026, 12, 24))
    fsw = {s.buy_symbol: s for s in flagged.swap_suggestions}["SUPER_NEW"]
    assert "SUPER_NEW: cyber incident reported 2026-12-19" in fsw.note
    assert fsw.buy_qty == sw_by_buy["SUPER_NEW"].buy_qty

    # Anti-churn guards: (a) 98.5th-pct leader MUST NOT swap for 99.5th-pct pick even if raw mom gap > 15 pp;
    # (b) 1-day-old holding (< swap_min_hold_days) MUST NOT trigger an optional swap.
    pf_tight = {
        "capital": 100_000,
        "holdings": [
            {"symbol": "DIVIS", "qty": 100, "avg_cost": 1000.0, "buy_date": date(2026, 6, 1), "sector": "Healthcare"},
        ],
    }
    cfg_one = {**cfg, "max_positions": 1, "max_position_pct": 100.0, "max_sector_pct": 100.0}
    plan_pct = allocate(
        [_m_mom("DIVIS", "Healthcare", 1000.0, 77.2, 98.5), _m_mom("SAIL", "Healthcare", 1000.0, 99.0, 99.5)],
        100_000, cfg_one, S["tax"], pf_tight, today=date(2026, 12, 24),
    )
    assert plan_pct.swap_suggestions == []

    pf_fresh = {
        "capital": 100_000,
        "holdings": [
            {"symbol": "NEWBUY", "qty": 100, "avg_cost": 1000.0, "buy_date": date(2026, 12, 23), "sector": "Healthcare"},
        ],
    }
    plan_age = allocate(
        [_m_mom("NEWBUY", "Healthcare", 1000.0, 40.0, 65.0), _m_mom("SAIL", "Healthcare", 1000.0, 99.0, 99.5)],
        100_000, cfg_one, S["tax"], pf_fresh, today=date(2026, 12, 24),
    )
    assert plan_age.swap_suggestions == []


def test_allocator_swap_fixes_no_add_sell_no_trim_double_count_and_cumulative_caps():
    # Verify all 3 Option-2 Funded Swap fixes:
    # (1) ADD starter holding is never contradicted with a SELL swap;
    # (2) TRIM holding only sells incremental `target_qty` shares (no double-counting already-trimmed cash);
    # (3) Multiple swaps deduct prior swap's sector room, cash, and LTCG exemption cumulatively.
    def _m_mom(sym, ind, px, mom, pct):
        m = _memo(sym, ind, price=px, vol_adj=mom / 25.0, mom_pct=pct)
        m.facts["technical"].metrics["momentum_12_1_pct"] = mom
        return m

    cfg = {
        **S["portfolio"],
        "max_positions": 3,
        "max_position_pct": 25.0,
        "max_sector_pct": 25.0,
        "min_position_pct": 3.0,
        "ranking_metric": "momentum_12_1",
        "swap_min_rank_gap": 15.0,
        "swap_min_pct_gap": 10.0,
        "swap_min_hold_days": 14,
        "swap_max_suggestions": 3,
    }
    # TRIM_H holds 400 sh @ Rs 100 (Rs 40k > 25k cap -> Option 1 TRIMs to 250 sh = Rs 25k)
    # ADD_H holds 20 sh @ Rs 100 (Rs 2k < 3% min -> Option 1 ADDs to it, must NOT be suggested as SELL!)
    # HOLD_H holds 250 sh @ Rs 100 (Rs 25k HOLD)
    # IT_NEW1 and IT_NEW2 are both IT BUYs -> sector cap 25% (Rs 25k) allows at most ONE IT swap!
    memos = [
        _m_mom("TRIM_H", "Metals", 100.0, 35.0, 60.0),
        _m_mom("ADD_H", "Auto", 100.0, 45.0, 65.0),
        _m_mom("HOLD_H", "Pharma", 100.0, 40.0, 62.0),
        _m_mom("IT_NEW1", "IT", 100.0, 95.0, 98.0),
        _m_mom("IT_NEW2", "IT", 100.0, 90.0, 95.0),
    ]
    pf = {
        "capital": 100_000,
        "holdings": [
            {"symbol": "TRIM_H", "qty": 400, "avg_cost": 80.0, "buy_date": date(2026, 6, 1), "sector": "Metals"},
            {"symbol": "ADD_H", "qty": 20, "avg_cost": 90.0, "buy_date": date(2026, 6, 1), "sector": "Auto"},
            {"symbol": "HOLD_H", "qty": 250, "avg_cost": 90.0, "buy_date": date(2026, 6, 1), "sector": "Pharma"},
        ],
    }
    plan = allocate(memos, 100_000, cfg, S["tax"], pf, today=date(2026, 12, 24))
    by_sym = {r.symbol: r for r in plan.rows}
    assert by_sym["TRIM_H"].action == "TRIM" and by_sym["TRIM_H"].target_qty == 250
    assert by_sym["ADD_H"].action == "ADD"
    swaps = plan.swap_suggestions
    # ADD_H must NEVER be sold in Option 2; TRIM_H swap must sell only 250 (target_qty), not 400!
    assert all(sw.sell_symbol != "ADD_H" for sw in swaps)
    trim_sw = next((sw for sw in swaps if sw.sell_symbol == "TRIM_H"), None)
    assert trim_sw is not None and trim_sw.sell_qty == 250
    # Cumulative sector cap: IT_NEW1 consumes the 25% IT cap, so IT_NEW2 MUST NOT also be swapped into IT!
    assert [sw.buy_symbol for sw in swaps if sw.buy_industry == "IT"] == ["IT_NEW1"]


def test_cyber_incident_is_flagged_in_reports_and_buy_lists_without_changing_rating_or_size():
    from niveshak.reports import render
    from niveshak.watch.notify import format_scan_digest

    memo = _memo("INC", "Healthcare")
    memo.facts["fundamental"] = Facts(dimension="fundamental", score=75, metrics={})
    clean_row = allocate([memo], 100_000, S["portfolio"], S["tax"]).rows[0]
    assert not render.review_badge(memo)[0] and not render.tranche_guidance(memo)

    memo.facts["macro_news"].metrics.update(
        security_incident_date="2026-12-19", security_incident_summary="Company hit by cyber attack."
    )
    row = allocate([memo], 100_000, S["portfolio"], S["tax"]).rows[0]
    assert (row.target_qty, row.rank_score) == (clean_row.target_qty, clean_row.rank_score)
    assert row.security_incident == "cyber incident reported 2026-12-19" and row.security_incident in row.reason
    assert render.review_badge(memo)[1] == "BUY · REVIEW"
    assert "recent cyber incident" in render.tranche_guidance(memo)
    note = "Cyber incident reported 2026-12-19: Company hit by cyber attack"
    for detail in ("short", "long"):
        assert note in render.to_markdown(memo, detail=detail), detail
        assert note in render.to_html(memo, detail=detail), detail
    held = memo.model_copy(update={"rating": Rating.WATCHLIST})
    assert note in render.action_guidance(held)["existing_holder"]["detail"]

    digest = format_scan_digest("nifty500", [(memo, "BUY")])
    assert "cyber incident reported 2026-12-19" in digest
    digest = format_scan_digest("nifty500", [(memo, "BUY")], portfolio={"capital": 100_000, "holdings": []},
                                portfolio_cfg=S["portfolio"], tax_cfg=S["tax"])
    assert "Option 1" in digest and "cyber incident reported 2026-12-19" in digest



