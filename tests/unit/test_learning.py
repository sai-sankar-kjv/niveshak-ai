from datetime import date, timedelta

import yaml
from fastapi.testclient import TestClient

from niveshak.learning.calibration import calibration_report, drift_status, error_digest
from niveshak.learning.challengers import ProposalStore, compare_challengers, record_shadow_signals
from niveshak.learning.reflector import LessonStore, classify_outcome, run_postmortems
from niveshak.ledger import Ledger, signals
from niveshak.models import Facts, Gate, InvestmentMemo, Rating


def _memo(sym="TCS", rating=Rating.BUY, human_review="", regime="bull", vol_adj=1.2, delivery_pct=55.0):
    return InvestmentMemo(
        symbol=sym, name=sym, industry="Information Technology", as_of=date(2026, 1, 1), price=100.0,
        rating=rating, composite_score=75.0, score_components={"fundamental": 75, "technical": 75, "macro_news": 75},
        confidence="high", thesis=["t"], bull_case=["b"], bear_case=["r"],
        entry_zone=(95.0, 100.0), target_zone=(125.0, 140.0), invalidation_price=88.0, invalidation_rule="stop",
        reward_risk=2.0, horizon_months=(6, 12), position=None, human_review=human_review,
        gates=[Gate(name="Leverage", passed=True, detail="ok", effect="flag")],
        facts={
            "technical": Facts(dimension="technical", score=80, metrics={
                "price": 100.0, "momentum_pct_rank": 90.0, "mansfield_rs": 6.0,
                "vol_adj_momentum": vol_adj, "annualized_vol_pct": 25.0, "delivery_pct": delivery_pct,
            }),
            "macro_news": Facts(dimension="macro_news", score=70, metrics={"market_regime": regime}),
        },
        debate={
            "judge": {
                "stronger_side": "bear" if human_review else "bull",
                "thesis_robustness": "weak" if human_review else "strong",
            }
        },
        valuation={"market_expectation": "demanding"},
    )


def test_postmortem_taxonomy_and_strict_pit_lesson_retrieval(store):
    led = Ledger(store)
    m = _memo("INFY")
    sid = led.record(m, None, 100.0)
    # Simulate a stopped-out signal that had reached +12% MFE (premature_stop)
    with store.engine.begin() as c:
        c.execute(signals.update().where(signals.c.id == sid).values(
            status="closed", exit_date=date(2026, 4, 15), exit_price=87.0, exit_reason="stop",
            ret_pct=-13.0, excess_pct=-15.0, mfe_pct=12.5, mae_pct=-14.0,
        ))
    created = run_postmortems(led, store, use_llm=False)
    assert len(created) == 1 and created[0]["error_class"] == "premature_stop"
    # Idempotent: running again creates 0 duplicates
    assert run_postmortems(led, store, use_llm=False) == []

    # Strict PIT: on or before resolved_at (2026-04-15), lesson MUST NOT leak; after, it is retrieved!
    lstore = LessonStore(store)
    assert lstore.retrieve("INFY", "Information Technology", "bull", [], as_of=date(2026, 4, 15)) == []
    got = lstore.retrieve("TCS", "Information Technology", "bull", [], as_of=date(2026, 4, 16))
    assert len(got) == 1 and got[0]["symbol"] == "INFY"

    # Check additional taxonomy branches, None-safety, and reachable governance_shock
    cls_miss, *_ = classify_outcome({"symbol": "X", "rating": "WATCHLIST", "excess_pct": 22.0, "ret_pct": 30.0})
    assert cls_miss == "missed_winner"
    cls_val, *_ = classify_outcome({
        "symbol": "Y", "rating": "BUY", "exit_reason": "horizon", "ret_pct": -5.0, "excess_pct": -10.0,
        "valuation_expectation": "demanding",
    })
    assert cls_val == "valuation_derating"
    # None MFE/ret with post-exit rebound >= 15% must NOT crash with TypeError!
    cls_pre, *_ = classify_outcome(
        {"symbol": "Z", "rating": "BUY", "exit_reason": "stop", "ret_pct": None, "excess_pct": -8.0, "mfe_pct": None},
        post_exit_rebound_pct=18.0,
    )
    assert cls_pre == "premature_stop"
    cls_gov, *_ = classify_outcome({
        "symbol": "G", "rating": "BUY", "exit_reason": "horizon", "ret_pct": -12.0, "excess_pct": -14.0,
        "human_review": True, "risk_flags_json": '["Surveillance (ASM/GSM/ESM)"]',
    })
    assert cls_gov == "governance_shock"


def test_calibration_error_digest_and_drift_alert():
    rows = [
        {"status": "closed", "rating": "BUY", "confidence": "high", "human_review": False, "judge_side": "bull",
         "market_regime": "bull", "industry": "IT", "risk_flags_json": "[]", "exit_reason": "stop",
         "excess_pct": -6.0, "mae_pct": -14.0, "exit_date": date(2026, 1, 1) + timedelta(days=i)}
        for i in range(12)
    ]
    rows += [
        {"status": "closed", "rating": "BUY", "confidence": "low", "human_review": True, "judge_side": "bear",
         "market_regime": "bear", "industry": "IT", "risk_flags_json": '["Leverage"]', "exit_reason": "stop",
         "excess_pct": -12.0, "mae_pct": -20.0, "exit_date": date(2026, 2, 1) + timedelta(days=i)}
        for i in range(3)
    ]
    cal = calibration_report(rows)
    assert cal["closed_buy_total"] == 15
    assert cal["by_human_review"]["human_review_flagged"]["mean_excess_pct"] == -12.0
    assert cal["by_risk_flag"]["Leverage"]["n"] == 3
    drift = drift_status(rows, {"drift_window": 15, "drift_min_mean_excess_pp": -3.0, "drift_min_hit_rate_pct": 40.0})
    assert drift["alert"] and len(drift["reasons"]) == 2

    dig = error_digest([{"agent": "macro_news", "kind": "unverified_numbers", "detail": "15.5"}] * 4)
    assert dig["total"] == 4 and dig["hints"]


def test_shadow_challengers_and_hitl_promote_rollback(store, tmp_path):
    led = Ledger(store)
    m_flagged = _memo("RISKY", human_review="accounting conflict", regime="bear", vol_adj=0.4, delivery_pct=20.0)
    led.record(m_flagged, None, 100.0)
    sh = record_shadow_signals(led, m_flagged, None, 100.0)
    assert sh["judge_veto_v2"] == "WATCHLIST"
    assert sh["regime_throttle_v2"] == "WATCHLIST"
    assert sh["vol_adj_momentum"] == "WATCHLIST"
    assert sh["microstructure_strict"] == "WATCHLIST"
    assert sh["ltcg_hysteresis_v2"] == "BUY"

    # Seed 10 closed champion vs shadow:judge_veto_v2 trades where shadow beats champion cleanly
    with store.engine.begin() as c:
        for i in range(10):
            c.execute(signals.insert().values(
                as_of=date(2026, 1, 1) + timedelta(days=i), symbol=f"S{i}", rating="BUY", rules="momentum_v2",
                score=75, confidence="high", llm=True, price=100, horizon_lo=6, horizon_hi=12, status="closed",
                exit_date=date(2026, 6, 1) + timedelta(days=i), exit_reason="target", ret_pct=10.0, excess_pct=2.0 + (i % 3),
            ))
            c.execute(signals.insert().values(
                as_of=date(2026, 1, 1) + timedelta(days=i), symbol=f"S{i}", rating="BUY", rules="shadow:judge_veto_v2",
                score=75, confidence="high", llm=True, price=100, horizon_lo=6, horizon_hi=12, status="closed",
                exit_date=date(2026, 6, 1) + timedelta(days=i), exit_reason="target", ret_pct=18.0, excess_pct=8.0 + (i % 3),
            ))
    cmp = compare_challengers(led, {"min_closed_for_promotion": 10, "min_net_improvement_pp": 1.5, "min_t_stat": 1.5})
    jv = next(x for x in cmp["challengers"] if x["name"] == "judge_veto_v2")
    assert jv["eligible"] and jv["delta_net_ret_pp"] > 1.5
    assert jv["right_tail_retained_pct"] == 100.0 and jv["stop_rate_delta_pp"] == 0.0

    # Right-tail guardrail: if a challenger vetoes champion's top-decile winner, promotion MUST be blocked!
    with store.engine.begin() as c:
        c.execute(signals.insert().values(
            as_of=date(2026, 2, 1), symbol="MEGA", rating="BUY", rules="momentum_v2",
            score=85, confidence="medium", llm=True, price=100, horizon_lo=6, horizon_hi=12, status="closed",
            exit_date=date(2026, 7, 1), exit_reason="target", ret_pct=85.0, excess_pct=70.0,
        ))
        c.execute(signals.insert().values(
            as_of=date(2026, 2, 1), symbol="MEGA", rating="WATCHLIST", rules="shadow:judge_veto_v2",
            score=85, confidence="medium", llm=True, price=100, horizon_lo=6, horizon_hi=12, status="closed",
            exit_date=date(2026, 7, 1), exit_reason="evaluated", ret_pct=85.0, excess_pct=70.0,
        ))
    cmp2 = compare_challengers(
        led,
        {"min_closed_for_promotion": 10, "min_net_improvement_pp": 1.5, "min_t_stat": 1.5, "min_right_tail_retention_pct": 75.0},
    )
    jv2 = next(x for x in cmp2["challengers"] if x["name"] == "judge_veto_v2")
    assert jv2["right_tail_vetoed_count"] >= 1 and jv2["right_tail_retained_pct"] < 75.0 and not jv2["eligible"]

    # HITL promote & 1-command rollback on an isolated settings.yaml (preserves comments + blocks out-of-order rollback)
    import pytest

    cfg_path = tmp_path / "settings.yaml"
    cfg_path.write_text(
        "# Important header comment\n"
        "ratings:\n"
        "  mode: momentum_v2  # keep this inline comment\n"
        "  buy: 70\n"
        "portfolio:\n"
        "  ranking_metric: momentum_12_1\n"
    )
    pstore = ProposalStore(store)
    pid = pstore.create_if_new("judge_veto_v2", "promote judge veto", jv, {"ratings": {"judge_hard_cap": True}})
    assert pid is not None and pstore.create_if_new("judge_veto_v2", "dup", jv, {}) is None
    pstore.promote(pid, cfg_path)
    promoted_txt = cfg_path.read_text()
    assert "# Important header comment" in promoted_txt and "# keep this inline comment" in promoted_txt
    assert yaml.safe_load(promoted_txt)["ratings"]["judge_hard_cap"] is True

    # Promote a 2nd proposal -> verify cumulative shadow_promoted list & LIFO rollback by promoted_at!
    pid2 = pstore.create_if_new(
        "microstructure_strict", "promote micro", jv,
        {"ratings": {"shadow_promoted": "microstructure_strict", "min_delivery_pct": 30.0}},
    )
    pstore.promote(pid2, cfg_path)
    # Out-of-order rollback of #1 (earlier promotion) must be rejected; rolling back #2 then #1 succeeds.
    with pytest.raises(ValueError, match="promoted after"):
        pstore.rollback(pid, cfg_path)
    pstore.rollback(pid2, cfg_path)
    pstore.rollback(pid, cfg_path)
    assert "judge_hard_cap" not in yaml.safe_load(cfg_path.read_text())["ratings"]
    assert "# Important header comment" in cfg_path.read_text()
    assert pstore.get(pid)["status"] == "rolled_back"

    # Reverse-ID promotion order: create #A then #B, promote #B first then #A second -> rollback must enforce promoted_at LIFO!
    pa = pstore.create_if_new(
        "vol_adj_momentum", "promote vam", {"closed": 10},
        {"ratings": {"shadow_promoted": "vol_adj_momentum", "min_vol_adj_momentum": 0.75}},
    )
    pb = pstore.create_if_new(
        "regime_throttle_v2", "promote reg", {"closed": 10},
        {"ratings": {"shadow_promoted": "regime_throttle_v2", "pause_buy_in_bear": True}},
    )
    assert pa < pb
    pstore.promote(pb, cfg_path)
    pstore.promote(pa, cfg_path)
    # Both promoted challengers preserved in shadow_promoted list (not overwritten!)
    assert yaml.safe_load(cfg_path.read_text())["ratings"]["shadow_promoted"] == ["regime_throttle_v2", "vol_adj_momentum"]
    # Rolling back pb (earlier promotion, larger id) MUST fail; rolling back pa (latest promotion, smaller id) MUST succeed!
    with pytest.raises(ValueError, match="promoted after"):
        pstore.rollback(pb, cfg_path)
    pstore.rollback(pa, cfg_path)
    pstore.rollback(pb, cfg_path)

    # Rejecting a proposal suppresses immediate re-creation until +20 new closed trades arrive!
    pr = pstore.create_if_new("ltcg_hysteresis_v2", "promote ltcg", {"closed": 10}, {"ratings": {"buy_horizon_months": [12, 15]}})
    assert pr is not None
    pstore.reject(pr)
    assert pstore.create_if_new("ltcg_hysteresis_v2", "dup", {"closed": 10}, {}) is None
    assert pstore.create_if_new("ltcg_hysteresis_v2", "still too soon", {"closed": 25}, {}) is None
    assert pstore.create_if_new("ltcg_hysteresis_v2", "enough new data", {"closed": 30}, {}) is not None

    # Promoted challenger rules actually take effect at runtime in risk.decide_v2 and ledger.rules_version()!
    from niveshak.analytics import risk
    from niveshak.config import get_settings

    base_s = get_settings()
    fm = {"promoter_pledged_pct": 0.0, "ocf_3y_cr": 1000, "debt_to_equity": 0.2, "interest_cover": 20,
          "eps_ttm": 100.0, "eps_cagr_3y": 15.0, "pe": 20.0, "median_pe_5y": 25.0}
    tm = {"price": 1000.0, "trend_stage": 2, "sma200": 900.0, "swing_low_weekly": 920.0, "atr_weekly": 30.0,
          "high_52w": 1200.0, "avg_traded_value_cr_20d": 50.0, "momentum_pct_rank": 92.0, "mansfield_rs": 8.0,
          "vol_adj_momentum": 0.5, "annualized_vol_pct": 30.0, "delivery_pct": 22.0}
    mm = {"adverse_events": [], "announcements_missing": False, "market_regime": "bear (Nifty 500 below falling 200-DMA)"}
    facts = {
        "fundamental": Facts(dimension="fundamental", score=80, metrics=fm),
        "technical": Facts(dimension="technical", score=80, metrics=tm),
        "macro_news": Facts(dimension="macro_news", score=70, metrics=mm),
    }
    for patch in ({"min_vol_adj_momentum": 0.75}, {"pause_buy_in_bear": True}, {"min_delivery_pct": 30.0}):
        s_over = {**base_s, "ratings": {**base_s["ratings"], **patch}}
        assert risk.decide(facts, {}, s_over, 1e6).rating == Rating.WATCHLIST
    p_ltcg = risk.decide(facts, {}, {**base_s, "ratings": {**base_s["ratings"], "buy_horizon_months": [12, 15]}}, 1e6)
    assert p_ltcg.rating == Rating.BUY and p_ltcg.horizon_months == (12, 15)


def test_learning_web_page_renders(monkeypatch, store):
    from niveshak.data.service import DataService
    from niveshak.web import app as web

    monkeypatch.setattr("niveshak.data.service.get_service", lambda: DataService(store=store))
    resp = TestClient(web.app).get("/learning")
    assert resp.status_code == 200 and "Closed-loop learning" in resp.text and "shadow:judge_veto_v2" in resp.text


def test_yaml_scalar_emits_no_doc_markers_and_preserves_comments_on_string_promotion(store, tmp_path):
    from niveshak.learning.challengers import ProposalStore, _yaml_scalar

    assert "..." not in _yaml_scalar("vol_adj_momentum")
    assert "\n" not in _yaml_scalar("vol_adj_momentum")
    assert _yaml_scalar(None) == "null"

    cfg_path = tmp_path / "settings.yaml"
    cfg_path.write_text(
        "# Keep top comment\n"
        "portfolio:\n"
        "  ranking_metric: momentum_12_1  # keep inline comment\n"
        "ratings:\n"
        "  mode: momentum_v2\n"
    )
    ps = ProposalStore(store)
    pid = ps.create_if_new(
        "vol_adj_momentum", "promote string key", {"closed": 30},
        {"portfolio": {"ranking_metric": "vol_adj_momentum"}},
    )
    ps.promote(pid, cfg_path)
    txt = cfg_path.read_text()
    assert "# Keep top comment" in txt and "# keep inline comment" in txt
    assert "..." not in txt
    assert yaml.safe_load(txt)["portfolio"]["ranking_metric"] == "vol_adj_momentum"
