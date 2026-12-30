"""Phase C unit tests: pricing/circuit deferral, holiday-aware stops, closing->retired shutdown, locks, cycle & web UI."""

from __future__ import annotations

import fcntl
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from niveshak.data.providers.events import MarketEvent
from niveshak.kernel.risk import OrderProposal, RiskGuard
from niveshak.models import DataEnvelope
from sandbox.explorer import agent as exp_agent
from sandbox.explorer.cycle import (
    in_evening_window,
    in_execute_window,
    in_premarket_window,
    run_evening,
    run_execute,
    run_premarket,
)
from sandbox.explorer.lessons import inject_explorer_lessons, sync_closed_trade_lessons
from sandbox.explorer.pricing import (
    LiveQuote,
    is_lower_circuit_locked,
    validate_1m_bars,
)
from sandbox.explorer.schedule import (
    ALL_EXPLORER_LABELS,
    EVENING_LABEL,
    EXECUTE_LABEL,
    PREMARKET_LABEL,
    build_explorer_plists,
    uninstall_explorer_schedules,
)
from sandbox.explorer.shutdown import begin_closing, evaluate_shutdown
from sandbox.explorer.stops import (
    enforce_up_only_stop,
    evaluate_explorer_stops,
    is_last_trading_day_of_week,
    is_valid_pyramid_add,
)
from sandbox.explorer.store import ExplorerStore, is_flock_held, load_explorer_config

IST = ZoneInfo("Asia/Kolkata")


def _synth_daily(n: int = 280, start_px: float = 200.0, drift: float = 0.002, end_date: str = "2026-12-28") -> pd.DataFrame:
    rng = np.random.default_rng(11)
    idx = pd.bdate_range(end=end_date, periods=n)
    c = start_px * np.cumprod(1.0 + rng.normal(drift, 0.01, size=n))
    return pd.DataFrame(
        {"Open": c * 0.999, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": np.full(n, 800_000.0)},
        index=idx,
    )


def test_yahoo_1m_validation_5_completed_bars_and_circuit_no_band():
    now_ist = datetime(2026, 12, 29, 9, 33, tzinfo=IST)
    idx = pd.date_range(end=now_ist, periods=8, freq="1min")

    # Newest (in-progress) 1m bar has Volume=0, prior 5 completed bars have volume -> MUST PASS!
    df_ok = pd.DataFrame({"Close": [100.0] * 8, "Volume": [500, 400, 300, 200, 100, 50, 80, 0]}, index=idx)
    q_ok = validate_1m_bars("DEMO", df_ok, now_ist=now_ist, max_age_minutes=5, min_completed_bars=5)
    assert q_ok.fresh is True and q_ok.ltp == 100.0 and q_ok.vol_completed_bars > 0

    # All 5 completed bars have zero volume -> rejected
    df_zero = pd.DataFrame({"Close": [100.0] * 8, "Volume": [500, 400, 0, 0, 0, 0, 0, 0]}, index=idx)
    q_zero = validate_1m_bars("DEMO", df_zero, now_ist=now_ist, max_age_minutes=5, min_completed_bars=5)
    assert q_zero.fresh is False

    # Stale 1m bar (> 5m old) -> rejected
    idx_stale = pd.date_range(end=now_ist - timedelta(minutes=12), periods=8, freq="1min")
    df_stale = pd.DataFrame({"Close": [100.0] * 8, "Volume": [500] * 8}, index=idx_stale)
    assert validate_1m_bars("DEMO", df_stale, now_ist=now_ist, max_age_minutes=5, min_completed_bars=5).fresh is False

    # Lower-circuit check: skips cleanly when band_pct is None (F&O no-band stock)
    assert is_lower_circuit_locked(80.0, 100.0, None) is False
    assert is_lower_circuit_locked(90.1, 100.0, 10.0) is True
    assert is_lower_circuit_locked(95.0, 100.0, 10.0) is False


def test_holiday_aware_weekly_stop_and_up_only_and_pyramid_guards(tmp_path: Path):
    # Good Friday 2027-03-26 is an NSE holiday -> Thursday 2027-03-25 IS the last trading session of the ISO week!
    hols = {date(2027, 3, 26)}
    assert is_last_trading_day_of_week(date(2027, 3, 25), hols) is True
    assert is_last_trading_day_of_week(date(2027, 3, 24), hols) is False

    assert enforce_up_only_stop(180.0, 165.0) == 180.0  # refuses lowering stop
    assert enforce_up_only_stop(180.0, 192.5) == 192.5  # allows raising stop

    ok_dn, _ = is_valid_pyramid_add(avg_entry_price=200.0, current_price=190.0, current_stop=175.0)
    assert ok_dn is False
    ok_up, _ = is_valid_pyramid_add(avg_entry_price=200.0, current_price=215.0, current_stop=185.0)
    assert ok_up is True

    # Verify stop fires on Thursday 2027-03-25 when Friday 2027-03-26 is a holiday
    estore = ExplorerStore(tmp_path / "exp.db")
    estore.books.ensure_book("sandbox_explorer", kind="sim", strategy_id="explorer_v1", initial_capital=500_000.0)
    estore.books.record_buy_fill(
        "sandbox_explorer", symbol="ABC", industry="IT", qty=100, fill_price=200.0,
        fill_date=date(2027, 3, 1), stop_price=185.0, brokerage_rs=20.0,
    )
    df = _synth_daily(120, start_px=200.0, drift=0.0, end_date="2027-03-25")
    df.iloc[-1, df.columns.get_loc("Close")] = 178.0  # below stop 185 on Thu before Good Friday
    rep = evaluate_explorer_stops(
        estore.books, "sandbox_explorer", latest_session=date(2027, 3, 25),
        prices_map={"ABC": df}, proposed_stops={"ABC": 150.0}, holidays=hols, stop_cadence="weekly",
    )
    assert len(rep.exits) == 1 and rep.exits[0].symbol == "ABC"
    # Confirm proposed stop 150 did NOT lower existing stop 185
    assert estore.books.open_lots("sandbox_explorer", "ABC")[0]["stop_price"] == 185.0


def test_pre_trader_sell_deferral_and_two_stage_closing_to_retired(tmp_path: Path):
    db = tmp_path / "exp.db"
    lock = tmp_path / "exp.lock"
    estore = ExplorerStore(db)
    estore.books.ensure_book("sandbox_explorer", kind="sim", strategy_id="explorer_v1", initial_capital=500_000.0)
    estore.books.ensure_book("sandbox_rules_baseline", kind="sim", strategy_id="rules_momentum_v2", initial_capital=500_000.0)

    # Seed two holdings: BANDED (will be lower-circuit locked at 09:33) and NOBAND (F&O, band=None -> sells immediately)
    estore.books.record_buy_fill(
        "sandbox_explorer", symbol="BANDED", industry="Chemicals", qty=100, fill_price=100.0,
        fill_date=date(2026, 12, 1), stop_price=85.0, brokerage_rs=20.0,
    )
    estore.books.record_buy_fill(
        "sandbox_explorer", symbol="NOBAND", industry="IT", qty=50, fill_price=200.0,
        fill_date=date(2026, 12, 1), stop_price=170.0, brokerage_rs=20.0,
    )

    # Trigger Stage 1 shutdown -> `closing`
    begin_closing(
        estore, book_id="sandbox_explorer", target_session_date=date(2026, 12, 29),
        current_prices={"BANDED": 90.0, "NOBAND": 195.0}, reason="test shutdown",
    )
    assert estore.books.get_book("sandbox_explorer")["status"] == "closing"

    unloaded_order: list[str] = []

    def fake_uninstall(self_last):
        uninstall_explorer_schedules(self_last=self_last, launch_agents_dir=tmp_path, bootout_fn=unloaded_order.append)

    # 09:33 slot: BANDED is lower-circuit locked (90.0 on 10% band from prev 100); NOBAND has band=None -> sells!
    r1 = run_execute(
        db_path=db,
        lock_path=lock,
        now_ist=datetime(2026, 12, 29, 9, 33, tzinfo=IST),
        notify=False,
        quotes_override={
            "BANDED": LiveQuote(symbol="BANDED", ltp=90.0, vol_completed_bars=500, fresh=True),
            "NOBAND": LiveQuote(symbol="NOBAND", ltp=195.0, vol_completed_bars=5000, fresh=True),
        },
        prev_closes_override={"BANDED": 100.0, "NOBAND": 200.0},
        price_bands_override={"BANDED": {"band": 10.0}, "NOBAND": {"band": None}},
        uninstall_plists_fn=fake_uninstall,
    )
    assert r1["retired_now"] is False  # MUST NOT retire while BANDED is still unsold!
    assert estore.books.get_book("sandbox_explorer")["status"] == "closing"
    assert estore.books.frozen_symbols("sandbox_explorer") == {}  # NEVER marked UNKNOWN / frozen!
    assert estore.books.open_qty_map("sandbox_explorer") == {"BANDED": 100}
    # BANDED sell intent was restored to PLANNED for 11:03 retry!
    planned_sells = estore.books.list_intents("sandbox_explorer", statuses=["PLANNED"], session_date=date(2026, 12, 29))
    assert len(planned_sells) == 1 and planned_sells[0]["symbol"] == "BANDED"

    # 11:03 retry: BANDED unlocks at Rs 93.0 -> fills cleanly -> transitions `closing -> retired`, unloads EXECUTE_LABEL LAST!
    r2 = run_execute(
        db_path=db,
        lock_path=lock,
        now_ist=datetime(2026, 12, 29, 11, 3, tzinfo=IST),
        notify=False,
        quotes_override={"BANDED": LiveQuote(symbol="BANDED", ltp=93.0, vol_completed_bars=2000, fresh=True)},
        prev_closes_override={"BANDED": 100.0},
        price_bands_override={"BANDED": {"band": 10.0}},
        intraday_events_fetcher=lambda: [],
        uninstall_plists_fn=fake_uninstall,
    )
    assert r2["retired_now"] is True
    assert estore.books.get_book("sandbox_explorer")["status"] == "retired"
    assert estore.books.open_qty_map("sandbox_explorer") == {}
    assert unloaded_order[-1] == EXECUTE_LABEL
    assert set(unloaded_order) == set(ALL_EXPLORER_LABELS)

    # Retired book exits immediately on any subsequent run with 0 LLM calls
    r3 = run_evening(db_path=db, lock_path=lock, now_ist=datetime(2026, 12, 29, 21, 0, tzinfo=IST), notify=False)
    assert r3["skipped"] is True and "retired" in r3["reason"]


def test_shutdown_thresholds_simulation_calibrated_and_goodhart_guard(tmp_path: Path):
    estore = ExplorerStore(tmp_path / "sd.db")
    estore.books.ensure_book("sandbox_explorer", kind="sim", strategy_id="explorer_v1", initial_capital=500_000.0)
    estore.books.ensure_book("sandbox_rules_baseline", kind="sim", strategy_id="rules_momentum_v2", initial_capital=500_000.0)
    scfg = load_explorer_config()["shutdown"]

    def _rec(bid: str, d: date, v: float) -> None:
        estore.books.record_nav(
            bid, as_of=d, raw_nav=v, modelled_nav=v, cash=v, modelled_cash=v, equity_value=0.0
        )

    # Day 0 and Day 180: lagging by -18 pp at 6 months -> MUST NOT shut down (no 6m lag kill; early stop is -25 pp!)
    _rec("sandbox_explorer", date(2026, 1, 1), 500_000)
    _rec("sandbox_rules_baseline", date(2026, 1, 1), 500_000)
    _rec("sandbox_explorer", date(2026, 7, 1), 460_000)
    _rec("sandbox_rules_baseline", date(2026, 7, 1), 550_000)
    v_6m = evaluate_shutdown(
        estore, book_id="sandbox_explorer", baseline_book_id="sandbox_rules_baseline",
        shutdown_cfg=scfg, today=date(2026, 7, 1),
    )
    assert v_6m.should_shutdown is False and v_6m.lag_vs_baseline_pp == -18.0

    # Lag crosses -26 pp -> early stop fires!
    _rec("sandbox_explorer", date(2026, 8, 1), 420_000)
    _rec("sandbox_rules_baseline", date(2026, 8, 1), 550_000)
    v_lag = evaluate_shutdown(
        estore, book_id="sandbox_explorer", baseline_book_id="sandbox_rules_baseline",
        shutdown_cfg=scfg, today=date(2026, 8, 1),
    )
    assert v_lag.should_shutdown is True and "trailing baseline" in v_lag.reason

    # Goodhart's Law check: Explorer agent prompts must NEVER mention shutdown thresholds
    for prompt_txt in (exp_agent._DECIDE_SYSTEM, exp_agent._REVIEW_SYSTEM):
        low = prompt_txt.lower()
        assert "shutdown" not in low and "35%" not in low and "25 pp" not in low and "retire" not in low


def test_flock_probe_window_guards_riskguard_9999_and_lessons_adapter(tmp_path: Path):
    # Persistent leftover lock file on disk is NOT held
    lp = tmp_path / "kernel.lock"
    lp.write_text(f"{os.getpid()}\n")
    assert is_flock_held(lp) == (False, None)

    # Actively flocked file IS detected without holding it
    fd = os.open(str(lp), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        held, pid = is_flock_held(lp)
        assert held is True and pid == os.getpid()
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    # Wake-from-sleep IST window guards
    assert in_evening_window(datetime(2026, 12, 29, 21, 0, tzinfo=IST)) is True
    assert in_evening_window(datetime(2026, 12, 29, 10, 0, tzinfo=IST)) is False
    assert in_premarket_window(datetime(2026, 12, 29, 8, 30, tzinfo=IST)) is True
    assert in_premarket_window(datetime(2026, 12, 29, 11, 0, tzinfo=IST)) is False
    assert in_execute_window(datetime(2026, 12, 29, 9, 33, tzinfo=IST)) is True
    assert in_execute_window(datetime(2027, 3, 26, 9, 33, tzinfo=IST), {date(2027, 3, 26)}) is False

    # Unmodified RiskGuard handles Explorer config (9999 limits, 2% min starter, 25%/40% caps) cleanly
    estore = ExplorerStore(tmp_path / "rg.db")
    estore.books.ensure_book("sandbox_explorer", kind="sim", strategy_id="explorer_v1", initial_capital=500_000.0)
    rg_cfg = load_explorer_config()["risk_guard"]
    props = [
        # Rs 10k = 2.0% starter passes; Rs 4k < 2.0% clipped
        OrderProposal(symbol="START", industry="IT", side="BUY", action="BUY", qty=100, decision_price=100.0),
        OrderProposal(symbol="TINY", industry="IT", side="BUY", action="BUY", qty=40, decision_price=100.0),
    ]
    rd = RiskGuard(estore.books, rg_cfg).filter_and_clip("sandbox_explorer", props, {"START": 100.0, "TINY": 100.0})
    assert [p.symbol for p in rd.approved] == ["START"]
    assert rd.rejected[0]["symbol"] == "TINY"

    # Lessons adapter bridges BookStore closed trades -> LessonStore L.<id> (strictly PIT)
    estore.books.record_buy_fill(
        "sandbox_explorer", symbol="WIN1", industry="IT", qty=10,
        fill_price=100.0, fill_date=date(2026, 10, 1), stop_price=90.0, brokerage_rs=20.0,
    )
    estore.books.record_sell_fill(
        "sandbox_explorer", symbol="WIN1", qty=10,
        fill_price=125.0, fill_date=date(2026, 11, 1), brokerage_rs=20.0,
    )
    assert sync_closed_trade_lessons(estore, "sandbox_explorer", regime="risk_on") == 1
    from niveshak.research.evidence import EvidenceStore

    ev_s = EvidenceStore()
    got = inject_explorer_lessons(estore, ev_s, symbol="WIN1", industry="IT", regime="risk_on", as_of=date(2026, 12, 1))
    assert len(got) == 1 and len(ev_s.ids("lesson")) == 1
    # Strict PIT: before resolved_at returns 0 lessons
    pit_early = inject_explorer_lessons(
        estore, EvidenceStore(), symbol="WIN1", industry="IT", regime="risk_on", as_of=date(2026, 10, 15)
    )
    assert pit_early == []


def test_evening_fail_closed_and_premarket_cancels_bad_news_and_web_readonly(tmp_path: Path, monkeypatch):
    db = tmp_path / "e2e.db"
    lock = tmp_path / "e2e.lock"
    uni = pd.DataFrame([
        {"symbol": "GOOD", "name": "Good Co Ltd", "industry": "Capital Goods", "series": "EQ"},
        {"symbol": "FAILRES", "name": "FailRes Ltd", "industry": "Capital Goods", "series": "EQ"},
        {"symbol": "STALE", "name": "Stale Co Ltd", "industry": "Capital Goods", "series": "EQ"},
    ])
    prices = {s: _synth_daily(280, start_px=150.0, drift=0.0025, end_date="2026-12-28") for s in uni["symbol"]}

    def fake_research(sym: str) -> dict:
        now = datetime.now(UTC)
        fresh = {
            "prices": DataEnvelope(dataset="prices", data=prices[sym], as_of=date(2026, 12, 28), fetched_at=now),
            "fundamentals": DataEnvelope(dataset="fundamentals", data={"ok": True}, as_of=date(2026, 9, 30), fetched_at=now),
        }
        if sym == "FAILRES":
            return {
                "research": {"llm_used": False, "research_failed": True, "failure_reason": "ContentPolicyViolationError"},
                "data": fresh,
                "timeline": [],
            }
        if sym == "STALE":
            stale = {**fresh, "prices": DataEnvelope(dataset="prices", data=prices[sym], as_of=date(2026, 11, 1), fetched_at=now)}
            return {"research": {"llm_used": True, "research_failed": False, "findings": []}, "data": stale, "timeline": []}
        return {"research": {"llm_used": True, "research_failed": False, "findings": []}, "data": fresh, "timeline": []}

    bench_df = _synth_daily(280, start_px=20000.0, drift=0.0004, end_date="2026-12-28")

    class _OfflineDS:
        def index_prices(self, ticker: str, refresh: bool = False):
            return DataEnvelope(dataset="prices", data=bench_df, as_of=date(2026, 12, 28))

        def announcements(self, sym: str, refresh: bool = False):
            return DataEnvelope(dataset="announcements", data=[])

        def surveillance(self, refresh: bool = False):
            return DataEnvelope(dataset="surveillance", data={})

        def price_bands(self, refresh: bool = False):
            return DataEnvelope(dataset="price_bands", data={})

    ev_res = run_evening(
        db_path=db,
        lock_path=lock,
        phase1_locks=[],
        ds=_OfflineDS(),
        now_ist=datetime(2026, 12, 28, 21, 0, tzinfo=IST),
        use_llm=False,
        dry_run=False,
        notify=False,
        events_fetcher=lambda: ([], []),
        eod_prices_override=prices,
        universe_override=uni,
        deep_research_fn=fake_research,
        run_baseline=False,
    )
    assert ev_res["ok"] is True
    assert any("FAILRES" in b for b in ev_res["blocked_buys"])
    assert any("STALE" in b for b in ev_res["blocked_buys"])

    # Pre-market bad official NSE news on GOOD cancels queued BUY before 09:33!
    bad_ev = MarketEvent(
        event_id="bad1", source="nse_announcements", source_kind="nse_company_filing", publisher="NSE",
        title="Resignation of Statutory Auditor: GOOD has informed the Exchange about resignation of statutory auditor",
        symbols=["GOOD"], direction="negative", is_official=True,
    )
    pm_res = run_premarket(
        db_path=db,
        lock_path=lock,
        now_ist=datetime(2026, 12, 29, 8, 30, tzinfo=IST),
        notify=False,
        events_fetcher=lambda: ([bad_ev], []),
    )
    assert pm_res["ok"] is True
    if ev_res["approved_orders"] > 0:
        assert "GOOD" in pm_res["cancelled_buys"]

    # Staggered LaunchAgent plists check
    plists = build_explorer_plists(repo_root=tmp_path)
    assert plists[EVENING_LABEL]["StartCalendarInterval"][0]["Hour"] == 21
    assert plists[PREMARKET_LABEL]["StartCalendarInterval"][0]["Hour"] == 8
    assert {(c["Hour"], c["Minute"]) for c in plists[EXECUTE_LABEL]["StartCalendarInterval"]} == {(9, 33), (11, 3), (14, 3)}

    # Dashboard /explorer renders cleanly in read-only mode against `db`
    from niveshak.web import app as web_app

    estore_ui = ExplorerStore(db)
    estore_ui.upsert_watchlist(
        symbol="PGIL", industry="Textiles", entry_type="buy_now", entry_low=1740.0, entry_high=1830.0,
        stop_price=1332.68, add_level=1919.0, expires_on=date(2027, 1, 13), conviction=0.7,
        source_tags=["strong_sector"], thesis_summary="Cash conversion and debt make immediate entry unattractive.",
        plan={}, status="watching",
    )
    orig_ctx = web_app._explorer_page_context
    monkeypatch.setattr(web_app, "_explorer_page_context", lambda: orig_ctx(db))
    client = TestClient(web_app.app)
    resp = client.get("/explorer")
    assert resp.status_code == 200
    assert "Explorer" in resp.text and "Rebased Comparison" in resp.text
    assert "watch (no auto-buy)" in resp.text
    assert "Cash conversion and debt make immediate entry unattractive." in resp.text


def test_dashboard_shows_schedule_off_and_missed_orders(tmp_path, monkeypatch):
    from niveshak.web import app as web_app

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    db = tmp_path / "explorer.db"
    estore = ExplorerStore(db)
    estore.books.ensure_book("sandbox_rules_baseline", kind="sim")
    estore.books.create_intent(
        "sandbox_rules_baseline", target_session_date=date(2020, 1, 2), symbol="MISSED",
        instrument_token="SIM:MISSED", industry="Textiles", side="BUY", action="BUY", qty=1, decision_price=100.0,
    )
    orig_ctx = web_app._explorer_page_context
    monkeypatch.setattr(web_app, "_explorer_page_context", lambda: orig_ctx(db))

    text = TestClient(web_app.app).get("/explorer").text
    assert "Schedule off" in text and "Last run: never" in text
    assert "1 unfilled order(s) for 2020-01-02" in text and "fill time has passed" in text
    assert "BUY MISSED" in text


def test_track3_isolation_and_spdx_headers():
    import ast

    root = Path(__file__).resolve().parents[2]
    # 1. Nothing in sandbox/ imports MegaBullBroker or references data/niveshak.db or portfolio.yaml in executable code
    for py in (root / "sandbox").rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        docstring_nodes: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                    docstring_nodes.add(id(node.body[0].value))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    assert "MegaBullBroker" not in alias.name, f"MegaBullBroker imported in {py}"
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert "megabull" not in node.module.lower(), f"megabull imported in {py}"
            elif isinstance(node, ast.Name):
                assert node.id != "MegaBullBroker", f"MegaBullBroker referenced in {py}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstring_nodes:
                assert "niveshak.db" not in node.value, f"niveshak.db referenced in {py}"
                assert "portfolio.yaml" not in node.value, f"portfolio.yaml referenced in {py}"

    # 2. All new src/niveshak/**/*.py files have the 2-line MITNC-1.1 SPDX/TDM header
    for rel in ("src/niveshak/research/timeline.py", "src/niveshak/data/providers/events.py"):
        head = (root / rel).read_text(encoding="utf-8").splitlines()[:2]
        assert head[0] == "# SPDX-License-Identifier: LicenseRef-MITNC-1.1"
        assert "TDM reserved" in head[1]
