"""Regression tests for all code-review findings across main (76a34de) and feat/explorer (509c078)."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from typer.testing import CliRunner

from niveshak.agents import llm as llm_mod
from niveshak.agents.llm import LLMBudgetExceeded, complete_json, track_llm_usage
from niveshak.cli import app as cli_app
from niveshak.data.providers.events import MarketEvent, match_universe_symbols
from niveshak.models import InvestmentMemo, NewsItem, Rating
from niveshak.research import agent as research_agent_mod
from niveshak.research.evidence import EvidenceStore
from niveshak.research.timeline import build_timeline_from_items, classify_status, classify_topic
from niveshak.watch import notify as notify_mod
from niveshak.web import app as web_app
from sandbox.explorer.cycle import run_execute, run_premarket
from sandbox.explorer.pricing import LiveQuote, fetch_serial_1m_quotes
from sandbox.explorer.sectors import update_universe_eod_prices
from sandbox.explorer.shutdown import count_closed_round_trips, evaluate_shutdown
from sandbox.explorer.stops import evaluate_explorer_stops
from sandbox.explorer.store import ExplorerStore, load_explorer_config

IST = ZoneInfo("Asia/Kolkata")


def test_niveshak_scan_cli_imports_kernel_cycle_cleanly(monkeypatch):
    from niveshak.data import service as svc_mod
    from niveshak.kernel import cycle as kcycle

    class _DummyDS:
        def index_members(self, uni):
            return ["DEMO"]

    dummy_memo = InvestmentMemo(
        symbol="DEMO", name="Demo Ltd", industry="IT", as_of=date(2026, 12, 29), price=100.0,
        rating=Rating.WATCHLIST, composite_score=55.0,
        score_components={"fundamental": 55.0, "technical": 55.0, "macro_news": 55.0},
        confidence="medium", thesis=["t"], bull_case=["b"], bear_case=["r"],
        entry_zone=None, target_zone=None, invalidation_price=90.0, invalidation_rule="stop",
        reward_risk=None, horizon_months=(6, 12), position=None, gates=[],
    )
    monkeypatch.setattr(svc_mod, "get_service", lambda: _DummyDS())
    monkeypatch.setattr(kcycle, "run_universe_scan", lambda syms, **kw: ([(dummy_memo, None)], []))

    res = CliRunner().invoke(cli_app, ["scan", "nifty50", "--limit", "1", "--no-prefilter"])
    assert res.exit_code == 0, res.output
    assert "DEMO" in res.output


def test_scan_digest_is_queued_when_telegram_is_offline(tmp_path: Path, monkeypatch):
    import copy

    from niveshak import config
    from niveshak.data import service as svc_mod
    from niveshak.kernel import cycle as kcycle

    class _DummyDS:
        def index_members(self, uni):
            return ["DEMO"]

    memo = InvestmentMemo(
        symbol="DEMO", name="Demo Ltd", industry="IT", as_of=date(2026, 12, 29), price=100.0,
        rating=Rating.WATCHLIST, composite_score=55.0,
        score_components={"fundamental": 55.0, "technical": 55.0, "macro_news": 55.0},
        confidence="medium", thesis=["t"], bull_case=["b"], bear_case=["r"],
        entry_zone=None, target_zone=None, invalidation_price=90.0, invalidation_rule="stop",
        reward_risk=None, horizon_months=(6, 12), position=None, gates=[],
    )
    settings = copy.deepcopy(config.get_settings())
    settings["reports_dir"] = str(tmp_path / "reports")
    settings["watch"]["channels"] = {"telegram": True, "webex": False, "macos": False}
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    monkeypatch.setattr(svc_mod, "get_service", lambda: _DummyDS())
    monkeypatch.setattr(kcycle, "run_universe_scan", lambda syms, **kw: ([(memo, "BUY")], []))
    monkeypatch.setattr(notify_mod, "_send_telegram", lambda m: (False, "ConnectError: no DNS"))
    outbox = tmp_path / "failed.jsonl"
    monkeypatch.setenv("NIVESHAK_FAILED_ALERTS_PATH", str(outbox))
    pf = tmp_path / "portfolio.yaml"
    pf.write_text("holdings:\n  - {symbol: DEMO, qty: 1, avg_cost: 90, buy_date: 2026-02-10}\n")

    res = CliRunner().invoke(cli_app, ["scan", "nifty50", "--no-prefilter", "--notify", "--portfolio", str(pf)])

    assert res.exit_code == 0, res.output
    assert "queued for Telegram retry" in res.output
    assert "Your Holdings Dropped Out of BUY" in outbox.read_text(encoding="utf-8")


def test_outbox_drops_permanent_4xx_spools_digest_and_isolates_outbox_path(tmp_path: Path, monkeypatch):
    custom_outbox = tmp_path / "custom_failed.jsonl"
    global_outbox = tmp_path / "global_failed.jsonl"
    monkeypatch.setenv("NIVESHAK_FAILED_ALERTS_PATH", str(global_outbox))

    # 1. Spool two alerts: first gets permanent HTTP 400, second succeeds -> no head-of-line blocking!
    notify_mod._spool_failed_alert("bad", "err1", "BAD_PAYLOAD", "offline", created_at="t1", outbox_path=custom_outbox)
    notify_mod._spool_failed_alert("good", "err2", "GOOD_ALERT", "offline", created_at="t2", outbox_path=custom_outbox)

    seen_msgs: list[str] = []

    def fake_tg(msg: str):
        seen_msgs.append(msg)
        if "BAD_PAYLOAD" in msg:
            return False, "HTTP 400: Bad Request: can't parse entities"
        return True, "sent"

    monkeypatch.setattr(notify_mod, "_send_telegram", fake_tg)
    fl = notify_mod.flush_failed_alerts(outbox_path=custom_outbox)
    assert fl["dropped"] == 1
    assert fl["sent"] == 1
    assert fl["remaining"] == 0
    assert not custom_outbox.exists()

    # 2. Digest with spool_on_failure=True spools to custom_outbox when Telegram fails (offline)
    monkeypatch.setattr(notify_mod, "_send_telegram", lambda m: (False, "ConnectError: no DNS"))
    res = notify_mod.dispatch_markdown(
        "Kernel Decide", "CRITICAL: Data gate failed", {"channels": {"telegram": True, "webex": False}},
        outbox_path=custom_outbox, spool_on_failure=True, alert_source="kernel decide",
    )
    assert res["telegram"][0] is False
    assert "outbox" in res and custom_outbox.exists()
    assert not global_outbox.exists()  # Never leaked to global outbox!


def test_latest_kernel_report_map_prefers_llm_audited_memo_over_newer_deterministic(tmp_path: Path, monkeypatch):
    rep_root = tmp_path / "kernel_reports"
    d1 = rep_root / "2026-12-28"
    d2 = rep_root / "2026-12-29"
    d1.mkdir(parents=True)
    d2.mkdir(parents=True)

    base = dict(
        symbol="TCS", name="TCS Ltd", industry="IT", as_of="2026-12-28", price=4000.0,
        rating="BUY", composite_score=75.0,
        score_components={"fundamental": 75.0, "technical": 75.0, "macro_news": 75.0},
        confidence="high", thesis=["t"], bull_case=["b"], bear_case=["r"],
        entry_zone=[3900.0, 4050.0], target_zone=None, invalidation_price=3600.0, invalidation_rule="stop",
        reward_risk=None, horizon_months=[6, 12], position=None, gates=[],
    )
    p_llm = d1 / "TCS.json"
    p_det = d2 / "TCS.json"
    p_llm.write_text(json.dumps({**base, "llm_models": ["github_copilot/gpt-6-luna"]}))
    time.sleep(0.02)
    p_det.write_text(json.dumps({**base, "as_of": "2026-12-29", "llm_models": []}))

    monkeypatch.setattr(web_app, "_kernel_reports_root", lambda: rep_root)
    mp = web_app._latest_kernel_report_map()
    assert mp["TCS"] == "/kernel/reports/2026-12-28/TCS"


def test_cross_thread_usage_tracker_counts_worker_threads_and_bubbles_budget_exceeded(monkeypatch):
    class Out(llm_mod.BaseModel):
        ok: bool

    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
        usage=SimpleNamespace(prompt_tokens=50, completion_tokens=10, total_tokens=60),
    )
    fake_litellm = SimpleNamespace(suppress_debug_info=True, completion=lambda **kw: fake_resp)
    monkeypatch.setitem(__import__("sys").modules, "litellm", fake_litellm)
    monkeypatch.setattr(llm_mod, "llm_ready", lambda m: (True, ""))

    with track_llm_usage(budget_calls=2) as tr:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(complete_json, "m", "sys", "u1", Out)
            f2 = pool.submit(complete_json, "m", "sys", "u2", Out)
            assert f1.result().ok is True and f2.result().ok is True

        # Budget is now 2/2 -> run_research MUST propagate LLMBudgetExceeded (never swallow as LLMUnavailable!)
        with pytest.raises(LLMBudgetExceeded):
            research_agent_mod.run_research(
                EvidenceStore(), "brief", "m", {"quick_model": "m", "deep_model": "m"},
                {"latest_facts": True, "max_steps": 1, "audit": False},
            )
    assert tr.calls == 2 and tr.total_tokens == 120


def test_pricing_timeout_does_not_block_on_hung_socket():
    def hung_fetcher(_sym: str) -> pd.DataFrame:
        time.sleep(3.0)
        return pd.DataFrame()

    t0 = time.monotonic()
    res = fetch_serial_1m_quotes(
        ["HUNG"], now_ist=datetime(2026, 12, 29, 9, 33, tzinfo=IST),
        timeout_s=0.15, retries=0, fetcher=hung_fetcher,
    )
    elapsed = time.monotonic() - t0
    assert res["HUNG"].fresh is False
    assert "timeout" in res["HUNG"].reason.lower()
    assert elapsed < 1.0  # Proves shutdown(wait=False) did NOT block for 3.0s!


def test_bhavcopy_discontinuity_guard_avoids_mixing_unadjusted_split_into_adjusted_series():
    idx = pd.bdate_range("2026-01-01", periods=70)
    df = pd.DataFrame({"Open": 200.0, "High": 205.0, "Low": 195.0, "Close": 200.0, "Volume": 500_000.0}, index=idx)
    next_d = (idx[-1] + pd.Timedelta(days=1)).date()

    # Case 1: 2:1 ex-split -> prev_close=100 vs adjusted Close=200 (50% discontinuity) -> MUST NOT append!
    bhav_split = pd.DataFrame(
        [{"open": 100.0, "high": 102.0, "low": 98.0, "close": 101.0, "prev_close": 100.0, "volume": 900_000.0, "date": next_d}],
        index=["SPLITCO"],
    )
    out1 = update_universe_eod_prices(["SPLITCO"], {"SPLITCO": df}, bhavcopy_df=bhav_split, fetch_missing=False)
    assert len(out1["SPLITCO"]) == 70

    # Case 2: Continuous bar -> prev_close=200.0 matches Close=200.0 -> appends cleanly!
    bhav_ok = pd.DataFrame(
        [{"open": 201.0, "high": 206.0, "low": 199.0, "close": 204.0, "prev_close": 200.0, "volume": 900_000.0, "date": next_d}],
        index=["OKCO"],
    )
    out2 = update_universe_eod_prices(["OKCO"], {"OKCO": df}, bhavcopy_df=bhav_ok, fetch_missing=False)
    assert len(out2["OKCO"]) == 71 and float(out2["OKCO"]["Close"].iloc[-1]) == 204.0


def test_timeline_regex_fixes_and_matter_time_window_splitting():
    # Non-product "enters" headlines must NOT match product_launch
    assert classify_topic("Company enters into settlement agreement with supplier") is None
    assert classify_topic("Stock enters ASM Stage II surveillance framework") is None

    # Brokerage target raises & future-tense commissioning must NOT classify as completed
    assert classify_status("Brokerage raises target to Rs 1,500 on strong order book") != "completed"
    assert classify_status("Board plans commissioning of Gujarat plant in FY28") == "proposed"

    # A new QIP proposed >120 days after an old completed QIP must NOT be suppressed by the old one!
    anns = [
        NewsItem(
            title="Allotment of Securities: Company completed allotment of 1000000 shares pursuant to QIP",
            published=datetime(2026, 2, 10, 18, 0), source="NSE filing", kind="announcement",
        ),
        NewsItem(
            title="Outcome of Board Meeting: Company proposes fresh Rs 1,000 crore QIP fund raising",
            published=datetime(2026, 11, 20, 18, 0), source="NSE filing", kind="announcement",
        ),
    ]
    matters = build_timeline_from_items(anns, [])
    qip_latest = next(m for m in matters if m.topic_key == "qip_fundraise")
    assert qip_latest.current_status == "proposed"
    assert qip_latest.as_of == "2026-11-20"


def test_events_word_boundary_matching_and_direct_hard_surveillance_exit(tmp_path: Path):
    macro_ev = MarketEvent(
        event_id="m1", source="et_economy", source_kind="media_rss", publisher="Economic Times",
        title="Union Budget raises solar power capex across national grid",
    )
    matched = match_universe_symbols(
        [macro_ev],
        {"UNIONBANK": "Union Bank of India", "SOLARINDS": "Solar Industries India Ltd.", "ALPHATECH": "AlphaTech Systems Ltd."},
    )
    assert matched[0].symbols == []  # Generic words "union" / "solar" MUST NOT false-match!

    # Direct hard surveillance exit in stops.py even with zero same-day announcements
    estore = ExplorerStore(tmp_path / "surv.db")
    estore.books.ensure_book("sandbox_explorer", kind="sim", strategy_id="explorer_v1", initial_capital=500_000.0)
    estore.books.record_buy_fill(
        "sandbox_explorer", symbol="RISKY", industry="Chemicals", qty=50, fill_price=100.0,
        fill_date=date(2026, 12, 1), stop_price=85.0, brokerage_rs=20.0,
    )
    idx = pd.bdate_range("2026-08-01", periods=80)
    df = pd.DataFrame({"Open": 100.0, "High": 102.0, "Low": 98.0, "Close": 100.0, "Volume": 500_000.0}, index=idx)
    rep = evaluate_explorer_stops(
        estore.books, "sandbox_explorer", latest_session=idx[-1].date(),
        prices_map={"RISKY": df}, hard_surveillance_symbols={"RISKY"},
    )
    assert len(rep.exits) == 1 and rep.exits[0].symbol == "RISKY" and "surveillance" in rep.exits[0].reason.lower()


def test_premarket_rss_symbol_matching_journal_lifecycle_roundtrips_prorated_ai_and_strict_rebase(tmp_path: Path):
    db = tmp_path / "pm.db"
    lock = tmp_path / "pm.lock"
    estore = ExplorerStore(db)
    estore.books.ensure_book("sandbox_explorer", kind="sim", strategy_id="explorer_v1", initial_capital=500_000.0)
    estore.books.ensure_book("sandbox_rules_baseline", kind="sim", strategy_id="rules_momentum_v2", initial_capital=500_000.0)

    # Queue a PLANNED BUY + planned journal for ALPHATECH
    today = date(2026, 12, 29)
    estore.books.create_intent(
        "sandbox_explorer", target_session_date=today, symbol="ALPHATECH", instrument_token="SIM:ALPHATECH",
        industry="IT", side="BUY", action="BUY", qty=100, decision_price=200.0, stop_price=175.0, reason="test",
    )
    estore.add_journal_entry(
        symbol="ALPHATECH", industry="IT", thesis="t", invalidation="s", conviction=0.7,
        source_tags=["strong_sector"], entry_plan={}, entry_date=today, status="planned",
    )

    # Two independent untagged overnight RSS stories with negative news on AlphaTech Systems!
    now_u = datetime(2026, 12, 29, 2, 0, tzinfo=UTC)
    rss_bad = [
        MarketEvent(
            event_id="r1", source="et_stocks", source_kind="media_rss", publisher="Economic Times",
            title="AlphaTech Systems plunges after regulator launches accounting fraud probe",
            published_at=now_u,
        ),
        MarketEvent(
            event_id="r2", source="mint_companies", source_kind="media_rss", publisher="Mint",
            title="Analysts downgrade AlphaTech Systems as penalty and show cause notice weigh on margins",
            published_at=now_u,
        ),
    ]
    pm = run_premarket(
        db_path=db, lock_path=lock, now_ist=datetime(2026, 12, 29, 8, 30, tzinfo=IST), notify=False,
        events_fetcher=lambda: (rss_bad, []),
        symbol_names_override={"ALPHATECH": "AlphaTech Systems Ltd."},
    )
    assert "ALPHATECH" in pm["cancelled_buys"]
    assert estore.list_journal(status="cancelled", symbol="ALPHATECH")  # Planned journal cleanly cancelled!

    # Policy-day 14:03 (Union Budget 2027-02-01) promotes researched watchlist stock -> BUY intent -> journal open!
    estore.upsert_watchlist(
        symbol="CAPLEAD", industry="Capital Goods", entry_type="buy_now", entry_low=190.0, entry_high=210.0,
        stop_price=175.0, add_level=220.0, expires_on=date(2027, 2, 15), conviction=0.7,
        source_tags=["strong_sector"], thesis_summary="Capex leader", plan={}, status="watching",
    )
    ex = run_execute(
        db_path=db, lock_path=lock, now_ist=datetime(2027, 2, 1, 14, 3, tzinfo=IST), notify=False,
        quotes_override={"CAPLEAD": LiveQuote(symbol="CAPLEAD", ltp=200.0, vol_completed_bars=5000, fresh=True)},
        prev_closes_override={"CAPLEAD": 198.0},
        price_bands_override={"CAPLEAD": {"band": 20.0}},
        intraday_events_fetcher=lambda: [
            MarketEvent(
                event_id="p1", source="et_economy", source_kind="media_rss", publisher="Economic Times",
                title="Union Budget surges Capital Goods outlay", sectors=["Capital Goods"], direction="positive",
            )
        ],
    )
    assert "CAPLEAD" in ex["policy_buys_queued"]
    assert estore.books.open_qty_map("sandbox_explorer").get("CAPLEAD", 0) > 0
    assert estore.list_journal(status="open", symbol="CAPLEAD")

    # Round-trip count: 2 FIFO lots closed on the same day count as 1 round-trip trade, not 2; partial trim counts as 0!
    fake_realized = [
        {"symbol": "A", "sell_date": date(2026, 6, 1)},
        {"symbol": "A", "sell_date": date(2026, 6, 1)},  # second FIFO lot of same exit
        {"symbol": "B", "sell_date": date(2026, 6, 5)},  # partial trim while B is still open
    ]
    assert count_closed_round_trips(fake_realized, open_qty_map={"B": 20}) == 1

    # Prorated AI cost across month boundary (Dec 30 -> Jan 2 = 3 days -> Rs 200, NOT Rs 4,000!)
    estore2 = ExplorerStore(tmp_path / "ai.db")
    estore2.books.ensure_book("sandbox_explorer", kind="sim", strategy_id="explorer_v1", initial_capital=500_000.0)
    estore2.books.ensure_book("sandbox_rules_baseline", kind="sim", strategy_id="rules_momentum_v2", initial_capital=500_000.0)
    for d in (date(2026, 12, 30), date(2027, 1, 2)):
        estore2.books.record_nav(
            "sandbox_explorer", as_of=d, raw_nav=500_000, modelled_nav=500_000,
            cash=500_000, modelled_cash=500_000, equity_value=0,
        )
    v = evaluate_shutdown(
        estore2, book_id="sandbox_explorer", baseline_book_id="sandbox_rules_baseline",
        shutdown_cfg=load_explorer_config()["shutdown"], monthly_ai_cost_rs=2000.0, today=date(2027, 1, 2),
    )
    assert v.cumulative_ai_cost_rs == 200.0

    # Strict _rebase_return_pct: returns None when < 2 rows exist on/after start_date (never falls back to all-time!)
    p1_rows = [{"as_of": "2026-12-01", "modelled_nav": 500_000}, {"as_of": "2026-12-29", "modelled_nav": 560_000}]
    assert web_app._rebase_return_pct(p1_rows, start_date="2026-12-29") is None


def test_explorer_cli_live_progress_on_stderr_and_quiet_flag(tmp_path: Path, monkeypatch):
    from sandbox.explorer import cli as exp_cli

    def fake_premarket(**kw):
        cb = kw.get("on_progress")
        if cb:
            cb("Fetching overnight events...")
            cb("Pre-market complete")
        return {"ok": True, "cancelled_buys": [], "queued_exits": [], "added_watchlist_buys": [], "warnings": []}

    monkeypatch.setattr(exp_cli, "run_premarket", fake_premarket)
    runner = CliRunner()

    r_live = runner.invoke(exp_cli.app, ["premarket", "--dry-run", "--force-window"])
    assert r_live.exit_code == 0
    assert json.loads(r_live.stdout)["ok"] is True
    assert "IST +" in r_live.stderr and "Fetching overnight events..." in r_live.stderr

    r_quiet = runner.invoke(exp_cli.app, ["premarket", "--dry-run", "--force-window", "--quiet"])
    assert r_quiet.exit_code == 0
    assert json.loads(r_quiet.stdout)["ok"] is True
    assert r_quiet.stderr == ""


def test_watch_buy_now_not_auto_bought_and_candidate_sector_diversity_cap(tmp_path: Path):
    import numpy as np

    from niveshak.models import DataEnvelope
    from sandbox.explorer.chart import ChartPlan
    from sandbox.explorer.cycle import run_evening
    from sandbox.explorer.sectors import SectorRank, discover_candidates

    # 1. WATCH item with entry_type="buy_now" MUST NOT auto-promote to BUY in step 6a,
    #    whereas a WATCH item with entry_type="breakout" hitting its trigger band DOES promote!
    db = tmp_path / "wl.db"
    lock = tmp_path / "wl.lock"
    estore = ExplorerStore(db)
    estore.books.ensure_book("sandbox_explorer", kind="sim", strategy_id="explorer_v1", initial_capital=500_000.0)
    estore.books.ensure_book("sandbox_rules_baseline", kind="sim", strategy_id="rules_momentum_v2", initial_capital=500_000.0)

    idx = pd.bdate_range(end="2026-12-29", periods=280)
    rng = np.random.default_rng(7)
    base_c = 200.0 * np.cumprod(1.0 + rng.normal(0.001, 0.008, size=len(idx)))
    df_now = pd.DataFrame(
        {"Open": base_c, "High": base_c * 1.01, "Low": base_c * 0.99, "Close": base_c, "Volume": 800_000.0},
        index=idx,
    )
    df_brk = df_now.copy()
    df_brk.iloc[-1, df_brk.columns.get_loc("Close")] = 250.0

    plan_now = ChartPlan(
        symbol="WAITVAL", entry_type="buy_now", entry_low=190.0, entry_high=260.0,
        stop_price=170.0, stop_rule="stop", exit_rule="exit",
    )
    plan_brk = ChartPlan(
        symbol="BRKOUT", entry_type="breakout", entry_low=245.0, entry_high=260.0,
        stop_price=220.0, stop_rule="stop", exit_rule="exit",
    )
    estore.upsert_watchlist(
        symbol="WAITVAL", industry="Textiles", entry_type="buy_now", entry_low=190.0, entry_high=260.0,
        stop_price=170.0, add_level=280.0, expires_on=date(2027, 1, 15), conviction=0.75,
        source_tags=["strong_sector"], thesis_summary="Wait for better valuation",
        plan=plan_now.model_dump(mode="json"), status="watching",
    )
    estore.upsert_watchlist(
        symbol="BRKOUT", industry="Chemicals", entry_type="breakout", entry_low=245.0, entry_high=260.0,
        stop_price=220.0, add_level=280.0, expires_on=date(2027, 1, 15), conviction=0.75,
        source_tags=["strong_sector"], thesis_summary="Breakout above base",
        plan=plan_brk.model_dump(mode="json"), status="watching",
    )

    class _StubDS:
        def index_prices(self, ticker: str, refresh: bool = False):
            return DataEnvelope(dataset="prices", data=df_now, as_of=date(2026, 12, 29))

        def announcements(self, sym: str, refresh: bool = False):
            return DataEnvelope(dataset="announcements", data=[])

    # Run evening with empty new candidates (universe has only WAITVAL/BRKOUT, research returns PASS/no findings)
    uni = pd.DataFrame([
        {"symbol": "WAITVAL", "name": "Wait Val Ltd", "industry": "Textiles", "series": "EQ"},
        {"symbol": "BRKOUT", "name": "Breakout Ltd", "industry": "Chemicals", "series": "EQ"},
    ])
    run_evening(
        db_path=db, lock_path=lock, phase1_locks=[], ds=_StubDS(),
        now_ist=datetime(2026, 12, 29, 21, 0, tzinfo=IST), use_llm=False, dry_run=False, notify=False,
        events_fetcher=lambda: ([], []), eod_prices_override={"WAITVAL": df_now, "BRKOUT": df_brk},
        universe_override=uni, surveillance_override={}, price_bands_override={},
        vix_override=13.0, fii_dii_override={}, corporate_calendar_override=[],
        deep_research_fn=lambda sym: {"research": {"llm_used": False, "research_failed": True}, "data": {}, "timeline": []},
        run_baseline=False,
    )
    planned_syms = {i["symbol"] for i in estore.books.list_intents("sandbox_explorer", statuses=["PLANNED"])}
    assert "BRKOUT" in planned_syms       # Breakout price-band trigger DID promote!
    assert "WAITVAL" not in planned_syms  # Deliberate WATCH with buy_now did NOT auto-buy!

    # 2. Candidate sector diversity: 5 Healthcare + 3 Textiles -> max_per_sector=2 picks at most 2 Healthcare in top 4!
    up_c = np.linspace(100.0, 260.0, len(idx))
    df_up = pd.DataFrame(
        {"Open": up_c * 0.999, "High": up_c * 1.01, "Low": up_c * 0.99, "Close": up_c, "Volume": 800_000.0},
        index=idx,
    )
    uni_div = pd.DataFrame(
        [{"symbol": f"HC{i}", "name": f"Health {i}", "industry": "Healthcare", "series": "EQ"} for i in range(5)]
        + [{"symbol": f"TX{i}", "name": f"Textile {i}", "industry": "Textiles", "series": "EQ"} for i in range(3)]
    )
    pmap_div = {s: df_up for s in uni_div["symbol"]}
    sranks = [
        SectorRank(sector="Healthcare", stock_count=5, composite_score=25.0),
        SectorRank(sector="Textiles", stock_count=3, composite_score=20.0),
    ]
    cands = discover_candidates(uni_div, pmap_div, sranks, limit=4, max_per_sector=2)
    hc_cnt = sum(1 for c in cands if c.industry == "Healthcare")
    tx_cnt = sum(1 for c in cands if c.industry == "Textiles")
    assert hc_cnt == 2 and tx_cnt == 2

    # 3. Verify tuned config budget
    ecfg = load_explorer_config()
    assert ecfg["llm_budget"]["max_deep_research_per_evening"] == 5
    assert ecfg["llm_budget"]["max_calls_per_run"] == 140
    assert ecfg["universe"]["max_candidates_per_sector"] == 2


def test_recent_ipo_short_history_analyze_caps_watchlist_and_keeps_explorer_60_bar_floor():
    import numpy as np

    from niveshak.analytics import risk as risk_mod
    from niveshak.analytics import technicals
    from niveshak.config import get_settings
    from niveshak.data.service import validate_prices
    from niveshak.models import Facts
    from sandbox.explorer.sectors import filter_tradable_universe

    # <5 bars still raises ValueError
    tiny = pd.DataFrame({"Open": [100.0] * 3, "High": [101.0] * 3, "Low": [99.0] * 3, "Close": [100.0] * 3, "Volume": [1e6] * 3},
                        index=pd.bdate_range(end="2026-12-29", periods=3))
    with pytest.raises(ValueError, match="only 3 bars"):
        validate_prices(tiny)

    # 42-bar recent IPO (like JPL) passes validate_prices with explicit warning and zero NaNs in technicals
    idx = pd.bdate_range(end="2026-12-29", periods=42)
    c = np.linspace(500.0, 560.0, 42)
    df42 = pd.DataFrame({"Open": c * 0.999, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": np.full(42, 2e6)}, index=idx)
    warns = validate_prices(df42)
    assert any("42 daily bars < 60" in w for w in warns)

    tf = technicals.analyze(df42)
    assert tf.metrics["short_history_ipo"] is True
    assert tf.metrics["bars_count"] == 42
    assert tf.metrics["price"] == 560.0
    assert tf.metrics["sma50"] is None and tf.metrics["trend_stage"] is None
    assert tf.score == 50.0 and tf.data_gaps

    # Risk engine caps recent IPO at WATCHLIST (never BUY even in legacy high-score mode)
    ff = Facts(
        dimension="fundamental",
        score=95.0,
        metrics={
            "roe_pct": 25.0,
            "promoter_pledged_pct": 0.0,
            "ocf_3y_cr": 500.0,
            "debt_to_equity": 0.1,
            "interest_cover": 20.0,
        },
    )
    mf = Facts(dimension="macro_news", score=90.0, metrics={"adverse_events": [], "announcements_missing": False})
    s = get_settings()
    plan_v2 = risk_mod.decide({"fundamental": ff, "technical": tf, "macro_news": mf}, {}, s, 1_000_000, 0.0, 0)
    assert plan_v2.rating == Rating.WATCHLIST
    assert any(g.name == "Price history (IPO)" and not g.passed for g in plan_v2.gates)

    s_legacy = {**s, "ratings": {**s["ratings"], "mode": "legacy"}}
    plan_leg = risk_mod.decide({"fundamental": ff, "technical": tf, "macro_news": mf}, {}, s_legacy, 1_000_000, 0.0, 0)
    assert plan_leg.rating == Rating.WATCHLIST

    # Explorer still strictly enforces >= 60 bars
    uni = pd.DataFrame([{"symbol": "JPL", "name": "Jio Platforms Limited", "industry": "Telecom", "series": "EQ"}])
    kept, rej = filter_tradable_universe(uni, {"JPL": df42})
    assert kept.empty and rej[0].symbol == "JPL" and "<60 bars" in rej[0].reason
