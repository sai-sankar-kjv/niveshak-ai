import shutil

import pytest
from fastapi.testclient import TestClient

from niveshak.config import get_settings
from niveshak.web import app as web


@pytest.fixture
def client(tmp_path, monkeypatch, fixtures):
    day = tmp_path / "2026-01-01"
    day.mkdir()
    shutil.copy(fixtures / "memo_TCS.json", day / "TCS.json")
    monkeypatch.setitem(get_settings(), "reports_dir", str(tmp_path))
    return TestClient(web.app), "TCS"


def test_home_lists_reports(client):
    c, sym = client
    r = c.get("/")
    assert r.status_code == 200 and f"/reports/2026-01-01/{sym}" in r.text and "htmx.min.js" in r.text
    assert "/static/dashboard.css" in r.text and "/static/dashboard.js" in r.text
    assert c.get("/static/dashboard.css").status_code == 200
    assert c.get("/static/dashboard.js").status_code == 200


def test_kernel_renders_date_nav_history(client, monkeypatch):
    from datetime import date

    c, _ = client
    fake_ctx = {
        "scorecard": {
            "books": {},
            "benchmarks": {"nifty500_net_return_pct": None, "momentum30_net_return_pct": None},
            "tier1_operational": {"ready": False, "note": "test", "checks": {"ok": True}},
            "tier2_strategy": {"ready": False, "checks": {"ok": False}},
            "reviewer_attribution": {
                "counts": {"APPROVE": 0, "HALF": 0, "DELAY": 0, "VETO": 0},
                "selected_counts": {"APPROVE": 0, "HALF": 0, "DELAY": 0, "VETO": 0},
                "shadow_counts": {"APPROVE": 0, "HALF": 0, "DELAY": 0, "VETO": 0},
                "mean_veto_spread_pp": None,
                "approve_minus_veto_pp": None,
            },
        },
        "lots": [],
        "intents": [],
        "decisions": [],
        "nav_history": [
            {
                "as_of": date(2026, 12, 28),
                "raw_nav": 500000.0,
                "modelled_nav": 499950.0,
                "cash": 499950.0,
                "equity_value": 0.0,
                "daily_drawdown_pct": 0.01,
            },
            {
                "as_of": date(2026, 12, 27),
                "raw_nav": 500000.0,
                "modelled_nav": 500000.0,
                "cash": 500000.0,
                "equity_value": 0.0,
                "daily_drawdown_pct": 0.0,
            },
        ],
        "sched": {"decide": {"loaded": False, "schedule": ""}, "execute": {"loaded": False, "schedule": ""}},
        "last_decide_at": None,
        "last_execute_at": None,
        "halt_notice": "",
        "report_links": {},
    }
    monkeypatch.setattr(web, "_kernel_page_context", lambda halt_notice="": fake_ctx)
    r = c.get("/kernel")
    assert r.status_code == 200 and '"2026-12-28"' in r.text and "kernel-nav-chart" in r.text
    r_leg = c.get("/swarm", follow_redirects=False)
    assert r_leg.status_code == 307 and r_leg.headers["location"] == "/kernel"


def test_report_page_renders_memo(client):
    c, sym = client
    # Default is Short Summary with clear Buy/Hold/Sell guidance and Long toggle
    r = c.get(f"/reports/2026-01-01/{sym}")
    assert r.status_code == 200 and "What should I do?" in r.text and "Trade plan" in r.text and "SEBI" in r.text
    assert f"/reports/2026-01-01/{sym}/pdf?format=short" in r.text
    assert f"/reports/2026-01-01/{sym}?format=long" in r.text
    assert "Save as PDF" in r.text and "@media print" in r.text
    # ?format=long switches to full audit report with Short toggle
    rl = c.get(f"/reports/2026-01-01/{sym}?format=long")
    assert rl.status_code == 200 and "Data provenance" in rl.text and f"/reports/2026-01-01/{sym}?format=short" in rl.text


def test_report_pdf_download_endpoint_and_traversal_guard(client, monkeypatch):
    from pathlib import Path

    from niveshak.reports import render

    c, sym = client
    assert c.get("/reports/..%2F..%2Fetc/passwd/pdf").status_code == 404
    assert c.get("/reports/2026-01-01/NOPE/pdf").status_code == 404

    seen_details: list[str] = []

    def fake_to_pdf(memo, out_path, **kw):
        seen_details.append(kw.get("detail", "short"))
        p = Path(out_path)
        p.write_bytes(b"%PDF-1.4\n%mock\n" + b"0" * 120)
        return p

    monkeypatch.setattr(render, "to_pdf", fake_to_pdf)
    r = c.get(f"/reports/2026-01-01/{sym}/pdf")
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert f"{sym}_2026-01-01.pdf" in r.headers["content-disposition"] and r.content.startswith(b"%PDF-")
    rl = c.get(f"/reports/2026-01-01/{sym}/pdf?format=long")
    assert rl.status_code == 200 and f"{sym}_2026-01-01_long.pdf" in rl.headers["content-disposition"]
    assert seen_details == ["short", "long"]


def test_report_path_traversal_blocked(client):
    c, _ = client
    assert c.get("/reports/..%2F..%2Fetc/passwd").status_code == 404
    assert c.get("/reports/2026-01-01/NOPE").status_code == 404


def test_health_page(client):
    c, _ = client
    assert c.get("/health").status_code == 200


def test_health_page_expires_old_circuits_and_marks_recovered_errors(client, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from niveshak.data import service
    from niveshak.data.cache import Store
    from niveshak.data.router import CircuitBreaker

    store = Store(f"sqlite:///{tmp_path / 'health.db'}")
    CircuitBreaker(store, failures=1, cooldown_min=-1).failure("expired", "boom")
    CircuitBreaker(store, failures=1, cooldown_min=60).failure("cooling", "boom")
    recovered = CircuitBreaker(store, failures=3)
    recovered.failure("recovered", "boom")
    recovered.success("recovered")
    monkeypatch.setattr(service, "get_service", lambda: SimpleNamespace(health=store.all_health))

    assert [h["provider"] for h in store.all_health() if h["open_until"]] == ["cooling"]
    page = client[0].get("/health").text
    assert "Circuit Open (1)" in page and "Recovered. Old failure" in page and " IST: boom" in page


def test_alerts_page(client):
    c, _ = client
    r = c.get("/alerts")
    assert r.status_code == 200 and "Daily portfolio watchdog" in r.text


def test_portfolio_page(client):
    c, _ = client
    r = c.get("/portfolio")
    assert r.status_code == 200 and "Portfolio X-Ray" in r.text


def test_csrf_blocks_cross_origin_run_and_templates_render_flag_and_safe_urls(client, fixtures):
    from niveshak.models import Gate, NewsItem
    from niveshak.reports import render

    c, _ = client
    resp = c.post("/run", data={"symbols": "TCS"}, headers={"Origin": "https://evil.example"})
    assert resp.status_code == 403

    memo = render.load_memo(fixtures / "memo_TCS.json")
    memo.gates.append(Gate(name="Leverage", passed=False, detail="D/E 2.0", effect="flag"))
    memo.events = [NewsItem(title="Bad link", url="javascript:alert(1)", impact=-1)]
    memo.evidence = {
        "backtest_period": "2023-03-31..2026-03-31",
        "backtest": {
            "holdout_excess_6m": {"n": 419, "mean": 12.6, "hit_rate_pct": 56.8},
            "holdout_spread_vs_universe_6m": {"mean_pp": 4.46, "t_stat": 1.74, "nw_t_stat_lag1": 1.47},
        },
    }
    memo.evidence_index = {
        "D.Nov2026.9": {"text": "A" * 500 + " Hyderabad breakeven tail", "source": "concall", "as_of": "Nov 2026", "url": None}
    }
    memo.peers = {
        "group": "Hospitals",
        "peers": ["Max"],
        "metrics": {"Occupancy": {"own": 67.0, "own_period": "Mar 2026", "peer_median": 68.0, "n_peers": 5}},
    }
    memo.agent_reports["fundamental"].llm_used = True
    memo.agent_reports["fundamental"].score_adjustment = -1.0
    memo.score_components["fundamental"] = round(memo.facts["fundamental"].score - 1.0, 1)
    # Long format preserves full audit evidence, HAC stats, peer period, and score adjustments
    html = render.to_html(memo, detail="long")
    md = render.to_markdown(memo, detail="long")
    assert "risk flag (halves size)" in html and "risk flag (halves size)" in md
    assert "javascript:alert" not in html and "javascript:alert" not in md
    assert "Newey-West HAC t = 1.47" in html and "Newey-West HAC t = 1.47" in md
    assert "partial re-rating fair value" in md and "partial re-rating fair value" in html
    assert "Hyderabad breakeven tail" in md  # full evidence excerpt preserved, never cut off at 220 chars
    assert "(Mar 2026)" in md and "(Mar 2026)" in html
    assert f"base {memo.facts['fundamental'].score} -1 = {memo.score_components['fundamental']}" in html
    assert f"base {memo.facts['fundamental'].score} -1 = {memo.score_components['fundamental']}" in md

    # Short format (default) strips internal `[F.*]` tags while preserving non-citation brackets like `[U.S. FDA]`
    memo.thesis = ["Strong momentum [F.technical.momentum_pct_rank] and [U.S. FDA] clearance [D.Nov2026.4, T.cash_flow.ocf]."]
    memo.valuation = {
        "reverse_dcf_implied_growth_pct": 8.5, "historical_growth_pct": 14.0,
        "market_expectation": "undemanding", "base_fair_value": 2900.0, "base_upside_pct": None,
    }
    s_html = render.to_html(memo)
    s_md = render.to_markdown(memo)
    assert "What should I do?" in s_html and "If you are planning to buy" in s_html and "If you already hold" in s_html
    assert "[F.technical.momentum_pct_rank]" not in s_html and "[D.Nov2026.4" not in s_md
    assert "[U.S. FDA]" in s_html and "[U.S. FDA]" in s_md
    assert '<span class="pill ok">undemanding</span>' in s_html
    assert "Data provenance" not in s_html  # kept strictly in long format

    # Web route respects settings.report_format when ?format= is omitted
    from niveshak.config import get_settings

    old_fmt = get_settings().get("report_format")
    try:
        get_settings()["report_format"] = "long"
        r_cfg_long = c.get("/reports/2026-01-01/TCS")
        assert r_cfg_long.status_code == 200 and "Data provenance" in r_cfg_long.text
    finally:
        get_settings()["report_format"] = old_fmt


def test_review_badge_and_fractional_tranche_guidance(fixtures):
    from niveshak.models import Position, Rating
    from niveshak.reports import render

    memo = render.load_memo(fixtures / "memo_TCS.json")
    memo.rating = Rating.BUY
    memo.human_review = ""
    memo.debate = {"judge": {"stronger_side": "bull"}}
    memo.facts["technical"].metrics["rsi_weekly"] = 58.0
    memo.facts["technical"].metrics["sma50"] = 2400.0
    memo.position = Position(qty=10, amount=25330.0, pct_capital=2.5, risk_amount=2000.0)

    # Clean BUY -> standard green BUY badge and no tranche caution
    needs, lbl, col = render.review_badge(memo)
    assert not needs and lbl == "BUY" and col == "#0a7d32"
    assert render.tranche_guidance(memo) == ""

    # Overbought RSI >= 75 + Bear Judge -> amber BUY · REVIEW badge + 50% starter tranche (5 + 5 shares)
    memo.facts["technical"].metrics["rsi_weekly"] = 80.2
    memo.debate = {"judge": {"stronger_side": "bear"}}
    needs2, lbl2, col2 = render.review_badge(memo)
    assert needs2 and lbl2 == "BUY · REVIEW" and col2 == "#b7791f"
    tg = render.tranche_guidance(memo)
    assert "50% starter tranche of 5 share(s)" in tg and "remaining 5 share(s)" in tg
    html = render.to_html(memo)
    md = render.to_markdown(memo)
    assert "BUY · REVIEW" in html and "#b7791f" in html and "Staged entry" in html
    assert "**BUY · REVIEW**" in md and "**Staged entry:**" in md
    # Long format also shows BUY · REVIEW badge and Tranche plan row
    assert "Tranche plan" in render.to_html(memo, detail="long") and "| Tranche plan |" in render.to_markdown(memo, detail="long")

    # Indivisible 1-share lot -> graceful 1-share warning instead of nonsensical 0-share split
    memo.position = Position(qty=1, amount=15200.0, pct_capital=15.2, risk_amount=3000.0)
    assert "1-share indivisible lot" in render.tranche_guidance(memo)

    # Informational ASM-risk heads-up: fires only when BUY + mom > 100% + RSI > 80 (and not already on surveillance)
    memo.facts["technical"].metrics["momentum_12_1_pct"] = 95.0
    memo.facts["technical"].metrics["rsi_weekly"] = 82.0
    assert render.asm_risk_headsup(memo) == ""
    memo.facts["technical"].metrics["momentum_12_1_pct"] = 136.2
    memo.facts["technical"].metrics["rsi_weekly"] = 79.5
    assert render.asm_risk_headsup(memo) == ""
    memo.facts["technical"].metrics["rsi_weekly"] = 80.6
    hu = render.asm_risk_headsup(memo)
    assert "often put on exchange surveillance" in hu and "not a sell signal" in hu
    assert "often put on exchange surveillance" in render.action_guidance(memo)["new_buyer"]["detail"]
    assert "often put on exchange surveillance" in render.to_html(memo)
    assert "often put on exchange surveillance" in render.to_markdown(memo)
    assert "Heads-up" in render.to_html(memo, detail="long") and "| Heads-up |" in render.to_markdown(memo, detail="long")
    assert memo.rating == Rating.BUY and memo.position.qty == 1  # purely informational: rating & size untouched!
    memo.facts["technical"].metrics["surveillance_flags"] = ["LTASM Stage I"]
    assert render.asm_risk_headsup(memo) == ""
    memo.facts["technical"].metrics.pop("surveillance_flags", None)

    # Plain-English WATCHLIST guidance: no nested `))`, no `BUY needs top 20%` spam, distinguishes weak vs sideways
    memo.rating = Rating.WATCHLIST
    memo.gates = []
    memo.facts["technical"].metrics["momentum_pct_rank"] = 0.0
    memo.facts["technical"].metrics["trend_stage"] = 4
    g_weak = render.action_guidance(memo)
    assert g_weak["new_buyer"]["label"] == "DO NOT BUY YET" and g_weak["existing_holder"]["label"] == "SELL / SWITCH"
    assert "))" not in g_weak["existing_holder"]["detail"] and "BUY needs top 20%" not in g_weak["existing_holder"]["detail"]

    memo.facts["technical"].metrics["momentum_pct_rank"] = 55.0
    memo.facts["technical"].metrics["trend_stage"] = 2
    g_mid = render.action_guidance(memo)
    assert g_mid["new_buyer"]["label"] == "WAIT" and g_mid["existing_holder"]["label"] == "HOLD"


def test_short_report_guards_nonex_generic_peer_group_headline_cut_and_review_copy(fixtures):
    from datetime import datetime

    from niveshak.models import NewsItem, Rating
    from niveshak.reports import render

    memo = render.load_memo(fixtures / "memo_TCS.json")
    memo.symbol = "URBANCO"
    memo.industry = "Consumer Services"
    memo.rating = Rating.BUY
    memo.target_zone = None
    memo.reward_risk = None
    memo.valuation = {"unavailable": "needs positive TTM EPS and ROE"}
    memo.debate = {"judge": {"stronger_side": "bear", "thesis_robustness": "moderate", "swing_factor": "cash flow"}}
    memo.facts["fundamental"].metrics.update(pe=None, eps_ttm=-2.94, pb=15.78, median_pe_5y=None)
    memo.peers = {
        "group": "Company",
        "own_row": None,
        "peers": ["Eternal", "Swiggy"],
        "metrics": {"P/E": {"own": None, "own_period": None, "peer_median": 190.7, "n_peers": 4}},
    }
    memo.events = [
        NewsItem(
            title=(
                "Ultra Topco Lux offloads Rs 148 crore worth Urban Company shares; "
                "three investors sell 3.2% Coforge stake"
            ),
            published=datetime(2026, 11, 30, 9, 13),
            impact=-1,
        )
    ]

    html = render.to_html(memo)
    md = render.to_markdown(memo)
    assert "Nonex" not in html and "Peer group (Company)" not in html
    assert "Peer group (Consumer Services)" in html
    assert "P/E n/a — negative TTM earnings; trades at <b>15.78x</b> P/B" in html
    assert "n/a (trail weekly stop)" in html and "n/a (trail weekly stop)" in md
    assert "Cof " not in html and not html.endswith("Cof") and "…" in html and "3.2% Cof<" not in html
    assert "until risks outweigh the bull case cools off" not in html
    assert "fundamental debate leans bearish" in html

    # Profitable stock omitted from Screener's peer table falls back to its own Screener P/E
    memo.facts["fundamental"].metrics.update(pe=115.0, eps_ttm=12.0)
    html_prof = render.to_html(memo)
    assert "Nonex" not in html_prof and "vs URBANCO <b>115.0x</b>" in html_prof
    # Long format also replaces generic `Company` peer group with industry
    assert "Peers <small class=\"muted\">Consumer Services</small>" in render.to_html(memo, detail="long")
    assert "## Peers (Consumer Services)" in render.to_markdown(memo, detail="long")


def test_web_dashboard_track_isolation_prg_halt_accumulate_and_none_guards(tmp_path, monkeypatch, fixtures):
    import shutil

    from fastapi.testclient import TestClient

    from niveshak.analytics.crowding import MomentumCrowdingReport, save_crowding
    from niveshak.config import get_settings
    from niveshak.data.cache import Store
    from niveshak.kernel.cycle import PRIMARY_BOOK
    from niveshak.kernel.store import BookStore
    from niveshak.models import Rating
    from niveshak.reports import render
    from niveshak.web import app as web_mod

    # 1. Track 1 personal reports/ vs Track 2 kernel_reports/ isolation + ACCUMULATE ON DIPS badge/count
    rep_personal = tmp_path / "reports"
    rep_kernel = tmp_path / "kernel_reports"
    (rep_personal / "2026-12-28").mkdir(parents=True)
    (rep_kernel / "2026-12-28").mkdir(parents=True)

    m_acc = render.load_memo(fixtures / "memo_TCS.json")
    m_acc.rating = Rating.ACCUMULATE
    (rep_personal / "2026-12-28" / "TCS.json").write_text(m_acc.model_dump_json())
    shutil.copy(fixtures / "memo_TCS.json", rep_kernel / "2026-12-28" / "KERNEL_ONLY.json")
    save_crowding(
        rep_personal / "2026-12-28",
        MomentumCrowdingReport(
            as_of=m_acc.as_of, universe_size=500, top_bucket_size=40, prefiltered=True,
            top_median_pe=42.0, rest_median_pe=None, pe_premium_ratio=None,
            top_sector="IT", top_sector_pct=30.0, sector_hhi=0.18, corr_63d=None, corr_252d=None,
        ),
    )

    st = Store(f"sqlite:///{tmp_path / 'web_iso.db'}")
    bs = BookStore(st)
    bs.ensure_book(PRIMARY_BOOK, kind="megabull", initial_capital=500_000.0)
    bs.ensure_book("sandbox_exp", kind="sim", initial_capital=500_000.0)
    bs.record_buy_fill(
        PRIMARY_BOOK, symbol="TCS", industry="IT", qty=5,
        fill_price=1000.0, fill_date=m_acc.as_of, stop_price=900.0, brokerage_rs=0.0,
    )
    bs.record_buy_fill(
        PRIMARY_BOOK, symbol="KERNEL_ONLY", industry="IT", qty=5,
        fill_price=1000.0, fill_date=m_acc.as_of, stop_price=900.0, brokerage_rs=0.0,
    )
    bs.create_intent(
        PRIMARY_BOOK, target_session_date=m_acc.as_of, symbol="TCS", instrument_token="1",
        industry="IT", side="BUY", action="ADD", qty=2, decision_price=1000.0,
    )

    s = get_settings()
    old_rep = s["reports_dir"]
    old_k_rep = s["kernel"]["reports_dir"]
    s["reports_dir"] = str(rep_personal)
    s["kernel"]["reports_dir"] = str(rep_kernel)
    monkeypatch.setattr("niveshak.data.service.get_service", lambda: type("S", (), {"store": st})())
    monkeypatch.setattr("niveshak.agents.graph.load_portfolio", lambda _p: {})
    try:
        c = TestClient(web_mod.app)
        # Home: ACCUMULATE ON DIPS counted as 1 and rendered amber (warn), NOT red (bad)!
        r_home = c.get("/")
        assert r_home.status_code == 200
        assert "1 ACC" in r_home.text
        assert 'pill warn">ACCUMULATE' in r_home.text

        # Portfolio: None crowding metrics never render literal "Nonex" or "None / None"
        r_pf = c.get("/portfolio")
        assert r_pf.status_code == 200
        assert "Nonex" not in r_pf.text and "None / None" not in r_pf.text

        # Kernel: links ONLY to Track 2 /kernel/reports/ (never Track 1 /reports/2026-12-28/TCS!) and ADD is green (`pill ok`)
        r_kw = c.get("/kernel")
        assert r_kw.status_code == 200
        assert "/reports/2026-12-28/TCS" not in r_kw.text
        assert "/kernel/reports/2026-12-28/KERNEL_ONLY" in r_kw.text
        assert 'pill ok">ADD' in r_kw.text
        assert c.get("/kernel/reports/2026-12-28/KERNEL_ONLY").status_code == 200
        assert c.get("/kernel/reports/2026-12-28/TCS").status_code == 404

        # POST /kernel/halt returns 303 PRG redirect, halts primary book, and leaves sandbox_exp active!
        r_halt = c.post("/kernel/halt", follow_redirects=False)
        assert r_halt.status_code == 303 and r_halt.headers["location"].startswith("/kernel?halted=")
        assert bs.get_book(PRIMARY_BOOK)["status"] == "halted"
        assert bs.get_book("sandbox_exp")["status"] == "active"

        # After CLI resume, revisiting the redirect URL does NOT re-halt or show a stale halt banner!
        bs.set_book_status(PRIMARY_BOOK, "active", "cli resume")
        r_after = c.get(r_halt.headers["location"])
        assert r_after.status_code == 200
        assert bs.get_book(PRIMARY_BOOK)["status"] == "active"
        assert "Halted book(s):" not in r_after.text
    finally:
        s["reports_dir"] = old_rep
        s["kernel"]["reports_dir"] = old_k_rep

