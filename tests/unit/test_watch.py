from __future__ import annotations

import json
import plistlib
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from niveshak.cli import app
from niveshak.config import get_settings
from niveshak.data.cache import Store
from niveshak.data.providers.yahoo import MACRO_PROXIES, NIFTY500
from niveshak.models import DataEnvelope, Instrument, InvestmentMemo, NewsItem, Rating
from niveshak.watch import monitor, notify, schedule


def _price_df(closes: list[float], end_date: date) -> pd.DataFrame:
    # Build business days ending on end_date (handling exact end_date as final index)
    dates = pd.bdate_range(end=pd.Timestamp(end_date), periods=len(closes))
    arr = np.asarray(closes, dtype=float)
    return pd.DataFrame({"Open": arr, "High": arr * 1.01, "Low": arr * 0.99, "Close": arr, "Volume": 1_000_000}, index=dates)


def _bull_bench(end_date: date, bear: bool = False) -> pd.DataFrame:
    vals = np.linspace(1000.0, 700.0, 260) if bear else np.linspace(1000.0, 1400.0, 260)
    return _price_df(vals.tolist(), end_date)


def _memo_json(sym: str, stop: float, price: float, rating: Rating = Rating.BUY, as_of: date = date(2026, 12, 23)) -> str:
    m = InvestmentMemo(
        symbol=sym, name=sym, industry="Healthcare", as_of=as_of, price=price, rating=rating,
        composite_score=80.0, score_components={"fundamental": 80, "technical": 80, "macro_news": 80},
        confidence="high", thesis=["t"], bull_case=["b"], bear_case=["r"],
        entry_zone=(price * 0.95, price), target_zone=(price * 1.2, price * 1.3),
        invalidation_price=stop, invalidation_rule="weekly close below 200-DMA",
        reward_risk=2.0, horizon_months=(6, 12), position=None, gates=[], facts={},
    )
    return m.model_dump_json()


class _FakeDS:
    def __init__(
        self,
        store: Store,
        prices: dict[str, pd.DataFrame],
        bench: pd.DataFrame,
        vix: float = 14.0,
        surveillance: dict | None = None,
        price_bands: dict | None = None,
        announcements: dict[str, list[NewsItem]] | None = None,
        large_deals: dict[str, list[dict]] | None = None,
        news_items: dict[str, list[NewsItem]] | None = None,
        bhav: pd.DataFrame | None = None,
        actions: dict[str, list[dict]] | None = None,
        stale: bool = False,
    ):
        self.store = store
        self._bhav = bhav
        self._actions = actions or {}
        self._stale = stale
        self._prices = prices
        self._bench = bench
        self._vix = vix
        self._surv = surveillance or {}
        self._bands = price_bands or {}
        self._anns = announcements or {}
        self._deals = large_deals or {}
        self._news = news_items or {}

    def news(self, name: str, symbol: str, refresh: bool = False, *, strict: bool = False) -> DataEnvelope:
        return DataEnvelope(dataset="news", data=self._news.get(symbol, []), source="fake")

    def bhavcopy(self, refresh: bool = False) -> DataEnvelope:
        return DataEnvelope(dataset="bhavcopy", data=self._bhav, source="fake")

    def corporate_actions(self, symbol: str, refresh: bool = False) -> DataEnvelope:
        actions = self._actions.get(symbol, [])
        if isinstance(actions, str):  # a router warning instead of data, as for an empty or failed NSE fetch
            return DataEnvelope(dataset="corp_actions", data=None, warnings=[actions])
        return DataEnvelope(dataset="corp_actions", data=actions, source="fake")

    def index_prices(self, ticker: str, refresh: bool = False) -> DataEnvelope:
        if ticker == NIFTY500:
            return DataEnvelope(dataset="prices", data=self._bench, source="fake", stale=self._stale)
        if ticker == MACRO_PROXIES["india_vix"]:
            df = _price_df([self._vix] * 5, self._bench.index[-1].date())
            return DataEnvelope(dataset="prices", data=df, source="fake")
        return DataEnvelope(dataset="prices", data=None)

    def prices(self, symbol: str, refresh: bool = False) -> DataEnvelope:
        df = self._prices.get(symbol)
        return DataEnvelope(dataset="prices", data=df, source="fake" if df is not None else None, stale=self._stale)

    def surveillance(self, refresh: bool = False) -> DataEnvelope:
        return DataEnvelope(dataset="surveillance", data=self._surv, source="fake")

    def price_bands(self, refresh: bool = False) -> DataEnvelope:
        return DataEnvelope(dataset="price_bands", data=self._bands, source="fake")

    def announcements(self, symbol: str, refresh: bool = False) -> DataEnvelope:
        return DataEnvelope(dataset="announcements", data=self._anns.get(symbol, []), source="fake")

    def large_deals(self, symbol: str | None = None, refresh: bool = False) -> DataEnvelope:
        return DataEnvelope(dataset="large_deals", data=self._deals.get(symbol or "", []), source="fake")


def test_watch_critical_triggers_dedup_and_holiday_guard(tmp_path, monkeypatch):
    # Friday 2026-12-25: test weekly stop breach, -6% shock, ASM surveillance, 5% band, SEBI filing, bulk deal, LTCG 20d
    fri = date(2026, 12, 25)
    store = Store(f"sqlite:///{tmp_path / 'w.db'}")
    rep_dir = tmp_path / "reports"
    (rep_dir / "2026-12-23").mkdir(parents=True)
    (rep_dir / "2026-12-23" / "ALPHA.json").write_text(_memo_json("ALPHA", stop=100.0, price=110.0))

    closes = [110.0] * 218 + [104.0, 97.5]  # -6.25% single-day drop AND Friday close below stop 100.0
    ds = _FakeDS(
        store,
        prices={"ALPHA": _price_df(closes, fri)},
        bench=_bull_bench(fri),
        surveillance={"ALPHA": {"flags": ["LTASM Stage I"]}},
        price_bands={"ALPHA": {"band": 5.0, "band_raw": "5", "series": "BE"}},
        announcements={"ALPHA": [
            NewsItem(title="Order passed by SEBI against promoter", published=datetime(2026, 12, 24, 17, 0)),
            NewsItem(title="Trading Window closure for Q3 financial results", published=datetime(2026, 12, 24, 16, 0)),
        ]},
        large_deals={"ALPHA": [{"as_of": fri, "symbol": "ALPHA", "kind": "bulk", "client": "Big Fund",
                                "side": "SELL", "qty": 100000, "price": 97.5, "value_cr": 0.98}]},
    )
    pf = {
        "capital": 100_000,
        "holdings": [{"symbol": "ALPHA", "qty": 100, "avg_cost": 80.0, "buy_date": date(2026, 1, 10), "sector": "Healthcare"}],
    }
    monkeypatch.setattr(notify, "dispatch_notifications", lambda rep, cfg: {"telegram": (True, "ok"), "webex": (True, "ok")})

    rep1 = monitor.run_watch(ds, pf, get_settings(), today=fri, use_llm=False, reports_root=rep_dir)
    cats = {a.category for a in rep1.alerts}
    assert {"stop_breach", "price_shock", "surveillance", "circuit_band", "nse_filing", "large_deal", "ltcg_milestone"} <= cats
    surv_alert = next(a for a in rep1.alerts if a.category == "surveillance")
    assert surv_alert.severity == "warning" and "not a sell signal" in surv_alert.detail
    assert next(a for a in rep1.alerts if a.category == "circuit_band").severity == "critical"
    assert not any("Trading Window" in a.title for a in rep1.alerts)
    assert rep1.report_path and (rep_dir / fri.isoformat() / "watch_alerts.md").exists()
    assert rep1.delivery == {"telegram": [True, "ok"], "webex": [True, "ok"]}

    # Second run same day: every alert deduplicated -> silent!
    rep2 = monitor.run_watch(ds, pf, get_settings(), today=fri, use_llm=False, reports_root=rep_dir)
    assert len(rep2.alerts) == 0 and rep2.suppressed_duplicates >= 7

    # Holiday check: next weekday with same bench market date -> is_holiday=True and price_shock suppressed even with force=True
    rep_hol = monitor.run_watch(ds, pf, get_settings(), today=fri + timedelta(days=3), force=True, use_llm=False,
                                reports_root=rep_dir)
    assert rep_hol.is_holiday is True
    assert "price_shock" not in {a.category for a in rep_hol.alerts}


def test_watch_alert_is_queued_and_not_marked_notified_when_telegram_is_offline(tmp_path, monkeypatch):
    wed = date(2026, 12, 23)
    store = Store(f"sqlite:///{tmp_path / 'offline.db'}")
    ds = _FakeDS(store, prices={"DROP": _price_df([110.0] * 219 + [100.0], wed)}, bench=_bull_bench(wed))
    pf = {"capital": 100_000, "holdings": [{"symbol": "DROP", "qty": 10, "avg_cost": 100.0, "buy_date": wed}]}
    base = get_settings()
    settings = {**base, "watch": {**base["watch"], "channels": {"telegram": True, "webex": False, "macos": False},
                                  "learning_cadence": "off"}}
    monkeypatch.setattr(notify, "_send_telegram", lambda msg: (False, "ConnectError: no DNS"))
    outbox = tmp_path / "queued.jsonl"
    monkeypatch.setenv("NIVESHAK_FAILED_ALERTS_PATH", str(outbox))

    monitor.run_watch(ds, pf, settings, today=wed, use_llm=False, reports_root=tmp_path / "reports")

    assert "DROP" in outbox.read_text(encoding="utf-8")
    recorded = monitor.WatchStore(store).recent_alerts()
    assert recorded and not any(a["notified"] for a in recorded)


def test_watch_midweek_stop_near_vs_severe_and_regime_vix_shifts(tmp_path):
    wed = date(2026, 12, 23)
    store = Store(f"sqlite:///{tmp_path / 'w2.db'}")
    ws = monitor.WatchStore(store)
    ws.set_state("last_regime", "bull")
    ws.set_state("last_vix_high", "0")

    rep_dir = tmp_path / "reports"
    (rep_dir / "2026-12-23").mkdir(parents=True)
    (rep_dir / "2026-12-23" / "NEAR.json").write_text(_memo_json("NEAR", stop=100.0, price=110.0))
    (rep_dir / "2026-12-23" / "CRASH.json").write_text(_memo_json("CRASH", stop=100.0, price=110.0))
    (rep_dir / "2026-12-23" / "MILD.json").write_text(_memo_json("MILD", stop=100.0, price=110.0))

    ds = _FakeDS(
        store,
        prices={
            "NEAR": _price_df([103.0] * 219 + [102.0], wed),   # +2% above stop -> warning stop_near only
            "CRASH": _price_df([96.0] * 219 + [93.0], wed),   # -7% below stop mid-week -> critical stop_breach
            "MILD": _price_df([100.0] * 219 + [98.0], wed),   # -2% below stop -> warning stop_breach_midweek
        },
        bench=_bull_bench(wed, bear=True),
        vix=24.5,
    )
    pf = {
        "capital": 100_000,
        "holdings": [
            {"symbol": "NEAR", "qty": 10, "avg_cost": 105.0, "buy_date": wed, "sector": "IT"},
            {"symbol": "CRASH", "qty": 10, "avg_cost": 105.0, "buy_date": wed, "sector": "IT"},
            # Profitable old lot near LTCG paired with larger losing recent lot -> per-lot LTCG alert must still fire!
            {"symbol": "MILD", "qty": 10, "avg_cost": 70.0, "buy_date": date(2026, 1, 5), "sector": "IT"},
            {"symbol": "MILD", "qty": 50, "avg_cost": 150.0, "buy_date": wed, "sector": "IT"},
        ],
    }
    rep = monitor.run_watch(ds, pf, get_settings(), today=wed, dry_run=True, use_llm=False, reports_root=rep_dir)
    by_cat_sym = {(a.category, a.symbol): a.severity for a in rep.alerts}
    assert by_cat_sym[("stop_near", "NEAR")] == "warning"
    assert ("stop_breach", "NEAR") not in by_cat_sym
    assert by_cat_sym[("stop_breach", "CRASH")] == "critical"
    assert by_cat_sym[("stop_breach_midweek", "MILD")] == "warning"
    assert by_cat_sym[("ltcg_milestone", "MILD")] == "warning"
    assert by_cat_sym[("regime_shift", None)] == "warning"
    assert by_cat_sym[("vix_spike", None)] == "warning"

    # Holiday-Friday check: Thursday bar below stop evaluated on Friday evening -> critical weekly stop_breach!
    thu = date(2026, 12, 24)
    fri_hol = date(2026, 12, 25)
    ds_hol = _FakeDS(store, prices={"MILD": _price_df([100.0] * 219 + [98.0], thu)}, bench=_bull_bench(thu))
    rep_fri = monitor.run_watch(ds_hol, {"capital": 100_000, "holdings": [pf["holdings"][2]]},
                                get_settings(), today=fri_hol, dry_run=True, use_llm=False, reports_root=rep_dir)
    assert any(a.category == "stop_breach" and a.severity == "critical" for a in rep_fri.alerts)


def test_watch_queued_orders_and_monthly_rebalance_reminders(tmp_path):
    mon = date(2027, 1, 4)  # first weekday of Jan 2027, no full scan yet
    store = Store(f"sqlite:///{tmp_path / 'w3.db'}")
    rep_dir = tmp_path / "reports"
    (rep_dir / "2027-01-02").mkdir(parents=True)
    plan = {
        "rows": [
            {"symbol": "DONE1", "target_qty": 10, "price": 100.0},
            {"symbol": "NEXT1", "target_qty": 5, "price": 200.0},
            {"symbol": "NEXT2", "target_qty": 8, "price": 300.0},
            {"symbol": "NEXT3", "target_qty": 4, "price": 400.0},
        ]
    }
    (rep_dir / "2027-01-02" / "portfolio_plan.json").write_text(json.dumps(plan))
    ds = _FakeDS(store, prices={}, bench=_bull_bench(mon))
    pf = {
        "capital": 100_000,
        "max_trades_per_day": 2,
        "holdings": [{"symbol": "DONE1", "qty": 10, "avg_cost": 100.0, "buy_date": date(2027, 1, 2)}],
    }
    rep = monitor.run_watch(ds, pf, get_settings(), today=mon, dry_run=True, use_llm=False, reports_root=rep_dir)
    by_cat = {a.category: a for a in rep.alerts}
    assert "queued_orders" in by_cat and "+1 queued after" in by_cat["queued_orders"].detail
    assert "monthly_rebalance" in by_cat


def test_watch_auto_llm_only_on_critical_capped_and_graceful_fallback(tmp_path):
    wed = date(2026, 12, 23)
    store = Store(f"sqlite:///{tmp_path / 'w4.db'}")
    rep_dir = tmp_path / "reports"
    (rep_dir / "2026-12-23").mkdir(parents=True)
    for sym in ("C1", "C2", "C3"):
        (rep_dir / "2026-12-23" / f"{sym}.json").write_text(_memo_json(sym, stop=100.0, price=110.0))

    # 3 critical holdings (ASM Stage II) -> capped at max_llm_per_run=2, and 2nd failure gracefully falls back
    ds = _FakeDS(
        store,
        prices={s: _price_df([110.0] * 220, wed) for s in ("C1", "C2", "C3")},
        bench=_bull_bench(wed),
        surveillance={s: {"asm_stage": "Stage II", "flags": ["LTASM Stage II"]} for s in ("C1", "C2", "C3")},
    )
    pf = {
        "capital": 100_000,
        "holdings": [{"symbol": s, "qty": 5, "avg_cost": 110.0, "buy_date": wed} for s in ("C1", "C2", "C3")],
    }
    called: list[str] = []

    def fake_llm(sym, cap, portfolio, wcfg):
        called.append(sym)
        if sym == "C2":
            raise RuntimeError("proxy timeout")
        return f"BUY (score 78/100) · thesis intact for {sym}"

    rep = monitor.run_watch(ds, pf, get_settings(), today=wed, dry_run=True, use_llm=True, llm_runner=fake_llm,
                            reports_root=rep_dir)
    assert called == ["C1", "C2"]  # capped at 2; C3 not invoked
    assert "thesis intact for C1" in rep.llm_notes["C1"]
    assert "auto-LLM unavailable" in rep.llm_notes["C2"]

    # Warning-only runs (stop_near OR ASM Stage I alone) must invoke LLM 0 times
    called.clear()
    ds_warn = _FakeDS(
        store,
        prices={"C1": _price_df([102.0] * 220, wed)},
        bench=_bull_bench(wed),
        surveillance={"C1": {"asm_stage": "Stage I", "flags": ["LTASM Stage I"]}},
    )
    pf_warn = {"capital": 100_000, "holdings": [{"symbol": "C1", "qty": 5, "avg_cost": 100.0, "buy_date": wed}]}
    rep_w = monitor.run_watch(ds_warn, pf_warn, get_settings(), today=wed, dry_run=True, use_llm=True, llm_runner=fake_llm,
                              reports_root=rep_dir)
    by_cat_w = {a.category: a.severity for a in rep_w.alerts}
    assert by_cat_w["stop_near"] == "warning" and by_cat_w["surveillance"] == "warning" and called == []


def test_notifiers_dotenv_and_channel_error_isolation(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text('TELEGRAM_BOT_TOKEN="tok123"\nTELEGRAM_CHAT_ID=999\nWEBEX_SPACE_ID=space_abc\nEXISTING_KEY=from_file\n')
    monkeypatch.setenv("EXISTING_KEY", "already_set")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.delenv("WEBEX_SPACE_ID", raising=False)
    monkeypatch.delenv("WEBEX_BOT_TOKEN", raising=False)
    loaded = notify.load_dotenv(env_file)
    assert loaded["TELEGRAM_BOT_TOKEN"] == "tok123" and loaded["WEBEX_SPACE_ID"] == "space_abc"
    assert "EXISTING_KEY" not in loaded  # never clobbers already-set env

    # Simulate Telegram HTTP 500 failing while Webex CLI succeeds -> isolated results
    class _FailResp:
        status_code = 500
        text = "boom"

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, url, **kw):
            return _FailResp()

    class _OkProc:
        returncode = 0
        stdout = "sent"
        stderr = ""

    monkeypatch.setattr(notify.httpx, "Client", _FakeClient)
    monkeypatch.setattr(notify, "find_webex_cli", lambda explicit=None: "/usr/local/bin/webex")
    sent_cmd: list[list[str]] = []

    def fake_run(cmd, **kw):
        sent_cmd.append(cmd)
        return _OkProc()

    monkeypatch.setattr(notify.subprocess, "run", fake_run)
    rep = monitor.WatchReport(
        as_of=date(2026, 12, 23),
        market_regime="bull",
        india_vix=13.6,
        holdings_checked=5,
        alerts=[monitor.WatchAlert(severity="critical", category="price_shock", symbol="ALPHA",
                                   title="ALPHA dropped -6.0%", detail="test", dedup_key="k1")],
    )
    res = notify.dispatch_notifications(rep, {"channels": {"telegram": True, "webex": True, "macos": False}})
    assert res["telegram"][0] is False and "HTTP 500" in res["telegram"][1]
    assert res["webex"][0] is True and sent_cmd[0][:4] == ["/usr/local/bin/webex", "msg", "send", "space_abc"]
    # Base64 Webex REST room IDs (`Y2lz...`) normalize cleanly to the raw UUID `@webex/cli` requires.
    import base64

    uid = "c77ef070-feca-11f1-a7d8-cb9f5e0b3e0d"
    b64_room = base64.urlsafe_b64encode(f"webex://us/ROOM/{uid}".encode()).decode().rstrip("=")
    assert notify._webex_cli_space_id(b64_room) == uid
    assert notify._webex_cli_space_id(f"https://web.webex.com/spaces/{b64_room}") == uid


def test_launchd_plist_generation(tmp_path):
    pf = tmp_path / "portfolio.yaml"
    pf.write_text("capital: 100000\n")
    ca = tmp_path / "ca.pem"
    ca.write_text("cert")
    data = schedule.build_plist(
        pf, hour=18, minute=30, repo_root=tmp_path, uv_bin="/opt/homebrew/bin/uv",
        webex_bin="/Users/test/.nvm/versions/node/v24/bin/webex", ssl_cert_file=str(ca),
    )
    raw = schedule.render_plist_bytes(data)
    parsed = plistlib.loads(raw)
    assert parsed["Label"] == schedule.LABEL
    assert parsed["ProgramArguments"] == ["/opt/homebrew/bin/uv", "run", "niveshak", "watch", "--portfolio", str(pf.resolve())]
    assert len(parsed["StartCalendarInterval"]) == 5
    assert [x["Weekday"] for x in parsed["StartCalendarInterval"]] == [1, 2, 3, 4, 5]
    assert all(x["Hour"] == 18 and x["Minute"] == 30 for x in parsed["StartCalendarInterval"])
    assert "/Users/test/.nvm/versions/node/v24/bin" in parsed["EnvironmentVariables"]["PATH"]
    assert parsed["EnvironmentVariables"]["SSL_CERT_FILE"] == str(ca)


def test_flush_alerts_job_runs_on_interval_and_delivers_queue_silently_when_empty(tmp_path, monkeypatch):
    target = tmp_path / "flush.plist"
    target.write_bytes(schedule.render_plist_bytes(schedule.build_flush_plist(repo_root=tmp_path)))
    parsed = plistlib.loads(target.read_bytes())
    assert parsed["ProgramArguments"][1:] == ["run", "niveshak", "flush-alerts"]
    assert parsed["RunAtLoad"] is True and "StartCalendarInterval" not in parsed
    monkeypatch.setattr(schedule.shutil, "which", lambda _name: None)
    assert schedule.flush_schedule_status(target)["schedule"] == "Every 15 minutes"

    outbox = tmp_path / "failed_alerts.jsonl"
    monkeypatch.setenv("NIVESHAK_FAILED_ALERTS_PATH", str(outbox))
    sent: list[str] = []
    monkeypatch.setattr(notify, "load_dotenv", lambda: None)
    monkeypatch.setattr(notify, "_send_telegram", lambda msg: (sent.append(msg), (True, "sent"))[1])
    runner = CliRunner()
    assert runner.invoke(app, ["flush-alerts"]).output == ""

    outbox.write_text('{"message": "kernel execute failed", "created_at": "2026-12-30 09:30 IST"}\n')
    result = runner.invoke(app, ["flush-alerts"])
    assert result.exit_code == 0 and "'sent': 1" in result.output
    assert "kernel execute failed" in sent[0] and not outbox.exists()


def test_watch_daily_news_triage_batches_llm_escalates_critical_and_falls_back(tmp_path, monkeypatch):
    wed = date(2026, 12, 23)
    store = Store(f"sqlite:///{tmp_path / 'w_news.db'}")
    rep_dir = tmp_path / "reports"
    (rep_dir / "2026-12-23").mkdir(parents=True)
    (rep_dir / "2026-12-23" / "PHARMA1.json").write_text(_memo_json("PHARMA1", stop=80.0, price=110.0))

    ds = _FakeDS(
        store,
        prices={"PHARMA1": _price_df([110.0] * 219 + [108.0], wed)},  # only -1.8% move (below -5% price_shock!)
        bench=_bull_bench(wed),
        news_items={
            "PHARMA1": [
                NewsItem(title="PHARMA1 gets USFDA Form 483 with 5 observations at Hyderabad plant",
                         source="ET Markets", published=datetime(2026, 12, 23, 17, 30), url="https://et.example/1"),
                NewsItem(title="5 pharma stocks to watch today: PHARMA1 and peers", source="Bing",
                         published=datetime(2026, 12, 23, 10, 0)),
                NewsItem(title="Old USFDA warning letter from last year", source="Bing",
                         published=datetime(2025, 11, 1, 10, 0)),  # stale (>48h) -> must be ignored!
            ]
        },
    )
    pf = {"capital": 100_000, "holdings": [{"symbol": "PHARMA1", "qty": 10, "avg_cost": 100.0, "buy_date": wed}]}

    triage_inputs: list[list[dict]] = []
    deep_called: list[str] = []

    def fake_triager(items, settings):
        triage_inputs.append(items)
        return [
            {"id": items[0]["id"], "severity": "critical", "reason": "USFDA Form 483 regulatory risk at key plant"},
            {"id": "HALLUCINATED_ID", "severity": "critical", "reason": "must be dropped"},
        ]

    def fake_deep(sym, cap, portfolio, wcfg):
        deep_called.append(sym)
        return f"Deep check done for {sym}"

    rep = monitor.run_watch(
        ds, pf, get_settings(), today=wed, dry_run=True, use_llm=True,
        news_triager=fake_triager, llm_runner=fake_deep, reports_root=rep_dir,
    )
    # Only the 2 fresh (<48h) headlines sent in 1 batched call; stale 2025 headline excluded
    assert len(triage_inputs) == 1 and len(triage_inputs[0]) == 2
    news_alerts = [a for a in rep.alerts if a.category == "adverse_news"]
    assert len(news_alerts) == 1 and news_alerts[0].severity == "critical" and "USFDA Form 483" in news_alerts[0].title
    # Critical adverse news automatically escalated to full LLM deep check!
    assert deep_called == ["PHARMA1"] and "PHARMA1" in rep.llm_notes

    # Deterministic fallback when --no-llm: severe USFDA headline still fires without LLM, routine wrap ignored!
    rep_det = monitor.run_watch(ds, pf, get_settings(), today=wed, dry_run=True, use_llm=False, reports_root=rep_dir)
    det_news = [a for a in rep_det.alerts if a.category == "adverse_news"]
    assert len(det_news) == 1 and "USFDA Form 483" in det_news[0].title

    # Setting llm_on_critical=False while news_triage=True MUST still run 1-call LLM news triage (and skip deep check)!
    triage_inputs.clear()
    deep_called.clear()
    s_no_deep = {**get_settings(), "watch": {**get_settings()["watch"], "llm_on_critical": False, "news_triage": True}}
    monkeypatch.setattr(monitor, "_default_news_triager", fake_triager)
    rep_nd = monitor.run_watch(ds, pf, s_no_deep, today=wed, dry_run=True, llm_runner=fake_deep, reports_root=rep_dir)
    assert len(triage_inputs) == 1 and deep_called == [] and any(a.category == "adverse_news" for a in rep_nd.alerts)


def test_watch_scheduled_learning_creates_and_alerts_on_shadow_proposals_and_reject_silences(tmp_path, monkeypatch):
    from niveshak.learning.challengers import ProposalStore
    from niveshak.ledger import Ledger, signals

    fri = date(2026, 12, 25)
    store = Store(f"sqlite:///{tmp_path / 'w_learn.db'}")
    Ledger(store)
    # Seed 10 closed champion vs shadow:judge_veto_v2 trades so shadow passes promotion gates
    with store.engine.begin() as c:
        for i in range(10):
            c.execute(signals.insert().values(
                as_of=date(2026, 1, 1) + timedelta(days=i * 15), symbol=f"S{i}", rating="BUY", rules="momentum_v2",
                score=75, confidence="high", llm=True, price=100, horizon_lo=6, horizon_hi=12, status="closed",
                exit_date=date(2026, 6, 1) + timedelta(days=i * 15), exit_reason="target",
                ret_pct=10.0, excess_pct=2.0 + (i % 3),
            ))
            c.execute(signals.insert().values(
                as_of=date(2026, 1, 1) + timedelta(days=i * 15), symbol=f"S{i}", rating="BUY", rules="shadow:judge_veto_v2",
                score=75, confidence="high", llm=True, price=100, horizon_lo=6, horizon_hi=12, status="closed",
                exit_date=date(2026, 6, 1) + timedelta(days=i * 15), exit_reason="target",
                ret_pct=18.0, excess_pct=8.0 + (i % 3),
            ))

    s_over = {
        **get_settings(),
        "learning": {**get_settings()["learning"], "min_closed_for_promotion": 10},
        "watch": {**get_settings()["watch"], "learning_cadence": "weekly"},
    }
    ds = _FakeDS(store, prices={}, bench=_bull_bench(fri))
    monkeypatch.setattr(notify, "dispatch_notifications", lambda rep, cfg: {"telegram": (True, "ok"), "webex": (True, "ok")})

    rep1 = monitor.run_watch(ds, {"capital": 100_000, "holdings": []}, s_over, today=fri, use_llm=False, reports_root=tmp_path)
    prop_alerts = [a for a in rep1.alerts if a.category == "learning_proposal"]
    assert len(prop_alerts) == 1 and "judge_veto_v2" in prop_alerts[0].title and "niveshak promote" in prop_alerts[0].detail

    # Proposal saved in ProposalStore; rejecting it stops future reminders AND prevents immediate re-creation on next run!
    pstore = ProposalStore(store)
    pending = pstore.list("pending")
    assert len(pending) == 1
    pstore.reject(pending[0]["id"])
    assert pstore.list("pending") == []
    assert monitor.WatchStore(store).get_state("last_learning_date") == fri.isoformat()
    rep_next = monitor.run_watch(
        ds, {"capital": 100_000, "holdings": []}, s_over, today=fri + timedelta(days=7), use_llm=False, reports_root=tmp_path
    )
    assert not any(a.category == "learning_proposal" for a in rep_next.alerts)
    assert pstore.list("pending") == []


def test_scan_digest_and_scan_schedule_plist(tmp_path):
    from niveshak.analytics.crowding import MomentumCrowdingReport
    from niveshak.models import Facts, Gate

    def _m(sym, ind, rating, mom, pct, px=100.0, flagged=False):
        return InvestmentMemo(
            symbol=sym, name=sym, industry=ind, as_of=date(2026, 12, 24), price=px, rating=rating,
            composite_score=80.0, score_components={"fundamental": 80, "technical": 80, "macro_news": 80},
            confidence="high", thesis=["t"], bull_case=["b"], bear_case=["r"],
            entry_zone=(px * 0.95, px) if rating == Rating.BUY else None, target_zone=(px * 1.2, px * 1.3),
            invalidation_price=px * 0.85, invalidation_rule="stop", reward_risk=2.0, horizon_months=(6, 12),
            position=None,
            gates=[Gate(name="Leverage", passed=not flagged, detail="x", effect="flag")] if flagged else [],
            facts={
                "technical": Facts(dimension="technical", score=80, metrics={
                    "momentum_12_1_pct": mom, "momentum_pct_rank": pct,
                }),
                "macro_news": Facts(dimension="macro_news", score=70, metrics={
                    "market_regime": "bull (Nifty 500 above rising 200-DMA)", "india_vix": 13.5,
                }),
            },
        )

    rows = [
        (_m("NEWUP", "Healthcare", Rating.BUY, 62.0, 91.0, 500.0), "WATCHLIST"),   # brand-new upgrade!
        (_m("HELD_OK", "Capital Goods", Rating.BUY, 50.0, 82.0, 1000.0), "BUY"),   # already held -> excluded from unheld
        (_m("HELD_DROP", "IT", Rating.WATCHLIST, 12.0, 45.0, 800.0), "BUY"),       # held stock downgraded!
        (_m("TOP1", "Financial Services", Rating.BUY, 85.0, 98.0, 300.0, flagged=True), "BUY"),
        (_m("TOP2", "Auto", Rating.BUY, 55.0, 88.0, 400.0), "BUY"),
    ]
    cr = MomentumCrowdingReport(as_of=date(2026, 12, 24), universe_size=500, top_bucket_size=40,
                                crowding_score=40.5, level="MODERATE")
    digest = notify.format_scan_digest(
        "nifty500", rows, held_symbols={"HELD_OK", "HELD_DROP"}, watchlist_symbols={"TOP1"},
        crowding=cr, top_n=2, total_universe_size=500,
    )
    assert digest is not None
    assert "5 finalists from 500 stocks" in digest
    assert "New BUY Upgrades (1)" in digest and "`NEWUP`" in digest
    assert "Your Holdings Dropped Out of BUY" in digest and "`HELD_DROP`" in digest
    assert "Top Unheld BUY Opportunities (top 2)" in digest and "`TOP1`** ⭐ *(watchlist)*" in digest and "`TOP2`" in digest
    assert "`HELD_OK`" not in digest  # held & unchanged -> not spammed as a new opportunity
    assert "MODERATE (40.5/100)" in digest

    # Quiet when no BUYs and no held downgrades
    assert notify.format_scan_digest("nifty500", [(_m("IDLE", "IT", Rating.WATCHLIST, 5.0, 40.0), "WATCHLIST")]) is None

    # Portfolio-aware digest splits into Option 1 (Buy directly) and Option 2 (Swap ideas) when fully deployed!
    pf_full = {
        "capital": 100_000,
        "holdings": [
            {"symbol": "HELD_OK", "qty": 100, "avg_cost": 900.0, "buy_date": date(2026, 6, 1), "sector": "Capital Goods"},
        ],
        "watchlist": ["TOP1"],
    }
    pcfg_full = {
        **get_settings()["portfolio"],
        "max_positions": 1, "max_position_pct": 100.0, "max_sector_pct": 100.0,
        "ranking_metric": "momentum_12_1", "swap_min_rank_gap": 10.0, "swap_min_pct_gap": 10.0,
    }
    digest_pf = notify.format_scan_digest(
        "nifty500", rows, crowding=cr, portfolio=pf_full, portfolio_cfg=pcfg_full,
        tax_cfg=get_settings()["tax"], total_universe_size=500,
    )
    assert digest_pf is not None
    assert "Option 1 — Buy Directly:" in digest_pf and "deployment/position limit" in digest_pf
    assert "Option 2 — Swap Ideas" in digest_pf and "SELL `HELD_OK`" in digest_pf and "BUY `TOP1`" in digest_pf

    # Weekly & monthly scan launchd plists (nifty500 default)
    pf = tmp_path / "portfolio.yaml"
    pf.write_text("capital: 100000\n")
    w_plist = plistlib.loads(schedule.render_plist_bytes(schedule.build_scan_plist(
        pf, universe="nifty500", cadence="weekly", weekday=5, hour=19, minute=0, repo_root=tmp_path,
        uv_bin="/opt/homebrew/bin/uv", webex_bin="/Users/test/.nvm/versions/node/v24/bin/webex",
    )))
    assert w_plist["Label"] == schedule.SCAN_LABEL
    assert w_plist["StartCalendarInterval"] == {"Weekday": 5, "Hour": 19, "Minute": 0}
    assert "nifty500" in w_plist["ProgramArguments"]
    assert "--notify" in w_plist["ProgramArguments"] and str(pf.resolve()) in w_plist["ProgramArguments"]

    m_plist = plistlib.loads(schedule.render_plist_bytes(schedule.build_scan_plist(
        pf, universe="nifty200", cadence="monthly", day=1, hour=19, minute=0, repo_root=tmp_path,
        uv_bin="/opt/homebrew/bin/uv",
    )))
    assert m_plist["StartCalendarInterval"] == {"Day": 1, "Hour": 19, "Minute": 0}

    # Regression: downgraded holding with invalidation_price=None must format cleanly without TypeError
    m_nostop = _m("NOSTOP", "IT", Rating.WATCHLIST, 10.0, 40.0, 500.0).model_copy(update={"invalidation_price": None})
    d_ns = notify.format_scan_digest("nifty500", [(m_nostop, "BUY")], held_symbols={"NOSTOP"})
    assert d_ns is not None and "`NOSTOP`" in d_ns and "stop Rs" not in d_ns


def test_watch_resolves_name_without_memo_fails_closed_on_corp_actions_error_and_quotes_critical_incident(tmp_path):
    from types import SimpleNamespace

    tue = date(2026, 12, 15)
    store = Store(f"sqlite:///{tmp_path / 'w_fixes.db'}")
    bench = _bull_bench(tue)

    # 1. Holding with NO local memo resolves company name via ds.resolve() so company-name headlines are kept;
    #    distinct generic Reg-30 PDFs with identical title+timestamp do not collide in incident_judged;
    #    and critical escalation quotes the escalating item's title & URL.
    day_ts = datetime(2026, 12, 15, 10, 0)
    reg30 = "General Updates: Bank of Maharashtra has informed the Exchange about Disclosure under Regulation 30"
    pdf_a = NewsItem(title=reg30, url="https://nsearchives.nseindia.com/corporate/MB_Cyber_incident.pdf",
                     published=day_ts, source="NSE", kind="announcement")
    pdf_b = NewsItem(title=reg30, url="https://nsearchives.nseindia.com/corporate/MB_Data_breach_update.pdf",
                     published=day_ts, source="NSE", kind="announcement")
    crit_news = NewsItem(
        title="Bank of Maharashtra hit by ransomware attack; customer data leaked",
        url="https://news.example/mahabank-leak",
        published=datetime(2026, 12, 15, 12, 0),
        source="Mint",
    )

    class _ResolvingDS(_FakeDS):
        def resolve(self, sym: str):
            return SimpleNamespace(symbol=sym, name="Bank of Maharashtra")

        def corporate_actions(self, symbol: str, refresh: bool = False):
            # Simulate failed NSE corporate_actions fetch for SPLITFAIL
            if symbol == "SPLITFAIL":
                return DataEnvelope(dataset="corp_actions", data=None, warnings=["NSE 403"])
            return super().corporate_actions(symbol, refresh=refresh)

    # 2. Failed corporate_actions on an ex-split date (Yahoo adjusted 200->202 vs raw NSE prev_close 1000)
    #    must fail closed as stale_data, NEVER firing a false -80% critical price_shock!
    split_df = _price_df([200.0] * 219 + [202.0], tue)
    # 3. Multi-day (>4 calendar days) Yahoo gap with a split strictly in the middle must NOT bridge raw NSE prev_close.
    gap_full = _price_df([100.0] * 220, tue)
    mid_gap_df = gap_full.drop(gap_full.index[-6:-1])  # drops 5 business days (Dec 8..14); split on Dec 10!
    bhav = pd.DataFrame(
        [
            {"date": tue, "open": 200.0, "high": 203.0, "low": 199.0, "close": 202.0, "prev_close": 1000.0, "volume": 1.0},
            {"date": tue, "open": 50.0, "high": 51.0, "low": 49.0, "close": 50.0, "prev_close": 100.0, "volume": 1.0},
            {"date": tue, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "prev_close": 100.0, "volume": 1.0},
        ],
        index=["SPLITFAIL", "MIDGAP", "MAHABANK"],
    )
    ds = _ResolvingDS(
        store,
        prices={"MAHABANK": _price_df([100.0] * 220, tue), "SPLITFAIL": split_df, "MIDGAP": mid_gap_df},
        bench=bench,
        bhav=bhav,
        announcements={"MAHABANK": [pdf_a, pdf_b]},
        news_items={"MAHABANK": [crit_news]},
        actions={"MIDGAP": [{"subject": "Stock Split 2:1", "ex_date": "10-Dec-2026"}]},
    )
    pf = {
        "holdings": [
            {"symbol": s, "qty": 10, "avg_cost": 100.0, "buy_date": date(2026, 11, 2)}
            for s in ("MAHABANK", "SPLITFAIL", "MIDGAP")
        ]
    }
    seen_items: list[dict] = []

    def triager(items, settings):
        seen_items.extend(items)
        return [
            {"id": it["id"], "severity": "critical", "reason": "Customer data leaked"}
            for it in items
            if "customer data leaked" in it["title"].lower()
        ]

    rep = monitor.run_watch(
        ds, pf, get_settings(), today=tue, dry_run=True, use_llm=True,
        news_triager=triager, llm_runner=lambda *a: "deep", reports_root=tmp_path / "empty_reports",
    )
    # Both distinct PDFs AND the resolved-name news headline were sent to triage (no ihash collision, no drop!)
    inc_sent = [it for it in seen_items if it.get("incident") and it["symbol"] == "MAHABANK"]
    assert len(inc_sent) == 3
    inc_alert = next(a for a in rep.alerts if a.category == "security_incident" and a.symbol == "MAHABANK")
    assert inc_alert.severity == "critical"
    assert "customer data leaked" in inc_alert.detail.lower()
    assert "https://news.example/mahabank-leak" in inc_alert.detail
    # Neither SPLITFAIL nor MIDGAP fired a false price_shock; both reported stale_data!
    assert not any(a.category == "price_shock" for a in rep.alerts)
    assert {"SPLITFAIL", "MIDGAP"} <= set(rep.stale_symbols)



def test_prefilter_by_momentum_portfolio_symbols_and_monthly_scan_recognition(tmp_path):
    from niveshak.agents.graph import portfolio_symbols
    from niveshak.analytics.crowding import MomentumCrowdingReport, save_crowding
    from niveshak.data.service import prefilter_by_momentum

    held, watch = portfolio_symbols({
        "holdings": [{"symbol": "aparinds.NS", "qty": 1}, {"symbol": "SOLD", "qty": 0}],
        "watchlist": ["sailife", {"symbol": "APARINDS"}, {"symbol": "NEWIPO.BO"}, "sailife"],
    })
    assert held == ["APARINDS"] and watch == ["SAILIFE", "NEWIPO"]

    # Reference universe: 10 stocks evenly spaced 10..100 -> 75th percentile threshold keeps values > 80 (8/10 = 80%)
    ref = pd.Series({f"R{i}": float(i * 10) for i in range(1, 11)})
    cand = pd.Series({"HOT1": 120.0, "HOT2": 85.0, "MID": 75.0, "COLD": 15.0, "HELD_COLD": -5.0})
    finalists, dropped = prefilter_by_momentum(
        ["COLD", "MID", "HOT2", "HOT1", "YOUNG_IPO", "HELD_COLD"],
        cand, ref, cutoff_pct=75.0, must_include=["HELD_COLD", "OFF_INDEX_WATCH"],
    )
    # Must include held + off-index watchlist FIRST, then HOT1 (120) before HOT2 (85); COLD/MID/YOUNG_IPO dropped!
    assert finalists == ["HELD_COLD", "OFF_INDEX_WATCH", "HOT1", "HOT2"]
    assert dropped == 3

    # Pre-filtered nifty500 scan (say 12 memos + crowding.json with universe_size=500) satisfies monthly scan check,
    # whereas a small nifty50 scan (universe_size=50) does not!
    today = date(2026, 12, 24)
    small_dir = tmp_path / "2026-12-02"
    small_dir.mkdir()
    for i in range(12):
        (small_dir / f"S{i}.json").write_text("{}")
    save_crowding(small_dir, MomentumCrowdingReport(as_of=date(2026, 12, 2), universe_size=50, top_bucket_size=10))
    assert monitor._has_full_scan_this_month(tmp_path, today, min_memos=100) is False

    n500_dir = tmp_path / "2026-12-05"
    n500_dir.mkdir()
    for i in range(12):
        (n500_dir / f"N{i}.json").write_text("{}")
    save_crowding(n500_dir, MomentumCrowdingReport(as_of=date(2026, 12, 5), universe_size=500, top_bucket_size=40))
    assert monitor._has_full_scan_this_month(tmp_path, today, min_memos=100) is True


def test_notify_failure_redacts_secrets_forces_telegram_and_watch_alerts_on_llm_or_crash(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from niveshak.cli import app as cli_app

    # 1. notify_failure redacts secret values/headers and forces Telegram enabled even when watch_cfg is None.
    monkeypatch.setenv("MEGABULL_API_KEY", "mb_secret_987654321")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:ABCDEF_SECRET_TOKEN")
    sent: list[tuple[str, str, dict]] = []

    def fake_dispatch(title, msg, cfg):
        sent.append((title, msg, cfg))
        return {"telegram": (True, "sent")}

    monkeypatch.setattr(notify, "dispatch_markdown", fake_dispatch)
    res = notify.notify_failure(
        "swarm decide",
        "401 failed with key mb_secret_987654321 and Bearer eyJhbGciOi",
        detail="url https://api.telegram.org/bot123456:ABCDEF_SECRET_TOKEN/sendMessage api-key: supersecret999",
        watch_cfg={"channels": {"telegram": False, "webex": False}},
    )
    assert res["telegram"] == (True, "sent")
    assert len(sent) == 1
    assert sent[0][2]["channels"]["telegram"] is True
    assert "mb_secret_987654321" not in sent[0][1]
    assert "ABCDEF_SECRET_TOKEN" not in sent[0][1]
    assert "eyJhbGciOi" not in sent[0][1]
    assert "supersecret999" not in sent[0][1]
    assert "<redacted>" in sent[0][1]

    # 2. Watch LLM news triage failure raises a deduplicated `llm_error` WatchAlert AND keeps keyword fallback working!
    wed = date(2026, 12, 23)
    store = Store(f"sqlite:///{tmp_path / 'w_llm_err.db'}")
    ds = _FakeDS(
        store,
        prices={"PHARMA1": _price_df([110.0] * 220, wed)},
        bench=_bull_bench(wed),
        news_items={
            "PHARMA1": [
                NewsItem(title="PHARMA1 gets USFDA warning letter", source="ET", published=datetime(2026, 12, 23, 17, 0)),
            ]
        },
    )
    pf = {"capital": 100_000, "holdings": [{"symbol": "PHARMA1", "qty": 10, "avg_cost": 100.0, "buy_date": wed}]}

    def broken_triager(_items, _settings):
        raise RuntimeError("401 Invalid Copilot LLM token")

    rep = monitor.run_watch(
        ds, pf, get_settings(), today=wed, dry_run=True, use_llm=True,
        news_triager=broken_triager, reports_root=tmp_path,
    )
    llm_errs = [a for a in rep.alerts if a.category == "llm_error"]
    assert len(llm_errs) == 1 and "401 Invalid Copilot LLM token" in llm_errs[0].detail
    assert any(a.category == "adverse_news" for a in rep.alerts)  # keyword fallback still fired!

    # 3. Uncaught crash in `niveshak watch` CLI triggers notify_failure on Telegram.
    crash_alerts: list[tuple[str, str]] = []
    monkeypatch.setattr(notify, "notify_failure", lambda src, err, **_kw: crash_alerts.append((src, err)) or {})
    monkeypatch.setattr(monitor, "run_watch", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("sqlite disk I/O")))
    monkeypatch.setattr("niveshak.data.service.get_service", lambda: ds)
    runner = CliRunner()
    cli_res = runner.invoke(cli_app, ["watch"])
    assert cli_res.exit_code != 0
    assert any(src == "niveshak watch" and "sqlite disk I/O" in err for src, err in crash_alerts)


def test_telegram_per_chunk_retry_429_5xx_base64_redact_and_scan_digest_capital(monkeypatch):
    # 1. Base64 chars `/`, `+`, `=` in api-key / Bearer are fully redacted
    red = notify._redact_secrets("Authorization: Bearer abc+def/ghi== api-key: xy+12/34=")
    assert "abc+def/ghi==" not in red and "xy+12/34=" not in red

    # 2. Per-chunk retry: failure on chunk 2 retries ONLY chunk 2 (never duplicates chunk 1) + retries HTTP 429/503!
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:tok")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "456")
    sent_texts: list[str] = []
    call_idx = {"n": 0}

    class _Resp:
        def __init__(self, code, text="ok", headers=None):
            self.status_code = code
            self.text = text
            self.headers = headers or {}

    class _ChunkClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, _url, json=None, **_kw):
            call_idx["n"] += 1
            sent_texts.append(json["text"])
            if call_idx["n"] == 2:
                return _Resp(429, "rate limited", {"Retry-After": "0"})
            return _Resp(200)

    monkeypatch.setattr(notify.httpx, "Client", _ChunkClient)
    two_chunk_msg = ("A" * 3500) + "\n" + ("B" * 3500)
    ok, status = notify._send_telegram(two_chunk_msg, retries=2, retry_delay_s=0.0)
    assert ok is True and status == "sent"
    # Chunk 1 sent ONCE, chunk 2 attempted twice (429 -> 200) -> 3 total posts, chunk 1 never duplicated!
    assert len(sent_texts) == 3
    assert sent_texts[0].startswith("AAAA") and sent_texts[1].startswith("BBBB") and sent_texts[2].startswith("BBBB")


def test_offline_failure_alert_spools_redacted_mac_fallback_and_flushes_when_online(tmp_path, monkeypatch, caplog):
    import logging

    outbox = tmp_path / "failed_alerts.jsonl"
    monkeypatch.setenv("NIVESHAK_FAILED_ALERTS_PATH", str(outbox))
    monkeypatch.setenv("MEGABULL_API_KEY", "mb_offline_secret_xyz")
    tg_online = {"ok": False}
    tg_sent: list[str] = []
    macos_calls: list[tuple[str, str]] = []

    def fake_tg(msg, **_kw):
        if not tg_online["ok"]:
            return False, "ConnectError: [Errno 8] nodename nor servname provided"
        tg_sent.append(msg)
        return True, "sent"

    monkeypatch.setattr(notify, "_send_telegram", fake_tg)
    monkeypatch.setattr(notify, "_send_macos", lambda title, body: macos_calls.append((title, body)) or (True, "sent (macos)"))

    # 1. Offline failure -> spools redacted alert, triggers macOS banner fallback, and logs at ERROR level.
    with caplog.at_level(logging.ERROR, logger="niveshak.watch.notify"):
        res1 = notify.notify_failure(
            "swarm execute",
            "DNS failed with key mb_offline_secret_xyz",
            watch_cfg={"channels": {"telegram": True, "webex": False}},
        )
    assert res1["telegram"][0] is False
    assert res1["outbox"][0] is True
    assert res1["macos_fallback"] == (True, "sent (macos)")
    assert len(macos_calls) == 1 and "mb_offline_secret_xyz" not in macos_calls[0][1]
    assert outbox.exists()
    raw_outbox = outbox.read_text(encoding="utf-8")
    assert "mb_offline_secret_xyz" not in raw_outbox and "DNS failed" in raw_outbox
    assert any("TELEGRAM_FAILURE_ALERT_UNDELIVERED" in r.message for r in caplog.records)

    # 2. Flushing while still offline stops on first error and leaves outbox intact.
    st_still_off = notify.flush_failed_alerts()
    assert st_still_off == {"sent": 0, "remaining": 1}
    assert outbox.exists()

    # 3. Unconfigured Telegram ("skipped (...)") must NOT spool a dead entry.
    monkeypatch.setattr(notify, "_send_telegram", lambda _m, **_kw: (False, "skipped (set TELEGRAM_BOT_TOKEN)"))
    res_skip = notify.notify_failure("swarm execute", "unconfigured test", watch_cfg={"channels": {"webex": False}})
    assert "outbox" not in res_skip
    assert len(outbox.read_text(encoding="utf-8").splitlines()) == 1

    # 4. Once back online, flush_failed_alerts delivers the delayed alert and deletes the outbox file.
    monkeypatch.setattr(notify, "_send_telegram", fake_tg)
    tg_online["ok"] = True
    st_on = notify.flush_failed_alerts()
    assert st_on == {"sent": 1, "remaining": 0}
    assert not outbox.exists()
    assert len(tg_sent) == 1 and "Delayed message" in tg_sent[0] and "DNS failed" in tg_sent[0]


def _cats(rep, *wanted):
    return [(a.category, a.severity) for a in rep.alerts if a.category in wanted]


def test_watch_incident_alerts_once_per_window_escalates_and_judges_each_item_once(tmp_path, monkeypatch):
    thu = date(2026, 12, 24)
    store = Store(f"sqlite:///{tmp_path / 'i.db'}")
    wstore = monitor.WatchStore(store)
    monkeypatch.setattr(notify, "dispatch_notifications", lambda rep, cfg: {"telegram": (True, "ok")})
    title = "General Updates: Sample has informed the Exchange about Disclosure under Regulation 30"
    filing = NewsItem(title=title, published=datetime(2026, 12, 19, 14, 0), kind="announcement",
                      url="https://nse.example/SAMPLE_Cyber_breach_incident.pdf")
    others = [f"CO{i}" for i in range(6)]  # 6 x 8 = 48 headlines, above the 40-item triage cap
    news = {sym: [NewsItem(title=f"{sym} update {n}", published=datetime(2026, 12, 24, 9, n)) for n in range(8)]
            for sym in others}
    ds = _FakeDS(
        store,
        prices={s: _price_df([100.0] * 220, thu) for s in ["SAMPLE", *others]},
        bench=_bull_bench(thu),
        announcements={"SAMPLE": [filing]},
        news_items=news,
    )
    pf = {"holdings": [{"symbol": s, "qty": 1, "avg_cost": 100.0, "buy_date": date(2026, 12, 23)}
                       for s in [*others, "SAMPLE"]]}
    calls: list[list[dict]] = []
    verdict = {"severity": None, "fail": True}

    def triager(items, settings):
        calls.append(items)
        if verdict["fail"]:
            raise RuntimeError("LLM down")
        return [{"id": i["id"], "severity": verdict["severity"], "reason": "r"}
                for i in items if i.get("incident") and verdict["severity"]]

    def run(today, **kw):
        kw.setdefault("use_llm", True)
        return monitor.run_watch(ds, pf, get_settings(), today=today, news_triager=triager,
                                 llm_runner=lambda *a: "deep", reports_root=tmp_path / "r", **kw)

    def sent_incidents():
        return [i for i in calls[-1] if i.get("incident")]

    # AI failure: still a warning (not the 3-day filing rule), sent first, and not marked as judged.
    first = run(thu)
    assert _cats(first, "security_incident", "nse_filing") == [("security_incident", "warning")]
    assert len(calls[-1]) == 40 and calls[-1][0]["incident"]
    assert wstore.get_state("incident_judged") is None
    # Dry run does not mark it either; a real AI success does, so it is not sent again.
    verdict["fail"] = False
    run(thu, dry_run=True)
    assert wstore.get_state("incident_judged") is None
    assert _cats(run(thu), "security_incident") == [] and len(sent_incidents()) == 1
    run(thu)
    assert sent_incidents() == []

    # A new report rated critical escalates once; a later penalty filing still alerts on its own.
    verdict["severity"] = "critical"
    later = NewsItem(title="SAMPLE says cyber attack leaked customer data", published=datetime(2026, 12, 24, 10, 0))
    ds._news["SAMPLE"] = [later]
    assert _cats(run(thu), "security_incident", "adverse_news") == [("security_incident", "critical")]
    escalated = next(a for a in wstore.recent_alerts() if a["severity"] == "critical")
    assert "leaked customer data" in escalated["detail"]  # quotes the report rated critical, not the old filing
    penalty = NewsItem(title="RBI imposed penalty order after cyber incident", published=datetime(2026, 12, 24, 11, 0),
                       kind="announcement")
    ds._anns["SAMPLE"] = [filing, penalty]
    after = run(thu)
    assert _cats(after, "security_incident", "nse_filing", "adverse_news") == [("nse_filing", "critical")]
    # Silent across the month boundary.
    assert _cats(run(date(2027, 1, 4), use_llm=False), "security_incident") == []

    off = {**get_settings(), "incidents": {"enabled": False}}
    rep_off = monitor.run_watch(ds, pf, off, today=thu, force=True, dry_run=True, use_llm=False,
                                reports_root=tmp_path / "r")
    assert _cats(rep_off, "security_incident") == []

    # A holding with no memo still matches headlines that use the company's name rather than the ticker.
    ds.resolve = lambda sym: Instrument(symbol=sym, name="Newly Bought Bank Ltd.")
    ds._prices["NBB"] = _price_df([100.0] * 220, thu)
    ds._news["NBB"] = [NewsItem(title="Newly Bought Bank hit by cyber attack", published=datetime(2026, 12, 24, 9, 0))]
    new_pf = {"holdings": [{"symbol": "NBB", "qty": 1, "avg_cost": 100.0, "buy_date": thu}]}
    looked_up: list[str] = []
    ds.news = lambda name, symbol, **kw: looked_up.append(name) or _FakeDS.news(ds, name, symbol)
    rep_new = monitor.run_watch(ds, new_pf, get_settings(), today=thu, dry_run=True, use_llm=False,
                                reports_root=tmp_path / "r")
    assert looked_up == ["Newly Bought Bank Ltd."] and _cats(rep_new, "security_incident")


def test_watch_slow_fall_alerts_once_per_fall_and_rearms_only_after_recovery(tmp_path, monkeypatch):
    store = Store(f"sqlite:///{tmp_path / 's.db'}")
    monkeypatch.setattr(notify, "dispatch_notifications", lambda rep, cfg: {"telegram": (True, "ok")})
    days = iter(pd.bdate_range("2026-12-01", periods=12).date)

    def run(last, *, sym="SLOW", today=None, dry_run=False, closes=None):
        today = today or next(days)
        closes = closes or [100.0] * 210 + [95.0] * 9 + [last]
        ds = _FakeDS(store, prices={sym: _price_df(closes, today)}, bench=_bull_bench(today))
        pf = {"holdings": [{"symbol": sym, "qty": 1, "avg_cost": 100.0, "buy_date": date(2026, 11, 2)}]}
        rep = monitor.run_watch(ds, pf, get_settings(), today=today, dry_run=dry_run, use_llm=False,
                                reports_root=tmp_path / "r")
        return len(_cats(rep, "slow_fall"))

    assert run(86.0) == 0                       # -14%
    assert run(84.0, dry_run=True) == 1         # preview leaves no state behind
    assert run(84.0) == 1
    assert [run(86.0), run(83.0)] == [0, 0]     # chatter around the threshold
    assert run(91.0) == 0                       # recovered above -10%: re-armed
    assert run(84.0) == 1
    assert run(100.0, sym="OTHER") == 0         # SLOW sold: its state is cleared
    assert run(84.0) == 1
    assert run(0, closes=[100.0] * 215 + [40.0] * 5) == 0  # unadjusted split, not a fall


def test_watch_fills_missing_bars_from_nse_and_flags_stale_prices(tmp_path):
    tue = date(2026, 12, 15)
    store = Store(f"sqlite:///{tmp_path / 'p.db'}")
    bench = _bull_bench(tue)
    full = _price_df([100.0] * 218 + [100.0, 94.0], tue)  # ..., Fri 11, Mon 14, Tue 15
    gap = full.drop(full.index[-2])                       # Mon 14 missing

    def nse(day, close, prev_close):
        return pd.DataFrame([{"date": day, "open": close, "high": close, "low": close, "close": close,
                              "prev_close": prev_close, "volume": 1.0}], index=["GAP"])

    def run(df, today=tue, **kw):
        ds = _FakeDS(store, prices={"GAP": df}, bench=kw.pop("bench", bench), **kw)
        pf = {"holdings": [{"symbol": "GAP", "qty": 1, "avg_cost": 100.0, "buy_date": date(2026, 11, 2)}]}
        rep = monitor.run_watch(ds, pf, get_settings(), today=today, dry_run=True, use_llm=False,
                                reports_root=tmp_path / "r")
        return {a.category for a in rep.alerts} & {"price_shock", "stale_data"}

    mon = date(2026, 12, 14)
    assert run(full) == {"price_shock"}
    # Today's bar missing: taken from NSE, unless the previous close disagrees (ex-date).
    assert run(full.iloc[:-1], bhav=nse(tue, 94.0, 100.0)) == {"price_shock"}
    assert run(full.iloc[:-1], bhav=nse(tue, 94.0, 97.0)) == {"stale_data"}
    # Yesterday's bar missing: compare with NSE's previous close, not two days back.
    assert run(gap, bhav=nse(tue, 94.0, 97.0)) == set()
    assert run(gap, bhav=nse(mon, 97.0, 100.0)) == set()
    assert run(gap, bhav=nse(tue, 94.0, 100.0)) == {"price_shock"}
    assert run(gap) == {"stale_data"}  # no NSE file: report the gap instead of silently skipping the check
    # A split in the middle of a long gap is found too.
    wide = full.drop(full.index[-6:-1])
    mid = {"GAP": [{"subject": "Bonus 4:1", "ex_date": "10-Dec-2026"}]}
    assert run(wide, bhav=nse(tue, 94.0, 100.0), actions=mid) == {"stale_data"}
    # A failed corporate-actions fetch cannot rule out a split; NSE answering "none" can.
    failed = {"GAP": "nse_corp_actions: failed (HttpError: 403)"}
    none = {"GAP": "nse_corp_actions: no data (empty result)"}
    halved = _price_df([50.0] * 219 + [47.0], tue)  # Yahoo adjusted for a 2:1 split, NSE's raw close did not
    assert run(halved, bhav=nse(tue, 47.0, 100.0), actions=failed) == {"stale_data"}
    assert run(gap, bhav=nse(tue, 94.0, 100.0), actions=failed) == {"stale_data"}
    assert run(gap, bhav=nse(tue, 94.0, 100.0), actions=none) == {"price_shock"}
    # No gap, but NSE's raw close differs on an ex-dividend date: keep Yahoo's adjusted previous close.
    dividend = {"GAP": [{"subject": "Dividend - Rs 8", "ex_date": "15-Dec-2026"}]}
    assert run(_price_df([100.0] * 219 + [92.0, 90.0], tue), bhav=nse(tue, 90.0, 100.0), actions=dividend) == set()
    split = {"GAP": [{"subject": "Stock Split", "ex_date": "14-Dec-2026"}]}
    assert run(gap, bhav=nse(tue, 94.0, 100.0), actions=split) == {"stale_data"}

    # Offline cache warns on a trading day, stays quiet on a listed holiday; an unlisted holiday is not stale.
    assert "stale_data" in run(full, stale=True)
    xmas = date(2026, 12, 25)
    assert "stale_data" not in run(_price_df([100.0] * 220, date(2026, 12, 24)), today=xmas, stale=True,
                                   bench=_bull_bench(date(2026, 12, 24)))
    assert "stale_data" not in run(full, today=date(2026, 12, 16))






