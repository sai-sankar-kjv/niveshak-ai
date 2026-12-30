"""Explorer daily cycle orchestration: evening (21:00), pre-market (08:30), and execution/intraday (09:33/11:03/14:03).

Hard invariants:
  - SimBroker ONLY (never imports MegaBullBroker).
  - Isolated to `data/sandbox/explorer.db` (never opens `data/niveshak.db` or `portfolio.yaml`).
  - Uses unmodified `RiskGuard` and `Trader` with `9999` slot/buy limits in `config.yaml`.
  - Pre-validates Yahoo 1m quotes (5-completed-bar volume) & lower-circuit locks BEFORE `Trader.execute_book` so
    withheld sells stay `PLANNED` (never `UNKNOWN`/frozen).
  - Two-stage `closing -> retired` shutdown flow ensures zero stranded shares and safe launchd unload (self last).
"""

from __future__ import annotations

import logging
import math
import traceback
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from niveshak.agents.graph import Pipeline
from niveshak.agents.llm import LLMBudgetExceeded, ensure_ssl_cert_file, track_llm_usage
from niveshak.analytics import risk as risk_mod
from niveshak.analytics import technicals
from niveshak.broker import SimBroker
from niveshak.config import ROOT, get_settings
from niveshak.data.cache import safe_cache_key
from niveshak.data.providers import events as ev_mod
from niveshak.data.providers import nse as nse_mod
from niveshak.data.providers import yahoo as yahoo_mod
from niveshak.data.service import DataService, prefilter_by_momentum
from niveshak.kernel.cycle import (
    _rebalance_period_key,
    isolate_kernel_settings,
    next_trading_day,
    parse_holidays,
    run_universe_scan,
)
from niveshak.kernel.risk import OrderProposal, RiskGuard
from niveshak.kernel.scorecard import compute_book_nav
from niveshak.kernel.strategy import RulesMomentumStrategy, StrategyContext
from niveshak.kernel.trader import Trader
from niveshak.models import InvestmentMemo, Rating
from niveshak.research.timeline import check_data_freshness
from niveshak.watch.notify import dispatch_markdown, flush_failed_alerts, load_dotenv, notify_failure
from sandbox.explorer.agent import _conviction_to_weight_pct, decide_candidate, review_holding_thesis, weight_to_qty
from sandbox.explorer.chart import ChartPlan, EntryType, analyze_chart, build_chart_plan, is_chart_entry_triggered
from sandbox.explorer.lessons import sync_closed_trade_lessons
from sandbox.explorer.pricing import (
    LiveQuote,
    defer_unexecutable_sells,
    fetch_serial_1m_quotes,
    restore_deferred_sells,
)
from sandbox.explorer.schedule import (
    EVENING_LABEL,
    EXECUTE_LABEL,
    uninstall_explorer_schedules,
)
from sandbox.explorer.sectors import (
    compute_market_mood,
    discover_candidates,
    filter_tradable_universe,
    rank_sectors,
    update_universe_eod_prices,
)
from sandbox.explorer.shutdown import begin_closing, evaluate_shutdown, finalize_if_flat
from sandbox.explorer.stops import evaluate_explorer_stops
from sandbox.explorer.store import (
    ExplorerStore,
    explorer_lock,
    load_explorer_config,
    wait_for_phase1_locks,
)

log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")
NIFTY_TOTAL_MARKET_BENCH = "^CRSLDX"  # Nifty 500 primary proxy; Nifty Total Market index proxy if available on Yahoo


# ---------- Strict IST wake-from-sleep window guards ----------

def in_evening_window(now_ist: datetime) -> bool:
    """Block evening run during 08:30-16:30 IST Mon-Fri so a wake-from-sleep run never reads intraday bars."""
    if now_ist.weekday() >= 5:
        return True
    hm = (now_ist.hour, now_ist.minute)
    return not ((8, 30) <= hm <= (16, 30))


def in_premarket_window(now_ist: datetime) -> bool:
    """Allow pre-market check strictly between 08:15 and 09:10 IST Mon-Fri."""
    if now_ist.weekday() >= 5:
        return False
    hm = (now_ist.hour, now_ist.minute)
    return (8, 15) <= hm <= (9, 10)


def in_execute_window(now_ist: datetime, holidays: set[date] | None = None) -> bool:
    """Allow execution/intraday checks strictly between 09:20 and 15:15 IST on non-holiday weekdays."""
    if now_ist.weekday() >= 5:
        return False
    if holidays and now_ist.date() in holidays:
        return False
    hm = (now_ist.hour, now_ist.minute)
    return (9, 20) <= hm <= (15, 15)


def _explorer_settings(base_settings: dict[str, Any] | None = None) -> dict[str, Any]:
    s = dict(base_settings or get_settings())
    rcfg = dict(s.get("research") or {})
    rcfg["latest_facts"] = True       # Explorer ALWAYS enables timeline + sanitization + fail-closed research
    rcfg["explorer_lessons"] = True   # Inject Explorer's strictly PIT L.<id> lessons from explorer.db
    s["research"] = rcfg
    s["incidents"] = {"enabled": False}  # keep the Explorer experiment unchanged
    s["reports_dir"] = str(ROOT / "data" / "sandbox" / "explorer_reports")
    return s


def _ensure_explorer_books(estore: ExplorerStore, ecfg: dict[str, Any]) -> tuple[str, str]:
    cap = float(ecfg.get("capital", 500_000.0))
    book_id = str(ecfg.get("book_id", "sandbox_explorer"))
    base_id = str(ecfg.get("baseline_book_id", "sandbox_rules_baseline"))
    estore.books.ensure_book(book_id, kind="sim", strategy_id="explorer_v1", initial_capital=cap)
    estore.books.ensure_book(base_id, kind="sim", strategy_id="rules_momentum_v2", initial_capital=cap)
    return book_id, base_id


def _dispatch_explorer_msg(
    title: str,
    body: str,
    settings: dict[str, Any],
    *,
    spool_on_failure: bool = False,
    alert_source: str = "",
) -> dict[str, tuple[bool, str]]:
    wcfg = dict(settings.get("watch") or {})
    ch = dict(wcfg.get("channels") or {})
    ch.setdefault("telegram", True)
    wcfg["channels"] = ch
    return dispatch_markdown(
        title,
        body,
        wcfg,
        spool_on_failure=spool_on_failure,
        alert_source=alert_source or title,
    )


def _infer_media_direction(ev: ev_mod.MarketEvent) -> ev_mod.MarketEvent:
    """Deterministic direction fallback for media/regulator headlines using shared `events.infer_event_direction`."""
    d = ev_mod.infer_event_direction(ev)
    return ev if d == ev.direction else ev.model_copy(update={"direction": d})


def _extract_memo_context(st_res: dict[str, Any]) -> dict[str, Any]:
    """Extract compact structured facts, valuation, gates, red flags, and debate verdict from Pipeline state."""
    memo: InvestmentMemo | None = st_res.get("memo")
    debate = st_res.get("debate") or {}
    out: dict[str, Any] = {}
    if memo is not None:
        fm = (memo.facts.get("fundamental").metrics if memo.facts.get("fundamental") else {}) or {}
        tm = (memo.facts.get("technical").metrics if memo.facts.get("technical") else {}) or {}
        red_flags = [
            rf
            for f in (memo.facts or {}).values()
            for rf in (f.red_flags or [])
        ]
        failed_gates = [
            {"name": g.name, "effect": g.effect, "detail": g.detail[:120]}
            for g in (memo.gates or [])
            if not g.passed
        ]
        val = memo.valuation or {}
        out.update({
            "rating": memo.rating.value,
            "composite_score": memo.composite_score,
            "confidence": memo.confidence,
            "fundamentals": {
                k: fm.get(k)
                for k in (
                    "pe", "median_pe_5y", "pb", "roe_pct", "roce_pct", "sales_cagr_3y", "eps_cagr_3y",
                    "ocf_to_pat_latest", "ocf_to_pat_3y", "net_debt_cr", "debt_to_equity", "promoter_pledged_pct",
                )
                if fm.get(k) is not None
            },
            "microstructure": {
                k: tm.get(k)
                for k in ("delivery_pct", "circuit_band_pct", "surveillance_flags", "ipo_lockin_cliff")
                if tm.get(k) is not None
            },
            "valuation": {
                k: val.get(k)
                for k in (
                    "reverse_dcf_implied_growth_pct", "historical_growth_pct",
                    "market_expectation", "base_fair_value", "base_upside_pct",
                )
                if val.get(k) is not None
            },
            "failed_gates": failed_gates[:6],
            "red_flags": red_flags[:6],
            "human_review": memo.human_review or "",
        })
    judge = (debate or {}).get("judge") or {}
    if judge:
        out["debate_judge"] = {
            k: judge.get(k)
            for k in ("stronger_side", "thesis_robustness", "swing_factor", "human_review", "human_review_reason")
            if judge.get(k) is not None
        }
    return out


def _latest_evening_mood(estore: ExplorerStore) -> str:
    for r in estore.recent_runs(limit=10):
        if r.get("slot") == "evening" and isinstance(r.get("mood"), dict) and r["mood"].get("mood"):
            return str(r["mood"]["mood"])
    return "neutral"


def _filter_proposals_with_planned_room(
    estore: ExplorerStore,
    book_id: str,
    proposals: list[OrderProposal],
    prices: dict[str, float],
    rg_cfg: dict[str, Any],
    *,
    session_date: date,
) -> list[OrderProposal]:
    """Run unmodified RiskGuard while accounting for cash & sector room already committed to today's PLANNED BUYs."""
    bs = estore.books
    book = bs.get_book(book_id)
    if not book or not proposals:
        return []
    brokerage = float(rg_cfg.get("flat_brokerage_rs", 20.0))
    planned_buys = [
        i
        for i in bs.list_intents(book_id, statuses=["PLANNED", "SUBMITTED"], session_date=session_date)
        if i["side"] == "BUY"
    ]
    committed_cash = sum(int(i["qty"]) * float(i["decision_price"]) + brokerage for i in planned_buys)
    planned_sec: dict[str, float] = {}
    for i in planned_buys:
        ind = i.get("industry") or "Unknown"
        planned_sec[ind] = planned_sec.get(ind, 0.0) + int(i["qty"]) * float(i["decision_price"])

    rem_cash = max(0.0, float(book["cash"]) - committed_cash)
    pf = bs.portfolio_dict(book_id, prices, today=session_date)
    book_nav = max(1.0, float(pf["capital"]))
    max_sec_amt = book_nav * float(rg_cfg.get("max_sector_pct", 40.0)) / 100.0
    min_pos_amt = book_nav * float(rg_cfg.get("min_position_pct", 2.0)) / 100.0

    # Pre-clip BUY proposals for sector room already occupied by open holdings + today's PLANNED BUYs.
    open_sec: dict[str, float] = {}
    for h in pf.get("holdings") or []:
        ind = h.get("sector") or "Unknown"
        open_sec[ind] = open_sec.get(ind, 0.0) + int(h["qty"]) * float(prices.get(h["symbol"]) or h["avg_cost"])

    sec_used = dict(open_sec)
    for ind, val in planned_sec.items():
        sec_used[ind] = sec_used.get(ind, 0.0) + val

    pre_clipped: list[OrderProposal] = []
    for p in proposals:
        if p.side != "BUY":
            pre_clipped.append(p)
            continue
        room = max(0.0, max_sec_amt - sec_used.get(p.industry, 0.0))
        max_q = math.floor(room / p.decision_price) if p.decision_price > 0 else 0
        q_use = min(int(p.qty), max_q)
        if q_use <= 0 or (q_use * p.decision_price) < min_pos_amt:
            continue
        sec_used[p.industry] = sec_used.get(p.industry, 0.0) + q_use * p.decision_price
        pre_clipped.append(p.model_copy(update={"qty": q_use}))

    if not pre_clipped:
        return []
    rd = RiskGuard(bs, rg_cfg).filter_and_clip(book_id, pre_clipped, prices, broker_avail_cash=rem_cash)
    return list(rd.approved)


_POLICY_SECTOR_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Financial Services", ("rbi", "rate cut", "repo cut", "liquidity", "banking", "nbfc", "credit growth")),
    ("Capital Goods", ("capex", "defence", "defense", "manufacturing", "railways", "electronics", "pli")),
    ("Construction", ("infrastructure", "highways", "roads", "ports", "housing", "urban development")),
    ("Power", ("power", "renewable", "solar", "grid", "nuclear", "electricity")),
    ("Realty", ("affordable housing", "real estate", "pmay", "rate cut")),
    ("Automobile and Auto Components", ("ev ", "electric vehicle", "auto", "gst cut")),
    ("Healthcare", ("pharma", "healthcare", "medical devices", "hospital")),
    ("Fast Moving Consumer Goods", ("income tax", "tax relief", "consumption", "rural", "fmcg")),
)


def _match_policy_sectors(events: list[ev_mod.MarketEvent], known_sectors: set[str]) -> list[ev_mod.MarketEvent]:
    """Attach NSE sectors to macro/policy RSS headlines using explicit tags + policy keyword cues."""
    out: list[ev_mod.MarketEvent] = []
    for ev in events:
        secs = list(ev.sectors)
        low = f"{ev.title} {ev.summary}".lower()
        for sec, cues in _POLICY_SECTOR_CUES:
            if (not known_sectors or sec in known_sectors) and sec not in secs:
                if any(c in low for c in cues):
                    secs.append(sec)
        out.append(ev if secs == ev.sectors else ev.model_copy(update={"sectors": secs}))
    return out


def _remaining_llm_budget(estore: ExplorerStore, ecfg: dict[str, Any], run_date: date) -> int:
    bcfg = ecfg.get("llm_budget") or {}
    per_run = int(bcfg.get("max_calls_per_run", 75))
    per_day = int(bcfg.get("max_calls_per_day", 120))
    used_today = estore.llm_calls_today(run_date)
    return max(0, min(per_run, per_day - used_today))


def _latest_index_close(ds: DataService, ticker: str) -> float | None:
    env = ds.index_prices(ticker)
    if env.ok and isinstance(env.data, pd.DataFrame) and not env.data.empty:
        return float(env.data["Close"].iloc[-1])
    return None


def _run_matched_baseline_evening(
    estore: ExplorerStore,
    ds: DataService,
    *,
    base_id: str,
    latest_session: date,
    target_session: date,
    holidays: set[date],
    prices_map: dict[str, pd.DataFrame],
    current_prices: dict[str, float],
    settings: dict[str, Any],
    hard_surveillance_symbols: set[str] | None = None,
    dry_run: bool = False,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run cloned `rules_only` (Nifty 200) inside explorer.db — full parity with Phase 1 & EXEMPT from 8-stock LLM cap."""
    def _log(msg: str) -> None:
        if on_progress:
            on_progress(f"[baseline] {msg}")

    iso = isolate_kernel_settings(settings)
    kcfg = iso["kernel"]
    pcfg = iso["portfolio"]
    tcfg = iso["tax"]
    bs = estore.books

    b_row = bs.get_book(base_id)
    b_active = bool(b_row and b_row["status"] == "active")
    b_pf = bs.portfolio_dict(base_id, current_prices, today=latest_session)
    b_nav = float(b_pf["capital"])

    n200_syms = ds.index_members("nifty200")
    held_syms = sorted(bs.open_qty_map(base_id).keys())

    # Sync post-close momentum_universe cache from validated prices_map BEFORE any scan (offline-safe & exact parity).
    mom_rows: dict[str, float] = {}
    for sym in n200_syms:
        df = prices_map.get(sym)
        if df is not None and len(df) >= 254:
            c = df["Close"]
            mom_rows[sym] = float((c.iloc[-22] / c.iloc[-253] - 1.0) * 100.0)
    mom_ser = pd.Series(mom_rows, dtype=float)
    if len(mom_ser) >= 50:
        estore.store.put(
            safe_cache_key("momentum", "nifty200"), "momentum", "explorer:baseline_eod", mom_ser, latest_session
        )

    # Scan held baseline stocks deterministically (save_reports=False) to trail stops upward like Phase 1 Sentinel!
    held_rows: list[tuple[InvestmentMemo, str | None]] = []
    if held_syms:
        _log(f"scanning {len(held_syms)} open holding(s) for trailing stops...")
        held_rows, _hf = run_universe_scan(
            held_syms,
            ds=ds,
            capital=b_nav,
            llm=False,
            research_buys=False,
            reports_dir=ROOT / "data" / "sandbox" / "baseline_reports",
            persist_shared_state=False,
            save_reports=False,
            settings=iso,
            on_progress=lambda i, tot, sym: _log(f"holding [{i}/{tot}] {sym}"),
        )
    proposed_stops: dict[str, float] = {}
    for m, _ in held_rows:
        if m.invalidation_price and m.invalidation_price > 0:
            proposed_stops[m.symbol] = float(m.invalidation_price)
    for sym in held_syms:
        if sym in proposed_stops:
            continue
        df = prices_map.get(sym)
        if isinstance(df, pd.DataFrame) and len(df) >= 60 and pd.notna(df["Close"].iloc[-1]):
            try:
                tf = technicals.analyze(df)
                st_px, _ = risk_mod.stop_loss(float(tf.metrics["price"]), tf.metrics, iso["risk"])
                proposed_stops[sym] = st_px
            except Exception:  # noqa: BLE001
                pass

    def _corp_act(sym: str) -> list[dict[str, Any]]:
        if hasattr(ds, "corporate_actions"):
            env = ds.corporate_actions(sym)
            if env.ok and isinstance(env.data, list):
                return list(env.data)
        return []

    avoid_syms = {m.symbol for m, _ in held_rows if m.rating == Rating.AVOID}
    stop_rep = evaluate_explorer_stops(
        bs,
        base_id,
        latest_session=latest_session,
        prices_map=prices_map,
        proposed_stops=proposed_stops,
        holidays=holidays,
        stop_cadence="weekly",
        announcements_fn=lambda s: (ds.announcements(s).data or []) if ds.announcements(s).ok else [],
        corp_actions_fn=_corp_act,
        hard_surveillance_symbols=hard_surveillance_symbols,
        avoid_symbols=avoid_syms,
        dry_run=dry_run,
    )
    exits = list(stop_rep.exits)
    exit_syms = {p.symbol for p in exits}

    cadence = str(kcfg.get("rebalance_cadence", "monthly"))
    period_key = _rebalance_period_key(latest_session, cadence)
    rebal_due = b_active and bs.get_state("last_rebalance_period", scope=base_id) != period_key

    buys_and_trims: list[OrderProposal] = []
    finalists_count = 0
    if rebal_due:
        finalists, _ = prefilter_by_momentum(n200_syms, mom_ser, mom_ser, cutoff_pct=75.0, must_include=held_syms)
        finalists_count = len(finalists)
        held_done = {m.symbol for m, _ in held_rows}
        remaining = [sym for sym in finalists if sym not in held_done]
        _log(f"monthly rebalance DUE ({period_key}): scanning {len(remaining)}/{finalists_count} Nifty 200 finalists...")
        # Deterministic Screener scan across ALL ~49 finalists using current book NAV (never capped at 8!)
        rest_rows, _fails = (
            run_universe_scan(
                remaining,
                ds=ds,
                capital=b_nav,
                llm=False,
                research_buys=False,
                reports_dir=ROOT / "data" / "sandbox" / "baseline_reports",
                persist_shared_state=False,
                save_reports=False,
                settings=iso,
                on_progress=lambda i, tot, sym: _log(f"rebalance finalist [{i}/{tot}] {sym}"),
            )
            if remaining
            else ([], [])
        )
        memos: list[InvestmentMemo] = [m for m, _ in (held_rows + rest_rows)]
        for m in memos:
            if m.price:
                current_prices.setdefault(m.symbol, float(m.price))
        strat = RulesMomentumStrategy()
        out = strat.propose(
            StrategyContext(
                book_id=base_id,
                as_of=latest_session,
                memos=memos,
                current_prices=current_prices,
                rebalance_due=True,
                portfolio_cfg=pcfg,
                tax_cfg=tcfg,
                kernel_cfg=kcfg,
                llm_cfg={},
                book_store=bs,
                use_llm=False,
                sentinel_exits=exit_syms,
            )
        )
        buys_and_trims = list(out.proposals)
        if not dry_run:
            bs.set_state("last_rebalance_period", period_key, scope=base_id)

    all_props = exits + buys_and_trims
    if all_props:
        rd = RiskGuard(bs, kcfg).filter_and_clip(base_id, all_props, current_prices)
        sim = SimBroker()
        if not dry_run:
            for p in rd.approved:
                spec = sim.resolve_symbol(p.symbol)
                bs.create_intent(
                    base_id,
                    target_session_date=target_session,
                    symbol=p.symbol,
                    instrument_token=spec.token,
                    industry=p.industry,
                    side=p.side,
                    action=p.action,
                    qty=p.qty,
                    decision_price=p.decision_price,
                    stop_price=p.stop_price,
                    reason=p.reason,
                )
        return {"rebalance_due": rebal_due, "finalists": finalists_count, "approved": len(rd.approved)}
    return {"rebalance_due": rebal_due, "finalists": finalists_count, "approved": 0}


# ---------- Slot 1: Evening run (21:00 IST) ----------

def run_evening(
    *,
    config_path: Path | None = None,
    db_path: Path | None = None,
    lock_path: Path | None = None,
    phase1_locks: list[Path] | None = None,
    ds: DataService | None = None,
    settings: dict[str, Any] | None = None,
    now_ist: datetime | None = None,
    use_llm: bool = True,
    dry_run: bool = False,
    notify: bool = True,
    force_window: bool = False,
    events_fetcher: Callable[[], tuple[list[ev_mod.MarketEvent], list[str]]] | None = None,
    eod_prices_override: dict[str, pd.DataFrame] | None = None,
    universe_override: pd.DataFrame | None = None,
    surveillance_override: dict[str, dict[str, Any]] | None = None,
    price_bands_override: dict[str, dict[str, Any]] | None = None,
    vix_override: float | None = None,
    fii_dii_override: dict[str, Any] | None = None,
    corporate_calendar_override: list[ev_mod.CompanyCalendarItem] | None = None,
    deep_research_fn: Callable[[str], dict[str, Any]] | None = None,
    run_baseline: bool = True,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """21:00 IST evening pipeline: events -> mood -> 748-stock sectors -> candidates -> research -> chart -> risk -> journal."""
    load_dotenv()
    ensure_ssl_cert_file()
    started_at = datetime.now(UTC)
    now_i = (now_ist or datetime.now(IST)).astimezone(IST)
    today = now_i.date()

    ecfg = load_explorer_config(config_path)
    s = _explorer_settings(settings)
    wcfg = s.get("watch") or {}
    holidays = parse_holidays(s.get("kernel") or s.get("swarm") or {})

    if not force_window and not in_evening_window(now_i):
        return {
            "ok": False,
            "skipped": True,
            "reason": f"outside evening window (blocked 08:30-16:30 IST; now {now_i:%H:%M} IST)",
        }

    try:
        return _run_evening_inner(
            ecfg=ecfg, s=s, holidays=holidays, now_i=now_i, today=today, started_at=started_at,
            db_path=db_path, lock_path=lock_path, phase1_locks=phase1_locks, ds=ds,
            use_llm=use_llm, dry_run=dry_run, notify=notify,
            events_fetcher=events_fetcher, eod_prices_override=eod_prices_override,
            universe_override=universe_override, surveillance_override=surveillance_override,
            price_bands_override=price_bands_override, vix_override=vix_override,
            fii_dii_override=fii_dii_override, corporate_calendar_override=corporate_calendar_override,
            deep_research_fn=deep_research_fn, run_baseline=run_baseline, on_progress=on_progress,
        )
    except Exception as e:
        if notify and not dry_run:
            notify_failure(
                "explorer evening",
                f"Unhandled {type(e).__name__}: {e}",
                detail=traceback.format_exc()[-1400:],
                watch_cfg=wcfg,
            )
        raise


def _run_evening_inner(
    *,
    ecfg: dict[str, Any],
    s: dict[str, Any],
    holidays: set[date],
    now_i: datetime,
    today: date,
    started_at: datetime,
    db_path: Path | None,
    lock_path: Path | None,
    phase1_locks: list[Path] | None,
    ds: DataService | None,
    use_llm: bool,
    dry_run: bool,
    notify: bool,
    events_fetcher: Callable[[], tuple[list[ev_mod.MarketEvent], list[str]]] | None,
    eod_prices_override: dict[str, pd.DataFrame] | None,
    universe_override: pd.DataFrame | None,
    surveillance_override: dict[str, dict[str, Any]] | None,
    price_bands_override: dict[str, dict[str, Any]] | None,
    vix_override: float | None,
    fii_dii_override: dict[str, Any] | None,
    corporate_calendar_override: list[ev_mod.CompanyCalendarItem] | None,
    deep_research_fn: Callable[[str], dict[str, Any]] | None,
    run_baseline: bool,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    def _log(msg: str) -> None:
        if on_progress:
            on_progress(msg)

    _log(f"Starting Explorer evening run (dry_run={dry_run}, llm={use_llm}, baseline={run_baseline})")

    estore = ExplorerStore(db_path or (ROOT / ecfg.get("db_path", "data/sandbox/explorer.db")))
    book_id, base_id = _ensure_explorer_books(estore, ecfg)
    book = estore.books.get_book(book_id)

    # Hard retired / closing guard BEFORE touching locks or LLMs
    if book and book["status"] == "retired":
        return {"ok": True, "skipped": True, "reason": "book retired — zero LLM calls"}

    # Poll Phase 1 locks without ever holding them
    p1_locks = phase1_locks if phase1_locks is not None else [ROOT / p for p in (ecfg.get("phase1_locks") or [])]
    wait_s = float((ecfg.get("schedule") or {}).get("wait_phase1_lock_timeout_s", 900))
    lock_ok, lock_note = wait_for_phase1_locks(p1_locks, timeout_s=0.0 if dry_run else wait_s, poll_s=2.0)

    exp_lock_p = lock_path or (ROOT / ecfg.get("lock_path", "data/sandbox/explorer.lock"))
    with explorer_lock(exp_lock_p):
        service = ds or DataService(store=estore.store)
        alerts: list[str] = []
        if not lock_ok:
            alerts.append(f"Phase 1 lock timeout ({lock_note}) — skipping new buys tonight")

        # In `closing` state: ZERO LLM calls, ZERO buys; finalize immediately if already flat, else queue sells
        if book and book["status"] == "closing":
            if not estore.books.open_qty_map(book_id):
                retired_now = finalize_if_flat(
                    estore,
                    book_id=book_id,
                    notify_fn=(
                        (lambda t, b: _dispatch_explorer_msg(t, b, s, spool_on_failure=True, alert_source="explorer shutdown"))
                        if notify
                        else None
                    ),
                    uninstall_plists_fn=uninstall_explorer_schedules,
                    current_plist_label=EVENING_LABEL,
                    dry_run=dry_run,
                )
                return {"ok": True, "status": "retired" if retired_now else "closing", "retired_now": retired_now, "llm_calls": 0}
            cur_px: dict[str, float] = {}
            for sym in estore.books.open_qty_map(book_id):
                env = service.prices(sym)
                if env.ok and env.data is not None and not env.data.empty:
                    cur_px[sym] = float(env.data["Close"].iloc[-1])
            target_s = next_trading_day(today, holidays)
            queued = begin_closing(
                estore, book_id=book_id, target_session_date=target_s, current_prices=cur_px,
                reason=book.get("status_reason") or "shutdown closing", dry_run=dry_run,
            )
            return {"ok": True, "status": "closing", "queued_liquidation_sells": queued, "llm_calls": 0}

        budget = _remaining_llm_budget(estore, ecfg, today)
        if use_llm and budget <= 0:
            alerts.append("Daily Copilot LLM call budget exhausted — running deterministically")
            use_llm = False

        # Post-close weekday refresh guard (mirrors Phase 1 EOD gate so 12h daytime caches never serve yesterday's session!).
        post_close_refresh = now_i.weekday() < 5 and (now_i.hour, now_i.minute) >= (15, 35)

        def _fetch_opt_refresh(fn, do_refresh: bool):
            try:
                return fn(refresh=do_refresh)
            except TypeError:
                return fn()

        with track_llm_usage(budget_calls=budget if use_llm else 0) as tracker:
            # 1. Load ~748-stock Nifty Total Market universe (excluding 3 REITs/InvITs)
            _log("1/8 Loading Nifty Total Market universe (excluding REITs/InvITs)...")
            if universe_override is not None:
                uni_df = universe_override.copy()
            else:
                uni_env = service.nifty_total_market(exclude_reits=True)
                uni_df = uni_env.data.copy() if uni_env.ok else pd.DataFrame(columns=["symbol", "name", "industry", "series"])

            sym_names = {str(r["symbol"]).upper(): str(r.get("name") or "") for _, r in uni_df.iterrows()}
            sym_inds = {str(r["symbol"]).upper(): str(r.get("industry") or "Unknown") for _, r in uni_df.iterrows()}
            known_sectors = sorted({v for v in sym_inds.values() if v and v != "Unknown"})
            _log(f"Universe ready: {len(uni_df)} equities across {len(known_sectors)} sectors")

            # 2. Fetch fresh post-close benchmark & bhavcopy, then update EOD prices with missing-session gap guard
            _log("2/8 Updating EOD prices (cache + NSE bulk bhavcopy)...")
            bench_env = _fetch_opt_refresh(lambda **kw: service.index_prices(yahoo_mod.NIFTY500, **kw), post_close_refresh)
            bench_df = bench_env.data if (bench_env.ok and isinstance(bench_env.data, pd.DataFrame)) else None
            # Before NSE close (15:35 IST) on a weekday, trim any incomplete intraday bar for today.
            if bench_df is not None and not bench_df.empty and not post_close_refresh and now_i.weekday() < 5:
                prior_b = bench_df[bench_df.index < pd.Timestamp(today)]
                bench_df = prior_b if not prior_b.empty else bench_df
            expected_sessions = [d.date() for d in bench_df.index[-30:]] if (bench_df is not None and not bench_df.empty) else []

            if eod_prices_override is not None:
                prices_map = dict(eod_prices_override)
            else:
                bc_env = _fetch_opt_refresh(service.bhavcopy, post_close_refresh)
                bhav_df = bc_env.data if (bc_env.ok and isinstance(bc_env.data, pd.DataFrame)) else None
                cached_p: dict[str, pd.DataFrame] = {}
                for sym in uni_df["symbol"].tolist():
                    c_entry = estore.store.get(f"prices:{sym}")
                    if c_entry and isinstance(c_entry.data, pd.DataFrame) and len(c_entry.data) >= 60:
                        cached_p[sym] = c_entry.data
                prices_map = update_universe_eod_prices(
                    uni_df["symbol"].tolist(),
                    cached_p,
                    bhavcopy_df=bhav_df,
                    expected_sessions=expected_sessions,
                    fetch_missing=True,
                    on_progress=on_progress,
                )
                persisted = 0
                for sym, df in prices_map.items():
                    prev_df = cached_p.get(sym)
                    if prev_df is None or len(df) != len(prev_df) or df.index[-1] != prev_df.index[-1]:
                        estore.store.put(
                            f"prices:{sym}",
                            "prices",
                            "explorer:eod_bulk",
                            df,
                            as_of=df.index[-1].date(),
                        )
                        persisted += 1
                if persisted:
                    _log(f"Persisted {persisted} updated EOD series into explorer.db")

            latest_session = (
                bench_df.index[-1].date()
                if bench_df is not None and not bench_df.empty
                else max((df.index[-1].date() for df in prices_map.values() if not df.empty), default=today)
            )
            target_session = next_trading_day(latest_session, holidays)
            _log(f"EOD ready: {len(prices_map)} symbols · session {latest_session} -> target {target_session}")

            # 3. Fetch, match, infer direction, tag RSS/regulator events (NEVER buried behind 1,300 raw NSE filings!), & classify
            _log("3/8 Fetching NSE announcements, corporate calendar & RSS event feeds...")
            if events_fetcher is not None:
                raw_events, ev_warns = events_fetcher()
            else:
                raw_events, ev_warns = ev_mod.fetch_rss_feeds(service.http, lookback_hours=48)
                try:
                    raw_events = raw_events + ev_mod.fetch_nse_all_announcements(service.http, lookback_days=2)
                except Exception as e:  # noqa: BLE001
                    ev_warns.append(f"NSE all-company announcements failed: {e}")
            alerts.extend(ev_warns[:5])

            matched = ev_mod.match_universe_symbols(raw_events, sym_names, sym_inds)
            # Apply deterministic direction inference to RSS/regulator items first so crashes/breaches are NEVER neutral!
            directed = [
                ev if ev.source_kind == "nse_company_filing" else _infer_media_direction(ev)
                for ev in matched
            ]
            deduped = ev_mod.corroborate_and_dedupe_events(directed)
            rss_like = [e for e in deduped if e.source_kind != "nse_company_filing"]
            nse_filings = [e for e in deduped if e.source_kind == "nse_company_filing"]
            # Prioritize corroborated/matched/regulator/policy RSS events for the 25-item LLM tagger!
            rss_like.sort(
                key=lambda e: (
                    1 if e.source_kind in ("regulator_rss", "macro_calendar") else 0,
                    len(e.corroborating_publishers),
                    1 if e.symbols else 0,
                ),
                reverse=True,
            )
            tag_note = (
                f" (tagging top {min(25, len(rss_like))} RSS/regulator events with LLM...)"
                if (use_llm and rss_like)
                else ""
            )
            _log(
                f"Events: {len(raw_events)} raw -> {len(deduped)} deduped "
                f"({len(rss_like)} RSS, {len(nse_filings)} NSE){tag_note}"
            )
            if use_llm and rss_like:
                try:
                    rss_like, tag_warns = ev_mod.tag_events_with_llm(
                        rss_like,
                        known_sectors=known_sectors,
                        known_symbols=set(sym_names.keys()),
                        model=s["llm"]["quick_model"],
                        llm_cfg=s["llm"],
                    )
                    alerts.extend(tag_warns)
                    rss_like = ev_mod.corroborate_and_dedupe_events(rss_like)
                except LLMBudgetExceeded as e:
                    alerts.append(str(e))
                    use_llm = False
            deduped = rss_like + nse_filings

            held_set = set(estore.books.open_qty_map(book_id).keys())
            if surveillance_override is not None:
                surv_map = surveillance_override
            elif hasattr(service, "surveillance"):
                surv_env = _fetch_opt_refresh(service.surveillance, post_close_refresh)
                surv_map = surv_env.data if (surv_env and surv_env.ok and isinstance(surv_env.data, dict)) else {}
            else:
                surv_map = {}
            if price_bands_override is not None:
                bands_map = price_bands_override
            elif hasattr(service, "price_bands"):
                bands_env = _fetch_opt_refresh(service.price_bands, post_close_refresh)
                bands_map = bands_env.data if (bands_env and bands_env.ok and isinstance(bands_env.data, dict)) else {}
            else:
                bands_map = {}
            hard_surv = {sym for sym, info in surv_map.items() if nse_mod.is_hard_surveillance(info)}

            classified = [
                ev_mod.classify_event_action(ev, held_symbols=held_set, hard_surveillance_symbols=hard_surv)
                for ev in deduped
            ]
            if not dry_run:
                estore.upsert_events(classified)

            # Fetch NSE corporate event calendar (earnings / board meetings) for 5-day pre-event risk gate
            if corporate_calendar_override is not None:
                corp_cal = corporate_calendar_override
            elif hasattr(service, "http"):
                corp_cal, cal_warns = ev_mod.fetch_nse_corporate_calendar(service.http)
                alerts.extend(cal_warns[:2])
            else:
                corp_cal = []
            corp_risk_by_sym: dict[str, list[str]] = {}
            for item in corp_cal:
                if latest_session <= item.event_date <= (latest_session + timedelta(days=5)):
                    corp_risk_by_sym.setdefault(item.symbol.upper(), []).append(
                        f"{item.purpose or 'board meeting/results'} ({item.event_date})"
                    )

            # 4. Universe hygiene, market mood & bottom-up sector ranking
            u_cfg = ecfg.get("universe") or {}
            tradable_df, _rej = filter_tradable_universe(
                uni_df,
                prices_map,
                surveillance_map=surv_map,
                price_bands_map=bands_map,
                min_adtv_cr=float(u_cfg.get("min_adtv_cr", 5.0)),
                min_circuit_band_pct=float(u_cfg.get("min_circuit_band_pct", 5.0)),
            )
            vix_val = vix_override if vix_override is not None else _latest_index_close(service, "^INDIAVIX")
            fii_net = dii_net = None
            fd_data = fii_dii_override
            if fd_data is None and hasattr(service, "fii_dii"):
                fd_env = _fetch_opt_refresh(service.fii_dii, post_close_refresh)
                if fd_env.ok and isinstance(fd_env.data, dict):
                    fd_data = fd_env.data
            if isinstance(fd_data, dict):
                fii_net = fd_data.get("fii_5d_net_cr") or fd_data.get("fii_net_cr")
                dii_net = fd_data.get("dii_5d_net_cr") or fd_data.get("dii_net_cr")
            mood = compute_market_mood(
                prices_map,
                bench_df,
                as_of=latest_session,
                india_vix=vix_val,
                fii_5d_net_cr=fii_net,
                dii_5d_net_cr=dii_net,
            )
            sector_ranks = rank_sectors(tradable_df, prices_map, bench_df, events=classified)

            # Exclude symbols researched to WATCH/PASS in the last 5 days unless they have a fresh major_event today.
            cooldown_days = int(u_cfg.get("research_cooldown_days", 5))
            cooldown_cutoff = latest_session - timedelta(days=cooldown_days)
            recently_researched: set[str] = set()
            for wl_item in estore.active_watchlist(today=latest_session):
                upd = wl_item.get("updated_at")
                upd_d = upd.date() if isinstance(upd, datetime) else None
                if upd_d is None or upd_d >= cooldown_cutoff:
                    recently_researched.add(str(wl_item["symbol"]).upper())
            for r_row in estore.recent_runs(limit=10):
                if r_row.get("slot") != "evening":
                    continue
                rd_val = r_row.get("run_date")
                if isinstance(rd_val, date) and rd_val >= cooldown_cutoff:
                    for c_item in r_row.get("candidates") or []:
                        if isinstance(c_item, dict) and c_item.get("symbol"):
                            recently_researched.add(str(c_item["symbol"]).upper())

            max_deep = int((ecfg.get("llm_budget") or {}).get("max_deep_research_per_evening", 5))
            max_per_sec = int(u_cfg.get("max_candidates_per_sector", 2))
            candidates = discover_candidates(
                tradable_df,
                prices_map,
                sector_ranks,
                events=classified,
                held_symbols=held_set,
                exclude_symbols=recently_researched,
                limit=max_deep,
                max_per_sector=max_per_sec,
            )
            _log(
                f"4/8 Mood={mood.mood} ({mood.score}/100) · Tradable={len(tradable_df)}/{len(uni_df)} · "
                f"Top sectors: {', '.join(sr.sector for sr in sector_ranks[:3])} · "
                f"Candidates ({len(candidates)}): {', '.join(c.symbol for c in candidates)}"
            )

            current_prices = {
                sym: float(df["Close"].iloc[-1])
                for sym, df in prices_map.items()
                if isinstance(df, pd.DataFrame) and not df.empty
            }
            if not dry_run:
                estore.expire_watchlist(latest_session)

            # 5. Stops, deterministic forced sells, and evening holding thesis review
            proposals: list[OrderProposal] = []
            c_cfg = ecfg.get("charts") or {}
            def _exp_corp_act(sym: str) -> list[dict[str, Any]]:
                if hasattr(service, "corporate_actions"):
                    env = service.corporate_actions(sym)
                    if env.ok and isinstance(env.data, list):
                        return list(env.data)
                return []

            stop_rep = evaluate_explorer_stops(
                estore.books,
                book_id,
                latest_session=latest_session,
                prices_map=prices_map,
                holidays=holidays,
                stop_cadence=str(c_cfg.get("stop_cadence", "weekly")),
                announcements_fn=lambda sym: (service.announcements(sym).data or []) if service.announcements(sym).ok else [],
                corp_actions_fn=_exp_corp_act,
                hard_surveillance_symbols=hard_surv,
                dry_run=dry_run,
            )
            proposals.extend(stop_rep.exits)
            alerts.extend(stop_rep.alerts)

            # Also honor any deterministic NSE company-filing `forced_sell` strictly for the filing's issuer (`ev.symbols[:1]`)
            already_exiting = {p.symbol for p in proposals if p.side == "SELL"}
            for ev in classified:
                if ev.action == "forced_sell" and ev.source_kind == "nse_company_filing":
                    for sym in ev.symbols[:1]:
                        if sym in held_set and sym not in already_exiting:
                            qty = estore.books.open_qty_map(book_id).get(sym, 0)
                            if qty > 0:
                                proposals.append(
                                    OrderProposal(
                                        symbol=sym,
                                        industry=sym_inds.get(sym, "Unknown"),
                                        side="SELL",
                                        action="EXIT",
                                        qty=qty,
                                        decision_price=current_prices.get(sym) or 1.0,
                                        reason=f"NSE forced sell: {ev.title[:100]}",
                                    )
                                )
                                already_exiting.add(sym)

            # Evening thesis review of remaining open holdings
            pf_now = estore.books.portfolio_dict(book_id, current_prices, today=latest_session)
            book_nav = float(pf_now["capital"])
            avail_cash = float(estore.books.get_book(book_id)["cash"])

            for h in pf_now.get("holdings") or []:
                sym = h["symbol"]
                if sym in already_exiting or sym not in prices_map:
                    continue
                try:
                    ch = analyze_chart(prices_map[sym])
                except ValueError:
                    continue
                j_list = estore.list_journal(status="open", symbol=sym, limit=1)
                ev_titles = [e.title for e in classified if sym in e.symbols][:5]
                cur_lots = estore.books.open_lots(book_id, sym)
                cur_stop = max((float(lt["stop_price"]) for lt in cur_lots if lt.get("stop_price")), default=None)
                try:
                    rev, rwarns = review_holding_thesis(
                        symbol=sym,
                        industry=h.get("sector") or sym_inds.get(sym, "Unknown"),
                        avg_cost=float(h["avg_cost"]),
                        qty=int(h["qty"]),
                        current_price=current_prices.get(sym, float(h["avg_cost"])),
                        current_stop=cur_stop,
                        journal_entry=j_list[0] if j_list else None,
                        chart=ch,
                        recent_events=ev_titles,
                        model=s["llm"]["deep_model"],
                        llm_cfg=s["llm"],
                        use_llm=use_llm,
                    )
                    alerts.extend(rwarns)
                except LLMBudgetExceeded as e:
                    alerts.append(str(e))
                    use_llm = False
                    break

                if rev.new_stop_price and (cur_stop is None or rev.new_stop_price > cur_stop) and not dry_run:
                    estore.books.update_trailing_stop(book_id, sym, rev.new_stop_price)
                if rev.action == "EXIT":
                    proposals.append(
                        OrderProposal(
                            symbol=sym, industry=h.get("sector") or "Unknown", side="SELL", action="EXIT",
                            qty=int(h["qty"]), decision_price=current_prices[sym], reason=f"thesis exit: {rev.rationale[:100]}",
                        )
                    )
                elif rev.action == "TRIM" and rev.trim_fraction > 0:
                    tqty = max(1, int(int(h["qty"]) * rev.trim_fraction))
                    proposals.append(
                        OrderProposal(
                            symbol=sym, industry=h.get("sector") or "Unknown", side="SELL", action="TRIM",
                            qty=min(tqty, int(h["qty"])), decision_price=current_prices[sym],
                            reason=f"thesis trim: {rev.rationale[:100]}",
                        )
                    )
                elif rev.action == "ADD" and rev.add_weight_pct > 0 and lock_ok:
                    aqty = weight_to_qty(rev.add_weight_pct, book_nav, current_prices[sym])
                    if aqty > 0:
                        proposals.append(
                            OrderProposal(
                                symbol=sym, industry=h.get("sector") or "Unknown", side="BUY", action="ADD",
                                qty=aqty, decision_price=current_prices[sym], stop_price=rev.new_stop_price,
                                reason=f"pyramid add: {rev.rationale[:100]}",
                            )
                        )

            # 6. Deep research + chart plan + conviction decision on up to 8 candidates (skipped if Phase 1 lock timed out)
            enabled_entries: set[EntryType] = set(c_cfg.get("enabled_entries") or ["buy_now"])
            rg_cfg = dict(ecfg.get("risk_guard") or {})
            min_pos_pct = float(rg_cfg.get("min_position_pct", 2.0))
            max_pos_pct = float(rg_cfg.get("max_position_pct", 25.0))
            fresh_limits = ecfg.get("freshness_max_age_days") or {}
            macro_upcoming = ev_mod.upcoming_macro_events(latest_session, window_days=5)
            macro_risk_labels = [f"{m.title} ({m.event_date})" for m in macro_upcoming]

            pipe = (
                Pipeline(
                    service=service,
                    checkpoint=False,
                    reports_dir=s["reports_dir"],
                    persist_shared_state=False,
                    settings=s,
                )
                if deep_research_fn is None
                else None
            )

            researched_count = 0
            blocked_buys: list[str] = []
            # Hold journal drafts until AFTER RiskGuard approves (never create phantom open journals for rejected buys!)
            pending_journals: dict[str, dict[str, Any]] = {}
            proposed_buy_syms: set[str] = {p.symbol for p in proposals if p.side == "BUY"}

            # 6a. Check previously researched active watchlist triggers first (promotes price-triggered WATCH -> BUY).
            # Never auto-buy `buy_now` WATCH entries: the agent deliberately chose WATCH (e.g. valuation/extension)
            # rather than BUY; `buy_now` watchlist items require a catalyst (premarket/policy) or fresh re-evaluation.
            if lock_ok:
                for wl_row in estore.active_watchlist(today=latest_session):
                    wsym = wl_row["symbol"]
                    if wsym in held_set or wsym in proposed_buy_syms or wsym not in current_prices:
                        continue
                    wplan_raw = wl_row.get("plan") or {}
                    try:
                        wplan = ChartPlan.model_validate(wplan_raw)
                    except Exception:  # noqa: BLE001
                        continue
                    if wplan.entry_type == "buy_now":
                        continue
                    wpx = current_prices[wsym]
                    if is_chart_entry_triggered(wplan, wpx):
                        wt = _conviction_to_weight_pct(
                            float(wl_row.get("conviction") or 0.5),
                            min_pct=min_pos_pct,
                            max_pct=max_pos_pct,
                            mood=mood.mood,
                        )
                        wqty = weight_to_qty(wt, book_nav, wpx)
                        if wqty > 0:
                            proposals.append(
                                OrderProposal(
                                    symbol=wsym,
                                    industry=wl_row.get("industry") or sym_inds.get(wsym, "Unknown"),
                                    side="BUY",
                                    action="BUY",
                                    qty=wqty,
                                    decision_price=wpx,
                                    stop_price=float(wl_row.get("stop_price") or wplan.stop_price),
                                    reason=f"watchlist trigger ({wplan.entry_type}): {wl_row.get('thesis_summary', '')[:90]}",
                                )
                            )
                            proposed_buy_syms.add(wsym)
                            pending_journals[wsym] = {
                                "industry": wl_row.get("industry") or sym_inds.get(wsym, "Unknown"),
                                "thesis": wl_row.get("thesis_summary") or "Triggered from researched watchlist",
                                "invalidation": wplan.stop_rule,
                                "conviction": float(wl_row.get("conviction") or 0.5),
                                "source_tags": list(wl_row.get("source_tags") or ["watchlist"]),
                                "entry_plan": wplan.model_dump(mode="json"),
                                "pre_event_risk_note": "",
                            }

            # 6b. Deep research + chart plan + conviction decision on up to 8 new candidates
            if lock_ok:
                cands_to_run = candidates[:max_deep]
                _log(f"5/8 Deep-researching {len(cands_to_run)} candidate(s) (LLM call budget: {budget})...")
                for c_idx, cand in enumerate(cands_to_run, 1):
                    sym = cand.symbol
                    if sym not in prices_map or sym in proposed_buy_syms:
                        continue
                    _log(
                        f"  [{c_idx}/{len(cands_to_run)}] {sym} ({cand.industry}, "
                        f"sources={','.join(cand.sources)}) — running research..."
                    )
                    try:
                        ch = analyze_chart(prices_map[sym])
                    except ValueError:
                        continue
                    plan = build_chart_plan(
                        sym,
                        ch,
                        enabled_entries=enabled_entries,
                        max_stop_pct=float(c_cfg.get("max_stop_pct", 25.0)),
                        min_stop_pct=float(c_cfg.get("min_stop_pct", 6.0)),
                        expiry_sessions=int(c_cfg.get("watchlist_expiry_sessions", 10)),
                        breakout_gap_cap_pct=float(c_cfg.get("breakout_gap_cap_pct", 6.0)),
                    )

                    # Run research (or injected test stub) and read timeline + full freshness from returned State!
                    try:
                        if deep_research_fn is not None:
                            r_out = deep_research_fn(sym)
                        else:
                            st_res = pipe.run(
                                sym,
                                capital=book_nav,
                                llm=use_llm,
                                research=True,
                                with_documents=use_llm,
                                research_only=True,
                                on_step=(lambda step_name, _s=sym: _log(f"      {_s}: {step_name}")) if on_progress else None,
                            )
                            res_state = st_res.get("research") or {}
                            r_out = {
                                "research": res_state,
                                "data": st_res.get("freshness") or {},
                                "timeline": res_state.get("timeline") or [],
                                "memo_context": _extract_memo_context(st_res),
                            }
                    except LLMBudgetExceeded as e:
                        _log(f"  LLM call budget reached ({e}) — stopping further LLM research")
                        alerts.append(str(e))
                        use_llm = False
                        break
                    except Exception as e:  # noqa: BLE001
                        _log(f"  [{c_idx}/{len(cands_to_run)}] {sym} -> research error: {e}")
                        blocked_buys.append(f"{sym}: research error ({e})")
                        continue
                    researched_count += 1

                    # Fail-closed checks (prices, fundamentals vs latest NSE result, announcements, news, research completion)
                    r_dict = r_out.get("research") or {}
                    data_dict = r_out.get("data") or {}
                    fresh_ok, stale_reasons = check_data_freshness(
                        data_dict, max_age_days=fresh_limits, today=latest_session
                    ) if data_dict else (True, [])
                    res_failed = bool(r_dict.get("research_failed")) or (use_llm and not bool(r_dict.get("llm_used")))

                    if not fresh_ok:
                        _log(f"  [{c_idx}/{len(cands_to_run)}] {sym} -> BLOCKED (stale: {'; '.join(stale_reasons)})")
                        blocked_buys.append(f"{sym}: stale data ({'; '.join(stale_reasons)})")
                        continue
                    if res_failed:
                        _log(f"  [{c_idx}/{len(cands_to_run)}] {sym} -> BLOCKED (research failed)")
                        blocked_buys.append(f"{sym}: research failed ({r_dict.get('failure_reason') or 'llm not used'})")
                        continue

                    sec_note = f"sector {cand.industry} rank #{cand.sector_rank or '?'}"
                    sym_risk_events = macro_risk_labels + corp_risk_by_sym.get(sym, [])
                    try:
                        dec, dwarns = decide_candidate(
                            symbol=sym,
                            industry=cand.industry,
                            price=cand.price,
                            book_nav=book_nav,
                            avail_cash=avail_cash,
                            mood_summary=mood.summary,
                            mood_label=mood.mood,
                            sector_rank_note=sec_note,
                            source_tags=list(cand.sources),
                            research_findings=r_dict.get("findings") or [],
                            open_questions=r_dict.get("open_questions") or [],
                            timeline=r_out.get("timeline") or [],
                            chart=ch,
                            chart_plan=plan,
                            upcoming_risk_events=sym_risk_events,
                            model=s["llm"]["deep_model"],
                            llm_cfg=s["llm"],
                            memo_context=r_out.get("memo_context"),
                            min_pos_pct=min_pos_pct,
                            max_pos_pct=max_pos_pct,
                            use_llm=use_llm,
                        )
                        alerts.extend(dwarns)
                    except LLMBudgetExceeded as e:
                        _log(f"  LLM call budget reached during decision ({e})")
                        alerts.append(str(e))
                        use_llm = False
                        break
                    _log(
                        f"  [{c_idx}/{len(cands_to_run)}] {sym} -> {dec.action} "
                        f"(wt={dec.target_weight_pct:.1f}%, conv={dec.conviction:.2f}, llm_calls={tracker.calls}/{budget})"
                    )

                    if dec.action == "PASS":
                        continue

                    exp_date = latest_session + timedelta(days=int(plan.expiry_sessions * 1.5))
                    if not dry_run:
                        estore.upsert_watchlist(
                            symbol=sym,
                            industry=cand.industry,
                            entry_type=plan.entry_type,
                            entry_low=plan.entry_low,
                            entry_high=plan.entry_high,
                            stop_price=float(dec.stop_price or plan.stop_price),
                            add_level=plan.add_level,
                            expires_on=exp_date,
                            conviction=dec.conviction,
                            source_tags=list(cand.sources),
                            thesis_summary=dec.thesis[:300],
                            plan=plan.model_dump(mode="json"),
                            status="watching",  # promoted to 'triggered' ONLY after RiskGuard approves the BUY
                        )

                    if dec.action == "BUY" and is_chart_entry_triggered(plan, cand.price):
                        qty = weight_to_qty(dec.target_weight_pct, book_nav, cand.price)
                        if qty > 0:
                            proposals.append(
                                OrderProposal(
                                    symbol=sym,
                                    industry=cand.industry,
                                    side="BUY",
                                    action="BUY",
                                    qty=qty,
                                    decision_price=cand.price,
                                    stop_price=float(dec.stop_price or plan.stop_price),
                                    reason=f"explorer {','.join(cand.sources)}: {dec.thesis[:100]}",
                                )
                            )
                            proposed_buy_syms.add(sym)
                            pending_journals[sym] = {
                                "industry": cand.industry,
                                "thesis": dec.thesis,
                                "invalidation": dec.invalidation,
                                "conviction": dec.conviction,
                                "source_tags": list(cand.sources),
                                "entry_plan": plan.model_dump(mode="json"),
                                "pre_event_risk_note": dec.pre_event_risk_note,
                            }

            # 7. Enforce unmodified RiskGuard (9999 limits, 25%/40% caps, 2% min starter) and create intents + planned journals
            risk_out = RiskGuard(estore.books, rg_cfg).filter_and_clip(book_id, proposals, current_prices)
            _log(f"6/8 RiskGuard: {len(risk_out.approved)} approved, {len(risk_out.rejected)} rejected")
            sim = SimBroker()
            if not dry_run:
                for p in risk_out.approved:
                    spec = sim.resolve_symbol(p.symbol)
                    estore.books.create_intent(
                        book_id,
                        target_session_date=target_session,
                        symbol=p.symbol,
                        instrument_token=spec.token,
                        industry=p.industry,
                        side=p.side,
                        action=p.action,
                        qty=p.qty,
                        decision_price=p.decision_price,
                        stop_price=p.stop_price,
                        reason=p.reason,
                    )
                    if p.side == "BUY" and p.symbol in pending_journals:
                        jd = pending_journals[p.symbol]
                        estore.set_watchlist_status(p.symbol, "triggered")
                        estore.add_journal_entry(
                            symbol=p.symbol,
                            industry=jd["industry"],
                            thesis=jd["thesis"],
                            invalidation=jd["invalidation"],
                            conviction=jd["conviction"],
                            source_tags=jd["source_tags"],
                            entry_plan=jd["entry_plan"],
                            entry_date=target_session,
                            pre_event_risk_note=jd["pre_event_risk_note"],
                            status="planned",
                        )

            # 8. Matched `rules_only` baseline (Nifty 200, full Phase 1 parity & exempt from 8-stock LLM cap)
            if run_baseline:
                _log("7/8 Running matched Nifty 200 rules_only baseline...")
            base_summary = (
                _run_matched_baseline_evening(
                    estore,
                    service,
                    base_id=base_id,
                    latest_session=latest_session,
                    target_session=target_session,
                    holidays=holidays,
                    prices_map=prices_map,
                    current_prices=current_prices,
                    settings=s,
                    hard_surveillance_symbols=hard_surv,
                    dry_run=dry_run,
                    on_progress=on_progress,
                )
                if run_baseline
                else {"skipped": True}
            )
            _log("8/8 Syncing lessons, NAV, shutdown check & digest...")

            # 9. Sync lessons, record prorated AI cost & daily NAV, and check simulation-calibrated shutdown
            tcfg = s.get("tax") or {}
            if not dry_run:
                sync_closed_trade_lessons(estore, book_id, prices_map=prices_map, bench_df=bench_df, regime=mood.mood)
                n500_px = _latest_index_close(service, yahoo_mod.NIFTY500)
                mom30_px = _latest_index_close(service, "MOMENTUM.NS")
                for bid in (book_id, base_id):
                    nav_d = compute_book_nav(estore.books, bid, current_prices, tax_cfg=tcfg)
                    estore.books.record_nav(
                        bid,
                        as_of=latest_session,
                        raw_nav=nav_d["raw_nav"],
                        modelled_nav=nav_d["modelled_nav"],
                        cash=nav_d["cash"],
                        modelled_cash=nav_d["modelled_cash"],
                        equity_value=nav_d["equity_value"],
                        bench_nifty500=n500_px,
                        bench_mom30=mom30_px,
                    )
                monthly_ai = (ecfg.get("llm_budget") or {}).get("monthly_ai_cost_rs")
                e_hist_now = estore.books.nav_history(book_id)
                start_d = e_hist_now[0]["as_of"] if e_hist_now else latest_session
                estore.record_prorated_ai_cost(start_d, latest_session, monthly_ai)

            verdict = evaluate_shutdown(
                estore,
                book_id=book_id,
                baseline_book_id=base_id,
                shutdown_cfg=ecfg.get("shutdown") or {},
                monthly_ai_cost_rs=(ecfg.get("llm_budget") or {}).get("monthly_ai_cost_rs"),
                today=latest_session,
            )
            if verdict.checkpoint_evaluated and not dry_run:
                estore.books.set_state("last_skill_checkpoint_date", str(latest_session), scope=book_id)
            if verdict.should_shutdown:
                alerts.append(f"SHUTDOWN TRIGGERED: {verdict.reason}")
                begin_closing(
                    estore,
                    book_id=book_id,
                    target_session_date=target_session,
                    current_prices=current_prices,
                    reason=verdict.reason,
                    dry_run=dry_run,
                )
                if not dry_run and not estore.books.open_qty_map(book_id):
                    finalize_if_flat(
                        estore,
                        book_id=book_id,
                        notify_fn=(lambda t, b: _dispatch_explorer_msg(t, b, s)) if notify else None,
                        uninstall_plists_fn=uninstall_explorer_schedules,
                        current_plist_label=EVENING_LABEL,
                    )

            ai_note = "AI cost included" if verdict.ai_cost_included else "AI cost not included (unset in config)"
            summary_txt = (
                f"Mood: {mood.mood} ({mood.score}) | Sectors: {', '.join(sr.sector for sr in sector_ranks[:3])} | "
                f"Researched: {researched_count} | Approved orders: {len(risk_out.approved)} | "
                f"Blocked: {len(blocked_buys)} | LLM calls: {tracker.calls} | {ai_note}"
            )
            if not dry_run:
                estore.record_run(
                    slot="evening",
                    run_date=today,
                    started_at=started_at,
                    mood=mood.model_dump(mode="json"),
                    sectors=[sr.model_dump(mode="json") for sr in sector_ranks[:12]],
                    candidates=[c.model_dump(mode="json") for c in candidates],
                    llm_calls=tracker.calls,
                    prompt_tokens=tracker.prompt_tokens,
                    completion_tokens=tracker.completion_tokens,
                    status="closing" if verdict.should_shutdown else "ok",
                    summary=summary_txt,
                )

            if notify and not dry_run:
                body = f"**Explorer Evening ({latest_session})**\n\n- {summary_txt}\n"
                if alerts:
                    body += "\n**Alerts**\n" + "\n".join(f"- {a}" for a in alerts[:10])
                _dispatch_explorer_msg(
                    f"Explorer Evening {latest_session}",
                    body,
                    s,
                    spool_on_failure=bool(alerts),
                    alert_source="explorer evening",
                )

            _log(f"Evening run complete: {summary_txt}")
            return {
                "ok": True,
                "latest_session": str(latest_session),
                "target_session": str(target_session),
                "mood": mood.model_dump(mode="json"),
                "top_sectors": [sr.sector for sr in sector_ranks[:5]],
                "researched": researched_count,
                "approved_orders": len(risk_out.approved),
                "rejected_orders": len(risk_out.rejected),
                "blocked_buys": blocked_buys,
                "baseline": base_summary,
                "shutdown": verdict.model_dump(mode="json"),
                "llm_usage": tracker.summary(),
                "alerts": alerts,
            }


# ---------- Slot 2: Pre-market check (08:30 IST) ----------

def run_premarket(
    *,
    config_path: Path | None = None,
    db_path: Path | None = None,
    lock_path: Path | None = None,
    ds: DataService | None = None,
    settings: dict[str, Any] | None = None,
    now_ist: datetime | None = None,
    dry_run: bool = False,
    notify: bool = True,
    force_window: bool = False,
    events_fetcher: Callable[[], tuple[list[ev_mod.MarketEvent], list[str]]] | None = None,
    symbol_names_override: dict[str, str] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """08:30 IST pre-market check: cancel queued buys on bad overnight news, queue NSE forced exits, trigger watchlist."""
    load_dotenv()
    ensure_ssl_cert_file()
    started_at = datetime.now(UTC)
    now_i = (now_ist or datetime.now(IST)).astimezone(IST)
    today = now_i.date()

    ecfg = load_explorer_config(config_path)
    s = _explorer_settings(settings)
    wcfg = s.get("watch") or {}

    if not force_window and not in_premarket_window(now_i):
        return {
            "ok": False,
            "skipped": True,
            "reason": f"outside pre-market window 08:15-09:10 IST (now {now_i:%H:%M} IST)",
        }

    try:
        return _run_premarket_inner(
            ecfg=ecfg, s=s, now_i=now_i, today=today, started_at=started_at,
            db_path=db_path, lock_path=lock_path, ds=ds, dry_run=dry_run, notify=notify,
            events_fetcher=events_fetcher, symbol_names_override=symbol_names_override,
            on_progress=on_progress,
        )
    except Exception as e:
        if notify and not dry_run:
            notify_failure(
                "explorer premarket",
                f"Unhandled {type(e).__name__}: {e}",
                detail=traceback.format_exc()[-1400:],
                watch_cfg=wcfg,
            )
        raise


def _run_premarket_inner(
    *,
    ecfg: dict[str, Any],
    s: dict[str, Any],
    now_i: datetime,
    today: date,
    started_at: datetime,
    db_path: Path | None,
    lock_path: Path | None,
    ds: DataService | None,
    dry_run: bool,
    notify: bool,
    events_fetcher: Callable[[], tuple[list[ev_mod.MarketEvent], list[str]]] | None,
    symbol_names_override: dict[str, str] | None,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    def _log(msg: str) -> None:
        if on_progress:
            on_progress(msg)

    _log(f"Starting Explorer pre-market check (dry_run={dry_run})...")
    estore = ExplorerStore(db_path or (ROOT / ecfg.get("db_path", "data/sandbox/explorer.db")))
    book_id, _base_id = _ensure_explorer_books(estore, ecfg)
    book = estore.books.get_book(book_id)
    if book and book["status"] in ("retired", "closing"):
        return {"ok": True, "skipped": True, "reason": f"book status={book['status']} — zero LLM calls"}

    exp_lock_p = lock_path or (ROOT / ecfg.get("lock_path", "data/sandbox/explorer.lock"))
    with explorer_lock(exp_lock_p):
        service = ds or DataService(store=estore.store)
        if events_fetcher is not None:
            raw_events, warns = events_fetcher()
        else:
            raw_events, warns = ev_mod.fetch_rss_feeds(service.http, lookback_hours=14)
            try:
                raw_events = ev_mod.fetch_nse_all_announcements(service.http, lookback_days=1) + raw_events
            except Exception as e:  # noqa: BLE001
                warns.append(f"overnight NSE announcements failed: {e}")

        # Build symbol->name & industry maps so untagged overnight RSS headlines actually match queued buys & holdings!
        sym_names: dict[str, str] = dict(symbol_names_override or {})
        sym_inds: dict[str, str] = {}
        if not sym_names:
            cached_u = estore.store.get("symbols:niftytotalmarket_ex_reit")
            if cached_u is not None and isinstance(cached_u.data, pd.DataFrame) and not cached_u.data.empty:
                for _, r in cached_u.data.iterrows():
                    sy = str(r["symbol"]).strip().upper()
                    sym_names[sy] = str(r.get("name") or sy)
                    sym_inds[sy] = str(r.get("industry") or "Unknown")
        # Always include active planned intents, holdings, and watchlist symbols even on a cold cache.
        for intent in estore.books.list_intents(book_id, statuses=["PLANNED"], session_date=today):
            sym_names.setdefault(intent["symbol"], intent["symbol"])
            sym_inds.setdefault(intent["symbol"], intent.get("industry") or "Unknown")
        for lt in estore.books.open_lots(book_id):
            sym_names.setdefault(lt["symbol"], lt["symbol"])
            sym_inds.setdefault(lt["symbol"], lt.get("industry") or "Unknown")
        active_wl = estore.active_watchlist(today=today)
        for w in active_wl:
            sym_names.setdefault(w["symbol"], w["symbol"])
            sym_inds.setdefault(w["symbol"], w.get("industry") or "Unknown")

        matched = ev_mod.match_universe_symbols(raw_events, sym_names, sym_inds)
        directed = [_infer_media_direction(ev) for ev in matched]
        deduped = ev_mod.corroborate_and_dedupe_events(directed)
        held = set(estore.books.open_qty_map(book_id).keys())
        classified = [ev_mod.classify_event_action(ev, held_symbols=held) for ev in deduped]
        if not dry_run:
            estore.upsert_events(classified)

        adverse_syms: dict[str, str] = {}
        positive_syms: dict[str, str] = {}
        forced_sell_syms: dict[str, str] = {}
        for ev in classified:
            if ev.action == "forced_sell":
                for sym in ev.symbols:
                    forced_sell_syms[sym.upper()] = ev.title[:120]
            confirmed = ev.is_official or len(set(ev.corroborating_publishers)) >= 2
            if confirmed and ev.direction == "negative":
                for sym in ev.symbols:
                    adverse_syms[sym.upper()] = ev.title[:120]
            elif confirmed and ev.direction == "positive" and ev.action in ("research", "policy_rerank"):
                for sym in ev.symbols:
                    positive_syms[sym.upper()] = ev.title[:120]

        cancelled_buys: list[str] = []
        for intent in estore.books.list_intents(book_id, statuses=["PLANNED"], session_date=today):
            if intent["side"] == "BUY" and intent["symbol"] in adverse_syms:
                why_cancel = f"pre-market bad news: {adverse_syms[intent['symbol']]}"
                if not dry_run:
                    estore.books.update_intent(intent["id"], status="CANCELLED", reason=why_cancel)
                    estore.cancel_planned_journal(intent["symbol"], why_cancel)
                cancelled_buys.append(intent["symbol"])

        queued_exits: list[str] = []
        sim = SimBroker()
        existing_sells = {
            i["symbol"]
            for i in estore.books.list_intents(book_id, statuses=["PLANNED", "DEFERRED"], session_date=today)
            if i["side"] == "SELL"
        }
        for sym, why in forced_sell_syms.items():
            if sym in held and sym not in existing_sells:
                qty = estore.books.open_qty_map(book_id).get(sym, 0)
                if qty > 0 and not dry_run:
                    lots = estore.books.open_lots(book_id, sym)
                    spec = sim.resolve_symbol(sym)
                    estore.books.create_intent(
                        book_id,
                        target_session_date=today,
                        symbol=sym,
                        instrument_token=spec.token,
                        industry=lots[0]["industry"] if lots else "Unknown",
                        side="SELL",
                        action="EXIT",
                        qty=qty,
                        decision_price=float(lots[-1]["buy_price"]) if lots else 1.0,
                        reason=f"pre-market NSE forced exit: {why}",
                    )
                queued_exits.append(sym)

        # Promote already-researched active watchlist symbols with confirmed positive overnight catalyst
        added_watchlist_buys: list[str] = []
        existing_buys = {
            i["symbol"]
            for i in estore.books.list_intents(book_id, statuses=["PLANNED"], session_date=today)
            if i["side"] == "BUY"
        }
        rg_cfg = dict(ecfg.get("risk_guard") or {})
        min_pos_pct = float(rg_cfg.get("min_position_pct", 2.0))
        max_pos_pct = float(rg_cfg.get("max_position_pct", 25.0))
        ev_mood = _latest_evening_mood(estore)
        wl_props: list[OrderProposal] = []
        wl_prices: dict[str, float] = {}
        wl_by_sym: dict[str, dict[str, Any]] = {}
        for w in active_wl:
            wsym = w["symbol"]
            if wsym in held or wsym in existing_buys or wsym in adverse_syms or wsym not in positive_syms:
                continue
            ref_px = 0.0
            c_ent = estore.store.get(f"prices:{wsym}")
            if c_ent and isinstance(c_ent.data, pd.DataFrame) and not c_ent.data.empty:
                ref_px = float(c_ent.data["Close"].iloc[-1])
            elif w.get("entry_low"):
                ref_px = float(w["entry_low"])
            if ref_px <= 0:
                continue
            # Honor non-buy_now chart triggers (breakout/pullback); confirmed overnight catalyst can promote buy_now WATCH.
            wplan_raw = w.get("plan") or {}
            if wplan_raw and w.get("entry_type") not in (None, "", "buy_now"):
                try:
                    wplan = ChartPlan.model_validate(wplan_raw)
                    if not is_chart_entry_triggered(wplan, ref_px):
                        continue
                except Exception:  # noqa: BLE001
                    pass
            wl_prices[wsym] = ref_px
            pf = estore.books.portfolio_dict(book_id, wl_prices, today=today)
            wt = _conviction_to_weight_pct(
                float(w.get("conviction") or 0.5), min_pct=min_pos_pct, max_pct=max_pos_pct, mood=ev_mood
            )
            qty = weight_to_qty(wt, float(pf["capital"]), ref_px)
            if qty > 0:
                wl_props.append(
                    OrderProposal(
                        symbol=wsym,
                        industry=w.get("industry") or "Unknown",
                        side="BUY",
                        action="BUY",
                        qty=qty,
                        decision_price=ref_px,
                        stop_price=float(w.get("stop_price") or ref_px * 0.88),
                        reason=f"pre-market watchlist catalyst: {positive_syms[wsym][:90]}",
                    )
                )
                wl_by_sym[wsym] = w
        if wl_props:
            approved_wl = _filter_proposals_with_planned_room(
                estore, book_id, wl_props, wl_prices, rg_cfg, session_date=today
            )
            for p in approved_wl:
                added_watchlist_buys.append(p.symbol)
                if not dry_run:
                    spec = sim.resolve_symbol(p.symbol)
                    estore.books.create_intent(
                        book_id,
                        target_session_date=today,
                        symbol=p.symbol,
                        instrument_token=spec.token,
                        industry=p.industry,
                        side="BUY",
                        action="BUY",
                        qty=p.qty,
                        decision_price=p.decision_price,
                        stop_price=p.stop_price,
                        reason=p.reason,
                    )
                    w = wl_by_sym[p.symbol]
                    estore.set_watchlist_status(p.symbol, "triggered")
                    estore.add_journal_entry(
                        symbol=p.symbol,
                        industry=p.industry,
                        thesis=w.get("thesis_summary") or p.reason,
                        invalidation=f"weekly close below Rs {p.stop_price or 0:,.2f}",
                        conviction=float(w.get("conviction") or 0.5),
                        source_tags=list(w.get("source_tags") or ["premarket_watchlist"]),
                        entry_plan=w.get("plan") or {},
                        entry_date=today,
                        status="planned",
                    )

        if not dry_run:
            estore.record_run(
                slot="premarket",
                run_date=today,
                started_at=started_at,
                status="ok",
                summary=(
                    f"cancelled_buys={len(cancelled_buys)}, queued_exits={len(queued_exits)}, "
                    f"added_watchlist_buys={len(added_watchlist_buys)}"
                ),
            )
            if notify and (cancelled_buys or queued_exits or added_watchlist_buys):
                body = (
                    f"**Explorer Pre-Market ({today})**\n\n"
                    f"- Cancelled buys: {', '.join(cancelled_buys) or 'none'}\n"
                    f"- Queued NSE forced exits: {', '.join(queued_exits) or 'none'}\n"
                    f"- Added watchlist buys: {', '.join(added_watchlist_buys) or 'none'}"
                )
                _dispatch_explorer_msg(
                    f"Explorer Pre-Market {today}", body, s, spool_on_failure=True, alert_source="explorer premarket"
                )
        _log(
            f"Pre-market complete: cancelled_buys={len(cancelled_buys)}, "
            f"queued_exits={len(queued_exits)}, added_watchlist_buys={len(added_watchlist_buys)}"
        )
        return {
            "ok": True,
            "cancelled_buys": cancelled_buys,
            "queued_exits": queued_exits,
            "added_watchlist_buys": added_watchlist_buys,
            "warnings": warns,
        }


# ---------- Slot 3: Execution & intraday ticks (09:33 / 11:03 / 14:03 IST) ----------

def run_execute(
    *,
    config_path: Path | None = None,
    db_path: Path | None = None,
    lock_path: Path | None = None,
    ds: DataService | None = None,
    settings: dict[str, Any] | None = None,
    now_ist: datetime | None = None,
    dry_run: bool = False,
    notify: bool = True,
    force_window: bool = False,
    quotes_override: dict[str, LiveQuote] | None = None,
    prev_closes_override: dict[str, float] | None = None,
    price_bands_override: dict[str, dict[str, Any]] | None = None,
    intraday_events_fetcher: Callable[[], list[ev_mod.MarketEvent]] | None = None,
    uninstall_plists_fn: Callable[[str | None], Any] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """09:33 / 11:03 / 14:03 IST tick: serial 1m quotes, pre-Trader sell/circuit deferral, shared baseline fills, shutdown."""
    load_dotenv()
    ensure_ssl_cert_file()
    started_at = datetime.now(UTC)
    now_i = (now_ist or datetime.now(IST)).astimezone(IST)
    today = now_i.date()

    ecfg = load_explorer_config(config_path)
    s = _explorer_settings(settings)
    wcfg = s.get("watch") or {}
    holidays = parse_holidays(s.get("kernel") or s.get("swarm") or {})

    if not force_window and not in_execute_window(now_i, holidays):
        return {
            "ok": False,
            "skipped": True,
            "reason": f"outside execution window 09:20-15:15 IST / holiday ({now_i:%Y-%m-%d %H:%M} IST)",
        }

    try:
        return _run_execute_inner(
            ecfg=ecfg, s=s, holidays=holidays, now_i=now_i, today=today, started_at=started_at,
            db_path=db_path, lock_path=lock_path, ds=ds, dry_run=dry_run, notify=notify,
            force_window=force_window, quotes_override=quotes_override,
            prev_closes_override=prev_closes_override, price_bands_override=price_bands_override,
            intraday_events_fetcher=intraday_events_fetcher, uninstall_plists_fn=uninstall_plists_fn,
            on_progress=on_progress,
        )
    except Exception as e:
        if notify and not dry_run:
            notify_failure(
                "explorer execute",
                f"Unhandled {type(e).__name__}: {e}",
                detail=traceback.format_exc()[-1400:],
                watch_cfg=wcfg,
            )
        raise


def _run_execute_inner(
    *,
    ecfg: dict[str, Any],
    s: dict[str, Any],
    holidays: set[date],
    now_i: datetime,
    today: date,
    started_at: datetime,
    db_path: Path | None,
    lock_path: Path | None,
    ds: DataService | None,
    dry_run: bool,
    notify: bool,
    force_window: bool,
    quotes_override: dict[str, LiveQuote] | None,
    prev_closes_override: dict[str, float] | None,
    price_bands_override: dict[str, dict[str, Any]] | None,
    intraday_events_fetcher: Callable[[], list[ev_mod.MarketEvent]] | None,
    uninstall_plists_fn: Callable[[str | None], Any] | None,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    def _log(msg: str) -> None:
        if on_progress:
            on_progress(msg)

    _log(f"Starting Explorer execute tick ({now_i:%H:%M} IST, dry_run={dry_run})...")
    estore = ExplorerStore(db_path or (ROOT / ecfg.get("db_path", "data/sandbox/explorer.db")))
    book_id, base_id = _ensure_explorer_books(estore, ecfg)
    book = estore.books.get_book(book_id)
    if book and book["status"] == "retired":
        return {"ok": True, "skipped": True, "reason": "book retired — zero orders, zero LLM calls"}

    exp_lock_p = lock_path or (ROOT / ecfg.get("lock_path", "data/sandbox/explorer.lock"))
    with explorer_lock(exp_lock_p):
        service = ds or DataService(store=estore.store)
        alerts: list[str] = []
        is_intraday_retry = (now_i.hour, now_i.minute) >= (10, 45)
        policy_today = ev_mod.is_major_policy_day(today)
        is_policy_1403 = bool(policy_today and now_i.hour >= 13 and book and book["status"] == "active")

        # 1. On 11:03 / 14:03 ticks: sell-only check for deterministic company NSE governance vetoes (0 LLM calls!)
        if is_intraday_retry:
            held_map = estore.books.open_qty_map(book_id)
            if held_map:
                if intraday_events_fetcher is not None:
                    intra_evs = intraday_events_fetcher()
                else:
                    try:
                        intra_evs = ev_mod.fetch_nse_all_announcements(service.http, lookback_days=1)
                    except Exception:  # noqa: BLE001
                        intra_evs = []
                sim_r = SimBroker()
                existing_sells = {
                    i["symbol"]
                    for i in estore.books.list_intents(book_id, statuses=["PLANNED", "DEFERRED"], session_date=today)
                    if i["side"] == "SELL"
                }
                for raw_ev in intra_evs:
                    cev = ev_mod.classify_event_action(raw_ev, held_symbols=set(held_map.keys()))
                    if cev.action == "forced_sell" and cev.source_kind == "nse_company_filing":
                        for sym in cev.symbols[:1]:
                            if sym in held_map and sym not in existing_sells:
                                lots = estore.books.open_lots(book_id, sym)
                                if not dry_run:
                                    spec = sim_r.resolve_symbol(sym)
                                    estore.books.create_intent(
                                        book_id,
                                        target_session_date=today,
                                        symbol=sym,
                                        instrument_token=spec.token,
                                        industry=lots[0]["industry"] if lots else "Unknown",
                                        side="SELL",
                                        action="EXIT",
                                        qty=int(held_map[sym]),
                                        decision_price=float(lots[-1]["buy_price"]) if lots else 1.0,
                                        reason=f"intraday NSE forced sell: {cev.title[:100]}",
                                    )
                                existing_sells.add(sym)
                                alerts.append(f"INTRADAY FORCED SELL queued for {sym}: {cev.title[:80]}")

        # 2. On 14:03 Budget / RBI policy days: re-rank sectors from live policy events & promote researched watchlist buys
        policy_buys_queued: list[str] = []
        policy_quotes: dict[str, LiveQuote] = {}
        pcfg = ecfg.get("pricing") or {}
        if is_policy_1403:
            wl = estore.active_watchlist(today=today)
            if wl:
                policy_evs: list[ev_mod.MarketEvent] = []
                if intraday_events_fetcher is not None:
                    policy_evs = intraday_events_fetcher()
                elif hasattr(service, "http"):
                    policy_evs, _pw = ev_mod.fetch_rss_feeds(
                        service.http, feed_keys=["rbi_press", "et_economy", "mint_markets"], lookback_hours=6
                    )
                # Map live policy RSS headlines to symbols & sectors (NEVER fall back to yesterday's top 5 sectors!).
                p_sym_names: dict[str, str] = {}
                p_sym_inds: dict[str, str] = {}
                cached_u = estore.store.get("symbols:niftytotalmarket_ex_reit")
                if cached_u is not None and isinstance(cached_u.data, pd.DataFrame) and not cached_u.data.empty:
                    for _, r in cached_u.data.iterrows():
                        sy = str(r["symbol"]).strip().upper()
                        p_sym_names[sy] = str(r.get("name") or sy)
                        p_sym_inds[sy] = str(r.get("industry") or "Unknown")
                for w in wl:
                    p_sym_names.setdefault(w["symbol"], w["symbol"])
                    p_sym_inds.setdefault(w["symbol"], w.get("industry") or "Unknown")
                known_p_secs = {v for v in p_sym_inds.values() if v and v != "Unknown"}
                policy_evs = ev_mod.match_universe_symbols(policy_evs, p_sym_names, p_sym_inds)
                policy_evs = _match_policy_sectors(policy_evs, known_p_secs)
                policy_evs = [_infer_media_direction(ev) for ev in policy_evs]

                boosted_secs = {
                    sec
                    for ev in policy_evs
                    if ev.direction == "positive"
                    for sec in ev.sectors
                }
                if boosted_secs:
                    rg_cfg_p = dict(ecfg.get("risk_guard") or {})
                    ev_mood = _latest_evening_mood(estore)
                    held_now = set(estore.books.open_qty_map(book_id).keys())
                    existing_buys = {
                        i["symbol"]
                        for i in estore.books.list_intents(book_id, statuses=["PLANNED"], session_date=today)
                        if i["side"] == "BUY"
                    }
                    eligible_wl = [
                        w
                        for w in wl
                        if w["symbol"] not in held_now
                        and w["symbol"] not in existing_buys
                        and w.get("industry") in boosted_secs
                    ]
                    # Fetch live 1m quotes for eligible policy candidates when quotes_override isn't provided,
                    # so decision_price is live LTP (or cached EOD close), NEVER entry_high (which stretches max_gap_pct!).
                    if eligible_wl and quotes_override is None:
                        policy_quotes = fetch_serial_1m_quotes(
                            [w["symbol"] for w in eligible_wl],
                            now_ist=now_i,
                            max_age_minutes=float(pcfg.get("max_bar_age_minutes", 5.0)),
                            min_completed_bars=int(pcfg.get("min_completed_bars", 5)),
                            timeout_s=float(pcfg.get("per_symbol_timeout_s", 15.0)),
                            retries=int(pcfg.get("retries", 2)),
                            on_progress=on_progress,
                        )
                    q_src = quotes_override if quotes_override is not None else policy_quotes
                    p_props: list[OrderProposal] = []
                    p_prices: dict[str, float] = {}
                    wl_lookup: dict[str, dict[str, Any]] = {}
                    for w in eligible_wl:
                        wsym = w["symbol"]
                        ref_px = 0.0
                        if q_src and wsym in q_src and q_src[wsym].fresh and q_src[wsym].ltp:
                            ref_px = float(q_src[wsym].ltp)
                        else:
                            c_ent = estore.store.get(f"prices:{wsym}")
                            if c_ent and isinstance(c_ent.data, pd.DataFrame) and not c_ent.data.empty:
                                ref_px = float(c_ent.data["Close"].iloc[-1])
                        if ref_px <= 0:
                            continue
                        # Verify price lies within the researched watchlist range [entry_low, entry_high].
                        elo = float(w.get("entry_low") or 0.0)
                        ehi = float(w.get("entry_high") or 0.0)
                        if elo > 0 and ehi >= elo and not (elo <= ref_px <= ehi):
                            continue
                        p_prices[wsym] = ref_px
                        pf = estore.books.portfolio_dict(book_id, p_prices, today=today)
                        wt = _conviction_to_weight_pct(
                            float(w.get("conviction") or 0.5),
                            min_pct=float(rg_cfg_p.get("min_position_pct", 2.0)),
                            max_pct=float(rg_cfg_p.get("max_position_pct", 25.0)),
                            mood=ev_mood,
                        )
                        qty = weight_to_qty(wt, float(pf["capital"]), ref_px)
                        if qty > 0:
                            p_props.append(
                                OrderProposal(
                                    symbol=wsym,
                                    industry=w.get("industry") or "Unknown",
                                    side="BUY",
                                    action="BUY",
                                    qty=qty,
                                    decision_price=ref_px,
                                    stop_price=float(w.get("stop_price") or ref_px * 0.88),
                                    reason=f"policy-day ({policy_today.kind}) watchlist buy",
                                )
                            )
                            wl_lookup[wsym] = w
                    if p_props:
                        approved_p = _filter_proposals_with_planned_room(
                            estore, book_id, p_props, p_prices, rg_cfg_p, session_date=today
                        )
                        sim_p = SimBroker()
                        for p in approved_p:
                            policy_buys_queued.append(p.symbol)
                            if not dry_run:
                                spec = sim_p.resolve_symbol(p.symbol)
                                estore.books.create_intent(
                                    book_id,
                                    target_session_date=today,
                                    symbol=p.symbol,
                                    instrument_token=spec.token,
                                    industry=p.industry,
                                    side="BUY",
                                    action="BUY",
                                    qty=p.qty,
                                    decision_price=p.decision_price,
                                    stop_price=p.stop_price,
                                    reason=p.reason,
                                )
                                w = wl_lookup[p.symbol]
                                estore.set_watchlist_status(p.symbol, "triggered")
                                estore.add_journal_entry(
                                    symbol=p.symbol,
                                    industry=p.industry,
                                    thesis=w.get("thesis_summary") or p.reason,
                                    invalidation=f"weekly close below Rs {p.stop_price or 0:,.2f}",
                                    conviction=float(w.get("conviction") or 0.5),
                                    source_tags=list(w.get("source_tags") or [policy_today.kind]),
                                    entry_plan=w.get("plan") or {},
                                    entry_date=today,
                                    pre_event_risk_note=f"Same-day policy action: {policy_today.title}",
                                    status="planned",
                                )
                alerts.append(
                    f"Policy day ({policy_today.title}): queued {len(policy_buys_queued)} researched watchlist buy(s)"
                    + ("" if boosted_secs else " (no sectors with verified positive policy flow)")
                )

        # 3. Collect all symbols needed across Explorer and matched rules_only baseline; fetch 1m quotes SERIALLY
        needed_syms: set[str] = set()
        for bid in (book_id, base_id):
            for intent in estore.books.list_intents(bid, statuses=["PLANNED"], session_date=today):
                needed_syms.add(intent["symbol"])

        if quotes_override is not None:
            quotes = dict(quotes_override)
        elif needed_syms:
            missing_q = sorted(needed_syms - set(policy_quotes))
            quotes = dict(policy_quotes)
            if missing_q:
                _log(f"Fetching serial 1m Yahoo quotes for {len(missing_q)} symbol(s)...")
                quotes.update(
                    fetch_serial_1m_quotes(
                        missing_q,
                        now_ist=now_i,
                        max_age_minutes=float(pcfg.get("max_bar_age_minutes", 5.0)),
                        min_completed_bars=int(pcfg.get("min_completed_bars", 5)),
                        timeout_s=float(pcfg.get("per_symbol_timeout_s", 15.0)),
                        retries=int(pcfg.get("retries", 2)),
                        on_progress=on_progress,
                    )
                )
        else:
            quotes = {}

        shared_ltps = {sym: float(q.ltp) for sym, q in quotes.items() if q.fresh and q.ltp is not None}

        if price_bands_override is not None:
            bands_map = price_bands_override
        elif needed_syms:
            b_env = service.price_bands()
            bands_map = b_env.data if (b_env.ok and isinstance(b_env.data, dict)) else {}
        else:
            bands_map = {}

        if prev_closes_override is not None:
            prev_closes = prev_closes_override
        else:
            prev_closes = {}
            for sym in needed_syms:
                c_ent = estore.store.get(f"prices:{sym}")
                if c_ent and isinstance(c_ent.data, pd.DataFrame) and not c_ent.data.empty:
                    prev_closes[sym] = float(c_ent.data["Close"].iloc[-1])

        # 4. Execute Explorer + matched baseline on IDENTICAL shared_ltps, with pre-Trader sell deferral!
        tcfg = s.get("tax") or {}
        rg_cfg = dict(ecfg.get("risk_guard") or {})
        iso_kcfg = isolate_kernel_settings(s)["kernel"]

        exec_results: dict[str, Any] = {}
        deferred_notes: list[str] = []
        for bid, cfg_used in ((book_id, rg_cfg), (base_id, iso_kcfg)):
            b_row = estore.books.get_book(bid)
            if not b_row or b_row["status"] == "retired":
                continue

            deferred_ids, d_notes = defer_unexecutable_sells(
                estore.books,
                bid,
                session_date=today,
                quotes=quotes,
                prev_closes=prev_closes,
                price_bands=bands_map,
                dry_run=dry_run,
            )
            deferred_notes.extend(d_notes)

            lots_seed: dict[str, tuple[int, float]] = {}
            for lt in estore.books.open_lots(bid):
                sym = lt["symbol"]
                qp, ap = lots_seed.get(sym, (0, 0.0))
                qn = qp + int(lt["remaining_qty"])
                an = (qp * ap + int(lt["remaining_qty"]) * float(lt["buy_price"])) / max(qn, 1)
                lots_seed[sym] = (qn, an)

            sim_brk = SimBroker(
                initial_cash=float(b_row["cash"]),
                brokerage_per_order=float(cfg_used.get("flat_brokerage_rs", 20.0)),
                price_fn=shared_ltps.get,
                market_open=True,
                existing_holdings=lots_seed,
            )
            try:
                tr_sum = Trader(estore.books, sim_brk, kernel_cfg=cfg_used, tax_cfg=tcfg).execute_book(
                    bid,
                    now_ist=now_i,
                    dry_run=dry_run,
                    holidays=holidays,
                    shared_ltps=shared_ltps,
                    force_window=force_window,
                )
            finally:
                restore_deferred_sells(estore.books, deferred_ids, dry_run=dry_run)

            exec_results[bid] = tr_sum.model_dump(mode="json")
            _log(
                f"Executed {bid}: {tr_sum.filled_buys} buy(s), {tr_sum.filled_sells} sell(s), "
                f"{tr_sum.skipped_buys} skipped, {len(d_notes)} deferred sell(s)"
            )

        # 5. Reconcile Explorer journal states: promote filled `planned -> open`, cancel unfilled/expired, close exited!
        if not dry_run:
            open_qty_now = estore.books.open_qty_map(book_id)
            for intent in estore.books.list_intents(book_id, statuses=["COMPLETE"], session_date=today):
                if intent["side"] == "BUY":
                    fill_px = float(intent.get("fill_price") or shared_ltps.get(intent["symbol"]) or intent["decision_price"])
                    estore.promote_planned_journal(intent["symbol"], today, fill_px, int(intent["qty"]))
            for intent in estore.books.list_intents(
                book_id, statuses=["CANCELLED", "SKIPPED", "EXPIRED", "REJECTED"], session_date=today
            ):
                if intent["side"] == "BUY" and intent["symbol"] not in open_qty_now:
                    estore.cancel_planned_journal(intent["symbol"], intent.get("reason") or intent["status"])
            # Also clean up orphaned `planned` journals whose earlier-session BUY intent was EXPIRED by Trader!
            active_planned_syms = {
                i["symbol"]
                for i in estore.books.list_intents(book_id, statuses=["PLANNED", "SUBMITTED", "DEFERRED"])
                if i["side"] == "BUY"
            }
            for pj in estore.list_journal(status="planned", limit=100):
                psym = pj["symbol"]
                ed = pj.get("entry_date")
                if ed and ed <= today and psym not in active_planned_syms and psym not in open_qty_now:
                    estore.cancel_planned_journal(psym, f"expired/unfilled before {today}")
            for j in estore.list_journal(status="open", limit=100):
                sym = j["symbol"]
                if j.get("counterfactual_entry_px") is None and sym in shared_ltps:
                    estore.stamp_counterfactual(sym, shared_ltps[sym], open_qty_now.get(sym, 0))
                if sym not in open_qty_now and j.get("entry_date") and j["entry_date"] <= today:
                    estore.close_journal_for_symbol(sym, today, "position closed")

        # 6. Complete Stage 2 of shutdown (`closing -> retired`) ONLY when open_lots == 0!
        retired_now = finalize_if_flat(
            estore,
            book_id=book_id,
            notify_fn=(lambda t, b: _dispatch_explorer_msg(t, b, s, spool_on_failure=True, alert_source="explorer shutdown"))
            if notify
            else None,
            uninstall_plists_fn=uninstall_plists_fn or uninstall_explorer_schedules,
            current_plist_label=EXECUTE_LABEL,
            dry_run=dry_run,
        )

        # 7. Notify on fills / skips / deferred sells / intraday alerts, or flush spooled alerts on quiet online ticks
        e_res = exec_results.get(book_id) or {}
        had_activity = bool(
            e_res.get("filled_buys")
            or e_res.get("filled_sells")
            or e_res.get("skipped_buys")
            or e_res.get("rejected")
            or deferred_notes
            or alerts
            or policy_buys_queued
        )
        if not dry_run:
            estore.record_run(
                slot="execute",
                run_date=today,
                started_at=started_at,
                status="retired" if retired_now else "ok",
                summary=f"ltps={len(shared_ltps)}, deferred_sells={len(deferred_notes)}, retired={retired_now}",
            )
            if notify and had_activity and not retired_now:
                lines = [
                    f"- Explorer fills: {e_res.get('filled_buys', 0)} buy(s), {e_res.get('filled_sells', 0)} sell(s), "
                    f"{e_res.get('skipped_buys', 0)} skipped",
                ]
                if deferred_notes:
                    lines.append(f"- Deferred sells (retry next slot): {len(deferred_notes)}")
                if alerts:
                    lines += [f"- Alert: {a}" for a in alerts[:6]]
                _dispatch_explorer_msg(
                    f"Explorer Execute ({today} {now_i:%H:%M} IST)",
                    f"**Explorer Execute ({today} {now_i:%H:%M} IST)**\n\n" + "\n".join(lines),
                    s,
                    spool_on_failure=bool(alerts or deferred_notes),
                    alert_source="explorer execute",
                )
            elif notify and not had_activity:
                flush_failed_alerts()

        return {
            "ok": True,
            "as_of": str(today),
            "ltps_fetched": len(shared_ltps),
            "policy_buys_queued": policy_buys_queued,
            "deferred_sells": deferred_notes,
            "books": exec_results,
            "retired_now": retired_now,
            "alerts": alerts,
        }
