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
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from niveshak.agents.graph import Pipeline
from niveshak.agents.llm import LLMBudgetExceeded, ensure_ssl_cert_file, track_llm_usage
from niveshak.broker import SimBroker
from niveshak.config import ROOT, get_settings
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
from niveshak.models import InvestmentMemo
from niveshak.research.timeline import check_data_freshness
from niveshak.watch.notify import dispatch_markdown, load_dotenv
from sandbox.explorer.agent import decide_candidate, review_holding_thesis, weight_to_qty
from sandbox.explorer.chart import EntryType, analyze_chart, build_chart_plan, is_chart_entry_triggered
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
    rcfg["latest_facts"] = True  # Explorer ALWAYS enables timeline + sanitization + fail-closed research
    s["research"] = rcfg
    s["reports_dir"] = str(ROOT / "data" / "sandbox" / "explorer_reports")
    return s


def _ensure_explorer_books(estore: ExplorerStore, ecfg: dict[str, Any]) -> tuple[str, str]:
    cap = float(ecfg.get("capital", 500_000.0))
    book_id = str(ecfg.get("book_id", "sandbox_explorer"))
    base_id = str(ecfg.get("baseline_book_id", "sandbox_rules_baseline"))
    estore.books.ensure_book(book_id, kind="sim", strategy_id="explorer_v1", initial_capital=cap)
    estore.books.ensure_book(base_id, kind="sim", strategy_id="rules_momentum_v2", initial_capital=cap)
    return book_id, base_id


def _dispatch_explorer_msg(title: str, body: str, settings: dict[str, Any]) -> dict[str, tuple[bool, str]]:
    wcfg = dict(settings.get("watch") or {})
    ch = dict(wcfg.get("channels") or {})
    ch.setdefault("telegram", True)
    wcfg["channels"] = ch
    return dispatch_markdown(title, body, wcfg)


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
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run cloned `rules_only` (Nifty 200) inside explorer.db — EXEMPT from Explorer's 8-stock LLM cap."""
    iso = isolate_kernel_settings(settings)
    kcfg = iso["kernel"]
    pcfg = iso["portfolio"]
    tcfg = iso["tax"]
    bs = estore.books

    def _corp_act(sym: str) -> list[dict[str, Any]]:
        if hasattr(ds, "corporate_actions"):
            env = ds.corporate_actions(sym)
            if env.ok and isinstance(env.data, list):
                return list(env.data)
        return []

    # Evaluate stops for baseline open holdings
    stop_rep = evaluate_explorer_stops(
        bs,
        base_id,
        latest_session=latest_session,
        prices_map=prices_map,
        holidays=holidays,
        stop_cadence="weekly",
        announcements_fn=lambda s: (ds.announcements(s).data or []) if ds.announcements(s).ok else [],
        corp_actions_fn=_corp_act,
        dry_run=dry_run,
    )
    exits = list(stop_rep.exits)
    exit_syms = {p.symbol for p in exits}

    cadence = str(kcfg.get("rebalance_cadence", "monthly"))
    period_key = _rebalance_period_key(latest_session, cadence)
    rebal_due = bs.get_state("last_rebalance_period", scope=base_id) != period_key

    buys_and_trims: list[OrderProposal] = []
    finalists_count = 0
    if rebal_due:
        n200_syms = ds.index_members("nifty200")
        held_syms = sorted(bs.open_qty_map(base_id).keys())
        mom_rows: dict[str, float] = {}
        for sym in n200_syms:
            df = prices_map.get(sym)
            if df is not None and len(df) >= 254:
                c = df["Close"]
                mom_rows[sym] = float((c.iloc[-22] / c.iloc[-253] - 1.0) * 100.0)
        mom_ser = pd.Series(mom_rows, dtype=float)
        finalists, _ = prefilter_by_momentum(n200_syms, mom_ser, mom_ser, cutoff_pct=75.0, must_include=held_syms)
        finalists_count = len(finalists)
        # Deterministic Screener scan across ALL ~49 finalists (llm=False; never capped at 8!)
        rows, _fails = run_universe_scan(
            finalists,
            ds=ds,
            capital=float(kcfg.get("capital", 500_000.0)),
            llm=False,
            research_buys=False,
            reports_dir=ROOT / "data" / "sandbox" / "baseline_reports",
            persist_shared_state=False,
            settings=iso,
        )
        memos: list[InvestmentMemo] = [m for m, _ in rows]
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
                swarm_cfg=kcfg,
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
    deep_research_fn: Callable[[str], dict[str, Any]] | None = None,
    run_baseline: bool = True,
) -> dict[str, Any]:
    """21:00 IST evening pipeline: events -> mood -> 748-stock sectors -> candidates -> research -> chart -> risk -> journal."""
    load_dotenv()
    ensure_ssl_cert_file()
    started_at = datetime.now(UTC)
    now_i = (now_ist or datetime.now(IST)).astimezone(IST)
    today = now_i.date()

    ecfg = load_explorer_config(config_path)
    s = _explorer_settings(settings)
    holidays = parse_holidays(s.get("kernel") or s.get("swarm") or {})

    if not force_window and not in_evening_window(now_i):
        return {
            "ok": False,
            "skipped": True,
            "reason": f"outside evening window (blocked 08:30-16:30 IST; now {now_i:%H:%M} IST)",
        }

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

        # In `closing` state: ZERO LLM calls, ZERO buys, ensure all open lots have SELL intents queued
        if book and book["status"] == "closing":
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

        with track_llm_usage(budget_calls=budget if use_llm else 0) as tracker:
            # 1. Load ~748-stock Nifty Total Market universe (excluding 3 REITs/InvITs)
            if universe_override is not None:
                uni_df = universe_override.copy()
            else:
                uni_env = service.nifty_total_market(exclude_reits=True)
                uni_df = uni_env.data.copy() if uni_env.ok else pd.DataFrame(columns=["symbol", "name", "industry", "series"])

            sym_names = {str(r["symbol"]).upper(): str(r.get("name") or "") for _, r in uni_df.iterrows()}
            sym_inds = {str(r["symbol"]).upper(): str(r.get("industry") or "Unknown") for _, r in uni_df.iterrows()}
            known_sectors = sorted({v for v in sym_inds.values() if v and v != "Unknown"})

            # 2. Update EOD prices via NSE bulk bhavcopy + chunked yf.download
            if eod_prices_override is not None:
                prices_map = dict(eod_prices_override)
            else:
                bc_env = service.bhavcopy()
                bhav_df = bc_env.data if (bc_env.ok and isinstance(bc_env.data, pd.DataFrame)) else None
                cached_p: dict[str, pd.DataFrame] = {}
                for sym in uni_df["symbol"].tolist():
                    c_entry = estore.store.get(f"prices:{sym}")
                    if c_entry and isinstance(c_entry.data, pd.DataFrame) and len(c_entry.data) >= 60:
                        cached_p[sym] = c_entry.data
                prices_map = update_universe_eod_prices(
                    uni_df["symbol"].tolist(), cached_p, bhavcopy_df=bhav_df, fetch_missing=True
                )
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

            bench_env = service.index_prices(yahoo_mod.NIFTY500)
            bench_df = bench_env.data if (bench_env.ok and isinstance(bench_env.data, pd.DataFrame)) else None
            latest_session = (
                bench_df.index[-1].date()
                if bench_df is not None and not bench_df.empty
                else max((df.index[-1].date() for df in prices_map.values() if not df.empty), default=today)
            )
            target_session = next_trading_day(latest_session, holidays)

            # 3. Fetch, wire-dedupe, match, tag & classify events
            if events_fetcher is not None:
                raw_events, ev_warns = events_fetcher()
            else:
                raw_events, ev_warns = ev_mod.fetch_rss_feeds(service.http, lookback_hours=48)
                try:
                    raw_events = ev_mod.fetch_nse_all_announcements(service.http, lookback_days=2) + raw_events
                except Exception as e:  # noqa: BLE001
                    ev_warns.append(f"NSE all-company announcements failed: {e}")
            alerts.extend(ev_warns[:5])

            matched = ev_mod.match_universe_symbols(raw_events, sym_names, sym_inds)
            deduped = ev_mod.corroborate_and_dedupe_events(matched)
            if use_llm and deduped:
                try:
                    deduped, tag_warns = ev_mod.tag_events_with_llm(
                        deduped,
                        known_sectors=known_sectors,
                        known_symbols=set(sym_names.keys()),
                        model=s["llm"]["quick_model"],
                        llm_cfg=s["llm"],
                    )
                    alerts.extend(tag_warns)
                except LLMBudgetExceeded as e:
                    alerts.append(str(e))
                    use_llm = False

            held_set = set(estore.books.open_qty_map(book_id).keys())
            surv_env = service.surveillance() if eod_prices_override is None else None
            surv_map = surv_env.data if (surv_env and surv_env.ok and isinstance(surv_env.data, dict)) else {}
            bands_env = service.price_bands() if eod_prices_override is None else None
            bands_map = bands_env.data if (bands_env and bands_env.ok and isinstance(bands_env.data, dict)) else {}
            hard_surv = {sym for sym, info in surv_map.items() if nse_mod.is_hard_surveillance(info)}

            classified = [
                ev_mod.classify_event_action(ev, held_symbols=held_set, hard_surveillance_symbols=hard_surv)
                for ev in deduped
            ]
            if not dry_run:
                estore.upsert_events(classified)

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
            vix_val = _latest_index_close(service, "^INDIAVIX") if eod_prices_override is None else None
            fii_net = dii_net = None
            if eod_prices_override is None and hasattr(service, "fii_dii"):
                fd_env = service.fii_dii()
                if fd_env.ok and isinstance(fd_env.data, dict):
                    fii_net = fd_env.data.get("fii_5d_net_cr") or fd_env.data.get("fii_net_cr")
                    dii_net = fd_env.data.get("dii_5d_net_cr") or fd_env.data.get("dii_net_cr")
            mood = compute_market_mood(
                prices_map,
                bench_df,
                as_of=latest_session,
                india_vix=vix_val,
                fii_5d_net_cr=fii_net,
                dii_5d_net_cr=dii_net,
            )
            sector_ranks = rank_sectors(tradable_df, prices_map, bench_df, events=classified)

            max_deep = int((ecfg.get("llm_budget") or {}).get("max_deep_research_per_evening", 8))
            candidates = discover_candidates(
                tradable_df, prices_map, sector_ranks, events=classified, held_symbols=held_set, limit=max_deep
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
                dry_run=dry_run,
            )
            proposals.extend(stop_rep.exits)
            alerts.extend(stop_rep.alerts)

            # Also honor any deterministic NSE company-filing `forced_sell` from today's event feed
            already_exiting = {p.symbol for p in proposals if p.side == "SELL"}
            for ev in classified:
                if ev.action == "forced_sell":
                    for sym in ev.symbols:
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

                if rev.new_stop_price and cur_stop and rev.new_stop_price > cur_stop and not dry_run:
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
            if lock_ok:
                for cand in candidates[:max_deep]:
                    sym = cand.symbol
                    if sym not in prices_map:
                        continue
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

                    # Run research (or injected test stub) and enforce FAIL-CLOSED freshness + research-completion gate!
                    try:
                        if deep_research_fn is not None:
                            r_out = deep_research_fn(sym)
                        else:
                            st_res = pipe.run(sym, capital=book_nav, llm=use_llm, research=True, with_documents=use_llm)
                            r_out = {
                                "research": st_res.get("research") or {},
                                "data": {"prices": service.prices(sym), "fundamentals": service.fundamentals(sym)},
                                "timeline": (pipe._rt(st_res).get("rctx") or {}).get("timeline") or [],
                            }
                    except LLMBudgetExceeded as e:
                        alerts.append(str(e))
                        use_llm = False
                        break
                    except Exception as e:  # noqa: BLE001
                        blocked_buys.append(f"{sym}: research error ({e})")
                        continue
                    researched_count += 1

                    # Fail-closed checks
                    r_dict = r_out.get("research") or {}
                    data_dict = r_out.get("data") or {}
                    fresh_ok, stale_reasons = check_data_freshness(
                        data_dict, max_age_days=fresh_limits, today=latest_session
                    ) if data_dict else (True, [])
                    res_failed = bool(r_dict.get("research_failed")) or (use_llm and not bool(r_dict.get("llm_used")))

                    if not fresh_ok:
                        blocked_buys.append(f"{sym}: stale data ({'; '.join(stale_reasons)})")
                        continue
                    if res_failed:
                        blocked_buys.append(f"{sym}: research failed ({r_dict.get('failure_reason') or 'llm not used'})")
                        continue

                    sec_note = f"sector {cand.industry} rank #{cand.sector_rank or '?'}"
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
                            upcoming_risk_events=macro_risk_labels,
                            model=s["llm"]["deep_model"],
                            llm_cfg=s["llm"],
                            min_pos_pct=min_pos_pct,
                            max_pos_pct=max_pos_pct,
                            use_llm=use_llm,
                        )
                        alerts.extend(dwarns)
                    except LLMBudgetExceeded as e:
                        alerts.append(str(e))
                        use_llm = False
                        break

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
                            status="watching" if dec.action == "WATCH" else "triggered",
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
                            if not dry_run:
                                estore.add_journal_entry(
                                    symbol=sym,
                                    industry=cand.industry,
                                    thesis=dec.thesis,
                                    invalidation=dec.invalidation,
                                    conviction=dec.conviction,
                                    source_tags=list(cand.sources),
                                    entry_plan=plan.model_dump(mode="json"),
                                    entry_date=target_session,
                                    pre_event_risk_note=dec.pre_event_risk_note,
                                )

            # 7. Enforce unmodified RiskGuard (9999 limits, 25%/40% caps, 2% min starter) and queue intents
            risk_out = RiskGuard(estore.books, rg_cfg).filter_and_clip(book_id, proposals, current_prices)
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

            # 8. Matched `rules_only` baseline (Nifty 200, exempt from 8-stock LLM cap)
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
                    dry_run=dry_run,
                )
                if run_baseline
                else {"skipped": True}
            )

            # 9. Sync lessons, record AI cost & daily NAV, and check simulation-calibrated shutdown
            tcfg = s.get("tax") or {}
            if not dry_run:
                sync_closed_trade_lessons(estore, book_id, prices_map=prices_map, bench_df=bench_df, regime=mood.mood)
                monthly_ai = (ecfg.get("llm_budget") or {}).get("monthly_ai_cost_rs")
                estore.record_monthly_ai_cost(latest_session, monthly_ai)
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

            verdict = evaluate_shutdown(
                estore,
                book_id=book_id,
                baseline_book_id=base_id,
                shutdown_cfg=ecfg.get("shutdown") or {},
                monthly_ai_cost_rs=(ecfg.get("llm_budget") or {}).get("monthly_ai_cost_rs"),
                today=latest_session,
            )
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
                _dispatch_explorer_msg(f"Explorer Evening {latest_session}", body, s)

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
) -> dict[str, Any]:
    """08:30 IST pre-market check: cancel/cut queued buys on bad overnight news, queue NSE forced exits, trigger watchlist."""
    load_dotenv()
    ensure_ssl_cert_file()
    started_at = datetime.now(UTC)
    now_i = (now_ist or datetime.now(IST)).astimezone(IST)
    today = now_i.date()

    ecfg = load_explorer_config(config_path)

    if not force_window and not in_premarket_window(now_i):
        return {
            "ok": False,
            "skipped": True,
            "reason": f"outside pre-market window 08:15-09:10 IST (now {now_i:%H:%M} IST)",
        }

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

        deduped = ev_mod.corroborate_and_dedupe_events(raw_events)
        held = set(estore.books.open_qty_map(book_id).keys())
        classified = [ev_mod.classify_event_action(ev, held_symbols=held) for ev in deduped]
        if not dry_run:
            estore.upsert_events(classified)

        adverse_syms: dict[str, str] = {}
        forced_sell_syms: dict[str, str] = {}
        for ev in classified:
            if ev.action == "forced_sell":
                for sym in ev.symbols:
                    forced_sell_syms[sym.upper()] = ev.title[:120]
            if ev.direction == "negative" and (ev.is_official or len(ev.corroborating_publishers) >= 2):
                for sym in ev.symbols:
                    adverse_syms[sym.upper()] = ev.title[:120]

        cancelled_buys: list[str] = []
        for intent in estore.books.list_intents(book_id, statuses=["PLANNED"], session_date=today):
            if intent["side"] == "BUY" and intent["symbol"] in adverse_syms:
                if not dry_run:
                    estore.books.update_intent(
                        intent["id"], status="CANCELLED", reason=f"pre-market bad news: {adverse_syms[intent['symbol']]}"
                    )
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

        if not dry_run:
            estore.record_run(
                slot="premarket",
                run_date=today,
                started_at=started_at,
                status="ok",
                summary=f"cancelled_buys={len(cancelled_buys)}, queued_exits={len(queued_exits)}",
            )
        return {
            "ok": True,
            "cancelled_buys": cancelled_buys,
            "queued_exits": queued_exits,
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
) -> dict[str, Any]:
    """09:33 / 11:03 / 14:03 IST tick: serial 1m quotes, pre-Trader sell/circuit deferral, shared baseline fills, shutdown."""
    load_dotenv()
    ensure_ssl_cert_file()
    started_at = datetime.now(UTC)
    now_i = (now_ist or datetime.now(IST)).astimezone(IST)
    today = now_i.date()

    ecfg = load_explorer_config(config_path)
    s = _explorer_settings(settings)
    holidays = parse_holidays(s.get("kernel") or s.get("swarm") or {})

    if not force_window and not in_execute_window(now_i, holidays):
        return {
            "ok": False,
            "skipped": True,
            "reason": f"outside execution window 09:20-15:15 IST / holiday ({now_i:%Y-%m-%d %H:%M} IST)",
        }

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
                    if cev.action == "forced_sell":
                        for sym in cev.symbols:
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

        # 2. On 14:03 Budget / RBI policy days: may queue buys ONLY for already-researched watchlist stocks
        if is_policy_1403:
            wl = estore.active_watchlist(today=today)
            if wl:
                alerts.append(f"Policy day ({policy_today.title}): checking {len(wl)} researched watchlist stock(s)")

        # 3. Collect all symbols needed across Explorer and matched rules_only baseline; fetch 1m quotes SERIALLY
        needed_syms: set[str] = set()
        for bid in (book_id, base_id):
            for intent in estore.books.list_intents(bid, statuses=["PLANNED"], session_date=today):
                needed_syms.add(intent["symbol"])

        pcfg = ecfg.get("pricing") or {}
        if quotes_override is not None:
            quotes = dict(quotes_override)
        elif needed_syms:
            quotes = fetch_serial_1m_quotes(
                sorted(needed_syms),
                now_ist=now_i,
                max_age_minutes=float(pcfg.get("max_bar_age_minutes", 5.0)),
                min_completed_bars=int(pcfg.get("min_completed_bars", 5)),
                timeout_s=float(pcfg.get("per_symbol_timeout_s", 15.0)),
                retries=int(pcfg.get("retries", 2)),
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

            # Pre-check SELL intents BEFORE Trader.execute_book so unpriced/circuit-locked sells NEVER freeze!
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

            # Build SimBroker seeded from BookStore open lots & cash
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
                tr_sum = Trader(estore.books, sim_brk, swarm_cfg=cfg_used, tax_cfg=tcfg).execute_book(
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

        # 5. Stamp counterfactual immediate-open prices on Explorer journal & close exited journals
        if not dry_run:
            open_qty_now = estore.books.open_qty_map(book_id)
            for j in estore.list_journal(status="open", limit=100):
                sym = j["symbol"]
                if j.get("counterfactual_entry_px") is None and sym in shared_ltps:
                    estore.stamp_counterfactual(sym, shared_ltps[sym], open_qty_now.get(sym, 0))
                if sym not in open_qty_now and j.get("entry_date") and j["entry_date"] < today:
                    estore.close_journal_for_symbol(sym, today, "position closed")

        # 6. Complete Stage 2 of shutdown (`closing -> retired`) ONLY when open_lots == 0!
        retired_now = finalize_if_flat(
            estore,
            book_id=book_id,
            notify_fn=(lambda t, b: _dispatch_explorer_msg(t, b, s)) if notify else None,
            uninstall_plists_fn=uninstall_plists_fn or uninstall_explorer_schedules,
            current_plist_label=EXECUTE_LABEL,
            dry_run=dry_run,
        )

        if not dry_run:
            estore.record_run(
                slot="execute",
                run_date=today,
                started_at=started_at,
                status="retired" if retired_now else "ok",
                summary=f"ltps={len(shared_ltps)}, deferred_sells={len(deferred_notes)}, retired={retired_now}",
            )

        return {
            "ok": True,
            "as_of": str(today),
            "ltps_fetched": len(shared_ltps),
            "deferred_sells": deferred_notes,
            "books": exec_results,
            "retired_now": retired_now,
            "alerts": alerts,
        }
