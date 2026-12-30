# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Trading Kernel daily cycle orchestration: post-close EOD data gate, two-stage Scout, decide, execute, doctor, digests."""

from __future__ import annotations

import copy
import json
import logging
import os
import traceback
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import BaseModel, Field

from niveshak.agents.graph import Pipeline
from niveshak.agents.llm import ensure_ssl_cert_file, llm_ready
from niveshak.analytics import risk as risk_mod
from niveshak.analytics import technicals
from niveshak.broker import (
    AuthExpiredError,
    Broker,
    BrokerError,
    InstrumentAmbiguousError,
    InstrumentNotFoundError,
    MegaBullBroker,
    SimBroker,
)
from niveshak.config import ROOT, get_settings
from niveshak.data.cache import safe_cache_key
from niveshak.data.providers.yahoo import NIFTY500
from niveshak.data.service import DataService, get_service, prefilter_by_momentum
from niveshak.kernel.risk import OrderProposal, RiskGuard
from niveshak.kernel.scorecard import build_scorecard, compute_book_nav, load_scorecard_prices
from niveshak.kernel.sentinel import Sentinel
from niveshak.kernel.store import BookStore, KernelLockError, kernel_lock
from niveshak.kernel.strategy import (
    KernelMomentumStrategy,
    RulesMomentumStrategy,
    StrategyContext,
)
from niveshak.kernel.trader import ExecutionSummary, Trader
from niveshak.models import InvestmentMemo, Rating
from niveshak.watch.notify import dispatch_markdown, flush_failed_alerts, load_dotenv, notify_failure

log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")

PRIMARY_BOOK = "niveshak_swarm"
SHADOW_BOOK = "rules_only"
KERNEL_REPORTS_DIR = ROOT / "data" / "kernel_reports"
SWARM_REPORTS_DIR = KERNEL_REPORTS_DIR

PHASE1_LOCKED_RULES: dict[str, dict[str, Any]] = {
    "ratings": {
        "mode": "momentum_v2",
        "momentum_pct_min": 80,
        "momentum_universe": "nifty200",
        "buy": 70,
        "accumulate": 60,
        "watchlist": 45,
        "shadow_promoted": [],
    },
    "portfolio": {
        "max_positions": 12,
        "min_position_pct": 3.0,
        "max_position_pct": 10.0,
        "max_single_share_pct": 25.0,
        "max_sector_pct": 25.0,
        "max_trades_per_day": 0,
        "audit_buys": False,
        "exclude_human_review": False,
        "ranking_metric": "momentum_12_1",
        "regime_exposure": {"bull": 100, "neutral": 100, "correction": 100, "bear": 100},
        "vix_high_threshold": 22.0,
        "vix_high_multiplier": 1.0,
        "ltcg_hysteresis_days": 0,
        "ltcg_buffer_pct_min": 60,
    },
    "gates": {
        "max_pledge_pct": 20,
        "max_debt_to_equity": 1.5,
        "min_interest_cover": 2,
        "min_avg_traded_value_cr": 5,
        "min_reward_risk": 2.0,
        "max_forensic_severe": 2,
        "min_circuit_band_pct": 5,
        "ipo_lockin_cliff_days": 21,
    },
    "forensic": {
        "min_ocf_to_pat_latest": 0.5,
        "severe_ocf_to_pat_latest": 0.3,
        "max_net_debt_rise_pct": 20,
        "min_net_debt_rise_cr": 500,
        "max_wc_days_rise_3y": 30,
        "max_other_income_pct_pbt": 30,
        "max_contingent_pct_networth": 50,
    },
    "risk": {
        "capital": 500_000,
        "risk_per_position_pct": 1.0,
        "max_position_pct": 10,
        "max_sector_pct": 25,
        "max_stop_pct": 25,
        "min_stop_pct": 6,
    },
    "weights": {
        "fundamental": 0.40,
        "technical": 0.35,
        "macro_news": 0.25,
    },
    "tax": {
        "stcg_rate": 0.20,
        "ltcg_rate": 0.125,
        "ltcg_exemption": 125_000,
        "cess": 0.04,
        "ltcg_min_holding_days": 366,
        "stt_delivery": 0.001,
        "other_costs_pct": 0.0006,
    },
}


def _merge_dicts(base: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge_dicts(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def isolate_kernel_settings(settings: dict | None = None) -> dict[str, Any]:
    """Return a settings view for the Phase 1 Trading Kernel insulated from Track 1 rules/promotions/reports.

    Any edits to core `ratings`, `portfolio`, `gates`, `forensic`, `risk`, `weights`, `learning`, or `reports_dir`
    (including `niveshak promote <id>`) cannot alter Phase 1 Trading Kernel. Strategy rules come strictly from
    `kernel.rules` + `PHASE1_LOCKED_RULES`.
    """
    raw = dict(settings or get_settings())
    scfg = copy.deepcopy(raw.get("kernel") if raw.get("kernel") is not None else (raw.get("swarm") or {}))
    rules = scfg.get("rules") if isinstance(scfg.get("rules"), dict) else {}

    out: dict[str, Any] = {
        "kernel": scfg,
        "swarm": scfg,
        "llm": {"max_adjustment": 5, **copy.deepcopy(raw.get("llm") or {})},
        "providers": copy.deepcopy(raw.get("providers") or {}),
        "cache_ttl_hours": copy.deepcopy(raw.get("cache_ttl_hours") or {}),
        "valuation": copy.deepcopy(raw.get("valuation") or {}),
        # Phase 1 off-switch: lock latest_facts=False & explorer_lessons=False so Phase 1 stays invariant.
        "research": {**copy.deepcopy(raw.get("research") or {}), "latest_facts": False, "explorer_lessons": False},
        "incidents": {"enabled": False},  # locked off: incident warnings must not reach the Phase 1 strategy
        "watch": copy.deepcopy(raw.get("watch") or {}),
        "learning": {"enabled": False},
        "reports_dir": str(scfg.get("reports_dir") or KERNEL_REPORTS_DIR),
        "report_format": "short",
    }
    if "database_url" in raw:
        out["database_url"] = raw["database_url"]

    for sec in ("ratings", "portfolio", "gates", "forensic", "risk", "weights"):
        out[sec] = _merge_dicts(PHASE1_LOCKED_RULES[sec], rules.get(sec) if isinstance(rules, dict) else None)
    # Tax comes from statutory config when provided, falling back to Phase 1 defaults for isolated/minimal configs.
    out["tax"] = _merge_dicts(PHASE1_LOCKED_RULES["tax"], raw.get("tax") if isinstance(raw.get("tax"), dict) else None)

    # Keep universe & portfolio/risk caps anchored to `kernel.*`.
    if not (isinstance(rules.get("ratings"), dict) and "momentum_universe" in rules["ratings"]):
        out["ratings"]["momentum_universe"] = str(scfg.get("universe") or out["ratings"]["momentum_universe"])
    for cap_key in ("max_positions", "min_position_pct", "max_position_pct", "max_single_share_pct", "max_sector_pct"):
        if scfg.get(cap_key) is not None:
            out["portfolio"][cap_key] = scfg[cap_key]
    if scfg.get("capital") is not None:
        out["risk"]["capital"] = scfg["capital"]
    for risk_cap in ("max_position_pct", "max_sector_pct"):
        if scfg.get(risk_cap) is not None:
            out["risk"][risk_cap] = scfg[risk_cap]
    return out


isolate_swarm_settings = isolate_kernel_settings


class DataGateResult(BaseModel):
    passed: bool
    universe_size: int
    valid_count: int
    coverage_pct: float
    latest_session_date: date | None = None
    reason: str = ""
    stale_symbols: list[str] = Field(default_factory=list)


def parse_holidays(swarm_cfg: dict | None) -> set[date]:
    out: set[date] = set()
    for raw in (swarm_cfg or {}).get("nse_holidays") or []:
        try:
            out.add(date.fromisoformat(str(raw)))
        except ValueError:
            continue
    return out


def next_trading_day(from_date: date, holidays: set[date] | None = None) -> date:
    """Derive next NSE trading day from the price-bar date (so a 07:00 IST wake on yesterday's bars targets today)."""
    hol = holidays or set()
    d = from_date + timedelta(days=1)
    while d.weekday() >= 5 or d in hol:
        d += timedelta(days=1)
    return d


def is_decide_blocked_window(now_ist: datetime) -> bool:
    """Block `kernel decide` from 08:30 to 16:30 IST so late wake runs never block 09:30 execute or read intraday bars."""
    if now_ist.weekday() >= 5:
        return False
    hm = (now_ist.hour, now_ist.minute)
    return (8, 30) <= hm <= (16, 30)


def is_post_close_eod_entry(
    fetched_at: datetime | None,
    bar_date: date | None,
    latest_session: date,
    *,
    now_ist: datetime,
    bhavcopy_confirmed: bool = False,
) -> bool:
    """Verify a price bar was fetched AFTER NSE close (>= 15:35 IST) on `latest_session`, rejecting intraday bars."""
    if bar_date is None or bar_date != latest_session:
        return False
    if bhavcopy_confirmed:
        return True
    if latest_session < now_ist.date():
        # Historical session strictly before today: any fetch on a later calendar day is already post-close.
        if fetched_at is None:
            return True
        f_ist = (fetched_at.replace(tzinfo=UTC) if fetched_at.tzinfo is None else fetched_at).astimezone(IST)
        if f_ist.date() > latest_session:
            return True
        return (f_ist.hour, f_ist.minute) >= (15, 35)
    # bar_date == today: MUST have been fetched at or after 15:35 IST (rejects e.g. 10:15 intraday fetch).
    if fetched_at is None:
        return False
    f_ist = (fetched_at.replace(tzinfo=UTC) if fetched_at.tzinfo is None else fetched_at).astimezone(IST)
    return f_ist.date() > latest_session or (f_ist.date() == latest_session and (f_ist.hour, f_ist.minute) >= (15, 35))


def run_universe_scan(
    symbols: list[str],
    *,
    ds: DataService | None = None,
    capital: float | None = None,
    llm: bool = False,
    research_buys: bool = False,
    reports_dir: str | Path | None = None,
    persist_shared_state: bool = True,
    save_reports: bool = True,
    settings: dict | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> tuple[list[tuple[InvestmentMemo, str | None]], list[str]]:
    """Reusable universe scan loop shared by `niveshak scan` and `kernel decide` (never auto-loads portfolio.yaml)."""
    pipe = Pipeline(
        service=ds,
        checkpoint=False,
        reports_dir=reports_dir,
        persist_shared_state=persist_shared_state,
        save_reports=save_reports,
        settings=settings,
    )
    rows: list[tuple[InvestmentMemo, str | None]] = []
    failures: list[str] = []
    total = len(symbols)
    for i, sym in enumerate(symbols, 1):
        if on_progress:
            on_progress(i, total, sym)
        try:
            m = pipe.run(sym, capital=capital, llm=llm, research=True, with_documents=llm)["memo"]
            if research_buys and m.rating == Rating.BUY and not llm:
                if on_progress:
                    on_progress(i, total, f"{sym} (BUY: deep research)")
                m = pipe.run(sym, capital=capital, llm=True, research=True, with_documents=True)["memo"]
        except Exception as e:  # noqa: BLE001
            failures.append(f"{sym}: {e}")
            continue
        prev = (m.evidence.get("previous_signal") or {}).get("rating") if persist_shared_state else None
        rows.append((m, prev))
    return rows, failures


def check_eod_data_gate(
    ds: DataService,
    universe_symbols: list[str],
    *,
    min_coverage_pct: float = 90.0,
    now_ist: datetime | None = None,
    price_fetcher: Callable[[str, bool], Any] | None = None,
) -> tuple[DataGateResult, dict[str, pd.DataFrame]]:
    """Require >= min_coverage_pct of universe to have non-stale post-close EOD bars for latest_session_date."""
    now_ist = (now_ist or datetime.now(IST)).astimezone(IST)
    fetch = price_fetcher or (lambda sym, ref: ds.prices(sym, refresh=ref))

    # Anchor latest_session_date to NSE EOD bhavcopy (refreshing post-close so a midday cache never goes stale).
    is_post_close_weekday = now_ist.weekday() < 5 and (now_ist.hour, now_ist.minute) >= (15, 35)
    bc = ds.bhavcopy()
    bhav_syms: set[str] = set()
    latest_session: date | None = None
    if bc.ok and isinstance(bc.data, pd.DataFrame) and not bc.data.empty:
        bc_d = bc.data["date"].iloc[0]
        if isinstance(bc_d, date):
            latest_session = bc_d
            bhav_syms = set(bc.data.index.astype(str))
    if is_post_close_weekday and (latest_session is None or latest_session < now_ist.date()):
        try:
            bc_fresh = ds.bhavcopy(refresh=True)
        except TypeError:
            bc_fresh = bc
        if bc_fresh.ok and isinstance(bc_fresh.data, pd.DataFrame) and not bc_fresh.data.empty:
            bc_d = bc_fresh.data["date"].iloc[0]
            if isinstance(bc_d, date):
                latest_session = bc_d
                bhav_syms = set(bc_fresh.data.index.astype(str))
    if latest_session is None or (is_post_close_weekday and latest_session < now_ist.date()):
        try:
            idx_env = ds.index_prices(NIFTY500, refresh=is_post_close_weekday)
        except TypeError:
            idx_env = ds.index_prices(NIFTY500)
        if idx_env.ok and isinstance(idx_env.data, pd.DataFrame) and not idx_env.data.empty:
            idx_d = idx_env.data.index[-1].date()
            if idx_d < now_ist.date() or is_post_close_weekday:
                latest_session = max(latest_session, idx_d) if latest_session else idx_d
    # Before market close (15:35 IST), never anchor to an incomplete intraday bar for today.
    if latest_session is not None and latest_session >= now_ist.date() and not is_post_close_weekday:
        idx_env = ds.index_prices(NIFTY500)
        if idx_env.ok and isinstance(idx_env.data, pd.DataFrame) and not idx_env.data.empty:
            prior = idx_env.data[idx_env.data.index < pd.Timestamp(now_ist.date())]
            latest_session = prior.index[-1].date() if not prior.empty else None

    if latest_session is None or not universe_symbols:
        return (
            DataGateResult(
                passed=False, universe_size=len(universe_symbols), valid_count=0, coverage_pct=0.0,
                latest_session_date=latest_session, reason="could not determine latest NSE trading session date",
            ),
            {},
        )

    def _trim_eod(raw_df: pd.DataFrame | None) -> pd.DataFrame | None:
        if not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
            return None
        trimmed = raw_df[raw_df.index <= pd.Timestamp(latest_session)]
        return trimmed if not trimmed.empty else None

    prices_map: dict[str, pd.DataFrame] = {}
    stale_syms: list[str] = []
    valid = 0
    for sym in universe_symbols:
        env = fetch(sym, False)
        df = _trim_eod(env.data if env.ok else None)
        bar_d = df.index[-1].date() if df is not None else None
        # Force refresh if missing latest session bar OR cached before 15:35 IST on today's session (intraday bar!).
        needs_refresh = (
            df is None
            or env.stale
            or bar_d != latest_session
            or not is_post_close_eod_entry(env.fetched_at, bar_d, latest_session, now_ist=now_ist)
        )
        if needs_refresh:
            env = fetch(sym, True)
            df = _trim_eod(env.data if env.ok else None)
            bar_d = df.index[-1].date() if df is not None else None

        if df is not None:
            prices_map[sym] = df
        # Confirm post-close EOD bar (bhavcopy cross-check counts only if Yahoo bar wasn't fetched intraday before close)
        eod_ok = (
            env.ok
            and not env.stale
            and df is not None
            and is_post_close_eod_entry(
                env.fetched_at, bar_d, latest_session, now_ist=now_ist, bhavcopy_confirmed=False
            )
        )
        if eod_ok:
            valid += 1
        else:
            stale_syms.append(sym)
            if sym in bhav_syms and bar_d == latest_session and not env.stale and env.fetched_at is None:
                # Synthetic/offline DataEnvelope without fetched_at timestamp when bhavcopy confirms EOD
                valid += 1
                stale_syms.pop()

    cov = round(valid / len(universe_symbols) * 100.0, 1)
    passed = cov >= min_coverage_pct
    reason = (
        f"{valid}/{len(universe_symbols)} ({cov}%) post-close EOD bars for {latest_session}"
        if passed
        else f"data gate failed: {valid}/{len(universe_symbols)} ({cov}%) < {min_coverage_pct:g}% post-close EOD bars"
    )
    return (
        DataGateResult(
            passed=passed,
            universe_size=len(universe_symbols),
            valid_count=valid,
            coverage_pct=cov,
            latest_session_date=latest_session,
            reason=reason,
            stale_symbols=stale_syms,
        ),
        prices_map,
    )


def _init_env() -> None:
    load_dotenv()
    ensure_ssl_cert_file()


def _latest_index_close(ds: DataService, ticker: str) -> float | None:
    env = ds.index_prices(ticker)
    if env.ok and isinstance(env.data, pd.DataFrame) and not env.data.empty:
        return float(env.data["Close"].iloc[-1])
    return None


def _ensure_phase1_books(bs: BookStore, kernel_cfg: dict, *, broker_cash: float | None = None) -> None:
    target = float(kernel_cfg.get("capital", 500_000.0))
    cap = min(target, float(broker_cash)) if (broker_cash is not None and broker_cash > 0) else target
    bs.ensure_book(PRIMARY_BOOK, kind="megabull", strategy_id="swarm_momentum_v2", initial_capital=cap)
    bs.ensure_book(SHADOW_BOOK, kind="sim", strategy_id="rules_momentum_v2", initial_capital=cap)


def run_doctor(
    *,
    ds: DataService | None = None,
    broker: Broker | None = None,
    settings: dict | None = None,
) -> dict[str, Any]:
    """Read-only readiness check: auth, key age, clean account, Nifty 200 1-to-1 symbol mapping, and live LTP."""
    _init_env()
    s = isolate_kernel_settings(settings)
    scfg = s.get("kernel") or {}
    ds = ds or get_service()
    bs = BookStore(ds.store)
    out: dict[str, Any] = {"ok": False, "checks": {}, "warnings": []}

    try:
        brk = broker or MegaBullBroker()
    except AuthExpiredError as e:
        out["checks"]["auth"] = {"ok": False, "detail": str(e)}
        return out

    try:
        bal = brk.account()
    except AuthExpiredError as e:
        out["checks"]["auth"] = {"ok": False, "detail": str(e)}
        return out
    except BrokerError as e:
        out["checks"]["auth"] = {"ok": False, "detail": str(e)}
        return out

    out["checks"]["auth"] = {"ok": True, "plan": bal.plan, "brokerage_rs": bal.brokerage_per_order}
    fp = getattr(brk, "key_fingerprint", "sim")
    age_days, warn_exp = bs.track_api_key_age(
        fp, created_override=os.environ.get("MEGABULL_API_KEY_CREATED")
    )
    out["checks"]["api_key_age"] = {"ok": not warn_exp, "age_days": age_days, "warn_from_day": 25}
    if warn_exp:
        out["warnings"].append(f"MegaBull API key is {age_days} days old (expires at ~30 days); regenerate soon.")

    target_cap = float(scfg.get("capital", 500_000.0))
    cap_ok = bal.available_cash >= target_cap * 0.99 or bs.get_book(PRIMARY_BOOK) is not None
    out["checks"]["balance"] = {
        "ok": cap_ok,
        "broker_total_cash": bal.total_cash,
        "broker_available_cash": bal.available_cash,
        "kernel_target_capital": target_cap,
    }
    if bal.available_cash > target_cap:
        out["warnings"].append(
            f"MegaBull balance Rs {bal.available_cash:,.0f} exceeds kernel capital cap Rs {target_cap:,.0f}; "
            "kernel will cap deployment to its own Rs 5,00,000 book ledger."
        )

    # Clean account check before first start (filters qty == 0 closed-today rows cleanly!).
    open_h = brk.holdings(include_closed_today=False)
    open_p = brk.positions(include_closed_today=False)
    open_o, _exec_o = brk.orders_today()
    already_started = bs.get_book(PRIMARY_BOOK) is not None and bool(bs.open_lots(PRIMARY_BOOK))
    clean_ok = already_started or (not open_h and not open_p and not open_o)
    out["checks"]["clean_account"] = {
        "ok": clean_ok,
        "open_holdings": len(open_h),
        "open_positions": len(open_p),
        "open_orders": len(open_o),
        "already_initialized": already_started,
    }
    if not clean_ok:
        out["warnings"].append("MegaBull account already has open holdings/positions/orders; refuse to start.")

    # Symbol coverage check across Nifty 200
    uni_name = str(scfg.get("universe", "nifty200"))
    syms = ds.index_members(uni_name)
    resolved = missing = ambiguous = 0
    sample_spec = None
    missing_list: list[str] = []
    ambiguous_list: list[str] = []
    for sym in syms:
        try:
            sp = brk.resolve_symbol(sym)
            resolved += 1
            if sample_spec is None:
                sample_spec = sp
        except InstrumentNotFoundError:
            missing += 1
            missing_list.append(sym)
        except InstrumentAmbiguousError:
            ambiguous += 1
            ambiguous_list.append(sym)
    cov_pct = round(resolved / len(syms) * 100.0, 1) if syms else 0.0
    out["checks"]["symbol_coverage"] = {
        "ok": cov_pct >= 90.0 and ambiguous == 0,
        "universe": uni_name,
        "resolved": resolved,
        "total": len(syms),
        "coverage_pct": cov_pct,
        "missing_sample": missing_list[:10],
        "ambiguous": ambiguous_list[:10],
    }

    # Live price probe
    if sample_spec is not None:
        try:
            px = brk.ltp(sample_spec.token, sample_spec.symbol)
            out["checks"]["live_price"] = {"ok": px > 0, "symbol": sample_spec.symbol, "ltp": px}
        except BrokerError as e:
            out["checks"]["live_price"] = {"ok": False, "symbol": sample_spec.symbol, "detail": str(e)}
    else:
        out["checks"]["live_price"] = {"ok": False, "detail": "no resolved symbol to probe"}

    out["ok"] = all(bool(v.get("ok")) for v in out["checks"].values())
    return out


def format_cycle_digest(title: str, lines: list[str], alerts: list[str], scorecard: dict[str, Any] | None = None) -> str:
    out = [f"**{title}**", ""]
    out.extend(f"- {ln}" for ln in lines)
    if alerts:
        out += ["", "**Alerts**"]
        out.extend(f"- ⚠️ {a}" for a in alerts)
    if scorecard:
        out += ["", "**Books (Modelled Net NAV)**"]
        for bid, b in (scorecard.get("books") or {}).items():
            out.append(
                f"- `{bid}` ({b['status']}): Rs {b['modelled_nav']:,.0f} ({b['modelled_return_pct']:+.2f}%) · "
                f"raw Rs {b['raw_nav']:,.0f} · DD {b['current_drawdown_pct']:.1f}% · pos {b['open_positions']}"
            )
        bm = scorecard.get("benchmarks") or {}
        if bm.get("nifty500_net_return_pct") is not None or bm.get("momentum30_net_return_pct") is not None:
            out.append(
                f"- Benchmarks: Nifty 500 {bm.get('nifty500_net_return_pct')}% · "
                f"MOMENTUM.NS {bm.get('momentum30_net_return_pct')}%"
            )
    return "\n".join(out)


def _dispatch_kernel_digest(title: str, body: str, settings: dict) -> dict[str, tuple[bool, str]]:
    wcfg = dict(settings.get("watch") or {})
    # Telegram is always enabled as the primary kernel delivery channel.
    ch = dict(wcfg.get("channels") or {})
    ch.setdefault("telegram", True)
    wcfg["channels"] = ch
    has_alerts = "**Alerts**" in body
    return dispatch_markdown(
        title,
        body,
        wcfg,
        auto_flush=False,
        spool_on_failure=has_alerts,
        alert_source=title,
    )


_dispatch_swarm_digest = _dispatch_kernel_digest


def _collect_llm_alerts(
    llm_cfg: dict,
    use_llm: bool,
    strategy_warnings: list[str],
    auditor_warnings: list[str],
    *,
    preflight: bool = True,
) -> list[str]:
    """Summarize LLM auth/access/audit/reviewer failures into crisp, non-spammy Telegram alerts."""
    out: list[str] = []
    if use_llm and preflight:
        models = list(dict.fromkeys(m for m in (llm_cfg.get("quick_model"), llm_cfg.get("deep_model")) if m))
        if not models:
            out.append("CRITICAL: LLM unavailable (no quick_model/deep_model configured)")
        else:
            for m in models:
                ok, why = llm_ready(m)
                if not ok:
                    out.append(
                        f"CRITICAL: LLM access unavailable for `{m}` ({why}) — "
                        "run `niveshak login` or check model credentials"
                    )
                    break

    rev_down: list[str] = []
    audit_fail: list[str] = []
    verify_fail: list[str] = []
    other: list[str] = []
    for w in list(strategy_warnings) + list(auditor_warnings):
        low = w.lower()
        if "reviewer unavailable" in low or "no model configured" in low:
            rev_down.append(w)
        elif "deep audit failed" in low or "llm not used" in low or "llm unavailable" in low:
            audit_fail.append(w)
        elif "verification failed" in low or "lacked valid evidence_ids" in low:
            verify_fail.append(w)
        else:
            other.append(w)

    if rev_down:
        out.append(f"CRITICAL: LLM Reviewer unavailable on {len(rev_down)} stock(s) — {rev_down[0][:220]}")
    if audit_fail:
        out.append(f"CRITICAL: LLM deep audit failed/skipped on {len(audit_fail)} stock(s) — {audit_fail[0][:220]}")
    if verify_fail:
        out.append(f"Reviewer verification downgraded {len(verify_fail)} stock(s) to DELAY — {verify_fail[0][:220]}")
    out.extend(other[:5])
    return out


def _persist_proposals_as_intents(
    bs: BookStore,
    book_id: str,
    proposals: list[OrderProposal],
    target_session: date,
    broker: Broker,
    alerts: list[str],
) -> int:
    created = 0
    for p in proposals:
        try:
            spec = broker.resolve_symbol(p.symbol)
        except BrokerError as e:
            alerts.append(f"SKIP {book_id} {p.symbol}: cannot resolve broker token ({e})")
            continue
        bs.create_intent(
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
        created += 1
    return created


def _rebalance_period_key(d: date, cadence: str) -> str:
    if str(cadence or "monthly").strip().lower() == "quarterly":
        return f"{d.year}-Q{(d.month - 1) // 3 + 1}"
    return f"{d:%Y-%m}"


def run_decide(
    *,
    ds: DataService | None = None,
    broker: Broker | None = None,
    settings: dict | None = None,
    now_ist: datetime | None = None,
    dry_run: bool = False,
    force: bool = False,
    use_llm: bool = True,
    notify: bool = True,
    lock_path: Path | None = None,
    reviewer_fn=None,
    deep_auditor=None,
) -> dict[str, Any]:
    """Evening decision cycle: reconcile -> post-close Data Gate -> Sentinel -> monthly rebalance + Reviewer -> save intents."""
    _init_env()
    now_ist = (now_ist or datetime.now(IST)).astimezone(IST)
    wcfg: dict | None = (settings or {}).get("watch") if settings else None

    try:
        s = settings or get_settings()
        wcfg = s.get("watch") or {}
        if not force and is_decide_blocked_window(now_ist):
            reason = f"refusing `kernel decide` during blocked window 08:30-16:30 IST ({now_ist:%H:%M} IST)"
            delivery = notify_failure("kernel decide", reason, watch_cfg=wcfg) if (notify and not dry_run) else {}
            return {"ok": False, "skipped": True, "reason": reason, "delivery": delivery}

        with kernel_lock(lock_path):
            return _run_decide_locked(
                ds=ds, broker=broker, settings=s, now_ist=now_ist,
                dry_run=dry_run, use_llm=use_llm, notify=notify,
                reviewer_fn=reviewer_fn, deep_auditor=deep_auditor,
            )
    except KernelLockError as e:
        if notify and not dry_run:
            notify_failure(
                "kernel decide", "Skipped — another kernel process holds kernel.lock",
                detail=str(e), watch_cfg=wcfg,
            )
        raise
    except BrokerError as e:
        msg = f"MegaBull broker error ({type(e).__name__}): {e}"
        delivery = notify_failure("kernel decide", msg, watch_cfg=wcfg) if (notify and not dry_run) else {}
        return {"ok": False, "error": str(e), "alerts": [msg], "delivery": delivery}
    except Exception as e:
        if notify and not dry_run:
            notify_failure(
                "kernel decide", f"Unhandled {type(e).__name__}: {e}",
                detail=traceback.format_exc()[-1400:], watch_cfg=wcfg,
            )
        raise


def _run_decide_locked(
    *,
    ds: DataService | None,
    broker: Broker | None,
    settings: dict,
    now_ist: datetime,
    dry_run: bool,
    use_llm: bool,
    notify: bool,
    reviewer_fn,
    deep_auditor,
) -> dict[str, Any]:
    today = now_ist.date()
    s = isolate_kernel_settings(settings)
    scfg = s["kernel"]
    pcfg = s["portfolio"]
    tcfg = s["tax"]
    lcfg = s["llm"]
    wcfg = s["watch"]
    holidays = parse_holidays(scfg)

    ds = ds or get_service()
    bs = BookStore(ds.store)
    alerts: list[str] = []
    lines: list[str] = []

    # 1. Authenticate, initialize books, reconcile primary MegaBull book & check API-key age
    broker_avail_cash: float | None = None
    try:
        brk = broker or MegaBullBroker()
        bal0 = brk.account()
        _ensure_phase1_books(bs, scfg, broker_cash=bal0.available_cash)
        fp = getattr(brk, "key_fingerprint", "sim")
        age, warn_exp = bs.track_api_key_age(
            fp, created_override=os.environ.get("MEGABULL_API_KEY_CREATED"), today=today
        )
        if warn_exp:
            alerts.append(f"MegaBull API key is {age} days old — regenerate before day 30.")
        rec = bs.reconcile_book(PRIMARY_BOOK, brk)
        broker_avail_cash = rec.broker_available_cash
        if not rec.ok:
            alerts.append(f"Reconciliation mismatch on {PRIMARY_BOOK}; frozen: {', '.join(rec.newly_frozen)}")
    except AuthExpiredError as e:
        _ensure_phase1_books(bs, scfg)
        if not dry_run:
            bs.set_book_status(PRIMARY_BOOK, "halted", f"401 API key expired: {e}")
        alerts.append(f"CRITICAL: MegaBull 401 — {PRIMARY_BOOK} halted ({e})")
        delivery = (
            notify_failure("kernel decide", f"CRITICAL: MegaBull 401 — {PRIMARY_BOOK} halted", detail=str(e), watch_cfg=wcfg)
            if (notify and not dry_run)
            else {}
        )
        return {"ok": False, "auth_expired": True, "alerts": alerts, "delivery": delivery}

    # 2. Check post-close EOD 90% Data Gate over Nifty 200 (plus any open held symbols)
    uni_name = str(scfg.get("universe", "nifty200"))
    uni_syms = ds.index_members(uni_name)
    held_all = sorted(set(bs.open_qty_map(PRIMARY_BOOK)) | set(bs.open_qty_map(SHADOW_BOOK)))
    gate_syms = list(dict.fromkeys(uni_syms + held_all))
    min_cov = float(scfg.get("data_gate_min_pct", 90.0))
    gate, prices_map = check_eod_data_gate(ds, gate_syms, min_coverage_pct=min_cov, now_ist=now_ist)
    lines.append(f"Data gate ({uni_name}): {gate.reason}")
    if not gate.passed:
        alerts.append(gate.reason)

    latest_session = gate.latest_session_date or today
    target_session = next_trading_day(latest_session, holidays)
    current_prices = {
        sym: float(df["Close"].iloc[-1])
        for sym, df in prices_map.items()
        if isinstance(df, pd.DataFrame) and not df.empty
    }
    stale_set = set(gate.stale_symbols)

    # 3. Determine whether rebalance is due per book (honoring kernel.rebalance_cadence & book status!)
    cadence = str(scfg.get("rebalance_cadence", "monthly"))
    period_key = _rebalance_period_key(latest_session, cadence)
    p_book = bs.get_book(PRIMARY_BOOK)
    s_book = bs.get_book(SHADOW_BOOK)
    p_rebal_due = (
        gate.passed
        and bool(p_book and p_book["status"] == "active")
        and bs.get_state("last_rebalance_period", scope=PRIMARY_BOOK) != period_key
    )
    s_rebal_due = (
        gate.passed
        and bool(s_book and s_book["status"] == "active")
        and bs.get_state("last_rebalance_period", scope=SHADOW_BOOK) != period_key
    )
    rebalance_due = p_rebal_due or s_rebal_due
    lines.append(
        f"Session {latest_session} -> target execution {target_session} · "
        f"rebalance={'DUE' if rebalance_due else 'no'} ({cadence}, {period_key})"
    )

    # 4. Sync post-close momentum_universe + scan held holdings deterministically BEFORE Sentinel
    #    so Sentinel always trails stops upward and enforces daily AVOID governance vetoes!
    max_del = int(scfg.get("max_delay_sessions", 2))
    delayed_syms = [r["symbol"] for r in bs.active_delayed_symbols(PRIMARY_BOOK, max_delays=max_del)]
    kernel_rep_dir = Path(scfg.get("reports_dir") or KERNEL_REPORTS_DIR)
    p_nav = compute_book_nav(bs, PRIMARY_BOOK, current_prices, tax_cfg=tcfg)["raw_nav"]
    ref_uni = str(s["ratings"].get("momentum_universe", uni_name))
    mom_ser = pd.Series(dtype=float)

    if held_all or rebalance_due or delayed_syms:
        cand_moms = {}
        for sym in uni_syms:
            df = prices_map.get(sym)
            if df is not None and len(df) >= 254:
                c = df["Close"]
                cand_moms[sym] = float((c.iloc[-22] / c.iloc[-253] - 1.0) * 100.0)
        mom_ser = pd.Series(cand_moms, dtype=float)
        # Keep Pipeline's momentum_universe reference distribution 100% aligned with validated post-close EOD bars.
        if gate.passed and len(mom_ser) >= 50 and ref_uni.lower() == uni_name.lower():
            ds.store.put(
                safe_cache_key("momentum", ref_uni), "momentum", "kernel:eod_gate", mom_ser, latest_session
            )
        elif gate.passed and hasattr(ds, "momentum_universe"):
            try:
                ds.momentum_universe(ref_uni, refresh=True)
            except TypeError:
                ds.momentum_universe(ref_uni)

    held_rows: list[tuple[InvestmentMemo, str | None]] = []
    held_fails: list[str] = []
    held_attempted: set[str] = set()
    if held_all:
        # Sentinel-only daily scan must NOT overwrite LLM-audited memos in data/kernel_reports/ (nor write during dry-run).
        held_rows, held_fails = run_universe_scan(
            held_all,
            ds=ds,
            capital=p_nav,
            llm=False,
            reports_dir=kernel_rep_dir,
            persist_shared_state=False,
            save_reports=False,
            settings=s,
        )
        held_attempted = set(held_all)

    held_memos_map = {m.symbol: m for m, _ in held_rows}
    fallback_stops: dict[str, float] = {}
    for sym in held_all:
        if sym in held_memos_map or sym in stale_set:
            continue
        df = prices_map.get(sym)
        if isinstance(df, pd.DataFrame) and len(df) >= 60 and pd.notna(df["Close"].iloc[-1]):
            try:
                tf = technicals.analyze(df)
                px = float(tf.metrics["price"])
                st_px, _ = risk_mod.stop_loss(px, tf.metrics, s["risk"])
                fallback_stops[sym] = st_px
            except Exception:  # noqa: BLE001 - missing/partial price bars keep prior stop
                pass

    # 5. Run Sentinel exits & trailing stops on both books (with corp_actions split/bonus freeze protection)
    def _corp_actions(sym: str) -> list[dict]:
        if hasattr(ds, "corporate_actions"):
            env = ds.corporate_actions(sym)
            if env.ok and isinstance(env.data, list):
                return list(env.data)
        return []

    def _announcements(sym: str):
        env = ds.announcements(sym)
        return list(env.data or []) if env.ok else []

    sentinel = Sentinel(bs, scfg)
    sent_primary = sentinel.check_book(
        PRIMARY_BOOK, today=latest_session, prices_map=prices_map,
        memos_map=held_memos_map, fallback_stops=fallback_stops,
        announcements_fn=_announcements, corp_actions_fn=_corp_actions,
        stale_symbols=stale_set, dry_run=dry_run,
    )
    sent_shadow = sentinel.check_book(
        SHADOW_BOOK, today=latest_session, prices_map=prices_map,
        memos_map=held_memos_map, fallback_stops=fallback_stops,
        announcements_fn=_announcements, corp_actions_fn=_corp_actions,
        stale_symbols=stale_set, dry_run=dry_run,
    )
    if sent_primary.trailed_stops:
        lines.append(f"Sentinel trailing stops raised: {', '.join(sent_primary.trailed_stops)}")
    alerts.extend(sent_primary.alerts)

    # 6. Two-stage Scout: scan remaining finalists on rebalance / delayed-buy sessions (never re-scanning held_all)
    memos: list[InvestmentMemo] = []
    if rebalance_due or delayed_syms:
        must_include = list(dict.fromkeys(held_all + delayed_syms))
        if rebalance_due and len(uni_syms) > 20 and len(mom_ser) > 0:
            cutoff = max(0.0, float(s["ratings"].get("momentum_pct_min", 80.0)) - 5.0)
            finalists, dropped = prefilter_by_momentum(
                uni_syms, mom_ser, mom_ser, cutoff_pct=cutoff, must_include=must_include
            )
            lines.append(f"Scout finalists: {len(finalists)} (skipped {dropped} below-cutoff names)")
        elif rebalance_due:
            finalists = list(dict.fromkeys(must_include + uni_syms))
        else:
            finalists = must_include

        remaining_finalists = [sym for sym in finalists if sym not in held_attempted]
        rest_rows: list[tuple[InvestmentMemo, str | None]] = []
        rest_fails: list[str] = []
        if remaining_finalists:
            rest_rows, rest_fails = run_universe_scan(
                remaining_finalists,
                ds=ds,
                capital=p_nav,
                llm=False,
                reports_dir=kernel_rep_dir,
                persist_shared_state=False,
                save_reports=not dry_run,
                settings=s,
            )
        dedup_memos: dict[str, InvestmentMemo] = {}
        for m, _ in held_rows + rest_rows:
            dedup_memos[m.symbol] = m
        memos = list(dedup_memos.values())
        scan_fails = held_fails + rest_fails
        if scan_fails:
            lines.append(f"Scout scan warnings: {len(scan_fails)} symbol(s) failed deterministic analysis")
            alerts.append(f"Scout scan failed on {len(scan_fails)}/{len(finalists)} finalist(s): {scan_fails[0][:180]}")
    elif held_fails:
        lines.append(f"Sentinel held-stock scan warnings: {len(held_fails)} symbol(s) failed deterministic analysis")
        alerts.append(f"Sentinel held scan failed on {len(held_fails)}/{len(held_all)} stock(s): {held_fails[0][:180]}")

    # 7. Build deep auditor (isolated to data/kernel_reports/, persist_shared_state=False, locked Phase 1 settings)
    auditor_warnings: list[str] = []
    shadow_auditor_warnings: list[str] = []

    def _make_auditor(warn_sink: list[str]):
        if deep_auditor is not None:
            return deep_auditor

        def _audit(sym: str, cap: float, pf: dict) -> InvestmentMemo:
            pipe = Pipeline(
                service=ds,
                checkpoint=False,
                reports_dir=kernel_rep_dir,
                persist_shared_state=False,
                settings=s,
            )
            memo_out = pipe.run(sym, capital=cap, portfolio=pf, llm=True, research=True)["memo"]
            for mw in memo_out.warnings:
                if "LLM not used:" in mw or "LLM unavailable" in mw:
                    warn_sink.append(f"{sym}: {mw}")
            return memo_out

        return _audit

    auditor = _make_auditor(auditor_warnings)
    risk_guard = RiskGuard(bs, scfg)

    # 8. Propose + RiskGuard + Persist real intents FIRST (never block real orders behind shadow candidate audits!)
    primary_strat = KernelMomentumStrategy()
    shadow_strat = RulesMomentumStrategy()

    p_out = primary_strat.propose(StrategyContext(
        book_id=PRIMARY_BOOK, as_of=latest_session, memos=memos, current_prices=current_prices,
        rebalance_due=p_rebal_due, portfolio_cfg=pcfg, tax_cfg=tcfg, kernel_cfg=scfg, llm_cfg=lcfg,
        book_store=bs, deep_auditor=auditor, reviewer_fn=reviewer_fn, use_llm=use_llm,
        sentinel_exits={e.symbol for e in sent_primary.exits},
    ))
    s_out = shadow_strat.propose(StrategyContext(
        book_id=SHADOW_BOOK, as_of=latest_session, memos=memos, current_prices=current_prices,
        rebalance_due=s_rebal_due, portfolio_cfg=pcfg, tax_cfg=tcfg, kernel_cfg=scfg, llm_cfg=lcfg,
        book_store=bs, use_llm=False,
        sentinel_exits={e.symbol for e in sent_shadow.exits},
    ))

    # Surface ALL LLM auth/access/audit/reviewer failures on REAL selected trades into alerts.
    alerts.extend(_collect_llm_alerts(lcfg, use_llm, p_out.warnings, auditor_warnings))

    p_proposals = sent_primary.exits + p_out.proposals
    s_proposals = sent_shadow.exits + s_out.proposals
    p_risk = risk_guard.filter_and_clip(PRIMARY_BOOK, p_proposals, current_prices, broker_avail_cash=broker_avail_cash)
    s_risk = risk_guard.filter_and_clip(SHADOW_BOOK, s_proposals, current_prices)

    # Surface non-Reviewer RiskGuard blocks (halted book, frozen symbol, cash/cap rejections) into alerts.
    for rej in p_risk.rejected:
        why = str(rej.get("reason") or "")
        if not why.lower().startswith("reviewer "):
            alerts.append(f"RISK BLOCK {rej.get('side')} {rej.get('symbol')}: {why}")

    sim_brk = SimBroker(price_fn=current_prices.get)
    p_intents = s_intents = 0
    if not dry_run:
        for dec in p_out.decisions:
            bs.record_decision(
                PRIMARY_BOOK,
                as_of=latest_session,
                symbol=dec.symbol,
                action_proposed=dec.action_proposed,
                verdict=dec.verdict,
                reason=dec.reason,
                evidence_ids=dec.evidence_ids,
                decision_price=dec.decision_price,
                delay_count=dec.delay_count,
                replacement_symbol=dec.replacement_symbol,
                replacement_price=dec.replacement_price,
                selected=dec.selected,
            )
        p_intents = _persist_proposals_as_intents(bs, PRIMARY_BOOK, p_risk.approved, target_session, brk, alerts)
        s_intents = _persist_proposals_as_intents(bs, SHADOW_BOOK, s_risk.approved, target_session, sim_brk, alerts)
        # Only mark a book's rebalance period complete if that book was active (never burn rebalance while halted!).
        if p_rebal_due:
            bs.set_state("last_rebalance_period", period_key, scope=PRIMARY_BOOK)
        if s_rebal_due:
            bs.set_state("last_rebalance_period", period_key, scope=SHADOW_BOOK)

    # 7b. Post-commit shadow Reviewer pass over unallocated BUY candidates (skipped on dry_run; never jeopardizes real orders!)
    shadow_decs = []
    if p_rebal_due and use_llm and not dry_run and bool(scfg.get("review_all_buys", True)):
        already_handled = {d.symbol for d in p_out.decisions} | {p.symbol for p in p_out.proposals}
        try:
            shadow_decs, shadow_warns = primary_strat.review_unallocated_candidates(
                StrategyContext(
                    book_id=PRIMARY_BOOK, as_of=latest_session, memos=memos, current_prices=current_prices,
                    rebalance_due=True, portfolio_cfg=pcfg, tax_cfg=tcfg, kernel_cfg=scfg, llm_cfg=lcfg,
                    book_store=bs, deep_auditor=_make_auditor(shadow_auditor_warnings),
                    reviewer_fn=reviewer_fn, use_llm=True,
                    sentinel_exits={e.symbol for e in sent_primary.exits},
                ),
                already_handled=already_handled,
                projected_lots=p_out.projected_lots,
                on_decision=lambda dec: bs.record_decision(
                    PRIMARY_BOOK,
                    as_of=latest_session,
                    symbol=dec.symbol,
                    action_proposed=dec.action_proposed,
                    verdict=dec.verdict,
                    reason=dec.reason,
                    evidence_ids=dec.evidence_ids,
                    decision_price=dec.decision_price,
                    delay_count=dec.delay_count,
                    selected=False,
                ),
            )
            all_shadow_warns = shadow_warns + shadow_auditor_warnings
            if all_shadow_warns:
                lines.append(
                    f"Shadow BUY_CANDIDATE review warnings ({len(all_shadow_warns)}, real rebalance orders unaffected): "
                    f"{all_shadow_warns[0][:160]}"
                )
        except Exception as e:  # noqa: BLE001 - shadow pass must never fail or rollback real rebalance orders
            log.warning("shadow review_all_buys pass interrupted: %s", e)
            lines.append(
                f"Shadow BUY_CANDIDATE review interrupted after {len(shadow_decs)} stock(s) "
                f"(real rebalance orders safely queued): {type(e).__name__}: {str(e)[:140]}"
            )

    sel_decs = len(p_out.decisions)
    cand_decs = len(shadow_decs)
    dec_detail = f"{sel_decs} selected, {cand_decs} candidate-only" if cand_decs else str(sel_decs)
    lines.append(
        f"Intents queued for {target_session}: {PRIMARY_BOOK}={p_intents if not dry_run else len(p_risk.approved)}, "
        f"{SHADOW_BOOK}={s_intents if not dry_run else len(s_risk.approved)} "
        f"(Reviewer decisions: {dec_detail})"
    )

    # 8. Record daily NAV + check drawdown on both books
    b_n500 = _latest_index_close(ds, NIFTY500)
    b_m30 = _latest_index_close(ds, "MOMENTUM.NS")
    for bid in (PRIMARY_BOOK, SHADOW_BOOK):
        nv = compute_book_nav(bs, bid, current_prices, tax_cfg=tcfg)
        if not dry_run:
            row = bs.record_nav(
                bid, as_of=latest_session, raw_nav=nv["raw_nav"], modelled_nav=nv["modelled_nav"],
                cash=nv["cash"], modelled_cash=nv["modelled_cash"], equity_value=nv["equity_value"],
                bench_nifty500=b_n500, bench_mom30=b_m30,
            )
            dd_chk = risk_guard.evaluate_drawdown(bid, float(row["daily_drawdown_pct"]))
            if dd_chk.alert_triggered and bid == PRIMARY_BOOK:
                alerts.append(dd_chk.message)

    sc_prices = load_scorecard_prices(
        ds, bs, extra_prices=current_prices,
        horizon_days=int(scfg.get("attribution_horizon_days", 90)), today=latest_session,
    )
    sc = build_scorecard(bs, current_prices=sc_prices, kernel_cfg=scfg, tax_cfg=tcfg, today=latest_session)
    digest = format_cycle_digest(f"Niveshak Kernel Decide ({latest_session})", lines, alerts, sc)
    delivery = _dispatch_kernel_digest(f"Kernel Decide ({latest_session})", digest, s) if (notify and not dry_run) else {}
    tg_ok = (delivery.get("telegram") or (True, ""))[0] if delivery else True
    flushed = flush_failed_alerts() if (notify and not dry_run and tg_ok) else {"sent": 0, "remaining": 0}
    if not dry_run:
        bs.set_state("last_decide_at", now_ist.isoformat())

    return {
        "ok": True,
        "as_of": str(latest_session),
        "target_session_date": str(target_session),
        "dry_run": dry_run,
        "data_gate": gate.model_dump(mode="json"),
        "rebalance_due": rebalance_due,
        "primary_approved": [p.model_dump(mode="json") for p in p_risk.approved],
        "shadow_approved": [p.model_dump(mode="json") for p in s_risk.approved],
        "reviewer_decisions": sel_decs + cand_decs,
        "shadow_reviewer_decisions": cand_decs,
        "alerts": alerts,
        "scorecard": sc,
        "digest": digest,
        "delivery": delivery,
        "flushed_alerts": flushed.get("sent", 0),
    }


def run_execute(
    *,
    ds: DataService | None = None,
    broker: Broker | None = None,
    settings: dict | None = None,
    now_ist: datetime | None = None,
    dry_run: bool = False,
    notify: bool = True,
    lock_path: Path | None = None,
    force_window: bool = False,
) -> dict[str, Any]:
    """Morning execution cycle: execute MegaBull book, capture live LTPs, execute shadow SimBroker on identical LTPs."""
    _init_env()
    now_ist = (now_ist or datetime.now(IST)).astimezone(IST)
    wcfg: dict | None = (settings or {}).get("watch") if settings else None

    try:
        s = settings or get_settings()
        wcfg = s.get("watch") or {}
        with kernel_lock(lock_path):
            return _run_execute_locked(
                ds=ds, broker=broker, settings=s, now_ist=now_ist,
                dry_run=dry_run, notify=notify, force_window=force_window,
            )
    except KernelLockError as e:
        if notify and not dry_run:
            notify_failure(
                "kernel execute", "Skipped — another kernel process holds kernel.lock",
                detail=str(e), watch_cfg=wcfg,
            )
        raise
    except BrokerError as e:
        msg = f"MegaBull broker error ({type(e).__name__}): {e}"
        delivery = notify_failure("kernel execute", msg, watch_cfg=wcfg) if (notify and not dry_run) else {}
        return {"ok": False, "error": str(e), "alerts": [msg], "delivery": delivery}
    except Exception as e:
        if notify and not dry_run:
            notify_failure(
                "kernel execute", f"Unhandled {type(e).__name__}: {e}",
                detail=traceback.format_exc()[-1400:], watch_cfg=wcfg,
            )
        raise


def _run_execute_locked(
    *,
    ds: DataService | None,
    broker: Broker | None,
    settings: dict,
    now_ist: datetime,
    dry_run: bool,
    notify: bool,
    force_window: bool,
) -> dict[str, Any]:
    today = now_ist.date()
    s = isolate_kernel_settings(settings)
    scfg = s["kernel"]
    tcfg = s["tax"]
    wcfg = s["watch"]
    holidays = parse_holidays(scfg)

    ds = ds or get_service()
    bs = BookStore(ds.store)
    _ensure_phase1_books(bs, scfg)
    try:
        brk = broker or MegaBullBroker()
    except AuthExpiredError as e:
        if not dry_run:
            bs.set_book_status(PRIMARY_BOOK, "halted", f"401 API key missing/expired: {e}")
        alerts = [f"CRITICAL: MegaBull auth failed — {PRIMARY_BOOK} halted ({e})"]
        delivery = (
            notify_failure(
                "kernel execute", f"CRITICAL: MegaBull 401 — {PRIMARY_BOOK} halted",
                detail=str(e), watch_cfg=wcfg,
            )
            if (notify and not dry_run)
            else {}
        )
        return {"ok": False, "auth_expired": True, "alerts": alerts, "delivery": delivery}

    # 1. Execute primary MegaBull book
    p_trader = Trader(bs, brk, kernel_cfg=scfg, tax_cfg=tcfg)
    p_sum: ExecutionSummary = p_trader.execute_book(
        PRIMARY_BOOK, now_ist=now_ist, dry_run=dry_run, holidays=holidays, force_window=force_window
    )

    # 2. Capture live LTP for shadow-only symbols + recent Reviewer decisions (selected & candidate-only)
    #    so both paired veto attribution and full-BUY APPROVE-vs-VETO attribution use identical morning live prices.
    def _is_ltp_unmapped(dec: dict[str, Any]) -> bool:
        raw = dec.get("outcome_json")
        if not raw:
            return False
        try:
            return json.loads(raw).get("ltp_status") == "unmapped"
        except (TypeError, ValueError):
            return False

    shared_ltps = dict(p_sum.observed_ltps)
    if not p_sum.skipped_reason and not p_sum.auth_expired and not p_sum.market_closed:
        shadow_planned = bs.list_intents(SHADOW_BOOK, statuses=["PLANNED"], session_date=today)
        extra_syms = {i["symbol"] for i in shadow_planned}
        recent_decisions = [
            d for d in bs.list_decisions(PRIMARY_BOOK, limit=120)
            if d["verdict"] in ("APPROVE", "HALF", "DELAY", "VETO")
            and isinstance(d.get("as_of"), date)
            and 0 <= (today - d["as_of"]).days <= 7
            and not _is_ltp_unmapped(d)
            and (
                d.get("veto_exec_ltp") is None
                or (d.get("replacement_symbol") and d.get("replacement_exec_ltp") is None)
            )
        ]
        for d in recent_decisions:
            extra_syms.add(d["symbol"])
            if d.get("replacement_symbol"):
                extra_syms.add(d["replacement_symbol"])
        unmapped_syms: dict[str, str] = {}
        for sym in sorted(extra_syms - set(shared_ltps)):
            try:
                spec = brk.resolve_symbol(sym)
                shared_ltps[sym] = brk.ltp(spec.token, sym)
            except (InstrumentNotFoundError, InstrumentAmbiguousError) as e:
                unmapped_syms[sym] = str(e)[:120]
            except BrokerError:
                continue
        if not dry_run:
            for d in recent_decisions:
                upd: dict[str, Any] = {}
                if d["symbol"] in shared_ltps and d.get("veto_exec_ltp") is None:
                    upd["veto_exec_ltp"] = shared_ltps[d["symbol"]]
                rep = d.get("replacement_symbol")
                if rep and rep in shared_ltps and d.get("replacement_exec_ltp") is None:
                    upd["replacement_exec_ltp"] = shared_ltps[rep]
                if d["symbol"] in unmapped_syms and d.get("veto_exec_ltp") is None:
                    upd["outcome_json"] = json.dumps({
                        "ltp_status": "unmapped",
                        "symbol": d["symbol"],
                        "error": unmapped_syms[d["symbol"]],
                    })
                if upd:
                    bs.update_decision(d["id"], **upd)

    # 3. Execute rules_only shadow book on shared live LTPs — skip on primary MegaBull 401 so books stay aligned!
    if p_sum.auth_expired:
        s_sum = ExecutionSummary(book_id=SHADOW_BOOK, as_of=today, skipped_reason="primary broker auth expired (401)")
    else:
        s_book = bs.get_book(SHADOW_BOOK)
        s_lots: dict[str, tuple[int, float]] = {}
        for lt in bs.open_lots(SHADOW_BOOK):
            sym = lt["symbol"]
            q_prev, avg_prev = s_lots.get(sym, (0, 0.0))
            q_new = q_prev + int(lt["remaining_qty"])
            avg_new = (q_prev * avg_prev + int(lt["remaining_qty"]) * float(lt["buy_price"])) / max(q_new, 1)
            s_lots[sym] = (q_new, avg_new)

        def _shadow_px(sym: str) -> float | None:
            if sym in shared_ltps:
                return shared_ltps[sym]
            env = ds.prices(sym)
            if env.ok and isinstance(env.data, pd.DataFrame) and not env.data.empty:
                return float(env.data["Close"].iloc[-1])
            return None

        sim_brk = SimBroker(
            initial_cash=float(s_book["cash"]) if s_book else float(scfg.get("capital", 500_000.0)),
            brokerage_per_order=float(scfg.get("flat_brokerage_rs", 20.0)),
            price_fn=_shadow_px,
            market_open=not p_sum.market_closed,
            existing_holdings=s_lots,
        )
        s_trader = Trader(bs, sim_brk, kernel_cfg=scfg, tax_cfg=tcfg)
        s_sum = s_trader.execute_book(
            SHADOW_BOOK, now_ist=now_ist, dry_run=dry_run, holidays=holidays,
            shared_ltps=shared_ltps, force_window=force_window,
        )

    alerts = list(p_sum.alerts)
    if p_sum.expired_stale > 0:
        alerts.append(f"{p_sum.expired_stale} queued order intent(s) expired unexecuted before {today}")
    if p_sum.skipped_buys > 0:
        alerts.append(f"{p_sum.skipped_buys} buy order(s) skipped (gap/cash/frozen/cap — see `niveshak kernel book`)")
    if p_sum.skipped_reason and "halted" in p_sum.skipped_reason.lower():
        pending_today = bs.list_intents(PRIMARY_BOOK, statuses=["PLANNED"], session_date=today)
        if pending_today:
            alerts.append(f"{len(pending_today)} planned order(s) NOT executed: {p_sum.skipped_reason}")
    if not dry_run and not p_sum.skipped_reason and not p_sum.auth_expired and not p_sum.market_closed:
        try:
            rec = bs.reconcile_book(PRIMARY_BOOK, brk)
            if not rec.ok:
                alerts.append(f"Post-execute reconciliation mismatch; frozen: {', '.join(rec.newly_frozen)}")
        except BrokerError as e:
            alerts.append(f"Post-execute reconciliation failed: {e}")

    lines = [
        f"{PRIMARY_BOOK}: sells={p_sum.filled_sells}, buys={p_sum.filled_buys}, "
        f"skipped={p_sum.skipped_buys}, rejected={p_sum.rejected}, unknown={p_sum.unknown}"
        + (f" ({p_sum.skipped_reason})" if p_sum.skipped_reason else ""),
        f"{SHADOW_BOOK}: sells={s_sum.filled_sells}, buys={s_sum.filled_buys}, skipped={s_sum.skipped_buys}"
        + (f" ({s_sum.skipped_reason})" if s_sum.skipped_reason else ""),
    ]
    # Send digest whenever anything executed, skipped, expired, recovered, or alerted (stay quiet on no-op retry ticks).
    had_activity = bool(
        p_sum.filled_sells
        or p_sum.filled_buys
        or p_sum.skipped_buys
        or p_sum.expired_stale
        or p_sum.rejected
        or p_sum.unknown
        or p_sum.recovered
        or alerts
    )
    sc_prices = load_scorecard_prices(
        ds, bs, extra_prices=shared_ltps,
        horizon_days=int(scfg.get("attribution_horizon_days", 90)), today=today,
    )
    sc = build_scorecard(bs, current_prices=sc_prices, kernel_cfg=scfg, tax_cfg=tcfg, today=today)
    digest = format_cycle_digest(f"Niveshak Kernel Execute ({today} {now_ist:%H:%M} IST)", lines, alerts, sc)
    if p_sum.auth_expired and notify and not dry_run:
        delivery = notify_failure(
            "kernel execute", f"CRITICAL: MegaBull 401 — {PRIMARY_BOOK} halted",
            detail="; ".join(alerts), watch_cfg=wcfg,
        )
        flushed = {"sent": 0, "remaining": 0}
    else:
        delivery = (
            _dispatch_kernel_digest(f"Kernel Execute ({today})", digest, s)
            if (notify and not dry_run and had_activity)
            else {}
        )
        tg_ok = (delivery.get("telegram") or (True, ""))[0] if delivery else True
        flushed = flush_failed_alerts() if (notify and not dry_run and tg_ok) else {"sent": 0, "remaining": 0}
    if not dry_run:
        bs.set_state("last_execute_at", now_ist.isoformat())

    return {
        "ok": not p_sum.auth_expired and p_sum.unknown == 0,
        "as_of": str(today),
        "dry_run": dry_run,
        "primary": p_sum.model_dump(mode="json"),
        "shadow": s_sum.model_dump(mode="json"),
        "alerts": alerts,
        "scorecard": sc,
        "digest": digest,
        "delivery": delivery,
        "flushed_alerts": flushed.get("sent", 0),
    }
