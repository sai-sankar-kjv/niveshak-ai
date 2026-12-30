# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Daily passive portfolio watchdog (`niveshak watch`): deterministic checks, dedup, holiday guard, critical-only LLM."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field
from sqlalchemy import Boolean, Column, Date, DateTime, Integer, MetaData, String, Table, Text, insert, select

from niveshak.analytics import macro as macro_mod
from niveshak.analytics import tax
from niveshak.analytics.crowding import CROWDING_FILENAME, load_latest_crowding
from niveshak.config import ROOT, get_settings
from niveshak.data.cache import Store
from niveshak.data.providers.news import names_company
from niveshak.data.providers.yahoo import MACRO_PROXIES, NIFTY500
from niveshak.learning.calibration import drift_status
from niveshak.learning.challengers import CHALLENGERS, ProposalStore, compare_challengers
from niveshak.learning.reflector import run_postmortems
from niveshak.ledger import Ledger, readiness, rules_version, track_record
from niveshak.models import InvestmentMemo, Rating
from niveshak.reports.render import load_memo

log = logging.getLogger(__name__)

_watch_meta = MetaData()
watch_alerts = Table(
    "watch_alerts",
    _watch_meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True)),
    Column("as_of", Date, index=True),
    Column("dedup_key", String(160), unique=True, index=True),
    Column("severity", String(16), index=True),  # critical | warning | info
    Column("category", String(32), index=True),
    Column("symbol", String(32), nullable=True, index=True),
    Column("title", String(200)),
    Column("detail", Text),
    Column("notified", Boolean, default=False),
)
watch_state = Table(
    "watch_state",
    _watch_meta,
    Column("key", String(64), primary_key=True),
    Column("value", Text),
    Column("updated_at", DateTime(timezone=True)),
)

_HIGH_IMPACT_ANN_RE = re.compile(
    r"financial results|quarterly results|half[- ]yearly results|sebi|resignation|statutory auditor|"
    r"forensic|fraud|default|insolvency|cirp|demerger|buy ?back|bonus issue|stock split|sub[- ]division|"
    r"penalty|show cause|clarification|order (?:win|inflow)|acquisition|amalgamation|merger",
    re.IGNORECASE,
)
_ROUTINE_ANN_RE = re.compile(
    r"trading window|loss of share certificate|duplicate share certificate|newspaper (?:publication|advertisement)|"
    r"schedule of analyst|investor meet|intimation of.*conference|esop|allotment of.*equity shares under|"
    r"reconciliation of share capital",
    re.IGNORECASE,
)
_SEVERE_NEWS_RE = re.compile(
    r"usfda|form\s*483|warning letter|import alert|sebi\b.*(?:order|ban|bar|probe|penalty|raid)|"
    r"\b(?:ed|cbi|income[- ]tax)\s+raid|search and seizure|whistleblower|accounting fraud|"
    r"(?:auditor|cfo|ceo|md)\s+resign|plant\s+(?:fire|shutdown|closure|blast)|default(?:s|ed)?\s+on\s+(?:loan|debt|bond)|"
    r"insolvency|cirp|downgrade(?:s|d)?\b.*(?:sell|underperform|target)",
    re.IGNORECASE,
)

_NEWS_TRIAGE_SYSTEM = """You are a senior Indian equity risk monitor triaging fresh 48-hour news headlines for holdings.
Your job is STRICT, LOW-NOISE alerting — silence is preferred unless news is genuinely thesis-material and ADVERSE.
Rules:
- Flag ONLY genuinely material ADVERSE news that could hurt the stock or break the investment thesis:
  * severity="critical": USFDA Form 483 / warning letter / import alert, SEBI/ED/CBI enforcement or raid,
    accounting fraud, debt default, plant fire/shutdown, auditor/CEO/CFO sudden exit, major contract loss,
    or severe earnings/guidance shock.
  * severity="warning": major brokerage downgrade or steep target cut, tax/GST/regulatory demand notice,
    large promoter/PE stake sale, or material margin/demand headwind or litigation setback.
- IGNORE and DO NOT return: routine price wraps ("shares up/down 2%"), listicles ("5 stocks to buy/watch"),
  generic sector chatter, routine results-date or dividend notices, or positive/neutral news.
- Items marked "incident": true are cyber/data incidents. Use severity="critical" only for a large unrecovered loss,
  customer data leak, multi-day outage, RBI/SEBI penalty or restriction, insider involvement, or a repeat incident;
  use "warning" when recovered or contained.
- Return ONLY IDs from the provided headline list (never invent IDs). Keep `reason` under 20 words, plain English."""

_JUDGED_KEEP_DAYS = 60
_TRIAGE_CAP = 40


class _NewsFlag(BaseModel):
    id: str
    severity: Literal["critical", "warning"]
    reason: str


class _NewsTriageOut(BaseModel):
    flagged: list[_NewsFlag] = Field(default_factory=list)


class WatchAlert(BaseModel):
    severity: Literal["critical", "warning", "info"]
    category: str
    symbol: str | None = None
    title: str
    detail: str
    dedup_key: str


class WatchReport(BaseModel):
    as_of: date
    latest_market_date: date | None = None
    is_holiday: bool = False
    market_regime: str = "unknown"
    india_vix: float | None = None
    holdings_checked: int = 0
    alerts: list[WatchAlert] = Field(default_factory=list)
    suppressed_duplicates: int = 0
    llm_notes: dict[str, str] = Field(default_factory=dict)
    stale_symbols: list[str] = Field(default_factory=list)
    report_path: str | None = None
    delivery: dict[str, list] = Field(default_factory=dict)


class WatchStore:
    """SQLite persistence for deduplicated alert history and watchdog state."""

    def __init__(self, store: Store):
        self.store = store
        _watch_meta.create_all(store.engine)

    def has_key(self, dedup_key: str) -> bool:
        with self.store.engine.connect() as c:
            row = c.execute(select(watch_alerts.c.id).where(watch_alerts.c.dedup_key == dedup_key).limit(1)).first()
            return row is not None

    def record_alerts(self, as_of: date, alerts: list[WatchAlert], notified: bool = False) -> None:
        now = datetime.now(UTC)
        with self.store._lock, self.store.engine.begin() as c:
            for a in alerts:
                exists = c.execute(select(watch_alerts.c.id).where(watch_alerts.c.dedup_key == a.dedup_key).limit(1)).first()
                if exists:
                    continue
                c.execute(insert(watch_alerts).values(
                    created_at=now, as_of=as_of, dedup_key=a.dedup_key, severity=a.severity,
                    category=a.category, symbol=a.symbol, title=a.title[:200], detail=a.detail, notified=notified,
                ))

    def recent_alerts(self, limit: int = 50, days: int | None = None) -> list[dict]:
        q = select(watch_alerts).order_by(watch_alerts.c.created_at.desc()).limit(limit)
        if days is not None:
            cutoff = date.today() - timedelta(days=days)
            q = select(watch_alerts).where(watch_alerts.c.as_of >= cutoff).order_by(watch_alerts.c.created_at.desc()).limit(limit)
        with self.store.engine.connect() as c:
            return [dict(r) for r in c.execute(q).mappings().all()]

    def get_state(self, key: str) -> str | None:
        with self.store.engine.connect() as c:
            row = c.execute(select(watch_state.c.value).where(watch_state.c.key == key)).first()
            return row[0] if row else None

    def set_state(self, key: str, value: str) -> None:
        now = datetime.now(UTC)
        with self.store._lock, self.store.engine.begin() as c:
            c.execute(watch_state.delete().where(watch_state.c.key == key))
            c.execute(insert(watch_state).values(key=key, value=value, updated_at=now))

    def clear_state_except(self, prefix: str, keep: set[str]) -> None:
        """Delete ``prefix<name>`` state rows whose name is not in ``keep``."""
        with self.store._lock, self.store.engine.begin() as c:
            keys = [r[0] for r in c.execute(select(watch_state.c.key).where(watch_state.c.key.startswith(prefix)))]
            drop = [k for k in keys if k[len(prefix):] not in keep]
            if drop:
                c.execute(watch_state.delete().where(watch_state.c.key.in_(drop)))

    def prior_severities(self, category: str, symbol: str, since: date) -> set[str]:
        q = select(watch_alerts.c.severity).where(
            watch_alerts.c.category == category, watch_alerts.c.symbol == symbol, watch_alerts.c.as_of >= since
        )
        with self.store.engine.connect() as c:
            return {r[0] for r in c.execute(q)}


def _latest_memo_for(reports_root: Path, symbol: str) -> InvestmentMemo | None:
    if not reports_root.exists():
        return None
    for folder in sorted((p for p in reports_root.iterdir() if p.is_dir()), reverse=True):
        p = folder / f"{symbol}.json"
        if p.exists():
            try:
                return load_memo(p)
            except Exception:  # noqa: BLE001
                continue
    return None


def _latest_plan_json(reports_root: Path) -> tuple[str, dict] | None:
    if not reports_root.exists():
        return None
    for folder in sorted((p for p in reports_root.iterdir() if p.is_dir()), reverse=True):
        p = folder / "portfolio_plan.json"
        if p.exists():
            try:
                return folder.name, json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
    return None


def _has_full_scan_this_month(reports_root: Path, today: date, min_memos: int) -> bool:
    if not reports_root.exists():
        return False
    prefix = f"{today:%Y-%m}-"
    skip_names = {"portfolio_plan.json", CROWDING_FILENAME}
    for folder in reports_root.iterdir():
        if folder.is_dir() and folder.name.startswith(prefix):
            cnt = sum(1 for p in folder.glob("*.json") if p.name not in skip_names)
            if cnt >= min_memos:
                return True
            cp = folder / CROWDING_FILENAME
            if cp.exists():
                try:
                    cobj = json.loads(cp.read_text(encoding="utf-8"))
                    if int(cobj.get("universe_size") or 0) >= min_memos and cnt >= 10:
                        return True
                except Exception:  # noqa: BLE001
                    pass
    return False


def _regime_short(regime_text: str) -> str:
    low = (regime_text or "").lower()
    for k in ("bull", "neutral", "correction", "bear"):
        if low.startswith(k):
            return k
    return "unknown"


def _stop_for_holding(sym: str, df: pd.DataFrame, memo: InvestmentMemo | None) -> tuple[float | None, str]:
    if memo and memo.invalidation_price:
        return float(memo.invalidation_price), memo.invalidation_rule or "memo invalidation stop"
    if len(df) >= 200:
        s200 = float(df["Close"].rolling(200).mean().iloc[-1])
        return round(s200, 2), "200-DMA fallback stop"
    return None, ""


def _bhav_row(bhav: pd.DataFrame | None, sym: str) -> tuple[pd.Series | None, date | None]:
    if bhav is None or sym not in bhav.index:
        return None, None
    row = bhav.loc[sym]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    day = row.get("date")
    if day is None or pd.isna(day):
        return None, None
    return row, pd.Timestamp(day).date()


def _with_bhavcopy_bar(df: pd.DataFrame, row: pd.Series | None, day: date | None) -> pd.DataFrame:
    """Append NSE's bar when Yahoo lags. Only when NSE's previous close matches Yahoo's last adjusted close within
    1.5%, so an ex-split/bonus/dividend date never injects a fake drop."""
    if row is None or day is None or day <= df.index[-1].date():
        return df
    last, prev = float(df["Close"].iloc[-1]), row.get("prev_close")
    if prev is None or pd.isna(prev) or last <= 0 or abs(float(prev) / last - 1.0) > 0.015:
        return df
    bar = {c: float(row[c.lower()]) for c in ("Open", "High", "Low", "Close", "Volume") if c.lower() in row}
    return pd.concat([df, pd.DataFrame([bar], index=pd.DatetimeIndex([pd.Timestamp(day)]))])


def _previous_close(
    ds, sym: str, df: pd.DataFrame, bench_df: pd.DataFrame | None, row: pd.Series | None, day: date | None
) -> float | None:
    """Close of the previous trading session, or None when it cannot be known (never compare across a gap)."""
    bar_date, prev_bar_date = df.index[-1].date(), df.index[-2].date()
    last_prev = float(df["Close"].iloc[-2])
    sessions = [d.date() for d in bench_df.index[-30:]] if bench_df is not None else []
    if day is not None and day < bar_date:
        sessions.append(day)
    prev_session = max((d for d in sessions if d < bar_date), default=None)
    missing = prev_session is not None and prev_bar_date < prev_session
    nse_prev = row.get("prev_close") if row is not None and day == bar_date else None
    nse_prev = None if nse_prev is None or pd.isna(nse_prev) else float(nse_prev)
    # A disagreeing NSE previous close also reveals a gap when the index lacks that day too.
    differs = nse_prev is not None and last_prev > 0 and abs(nse_prev / last_prev - 1.0) > 0.015
    if not missing and not differs:
        return last_prev

    from niveshak.kernel.sentinel import _SPLIT_BONUS_RE, _has_recent_split_or_bonus, _parse_ex_date

    env = ds.corporate_actions(sym) if hasattr(ds, "corporate_actions") else None
    if env is None or not env.ok:
        # Cannot verify ex-dates / splits; fail closed (report stale_data) rather than risk a false -50% shock.
        return None
    actions = env.data or []
    if not missing:
        # On an ex-date the two closes differ by design; Yahoo's adjusted one is the right comparison.
        ex_dates = (_parse_ex_date(a.get("ex_date")) for a in actions)
        return last_prev if any(d and prev_bar_date < d <= bar_date for d in ex_dates) else nse_prev
    # NSE's raw prices are unadjusted, so never bridge a gap that spans a split or bonus (including mid-gap!).
    for act in actions:
        text = " ".join(str(act.get(k) or "") for k in ("subject", "purpose", "action", "kind", "detail"))
        ex_d = _parse_ex_date(act.get("ex_date") or act.get("exDate") or act.get("date"))
        if ex_d and prev_bar_date < ex_d <= bar_date and _SPLIT_BONUS_RE.search(text):
            return None
    if any(_has_recent_split_or_bonus(actions, d) for d in (prev_bar_date, bar_date)):
        return None
    if nse_prev is not None:
        return nse_prev
    if row is not None and day is not None and day == prev_session:
        return float(row["close"])
    return None


def _incident_item(symbol: str, item, *, filing: bool) -> bool:
    """A filing or headline handled by the incident alert, so it must not also appear as a filing/news alert."""
    if not filing and symbol in macro_mod.EXCHANGE_TICKERS:
        return False
    return macro_mod.is_security_incident(item)


def _resolve_ssl_cert_file(watch_cfg: dict) -> str | None:
    if os.environ.get("SSL_CERT_FILE"):
        return os.environ["SSL_CERT_FILE"]
    explicit = (watch_cfg.get("ssl_cert_file") or "").strip()
    if explicit and Path(explicit).is_file():
        return explicit
    default_ca = ROOT / "benchmarks" / "results" / "raw" / "ca-bundle.pem"
    return str(default_ca) if default_ca.is_file() else None


def _default_news_triager(items: list[dict], settings: dict) -> list[dict]:
    """One batched quick-model LLM call over all fresh holding headlines; returns [{id, severity, reason}]."""
    from niveshak.agents.llm import complete_json

    lcfg = settings.get("llm") or {}
    model = lcfg.get("quick_model")
    if not model or not items:
        return []
    out = complete_json(
        model,
        _NEWS_TRIAGE_SYSTEM,
        json.dumps({"headlines": items}, ensure_ascii=False),
        _NewsTriageOut,
        temperature=0.1,
        timeout=min(float(lcfg.get("timeout_s", 120)), 45.0),
    )
    return [f.model_dump() for f in out.flagged]


def _default_llm_runner(symbol: str, capital: float, portfolio: dict | None, watch_cfg: dict) -> str:
    from niveshak.agents.graph import Pipeline

    ca = _resolve_ssl_cert_file(watch_cfg)
    if ca and not os.environ.get("SSL_CERT_FILE"):
        os.environ["SSL_CERT_FILE"] = ca
    pipe = Pipeline(checkpoint=False)
    res = pipe.run(symbol, capital=capital, portfolio=portfolio, llm=True, research=True)
    memo: InvestmentMemo = res["memo"]
    parts = [f"{memo.rating.value} (score {memo.composite_score}/100, confidence {memo.confidence})"]
    if not memo.llm_models:
        why = next((w for w in memo.warnings if "LLM" in w), "LLM unavailable")
        parts.append(f"⚠️ auto-LLM unavailable ({why[:120]})")
    if memo.human_review:
        parts.append("⚠️ human review hold")
    if memo.bear_case:
        parts.append(f"Key risk: {memo.bear_case[0][:180]}")
    elif memo.thesis:
        parts.append(memo.thesis[0][:180])
    if res.get("paths") and res["paths"].get("html"):
        parts.append(f"Report: {res['paths']['html']}")
    return " · ".join(parts)


def run_watch(
    ds,
    portfolio: dict | None,
    settings: dict | None = None,
    *,
    today: date | None = None,
    dry_run: bool = False,
    force: bool = False,
    use_llm: bool | None = None,
    refresh_prices: bool = True,
    llm_runner=None,
    news_triager=None,
    reports_root: Path | None = None,
) -> WatchReport:
    """Evaluate all 18 portfolio & market watchdog triggers, deduplicate, and optionally deep-check critical alerts."""
    s = settings or get_settings()
    wcfg = dict(s.get("watch") or {})
    pf = portfolio or {}
    today = today or date.today()
    rep_root = reports_root or Path(s["reports_dir"])
    wstore = WatchStore(ds.store)

    # Consolidate holdings by symbol
    holdings: dict[str, list[dict]] = {}
    for h in pf.get("holdings") or []:
        sym = str(h.get("symbol") or "").upper().strip()
        if sym and int(h.get("qty") or 0) > 0:
            holdings.setdefault(sym, []).append(h)

    # Market regime, VIX & NSE holiday guard
    bench_env = ds.index_prices(NIFTY500, refresh=refresh_prices)
    bench_df = bench_env.data if bench_env.ok else None
    if not isinstance(bench_df, pd.DataFrame) or bench_df.empty:
        bench_df = None
    bhav_env = ds.bhavcopy(refresh=refresh_prices) if holdings and hasattr(ds, "bhavcopy") else None
    bhav = bhav_env.data if (bhav_env and bhav_env.ok and isinstance(bhav_env.data, pd.DataFrame)) else None
    # Latest session = the later of the index and NSE's daily file; if neither moved, it is a holiday.
    market_days = [bench_df.index[-1].date()] if bench_df is not None else []
    if bhav is not None and not bhav.empty:
        market_days.append(pd.Timestamp(bhav["date"].iloc[0]).date())
    latest_mkt_date = max(market_days, default=None)
    prev_mkt_date_str = wstore.get_state("last_market_date")
    prev_mkt_date = date.fromisoformat(prev_mkt_date_str) if prev_mkt_date_str else None
    is_holiday = bool(
        latest_mkt_date is not None
        and latest_mkt_date < today
        and prev_mkt_date is not None
        and latest_mkt_date <= prev_mkt_date
    )
    listed_holidays = {str(d) for d in (s.get("kernel") or {}).get("nse_holidays") or []}
    quiet_day = today.weekday() >= 5 or today.isoformat() in listed_holidays

    regime_full, _ = macro_mod._regime(bench_df)
    regime_key = _regime_short(regime_full)

    vix_env = ds.index_prices(MACRO_PROXIES["india_vix"], refresh=refresh_prices)
    vix_val = float(vix_env.data["Close"].iloc[-1]) if (vix_env.ok and not vix_env.data.empty) else None

    raw_alerts: list[WatchAlert] = []
    drop_thr = float(wcfg.get("daily_drop_alert_pct", -5.0))
    jump_thr = float(wcfg.get("daily_jump_alert_pct", 8.0))
    midweek_breach_pct = float(wcfg.get("midweek_stop_breach_pct", 5.0))
    stop_near_pct = float(wcfg.get("stop_near_pct", 3.0))
    ltcg_days = int(wcfg.get("ltcg_alert_days", 30))
    vix_thr = float(wcfg.get("vix_alert_threshold", 22.0))
    ann_lookback = int(wcfg.get("announcement_lookback_days", 3))
    min_monthly_memos = int(wcfg.get("monthly_rebalance_min_memos", 100))
    fall_sessions = int(wcfg.get("slow_fall_sessions", 10) or 0)
    fall_thr = wcfg.get("slow_fall_alert_pct", -15.0)
    fall_reset = float(wcfg.get("slow_fall_reset_pct", -10.0))
    incident_days = macro_mod.incident_lookback(s)
    incidents: dict[str, list] = {}
    news_by_sym: dict[str, list] = {}
    fall_state: dict[str, str] = {}
    stale: list[str] = []

    # Shared NSE microstructure feeds (fetched once per run)
    surv_env = ds.surveillance(refresh=refresh_prices) if holdings else None
    surv_map = surv_env.data if (surv_env and surv_env.ok and isinstance(surv_env.data, dict)) else {}
    bands_env = ds.price_bands(refresh=refresh_prices) if holdings else None
    bands_map = bands_env.data if (bands_env and bands_env.ok and isinstance(bands_env.data, dict)) else {}

    iso_week = f"{today.isocalendar().year}-W{today.isocalendar().week:02d}"

    # --- Per-holding checks (Triggers 1-6, 8, 9) ---
    for sym, lots in holdings.items():
        memo = _latest_memo_for(rep_root, sym)
        tot_qty = sum(int(h["qty"]) for h in lots)
        avg_cost = sum(int(h["qty"]) * float(h["avg_cost"]) for h in lots) / max(tot_qty, 1)

        px_env = ds.prices(sym, refresh=refresh_prices)
        df = px_env.data if (px_env.ok and isinstance(px_env.data, pd.DataFrame) and not px_env.data.empty) else None
        bhav_row, bhav_day = _bhav_row(bhav, sym)
        if df is not None:
            df = _with_bhavcopy_bar(df, bhav_row, bhav_day)
        last_close = float(df["Close"].iloc[-1]) if df is not None else None
        bar_date = df.index[-1].date() if df is not None else None
        offline = bool(px_env.stale or bench_env.stale)
        if (
            df is None
            or (latest_mkt_date is not None and bar_date < latest_mkt_date)
            or (offline and not quiet_day)
        ):
            stale.append(sym)

        if df is not None and last_close is not None and bar_date is not None:
            stop_px, stop_rule = _stop_for_holding(sym, df, memo)
            # Trigger 1 & 2: Stop-loss breach (holiday-safe weekly close; severe >5% breach & mid-week warning Mon-Thu)
            if stop_px and stop_px > 0:
                gap_pct = (last_close / stop_px - 1.0) * 100.0
                # On a holiday Friday, Thursday's bar is the week's final close once today is Friday/weekend.
                is_week_end = (bar_date.weekday() == 4) or (
                    today.weekday() >= 4 and bar_date.isocalendar()[:2] == today.isocalendar()[:2]
                )
                if last_close < stop_px and is_week_end:
                    raw_alerts.append(WatchAlert(
                        severity="critical", category="stop_breach", symbol=sym,
                        title=f"{sym} closed week below stop-loss",
                        detail=(
                            f"Close Rs {last_close:,.2f} < stop Rs {stop_px:,.2f} "
                            f"({gap_pct:+.1f}%, {stop_rule}). Review exit."
                        ),
                        dedup_key=f"stop_weekly:{sym}:{iso_week}",
                    ))
                elif gap_pct <= -midweek_breach_pct:
                    raw_alerts.append(WatchAlert(
                        severity="critical", category="stop_breach", symbol=sym,
                        title=f"{sym} fell >{midweek_breach_pct:g}% below stop mid-week",
                        detail=f"Close Rs {last_close:,.2f} vs stop Rs {stop_px:,.2f} ({gap_pct:+.1f}% on {bar_date}).",
                        dedup_key=f"stop_midweek:{sym}:{bar_date}",
                    ))
                elif last_close < stop_px:
                    raw_alerts.append(WatchAlert(
                        severity="warning", category="stop_breach_midweek", symbol=sym,
                        title=f"{sym} closed {abs(gap_pct):.1f}% below weekly stop mid-week",
                        detail=(
                            f"Close Rs {last_close:,.2f} < weekly stop Rs {stop_px:,.2f} ({stop_rule}). "
                            "Monitor Friday's weekly close for confirmation."
                        ),
                        dedup_key=f"stop_midweek_warn:{sym}:{iso_week}",
                    ))
                elif 0.0 <= gap_pct <= stop_near_pct:
                    # Trigger 6: Approaching stop-loss
                    raw_alerts.append(WatchAlert(
                        severity="warning", category="stop_near", symbol=sym,
                        title=f"{sym} within {gap_pct:.1f}% of stop-loss",
                        detail=f"Close Rs {last_close:,.2f} vs weekly stop Rs {stop_px:,.2f} ({stop_rule}).",
                        dedup_key=f"stop_near:{sym}:{iso_week}",
                    ))

            # Trigger 4: Sharp single-day price shock (skip on NSE holidays when bar hasn't advanced)
            if not is_holiday and len(df) >= 2:
                prev_close = _previous_close(ds, sym, df, bench_df, bhav_row, bhav_day)
                if prev_close is None:
                    stale.append(sym)  # say so rather than skip the drop check silently
                elif prev_close > 0:
                    day_chg = (last_close / prev_close - 1.0) * 100.0
                    if day_chg <= drop_thr or day_chg >= jump_thr:
                        verb = "dropped" if day_chg < 0 else "jumped"
                        raw_alerts.append(WatchAlert(
                            severity="critical", category="price_shock", symbol=sym,
                            title=f"{sym} {verb} {day_chg:+.1f}% in one session",
                            detail=(
                                f"Close Rs {last_close:,.2f} (prev Rs {prev_close:,.2f}) on {bar_date}; "
                                f"qty {tot_qty}, avg Rs {avg_cost:,.2f}."
                            ),
                            dedup_key=f"price_shock:{sym}:{bar_date}",
                        ))

            # Slow multi-session fall: once per fall, re-armed only after recovering above the reset level
            if fall_sessions > 0 and fall_thr is not None and not is_holiday and len(df) > fall_sessions:
                window = df["Close"].iloc[-fall_sessions - 1:]
                # A <= -45% single bar is an unadjusted split or bad data, not a fall.
                if window.pct_change().min() > -0.45:
                    fall = (last_close / float(window.iloc[0]) - 1.0) * 100.0
                    active = wstore.get_state(f"slow_fall:{sym}")
                    if fall <= float(fall_thr):
                        if force or not active:
                            since = window.index[0].date()
                            mine = (last_close / avg_cost - 1.0) * 100.0 if avg_cost > 0 else 0.0
                            first_buy = min(str(h["buy_date"]) for h in lots)
                            before = f" The fall began before you bought on {first_buy}." if first_buy > str(since) else ""
                            raw_alerts.append(WatchAlert(
                                severity="warning", category="slow_fall", symbol=sym,
                                title=f"{sym} fell {abs(fall):.1f}% over {fall_sessions} sessions",
                                detail=(
                                    f"Rs {float(window.iloc[0]):,.2f} ({since}) to Rs {last_close:,.2f} ({bar_date}). "
                                    f"Your position: {mine:+.1f}% vs avg cost Rs {avg_cost:,.2f}.{before}"
                                ),
                                dedup_key=f"slow_fall:{sym}:{bar_date}",
                            ))
                            fall_state[sym] = bar_date.isoformat()
                    elif active and fall > fall_reset:
                        fall_state[sym] = ""

            # Trigger 8: LTCG 30-day milestone checked per individual lot (not gated by consolidated avg_cost)
            for h in lots:
                bd = h["buy_date"] if isinstance(h["buy_date"], date) else date.fromisoformat(str(h["buy_date"]))
                qdate = tax.ltcg_qualifies_date(bd)
                rem = (qdate - today).days
                if 0 <= rem <= ltcg_days:
                    gain = (last_close - float(h["avg_cost"])) * int(h["qty"])
                    if gain > 0:
                        raw_alerts.append(WatchAlert(
                            severity="warning", category="ltcg_milestone", symbol=sym,
                            title=f"{sym} lot qualifies for LTCG in {rem} day(s)",
                            detail=(
                                f"Lot {h['qty']} sh bought {bd} reaches 12m LTCG on {qdate} "
                                f"(unrealised gain ~Rs {gain:,.0f}). Avoid unnecessary STCG exit."
                            ),
                            dedup_key=f"ltcg:{sym}:{bd}",
                        ))

        # Trigger 3: NSE surveillance (ASM Stage I = warning/caution; Stage II/III/IV, GSM, ESM & <=5% bands = critical)
        s_info = surv_map.get(sym)
        if s_info and s_info.get("flags"):
            from niveshak.data.providers.nse import is_hard_surveillance

            flag_str = ", ".join(s_info["flags"])
            if is_hard_surveillance(s_info):
                raw_alerts.append(WatchAlert(
                    severity="critical", category="surveillance", symbol=sym,
                    title=f"{sym} on severe NSE surveillance ({flag_str})",
                    detail=(
                        f"Exchange placed {sym} under {flag_str}. Check tighter circuit bands, "
                        "trade-to-trade delivery restrictions, and governance."
                    ),
                    dedup_key=f"surv:{sym}:{flag_str}",
                ))
            else:
                raw_alerts.append(WatchAlert(
                    severity="warning", category="surveillance", symbol=sym,
                    title=f"{sym} added to NSE surveillance ({flag_str})",
                    detail=(
                        f"Exchange placed {sym} under {flag_str} (mildest tier — stricter margin for leveraged traders; "
                        "cash delivery holdings are unaffected). Caution only, not a sell signal: avoid adding more "
                        "and keep your weekly stop."
                    ),
                    dedup_key=f"surv:{sym}:{flag_str}",
                ))
        b_info = bands_map.get(sym)
        if b_info and b_info.get("band") is not None and float(b_info["band"]) <= 5.0:
            band = float(b_info["band"])
            raw_alerts.append(WatchAlert(
                severity="critical", category="circuit_band", symbol=sym,
                title=f"{sym} restricted to {band:g}% circuit band",
                detail=(
                    f"NSE sec_list band={b_info.get('band_raw')}, series={b_info.get('series')}. "
                    "Elevated liquidity/volatility risk."
                ),
                dedup_key=f"band:{sym}:{band:g}",
            ))

        # Trigger 5: Governance veto on latest memo OR high-impact recent NSE announcement
        if memo and memo.rating == Rating.AVOID:
            raw_alerts.append(WatchAlert(
                severity="critical", category="governance_veto", symbol=sym,
                title=f"{sym} rated AVOID (governance/hard-gate veto)",
                detail=f"Latest memo ({memo.as_of}) rates {sym} AVOID — review exit regardless of tax window.",
                dedup_key=f"avoid:{sym}:{memo.as_of}",
            ))
        ann_env = ds.announcements(sym, refresh=refresh_prices)
        if (wcfg.get("news_triage", True) or incident_days is not None) and hasattr(ds, "news"):
            cname = memo.name if memo and memo.name else None
            if not cname and hasattr(ds, "resolve"):
                try:
                    inst = ds.resolve(sym)
                    cname = getattr(inst, "name", None)
                except Exception:  # noqa: BLE001 - best-effort name resolution
                    cname = None
            cname = cname or sym
            try:
                n_env = ds.news(cname, sym, refresh=refresh_prices)
                if n_env.ok and n_env.data:
                    news_by_sym[sym] = [n for n in n_env.data if names_company(n.title, cname, sym)]
            except Exception as e:  # noqa: BLE001
                log.warning("watch news fetch failed for %s: %s", sym, e)
        if incident_days is not None:
            found = macro_mod.security_incidents(
                ann_env.data if ann_env.ok else None, news_by_sym.get(sym),
                symbol=sym, now=datetime.combine(today, datetime.max.time()), lookback_days=incident_days,
            )
            if found:
                incidents[sym] = found
        if ann_env.ok and ann_env.data:
            cutoff_dt = datetime.combine(today - timedelta(days=ann_lookback), datetime.min.time())
            for item in ann_env.data:
                if item.published and item.published < cutoff_dt:
                    continue
                impact, veto = macro_mod.classify_event(item.title)
                if not veto and _ROUTINE_ANN_RE.search(item.title):
                    continue
                # Negative filings (e.g. a later penalty) still alert even when the incident alert covers them.
                if (incident_days is not None and not veto and impact >= 0
                        and _incident_item(sym, item, filing=True)):
                    continue
                if veto or impact < 0 or _HIGH_IMPACT_ANN_RE.search(item.title):
                    hkey = hashlib.sha256(f"{sym}:{item.title}:{item.published}".encode()).hexdigest()[:12]
                    raw_alerts.append(WatchAlert(
                        severity="critical" if (veto or impact < 0) else "warning",
                        category="nse_filing", symbol=sym,
                        title=f"{sym} NSE filing: {item.title[:90]}",
                        detail=f"Published {item.published.strftime('%Y-%m-%d %H:%M') if item.published else 'recent'}"
                        + (f" · {item.url}" if item.url else ""),
                        dedup_key=f"ann:{sym}:{hkey}",
                    ))

        # Trigger 9: Bulk/block deal today (supports both `date` from parser and `as_of` from large_deals_history)
        deals_env = ds.large_deals(sym)
        if deals_env.ok and deals_env.data:
            for d in deals_env.data:
                dt_raw = d.get("date") or d.get("as_of")
                dt = date.fromisoformat(dt_raw) if isinstance(dt_raw, str) else dt_raw
                if isinstance(dt, date) and (today - dt).days <= 2:
                    dkey = hashlib.sha256(
                        f"{sym}:{dt}:{d.get('kind')}:{d.get('client')}:{d.get('side')}:{d.get('qty')}".encode()
                    ).hexdigest()[:10]
                    val = f"Rs {d['value_cr']:.1f} cr" if d.get("value_cr") is not None else f"{d.get('qty')} sh"
                    raw_alerts.append(WatchAlert(
                        severity="warning", category="large_deal", symbol=sym,
                        title=f"{sym} NSE {d.get('kind', 'large')} deal ({d.get('side', '')} {val})",
                        detail=(
                            f"{d.get('client') or 'Unknown client'} · {d.get('qty')} sh "
                            f"@ Rs {d.get('price') or 0:,.2f} on {dt}."
                        ),
                        dedup_key=f"deal:{sym}:{dkey}",
                    ))

    # --- Market regime & VIX checks (Trigger 7) ---
    prev_regime = wstore.get_state("last_regime")
    if prev_regime and regime_key != "unknown" and regime_key != prev_regime:
        raw_alerts.append(WatchAlert(
            severity="warning", category="regime_shift", symbol=None,
            title=f"Market regime shifted: {prev_regime} → {regime_key}",
            detail=f"{regime_full}. Check target portfolio cash exposure in `niveshak allocate`.",
            dedup_key=f"regime:{today}:{prev_regime}:{regime_key}",
        ))
    prev_vix_high = wstore.get_state("last_vix_high") == "1"
    vix_high = bool(vix_val is not None and vix_val >= vix_thr)
    if vix_high and not prev_vix_high:
        raw_alerts.append(WatchAlert(
            severity="warning", category="vix_spike", symbol=None,
            title=f"India VIX crossed {vix_thr:g} (now {vix_val:.1f})",
            detail="Elevated India VIX — review portfolio beta, stops, and position sizing.",
            dedup_key=f"vix_high:{iso_week}",
        ))

    # --- Paper-ledger review & drift check (Trigger 10; alert on active champion signals only, never shadow:*) ---
    champ_closed_count = 0
    if bench_df is not None and not bench_df.empty:
        try:
            led = Ledger(ds.store)
            champ_rule = rules_version()
            closed = led.review(lambda sym: ds.prices(sym).data, bench_df) if not dry_run else []
            for c in closed:
                if c.get("rating") == "BUY" and c.get("rules") == champ_rule:
                    champ_closed_count += 1
                    raw_alerts.append(WatchAlert(
                        severity="warning", category="ledger_closed", symbol=c["symbol"],
                        title=f"Paper BUY closed: {c['symbol']} ({c['exit_reason']})",
                        detail=(
                            f"Signal {c['as_of']} exited {c['exit_date']} at {c['ret_pct']:+.1f}% "
                            f"(excess {c['excess_pct']:+.1f} pp)."
                        ),
                        dedup_key=f"ledger_close:{c['symbol']}:{c['as_of']}:{c['exit_date']}",
                    ))
            drift = drift_status(led.rows(), s.get("learning"))
            if drift.get("alert"):
                raw_alerts.append(WatchAlert(
                    severity="warning", category="live_drift", symbol=None,
                    title="Paper-ledger live drift alert",
                    detail="; ".join(drift.get("reasons") or []),
                    dedup_key=f"drift:{iso_week}",
                ))
        except Exception as e:  # noqa: BLE001
            log.warning("watch ledger check failed: %s", e)

    # --- Trigger 15: Weekly/Monthly Closed-Loop Learning & HITL Shadow Proposal Alerts ---
    lcfg = s.get("learning") or {}
    cadence = str(wcfg.get("learning_cadence", "weekly")).lower()
    ran_learning = False
    if lcfg.get("enabled", True) and cadence in ("weekly", "monthly"):
        last_learn_s = wstore.get_state("last_learning_date")
        last_learn = date.fromisoformat(last_learn_s) if last_learn_s else None
        if champ_closed_count > 0 or last_learn is None:
            learn_due = True
        elif cadence == "weekly":
            learn_due = (today.weekday() == 4 and last_learn < today) or (today - last_learn).days >= 7
        else:
            learn_due = (today - last_learn).days >= 28 or (today.day <= 7 and last_learn.month != today.month)
        if learn_due:
            try:
                led_l = Ledger(ds.store)
                if not dry_run:
                    run_postmortems(led_l, ds.store, prices_for=lambda sym: ds.prices(sym).data, use_llm=False)
                cmp = compare_challengers(led_l, lcfg)
                pstore = ProposalStore(ds.store)
                seen_ch: set[str] = set()
                for b in cmp["challengers"]:
                    if not b["eligible"]:
                        continue
                    spec = CHALLENGERS[b["name"]]
                    tail_v = b.get("right_tail_retained_pct")
                    tail_s = f", top-10% kept {tail_v}%" if tail_v is not None else ""
                    summary = (
                        f"Promote {b['name']}: net return {b['delta_net_ret_pp']:+.2f} pp vs champion "
                        f"(n={b['closed']}, t={b['t_stat']}{tail_s})"
                    )
                    if not dry_run:
                        pstore.create_if_new(b["name"], summary, b, spec.config_patch)
                    else:
                        seen_ch.add(b["name"])
                        raw_alerts.append(WatchAlert(
                            severity="warning", category="learning_proposal", symbol=None,
                            title=f"Shadow upgrade eligible: {b['name']} (approve via niveshak promote)",
                            detail=f"{summary} · Patch: {spec.config_patch} · Run `uv run niveshak learn` to inspect.",
                            dedup_key=f"proposal_preview:{b['name']}:{today:%Y-%m}",
                        ))
                for p in pstore.list("pending"):
                    if p["challenger"] in seen_ch:
                        continue
                    pid = p["id"]
                    raw_alerts.append(WatchAlert(
                        severity="warning", category="learning_proposal", symbol=None,
                        title=f"Shadow upgrade awaiting approval: #{pid} ({p['challenger']})",
                        detail=(
                            f"{p['summary']} · Patch: {p['config_patch_json']} · "
                            f"Review with `uv run niveshak learn`, approve with `uv run niveshak promote {pid}` "
                            f"(or dismiss with `uv run niveshak reject {pid}`)."
                        ),
                        dedup_key=f"proposal:{pid}:{today:%Y-%m}",
                    ))
                ready = readiness(track_record(led_l.rows()))
                if ready["ready"]:
                    raw_alerts.append(WatchAlert(
                        severity="info", category="autonomy_ready", symbol=None,
                        title="AUTONOMY: READY — live paper record passed all statistical & dispersion gates",
                        detail="Run `uv run niveshak review` to inspect the full verified live track record.",
                        dedup_key="autonomy_ready",
                    ))
                ran_learning = True
            except Exception as e:  # noqa: BLE001
                log.warning("watch scheduled learning pass failed: %s", e)

    # --- Pending queued orders from latest portfolio_plan.json (Trigger 11) ---
    latest_plan = _latest_plan_json(rep_root)
    if latest_plan:
        plan_day, plan_data = latest_plan
        try:
            plan_age = (today - date.fromisoformat(plan_day)).days
        except ValueError:
            plan_age = 99
        if 0 <= plan_age <= 14:
            pending_orders: list[str] = []
            max_daily = int(pf.get("max_trades_per_day") or (s.get("portfolio") or {}).get("max_trades_per_day") or 0)
            for row in plan_data.get("rows") or []:
                sym = str(row.get("symbol") or "").upper()
                tgt = int(row.get("target_qty") or 0)
                cur = sum(int(h["qty"]) for h in holdings.get(sym, []))
                delta = tgt - cur
                if delta != 0:
                    act = "BUY" if cur == 0 else ("ADD" if delta > 0 else ("EXIT" if tgt == 0 else "TRIM"))
                    pending_orders.append(f"{act} {sym} ({delta:+d} sh @ Rs {row.get('price', 0):,.2f})")
            if pending_orders:
                batch = pending_orders[:max_daily] if max_daily > 0 else pending_orders
                extra = f" (+{len(pending_orders) - len(batch)} queued after)" if len(pending_orders) > len(batch) else ""
                raw_alerts.append(WatchAlert(
                    severity="info", category="queued_orders", symbol=None,
                    title=f"{len(pending_orders)} pending order(s) from {plan_day} portfolio plan",
                    detail="Next batch: " + ", ".join(batch) + extra,
                    dedup_key=f"queued:{today}:{plan_day}:{len(pending_orders)}",
                ))

    # --- Monthly rebalance reminder (Trigger 12) ---
    if today.day <= 7 and today.weekday() < 5 and not _has_full_scan_this_month(rep_root, today, min_monthly_memos):
        raw_alerts.append(WatchAlert(
            severity="info", category="monthly_rebalance", symbol=None,
            title=f"Monthly Nifty 200 rebalance due ({today:%B %Y})",
            detail="Run `uv run niveshak scan nifty200` then `uv run niveshak allocate --portfolio portfolio.yaml`.",
            dedup_key=f"rebalance:{today:%Y-%m}",
        ))

    # --- Momentum crowding alert from cached crowding.json (Trigger 13; O(1), zero unheld Yahoo fetches) ---
    loaded_cr = load_latest_crowding(rep_root)
    if loaded_cr is not None:
        cr_day, cr = loaded_cr
        try:
            cr_age = (today - date.fromisoformat(cr_day)).days
        except ValueError:
            cr_age = 0
        if cr_age <= 35 and cr.level == "CROWDED":
            raw_alerts.append(WatchAlert(
                severity="warning", category="momentum_crowding", symbol=None,
                title=f"Momentum basket CROWDED ({cr.crowding_score}/100, scan {cr_day})",
                detail="; ".join(cr.reasons) or cr.guidance,
                dedup_key=f"crowding:{iso_week}",
            ))

    # --- Trigger 14: Daily News Triage (1 batched quick-LLM call over fresh 48h holding headlines + regex fallback) ---
    # Keep news_triage independent of llm_on_critical (1 cheap call vs deep check); only explicit use_llm=False disables both.
    do_deep_llm = bool(wcfg.get("llm_on_critical", True)) if use_llm is None else bool(use_llm)
    do_news_llm = bool(wcfg.get("news_triage", True)) if use_llm is None else bool(use_llm and wcfg.get("news_triage", True))
    judged: dict[str, str] = json.loads(wstore.get_state("incident_judged") or "{}")
    newly_judged: dict[str, str] = {}
    incident_reasons: dict[str, str] = {}  # symbols the AI rated critical
    incident_crit_item: dict[str, object] = {}  # newest item the AI rated critical
    if holdings and wcfg.get("news_triage", True):
        news_hours = int(wcfg.get("news_lookback_hours", 48))
        # RSS timestamps from `news.py` are naive UTC; anchor live runs to current UTC time (synthetic dates to end-of-day).
        ref_utc = (
            datetime.now(UTC).replace(tzinfo=None)
            if today == date.today()
            else datetime.combine(today, datetime.max.time())
        )
        news_cutoff = ref_utc - timedelta(hours=news_hours)
        fresh_map: dict[str, tuple[str, object, str]] = {}  # nid -> (sym, NewsItem, dedup_key)
        incident_map: dict[str, tuple[str, str, object]] = {}  # nid -> (sym, hash, NewsItem)
        llm_items: list[dict] = []
        # Incident items go first so the cap never drops them; each is judged once, not daily for 30 days.
        for sym, found in incidents.items():
            for item in found:
                ihash = hashlib.sha256(
                    f"{sym}:{item.title}:{item.published}:{item.url or ''}".encode()
                ).hexdigest()[:12]
                if (ihash in judged and not force) or len(llm_items) >= _TRIAGE_CAP:
                    continue
                nid = f"I{len(incident_map)}"
                incident_map[nid] = (sym, ihash, item)
                llm_items.append({
                    "id": nid,
                    "symbol": sym,
                    "published": item.published.strftime("%Y-%m-%d %H:%M"),
                    "source": item.source or "",
                    "title": macro_mod.incident_label(item)[:180],
                    "incident": True,
                })
        for sym in holdings:
            for item in news_by_sym.get(sym, [])[:8]:
                if len(llm_items) >= _TRIAGE_CAP:
                    break
                if incident_days is not None and _incident_item(sym, item, filing=False):
                    continue
                pub = item.published
                if pub is not None:
                    pub_utc = pub.astimezone(UTC).replace(tzinfo=None) if getattr(pub, "tzinfo", None) else pub
                    if pub_utc < news_cutoff:
                        continue
                else:
                    continue  # undated headlines are skipped to avoid resurfacing stale articles
                hkey = hashlib.sha256(f"{sym}:{item.title.strip().lower()}".encode()).hexdigest()[:12]
                dkey = f"news:{sym}:{hkey}"
                if not force and wstore.has_key(dkey):
                    continue
                nid = f"N{len(fresh_map)}"
                fresh_map[nid] = (sym, item, dkey)
                llm_items.append({
                    "id": nid,
                    "symbol": sym,
                    "published": pub_utc.strftime("%Y-%m-%d %H:%M"),
                    "source": item.source or "",
                    "title": item.title[:180],
                })

        flagged_news: list[dict] = []
        used_llm_triage = False
        if llm_items and (do_news_llm or news_triager is not None):
            triager = news_triager or _default_news_triager
            try:
                flagged_news = triager(llm_items, s)
                used_llm_triage = True
            except Exception as e:  # noqa: BLE001 - fall back to deterministic severe-headline check AND alert user
                log.warning("watch LLM news triage unavailable (%s); falling back to severe-keyword check", e)
                raw_alerts.append(WatchAlert(
                    severity="warning",
                    category="llm_error",
                    symbol=None,
                    title="Watch LLM news triage unavailable",
                    detail=(
                        f"{type(e).__name__}: {str(e)[:200]} "
                        "(fell back to severe-keyword scan; check `niveshak login` / LLM credentials)"
                    ),
                    dedup_key=f"llm_error:news_triage:{today}",
                ))
        # Without a configured model the default triager returns [] without judging anything.
        if used_llm_triage and (news_triager is not None or (s.get("llm") or {}).get("quick_model")):
            newly_judged = {ihash: today.isoformat() for _, ihash, _ in incident_map.values()}
        if llm_items and not used_llm_triage:
            for row in llm_items:
                if not row.get("incident") and _SEVERE_NEWS_RE.search(row["title"]):
                    flagged_news.append({
                        "id": row["id"], "severity": "critical",
                        "reason": "Matched severe regulatory/governance/operational keyword",
                    })
        for f in flagged_news:
            fid = str(f.get("id") or "")
            if fid in incident_map:
                if f.get("severity") == "critical":
                    isym, _, crit_obj = incident_map[fid]
                    incident_reasons[isym] = str(f.get("reason") or "").strip()[:160]
                    incident_crit_item[isym] = crit_obj
                continue
            hit = fresh_map.get(fid)
            if not hit:
                continue
            sym, item, dkey = hit
            sev = "critical" if f.get("severity") == "critical" else "warning"
            reason = str(f.get("reason") or "").strip()[:160]
            pub_str = item.published.strftime("%Y-%m-%d %H:%M") if item.published else "recent"
            raw_alerts.append(WatchAlert(
                severity=sev,
                category="adverse_news",
                symbol=sym,
                title=f"{sym} adverse news: {item.title[:90]}",
                detail=(
                    (f"{reason} · " if reason else "")
                    + f"{item.source or 'News'} ({pub_str})"
                    + (f" · {item.url}" if item.url else "")
                ),
                dedup_key=dkey,
            ))

    # --- Cyber incidents: one alert per company per lookback window, repeated only if it turns critical ---
    suppressed = 0
    for sym, found in incidents.items():
        severity = "critical" if sym in incident_reasons else "warning"
        since = today - timedelta(days=incident_days)
        prior = set() if force else wstore.prior_severities("security_incident", sym, since)
        if prior and (severity != "critical" or "critical" in prior):
            suppressed += 1
            continue
        first = found[0]
        crit_item = incident_crit_item.get(sym)
        named = crit_item if crit_item is not None else macro_mod.named_incident(found)
        link = (
            getattr(crit_item, "url", None)
            or next((i.url for i in found if i.kind == "announcement" and i.url), named.url)
        )
        reason = incident_reasons.get(sym)
        raw_alerts.append(WatchAlert(
            severity=severity,
            category="security_incident",
            symbol=sym,
            title=f"{sym} cyber incident reported {first.published:%Y-%m-%d}: review",
            detail=(
                (f"{reason} · " if reason else "")
                + f"{macro_mod.incident_label(named)[:160]} ({named.source or 'filing'}) · "
                + f"{len(found)} report(s) in {incident_days} days. Check the amount lost, data exposed and any "
                + "regulator action; this is not a sell signal by itself."
                + (f" · {link}" if link else "")
            ),
            dedup_key=f"incident:{sym}:{today}:{severity}",
        ))

    stale = sorted(set(stale))
    if stale:
        raw_alerts.append(WatchAlert(
            severity="warning", category="stale_data", symbol=None,
            title=f"Price data incomplete for {len(stale)} holding(s)",
            detail=(
                f"Missing a current or previous-day price for {', '.join(stale)} (latest session {latest_mkt_date}). "
                "Price alerts for them may be missing or wrong; check your broker."
            ),
            dedup_key=f"stale_data:{today}",
        ))

    # --- Deduplicate against watch_alerts ---
    new_alerts: list[WatchAlert] = []
    seen_local: set[str] = set()
    for a in raw_alerts:
        if a.dedup_key in seen_local:
            continue
        seen_local.add(a.dedup_key)
        if not force and wstore.has_key(a.dedup_key):
            suppressed += 1
            continue
        new_alerts.append(a)

    # --- Bounded auto-LLM deep check ONLY on holdings with NEW critical alerts ---
    llm_notes: dict[str, str] = {}
    if do_deep_llm and new_alerts:
        crit_syms: list[str] = []
        for a in new_alerts:
            if a.severity == "critical" and a.symbol and a.symbol not in crit_syms:
                crit_syms.append(a.symbol)
        cap_val = float(pf.get("capital") or (s.get("risk") or {}).get("capital") or 1_000_000)
        max_llm = int(wcfg.get("max_llm_per_run", 2))
        runner = llm_runner or _default_llm_runner
        for sym in crit_syms[:max_llm]:
            try:
                llm_notes[sym] = runner(sym, cap_val, pf, wcfg)
            except Exception as e:  # noqa: BLE001 - never block deterministic alert delivery
                log.warning("watch auto-LLM check failed for %s: %s", sym, e)
                llm_notes[sym] = (
                    f"auto-LLM unavailable ({type(e).__name__}: {str(e)[:120]}); "
                    "deterministic alert delivered above."
                )

    report = WatchReport(
        as_of=today,
        latest_market_date=latest_mkt_date,
        is_holiday=is_holiday,
        market_regime=regime_full,
        india_vix=round(vix_val, 2) if vix_val is not None else None,
        holdings_checked=len(holdings),
        alerts=new_alerts,
        suppressed_duplicates=suppressed,
        llm_notes=llm_notes,
        stale_symbols=stale,
    )

    if not dry_run:
        if latest_mkt_date is not None:
            wstore.set_state("last_market_date", latest_mkt_date.isoformat())
        for sym, value in fall_state.items():
            wstore.set_state(f"slow_fall:{sym}", value)
        if holdings:  # a missing portfolio.yaml must not wipe state
            wstore.clear_state_except("slow_fall:", set(holdings))
        if newly_judged:
            cutoff_day = (today - timedelta(days=_JUDGED_KEEP_DAYS)).isoformat()
            kept = {h: d for h, d in {**judged, **newly_judged}.items() if d >= cutoff_day}
            wstore.set_state("incident_judged", json.dumps(kept))
        if regime_key != "unknown":
            wstore.set_state("last_regime", regime_key)
        wstore.set_state("last_vix_high", "1" if vix_high else "0")
        if ran_learning:
            wstore.set_state("last_learning_date", today.isoformat())
        wstore.set_state("last_run_at", datetime.now(UTC).isoformat(timespec="seconds"))
        wstore.set_state(
            "last_run_summary",
            f"{today} · {len(holdings)} holdings · {len(new_alerts)} alert(s) ({suppressed} deduped)",
        )
        if new_alerts:
            from niveshak.watch.notify import dispatch_notifications, format_report_markdown

            day_dir = rep_root / today.isoformat()
            day_dir.mkdir(parents=True, exist_ok=True)
            md_path = day_dir / "watch_alerts.md"
            report.report_path = str(md_path)
            md_body = format_report_markdown(report)
            with md_path.open("a", encoding="utf-8") as fh:
                fh.write(md_body + "\n\n---\n\n")
            delivery = dispatch_notifications(report, wcfg)
            report.delivery = {k: [ok, msg] for k, (ok, msg) in delivery.items()}
            # A queued retry ("outbox") is not a delivery yet.
            notified_any = any(ok for ch, (ok, _) in delivery.items() if ch != "outbox")
            wstore.record_alerts(today, new_alerts, notified=notified_any)
        else:
            from niveshak.watch.notify import flush_failed_alerts

            flush_failed_alerts()

    return report
