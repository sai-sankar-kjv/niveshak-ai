# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Paper-trading ledger: every recommendation is recorded and later marked to market with the same exit rules
as the backtest (target hit, weekly close below stop, horizon end), against the Nifty 500.

This is the live track record that decides whether ratings can be acted on without manual checking
(see ``readiness``)."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    insert,
    inspect,
    select,
    text,
    update,
)

from niveshak.config import CONFIG_DIR, get_settings
from niveshak.data.cache import Store
from niveshak.models import InvestmentMemo

meta = MetaData()
signals = Table(
    "signals", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True)),
    Column("as_of", Date, index=True),
    Column("symbol", String(32), index=True),
    Column("rating", String(32)),
    Column("rules", String(64), index=True),  # rating-rule version (settings.ratings.mode or shadow:<name>)
    Column("score", Float),
    Column("confidence", String(8)),
    Column("llm", Boolean),
    Column("price", Float),
    Column("stop", Float, nullable=True),
    Column("target_lo", Float, nullable=True),
    Column("target_hi", Float, nullable=True),
    Column("horizon_lo", Integer),
    Column("horizon_hi", Integer),
    Column("bench_price", Float, nullable=True),
    Column("memo_path", Text, nullable=True),
    Column("status", String(16), default="open"),  # open | closed
    Column("exit_date", Date, nullable=True),
    Column("exit_price", Float, nullable=True),
    Column("exit_reason", String(16), nullable=True),  # target | stop | horizon | evaluated
    Column("ret_pct", Float, nullable=True),
    Column("excess_pct", Float, nullable=True),
    Column("last_review", Date, nullable=True),
    # Enriched decision-time & path telemetry for closed-loop learning (auto-migrated onto existing DBs):
    Column("industry", String(64), nullable=True),
    Column("market_regime", String(32), nullable=True),
    Column("momentum_pct", Float, nullable=True),
    Column("mansfield_rs", Float, nullable=True),
    Column("risk_flags_json", Text, nullable=True),
    Column("human_review", Boolean, nullable=True),
    Column("judge_side", String(16), nullable=True),
    Column("judge_robustness", String(16), nullable=True),
    Column("valuation_expectation", String(32), nullable=True),
    Column("mfe_pct", Float, nullable=True),
    Column("mae_pct", Float, nullable=True),
    Column("postmortem_done", Boolean, default=False, nullable=True),
)

error_events = Table(
    "error_events", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True)),
    Column("as_of", Date, index=True),
    Column("symbol", String(32), index=True),
    Column("agent", String(32)),
    Column("kind", String(32), index=True),  # unverified_numbers | contradiction | audit_rejected | debate_dropped | cross_check
    Column("detail", Text),
)

_MIGRATION_COLS = {
    "industry": "VARCHAR(64)",
    "market_regime": "VARCHAR(32)",
    "momentum_pct": "FLOAT",
    "mansfield_rs": "FLOAT",
    "risk_flags_json": "TEXT",
    "human_review": "BOOLEAN",
    "judge_side": "VARCHAR(16)",
    "judge_robustness": "VARCHAR(16)",
    "valuation_expectation": "VARCHAR(32)",
    "mfe_pct": "FLOAT",
    "mae_pct": "FLOAT",
    "postmortem_done": "BOOLEAN DEFAULT 0",
}

POSITION_RATINGS = ("BUY", "ACCUMULATE ON DIPS")
OBSERVE_MONTHS = 6  # WATCHLIST / AVOID are scored on 6-month excess return (no position)


def rules_version() -> str:
    r = get_settings()["ratings"]
    base = r.get("mode", "legacy")
    promoted = r.get("shadow_promoted")
    if isinstance(promoted, list):
        suffix = "+".join(str(x) for x in promoted if x)
    elif promoted:
        suffix = str(promoted)
    else:
        suffix = ""
    return f"{base}+{suffix}" if suffix else base


def _migrate_signals(engine) -> None:
    """Safely add newly introduced telemetry columns to an existing signals table without touching rows."""
    insp = inspect(engine)
    if not insp.has_table("signals"):
        return
    existing = {c["name"] for c in insp.get_columns("signals")}
    missing = [(col, ddl) for col, ddl in _MIGRATION_COLS.items() if col not in existing]
    if not missing:
        return
    with engine.begin() as c:
        for col, ddl in missing:
            c.execute(text(f"ALTER TABLE signals ADD COLUMN {col} {ddl}"))


def _regime_short(text_val: str | None) -> str | None:
    if not text_val:
        return None
    low = text_val.lower()
    for k in ("bull", "neutral", "correction", "bear"):
        if low.startswith(k):
            return k
    return low[:32]


class Ledger:
    def __init__(self, store: Store):
        self.engine = store.engine
        meta.create_all(self.engine)
        _migrate_signals(self.engine)

    def record(
        self,
        memo: InvestmentMemo,
        memo_path: str | None,
        bench_price: float | None,
        *,
        rules_override: str | None = None,
        rating_override: str | None = None,
        horizon_override: tuple[int, int] | None = None,
    ) -> int:
        """Record a signal without creating duplicate correlated open positions on daily cron scans.

        Re-running the same day replaces that day's row; if an open position signal (BUY/ACCUMULATE) for the same
        symbol, rule version and rating already exists from an earlier day, keep the original entry open."""
        rv = rules_override or rules_version()
        rating_val = rating_override or memo.rating.value
        h_lo, h_hi = horizon_override or memo.horizon_months
        if rating_val in POSITION_RATINGS:
            with self.engine.connect() as c:
                existing = c.execute(
                    select(signals.c.id).where(
                        (signals.c.symbol == memo.symbol)
                        & (signals.c.rules == rv)
                        & (signals.c.rating == rating_val)
                        & (signals.c.status == "open")
                        & (signals.c.as_of < memo.as_of)
                    ).limit(1)
                ).first()
            if existing is not None:
                return int(existing[0])
        tm = memo.facts["technical"].metrics if "technical" in memo.facts else {}
        mm = memo.facts["macro_news"].metrics if "macro_news" in memo.facts else {}
        judge = (memo.debate or {}).get("judge") or {}
        flags = [g.name for g in memo.gates if not g.passed and g.effect == "flag"]
        row = {
            "created_at": datetime.now(UTC), "as_of": memo.as_of, "symbol": memo.symbol, "rating": rating_val,
            "rules": rv, "score": memo.composite_score, "confidence": memo.confidence, "llm": bool(memo.llm_models),
            "price": memo.price, "stop": memo.invalidation_price,
            "target_lo": memo.target_zone[0] if memo.target_zone else None,
            "target_hi": memo.target_zone[1] if memo.target_zone else None,
            "horizon_lo": h_lo, "horizon_hi": h_hi,
            "bench_price": bench_price, "memo_path": memo_path, "status": "open",
            "industry": memo.industry,
            "market_regime": _regime_short(mm.get("market_regime")),
            "momentum_pct": tm.get("momentum_pct_rank"),
            "mansfield_rs": tm.get("mansfield_rs"),
            "risk_flags_json": json.dumps(flags),
            "human_review": bool(memo.human_review),
            "judge_side": judge.get("stronger_side"),
            "judge_robustness": judge.get("thesis_robustness"),
            "valuation_expectation": (memo.valuation or {}).get("market_expectation"),
            "postmortem_done": False,
        }
        with self.engine.begin() as c:
            c.execute(signals.delete().where((signals.c.symbol == memo.symbol) & (signals.c.as_of == memo.as_of)
                                             & (signals.c.rules == rv)))
            return c.execute(insert(signals).values(**row)).inserted_primary_key[0]

    def log_errors(self, as_of: date, symbol: str, events: list[tuple[str, str, str]]) -> None:
        """Persist structured verification/data anomalies: list of (agent, kind, detail)."""
        if not events:
            return
        now = datetime.now(UTC)
        with self.engine.begin() as c:
            for agent, kind, detail in events:
                c.execute(insert(error_events).values(
                    created_at=now, as_of=as_of, symbol=symbol, agent=agent[:32], kind=kind[:32], detail=detail[:400],
                ))

    def error_rows(self, limit: int = 500) -> list[dict]:
        with self.engine.connect() as c:
            rows = c.execute(
                select(error_events).order_by(error_events.c.id.desc()).limit(limit)
            ).mappings().all()
        return [dict(r) for r in rows]

    def mark_postmortem_done(self, signal_id: int) -> None:
        with self.engine.begin() as c:
            c.execute(update(signals).where(signals.c.id == signal_id).values(postmortem_done=True))

    def previous(self, symbol: str, before: date) -> dict | None:
        with self.engine.connect() as c:
            r = c.execute(select(signals).where((signals.c.symbol == symbol) & (signals.c.as_of < before)
                                                & (signals.c.rules == rules_version()))
                          .order_by(signals.c.as_of.desc()).limit(1)).mappings().first()
        return dict(r) if r else None

    def rows(self, status: str | None = None, all_rules: bool = False, rules: str | None = None) -> list[dict]:
        q = select(signals).order_by(signals.c.as_of)
        if rules is not None:
            q = q.where(signals.c.rules == rules)
        elif not all_rules:
            q = q.where(signals.c.rules == rules_version())
        if status:
            q = q.where(signals.c.status == status)
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(q).mappings().all()]

    # ---------------- mark to market ----------------
    def review(self, prices_for, bench: pd.Series | pd.DataFrame, today: date | None = None) -> list[dict]:
        """Close signals whose exit condition has occurred. ``prices_for(symbol)`` returns daily OHLC;
        ``bench`` may be a Close Series or an OHLC DataFrame (preferred for exact T+1 Open alignment)."""
        today = today or date.today()
        changes = []
        for s in self.rows("open", all_rules=True):
            df = prices_for(s["symbol"])
            if df is None or df.empty:
                continue
            outcome = evaluate_signal(s, df, bench, today)
            values = {"last_review": today, **{k: v for k, v in outcome.items() if k != "closed"}}
            if outcome.get("closed"):
                values["status"] = "closed"
                changes.append({**s, **outcome})
            with self.engine.begin() as c:
                c.execute(update(signals).where(signals.c.id == s["id"]).values(**values))
        return changes


def _weekly_close_dates(win: pd.DataFrame) -> pd.DatetimeIndex:
    """Last trading day of each calendar week in ``win`` (handles NSE Friday holidays cleanly)."""
    if win.empty:
        return pd.DatetimeIndex([])
    # Group by W-FRI week ending label and take the actual last bar index in each week.
    grouped = win.index.to_series().groupby(win.index.to_period("W-FRI")).last()
    return pd.DatetimeIndex(grouped.values)


def evaluate_signal(
    s: dict,
    df: pd.DataFrame,
    bench: pd.Series | pd.DataFrame,
    today: date,
    *,
    use_t1_open: bool | None = None,
    round_trip_cost_pct: float | None = None,
) -> dict:
    acfg = get_settings().get("autonomy", {})
    t1_open = bool(acfg.get("use_t1_open", True)) if use_t1_open is None else bool(use_t1_open)
    rt_cost_pct = float(acfg.get("round_trip_cost_pct", 0.46)) if round_trip_cost_pct is None else float(round_trip_cost_pct)

    bench_close = bench["Close"] if isinstance(bench, pd.DataFrame) else bench
    bench_open = bench["Open"] if (isinstance(bench, pd.DataFrame) and "Open" in bench.columns) else None

    start = pd.Timestamp(s["as_of"])
    after = df[df.index > start]
    b0_t0 = s["bench_price"] or (
        float(bench_close[bench_close.index <= start].iloc[-1]) if (bench_close.index <= start).any() else None
    )
    if after.empty or not b0_t0 or not s.get("price"):
        return {}
    # Anchor to adjusted close on entry date when a corporate action (split/bonus/dividend or reverse split)
    # retroactively shifts yfinance auto-adjusted history relative to the stored unadjusted entry price.
    on_start = df[df.index <= start]
    raw_entry = float(s["price"])
    bar_entry = float(on_start["Close"].iloc[-1]) if not on_start.empty else raw_entry
    if bar_entry > 0 and (bar_entry < raw_entry * 0.98 or bar_entry > raw_entry * 1.5):
        t0_px = bar_entry
        adj = t0_px / raw_entry
    else:
        t0_px = raw_entry
        adj = 1.0
    stop_adj = s["stop"] * adj if s["stop"] is not None else None
    target_adj = s["target_lo"] * adj if s["target_lo"] is not None else None

    position = s["rating"] in POSITION_RATINGS
    # Realistic actionable execution for position signals: fill at T+1 Open (signals are generated after T0 close).
    # Align benchmark entry to T+1 Open when bench OHLC is supplied; otherwise keep T0 Close (avoiding T+1 Close mismatch).
    entry_px = t0_px
    b0 = b0_t0
    if position and t1_open and "Open" in after.columns:
        open_t1 = after["Open"].iloc[0]
        if pd.notna(open_t1) and float(open_t1) > 0:
            entry_px = float(open_t1)
            if bench_open is not None:
                bo_after = bench_open[bench_open.index >= after.index[0]].dropna()
                if not bo_after.empty and float(bo_after.iloc[0]) > 0:
                    b0 = float(bo_after.iloc[0])

    horizon_end = start + pd.DateOffset(months=s["horizon_hi"] if position else OBSERVE_MONTHS)
    win = after[after.index <= horizon_end]
    exit_ts, exit_px, reason = None, None, None
    if position and not win.empty:
        # Guard against T+1 Open gapping above the original target: never fill a "target" exit below entry_px.
        valid_target = target_adj is not None and target_adj > entry_px
        hit_t = win.index[win["High"] >= target_adj][0] if valid_target and (win["High"] >= target_adj).any() else None
        wk_dates = _weekly_close_dates(win)
        # Only check completed weeks (exclude the current in-progress week unless Friday or past horizon).
        if (
            len(wk_dates)
            and wk_dates[-1] == after.index[-1]
            and wk_dates[-1].day_of_week < 4
            and pd.Timestamp(today) < horizon_end
        ):
            wk_dates = wk_dates[:-1]
        wk_bars = win.loc[wk_dates] if len(wk_dates) else win.iloc[0:0]
        hit_s_rows = wk_bars[wk_bars["Close"] < stop_adj] if stop_adj is not None else wk_bars.iloc[0:0]
        hit_s = hit_s_rows.index[0] if len(hit_s_rows) else None
        cands = [(t, k) for t, k in ((hit_t, "target"), (hit_s, "stop")) if t is not None]
        if cands:
            exit_ts, reason = min(cands)
            exit_px = target_adj if reason == "target" else float(win.loc[exit_ts, "Close"])
    if exit_ts is None and pd.Timestamp(today) >= horizon_end and not win.empty:
        exit_ts, exit_px, reason = win.index[-1], float(win["Close"].iloc[-1]), "horizon" if position else "evaluated"
    mark_ts = exit_ts or after.index[-1]
    mark_px = exit_px if exit_px is not None else float(after["Close"].iloc[-1])
    path = after[after.index <= mark_ts]
    mfe = float((path["High"].max() / entry_px - 1) * 100) if not path.empty else 0.0
    mae = float((path["Low"].min() / entry_px - 1) * 100) if not path.empty else 0.0
    b1 = float(bench_close[bench_close.index <= mark_ts].iloc[-1])
    gross_ret = (mark_px / entry_px - 1) * 100
    # Deduct round-trip transaction costs on closed position trades (half on still-open mark-to-market; 0 on non-positions).
    cost_haircut = (rt_cost_pct if exit_ts is not None else rt_cost_pct / 2.0) if position else 0.0
    ret = gross_ret - cost_haircut
    out = {
        "ret_pct": round(ret, 2),
        "excess_pct": round(ret - (b1 / b0 - 1) * 100, 2),
        "mfe_pct": round(mfe, 2),
        "mae_pct": round(mae, 2),
    }
    if exit_ts is not None:
        out.update(closed=True, exit_date=exit_ts.date(), exit_price=round(mark_px, 2), exit_reason=reason)
    return out


# ---------------- track record & readiness ----------------
def _t_stat(x: pd.Series) -> float | None:
    if len(x) < 3 or x.std(ddof=1) == 0:
        return None
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))


def track_record(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    out: dict = {}
    if df.empty:
        return out
    for rating, g in df.groupby("rating"):
        closed = g[g["status"] == "closed"]
        distinct_cohorts = 0
        span_days = 0
        cohort_t = None
        max_sec_pct = None
        max_sec_profit_pct = None
        if len(closed):
            if "as_of" in closed.columns and closed["as_of"].notna().any():
                as_of_ts = pd.to_datetime(closed["as_of"], errors="coerce").dropna()
                if not as_of_ts.empty:
                    span_days = int((as_of_ts.max() - as_of_ts.min()).days)
                    months = as_of_ts.dt.to_period("M")
                    distinct_cohorts = int(months.nunique())
                    if distinct_cohorts >= 3:
                        coh_means = closed.loc[as_of_ts.index, "excess_pct"].groupby(months).mean().dropna()
                        if len(coh_means) >= 3:
                            cohort_t = _t_stat(coh_means)
            if "industry" in closed.columns and closed["industry"].notna().any():
                inds = closed["industry"].dropna().astype(str)
                if not inds.empty:
                    max_sec_pct = round(float(inds.value_counts().iloc[0] / len(inds) * 100.0), 1)
                    pos = closed.loc[inds.index].copy()
                    pos_ex = pd.to_numeric(pos["excess_pct"], errors="coerce").clip(lower=0.0)
                    tot_pos = float(pos_ex.sum())
                    if tot_pos > 1e-6:
                        by_ind = pos_ex.groupby(inds).sum()
                        max_sec_profit_pct = round(float(by_ind.max() / tot_pos * 100.0), 1)
        out[rating] = {
            "signals": int(len(g)), "open": int((g["status"] == "open").sum()), "closed": int(len(closed)),
            "closed_mean_excess_pct": round(float(closed["excess_pct"].mean()), 2) if len(closed) else None,
            "closed_hit_rate_pct": round(float((closed["excess_pct"] > 0).mean() * 100), 1) if len(closed) else None,
            "closed_t_stat": round(t, 2) if (t := _t_stat(closed["excess_pct"].dropna())) is not None else None,
            "cohort_t_stat": round(cohort_t, 2) if cohort_t is not None else None,
            "distinct_cohorts": distinct_cohorts,
            "calendar_span_days": span_days,
            "max_sector_share_pct": max_sec_pct,
            "max_sector_profit_share_pct": max_sec_profit_pct,
            "open_mean_excess_pct": round(float(g.loc[g["status"] == "open", "excess_pct"].mean()), 2)
            if g["excess_pct"].notna().any() and (g["status"] == "open").any() else None,
            "exits": closed["exit_reason"].value_counts().to_dict(),
        }
    return out


def load_calibration() -> dict:
    p = Path(CONFIG_DIR) / "calibration.json"
    return json.loads(p.read_text()) if p.exists() else {}


def readiness(record: dict, calib: dict | None = None) -> dict:
    """Autonomy gate: ratings may be acted on without manual review only when the live paper record agrees with
    the backtest across multiple non-overlapping cohorts and dispersed sectors. Criteria live in settings.autonomy."""
    cfg = get_settings().get("autonomy", {})
    calib = calib if calib is not None else load_calibration()
    buy = record.get("BUY", {})
    n, mean, t = buy.get("closed", 0), buy.get("closed_mean_excess_pct"), buy.get("closed_t_stat")
    coh_t = buy.get("cohort_t_stat")
    cohorts = int(buy.get("distinct_cohorts") or 0)
    span_days = int(buy.get("calendar_span_days") or 0)
    sec_cnt = buy.get("max_sector_share_pct")
    sec_prof = buy.get("max_sector_profit_share_pct")

    min_cohorts = int(cfg.get("min_distinct_cohorts", 3))
    min_span = int(cfg.get("min_calendar_span_days", 180))
    max_sec = float(cfg.get("max_sector_share_pct", 50.0))
    min_t = float(cfg.get("min_t_stat", 1.5))

    buy_cal = calib.get("ratings", {}).get("BUY", {})
    # Prefer survivorship-neutral per-date spread vs universe when available; fall back to raw excess mean.
    expected = (buy_cal.get("holdout_spread_vs_universe_6m") or {}).get("mean_pp")
    if expected is None:
        expected = (buy_cal.get("holdout_excess_6m") or {}).get("mean")
    sec_ok = (
        sec_cnt is not None
        and sec_cnt <= max_sec
        and (sec_prof is None or sec_prof <= max_sec)
    )
    checks = {
        f"closed BUY signals >= {cfg.get('min_closed_buy', 30)}": n >= cfg.get("min_closed_buy", 30),
        f"distinct monthly BUY cohorts >= {min_cohorts} (now {cohorts})": cohorts >= min_cohorts,
        f"signal calendar span >= {min_span} days (now {span_days}d)": span_days >= min_span,
        f"sector concentration <= {max_sec:g}% (count {sec_cnt}%, profit {sec_prof}%)": sec_ok,
        f"live BUY mean excess >= {cfg.get('min_mean_excess_pct', 0)} pp": (
            mean is not None and mean >= cfg.get("min_mean_excess_pct", 0)),
        f"live BUY t-stat >= {min_t} (raw {t}, cohort {coh_t})": (
            t is not None and t >= min_t and coh_t is not None and coh_t >= min_t),
        "no drift vs backtest (live mean >= half of holdout spread)": (
            mean is not None and expected is not None and mean >= expected / 2) if expected else False,
        "calibration file present": bool(calib),
    }
    return {"ready": all(checks.values()), "checks": checks, "live_buy": buy, "backtest_buy_mean_6m": expected}
