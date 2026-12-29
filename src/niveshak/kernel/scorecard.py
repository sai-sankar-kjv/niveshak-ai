# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Multi-book Auditor: dual NAV (raw vs modelled after-tax), paired Reviewer attribution, and two-tier scorecard."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd

from niveshak.data.cache import safe_cache_key
from niveshak.kernel.store import BookStore
from niveshak.ledger import Ledger, readiness, track_record


def _cached_close_series(bs: BookStore, sym: str) -> pd.Series | None:
    cached = bs.store.get(safe_cache_key("prices", sym))
    df = cached.data if cached is not None else None
    if df is not None and hasattr(df, "empty") and not df.empty and "Close" in df.columns:
        return df["Close"].dropna()
    return None


def load_scorecard_price_series(bs: BookStore, symbols: set[str]) -> dict[str, pd.Series]:
    """Cache-only O(1) read of historical Close series for horizon-frozen Reviewer attribution (zero network)."""
    out: dict[str, pd.Series] = {}
    for sym in sorted(symbols):
        ser = _cached_close_series(bs, sym)
        if ser is not None and not ser.empty:
            out[sym] = ser
    return out


def load_scorecard_prices(
    ds,
    bs: BookStore,
    *,
    extra_prices: dict[str, float] | None = None,
    cache_only: bool = False,
    horizon_days: int = 90,
    today: date | None = None,
) -> dict[str, float]:
    """Collect latest prices for open lots & active Reviewer decisions without triggering Yahoo storms on old rows."""
    today = today or date.today()
    prices: dict[str, float] = {k.upper(): float(v) for k, v in (extra_prices or {}).items() if v}
    live_needed: set[str] = set()
    cache_needed: set[str] = set()
    for b in bs.list_books():
        bid = b["book_id"]
        for lt in bs.open_lots(bid):
            live_needed.add(lt["symbol"])
        for dec in bs.list_decisions(bid, limit=2000):
            if dec["verdict"] not in ("APPROVE", "HALF", "DELAY", "VETO"):
                continue
            as_of_d = dec.get("as_of")
            is_active = not isinstance(as_of_d, date) or (today - as_of_d).days <= horizon_days
            bucket = live_needed if is_active else cache_needed
            bucket.add(dec["symbol"])
            if dec.get("replacement_symbol"):
                bucket.add(dec["replacement_symbol"])

    for sym in sorted(cache_needed - live_needed - set(prices)):
        ser = _cached_close_series(bs, sym)
        if ser is not None and not ser.empty:
            prices[sym] = float(ser.iloc[-1])

    for sym in sorted(live_needed - set(prices)):
        if cache_only:
            ser = _cached_close_series(bs, sym)
            if ser is not None and not ser.empty:
                prices[sym] = float(ser.iloc[-1])
        elif ds is not None and hasattr(ds, "prices"):
            env = ds.prices(sym)
            if env.ok and env.data is not None and not env.data.empty:
                prices[sym] = float(env.data["Close"].iloc[-1])
        else:
            ser = _cached_close_series(bs, sym)
            if ser is not None and not ser.empty:
                prices[sym] = float(ser.iloc[-1])
    return prices


def accrued_fy_tax(realized_rows: list[dict[str, Any]], tax_cfg: dict | None = None) -> float:
    """Compute cumulative Indian STCG/LTCG tax liability across financial years from FIFO realized rows."""
    tcfg = tax_cfg or {}
    st_rate = float(tcfg.get("stcg_rate", 0.20))
    lt_rate = float(tcfg.get("ltcg_rate", 0.125))
    exempt = float(tcfg.get("ltcg_exemption", 125_000.0))
    cess = 1.0 + float(tcfg.get("cess", 0.04))

    by_fy: dict[int, list[float]] = {}
    for r in realized_rows:
        fy = int(r["fy"])
        net_gain = float(r["gross_gain"]) - float(r["deductible_costs"])
        bucket = by_fy.setdefault(fy, [0.0, 0.0])  # [stcg, ltcg]
        if r["is_ltcg"]:
            bucket[1] += net_gain
        else:
            bucket[0] += net_gain

    total = 0.0
    for _fy, (st, lt) in sorted(by_fy.items()):
        # STCL offsets LTCG within the same FY under Indian capital-gains set-off rules.
        if st < 0 and lt > 0:
            lt = max(0.0, lt + st)
            st = 0.0
        if st > 0:
            total += st * st_rate * cess
        if lt > exempt:
            total += (lt - exempt) * lt_rate * cess
    return round(total, 2)


def compute_book_nav(
    bs: BookStore,
    book_id: str,
    current_prices: dict[str, float],
    *,
    tax_cfg: dict | None = None,
) -> dict[str, float]:
    """Compute dual NAV: raw broker-like NAV vs clean modelled after-slippage/charges/tax NAV (no double-counting)."""
    book = bs.get_book(book_id)
    if not book:
        raise KeyError(f"unknown book: {book_id}")
    lots = bs.open_lots(book_id)
    eq_val = sum(int(lt["remaining_qty"]) * float(current_prices.get(lt["symbol"]) or lt["buy_price"]) for lt in lots)
    raw_cash = float(book["cash"])
    mod_cash = float(book["modelled_cash"])
    tax_due = accrued_fy_tax(bs.realized_rows(book_id), tax_cfg)
    raw_nav = raw_cash + eq_val
    modelled_nav = mod_cash - tax_due + eq_val
    return {
        "raw_nav": round(raw_nav, 2),
        "modelled_nav": round(modelled_nav, 2),
        "cash": round(raw_cash, 2),
        "modelled_cash": round(mod_cash - tax_due, 2),
        "equity_value": round(eq_val, 2),
        "accrued_tax_rs": tax_due,
    }


def _eval_price_for(
    sym: str,
    as_of: date,
    *,
    cutoff: date,
    today: date,
    current_prices: dict[str, float],
    price_series: dict[str, pd.Series],
    realized_by_sym: dict[str, list[dict[str, Any]]] | None = None,
    use_realized_exit: bool = False,
) -> tuple[float | None, bool]:
    """Return `(eval_price, matured)` frozen at realized exit (if exited before cutoff) or `cutoff` date close."""
    if use_realized_exit and realized_by_sym:
        exits = [
            r for r in realized_by_sym.get(sym, [])
            if isinstance(r.get("buy_date"), date) and isinstance(r.get("sell_date"), date)
            and r["buy_date"] >= as_of and r["sell_date"] <= cutoff
        ]
        if exits:
            tot_q = sum(int(r["qty"]) for r in exits)
            if tot_q > 0:
                wavg = sum(int(r["qty"]) * float(r["sell_price"]) for r in exits) / tot_q
                return wavg, True

    matured = today >= cutoff
    if matured and sym in price_series:
        ser = price_series[sym]
        sub = ser[ser.index <= pd.Timestamp(cutoff)]
        if not sub.empty:
            return float(sub.iloc[-1]), True
    px = current_prices.get(sym)
    return (float(px) if px is not None else None), matured


def paired_reviewer_attribution(
    bs: BookStore,
    book_id: str,
    current_prices: dict[str, float],
    *,
    price_series: dict[str, pd.Series] | None = None,
    today: date | None = None,
    horizon_days: int = 90,
) -> dict[str, Any]:
    """Evaluate Reviewer skill via both:
    1. Selected-book paired vetoes (replacement stock or CASH vs vetoed stock), and
    2. Full-BUY-candidate equal-weighted cohort attribution frozen at `horizon_days` (or realized exit)."""
    today = today or date.today()
    rows = bs.list_decisions(book_id, limit=2000)
    realized_by_sym: dict[str, list[dict[str, Any]]] = {}
    for r in bs.realized_rows(book_id):
        realized_by_sym.setdefault(r["symbol"], []).append(r)

    if price_series is None:
        all_syms = {
            r["symbol"] for r in rows if r["verdict"] in ("APPROVE", "HALF", "DELAY", "VETO")
        } | {
            r["replacement_symbol"] for r in rows if r.get("replacement_symbol")
        }
        p_series = load_scorecard_price_series(bs, all_syms)
    else:
        p_series = price_series

    veto_pairs: list[dict[str, Any]] = []
    half_rows: list[dict[str, Any]] = []
    counts = {"APPROVE": 0, "HALF": 0, "DELAY": 0, "VETO": 0}
    selected_counts = {"APPROVE": 0, "HALF": 0, "DELAY": 0, "VETO": 0}
    shadow_counts = {"APPROVE": 0, "HALF": 0, "DELAY": 0, "VETO": 0}
    rets_by_verdict: dict[str, list[float]] = {k: [] for k in counts}
    by_day_approve: dict[str, list[float]] = {}
    by_day_veto: dict[str, list[tuple[dict[str, Any], float, int, bool]]] = {}

    for r in rows:
        v = r["verdict"]
        if v not in counts:
            continue
        is_sel = bool(r.get("selected", True)) and r.get("action_proposed") != "BUY_CANDIDATE"
        counts[v] += 1
        if is_sel:
            selected_counts[v] += 1
        else:
            shadow_counts[v] += 1

        sym = r["symbol"]
        as_of_d = r["as_of"] if isinstance(r["as_of"], date) else date.fromisoformat(str(r["as_of"]))
        cutoff_d = as_of_d + timedelta(days=horizon_days)
        age_days = max(0, (today - as_of_d).days)
        entry = float(r.get("veto_exec_ltp") or r["decision_price"])
        eval_px, matured = _eval_price_for(
            sym, as_of_d, cutoff=cutoff_d, today=today, current_prices=current_prices,
            price_series=p_series, realized_by_sym=realized_by_sym,
            use_realized_exit=is_sel and v in ("APPROVE", "HALF"),
        )
        ret = ((eval_px / entry - 1.0) * 100.0) if (eval_px and entry > 0) else None
        if ret is not None:
            rets_by_verdict[v].append(ret)
            day_k = str(as_of_d)
            if v == "APPROVE":
                by_day_approve.setdefault(day_k, []).append(ret)
            elif v == "VETO":
                by_day_veto.setdefault(day_k, []).append((r, ret, age_days, matured))

        if v == "VETO" and is_sel:
            rep_sym = r.get("replacement_symbol")
            if rep_sym:
                rep_entry = float(r.get("replacement_exec_ltp") or r.get("replacement_price") or 0.0)
                rep_px, _ = _eval_price_for(
                    rep_sym, as_of_d, cutoff=cutoff_d, today=today, current_prices=current_prices,
                    price_series=p_series, realized_by_sym=realized_by_sym, use_realized_exit=True,
                )
                rep_ret = ((rep_px / rep_entry - 1.0) * 100.0) if (rep_px and rep_entry > 0) else None
            else:
                rep_ret = 0.0  # held cash
            spread = round(rep_ret - ret, 2) if (rep_ret is not None and ret is not None) else None
            veto_pairs.append({
                "as_of": str(as_of_d),
                "age_days": age_days,
                "matured": matured,
                "vetoed_symbol": sym,
                "replacement_symbol": rep_sym or "CASH",
                "vetoed_ret_pct": round(ret, 2) if ret is not None else None,
                "replacement_ret_pct": round(rep_ret, 2) if rep_ret is not None else None,
                "spread_pp": spread,
                "reason": r["reason"],
            })
        elif v == "HALF":
            half_rows.append({
                "as_of": str(as_of_d),
                "age_days": age_days,
                "matured": matured,
                "symbol": sym,
                "selected": is_sel,
                "ret_pct": round(ret, 2) if ret is not None else None,
                "reason": r["reason"],
            })

    spreads = [p["spread_pp"] for p in veto_pairs if p["spread_pp"] is not None]
    mean_spread = round(sum(spreads) / len(spreads), 2) if spreads else None
    hit_rate = round(sum(1 for s in spreads if s > 0) / len(spreads) * 100.0, 1) if spreads else None

    # Equal-weighted cohort-matched APPROVE vs VETO across rebalance dates (avoids one noisy date dominating).
    cohort_day_means: list[float] = []
    cohort_spreads: list[float] = []
    cohort_veto_pairs: list[dict[str, Any]] = []
    for day_k, v_items in sorted(by_day_veto.items(), reverse=True):
        app_rets = by_day_approve.get(day_k)
        if not app_rets:
            continue
        app_mean = sum(app_rets) / len(app_rets)
        day_sps: list[float] = []
        for r, v_ret, age_d, is_mat in v_items:
            sp = round(app_mean - v_ret, 2)
            day_sps.append(sp)
            cohort_spreads.append(sp)
            cohort_veto_pairs.append({
                "as_of": day_k,
                "age_days": age_d,
                "matured": is_mat,
                "symbol": r["symbol"],
                "selected": bool(r.get("selected", True)) and r.get("action_proposed") != "BUY_CANDIDATE",
                "vetoed_ret_pct": round(v_ret, 2),
                "cohort_approve_mean_pct": round(app_mean, 2),
                "spread_pp": sp,
                "reason": r["reason"],
            })
        if day_sps:
            cohort_day_means.append(sum(day_sps) / len(day_sps))

    verdict_returns = {
        k: {
            "n": counts[k],
            "priced": len(rets_by_verdict[k]),
            "mean_ret_pct": round(sum(rets_by_verdict[k]) / len(rets_by_verdict[k]), 2) if rets_by_verdict[k] else None,
            "hit_rate_pct": (
                round(sum(1 for x in rets_by_verdict[k] if x > 0) / len(rets_by_verdict[k]) * 100.0, 1)
                if rets_by_verdict[k]
                else None
            ),
        }
        for k in counts
    }
    approve_minus_veto = round(sum(cohort_day_means) / len(cohort_day_means), 2) if cohort_day_means else None
    cohort_hit_rate = (
        round(sum(1 for s in cohort_spreads if s > 0) / len(cohort_spreads) * 100.0, 1) if cohort_spreads else None
    )

    return {
        "horizon_days": horizon_days,
        "counts": counts,
        "selected_counts": selected_counts,
        "shadow_counts": shadow_counts,
        "paired_vetoes": len(spreads),
        "mean_veto_spread_pp": mean_spread,
        "veto_hit_rate_pct": hit_rate,
        "veto_pairs": veto_pairs[:25],
        "half_outcomes": half_rows[:25],
        "verdict_returns": verdict_returns,
        "cohort_dates": len(cohort_day_means),
        "cohort_vetoes": len(cohort_spreads),
        "approve_minus_veto_pp": approve_minus_veto,
        "cohort_veto_hit_rate_pct": cohort_hit_rate,
        "cohort_veto_pairs": cohort_veto_pairs[:50],
    }


def _benchmark_net_return_pct(series_vals: list[float], initial_capital: float, tax_cfg: dict | None) -> float | None:
    """Compute passive benchmark return after Indian LTCG (note: assumes LTCG hold, making year-1 hurdle slightly stricter)."""
    if len(series_vals) < 2 or series_vals[0] <= 0:
        return None
    gross = series_vals[-1] / series_vals[0] - 1.0
    tcfg = tax_cfg or {}
    lt_rate = float(tcfg.get("ltcg_rate", 0.125))
    exempt = float(tcfg.get("ltcg_exemption", 125_000.0))
    cess = 1.0 + float(tcfg.get("cess", 0.04))
    gain = initial_capital * gross
    tax = max(0.0, gain - exempt) * lt_rate * cess if gain > 0 else 0.0
    return round(((initial_capital + gain - tax) / initial_capital - 1.0) * 100.0, 2)


def build_scorecard(
    bs: BookStore,
    *,
    primary_book_id: str = "niveshak_swarm",
    shadow_book_id: str = "rules_only",
    current_prices: dict[str, float] | None = None,
    kernel_cfg: dict | None = None,
    swarm_cfg: dict | None = None,
    tax_cfg: dict | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Build two-tier scorecard: Tier 1 (180d operational reliability) + Tier 2 (strategy/funding pass/fail checks)."""
    today = today or date.today()
    scfg = kernel_cfg if kernel_cfg is not None else (swarm_cfg or {})
    prices = current_prices or {}
    min_days = int(scfg.get("scorecard_min_days", 180))
    max_dd_limit = float(scfg.get("scorecard_max_dd_pct", 36.0))
    clean_window_days = int(scfg.get("scorecard_clean_ops_days", 60))

    books_summary: dict[str, dict[str, Any]] = {}
    for b in bs.list_books():
        bid = b["book_id"]
        hist = bs.nav_history(bid)
        init_cap = float(b["initial_capital"])
        latest = hist[-1] if hist else None
        raw_nav = float(latest["raw_nav"]) if latest else init_cap
        mod_nav = float(latest["modelled_nav"]) if latest else init_cap
        daily_dd = min((float(r["daily_drawdown_pct"]) for r in hist), default=0.0)
        span_days = (hist[-1]["as_of"] - hist[0]["as_of"]).days if len(hist) >= 2 else 0
        books_summary[bid] = {
            "kind": b["kind"],
            "strategy_id": b["strategy_id"],
            "status": b["status"],
            "status_reason": b["status_reason"],
            "initial_capital": init_cap,
            "raw_nav": round(raw_nav, 2),
            "modelled_nav": round(mod_nav, 2),
            "raw_return_pct": round((raw_nav / init_cap - 1.0) * 100.0, 2) if init_cap else 0.0,
            "modelled_return_pct": round((mod_nav / init_cap - 1.0) * 100.0, 2) if init_cap else 0.0,
            "daily_max_drawdown_pct": round(daily_dd, 2),
            "current_drawdown_pct": float(latest["daily_drawdown_pct"]) if latest else 0.0,
            "open_positions": len(bs.open_qty_map(bid)),
            "frozen_symbols": sorted(bs.frozen_symbols(bid).keys()),
            "nav_days": len(hist),
            "calendar_span_days": span_days,
        }

    p_book = books_summary.get(primary_book_id)
    s_book = books_summary.get(shadow_book_id)
    p_hist = bs.nav_history(primary_book_id)
    init_cap = p_book["initial_capital"] if p_book else float(scfg.get("capital", 500_000.0))

    n500_vals = [float(r["bench_nifty500"]) for r in p_hist if r.get("bench_nifty500")]
    m30_vals = [float(r["bench_mom30"]) for r in p_hist if r.get("bench_mom30")]
    n500_ret = _benchmark_net_return_pct(n500_vals, init_cap, tax_cfg)
    m30_ret = _benchmark_net_return_pct(m30_vals, init_cap, tax_cfg)

    # Check unresolved UNKNOWN orders or active frozen mismatches in last `clean_window_days`
    cutoff_dt = datetime.now(UTC) - timedelta(days=clean_window_days)
    unresolved_unknown = [
        i for i in bs.list_intents(primary_book_id, statuses=["UNKNOWN"], limit=200)
        if i.get("created_at") is None or _aware_utc(i["created_at"]) >= cutoff_dt
    ]
    active_frozen = bs.frozen_symbols(primary_book_id)
    clean_ops_60d = (len(unresolved_unknown) == 0) and (len(active_frozen) == 0)

    span_days = p_book["calendar_span_days"] if p_book else 0
    tier1_checks = {
        f"operational span >= {min_days} calendar days (now {span_days}d)": span_days >= min_days,
        f"zero unresolved UNKNOWN orders or frozen mismatches in last {clean_window_days}d": clean_ops_60d,
    }

    # Signal-ledger autonomy gate (separate exit mechanics; sanity check on underlying signal edge)
    led = Ledger(bs.store)
    sig_ready = readiness(track_record(led.rows()))
    horizon_days = int(scfg.get("attribution_horizon_days", 90))
    paired = paired_reviewer_attribution(bs, primary_book_id, prices, today=today, horizon_days=horizon_days)

    p_ret = p_book["modelled_return_pct"] if p_book and p_book["nav_days"] >= 2 else None
    s_ret = s_book["modelled_return_pct"] if s_book and s_book["nav_days"] >= 2 else None
    p_dd = abs(p_book["daily_max_drawdown_pct"]) if p_book else None
    paired_ok = (
        paired["mean_veto_spread_pp"] >= 0.0
        if paired["mean_veto_spread_pp"] is not None
        else (
            paired["approve_minus_veto_pp"] >= 0.0
            if paired.get("approve_minus_veto_pp") is not None
            else (p_ret is not None and s_ret is not None and p_ret >= s_ret)
        )
    )

    tier2_checks = {
        "signal-ledger autonomy gate passes (signal-level sanity check)": bool(sig_ready.get("ready")),
        "modelled after-tax NAV beats Nifty 500 (note: ^CRSLDX excludes dividends)": (
            p_ret is not None and n500_ret is not None and p_ret > n500_ret
        ),
        "modelled after-tax NAV beats MOMENTUM.NS ETF": (
            p_ret is not None and m30_ret is not None and p_ret > m30_ret
        ),
        "Reviewer attribution non-negative (paired veto-vs-replacement spread >= 0)": bool(paired_ok),
        f"daily max drawdown <= {max_dd_limit:g}% (calibrated to daily backtest)": (
            p_dd is not None and p_book["nav_days"] >= 2 and p_dd <= max_dd_limit
        ),
    }

    return {
        "as_of": str(today),
        "primary_book_id": primary_book_id,
        "shadow_book_id": shadow_book_id,
        "books": books_summary,
        "benchmarks": {
            "nifty500_net_return_pct": n500_ret,
            "momentum30_net_return_pct": m30_ret,
        },
        "reviewer_attribution": paired,
        "tier1_operational": {
            "ready": all(tier1_checks.values()),
            "note": (
                "180 days proves operational reliability, NOT statistical alpha "
                "(rolling 180d win rate vs Nifty 500 was ~46-56% in simulation)."
            ),
            "checks": tier1_checks,
        },
        "tier2_strategy": {
            "ready": all(tier2_checks.values()),
            "checks": tier2_checks,
        },
        "overall_go_live_ready": all(tier1_checks.values()) and all(tier2_checks.values()),
    }


def _aware_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
