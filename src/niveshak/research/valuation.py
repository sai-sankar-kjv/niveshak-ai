# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Deterministic valuation operators (FinRobot principle: code computes every number, the LLM only interprets).

Model: two-stage equity value per share on earnings, with reinvestment implied by sustainable growth
(FCFE_t = EPS_t * (1 - g / ROE)), discounted at the cost of equity (CAPM with India G-sec + ERP and a measured beta).
This works for lenders and non-lenders alike and needs only EPS, ROE and growth, which are reliable on Screener.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ValuationInputs:
    price: float
    eps: float  # TTM EPS (Rs)
    roe: float  # decimal, e.g. 0.18
    growth: float  # base-case stage-1 growth, decimal
    coe: float  # cost of equity, decimal
    terminal: float  # terminal growth, decimal
    years: int = 10


def beta(stock: pd.Series, bench: pd.Series, years: int = 3) -> float | None:
    """Blume-adjusted weekly-return beta vs the benchmark over ``years``."""
    s = stock.resample("W-FRI").last().pct_change()
    b = bench.resample("W-FRI").last().pct_change()
    df = pd.concat([s, b], axis=1, keys=["s", "b"]).dropna().iloc[-52 * years :]
    if len(df) < 52 or df["b"].var() == 0:
        return None
    raw = float(np.clip(df["s"].cov(df["b"]) / df["b"].var(), 0.4, 2.5))
    return 0.67 * raw + 0.33  # Blume adjustment toward 1


def cost_of_equity(beta_: float | None, rf_pct: float, erp_pct: float) -> float:
    return (rf_pct + (beta_ if beta_ is not None else 1.0) * erp_pct) / 100


def value_per_share(eps: float, roe: float, g1: float, coe: float, gT: float, years: int = 10) -> float | None:
    """Two-stage: g1 for ``years`` (fading linearly to gT over the last third), then Gordon growth at gT.
    Reinvestment rate = g / ROE (no artificial cap, so growth above ROE requires external equity funding rather
    than conjuring free capital); steady-state ROE is floored at CoE and capped at 30%."""
    if eps <= 0 or roe <= 0 or coe <= gT:
        return None
    value, e = 0.0, eps
    fade_start = int(years * 2 / 3)
    for t in range(1, years + 1):
        g = g1 if t <= fade_start else g1 + (gT - g1) * (t - fade_start) / (years - fade_start)
        e *= 1 + g
        payout = 1 - max(g / roe, 0.0)
        value += e * payout / (1 + coe) ** t
    roe_T = max(min(roe, 0.30), coe)
    terminal = e * (1 + gT) * (1 - gT / roe_T) / (coe - gT)
    return value + terminal / (1 + coe) ** years


def reverse_dcf(inp: ValuationInputs) -> float | None:
    """Stage-1 growth the current price implies (bisection).

    Returns None when ROE <= CoE (at constant ROE <= CoE, growth destroys or does not create value, so a
    constant-ROE reverse DCF has no economically valid positive growth solution) or if price exceeds the upper bound."""
    if inp.roe <= inp.coe:
        return None
    lo, hi = -0.20, 0.60
    f = lambda g: (value_per_share(inp.eps, inp.roe, g, inp.coe, inp.terminal, inp.years) or 0) - inp.price  # noqa: E731
    if f(lo) >= f(hi):
        return None
    if f(lo) > 0:
        return lo
    if f(hi) < 0:
        return None  # price implies growth beyond 60%/yr
    for _ in range(60):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    root = (lo + hi) / 2
    return root if abs(f(root)) <= inp.price * 0.01 else None


def sensitivity(inp: ValuationInputs, d_coe=(-0.01, 0.0, 0.01), d_term=(-0.01, 0.0, 0.01)) -> dict:
    grid = {}
    for dc in d_coe:
        for dt in d_term:
            v = value_per_share(inp.eps, inp.roe, inp.growth, inp.coe + dc, inp.terminal + dt, inp.years)
            grid[f"coe {100 * (inp.coe + dc):.1f}% / g_T {100 * (inp.terminal + dt):.1f}%"] = round(v, 1) if v else None
    return grid


def monte_carlo(
    inp: ValuationInputs,
    runs: int = 5000,
    seed: int = 42,
    sd_g: float = 0.03,
    sd_coe: float = 0.01,
    sd_term: float = 0.005,
) -> dict:
    rng = np.random.default_rng(seed)
    vals = []
    for g, c, t in zip(
        rng.normal(inp.growth, sd_g, runs),
        rng.normal(inp.coe, sd_coe, runs),
        rng.normal(inp.terminal, sd_term, runs),
        strict=True,
    ):
        v = value_per_share(inp.eps, inp.roe, g, max(c, t + 0.01), t, inp.years)
        if v is not None and math.isfinite(v):
            vals.append(v)
    if not vals:
        return {}
    a = np.array(vals)
    return {
        "p10": round(float(np.percentile(a, 10)), 1),
        "p50": round(float(np.percentile(a, 50)), 1),
        "p90": round(float(np.percentile(a, 90)), 1),
        "prob_above_price_pct": round(float((a > inp.price).mean() * 100), 1),
        "runs": len(a),
        "seed": seed,
    }


def expectation_label(implied_pct: float, hist_pct: float, years: int) -> str:
    """Compare compounded earnings, not growth-rate points: 20.9% vs 16.6% a year is ~44% more earnings in 10 years."""
    ratio = ((1 + implied_pct / 100) / (1 + max(hist_pct, 0.0) / 100)) ** years
    if ratio > 1.35:
        return "demanding"
    if ratio > 1.1:
        return "somewhat above history"
    if ratio >= 0.9:
        return "in line with history"
    return "undemanding"


def run_valuation(fm: dict, tm: dict, prices: pd.DataFrame | None, bench: pd.DataFrame | None, cfg: dict) -> dict:
    """All valuation outputs for one stock, with every assumption recorded."""
    price, eps = tm.get("price"), fm.get("eps_ttm")
    roe_pct = fm.get("roe_5y_avg_pct") or fm.get("roe_pct")
    out: dict = {"assumptions": {}}
    if not price or not eps or eps <= 0 or not roe_pct or roe_pct <= 0:
        out["unavailable"] = "needs positive TTM EPS and ROE"
        return out
    eps_source = "Screener TTM EPS"
    pe = fm.get("pe")
    if pe and pe > 0 and abs(price / eps - pe) / pe > 0.35:
        eps = round(price / pe, 2)
        eps_source = "derived from price / Screener P/E (raw TTM EPS inconsistent with P/E)"
    b = beta(prices["Close"], bench["Close"]) if prices is not None and bench is not None else None
    coe = cost_of_equity(b, cfg["risk_free_pct"], cfg["equity_risk_premium_pct"])
    gT = cfg["terminal_growth_pct"] / 100
    hist_vals = [x for x in (fm.get("eps_cagr_3y"), fm.get("sales_cagr_3y")) if x is not None]
    growth_hist = sum(hist_vals) / len(hist_vals) if hist_vals else 10.0
    g_base = min(max(growth_hist / 100, 0.0), cfg["max_growth_pct"] / 100)
    inp = ValuationInputs(
        price=price,
        eps=eps,
        roe=roe_pct / 100,
        growth=g_base,
        coe=coe,
        terminal=gT,
        years=cfg.get("forecast_years", 10),
    )
    out["assumptions"] = {
        "beta_3y_weekly_vs_nifty500": round(b, 2) if b is not None else None,
        "risk_free_pct": cfg["risk_free_pct"],
        "risk_free_as_of": str(cfg.get("risk_free_as_of", "")),
        "equity_risk_premium_pct": cfg["equity_risk_premium_pct"],
        "cost_of_equity_pct": round(coe * 100, 2),
        "terminal_growth_pct": cfg["terminal_growth_pct"],
        "roe_used_pct": round(roe_pct, 1),
        "base_growth_pct": round(g_base * 100, 1),
        "base_growth_source": "mean of 3y EPS and sales CAGR, clipped to [0, max] (historical-growth case)",
        "eps_ttm": eps,
        "eps_source": eps_source,
        "years": inp.years,
    }
    implied = reverse_dcf(inp)
    base = value_per_share(inp.eps, inp.roe, inp.growth, inp.coe, inp.terminal, inp.years)
    out["reverse_dcf_implied_growth_pct"] = round(implied * 100, 1) if implied is not None else None
    out["historical_growth_pct"] = round(growth_hist, 1)
    if implied is not None:
        # compare against history capped at the growth ceiling (low-base CAGRs like 89% are not a fair yardstick)
        hist_cap = min(growth_hist, cfg["max_growth_pct"])
        out["implied_vs_historical_pp"] = round(implied * 100 - hist_cap, 1)
        out["market_expectation"] = expectation_label(implied * 100, hist_cap, inp.years)
    elif inp.roe <= inp.coe:
        out["reverse_dcf_note"] = (
            f"not meaningful: ROE {roe_pct:.1f}% <= cost of equity {coe * 100:.1f}% "
            "(value creation requires ROE expansion, not just growth)"
        )
    out["base_fair_value"] = round(base, 1) if base else None
    out["base_upside_pct"] = round((base / price - 1) * 100, 1) if base else None
    out["sensitivity"] = sensitivity(inp)
    out["monte_carlo"] = monte_carlo(inp, cfg.get("monte_carlo_runs", 5000), cfg.get("monte_carlo_seed", 42))
    return out


def _norm(name: str) -> str:
    return "".join(ch for ch in name.lower().replace(" ltd", "").replace(" limited", "") if ch.isalnum())


def peer_comparison(peers: dict | None, own_name: str | None, symbol: str | None = None) -> dict:
    """Company vs peer medians on Screener's peer table (P/E, ROCE, latest-quarter growth, industry KPIs)."""
    rows = (peers or {}).get("rows") or []
    if len(rows) < 3:
        return {"unavailable": "fewer than 3 peers"}
    keys = [k for k in (_norm(own_name or ""), _norm(symbol or "")) if k]

    # Pass 1: exact normalized match (avoids 'Bajaj Finance' matching 'Bajaj Finserv' via 8-char prefix).
    own = next((r for r in rows if _norm(r["name"]) in keys), None)
    if own is None:
        # Pass 2: prefix / containment match preferring the longest normalized name overlap.
        cands = []
        for r in rows:
            n = _norm(r["name"])
            for k in keys:
                if len(n) > 4 and (k.startswith(n) or n.startswith(k)):
                    cands.append((min(len(n), len(k)), r))
        if cands:
            cands.sort(key=lambda x: x[0], reverse=True)
            own = cands[0][1]
    others = [r for r in rows if r is not own]
    metrics = {}
    for col in peers.get("columns") or []:
        vals = [r["values"][col]["value"] for r in others if col in r["values"] and r["values"][col]["value"] is not None]
        if len(vals) >= 3 and col not in ("CMP",):
            own_cell = own["values"].get(col, {}) if own else {}
            metrics[col] = {
                "own": own_cell.get("value"),
                "own_period": own_cell.get("period"),
                "peer_median": round(float(np.median(vals)), 2),
                "n_peers": len(vals),
            }
    return {
        "group": peers.get("group"),
        "own_row": own["name"] if own else None,
        "peers": [r["name"] for r in others],
        "metrics": metrics,
    }
