"""Deterministic chart-structure analyzer & trade-plan generator (daily/weekly bars only — never image guessing)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from niveshak.analytics.technicals import atr, to_weekly, trend_stage

EntryType = Literal["buy_now", "breakout", "pullback"]


class PriceZone(BaseModel):
    kind: Literal["support", "resistance"]
    level: float
    low: float
    high: float
    touches: int = 1


class ChartStructure(BaseModel):
    price: float
    sma20: float
    sma50: float
    sma200: float
    stage: int
    stage_label: str
    ext_above_50_pct: float
    atr_daily: float
    atr_daily_pct: float
    atr_weekly: float
    support_zones: list[PriceZone] = Field(default_factory=list)
    resistance_zones: list[PriceZone] = Field(default_factory=list)
    nearest_support: float | None = None
    nearest_resistance: float | None = None
    in_base: bool = False
    base_weeks: int = 0
    base_depth_pct: float | None = None
    volatility_contraction_ratio: float | None = None
    breakout: bool = False
    failed_breakout: bool = False
    up_down_vol_ratio_20d: float | None = None
    accumulation_signal: bool = False
    higher_highs_higher_lows: bool = False
    summary: str = ""


class ChartPlan(BaseModel):
    symbol: str
    entry_type: EntryType
    entry_low: float
    entry_high: float
    expiry_sessions: int = 10
    stop_price: float
    stop_rule: str
    add_level: float | None = None
    exit_rule: str
    breakout_gap_cap_pct: float | None = None
    rationale: str = ""


def _pivot_points(df: pd.DataFrame, *, window: int = 3) -> tuple[list[float], list[float]]:
    highs_v = df["High"].values
    lows_v = df["Low"].values
    n = len(df)
    ph: list[float] = []
    pl: list[float] = []
    for i in range(window, n - window):
        if highs_v[i] == np.max(highs_v[i - window : i + window + 1]):
            ph.append(float(highs_v[i]))
        if lows_v[i] == np.min(lows_v[i - window : i + window + 1]):
            pl.append(float(lows_v[i]))
    return ph, pl


def _cluster_zones(levels: list[float], tol: float, kind: Literal["support", "resistance"]) -> list[PriceZone]:
    if not levels:
        return []
    ordered = sorted(levels)
    clusters: list[list[float]] = []
    for lv in ordered:
        if clusters and abs(lv - float(np.mean(clusters[-1]))) <= tol:
            clusters[-1].append(lv)
        else:
            clusters.append([lv])
    zones = [
        PriceZone(
            kind=kind,
            level=round(float(np.mean(c)), 2),
            low=round(min(c) - tol * 0.25, 2),
            high=round(max(c) + tol * 0.25, 2),
            touches=len(c),
        )
        for c in clusters
    ]
    zones.sort(key=lambda z: (-z.touches, z.level))
    return zones[:4]


def analyze_chart(daily: pd.DataFrame) -> ChartStructure:
    """Compute support/resistance zones, bases, breakouts, failed breakouts, volume accumulation, and trend structure."""
    if daily is None or len(daily) < 55:
        raise ValueError("need at least 55 daily bars for chart analysis")

    c = daily["Close"]
    h = daily["High"]
    v = daily["Volume"]
    px = float(c.iloc[-1])

    s20 = float(c.rolling(20).mean().iloc[-1])
    s50 = float(c.rolling(50).mean().iloc[-1])
    s200_ser = c.rolling(min(len(c), 200)).mean()
    s200 = float(s200_ser.iloc[-1])
    slope200 = (s200 / float(s200_ser.iloc[-22]) - 1.0) * 100.0 if len(s200_ser.dropna()) > 22 else 0.0
    stage, stage_label = trend_stage(px, s50, s200, slope200)
    ext50 = round((px / s50 - 1.0) * 100.0, 2) if s50 > 0 else 0.0

    atr_d_ser = atr(daily, 14)
    atr_d = float(atr_d_ser.iloc[-1]) if not pd.isna(atr_d_ser.iloc[-1]) else px * 0.025
    atr_d_pct = round(atr_d / px * 100.0, 2) if px > 0 else 0.0

    weekly = to_weekly(daily)
    atr_w_ser = atr(weekly, 14) if len(weekly) >= 15 else pd.Series([atr_d * 2.2])
    atr_w = float(atr_w_ser.iloc[-1]) if not pd.isna(atr_w_ser.iloc[-1]) else atr_d * 2.2

    ph_d, pl_d = _pivot_points(daily.iloc[-180:], window=4)
    ph_w, pl_w = _pivot_points(weekly.iloc[-52:], window=2) if len(weekly) >= 10 else ([], [])
    tol = max(atr_d * 0.85, px * 0.015)

    sup_raw = [x for x in (pl_d + pl_w) if x <= px * 1.005]
    res_raw = [x for x in (ph_d + ph_w) if x >= px * 0.995]
    sup_zones = _cluster_zones(sup_raw, tol, "support")
    res_zones = _cluster_zones(res_raw, tol, "resistance")

    below_sup = [z.level for z in sup_zones if z.level < px]
    above_res = [z.level for z in res_zones if z.level > px * 1.005]
    nearest_sup = max(below_sup) if below_sup else round(min(s50, px - atr_d * 1.5), 2)
    nearest_res = min(above_res) if above_res else None

    in_base = False
    base_weeks = 0
    base_depth: float | None = None
    vcr: float | None = None
    if len(weekly) >= 10:
        w_base = weekly.iloc[-11:-1]
        hi_b, lo_b = float(w_base["High"].max()), float(w_base["Low"].min())
        if hi_b > 0:
            base_depth = round((hi_b - lo_b) / hi_b * 100.0, 2)
            base_weeks = len(w_base)
            atr_recent = float(atr_d_ser.iloc[-10:].mean()) if len(atr_d_ser.dropna()) >= 40 else atr_d
            atr_prior = float(atr_d_ser.iloc[-40:-10].mean()) if len(atr_d_ser.dropna()) >= 40 else atr_d
            vcr = round(atr_recent / atr_prior, 2) if atr_prior > 0 else None
            in_base = bool(base_depth <= 22.0 and (vcr is None or vcr <= 0.95))

    prior_res = float(h.iloc[-65:-5].max()) if len(h) >= 65 else float(h.iloc[:-1].max())
    avg_v20 = float(v.iloc[-21:-1].mean()) if len(v) >= 21 else float(v.mean())
    vol_today = float(v.iloc[-1])
    breakout = bool(px > prior_res and avg_v20 > 0 and vol_today >= 1.5 * avg_v20)
    recent_high_5 = float(h.iloc[-5:].max())
    failed_breakout = bool(recent_high_5 > prior_res * 1.005 and px < prior_res * 0.995)

    chg = c.diff().iloc[-20:]
    v20 = v.iloc[-20:]
    up_v = v20[chg > 0]
    dn_v = v20[chg < 0]
    up_dn_ratio: float | None = None
    if len(up_v) >= 3 and len(dn_v) >= 3 and float(dn_v.mean()) > 0:
        up_dn_ratio = round(float(up_v.mean() / dn_v.mean()), 2)
    accumulation = bool(up_dn_ratio is not None and up_dn_ratio >= 1.25)

    hh_hl = bool(
        len(ph_w) >= 2 and len(pl_w) >= 2 and ph_w[-1] > ph_w[-2] and pl_w[-1] > pl_w[-2]
    ) or bool(stage == 2 and px > s20 > s50 > s200)

    parts = [
        f"Stage {stage} ({ext50:+.1f}% vs 50-DMA, daily ATR {atr_d_pct:.1f}%)",
        f"nearest support Rs {nearest_sup:,.2f}" if nearest_sup else "no clear support",
        f"resistance Rs {nearest_res:,.2f}" if nearest_res else "blue-sky / at highs",
    ]
    if breakout:
        parts.append("confirmed high-volume breakout")
    elif failed_breakout:
        parts.append("WARNING: failed breakout")
    elif in_base:
        parts.append(f"{base_weeks}w tight base ({base_depth:.1f}% depth)")
    if accumulation:
        parts.append(f"volume accumulation ({up_dn_ratio:.2f}x up/down)")

    return ChartStructure(
        price=round(px, 2),
        sma20=round(s20, 2),
        sma50=round(s50, 2),
        sma200=round(s200, 2),
        stage=stage,
        stage_label=stage_label,
        ext_above_50_pct=ext50,
        atr_daily=round(atr_d, 2),
        atr_daily_pct=atr_d_pct,
        atr_weekly=round(atr_w, 2),
        support_zones=sup_zones,
        resistance_zones=res_zones,
        nearest_support=nearest_sup,
        nearest_resistance=nearest_res,
        in_base=in_base,
        base_weeks=base_weeks,
        base_depth_pct=base_depth,
        volatility_contraction_ratio=vcr,
        breakout=breakout,
        failed_breakout=failed_breakout,
        up_down_vol_ratio_20d=up_dn_ratio,
        accumulation_signal=accumulation,
        higher_highs_higher_lows=hh_hl,
        summary="; ".join(parts),
    )


def build_chart_plan(
    symbol: str,
    chart: ChartStructure,
    *,
    enabled_entries: set[EntryType] | None = None,
    max_stop_pct: float = 25.0,
    min_stop_pct: float = 6.0,
    expiry_sessions: int = 10,
    breakout_gap_cap_pct: float = 6.0,
) -> ChartPlan:
    """Build a deterministic ChartPlan honoring backtest-gated `enabled_entries` (default: buy_now only until proven)."""
    allowed: set[EntryType] = set(enabled_entries or {"buy_now"})
    px = chart.price

    raw_cands = [x for x in (chart.nearest_support, chart.sma200) if x is not None and x < px]
    raw_stop = (max(raw_cands) - chart.atr_daily) if raw_cands else (px - 2.0 * chart.atr_weekly)
    floor_stop = px * (1.0 - max_stop_pct / 100.0)
    ceil_stop = px * (1.0 - min_stop_pct / 100.0)
    stop_px = round(max(floor_stop, min(ceil_stop, raw_stop)), 2)
    stop_rule = f"weekly close below Rs {stop_px:,.2f} (support/200-DMA - 1 ATR, bounded {min_stop_pct:g}-{max_stop_pct:g}%)"

    entry_type: EntryType = "buy_now"
    entry_low = round(px * 0.98, 2)
    entry_high = round(px * 1.03, 2)
    bgap: float | None = None
    rationale = "buy_now at next 09:33 open (chart sets stop, add level, and exit)"

    if (
        "breakout" in allowed
        and chart.in_base
        and chart.nearest_resistance is not None
        and not chart.breakout
        and (chart.nearest_resistance / px - 1.0) <= 0.06
    ):
        entry_type = "breakout"
        entry_low = round(chart.nearest_resistance, 2)
        entry_high = round(chart.nearest_resistance * (1.0 + breakout_gap_cap_pct / 100.0), 2)
        bgap = breakout_gap_cap_pct
        rationale = f"breakout above Rs {chart.nearest_resistance:,.2f} resistance from {chart.base_weeks}w base"
    elif "pullback" in allowed and chart.ext_above_50_pct > 15.0 and chart.nearest_support is not None:
        entry_type = "pullback"
        target_sup = max(chart.sma50, chart.nearest_support)
        entry_low = round(target_sup * 0.985, 2)
        entry_high = round(target_sup * 1.035, 2)
        rationale = f"pullback toward support/50-DMA zone Rs {entry_low:,.2f}-{entry_high:,.2f}"

    add_base = max(px * 1.08, (chart.nearest_resistance or 0.0) * 1.01)
    add_level = round(add_base, 2)
    exit_rule = (
        f"trail stop up-only on weekly closes (holiday-aware); exit on stop Rs {stop_px:,.2f} "
        "or thesis invalidation / deterministic NSE governance veto"
    )

    return ChartPlan(
        symbol=symbol.upper(),
        entry_type=entry_type,
        entry_low=entry_low,
        entry_high=entry_high,
        expiry_sessions=expiry_sessions,
        stop_price=stop_px,
        stop_rule=stop_rule,
        add_level=add_level,
        exit_rule=exit_rule,
        breakout_gap_cap_pct=bgap,
        rationale=rationale,
    )


def is_chart_entry_triggered(plan: ChartPlan, last_close: float, *, live_ltp: float | None = None) -> bool:
    """Evaluate whether a watchlist ChartPlan triggers a next-session MKT order."""
    px = float(live_ltp if live_ltp is not None else last_close)
    if plan.entry_type == "buy_now":
        return True
    return plan.entry_low <= px <= plan.entry_high
