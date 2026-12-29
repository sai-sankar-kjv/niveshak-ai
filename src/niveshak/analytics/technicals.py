# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Deterministic technical analysis for positional equity decisions: weekly/monthly view."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from niveshak.models import Facts


def num(x, nd: int = 2) -> float | None:
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, nd)


def to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    return df.resample("W-FRI").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna(subset=["Close"])


def to_monthly(df: pd.DataFrame) -> pd.DataFrame:
    return df.resample("ME").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna(subset=["Close"])


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def pct_return(close: pd.Series, days: int) -> float | None:
    if len(close) <= days:
        return None
    return (close.iloc[-1] / close.iloc[-days - 1] - 1) * 100


def mansfield_rs(stock_w: pd.Series, bench_w: pd.Series, period: int = 52) -> float | None:
    rs = (stock_w / bench_w).dropna()
    if len(rs) < period:
        return None
    return (rs.iloc[-1] / rs.rolling(period).mean().iloc[-1] - 1) * 100


def last_swing_low(weekly: pd.DataFrame, lookback: int = 26, k: int = 2) -> float | None:
    """Most recent weekly pivot low (low below k bars either side) in the lookback window."""
    w = weekly.iloc[-lookback:]
    lows = w["Low"].values
    for i in range(len(lows) - k - 1, k - 1, -1):
        if lows[i] == min(lows[i - k : i + k + 1]):
            return float(lows[i])
    return float(w["Low"].iloc[-13:].min()) if len(w) else None


def trend_stage(price: float, sma50: float, sma200: float, slope200: float) -> tuple[int, str]:
    """Weinstein-style stage from price vs 50/200-DMA and the 200-DMA slope (exhaustive)."""
    if price >= sma200 and slope200 > 0:
        if price >= sma50:
            return 2, "Stage 2 (advancing: above rising 200-DMA)"
        return 2, "Stage 2 pullback (below 50-DMA, above rising 200-DMA)"
    if price < sma200 and slope200 < 0:
        return 4, "Stage 4 (declining: below falling 200-DMA)"
    if price >= sma200:
        if price >= sma50 > sma200:
            return 1, "Stage 1->2 (early recovery: above both MAs, 200-DMA not yet rising)"
        return 1, "Stage 1 (basing around a flat/falling 200-DMA)"
    return 3, "Stage 3 (topping: below a still-rising 200-DMA)"


def _analyze_short_history(daily: pd.DataFrame, bench: pd.DataFrame | None = None) -> Facts:
    """Safe technical snapshot for newly listed IPOs with 5-59 daily bars (no NaNs; capped at WATCHLIST in risk.py)."""
    close = daily["Close"]
    price = float(close.iloc[-1])
    first_close = float(close.iloc[0])
    first_date = str(daily.index[0].date())
    hi_post = float(daily["High"].max())
    lo_post = float(daily["Low"].min())
    from_high = (1.0 - price / hi_post) * 100.0 if hi_post > 0 else 0.0
    post_ret = (price / first_close - 1.0) * 100.0 if first_close > 0 else 0.0
    adtv_cr = float((daily["Close"] * daily["Volume"]).iloc[-20:].mean() / 1e7)
    s20 = float(close.rolling(20).mean().iloc[-1]) if len(close) >= 20 else None

    bench_rel = None
    if bench is not None and not bench.empty:
        b = bench["Close"].reindex(close.index).ffill().dropna()
        if len(b) >= 2 and float(b.iloc[0]) > 0:
            bench_ret = (float(b.iloc[-1]) / float(b.iloc[0]) - 1.0) * 100.0
            bench_rel = post_ret - bench_ret

    entry_note = (
        f"recent IPO ({len(daily)} trading sessions < 60): technical trend and momentum unavailable; "
        "evaluate on fundamentals, filings, and lock-in schedule"
    )
    gaps = [
        f"recent IPO / short price history ({len(daily)} daily bars < 60): "
        "50/200-DMA, weekly RSI/ATR, Mansfield RS, and 12-1m momentum unavailable"
    ]
    signals = [
        f"recent listing ({len(daily)} daily bars since {first_date}): price {price:.2f} "
        f"(post-listing range {lo_post:.2f}–{hi_post:.2f}, {post_ret:+.1f}% since listing)",
        f"{from_high:.1f}% below post-listing high {hi_post:.2f}",
        entry_note,
    ]
    if bench_rel is not None:
        signals.append(f"post-listing return vs Nifty 500: {bench_rel:+.1f} pp")

    metrics = {
        "price": num(price),
        "price_date": str(daily.index[-1].date()),
        "bars_count": len(daily),
        "short_history_ipo": True,
        "post_listing_return_pct": num(post_ret, 1),
        "sma20": num(s20),
        "sma50": None,
        "sma200": None,
        "sma200_slope_pct_month": None,
        "trend_stage": None,
        "rsi_weekly": None,
        "rsi_monthly": None,
        "atr_weekly": None,
        "atr_weekly_pct": None,
        "high_52w": num(hi_post),
        "low_52w": num(lo_post),
        "pct_below_52w_high": num(from_high, 1),
        "pct_above_sma50": None,
        "mansfield_rs": None,
        "rel_return_3m_pp": None,
        "rel_return_6m_pp": None,
        "rel_return_12m_pp": None,
        "stock_vs_sector_3m_pp": None,
        "stock_vs_sector_6m_pp": None,
        "stock_vs_sector_12m_pp": None,
        "return_12m_pct": None,
        "momentum_12_1_pct": None,
        "annualized_vol_pct": None,
        "vol_adj_momentum": None,
        "swing_low_weekly": num(lo_post),
        "prior_26w_high": num(hi_post),
        "weekly_volume_ratio": None,
        "breakout": False,
        "base_range_10w_pct": None,
        "avg_traded_value_cr_20d": num(adtv_cr),
        "entry_zone": None,
        "entry_note": entry_note,
        "resistance_levels": [round(hi_post, 2)] if hi_post > price * 1.01 else [],
    }
    return Facts(
        dimension="technical",
        score=50.0,
        score_breakdown={"short_history_neutral": 50.0},
        metrics=metrics,
        signals=signals,
        red_flags=[],
        data_gaps=gaps,
    )


def analyze(daily: pd.DataFrame, bench: pd.DataFrame | None = None, sector: pd.DataFrame | None = None) -> Facts:
    if len(daily) < 60:
        return _analyze_short_history(daily, bench)
    gaps: list[str] = []
    close = daily["Close"]
    price = float(close.iloc[-1])
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    if pd.isna(sma200.iloc[-1]):
        gaps.append("insufficient history for 200-DMA")
        sma200 = close.rolling(min(len(close), 100)).mean()
    s50, s200 = float(sma50.iloc[-1]), float(sma200.iloc[-1])
    slope200 = (s200 / float(sma200.iloc[-22]) - 1) * 100 if len(sma200.dropna()) > 22 else 0.0

    weekly, monthly = to_weekly(daily), to_monthly(daily)
    # Mid-week runs have an incomplete trailing weekly bar; avoid distorting weekly ATR and volume ratio.
    last_week_start = weekly.index[-1] - pd.Timedelta(days=6)
    days_in_last_week = int(((daily.index >= last_week_start) & (daily.index <= weekly.index[-1])).sum())
    completed_w = weekly.iloc[:-1] if (days_in_last_week < 5 and len(weekly) > 15) else weekly
    rsi_w = rsi(weekly["Close"]).iloc[-1]
    rsi_m = rsi(monthly["Close"]).iloc[-1] if len(monthly) > 15 else None
    atr_w = float(atr(completed_w).iloc[-1])
    hi52 = float(daily["High"].iloc[-252:].max())
    lo52 = float(daily["Low"].iloc[-252:].min())
    swing = last_swing_low(weekly)
    adtv_cr = float((daily["Close"] * daily["Volume"]).iloc[-20:].mean() / 1e7)

    mrs = rel3 = rel6 = rel12 = None
    svs3 = svs6 = svs12 = None
    if bench is not None and not bench.empty:
        bw = to_weekly(bench)["Close"]
        mrs = mansfield_rs(weekly["Close"], bw)
        b = bench["Close"].reindex(close.index).ffill()
        r3, r6, r12 = pct_return(close, 63), pct_return(close, 126), pct_return(close, 252)
        b3, b6, b12 = pct_return(b, 63), pct_return(b, 126), pct_return(b, 252)
        rel3 = r3 - b3 if None not in (r3, b3) else None
        rel6 = r6 - b6 if None not in (r6, b6) else None
        rel12 = r12 - b12 if None not in (r12, b12) else None
    else:
        gaps.append("benchmark (Nifty 500) unavailable: relative strength not computed")
    if sector is not None and not sector.empty:
        sc = sector["Close"].reindex(close.index).ffill()
        r3s, r6s, r12s = pct_return(close, 63), pct_return(close, 126), pct_return(close, 252)
        s3, s6, s12 = pct_return(sc, 63), pct_return(sc, 126), pct_return(sc, 252)
        svs3 = r3s - s3 if None not in (r3s, s3) else None
        svs6 = r6s - s6 if None not in (r6s, s6) else None
        svs12 = r12s - s12 if None not in (r12s, s12) else None

    stage, stage_label = trend_stage(price, s50, s200, slope200)
    ext50 = (price / s50 - 1) * 100
    from_high = (1 - price / hi52) * 100

    w = weekly.iloc[-11:-1]
    base_range = (w["High"].max() - w["Low"].min()) / price * 100 if len(w) == 10 else None
    prior_high = float(weekly["High"].iloc[-27:-1].max()) if len(weekly) > 27 else hi52
    avg_w_vol = float(weekly["Volume"].iloc[-11:-1].mean()) if len(weekly) > 11 else 0.0
    if len(weekly) > 11 and avg_w_vol > 0:
        scale = 5.0 / max(days_in_last_week, 1) if days_in_last_week < 5 else 1.0
        vol_ratio = float(weekly["Volume"].iloc[-1] * scale / avg_w_vol)
    else:
        vol_ratio = None
    breakout = bool(price > prior_high and vol_ratio and vol_ratio > 1.5)

    resistances = sorted({round(x, 2) for x in [hi52, prior_high] if x > price * 1.01})

    # ---- entry zone ----
    recovery = stage == 1 and stage_label.startswith("Stage 1->2")
    if stage == 2 and ext50 > 15:
        entry = (s50, s50 * 1.05)
        entry_note = "extended >15% above 50-DMA: wait for pullback towards 50-DMA"
    elif stage == 2 and price < s50:
        entry = (max(s200, price - atr_w), price)
        entry_note = "Stage 2 pullback: accumulate between 200-DMA/1 weekly ATR below and current price"
    elif stage == 2:
        entry = (max(s50, price - atr_w), price)
        entry_note = "Stage 2 uptrend: accumulate between 50-DMA/1 weekly ATR below and current price"
    elif recovery:
        entry = (max(s50, price - atr_w), price)
        entry_note = "early recovery: start with partial size near 50-DMA; add once the 200-DMA turns up"
    elif stage == 1:
        entry = (prior_high, prior_high * 1.03)
        entry_note = f"basing: buy only on weekly close above {prior_high:.2f} (26-week high) with volume"
    else:
        entry = None
        entry_note = "no fresh entry: trend not supportive (wait for Stage 2)"

    # ---- score ----
    trend_pts = 22.0 if recovery else {2: 35.0, 1: 15.0, 3: 8.0, 4: 0.0}[stage]
    rs_pts = 12.5 if mrs is None else float(np.clip((mrs + 20) / 40 * 25, 0, 25))
    r = None if pd.isna(rsi_w) else float(rsi_w)
    if r is None:
        mom_pts = 10.0
    elif 50 <= r < 70:
        mom_pts = 20.0
    elif 70 <= r < 80:
        mom_pts = 12.0
    elif r >= 80:
        mom_pts = 6.0
    elif 40 <= r < 50:
        mom_pts = 10.0
    else:
        mom_pts = 3.0
    pos_pts = 10.0 if from_high <= 15 else 6.0 if from_high <= 30 else 2.0
    if ext50 < 0:
        entry_pts = 4.0
    elif ext50 <= 8:
        entry_pts = 10.0
    elif ext50 <= 15:
        entry_pts = 6.0
    else:
        entry_pts = 2.0
    breakdown = {
        "trend_stage": trend_pts,
        "relative_strength": round(rs_pts, 1),
        "momentum_rsi": mom_pts,
        "near_52w_high": pos_pts,
        "entry_quality": entry_pts,
    }
    score = sum(breakdown.values())

    signals = [
        stage_label,
        f"price {price:.2f} vs 50-DMA {s50:.2f} ({ext50:+.1f}%) and 200-DMA {s200:.2f}; 200-DMA slope {slope200:+.2f}%/month",
        f"weekly RSI {num(rsi_w, 1)}; monthly RSI {num(rsi_m, 1)}",
        f"{from_high:.1f}% below 52-week high {hi52:.2f}",
        entry_note,
    ]
    if mrs is not None:
        signals.append(f"Mansfield RS vs Nifty 500: {mrs:+.1f} ({'outperforming' if mrs > 0 else 'underperforming'})")
    if svs6 is not None:
        pos_lbl = "outperforming its sector" if svs6 > 0 else "trailing its own sector"
        signals.append(
            f"stock vs sector index: 3m {num(svs3, 1)} pp, 6m {num(svs6, 1)} pp, 12m {num(svs12, 1)} pp ({pos_lbl})"
        )
    if breakout:
        signals.append(f"weekly breakout above 26-week high {prior_high:.2f} on {vol_ratio:.1f}x volume")
    if base_range is not None and base_range < 12:
        signals.append(f"tight 10-week base (range {base_range:.1f}% of price)")
    red = []
    if r is not None and r >= 80:
        red.append(f"weekly RSI {r:.0f} overbought: elevated pullback risk")
    if stage == 4:
        red.append("price below falling 200-DMA")
    if rel6 is not None and rel6 > 0 and svs3 is not None and svs6 is not None and svs3 < -3 and svs6 < -5:
        red.append(
            f"lagging its own sector (3m {svs3:+.1f} pp, 6m {svs6:+.1f} pp): "
            f"relative strength is sector-driven, not stock-specific"
        )

    mom_12_1 = (close.iloc[-22] / close.iloc[-253] - 1) * 100 if len(close) > 253 else None
    daily_rets = close.pct_change().dropna().iloc[-252:]
    ann_vol = float(daily_rets.std(ddof=1) * math.sqrt(252) * 100) if len(daily_rets) >= 60 else None
    vol_adj_mom = (mom_12_1 / ann_vol) if (mom_12_1 is not None and ann_vol and ann_vol > 0) else None

    metrics = {
        "price": num(price),
        "price_date": str(daily.index[-1].date()),
        "sma50": num(s50),
        "sma200": num(s200),
        "sma200_slope_pct_month": num(slope200),
        "trend_stage": stage,
        "rsi_weekly": num(rsi_w, 1),
        "rsi_monthly": num(rsi_m, 1),
        "atr_weekly": num(atr_w),
        "atr_weekly_pct": num(atr_w / price * 100),
        "high_52w": num(hi52),
        "low_52w": num(lo52),
        "pct_below_52w_high": num(from_high, 1),
        "pct_above_sma50": num(ext50, 1),
        "mansfield_rs": num(mrs, 1),
        "rel_return_3m_pp": num(rel3, 1),
        "rel_return_6m_pp": num(rel6, 1),
        "rel_return_12m_pp": num(rel12, 1),
        "stock_vs_sector_3m_pp": num(svs3, 1),
        "stock_vs_sector_6m_pp": num(svs6, 1),
        "stock_vs_sector_12m_pp": num(svs12, 1),
        "return_12m_pct": num(pct_return(close, 252), 1),
        "momentum_12_1_pct": num(mom_12_1, 1),
        "annualized_vol_pct": num(ann_vol, 1),
        "vol_adj_momentum": num(vol_adj_mom, 2),
        "swing_low_weekly": num(swing),
        "prior_26w_high": num(prior_high),
        "weekly_volume_ratio": num(vol_ratio),
        "breakout": breakout,
        "base_range_10w_pct": num(base_range, 1),
        "avg_traded_value_cr_20d": num(adtv_cr),
        "entry_zone": [num(entry[0]), num(entry[1])] if entry else None,
        "entry_note": entry_note,
        "resistance_levels": resistances,
    }
    return Facts(dimension="technical", score=round(score, 1), score_breakdown=breakdown, metrics=metrics,
                 signals=signals, red_flags=red, data_gaps=gaps)
