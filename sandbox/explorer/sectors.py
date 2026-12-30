"""Bottom-up market mood, ~748-stock sector strength ranking, universe hygiene, and multi-source candidate search."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd
import yfinance as yf
from pydantic import BaseModel, Field

from niveshak.analytics.technicals import pct_return, trend_stage
from niveshak.data.providers import nse as nse_mod
from niveshak.data.providers.events import MarketEvent

log = logging.getLogger(__name__)

MoodLabel = Literal["risk_on", "neutral", "cautious", "risk_off"]
CandidateSource = Literal["strong_sector", "major_event", "unusual_price_volume", "momentum_leader"]


class MarketMood(BaseModel):
    as_of: date
    mood: MoodLabel
    score: float  # 0..100
    nifty500_above_200dma: bool | None = None
    nifty500_200dma_rising: bool | None = None
    breadth_above_50dma_pct: float | None = None
    breadth_above_200dma_pct: float | None = None
    india_vix: float | None = None
    fii_5d_net_cr: float | None = None
    dii_5d_net_cr: float | None = None
    summary: str = ""


class SectorRank(BaseModel):
    sector: str
    stock_count: int
    rs_1m_pp: float | None = None
    rs_3m_pp: float | None = None
    rs_6m_pp: float | None = None
    pct_in_uptrend: float = 0.0
    event_net_score: float = 0.0
    composite_score: float = 0.0
    leaders: list[str] = Field(default_factory=list)


class CandidateIdea(BaseModel):
    symbol: str
    name: str = ""
    industry: str = "Unknown"
    price: float
    adtv_cr: float = 0.0
    momentum_12_1_pct: float | None = None
    ret_1d_pct: float | None = None
    vol_ratio_20d: float | None = None
    sector_rank: int | None = None
    sources: list[CandidateSource] = Field(default_factory=list)
    score: float = 0.0
    event_titles: list[str] = Field(default_factory=list)
    ipo_lockin_cliff: bool = False


class HygieneRejection(BaseModel):
    symbol: str
    reason: str


def filter_tradable_universe(
    universe_df: pd.DataFrame,
    prices_map: dict[str, pd.DataFrame],
    *,
    surveillance_map: dict[str, dict[str, Any]] | None = None,
    price_bands_map: dict[str, dict[str, Any]] | None = None,
    min_adtv_cr: float = 5.0,
    min_circuit_band_pct: float = 5.0,
) -> tuple[pd.DataFrame, list[HygieneRejection]]:
    """Apply Explorer universe hygiene across Nifty Total Market equities.

    Rejects:
      - REITs / InvITs (Series RR/IV/SM or REIT/InvIT name)
      - Trade-to-Trade (BE / BZ) series
      - 20-day avg daily traded value < min_adtv_cr (Rs 5 Cr default)
      - Hard NSE surveillance (GSM, ESM, ASM Stage II/III/IV; ASM Stage I allowed as warning)
      - Tight daily circuit band <= min_circuit_band_pct (skips check when band is None / F&O No Band)
    """
    surv = surveillance_map or {}
    bands = price_bands_map or {}
    kept_idx: list[int] = []
    rejected: list[HygieneRejection] = []

    for idx, row in universe_df.iterrows():
        sym = str(row["symbol"]).strip().upper()
        name = str(row.get("name") or "")
        series = str(row.get("series") or "EQ").strip().upper()
        b_info = bands.get(sym) or {}
        if b_info.get("series"):
            series = str(b_info["series"]).strip().upper()

        if nse_mod.is_reit_or_invit(name, series):
            rejected.append(HygieneRejection(symbol=sym, reason="REIT/InvIT excluded"))
            continue
        if series in ("BE", "BZ"):
            rejected.append(HygieneRejection(symbol=sym, reason=f"Trade-to-Trade series ({series})"))
            continue
        if nse_mod.is_hard_surveillance(surv.get(sym)):
            flags = ", ".join((surv.get(sym) or {}).get("flags") or ["hard surveillance"])
            rejected.append(HygieneRejection(symbol=sym, reason=f"NSE hard surveillance: {flags}"))
            continue
        band_pct = b_info.get("band")
        if band_pct is not None and float(band_pct) <= float(min_circuit_band_pct):
            rejected.append(HygieneRejection(symbol=sym, reason=f"tight circuit band ({band_pct:g}%)"))
            continue

        df = prices_map.get(sym)
        if df is None or len(df) < 60:
            rejected.append(HygieneRejection(symbol=sym, reason="insufficient price history (<60 bars)"))
            continue
        adtv_cr = float((df["Close"] * df["Volume"]).iloc[-20:].mean() / 1e7)
        if adtv_cr < float(min_adtv_cr):
            rejected.append(HygieneRejection(symbol=sym, reason=f"thin liquidity (ADTV Rs {adtv_cr:.2f} Cr < {min_adtv_cr:g})"))
            continue
        kept_idx.append(idx)

    return universe_df.loc[kept_idx].reset_index(drop=True), rejected


def update_universe_eod_prices(
    symbols: list[str],
    cached_prices: dict[str, pd.DataFrame],
    *,
    bhavcopy_df: pd.DataFrame | None = None,
    expected_sessions: list[date] | None = None,
    chunk_size: int = 80,
    fetch_missing: bool = True,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, pd.DataFrame]:
    """Maintain ~748-stock EOD OHLCV efficiently: append NSE bulk bhavcopy bar + chunked yf.download only for missing.

    When `expected_sessions` is provided (from Nifty 500 trading dates), also refreshes any symbol that skipped an
    intermediate trading session (avoiding silent multi-day holes when an evening run was missed) or lagged behind
    `expected_sessions[-1]` when bhavcopy failed/lagged.
    """
    out: dict[str, pd.DataFrame] = {}
    need_hist: list[str] = []
    sess_sorted = sorted(set(expected_sessions or ()))
    latest_expected = sess_sorted[-1] if sess_sorted else None

    for sym in symbols:
        df = cached_prices.get(sym)
        if isinstance(df, pd.DataFrame) and len(df) >= 60:
            out[sym] = df.copy()
        else:
            need_hist.append(sym)

    if on_progress:
        on_progress(f"EOD cache: {len(out)} cached, {len(need_hist)} missing")

    if fetch_missing and need_hist:
        total_chunks = (len(need_hist) + chunk_size - 1) // chunk_size
        for chunk_idx, i in enumerate(range(0, len(need_hist), chunk_size), 1):
            batch = need_hist[i : i + chunk_size]
            if on_progress:
                done_so_far = min(i + len(batch), len(need_hist))
                on_progress(f"Downloading Yahoo EOD chunk {chunk_idx}/{total_chunks} ({done_so_far}/{len(need_hist)} symbols)...")
            tickers = [f"{s}.NS" for s in batch]
            try:
                raw = yf.download(tickers, period="18mo", auto_adjust=True, progress=False, threads=False, group_by="ticker")
            except Exception as e:  # noqa: BLE001
                log.warning("bulk yf.download chunk %d failed: %s", i, e)
                continue
            if raw is None or raw.empty:
                continue
            for s, tkr in zip(batch, tickers, strict=False):
                try:
                    sub = raw[tkr] if isinstance(raw.columns, pd.MultiIndex) else raw
                    sub = sub[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                    if sub.empty:
                        continue
                    sub.index = pd.to_datetime(sub.index).tz_localize(None).normalize()
                    sub = sub[~sub.index.duplicated(keep="last")]
                    if len(sub) >= 60:
                        out[s] = sub
                except Exception:  # noqa: BLE001
                    continue

    # Overlay latest NSE EOD bhavcopy row ONLY when prev_close matches adjusted Yahoo Close within 1.5% AND
    # no intermediate NSE trading session was skipped between df.index[-1] and bhavcopy's date.
    discontinuous: list[str] = []
    appended = 0
    if isinstance(bhavcopy_df, pd.DataFrame) and not bhavcopy_df.empty:
        for sym, df in list(out.items()):
            if sym not in bhavcopy_df.index:
                continue
            r = bhavcopy_df.loc[sym]
            if isinstance(r, pd.DataFrame):
                r = r.iloc[0]
            b_date = r.get("date")
            if not isinstance(b_date, date):
                continue
            ts = pd.Timestamp(b_date)
            last_d = df.index[-1].date()
            if ts > df.index[-1]:
                skipped_mid_session = any(last_d < sd < b_date for sd in sess_sorted)
                if skipped_mid_session:
                    discontinuous.append(sym)
                    continue
                last_adj_close = float(df["Close"].iloc[-1])
                raw_prev = r.get("prev_close")
                prev_ok = True
                if raw_prev is not None and not pd.isna(raw_prev) and float(raw_prev) > 0 and last_adj_close > 0:
                    drift = abs(float(raw_prev) / last_adj_close - 1.0)
                    if drift > 0.015:
                        prev_ok = False
                if not prev_ok:
                    discontinuous.append(sym)
                    continue
                new_row = pd.DataFrame(
                    [{
                        "Open": float(r["open"]),
                        "High": float(r["high"]),
                        "Low": float(r["low"]),
                        "Close": float(r["close"]),
                        "Volume": float(r["volume"]),
                    }],
                    index=pd.DatetimeIndex([ts]),
                )
                out[sym] = pd.concat([df, new_row])
                appended += 1
        if on_progress:
            on_progress(
                f"NSE bhavcopy overlay: {appended} appended, {len(discontinuous)} ex-date/gap adjusted refresh(es)"
            )

    # If bhavcopy failed or lagged behind Nifty 500's latest session, refresh lagging symbols from Yahoo too.
    if latest_expected is not None:
        disc_set = set(discontinuous)
        for sym, df in out.items():
            if sym not in disc_set and df.index[-1].date() < latest_expected:
                discontinuous.append(sym)
                disc_set.add(sym)

    if fetch_missing and discontinuous:
        for i in range(0, len(discontinuous), chunk_size):
            batch = discontinuous[i : i + chunk_size]
            if on_progress:
                on_progress(f"Refreshing adjusted Yahoo history for {len(batch)} ex-date symbol(s)...")
            tickers = [f"{s}.NS" for s in batch]
            try:
                raw = yf.download(tickers, period="18mo", auto_adjust=True, progress=False, threads=False, group_by="ticker")
            except Exception as e:  # noqa: BLE001
                log.warning("adjusted refresh chunk %d failed: %s", i, e)
                continue
            if raw is None or raw.empty:
                continue
            for s, tkr in zip(batch, tickers, strict=False):
                try:
                    sub = raw[tkr] if isinstance(raw.columns, pd.MultiIndex) else raw
                    sub = sub[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                    if sub.empty:
                        continue
                    sub.index = pd.to_datetime(sub.index).tz_localize(None).normalize()
                    sub = sub[~sub.index.duplicated(keep="last")]
                    if len(sub) >= 60:
                        out[s] = sub
                except Exception:  # noqa: BLE001
                    continue
    return out


def compute_market_mood(
    prices_map: dict[str, pd.DataFrame],
    bench_df: pd.DataFrame | None,
    *,
    as_of: date | None = None,
    india_vix: float | None = None,
    fii_5d_net_cr: float | None = None,
    dii_5d_net_cr: float | None = None,
) -> MarketMood:
    """Compute bottom-up market mood from Nifty 500 trend, ~748-stock breadth, India VIX, and FII/DII flows."""
    today = as_of or date.today()
    above_200 = rising_200 = None
    score = 50.0
    notes: list[str] = []

    if isinstance(bench_df, pd.DataFrame) and len(bench_df) >= 220:
        c = bench_df["Close"]
        s200 = c.rolling(200).mean()
        above_200 = bool(c.iloc[-1] > s200.iloc[-1])
        rising_200 = bool(s200.iloc[-1] > s200.iloc[-22])
        if above_200 and rising_200:
            score += 20.0
            notes.append("Nifty 500 above rising 200-DMA")
        elif above_200:
            score += 5.0
            notes.append("Nifty 500 above flattening 200-DMA")
        elif rising_200:
            score -= 10.0
            notes.append("Nifty 500 below rising 200-DMA (correction)")
        else:
            score -= 22.0
            notes.append("Nifty 500 below falling 200-DMA (bear)")

    ab50 = ab200 = n50 = n200 = 0
    for df in prices_map.values():
        if not isinstance(df, pd.DataFrame) or len(df) < 55:
            continue
        c = df["Close"]
        px = float(c.iloc[-1])
        s50 = float(c.rolling(50).mean().iloc[-1])
        if not np.isnan(s50):
            n50 += 1
            if px > s50:
                ab50 += 1
        if len(c) >= 200:
            s200 = float(c.rolling(200).mean().iloc[-1])
            if not np.isnan(s200):
                n200 += 1
                if px > s200:
                    ab200 += 1

    b50 = round(ab50 / n50 * 100.0, 1) if n50 else None
    b200 = round(ab200 / n200 * 100.0, 1) if n200 else None
    if b50 is not None:
        score += float(np.clip((b50 - 50.0) * 0.4, -15.0, 15.0))
        notes.append(f"breadth {b50:.0f}% > 50-DMA")
    if b200 is not None:
        score += float(np.clip((b200 - 50.0) * 0.3, -12.0, 12.0))
        notes.append(f"{b200:.0f}% > 200-DMA")

    if india_vix is not None:
        if india_vix >= 24.0:
            score -= 15.0
            notes.append(f"elevated VIX {india_vix:.1f}")
        elif india_vix >= 18.0:
            score -= 6.0
            notes.append(f"firm VIX {india_vix:.1f}")
        elif india_vix <= 14.0:
            score += 5.0
            notes.append(f"calm VIX {india_vix:.1f}")

    if fii_5d_net_cr is not None and dii_5d_net_cr is not None:
        combined = fii_5d_net_cr + dii_5d_net_cr
        if combined > 2000:
            score += 5.0
        elif combined < -3000:
            score -= 8.0
        notes.append(f"5d FII {fii_5d_net_cr:+,.0f} Cr / DII {dii_5d_net_cr:+,.0f} Cr")

    score = round(float(np.clip(score, 0.0, 100.0)), 1)
    if score >= 65.0:
        mood: MoodLabel = "risk_on"
    elif score >= 48.0:
        mood = "neutral"
    elif score >= 32.0:
        mood = "cautious"
    else:
        mood = "risk_off"

    return MarketMood(
        as_of=today,
        mood=mood,
        score=score,
        nifty500_above_200dma=above_200,
        nifty500_200dma_rising=rising_200,
        breadth_above_50dma_pct=b50,
        breadth_above_200dma_pct=b200,
        india_vix=round(india_vix, 2) if india_vix is not None else None,
        fii_5d_net_cr=round(fii_5d_net_cr, 1) if fii_5d_net_cr is not None else None,
        dii_5d_net_cr=round(dii_5d_net_cr, 1) if dii_5d_net_cr is not None else None,
        summary="; ".join(notes),
    )


def rank_sectors(
    universe_df: pd.DataFrame,
    prices_map: dict[str, pd.DataFrame],
    bench_df: pd.DataFrame | None,
    events: list[MarketEvent] | None = None,
    *,
    min_sector_stocks: int = 3,
) -> list[SectorRank]:
    """Bottom-up sector strength ranking from ~748 Nifty Total Market stocks (1m/3m/6m RS, uptrend %, event flow)."""
    b1 = pct_return(bench_df["Close"], 21) if isinstance(bench_df, pd.DataFrame) and len(bench_df) > 22 else 0.0
    b3 = pct_return(bench_df["Close"], 63) if isinstance(bench_df, pd.DataFrame) and len(bench_df) > 64 else 0.0
    b6 = pct_return(bench_df["Close"], 126) if isinstance(bench_df, pd.DataFrame) and len(bench_df) > 127 else 0.0
    b1, b3, b6 = b1 or 0.0, b3 or 0.0, b6 or 0.0

    ev_scores: dict[str, float] = {}
    for ev in events or []:
        w = 2.0 if ev.action == "policy_rerank" else 1.0
        delta = w if ev.direction == "positive" else (-w if ev.direction == "negative" else 0.0)
        for sec in ev.sectors:
            ev_scores[sec] = ev_scores.get(sec, 0.0) + delta

    grouped: dict[str, list[tuple[str, float | None, float | None, float | None, bool, float]]] = {}
    for _, row in universe_df.iterrows():
        sym = str(row["symbol"]).strip().upper()
        sec = str(row.get("industry") or "Unknown").strip()
        if not sec or sec == "Unknown":
            continue
        df = prices_map.get(sym)
        if df is None or len(df) < 65:
            continue
        c = df["Close"]
        r1 = pct_return(c, 21)
        r3 = pct_return(c, 63)
        r6 = pct_return(c, 126)
        s50 = float(c.rolling(50).mean().iloc[-1])
        s200_ser = c.rolling(min(len(c), 200)).mean()
        s200 = float(s200_ser.iloc[-1])
        slope200 = (s200 / float(s200_ser.iloc[-22]) - 1.0) * 100.0 if len(s200_ser.dropna()) > 22 else 0.0
        stage, _ = trend_stage(float(c.iloc[-1]), s50, s200, slope200)
        in_up = stage == 2 and float(c.iloc[-1]) >= s50
        mom_12_1 = float((c.iloc[-22] / c.iloc[-253] - 1.0) * 100.0) if len(c) >= 253 else (r6 or 0.0)
        grouped.setdefault(sec, []).append((sym, r1, r3, r6, in_up, mom_12_1))

    out: list[SectorRank] = []
    for sec, rows in grouped.items():
        if len(rows) < min_sector_stocks:
            continue
        rs1_vals = [r1 - b1 for _, r1, _, _, _, _ in rows if r1 is not None]
        rs3_vals = [r3 - b3 for _, _, r3, _, _, _ in rows if r3 is not None]
        rs6_vals = [r6 - b6 for _, _, _, r6, _, _ in rows if r6 is not None]
        rs1 = round(float(np.median(rs1_vals)), 2) if rs1_vals else None
        rs3 = round(float(np.median(rs3_vals)), 2) if rs3_vals else None
        rs6 = round(float(np.median(rs6_vals)), 2) if rs6_vals else None
        up_pct = round(sum(1 for _, _, _, _, u, _ in rows if u) / len(rows) * 100.0, 1)
        ev_net = round(ev_scores.get(sec, 0.0), 2)

        comp = (
            0.25 * (rs1 or 0.0)
            + 0.35 * (rs3 or 0.0)
            + 0.40 * (rs6 or 0.0)
            + 0.25 * (up_pct - 50.0)
            + float(np.clip(ev_net * 3.0, -12.0, 12.0))
        )
        leaders = [sym for sym, *_ in sorted(rows, key=lambda x: x[5], reverse=True)[:5]]
        out.append(
            SectorRank(
                sector=sec,
                stock_count=len(rows),
                rs_1m_pp=rs1,
                rs_3m_pp=rs3,
                rs_6m_pp=rs6,
                pct_in_uptrend=up_pct,
                event_net_score=ev_net,
                composite_score=round(comp, 2),
                leaders=leaders,
            )
        )

    out.sort(key=lambda x: x.composite_score, reverse=True)
    return out


def discover_candidates(
    universe_df: pd.DataFrame,
    prices_map: dict[str, pd.DataFrame],
    sector_ranks: list[SectorRank],
    events: list[MarketEvent] | None = None,
    *,
    held_symbols: set[str] | None = None,
    exclude_symbols: set[str] | None = None,
    limit: int = 8,
    top_sectors: int = 5,
    max_per_sector: int = 2,
) -> list[CandidateIdea]:
    """Generate tagged research candidates from strong sectors, major events, unusual volume/price, and momentum.

    `exclude_symbols` (e.g., recently researched WATCH/PASS names within cooldown) are skipped unless they have
    a fresh positive `major_event` today, preventing Explorer from re-researching the exact same names every night.
    """
    held = {s.upper() for s in (held_symbols or set())}
    excluded = {s.upper() for s in (exclude_symbols or set())}
    sec_pos = {sr.sector: i + 1 for i, sr in enumerate(sector_ranks)}
    top_sec_set = {sr.sector for sr in sector_ranks[:top_sectors]}

    ev_by_sym: dict[str, list[str]] = {}
    for ev in events or []:
        if ev.action in ("research", "policy_rerank") and ev.direction != "negative":
            for sym in ev.symbols:
                ev_by_sym.setdefault(sym.upper(), []).append(ev.title[:120])

    metrics_rows: list[dict[str, Any]] = []
    for _, row in universe_df.iterrows():
        sym = str(row["symbol"]).strip().upper()
        if sym in held:
            continue
        if sym in excluded and sym not in ev_by_sym:
            continue
        df = prices_map.get(sym)
        if df is None or len(df) < 60:
            continue
        c = df["Close"]
        v = df["Volume"]
        px = float(c.iloc[-1])
        adtv_cr = float((c * v).iloc[-20:].mean() / 1e7)
        ret_1d = float((c.iloc[-1] / c.iloc[-2] - 1.0) * 100.0) if len(c) >= 2 and c.iloc[-2] > 0 else 0.0
        avg_v20 = float(v.iloc[-21:-1].mean()) if len(v) >= 21 else float(v.mean())
        vol_ratio = float(v.iloc[-1] / avg_v20) if avg_v20 > 0 else 1.0
        mom_12_1 = float((c.iloc[-22] / c.iloc[-253] - 1.0) * 100.0) if len(c) >= 253 else None
        s50 = float(c.rolling(50).mean().iloc[-1])
        s200 = float(c.rolling(min(len(c), 200)).mean().iloc[-1])
        in_up = px > s50 and px > s200
        metrics_rows.append({
            "symbol": sym,
            "name": str(row.get("name") or sym),
            "industry": str(row.get("industry") or "Unknown"),
            "price": round(px, 2),
            "adtv_cr": round(adtv_cr, 2),
            "ret_1d": round(ret_1d, 2),
            "vol_ratio": round(vol_ratio, 2),
            "mom_12_1": round(mom_12_1, 2) if mom_12_1 is not None else None,
            "in_up": in_up,
            "sec_rank": sec_pos.get(str(row.get("industry") or "")),
        })

    if not metrics_rows:
        return []

    mom_vals = sorted([m["mom_12_1"] for m in metrics_rows if m["mom_12_1"] is not None])
    mom_p85 = float(np.percentile(mom_vals, 85)) if mom_vals else 999.0

    ideas: list[CandidateIdea] = []
    for m in metrics_rows:
        sources: list[CandidateSource] = []
        score = 0.0
        sym = m["symbol"]
        if m["industry"] in top_sec_set and m["in_up"]:
            sources.append("strong_sector")
            score += max(0.0, 25.0 - 3.0 * ((m["sec_rank"] or 10) - 1))
        if sym in ev_by_sym:
            sources.append("major_event")
            score += 24.0
        if m["ret_1d"] >= 3.5 and m["vol_ratio"] >= 2.0 and m["in_up"]:
            sources.append("unusual_price_volume")
            score += min(25.0, 12.0 + m["ret_1d"] + m["vol_ratio"] * 2.0)
        if m["mom_12_1"] is not None and m["mom_12_1"] >= mom_p85 and m["in_up"]:
            sources.append("momentum_leader")
            mom_v = max(0.0, float(m["mom_12_1"]))
            score += min(35.0, 15.0 + min(mom_v, 100.0) * 0.15 + max(0.0, mom_v - 100.0) * 0.05)

        if not sources:
            continue
        if len(sources) >= 2:
            score += 10.0 * (len(sources) - 1)
        ideas.append(
            CandidateIdea(
                symbol=sym,
                name=m["name"],
                industry=m["industry"],
                price=m["price"],
                adtv_cr=m["adtv_cr"],
                momentum_12_1_pct=m["mom_12_1"],
                ret_1d_pct=m["ret_1d"],
                vol_ratio_20d=m["vol_ratio"],
                sector_rank=m["sec_rank"],
                sources=sources,
                score=round(score, 2),
                event_titles=ev_by_sym.get(sym, [])[:3],
            )
        )

    # Break score ties by 12-1m momentum and liquidity (never alphabetical ticker order!).
    ideas.sort(
        key=lambda x: (
            x.score,
            x.momentum_12_1_pct if x.momentum_12_1_pct is not None else -999.0,
            x.adtv_cr,
        ),
        reverse=True,
    )
    if max_per_sector <= 0:
        return ideas[:limit]
    # Pass 1: diversify across strong sectors (at most `max_per_sector` per sector) so one sector never crowds out the run.
    picked: list[CandidateIdea] = []
    overflow: list[CandidateIdea] = []
    sec_counts: dict[str, int] = {}
    for idea in ideas:
        if len(picked) >= limit:
            break
        if sec_counts.get(idea.industry, 0) < max_per_sector:
            picked.append(idea)
            sec_counts[idea.industry] = sec_counts.get(idea.industry, 0) + 1
        else:
            overflow.append(idea)
    # Pass 2: backfill only if fewer than `limit` unique-sector candidates exist (e.g. narrow/small universes).
    if len(picked) < limit and overflow:
        picked.extend(overflow[: limit - len(picked)])
    return picked
