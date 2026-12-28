# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Momentum crowding & alpha-decay monitor for Niveshak's cross-sectional Nifty 200 momentum strategy."""

from __future__ import annotations

from collections import Counter
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from niveshak.analytics.diagnose import cov_to_corr, ledoit_wolf_cov
from niveshak.models import InvestmentMemo, Rating


class MomentumCrowdingReport(BaseModel):
    as_of: date
    universe_size: int
    top_bucket_size: int
    top_median_pe: float | None = None
    rest_median_pe: float | None = None
    pe_premium_ratio: float | None = None
    sector_hhi: float | None = None
    top_sector: str | None = None
    top_sector_pct: float | None = None
    sector_counts: dict[str, int] = Field(default_factory=dict)
    corr_63d: float | None = None
    corr_252d: float | None = None
    corr_delta: float | None = None
    crowding_score: float = 0.0  # 0 (uncrowded) .. 100 (heavily crowded)
    level: Literal["LOW", "MODERATE", "ELEVATED", "CROWDED"] = "LOW"
    reasons: list[str] = Field(default_factory=list)
    guidance: str = ""


def _memo_pe(m: InvestmentMemo) -> float | None:
    fm = m.facts["fundamental"].metrics if "fundamental" in m.facts else {}
    pe = fm.get("pe")
    if pe is not None:
        v = float(pe)
        if 0.0 < v < 300.0:
            return v
    return None


def _memo_mom_pct(m: InvestmentMemo) -> float | None:
    tm = m.facts["technical"].metrics if "technical" in m.facts else {}
    val = tm.get("momentum_pct_rank")
    return float(val) if val is not None else None


def _mean_offdiag_corr(panel: pd.DataFrame) -> float | None:
    if panel.shape[1] < 3 or len(panel) < 20:
        return None
    cov, _ = ledoit_wolf_cov(panel.values)
    corr = cov_to_corr(cov)
    n = corr.shape[0]
    mask = ~np.eye(n, dtype=bool)
    return round(float(corr[mask].mean()), 3)


def analyze_momentum_crowding(
    memos: list[InvestmentMemo],
    price_map: dict[str, pd.DataFrame] | None = None,
    *,
    top_pct: float = 80.0,
    as_of: date | None = None,
    prefiltered: bool = False,
    baseline_rest_pe: float | None = None,
    total_universe_size: int | None = None,
) -> MomentumCrowdingReport:
    """Measure valuation froth, sector concentration (HHI), and intra-basket correlation of the top-momentum quintile.

    When `prefiltered=True` (two-stage fast scan that only analysed top-momentum finalists), `rest_memos` is truncated
    and does not represent the bottom 80% of the universe; pass `baseline_rest_pe` from a full-universe baseline or leave
    `None` so the score rescales cleanly across the exact HHI and correlation components.
    """
    ref_date = as_of or (memos[0].as_of if memos else date.today())
    uni_size = int(total_universe_size) if total_universe_size and total_universe_size > len(memos) else len(memos)
    if not memos:
        return MomentumCrowdingReport(as_of=ref_date, universe_size=0, top_bucket_size=0,
                                      guidance="No memos available to evaluate momentum crowding.")

    top_memos = [m for m in memos if (_memo_mom_pct(m) or 0.0) >= top_pct]
    if len(top_memos) < 3:
        top_memos = [m for m in memos if m.rating == Rating.BUY]
    top_syms = {m.symbol for m in top_memos}
    rest_memos = [m for m in memos if m.symbol not in top_syms]

    # 1. Valuation froth: top-quintile median P/E vs rest of universe median P/E
    top_pes = [p for m in top_memos if (p := _memo_pe(m)) is not None]
    top_med_pe = round(float(np.median(top_pes)), 1) if top_pes else None
    if prefiltered:
        rest_med_pe = round(float(baseline_rest_pe), 1) if (baseline_rest_pe and baseline_rest_pe > 0) else None
    else:
        rest_pes = [p for m in rest_memos if (p := _memo_pe(m)) is not None]
        rest_med_pe = round(float(np.median(rest_pes)), 1) if rest_pes else None
    pe_ratio = round(top_med_pe / rest_med_pe, 2) if (top_med_pe and rest_med_pe and rest_med_pe > 0) else None

    # 2. Sector concentration (HHI on 0-10,000 scale & top-sector share)
    sec_counts = Counter((m.industry or "Unknown") for m in top_memos)
    hhi = top_sec = top_sec_pct = None
    if top_memos:
        n_top = len(top_memos)
        shares = [c / n_top for c in sec_counts.values()]
        hhi = round(sum(s * s for s in shares) * 10_000.0, 0)
        top_sec, top_cnt = sec_counts.most_common(1)[0]
        top_sec_pct = round(top_cnt / n_top * 100.0, 1)

    # 3. Intra-basket pairwise correlation (recent 63d vs 252d baseline); require >=90% bars so sparse IPOs don't shrink windows
    corr_63 = corr_252 = corr_delta = None
    if price_map and len(top_memos) >= 3:
        ordered_top = sorted(top_memos, key=lambda m: _memo_mom_pct(m) or 0.0, reverse=True)[:40]
        series = {m.symbol: price_map[m.symbol]["Close"].dropna() for m in ordered_top if m.symbol in price_map}
        if len(series) >= 3:
            rets = pd.DataFrame(series).sort_index().pct_change()
            r63_raw = rets.tail(63)
            r63 = r63_raw.dropna(axis=1, thresh=max(20, int(len(r63_raw) * 0.90))).dropna(how="any")
            corr_63 = _mean_offdiag_corr(r63)
            r252_raw = rets.tail(252)
            r252 = r252_raw.dropna(axis=1, thresh=max(60, int(len(r252_raw) * 0.90))).dropna(how="any")
            corr_252 = _mean_offdiag_corr(r252)
            if corr_63 is not None and corr_252 is not None:
                corr_delta = round(corr_63 - corr_252, 3)

    # 4. Composite crowding score (0-100) from valuation (0-35), sector HHI (0-30), and correlation (0-35)
    score = 0.0
    reasons: list[str] = []
    if pe_ratio is not None:
        val_pts = max(0.0, min(35.0, (pe_ratio - 1.0) / 1.0 * 35.0))
        score += val_pts
        if pe_ratio >= 1.6:
            reasons.append(f"Valuation froth: top-momentum median P/E {top_med_pe}x is {pe_ratio:.2f}x universe ({rest_med_pe}x)")
    if hhi is not None and top_sec_pct is not None:
        hhi_pts = max(0.0, min(30.0, (hhi - 1000.0) / 2500.0 * 30.0))
        score += hhi_pts
        if top_sec_pct >= 35.0 or hhi >= 2200.0:
            reasons.append(f"Sector crowding: {top_sec} is {top_sec_pct:.1f}% of top momentum (HHI {hhi:.0f})")
    if corr_63 is not None:
        corr_pts = max(0.0, min(25.0, (corr_63 - 0.12) / 0.38 * 25.0))
        delta_pts = max(0.0, min(10.0, (corr_delta or 0.0) / 0.15 * 10.0))
        score += corr_pts + delta_pts
        if corr_63 >= 0.38:
            reasons.append(f"High 63d intra-basket correlation ({corr_63:.2f} vs 252d {corr_252})")
        elif corr_delta is not None and corr_delta >= 0.10:
            reasons.append(f"Spiking momentum correlation (+{corr_delta:.2f} over 252d baseline)")
    # Scale strictly by the actual available component weights when any component (P/E or correlation) is absent
    avail_max = (
        (35.0 if pe_ratio is not None else 0.0)
        + (30.0 if (hhi is not None and top_sec_pct is not None) else 0.0)
        + (35.0 if corr_63 is not None else 0.0)
    )
    if 0.0 < avail_max < 100.0:
        score = min(100.0, score * (100.0 / avail_max))

    score = round(min(100.0, max(0.0, score)), 1)
    if score >= 70.0:
        level: Literal["LOW", "MODERATE", "ELEVATED", "CROWDED"] = "CROWDED"
        guidance = (
            "Momentum basket is heavily crowded — avoid chasing stretched breakouts, enforce strict 25% sector caps, "
            "and consider staggering new entries or trimming highest-beta winners."
        )
    elif score >= 50.0:
        level = "ELEVATED"
        guidance = (
            "Elevated momentum crowding — stick to pullback entries inside the entry zone and watch weekly stops closely."
        )
    elif score >= 30.0:
        level = "MODERATE"
        guidance = "Normal momentum dispersion — standard position sizing and sector caps apply."
    else:
        level = "LOW"
        guidance = "Healthy, broad-based momentum leadership across sectors with low valuation/correlation crowding."

    return MomentumCrowdingReport(
        as_of=ref_date,
        universe_size=uni_size,
        top_bucket_size=len(top_memos),
        top_median_pe=top_med_pe,
        rest_median_pe=rest_med_pe,
        pe_premium_ratio=pe_ratio,
        sector_hhi=hhi,
        top_sector=top_sec,
        top_sector_pct=top_sec_pct,
        sector_counts=dict(sec_counts.most_common()),
        corr_63d=corr_63,
        corr_252d=corr_252,
        corr_delta=corr_delta,
        crowding_score=score,
        level=level,
        reasons=reasons,
        guidance=guidance,
    )


CROWDING_FILENAME = "crowding.json"


def save_crowding(folder: Path, report: MomentumCrowdingReport) -> Path:
    """Persist crowding summary inside a scan folder so /portfolio and `watch` never re-parse 200 memos."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / CROWDING_FILENAME
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_latest_crowding(reports_root: Path, day: str | None = None) -> tuple[str, MomentumCrowdingReport] | None:
    """Fast O(1) read of persisted `crowding.json` (zero memo parsing or network calls)."""
    if not reports_root.exists():
        return None
    folders = [reports_root / day] if day else sorted((p for p in reports_root.iterdir() if p.is_dir()), reverse=True)
    for f in folders:
        p = f / CROWDING_FILENAME
        if p.exists():
            try:
                return f.name, MomentumCrowdingReport.model_validate_json(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
    return None

