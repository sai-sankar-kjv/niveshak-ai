# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Render InvestmentMemo to Markdown / HTML / JSON (and optional on-demand PDF) under reports/YYYY-MM-DD/."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path
from typing import Literal

from jinja2 import Environment, FileSystemLoader, select_autoescape

from niveshak.analytics.macro import incident_note
from niveshak.config import get_settings
from niveshak.models import InvestmentMemo, Rating

ReportDetail = Literal["short", "long"]

_EVID_ID = r"[FTANDVPML]\.[A-Za-z0-9_.\-]+"
_CITE_TAG_RE = re.compile(rf"\s*\[{_EVID_ID}(?:\s*,\s*{_EVID_ID})*\]")

TEMPLATES = Path(__file__).parent / "templates"

RATING_COLOR = {
    Rating.BUY: "#0a7d32",
    Rating.ACCUMULATE: "#3d8c40",
    Rating.WATCHLIST: "#b7791f",
    Rating.AVOID: "#c53030",
}

KEY_METRICS = {
    "fundamental": ["market_cap_cr", "pe", "median_pe_5y", "pe_percentile_5y", "pb", "roe_pct", "roe_5y_avg_pct",
                    "roce_pct", "sales_cagr_3y", "eps_cagr_3y", "profit_yoy_last_q", "debt_to_equity",
                    "interest_cover", "ocf_to_pat_3y", "ocf_to_pat_latest", "fcf_to_pat_3y", "fcf_to_pat_latest",
                    "fcf_yield_pct", "net_debt_cr", "net_debt_to_equity",
                    "other_income_pct_pbt", "contingent_pct_networth", "gross_npa_pct", "net_npa_pct", "roa_pct",
                    "promoter_pct", "promoter_change_4q_pp", "promoter_pledged_pct", "fii_pct", "dii_pct"],
    "technical": ["price", "price_date", "trading_series", "circuit_band_pct", "delivery_pct", "surveillance_flags",
                  "next_ipo_lockin_days", "momentum_12_1_pct", "momentum_pct_rank", "annualized_vol_pct",
                  "vol_adj_momentum", "sma50", "sma200", "sma200_slope_pct_month", "trend_stage", "rsi_weekly",
                  "rsi_monthly", "mansfield_rs", "rel_return_6m_pp", "rel_return_12m_pp", "stock_vs_sector_3m_pp",
                  "stock_vs_sector_6m_pp", "stock_vs_sector_12m_pp", "high_52w", "pct_below_52w_high",
                  "atr_weekly_pct", "avg_traded_value_cr_20d"],
    "macro_news": ["market_regime", "sector_rel_3m_pp", "sector_rel_6m_pp", "sector_rel_12m_pp", "rbi_repo_rate_pct",
                   "rbi_stance", "cpi_inflation_pct", "iip_growth_pct", "fii_net_cr", "dii_net_cr", "fii_5d_net_cr",
                   "bulk_block_deals_90d", "usdinr_3m_change_pct", "brent_3m_change_pct", "india_vix",
                   "material_events_90d", "news_impact_sum"],
}


def safe_url(u: str | None) -> str:
    """Allow only http(s) links in rendered HTML/Markdown (prevents javascript: XSS from untrusted feeds)."""
    s = (u or "").strip()
    return s if s.startswith(("http://", "https://")) else ""


def inr(x, decimals: int = 2) -> str:
    """Indian digit grouping: 1234567.8 -> 12,34,567.80"""
    if x is None:
        return "–"
    neg = x < 0
    s = f"{abs(x):.{decimals}f}"
    whole, _, frac = s.partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return ("-" if neg else "") + whole + (f".{frac}" if frac else "")


def fmt(x) -> str:
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return inr(x, 2) if abs(x) >= 1000 else f"{x:g}"
    if isinstance(x, list):
        return ", ".join(fmt(i) for i in x)
    return str(x)


def review_badge(memo: InvestmentMemo) -> tuple[bool, str, str]:
    """Return (needs_review, badge_label, badge_color) so gated BUY memos are visually distinct at Page 1."""
    base_label = memo.rating.value
    base_color = RATING_COLOR[memo.rating]
    if memo.rating not in (Rating.BUY, Rating.ACCUMULATE):
        return False, base_label, base_color
    judge = (memo.debate or {}).get("judge") if isinstance(memo.debate, dict) else None
    jside = judge.get("stronger_side") if isinstance(judge, dict) else None
    tm = memo.facts["technical"].metrics if "technical" in memo.facts else {}
    rsi_w = tm.get("rsi_weekly")
    if (memo.human_review or jside == "bear" or (rsi_w is not None and float(rsi_w) >= 75.0)
            or incident_note(memo)):
        return True, f"{base_label} · REVIEW", "#b7791f"
    return False, base_label, base_color


def tranche_guidance(memo: InvestmentMemo) -> str:
    """Lot-aware fractional starter-tranche playbook for gated or overbought BUY memos (advisory, never alters sizing)."""
    if memo.rating not in (Rating.BUY, Rating.ACCUMULATE):
        return ""
    judge = (memo.debate or {}).get("judge") if isinstance(memo.debate, dict) else None
    jside = judge.get("stronger_side") if isinstance(judge, dict) else None
    tm = memo.facts["technical"].metrics if "technical" in memo.facts else {}
    rsi_w = tm.get("rsi_weekly")
    overbought = rsi_w is not None and float(rsi_w) >= 75.0
    reasons = []
    if memo.human_review:
        reasons.append("human review requested")
    if jside == "bear":
        reasons.append("Debate Judge found bear stronger")
    if overbought:
        reasons.append(f"overbought weekly RSI {float(rsi_w):.1f}")
    if incident_note(memo):
        reasons.append("recent cyber incident")
    if not reasons:
        return ""
    why = ", ".join(reasons)
    sma50 = tm.get("sma50")
    pullback_ref = f"50-DMA (Rs {inr(sma50)})" if sma50 else "20/50-DMA"
    pos = memo.position
    if pos and pos.qty >= 2:
        starter = max(1, pos.qty // 2)
        rem = pos.qty - starter
        return (
            f"Staged entry suggested ({why}): consider a 50% starter tranche of {starter} share(s) now "
            f"(~Rs {inr(starter * (memo.price or 0), 0)}) and add the remaining {rem} share(s) only on a pullback "
            f"toward the {pullback_ref} or once weekly RSI cools below 65."
        )
    if pos and pos.qty == 1:
        return (
            f"Caution ({why}): 1-share indivisible lot cannot be split into tranches — "
            f"either wait for a pullback toward the {pullback_ref} / weekly RSI < 65, or accept full 1-share stop risk."
        )
    return (
        f"Staged entry suggested ({why}): consider a 0.5x starter tranche initially and deploy the remaining 0.5x "
        f"only on a pullback toward the {pullback_ref} or once weekly RSI cools below 65."
    )


def asm_risk_headsup(memo: InvestmentMemo) -> str:
    """Plain-language informational heads-up for parabolic BUY stocks (12-1m > 100%, weekly RSI > 80).

    Purely informational — never alters rating, score, or position sizing.
    """
    if memo.rating not in (Rating.BUY, Rating.ACCUMULATE):
        return ""
    tm = memo.facts["technical"].metrics if "technical" in memo.facts else {}
    if tm.get("surveillance_flags"):
        return ""
    mom = tm.get("momentum_12_1_pct")
    rsi_w = tm.get("rsi_weekly")
    if mom is not None and rsi_w is not None and float(mom) > 100.0 and float(rsi_w) > 80.0:
        return (
            f"Heads-up (up {float(mom):.0f}% in 12m, weekly RSI {float(rsi_w):.0f}): "
            "stocks like this are often put on exchange surveillance (ASM Stage I); "
            "that's a caution, not a sell signal."
        )
    return ""


def clean_prose(text: str | None) -> str:
    """Strip internal evidence tags like `[F.fundamental.pe]` for clean, jargon-free Short summaries."""
    if not text:
        return ""
    s = _CITE_TAG_RE.sub("", str(text))
    s = re.sub(r"\s+([.,;:])", r"\1", s)
    return re.sub(r"\s{2,}", " ", s).strip()


def shorten_words(text: str | None, width: int = 95) -> str:
    """Word-boundary truncation so headlines never cut mid-word (e.g. `Disclos`, `Cof`)."""
    s = " ".join(str(text or "").split())
    if len(s) <= width:
        return s
    out = textwrap.shorten(s, width=width, placeholder="…")
    return out if out != "…" else s[: max(1, width - 1)].rstrip() + "…"


_GENERIC_PEER_GROUPS = {"company", "name", "s.no.", "s.no", "sno"}


def peer_group_label(memo: InvestmentMemo) -> str:
    """Readable peer-group name; replaces Screener's generic `Company` header with the stock's industry."""
    grp = str((memo.peers or {}).get("group") or "").strip()
    if grp and grp.lower() not in _GENERIC_PEER_GROUPS:
        return grp
    return memo.industry or "Industry peers"


def peer_pe_context(memo: InvestmentMemo) -> dict | None:
    """Null-safe peer P/E comparison for Short summaries (falls back to own Screener P/E or P/B for loss-makers)."""
    metrics = (memo.peers or {}).get("metrics") or {}
    pe_row = metrics.get("P/E")
    if not pe_row or pe_row.get("peer_median") is None:
        return None
    fm = memo.facts["fundamental"].metrics if "fundamental" in memo.facts else {}
    own_pe = pe_row.get("own")
    if own_pe is None:
        own_pe = fm.get("pe")
    eps_ttm = fm.get("eps_ttm")
    return {
        "group": peer_group_label(memo),
        "peer_median": pe_row["peer_median"],
        "own_pe": own_pe,
        "loss_making": own_pe is None and eps_ttm is not None and eps_ttm <= 0,
        "pb": fm.get("pb"),
    }


def action_guidance(memo: InvestmentMemo) -> dict[str, dict[str, str]]:
    """Plain-English Buy / Hold / Sell recommendation split for new buyers vs. existing holders."""
    guide = _rating_guidance(memo)
    note = incident_note(memo)
    if note:
        for side in guide.values():
            side["detail"] = f"{side['detail']} ⚠️ {note}."
    return guide


def _rating_guidance(memo: InvestmentMemo) -> dict[str, dict[str, str]]:
    needs_rev, _, _ = review_badge(memo)
    stop_txt = f"₹{inr(memo.invalidation_price)}" if memo.invalidation_price else "the stop-loss"
    entry_txt = (
        f"₹{inr(memo.entry_zone[0])}–₹{inr(memo.entry_zone[1])}"
        if memo.entry_zone
        else (f"around ₹{inr(memo.price)}" if memo.price else "current levels")
    )
    target_txt = (
        f"₹{inr(memo.target_zone[0])}–₹{inr(memo.target_zone[1])}"
        if memo.target_zone
        else "no fixed target — ride the trend until the stop-loss triggers"
    )
    tm = memo.facts["technical"].metrics if "technical" in memo.facts else {}
    judge = (memo.debate or {}).get("judge") if isinstance(memo.debate, dict) else None
    jside = judge.get("stronger_side") if isinstance(judge, dict) else None
    rsi_w = tm.get("rsi_weekly")
    stage = tm.get("trend_stage")
    cautions = []
    if memo.human_review:
        cautions.append("manual review is flagged")
    if jside == "bear":
        cautions.append("the fundamental debate leans bearish")
    if rsi_w is not None and float(rsi_w) >= 75.0:
        cautions.append(f"weekly RSI is overbought ({float(rsi_w):.0f})")
    if incident_note(memo):
        cautions.append("a cyber incident was recently reported")
    failed_caps = [g.name for g in memo.gates if not g.passed and g.effect in ("veto", "cap_watchlist")]
    asm_note = asm_risk_headsup(memo)
    asm_suffix = f" {asm_note}" if asm_note else ""

    if memo.rating == Rating.BUY and not needs_rev:
        return {
            "new_buyer": {
                "label": "BUY",
                "tone": "ok",
                "detail": (
                    f"Buy in {entry_txt}; target {target_txt}. "
                    f"Stop-loss: sell if it ends any week below {stop_txt}.{asm_suffix}"
                ),
            },
            "existing_holder": {
                "label": "HOLD",
                "tone": "ok",
                "detail": f"Uptrend is strong. Stay invested; stop-loss triggers only if it ends any week below {stop_txt}.",
            },
        }
    if memo.rating == Rating.BUY and needs_rev:
        why = ", ".join(cautions) or "caution is flagged"
        return {
            "new_buyer": {
                "label": "BUY WITH CAUTION",
                "tone": "warn",
                "detail": (
                    f"Momentum qualifies as BUY ({entry_txt}), but {why}. Read the risks below and consider buying "
                    f"in two smaller steps. Stop-loss: sell if it ends any week below {stop_txt}.{asm_suffix}"
                ),
            },
            "existing_holder": {
                "label": "HOLD — WATCH STOP",
                "tone": "warn",
                "detail": (
                    f"Stay invested while weekly closes hold above stop-loss {stop_txt}, "
                    f"but avoid adding more until these cautions ease ({why})."
                ),
            },
        }
    if memo.rating == Rating.ACCUMULATE:
        return {
            "new_buyer": {
                "label": "WAIT FOR DIP",
                "tone": "warn",
                "detail": (
                    f"Buy gradually if price dips into {entry_txt}. "
                    f"Stop-loss: sell if it ends any week below {stop_txt}.{asm_suffix}"
                ),
            },
            "existing_holder": {
                "label": "HOLD",
                "tone": "ok",
                "detail": f"Keep holding while weekly closes stay above stop-loss {stop_txt}.",
            },
        }
    if memo.rating == Rating.AVOID:
        why = ", ".join(failed_caps) if failed_caps else "a safety/governance check"
        return {
            "new_buyer": {
                "label": "DO NOT BUY",
                "tone": "bad",
                "detail": f"Failed {why}. Keep your money out of this stock.",
            },
            "existing_holder": {
                "label": "SELL / EXIT",
                "tone": "bad",
                "detail": f"Failed {why}. Consider selling promptly rather than holding through governance risk.",
            },
        }
    # WATCHLIST — distinguish falling/weak stocks from sideways/recovering ones in plain English
    mp = tm.get("momentum_pct_rank")
    if failed_caps:
        cap_txt = ", ".join(failed_caps)
        return {
            "new_buyer": {
                "label": "DO NOT BUY YET",
                "tone": "warn",
                "detail": f"Blocked by a safety check: {cap_txt}. Wait until that clears before buying.",
            },
            "existing_holder": {
                "label": "HOLD WITH CAUTION",
                "tone": "warn",
                "detail": (
                    f"Flagged on {cap_txt}. Sell if it ends any week below stop-loss {stop_txt}, "
                    "or consider moving your money into a stronger stock."
                ),
            },
        }
    is_weak = (stage == 4) or (mp is not None and float(mp) < 30.0)
    if is_weak:
        rank_txt = f"price momentum is very weak ({mp:.0f}/100)" if mp is not None else "price trend is weak"
        return {
            "new_buyer": {
                "label": "DO NOT BUY YET",
                "tone": "bad" if stage == 4 else "warn",
                "detail": f"Avoid buying right now — {rank_txt}. Wait for the stock to recover into a clear uptrend.",
            },
            "existing_holder": {
                "label": "SELL / SWITCH" if stage == 4 else "CONSIDER SELLING",
                "tone": "bad" if stage == 4 else "warn",
                "detail": (
                    f"The stock is lagging badly — {rank_txt}. Sell if it ends any week below stop-loss {stop_txt}, "
                    "or consider switching into a stronger stock. If you're in profit and close to 1 year of holding, "
                    "waiting past 12 months lowers your capital-gains tax."
                ),
            },
        }
    rank_txt = f"momentum is average ({mp:.0f}/100)" if mp is not None else "price trend is sideways"
    return {
        "new_buyer": {
            "label": "WAIT",
            "tone": "warn",
            "detail": f"Keep on your watchlist — {rank_txt}, not strong enough for a fresh buy yet.",
        },
        "existing_holder": {
            "label": "HOLD",
            "tone": "warn",
            "detail": (
                f"Okay to keep holding while weekly closes stay above stop-loss {stop_txt}. "
                "If you find a stronger stock, you can switch — check if you're near 12 months first to save tax on gains."
            ),
        },
    }


def short_snapshot(memo: InvestmentMemo) -> list[tuple[str, str, str]]:
    """Six high-signal KPI tiles for the Short investor report (no 60-row metric wall)."""
    fm = memo.facts["fundamental"].metrics if "fundamental" in memo.facts else {}
    tm = memo.facts["technical"].metrics if "technical" in memo.facts else {}
    tiles: list[tuple[str, str, str]] = []

    px = f"₹{inr(memo.price)}" if memo.price is not None else "–"
    off_hi = tm.get("pct_below_52w_high")
    stage = tm.get("trend_stage")
    sub1 = f"{off_hi:.1f}% off 52W high" if off_hi is not None else (f"Stage {stage}" if stage else "")
    tiles.append(("Price", px, sub1))

    mp = tm.get("momentum_pct_rank")
    if mp is None:
        sub2 = "n/a"
    elif mp >= 80:
        sub2 = "Strong (top 20%)"
    elif mp >= 40:
        sub2 = "Moderate"
    elif mp >= 20:
        sub2 = "Weak"
    else:
        sub2 = "Very weak"
    tiles.append(("Momentum", f"{mp:.0f}/100" if mp is not None else "–", sub2))

    pe, med_pe = fm.get("pe"), fm.get("median_pe_5y")
    tiles.append(("P/E Ratio", f"{pe:.1f}x" if pe is not None else "–", f"5Y median {med_pe:.1f}x" if med_pe else ""))

    if fm.get("is_financial"):
        roa, gnpa = fm.get("roa_pct"), fm.get("gross_npa_pct")
        tiles.append(("ROA / ROE", f"{fm['roe_pct']:.1f}%" if fm.get("roe_pct") is not None else "–",
                      f"ROA {roa:.2f}%" if roa is not None else ""))
        tiles.append(("Asset Quality", f"GNPA {gnpa:.2f}%" if gnpa is not None else "–",
                      f"NNPA {fm['net_npa_pct']:.2f}%" if fm.get("net_npa_pct") is not None else ""))
    else:
        roe, roce = fm.get("roe_pct"), fm.get("roce_pct")
        tiles.append(("ROE / ROCE", f"{roe:.1f}%" if roe is not None else "–",
                      f"ROCE {roce:.1f}%" if roce is not None else ""))
        ocf_p, de = fm.get("ocf_to_pat_3y"), fm.get("debt_to_equity")
        tiles.append(("Cash & Debt", f"OCF/PAT {ocf_p:.2f}x" if ocf_p is not None else "–",
                      f"Debt/Eq {de:.2f}x" if de is not None else ""))

    q_pat, s_cagr = fm.get("profit_yoy_last_q"), fm.get("sales_cagr_3y")
    tiles.append(("Last Qtr Profit", f"{q_pat:+.1f}% YoY" if q_pat is not None else "–",
                  f"3Y sales {s_cagr:+.1f}%" if s_cagr is not None else ""))
    return tiles


def default_report_detail() -> ReportDetail:
    val = str(get_settings().get("report_format", "short")).lower()
    return "long" if val == "long" else "short"


def _env() -> Environment:
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html", "html.j2"]),
                      trim_blocks=True, lstrip_blocks=True)
    env.filters["inr"] = inr
    env.filters["fmt"] = fmt
    env.filters["safe_url"] = safe_url
    env.filters["clean_prose"] = clean_prose
    env.filters["shorten"] = shorten_words
    env.globals["KEY_METRICS"] = KEY_METRICS
    env.globals["RATING_COLOR"] = RATING_COLOR
    env.globals["review_badge"] = review_badge
    env.globals["incident_note"] = incident_note
    env.globals["tranche_guidance"] = tranche_guidance
    env.globals["asm_risk_headsup"] = asm_risk_headsup
    env.globals["action_guidance"] = action_guidance
    env.globals["short_snapshot"] = short_snapshot
    env.globals["peer_group_label"] = peer_group_label
    env.globals["peer_pe_context"] = peer_pe_context
    return env


def to_markdown(memo: InvestmentMemo, detail: ReportDetail | None = None) -> str:
    mode = detail or default_report_detail()
    tpl = "memo.md.j2" if mode == "long" else "memo_short.md.j2"
    return _env().get_template(tpl).render(m=memo)


def to_html(
    memo: InvestmentMemo,
    standalone: bool = True,
    pdf_url: str | None = None,
    detail: ReportDetail | None = None,
    switch_url: str | None = None,
) -> str:
    mode = detail or default_report_detail()
    tpl = "memo.html.j2" if mode == "long" else "memo_short.html.j2"
    return _env().get_template(tpl).render(
        m=memo, standalone=standalone, pdf_url=pdf_url, switch_url=switch_url, detail=mode
    )


def find_chrome(explicit: str | None = None) -> str | None:
    """Locate a local Chrome/Chromium/Edge/Brave binary for zero-dependency headless A4 PDF export."""
    for cand in (explicit, os.environ.get("NIVESHAK_CHROME_BIN")):
        if cand and Path(cand).is_file():
            return cand
    mac_apps = (
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
    )
    for app_path in mac_apps:
        if Path(app_path).is_file():
            return app_path
    for name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
        found = shutil.which(name)
        if found:
            return found
    return None


def to_pdf(
    memo: InvestmentMemo,
    out_path: str | Path,
    *,
    chrome_bin: str | None = None,
    timeout: float = 45.0,
    detail: ReportDetail | None = None,
) -> Path:
    """Render an InvestmentMemo on demand to a crisp A4 PDF via local headless Chrome/Chromium."""
    chrome = find_chrome(chrome_bin)
    if not chrome:
        raise RuntimeError(
            "No Chrome/Chromium/Edge binary found for headless PDF export. "
            "Open the .html memo in your browser and click 'Save as PDF' (or set NIVESHAK_CHROME_BIN)."
        )
    dest = Path(out_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    html_str = to_html(memo, standalone=True, detail=detail)
    with tempfile.TemporaryDirectory(prefix="niveshak-pdf-") as tmpdir:
        tmp_html = Path(tmpdir) / f"{memo.symbol}.html"
        tmp_html.write_text(html_str, encoding="utf-8")
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--no-pdf-header-footer",
            f"--print-to-pdf={dest}",
            tmp_html.as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if proc.returncode != 0 or not dest.exists() or dest.stat().st_size < 100:
            err = (proc.stderr or proc.stdout or "").strip()[:240]
            raise RuntimeError(f"headless PDF render failed (exit {proc.returncode}): {err}")
        if not dest.read_bytes().startswith(b"%PDF-"):
            raise RuntimeError(f"output {dest} is not a valid PDF")
    return dest


def save_memo(memo: InvestmentMemo, reports_dir: str | Path, detail: ReportDetail | None = None) -> dict[str, str]:
    mode = detail or default_report_detail()
    out = Path(reports_dir) / memo.as_of.isoformat()
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for ext, content in (
        ("md", to_markdown(memo, detail=mode)),
        ("html", to_html(memo, detail=mode)),
        ("json", memo.model_dump_json(indent=2)),
    ):
        p = out / f"{memo.symbol}.{ext}"
        p.write_text(content, encoding="utf-8")
        paths[ext] = str(p)
    return paths


def load_memo(path: str | Path) -> InvestmentMemo:
    return InvestmentMemo.model_validate_json(Path(path).read_text())
