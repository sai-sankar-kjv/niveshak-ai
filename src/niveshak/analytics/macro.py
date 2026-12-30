# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Deterministic macro, sector and event analysis (the LLM later refines news sentiment)."""

from __future__ import annotations

import re
import textwrap
from datetime import datetime, timedelta
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd

from niveshak.analytics.technicals import num, pct_return
from niveshak.models import Facts, Instrument, InvestmentMemo, NewsItem

# +1 = benefits, -1 = hurt. rates: from rate *hikes*; inr_weak: from rupee depreciation; crude_up: from oil rally.
SECTOR_SENSITIVITY: dict[str, dict[str, int]] = {
    "Financial Services": {"rates": -1},
    "Realty": {"rates": -1},
    "Automobile and Auto Components": {"rates": -1, "crude_up": -1},
    "Consumer Durables": {"rates": -1},
    "Information Technology": {"inr_weak": 1},
    "Healthcare": {"inr_weak": 1},
    "Chemicals": {"inr_weak": 1, "crude_up": -1},
    "Oil Gas & Consumable Fuels": {},  # split below: upstream producers benefit from crude; downstream OMCs are hurt
    "Fast Moving Consumer Goods": {"crude_up": -1},
    "Capital Goods": {"rates": -1},
    "Construction": {"rates": -1},
    "Construction Materials": {"rates": -1, "crude_up": -1},
    "Power": {"rates": -1},
    "Metals & Mining": {},
    "Telecommunication": {"rates": -1},
    "Textiles": {"inr_weak": 1},
}

UPSTREAM_OIL = {"ONGC", "OIL"}
DOWNSTREAM_OMC = {"IOC", "BPCL", "HINDPETRO", "MRPL", "CHENNPETRO"}

CYCLICAL = {"Capital Goods", "Construction", "Construction Materials", "Metals & Mining", "Automobile and Auto Components",
            "Power", "Realty"}

# (pattern, impact, governance_veto). First match wins, so neutral/resolution patterns come first.
# Calibrated on real NSE filings: routine scheme approvals, rescinded penalties, exchange news-verification queries and
# bank borrower-fraud reporting are NOT governance events.
EVENT_RULES: list[tuple[str, int, bool]] = [
    (r"rescission|rescinded|revoked|set(?:ting)? aside|withdrawn|dismissed|quashed", 0, False),
    (r"news verification|sought clarification|clarification (?:with respect|on|regarding) (?:news|rumou?r|price|volume|media)",
     0, False),
    (r"settlement (?:order|application|proceedings?)|consent order|regarding settlement", -1, False),
    (r"scheme of (?:amalgamation|arrangement)|reduction of (?:equity )?share capital|capital reduction|demerger", 0, False),
    (r"resignation of (?:the )?statutory auditors? of (?:a |its )?(?:material )?(?:wholly[- ]owned )?subsidiar", -1, False),
    (r"resignation of (?:the )?(?:statutory )?auditor|auditor.{0,20}resign", -2, True),
    (r"forensic audit", -2, True),
    (r"\b(?:arrest(?:ed)? of|search and seizure|raids? (?:by|at)|enforcement directorate)\b", -2, True),
    (r"default in (?:the )?(?:payment|repayment|servicing)", -2, True),
    (r"(?:initiation|commencement|admission) of (?:the )?corporate insolvency"
     r"|cirp (?:initiated|admitted) against the company", -2, True),
    (r"sebi (?:order|adjudicat)|(?:order|directions?) (?:passed )?by sebi"
     r"|debarred|restrained from (?:accessing|dealing)", -2, True),
    (r"fraud/default/arrest", -1, False),  # NSE category used by banks to report borrower frauds; needs reading, not a veto
    (r"penalty|show cause|demand notice|tax demand|pendency of litigation|litigation\(s\)/dispute"
     r"|action\(s\) (?:initiated|taken) or orders? passed"
     r"|receipt of (?:an? )?order from .*(?:tax|gst|customs|excise|income[- ]tax|commissioner|tribunal|court|"
     r"authority|regulator|rbi|sebi|mca|roc|ministry|department|board|pollution)"
     r"|(?:gst|tax|customs|excise|assessment|adjudication|demand|imposing penalty|fine) order", -1, False),
    (r"resignation of (?:the )?(?:chief financial officer|cfo|managing director|ceo)", -1, False),
    (r"creation of (?:pledge|encumbrance)|pledge.*creat", -1, False),
    (r"downgrade|credit rating.*(?:revised|reaffirm).*negative", -1, False),
    (r"release of (?:pledge|encumbrance)|revocation of pledge", 1, False),
    (r"buy ?back|bonus issue", 1, False),
    (r"credit rating.*upgrade|rating upgrade|upgraded (?:to|by)", 1, False),
    (r"(?:bags?|wins?|award(?:ed)? of|secures?) .*(?:order|contract)"
     r"|receipt of (?:an? )?(?:purchase|work|supply|service|export|epc|domestic|international|commercial|large|major|new|repeat) "
     r"(?:order|contract|loa|letter of (?:award|intent))"
     r"|order (?:win|inflow)", 1, False),
    (r"capacity expansion|commissioning|commercial production", 1, False),
    (r"acquisition|amalgamation|merger", 0, False),
]


def dedupe_announcements(items: list[NewsItem]) -> list[NewsItem]:
    """Collapse same-day NSE duplicate Reg-30 filings posted under two category prefixes (e.g. Litigation + Material Issue)."""
    seen: set[tuple[str, str]] = set()
    out: list[NewsItem] = []
    for item in items:
        day = item.published.date().isoformat() if item.published else ""
        body = item.title.split(":", 1)[1] if ":" in item.title else item.title
        body = re.sub(r"^.*?\bhas informed(?:\s+the\s+exchange)?\s+(?:about|regarding|on|that)\s+", "", body.lower())
        norm = re.sub(r"\W+", " ", body).strip()[:90]
        key = (day, norm)
        if norm and key in seen:
            continue
        if norm:
            seen.add(key)
        out.append(item)
    return out


def classify_event(title: str) -> tuple[int, bool]:
    t = title.lower()
    for pat, impact, adverse in EVENT_RULES:
        if re.search(pat, t):
            return impact, adverse
    return 0, False


# ---- cyber / security incidents (review warnings only: never scored, never a veto) ----
_INCIDENT = (
    r"(?:cyber[\s-]?(?:security[\s-]?)?(?:attack|breach|incident|fraud|compromise|intrusion)s?"
    r"|ransomware|malware|data[\s-](?:breach(?:es)?|leaks?|compromise)"
    r"|hack(?:ed|ers)|unauthori[sz]ed\s+(?:access|transactions?|transfers?)"
    r"|(?:it|information)\s+security\s+incidents?)"
)
_INCIDENT_RE = re.compile(rf"\b{_INCIDENT}\b", re.IGNORECASE)
# Only a denial of the incident itself; "denies negligence after a cyber fraud" and
# "denies customer data leak after cyber attack" are still incidents.
_DENIAL_RE = re.compile(
    r"\b(?:den(?:y|ies|ied|ying)|refut(?:e|es|ed|ing))\b"
    rf"(?:(?!\b(?:after|over|following|amid|during)\b)[^.;:]){{0,60}}?\b{_INCIDENT}\b"
    r"|\bbaseless\b|\bfalse\b[^.;:]{0,60}?\ballegations?\b"
    rf"|\bno\s+such\s+(?:breach|incident|{_INCIDENT})\b",
    re.IGNORECASE,
)
_VENDOR_PR_RE = re.compile(
    r"\b(?:launch(?:es|ed|ing)?|unveil(?:s|ed)?|introduc(?:es|ed|ing)|partner(?:s|ed|ship)?|collaborat(?:es|ed|ion)"
    r"|teams?\s+up|award(?:s|ed)?|recogni[sz]ed|command\s+cent(?:er|re)|donat(?:es|ed|ion)|foundation\s+commits"
    r"|(?:study|survey)\s+finds|finds\b.{0,60}?\b(?:study|survey))\b",
    re.IGNORECASE,
)
_VICTIM_RE = re.compile(r"\b(?:hit|hits|suffer(?:s|ed)?|victim|affected|ransom\s+demand)\b", re.IGNORECASE)
# "denies data leak after cyber attack" denies a consequence, not the attack named after the connective.
_CONFIRMED_RE = re.compile(rf"\b(?:after|following|amid|during)\b[^.;:]{{0,60}}?\b{_INCIDENT}\b", re.IGNORECASE)
_VERIFICATION_TAIL_RE = re.compile(r"the response from the company is (?:awaited|attached).*$", re.IGNORECASE)
EXCHANGE_TICKERS = {"BSE", "NSE"}  # headlines like "informs BSE of cyber incident" are about another company


def _pdf_name_words(url: str | None) -> str:
    name = unquote(urlparse(url or "").path.rsplit("/", 1)[-1])
    if not name.lower().endswith(".pdf"):
        return ""
    name = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name[:-4])
    return re.sub(r"[_.\-\s]+", " ", name).strip()


def _incident_text(item: NewsItem) -> str:
    return f"{item.title}. {_pdf_name_words(item.url)}"


def is_security_incident(item: NewsItem) -> bool:
    """True when a filing or headline reports a cyber/data incident (title or attached PDF file name)."""
    text = _incident_text(item)
    if not _INCIDENT_RE.search(text) or (_DENIAL_RE.search(text) and not _CONFIRMED_RE.search(text)):
        return False
    return not (_VENDOR_PR_RE.search(text) and not _VICTIM_RE.search(text))


def incident_label(item: NewsItem) -> str:
    """Readable description; generic filing titles fall back to the term found in the attachment name."""
    if _INCIDENT_RE.search(item.title):
        return " ".join(item.title.split())
    hit = _INCIDENT_RE.search(_incident_text(item))
    return f"Exchange filing mentioning '{hit.group(0).lower()}'" if hit else " ".join(item.title.split())


def incident_lookback(settings: dict) -> int | None:
    """Days of filings/headlines to check for incidents; None when the warnings are off or not configured."""
    cfg = settings.get("incidents") or {}
    return int(cfg.get("lookback_days", 30)) if cfg.get("enabled", False) else None


def incident_flag(memo: InvestmentMemo) -> str:
    """Short "cyber incident reported <date>" tag from the memo facts, for buy lists ('' when none)."""
    facts = memo.facts.get("macro_news")
    day = facts.metrics.get("security_incident_date") if facts else None
    return f"cyber incident reported {day}" if day else ""


def incident_note(memo: InvestmentMemo) -> str:
    """One-line notice with the incident summary, for reports ('' when none)."""
    if not incident_flag(memo):
        return ""
    summary = str(memo.facts["macro_news"].metrics.get("security_incident_summary") or "see exchange filings")
    return f"Cyber incident reported {memo.facts['macro_news'].metrics['security_incident_date']}: {summary.rstrip('. ')}"


def named_incident(found: list[NewsItem]) -> NewsItem:
    """Prefer an item whose title names the incident over a generic "Regulation 30" filing title."""
    return next((i for i in found if _INCIDENT_RE.search(i.title)), found[0])


def security_incidents(
    announcements: list[NewsItem] | None,
    news: list[NewsItem] | None,
    *,
    symbol: str,
    now: datetime,
    lookback_days: int = 30,
) -> list[NewsItem]:
    """Dated incident filings and headlines inside the lookback, oldest first, filings ahead of same-day news.

    Run on raw announcements: ``dedupe_announcements`` ignores URLs and can drop the one PDF that names the incident.
    """
    first_day = now.date() - timedelta(days=lookback_days)
    items = list(announcements or [])
    if symbol.upper() not in EXCHANGE_TICKERS:
        items += list(news or [])
    seen: set[tuple] = set()
    out: list[NewsItem] = []
    for item in items:
        if not item.published or not first_day <= item.published.date() <= now.date():
            continue
        if not is_security_incident(item):
            continue
        if "news verification" in item.title.lower():
            ident = _VERIFICATION_TAIL_RE.sub("", item.title)
        else:
            ident = _pdf_name_words(item.url) or item.title
        key = (item.published.date(), ident.lower())
        if key not in seen:
            seen.add(key)
            out.append(item)
    return sorted(out, key=lambda i: (i.published.date(), i.kind != "announcement"))


def _regime(bench: pd.DataFrame | None) -> tuple[str, float]:
    if bench is None or len(bench) < 220:
        return "unknown", 7.5
    c = bench["Close"]
    s200 = c.rolling(200).mean()
    above = c.iloc[-1] > s200.iloc[-1]
    rising = s200.iloc[-1] > s200.iloc[-22]
    if above and rising:
        return "bull (Nifty 500 above rising 200-DMA)", 15.0
    if above:
        return "neutral (Nifty 500 above flattening 200-DMA)", 9.0
    if rising:
        return "correction (Nifty 500 below rising 200-DMA)", 6.0
    return "bear (Nifty 500 below falling 200-DMA)", 3.0


def analyze(
    inst: Instrument,
    bench: pd.DataFrame | None,
    sector: pd.DataFrame | None,
    macro: dict | None,
    proxies: dict[str, pd.DataFrame | None],
    announcements: list[NewsItem] | None,
    news: list[NewsItem] | None,
    now: datetime | None = None,
    fii_dii: dict | None = None,
    large_deals: list[dict] | None = None,
    corp_actions: list[dict] | None = None,
    incident_lookback_days: int | None = None,  # None = incident warnings off (kernel, Explorer, backtests)
) -> Facts:
    now = now or datetime.now()
    gaps: list[str] = []
    m: dict = {"industry": inst.industry}
    macro = macro or {}
    b: dict[str, float] = {}

    # ---- sector momentum ----
    if sector is not None and bench is not None and not sector.empty and not bench.empty:
        sc = sector["Close"]
        bc = bench["Close"].reindex(sc.index).ffill()
        for label, d in (("3m", 63), ("6m", 126), ("12m", 252)):
            s_r, b_r = pct_return(sc, d), pct_return(bc, d)
            m[f"sector_rel_{label}_pp"] = num(s_r - b_r, 1) if None not in (s_r, b_r) else None
        rel6 = m.get("sector_rel_6m_pp")
        b["sector_momentum"] = float(np.clip((rel6 + 15) / 30 * 35, 0, 35)) if rel6 is not None else 17.5
    else:
        gaps.append("no sector index for this industry; sector momentum neutral")
        b["sector_momentum"] = 17.5

    regime, b["market_regime"] = _regime(bench)
    m["market_regime"] = regime

    # ---- macro fit ----
    sens = dict(SECTOR_SENSITIVITY.get(inst.industry or "", {}))
    if inst.symbol in UPSTREAM_OIL:
        sens["crude_up"] = 1
    elif inst.symbol in DOWNSTREAM_OMC:
        sens["crude_up"] = -1
    fit = 10.0
    notes = []
    bps = macro.get("rbi_change_bps")
    m.update({k: macro.get(k) for k in ("cpi_inflation_pct", "cpi_period", "iip_growth_pct", "iip_period",
                                         "rbi_repo_rate_pct", "rbi_stance", "rbi_last_mpc_date")})
    m["rbi_last_change_bps"] = bps
    if bps and sens.get("rates"):
        direction = 1 if bps > 0 else -1
        fit += 4 * sens["rates"] * direction
        notes.append(f"RBI {'hike' if bps > 0 else 'cut'} of {abs(bps)} bps is a "
                     f"{'headwind' if sens['rates'] * direction < 0 else 'tailwind'} for {inst.industry}")
    for key, ticker_key, thr, unit in (("inr_weak", "usdinr", 2.0, "USD/INR"), ("crude_up", "brent", 10.0, "Brent")):
        df = proxies.get(ticker_key)
        chg = pct_return(df["Close"], 63) if df is not None and not df.empty else None
        m[f"{ticker_key}_3m_change_pct"] = num(chg, 1)
        if chg is not None and sens.get(key) and abs(chg) >= thr:
            sign = 1 if chg > 0 else -1
            fit += 3 * sens[key] * sign
            notes.append(f"{unit} {chg:+.1f}% over 3m: {'tailwind' if sens[key] * sign > 0 else 'headwind'}")
    vix = proxies.get("india_vix")
    m["india_vix"] = num(vix["Close"].iloc[-1], 1) if vix is not None and not vix.empty else None
    iip = macro.get("iip_growth_pct")
    if iip is not None and inst.industry in CYCLICAL:
        fit += 2 if iip > 5 else -2 if iip < 0 else 0
        notes.append(f"IIP growth {iip}% ({macro.get('iip_period')}) for a cyclical sector")
    b["macro_fit"] = float(np.clip(fit, 0, 20))
    if not macro.get("cpi_inflation_pct"):
        gaps.append("MoSPI CPI/IIP unavailable")

    # ---- events & news ----
    cutoff = now - timedelta(days=90)
    events = []
    adverse = []
    deduped_anns = dedupe_announcements(announcements or [])
    for a in deduped_anns:
        if a.published and a.published < cutoff:
            continue
        impact, is_adverse = classify_event(a.title)
        a.impact = impact
        if impact:
            events.append(a)
        if is_adverse:
            adverse.append(a.title[:160])
    ev_sum = sum(e.impact or 0 for e in events)
    news_sum = sum(n.impact or 0 for n in (news or []) if n.impact is not None)
    b["events_news"] = float(np.clip(15 + 3 * ev_sum + 1.5 * news_sum, 0, 30))
    m["material_events_90d"] = len(events)
    m["event_impact_sum"] = ev_sum
    m["news_impact_sum"] = news_sum
    m["adverse_events"] = adverse
    m["announcements_missing"] = announcements is None
    m["headline_count"] = len(news or [])
    if not announcements:
        gaps.append("no exchange announcements retrieved")
    if not news:
        gaps.append("no news headlines retrieved")

    sig = [f"market regime: {regime}"]
    if m.get("sector_rel_6m_pp") is not None:
        sig.append(f"sector index vs Nifty 500: 3m {m.get('sector_rel_3m_pp')} pp, 6m {m['sector_rel_6m_pp']} pp, "
                   f"12m {m.get('sector_rel_12m_pp')} pp")
    sig.append(f"RBI repo {m.get('rbi_repo_rate_pct')}% ({m.get('rbi_stance')}), CPI {m.get('cpi_inflation_pct')}% "
               f"({m.get('cpi_period')}), IIP {iip}% ({m.get('iip_period')})")
    sig += notes
    if fii_dii:
        m["fii_net_cr"] = num(fii_dii.get("fii_net_cr"), 1)
        m["dii_net_cr"] = num(fii_dii.get("dii_net_cr"), 1)
        m["fii_5d_net_cr"] = num(fii_dii.get("fii_5d_net_cr"), 1)
        m["dii_5d_net_cr"] = num(fii_dii.get("dii_5d_net_cr"), 1)
        sig.append(
            f"NSE cash flows ({fii_dii.get('date')}): FII net Rs {m['fii_net_cr']} Cr, DII net Rs {m['dii_net_cr']} Cr"
            + (f" (5d FII {m['fii_5d_net_cr']} Cr, DII {m['dii_5d_net_cr']} Cr)" if m["fii_5d_net_cr"] is not None else "")
        )
    if large_deals:
        m["bulk_block_deals_90d"] = len(large_deals)
        buys = sum(1 for d in large_deals if d.get("side") == "BUY")
        sells = sum(1 for d in large_deals if d.get("side") == "SELL")
        m["large_deals_summary"] = f"{len(large_deals)} deals ({buys} buy / {sells} sell)"
        sig.append(f"recent NSE bulk/block deals (90d): {m['large_deals_summary']}")
    if corp_actions:
        m["upcoming_corp_actions"] = [f"{a['ex_date']}: {a['subject']}" for a in corp_actions[:5]]
        sig.append("corporate actions: " + "; ".join(m["upcoming_corp_actions"][:3]))
    sig += [
        f"event: {textwrap.shorten(' '.join(e.title.split()), width=140, placeholder='…')} (impact {e.impact:+d})"
        for e in events[:6]
    ]
    red = [f"adverse event: {a}" for a in adverse]
    if incident_lookback_days is not None:
        found = security_incidents(
            announcements, news, symbol=inst.symbol, now=now, lookback_days=incident_lookback_days
        )
        if found:
            first = found[0]
            named = named_incident(found)
            m["security_incident_date"] = first.published.date().isoformat()
            m["security_incident_summary"] = textwrap.shorten(incident_label(named), width=140, placeholder="…")
            m["security_incident_count"] = len(found)
            red.insert(0, f"cyber incident reported {m['security_incident_date']}: {m['security_incident_summary']}")
    return Facts(dimension="macro_news", score=round(sum(b.values()), 1), score_breakdown=b, metrics=m,
                 signals=sig, red_flags=red, data_gaps=gaps)
