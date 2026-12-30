# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Chronological event-status timeline and data-freshness gate (latest official facts supersede earlier items)."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from niveshak.models import NewsItem
from niveshak.research.evidence import Evidence, EvidenceStore

TimelineStatus = Literal["proposed", "approved", "launched", "completed", "cancelled", "denied", "updated"]

_STATUS_RANK: dict[str, int] = {
    "updated": 0,
    "proposed": 1,
    "approved": 2,
    "launched": 3,
    "completed": 4,
    "cancelled": 5,
    "denied": 5,
}

_NON_PRODUCT_ENTER_RE = re.compile(
    r"\benters?\s+(?:into\s+)?(?:an?\s+)?(?:agreement|settlement|contract|mou|memorandum|jv|joint venture|"
    r"partnership|collaboration|litigation|insolvency|cirp|asm|gsm|esm|surveillance|default|arbitration|"
    r"share\s+purchase|definitive|binding|non-?binding)\b",
    re.I,
)
_BROKER_TARGET_RAISE_RE = re.compile(
    r"\braises?\s+(?:the\s+|its\s+)?(?:target|price target|tp|rating|estimate|forecast|eps|guidance|stake\s+to)\b",
    re.I,
)
_FUTURE_COMMISSION_RE = re.compile(
    r"\b(?:plans?|planned|expected|scheduled|proposed|target(?:s|ing)?|aims?|for|to\s+be|upcoming|likely)\s+"
    r"(?:the\s+)?commissioning\b",
    re.I,
)
# Topic patterns: (topic_key, display_label, regex). Checked in order of specificity.
_TOPIC_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "qip_fundraise",
        "QIP / equity fundraise",
        re.compile(
            r"\b(?:qip|qualified institutional placements?|qualified institutions? placements?|"
            r"fund\s*rais(?:e|ing)|preferential (?:issue|allotment)|rights issue|"
            r"allotment of .*securities.*qualified institution)\b",
            re.I,
        ),
    ),
    (
        "product_launch",
        "Product / category launch",
        re.compile(
            r"\b(?:enters?\s+(?:the\s+)?(?:[a-z0-9\-]+\s+){0,3}(?:market|segment|category|business|biz|space|air conditioners?)|"
            r"launch(?:es|ed|ing)\s+(?:new\s+)?[a-z0-9\- ]{2,40}|"
            r"forays?\s+into|unveils?|introduc(?:es|ed)|commercial rollout|native\s+ac|air conditioner)\b",
            re.I,
        ),
    ),
    (
        "buyback_bonus_split",
        "Buyback / bonus / split",
        re.compile(r"\b(?:buy\s*back|bonus issue|stock split|sub-?division of (?:equity )?shares)\b", re.I),
    ),
    (
        "acquisition_merger",
        "M&A / demerger / stake sale",
        re.compile(
            r"\b(?:acquir(?:e|es|ed|ing)|acquisition|merger|amalgamation|demerger|"
            r"scheme of arrangement|divestment|stake sale|offloads?)\b",
            re.I,
        ),
    ),
    (
        "capex_expansion",
        "Capacity expansion / plant commissioning",
        re.compile(
            r"\b(?:capacity expansion|commission(?:ed|ing)|commercial production|"
            r"greenfield|brownfield|new (?:plant|facility|manufacturing))\b",
            re.I,
        ),
    ),
    (
        "order_win",
        "Order / contract award",
        re.compile(
            r"\b(?:bags?|wins?|award(?:ed)?|secures?)\s+.*?(?:order|contract|loa|letter of award|tender)\b"
            r"|\b(?:order win|letter of (?:award|intent))\b",
            re.I,
        ),
    ),
    (
        "regulatory_litigation",
        "Regulatory / tax / legal action",
        re.compile(
            r"\b(?:show cause notice|gst authorit|sebi (?:order|adjudicat)|"
            r"forensic audit|tax demand|penalty|insolvency|cirp|enforcement directorate|raid)\b",
            re.I,
        ),
    ),
    (
        "leadership_governance",
        "Leadership / auditor change",
        re.compile(
            r"\b(?:resignation|appointment|cessation)\s+of\s+(?:the\s+)?"
            r"(?:statutory auditor|auditor|ceo|cfo|managing director|chief financial officer)\b",
            re.I,
        ),
    ),
]

# Status rules: checked highest-specificity / terminal first.
_STATUS_RULES: list[tuple[TimelineStatus, re.Pattern[str]]] = [
    (
        "denied",
        re.compile(
            r"\b(?:deni(?:es|ed)|refut(?:es|ed)|baseless|speculative|"
            r"clarifies?\s+that.*(?:false|not true|no such|untrue)|no such proposal)\b",
            re.I,
        ),
    ),
    (
        "cancelled",
        re.compile(
            r"\b(?:cancel(?:led|ed|s)|withdrawn|withdraws?|terminated|rescind(?:ed|s)|"
            r"revoked|quashed|set(?:ting)? aside|called off|dropped|abandoned)\b",
            re.I,
        ),
    ),
    (
        "completed",
        re.compile(
            r"\b(?:closure of issue|issue closed|allotment of \d|allotment of securities|"
            r"allots?\s+\d|allotted|raises?\s+(?:rs\.?|₹|inr)?\s*[\d,]+|raised\s+(?:rs\.?|₹|inr)?\s*[\d,]+|"
            r"complet(?:ed|ion)|concluded|consummated|commission(?:ed|ing)|"
            r"commenced commercial production|settled|fully subscribed|closed successfully)\b",
            re.I,
        ),
    ),
    (
        "launched",
        re.compile(
            r"\b(?:enters?\s+(?:the\s+)?|forays?\s+into|launch(?:es|ed)|unveil(?:s|ed)|"
            r"introduc(?:es|ed)|sets? floor price|opens? (?:the )?issue|commercial rollout)\b",
            re.I,
        ),
    ),
    (
        "approved",
        re.compile(
            r"\b(?:approv(?:al|ed|es)|voting results|postal ballot|shareholders? approv|"
            r"board approv|sanction(?:ed)?|clearance|nod for|receives? approval)\b",
            re.I,
        ),
    ),
    (
        "proposed",
        re.compile(
            r"\b(?:propos(?:ed|es|al)|plans?(?:\s+to)?|planned|consider(?:s|ing)?|to consider|"
            r"intimation|exploring|likely to|may raise|in talks|mulling)\b",
            re.I,
        ),
    ),
]

# Status wording cues for stale-claim detection.
_OUTDATED_CUES: dict[str, re.Pattern[str]] = {
    "completed": re.compile(
        r"\b(?:proposed|plans?\s+to|considering|seeking approval|awaiting approval|"
        r"merely approved|only approved|yet to (?:complete|close|allot)|pending completion|to be raised)\b",
        re.I,
    ),
    "launched": re.compile(
        r"\b(?:plans?\s+to (?:enter|launch)|rumour(?:ed)?|considering entering|yet to launch|proposed entry)\b",
        re.I,
    ),
    "cancelled": re.compile(
        r"\b(?:proceeding|on track|expected to close|pending approval|active proposal)\b",
        re.I,
    ),
    "denied": re.compile(
        r"\b(?:confirmed|proceeding|in talks to|plans?\s+to)\b",
        re.I,
    ),
}

_CURRENT_CUES: dict[str, re.Pattern[str]] = {
    "completed": re.compile(r"\b(?:complet(?:ed|ion)|closed|allotted|allotment|raised|raises|commissioned)\b", re.I),
    "launched": re.compile(r"\b(?:launch(?:ed|es)|entered|enters|introduced|unveiled|foray|rolled out)\b", re.I),
    "cancelled": re.compile(r"\b(?:cancel(?:led|ed)|withdrawn|terminated|rescinded|revoked|quashed|dropped)\b", re.I),
    "denied": re.compile(r"\b(?:denied|refuted|false|baseless|no such)\b", re.I),
}


class TimelineItem(BaseModel):
    evidence_id: str
    source: str
    is_official: bool
    published: str = ""  # ISO date or datetime string
    title: str
    status: TimelineStatus


class TimelineMatter(BaseModel):
    matter_id: str
    topic_key: str
    topic_label: str
    current_status: TimelineStatus
    as_of: str = ""
    latest_evidence_id: str
    latest_source: str
    latest_title: str
    is_official_latest: bool
    superseded_ids: list[str] = Field(default_factory=list)
    items: list[TimelineItem] = Field(default_factory=list)


def _is_official_source(source: str, kind: str) -> bool:
    s = (source or "").lower()
    return kind == "filing" or any(tok in s for tok in ("nse", "bse", "filing", "exchange", "sebi", "rbi"))


def classify_topic(title: str) -> tuple[str, str] | None:
    """Identify the corporate-matter topic key and human label for a filing or news title."""
    t = (title or "").strip()
    if not t:
        return None
    for key, label, pat in _TOPIC_RULES:
        if pat.search(t):
            if key == "product_launch":
                if _NON_PRODUCT_ENTER_RE.search(t):
                    continue
                cue = _extract_product_cue(t)
                if cue:
                    return f"product_launch:{cue}", f"Product launch ({cue.replace('_', ' ')})"
            return key, label
    return None


def _extract_product_cue(title: str) -> str:
    low = title.lower()
    if "native ac" in low or "air conditioner" in low or "ac biz" in low or "ac market" in low:
        return "native_ac"
    m = re.search(r"\b(?:launches?|enters?|unveils?|introduces?)\s+(?:the\s+|new\s+)?([a-z0-9][a-z0-9\- ]{2,24})", low)
    if not m:
        return ""
    tokens = [w for w in re.findall(r"[a-z0-9]+", m.group(1)) if w not in {"a", "an", "the", "with", "into", "in", "of"}]
    return "_".join(tokens[:2]) if tokens else ""


def classify_status(title: str) -> TimelineStatus:
    """Determine lifecycle status of a filing or headline (terminal statuses checked first)."""
    t = (title or "").strip()
    # Guard against brokerage target raises ("raises target to Rs 1,500") or future-tense commissioning ("plans commissioning")
    skip_completed = bool(_BROKER_TARGET_RAISE_RE.search(t) or _FUTURE_COMMISSION_RE.search(t))
    for status, pat in _STATUS_RULES:
        if status == "completed" and skip_completed:
            continue
        if pat.search(t):
            return status
    return "updated"


def _parse_sort_ts(raw: str) -> datetime:
    if not raw:
        return datetime.min
    s = raw.strip().replace("Z", "+00:00")
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s[:19] if len(s) >= 19 and "T" in s else s[:10], fmt)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(s)
        return dt.replace(tzinfo=None)
    except ValueError:
        return datetime.min


def _pick_authoritative_item(items: list[TimelineItem]) -> TimelineItem:
    """Choose the authoritative latest item: later official filings supersede earlier items and stale news."""
    if len(items) == 1:
        return items[0]

    ordered = sorted(
        items,
        key=lambda it: (
            _parse_sort_ts(it.published),
            1 if it.is_official else 0,
            _STATUS_RANK.get(it.status, 0),
        ),
    )
    official = [it for it in ordered if it.is_official]
    if not official:
        return ordered[-1]

    latest_official = official[-1]
    latest_off_ts = _parse_sort_ts(latest_official.published)
    latest_any = ordered[-1]
    latest_any_ts = _parse_sort_ts(latest_any.published)

    # Unofficial news never downgrades a terminal or equal/higher official filing status.
    if not latest_any.is_official:
        off_rank = _STATUS_RANK.get(latest_official.status, 0)
        any_rank = _STATUS_RANK.get(latest_any.status, 0)
        if off_rank >= 4 or any_rank <= off_rank or latest_any_ts <= latest_off_ts:
            return latest_official
    return latest_any


def _split_matter_windows(items: list[TimelineItem], max_gap_days: int = 120) -> list[list[TimelineItem]]:
    """Split chronologically separated waves of the same topic (e.g. a new QIP >120d after an old completed QIP)."""
    if len(items) <= 1:
        return [items]
    ordered = sorted(items, key=lambda it: _parse_sort_ts(it.published))
    clusters: list[list[TimelineItem]] = [[ordered[0]]]
    for it in ordered[1:]:
        prev_ts = _parse_sort_ts(clusters[-1][-1].published)
        cur_ts = _parse_sort_ts(it.published)
        if prev_ts != datetime.min and cur_ts != datetime.min and (cur_ts - prev_ts).days > max_gap_days:
            clusters.append([it])
        else:
            clusters[-1].append(it)
    return clusters


def build_timeline_from_store(store: EvidenceStore, *, matter_window_days: int = 120) -> list[TimelineMatter]:
    """Group filing (`A.*`) and news (`N.*`) items in `store` into resolved latest-status matters."""
    buckets: dict[str, tuple[str, list[TimelineItem]]] = {}
    for kind in ("filing", "news"):
        for eid in store.ids(kind):
            ev = store.get(eid)
            if ev is None:
                continue
            topic = classify_topic(ev.text)
            if topic is None:
                continue
            tkey, tlabel = topic
            item = TimelineItem(
                evidence_id=eid,
                source=ev.source or kind,
                is_official=_is_official_source(ev.source, kind),
                published=ev.as_of or "",
                title=ev.text,
                status=classify_status(ev.text),
            )
            if tkey not in buckets:
                buckets[tkey] = (tlabel, [])
            buckets[tkey][1].append(item)

    expanded: list[tuple[str, str, list[TimelineItem]]] = []
    for tkey, (tlabel, items) in buckets.items():
        windows = _split_matter_windows(items, max_gap_days=matter_window_days)
        if len(windows) == 1:
            expanded.append((tkey, tlabel, windows[0]))
        else:
            # Keep newest wave with canonical topic_key so latest wave leads, older waves get dated suffixes.
            for w_idx, w_items in enumerate(reversed(windows)):
                key_use = tkey if w_idx == 0 else f"{tkey}#prior{w_idx}"
                lbl_use = tlabel if w_idx == 0 else f"{tlabel} (earlier)"
                expanded.append((key_use, lbl_use, w_items))

    matters: list[TimelineMatter] = []
    for idx, (tkey, tlabel, items) in enumerate(
        sorted(
            expanded,
            key=lambda kv: max((_parse_sort_ts(it.published) for it in kv[2]), default=datetime.min),
            reverse=True,
        ),
        1,
    ):
        chron = sorted(
            items,
            key=lambda it: (_parse_sort_ts(it.published), 1 if it.is_official else 0, _STATUS_RANK.get(it.status, 0)),
            reverse=True,
        )
        winner = _pick_authoritative_item(items)
        superseded = [it.evidence_id for it in chron if it.evidence_id != winner.evidence_id]
        matters.append(
            TimelineMatter(
                matter_id=f"TL.{idx}",
                topic_key=tkey,
                topic_label=tlabel,
                current_status=winner.status,
                as_of=winner.published[:10] if winner.published else "",
                latest_evidence_id=winner.evidence_id,
                latest_source=winner.source,
                latest_title=winner.title,
                is_official_latest=winner.is_official,
                superseded_ids=superseded,
                items=chron,
            )
        )
    return matters


def build_timeline_from_items(
    announcements: list[NewsItem] | None = None,
    news: list[NewsItem] | None = None,
) -> list[TimelineMatter]:
    """Build a timeline directly from raw `NewsItem` lists (useful for standalone replay/testing)."""
    from niveshak.research import evidence as ev_mod

    tmp = EvidenceStore()
    ev_mod.add_announcements(tmp, announcements)
    ev_mod.add_news(tmp, news)
    return build_timeline_from_store(tmp)


def add_timeline_to_store(store: EvidenceStore) -> list[TimelineMatter]:
    """Compute timeline from existing filings/news in `store` and add citable `TL.<n>` evidence items."""
    matters = build_timeline_from_store(store)
    for m in matters:
        sup_note = f"; supersedes {', '.join(m.superseded_ids[:6])}" if m.superseded_ids else ""
        src_kind = "official filing" if m.is_official_latest else "news"
        text = (
            f"{m.topic_label}: CURRENT STATUS = {m.current_status.upper()} as of {m.as_of or 'undated'} "
            f"(latest {src_kind} [{m.latest_evidence_id}]: {m.latest_title[:220]}{sup_note})"
        )
        store.add(
            Evidence(
                id=m.matter_id,
                kind="timeline",
                text=text,
                source=f"event timeline ({m.latest_source})",
                as_of=m.as_of,
            )
        )
    return matters


def stale_status_contradictions(claims: list[str], matters: list[TimelineMatter] | list[dict[str, Any]] | None) -> list[str]:
    """Return contradictions where a claim asserts a superseded status for a resolved timeline matter."""
    if not claims or not matters:
        return []
    parsed: list[TimelineMatter] = [
        m if isinstance(m, TimelineMatter) else TimelineMatter.model_validate(m)
        for m in matters
    ]
    issues: list[str] = []
    for claim in claims:
        if not claim:
            continue
        claim_l = claim.lower()
        for m in parsed:
            if "#prior" in m.topic_key:
                continue  # earlier >120d wave must never invalidate claims about a newer wave
            outdated_pat = _OUTDATED_CUES.get(m.current_status)
            if outdated_pat is None:
                continue
            # Check if claim references this matter's topic (and for product_launch:<cue>, the same product!)
            base_topic, _, cue = m.topic_key.partition(":")
            topic_match = False
            for tkey, _lbl, pat in _TOPIC_RULES:
                if tkey == base_topic and pat.search(claim):
                    topic_match = True
                    break
            if not topic_match:
                continue
            if base_topic == "product_launch" and cue:
                cue_toks = [t for t in cue.split("_") if len(t) >= 2]
                if cue == "native_ac":
                    cue_toks += ["air conditioner", "air conditioners", "ac "]
                if cue_toks and not any(tok in claim_l for tok in cue_toks):
                    continue
            cur_pat = _CURRENT_CUES.get(m.current_status)
            if outdated_pat.search(claim) and not (cur_pat and cur_pat.search(claim)):
                issues.append(
                    f"outdated status for {m.topic_label}: latest [{m.latest_evidence_id}] ({m.as_of}) "
                    f"shows status={m.current_status.upper()}"
                )
    return issues


DEFAULT_MAX_AGE_DAYS: dict[str, int] = {
    "prices": 5,           # covers Fri -> Mon + 1 NSE holiday
    "announcements": 2,    # fetched within 48h
    "news": 2,             # fetched within 48h
    "fundamentals_lag": 15,  # Screener fundamentals should reflect NSE latest_result within 15d
}


def _parse_iso_date(v: Any) -> date | None:
    if isinstance(v, date) and not isinstance(v, datetime):
        return v
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, str) and v:
        try:
            return date.fromisoformat(v[:10])
        except ValueError:
            return None
    return None


def _parse_iso_dt(v: Any) -> datetime | None:
    if isinstance(v, datetime):
        return v
    if isinstance(v, str) and v:
        try:
            return datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _env_field(env: Any, key: str, default: Any = None) -> Any:
    if isinstance(env, dict):
        return env.get(key, default)
    return getattr(env, key, default)


def check_data_freshness(
    data: dict[str, Any],
    *,
    max_age_days: dict[str, int] | None = None,
    today: date | None = None,
) -> tuple[bool, list[str]]:
    """Verify prices, latest results, and announcements/news are fresh enough to allow a BUY.

    Accepts either `DataEnvelope` values or serialized `Pipeline.run()["freshness"]` dicts.
    """
    today = today or date.today()
    now_utc = (
        datetime.now(UTC)
        if today == date.today()
        else datetime.combine(today, datetime.max.time(), tzinfo=UTC)
    )
    limits = {**DEFAULT_MAX_AGE_DAYS, **(max_age_days or {})}
    stale: list[str] = []

    p_env = data.get("prices")
    if p_env is None or not _env_field(p_env, "ok", False) or _env_field(p_env, "stale", False):
        stale.append("price data missing or marked stale")
    else:
        p_as_of = _parse_iso_date(_env_field(p_env, "as_of"))
        if p_as_of is None and not isinstance(p_env, dict):
            raw_df = getattr(p_env, "data", None)
            if raw_df is not None and hasattr(raw_df, "empty") and not raw_df.empty:
                p_as_of = raw_df.index[-1].date()
        if isinstance(p_as_of, date) and (today - p_as_of).days > int(limits["prices"]):
            stale.append(f"price bar outdated ({p_as_of}, >{limits['prices']}d old)")

    f_env = data.get("fundamentals")
    if f_env is None or not _env_field(f_env, "ok", False) or _env_field(f_env, "stale", False):
        stale.append("fundamentals missing or marked stale")
    else:
        r_env = data.get("latest_result")
        if r_env is not None and _env_field(r_env, "ok", False):
            r_data = r_env if isinstance(r_env, dict) else getattr(r_env, "data", None)
            res_end = _parse_iso_date(r_data.get("period_end") if isinstance(r_data, dict) else None)
            fund_as_of = _parse_iso_date(_env_field(f_env, "as_of"))
            if isinstance(res_end, date) and isinstance(fund_as_of, date) and res_end > fund_as_of:
                stale.append(f"fundamentals outdated (quarter {fund_as_of} < latest NSE result {res_end})")

    for key in ("announcements", "news"):
        env = data.get(key)
        if env is None:
            continue
        if _env_field(env, "stale", False):
            stale.append(f"{key} marked stale")
            continue
        fetched = _parse_iso_dt(_env_field(env, "fetched_at"))
        if isinstance(fetched, datetime):
            f_utc = fetched.replace(tzinfo=UTC) if fetched.tzinfo is None else fetched.astimezone(UTC)
            age_d = (now_utc - f_utc).total_seconds() / 86400.0
            if age_d > float(limits[key]):
                stale.append(f"{key} cache expired ({age_d:.1f}d > {limits[key]}d)")

    return len(stale) == 0, stale
