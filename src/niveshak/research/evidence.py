# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Evidence store: every fact, statement row, filing, transcript passage, valuation output and peer datum gets a
stable ID that agents must cite (FinRobot-style evidence IDs + Dexter-style source URLs).

ID scheme:
  F.<dimension>.<metric>        deterministic fact-sheet metric      e.g. F.fundamental.roe_pct
  T.<table>.<row>               statement row (latest periods)        e.g. T.cash_flow.Cash_from_Operating_Activity
  A.<yyyymmdd>.<n>              exchange announcement
  N.<n>                         news headline
  D.<period>.<n>                concall transcript passage            e.g. D.Nov2026.12
  V.<operator>                  deterministic valuation output        e.g. V.reverse_dcf
  P.<symbol>                    peer comparison row
  M.<key>                       what changed since the last memo
  L.<id>                        point-in-time post-mortem lesson from a closed paper trade
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

import pandas as pd

from niveshak.models import Facts, NewsItem

_TOKEN = re.compile(r"[a-z0-9]+")
_KEEP_2 = {"pe", "pb", "ev", "fy", "q1", "q2", "q3", "q4", "ai", "it", "ed", "rs"}
_STOP = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "are",
    "was",
    "were",
    "has",
    "have",
    "its",
    "our",
    "you",
    "what",
    "how",
    "why",
    "did",
    "does",
    "any",
    "about",
    "into",
    "over",
    "than",
    "per",
    "cent",
}


@dataclass
class Evidence:
    id: str
    kind: str  # fact | table | filing | news | transcript | valuation | peer | change
    text: str
    source: str = ""
    as_of: str = ""
    url: str | None = None

    def render(self, limit: int = 600) -> str:
        meta = ", ".join(x for x in (self.source, self.as_of) if x)
        body = self.text if len(self.text) <= limit else self.text[:limit] + " …"
        return f"[{self.id}] {body}" + (f" ({meta})" if meta else "")


@dataclass
class EvidenceStore:
    items: dict[str, Evidence] = field(default_factory=dict)

    def add(self, ev: Evidence) -> None:
        self.items[ev.id] = ev

    def get(self, eid: str) -> Evidence | None:
        return self.items.get(eid)

    def has(self, eid: str) -> bool:
        return eid in self.items

    def ids(self, kind: str | None = None) -> list[str]:
        return [k for k, v in self.items.items() if kind is None or v.kind == kind]

    def texts(self, ids: Iterable[str]) -> list[str]:
        return [self.items[i].text for i in ids if i in self.items]

    def search(self, query: str, kinds: tuple[str, ...] | None = None, k: int = 5) -> list[Evidence]:
        """Word-level TF-IDF retrieval (preserves 2-letter financial acronyms like PE, Q2, FY, ED, IT)."""
        terms = [t for t in _TOKEN.findall(query.lower()) if (len(t) > 2 or t in _KEEP_2) and t not in _STOP]
        if not terms:
            return []
        pool = [e for e in self.items.values() if kinds is None or e.kind in kinds]
        if not pool:
            return []
        tokenized = [(e, Counter(_TOKEN.findall(e.text.lower()))) for e in pool]
        df = {t: sum(1 for _, c in tokenized if c.get(t, 0) > 0) for t in set(terms)}
        n_docs = len(pool)
        scored = []
        for e, counts in tokenized:
            s = sum((counts[t] ** 0.5) * math.log(1 + n_docs / (1 + df[t])) for t in terms if counts.get(t, 0) > 0)
            if s:
                scored.append((s, e))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:k]]


# ---------------- builders ----------------
# Meaning of metrics whose direction is easy to invert; appended to fact text and the research brief.
GLOSSARY = {
    "pe_percentile_5y": "0 = cheapest vs its own 5-year P/E history, 100 = most expensive",
    "momentum_pct_rank": (
        "percentile of 12-1 month momentum against the Nifty 200 reference distribution; 80+ = top quintile (BUY zone)"
    ),
    "in_momentum_universe": "whether the stock is itself a Nifty 200 constituent (False = scored against Nifty 200 as reference)",
    "mansfield_rs": "relative strength vs Nifty 500; >0 outperforming, <0 underperforming",
    "stock_vs_sector_6m_pp": "stock 6m return minus its own sector index 6m return; <0 means lagging its own sector",
    "sma200_slope_pct_month": "200-DMA slope; >0 rising, <0 falling",
    "pct_below_52w_high": "distance below the 52-week high; 0 = at the high",
    "positive_profit_yoy_quarters_of_4": "how many of the last 4 quarters had YoY profit growth",
}


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:,.2f}".rstrip("0").rstrip(".")
    if isinstance(v, (list, tuple)):
        return ", ".join(_fmt(x) for x in v)
    return str(v)


def add_facts(store: EvidenceStore, facts: dict[str, Facts], provenance: dict[str, str] | None = None) -> None:
    provenance = provenance or {}
    src = {
        "fundamental": provenance.get("fundamentals", ""),
        "technical": provenance.get("prices", ""),
        "macro_news": provenance.get("macro", ""),
    }
    for dim, f in facts.items():
        for key, val in f.metrics.items():
            if val is None or isinstance(val, dict) or (isinstance(val, list) and not val):
                continue
            store.add(
                Evidence(
                    f"F.{dim}.{key}",
                    "fact",
                    f"{dim} {key.replace('_', ' ')} = {_fmt(val)}" + (f" ({GLOSSARY[key]})" if key in GLOSSARY else ""),
                    src.get(dim, ""),
                )
            )
        for i, s in enumerate(f.red_flags):
            store.add(Evidence(f"F.{dim}.red_flag_{i}", "fact", f"{dim} red flag: {s}", src.get(dim, "")))


def add_tables(store: EvidenceStore, fund: dict | None, periods: int = 6) -> None:
    for tname, df in ((fund or {}).get("tables") or {}).items():
        if not isinstance(df, pd.DataFrame) or df.empty:
            continue
        cols = list(df.columns)[-periods:]
        for row in df.index:
            vals = [f"{c}: {_fmt(df.loc[row, c])}" for c in cols if pd.notna(df.loc[row, c])]
            if vals:
                rid = re.sub(r"[^A-Za-z0-9]+", "_", str(row)).strip("_")
                store.add(
                    Evidence(
                        f"T.{tname}.{rid}",
                        "table",
                        f"{tname.replace('_', ' ')} / {row} (Rs crore unless %): " + " | ".join(vals),
                        f"Screener {fund.get('basis', '')}".strip(),
                    )
                )


def add_announcements(store: EvidenceStore, items: list[NewsItem] | None, limit: int = 60) -> None:
    counts: dict[str, int] = {}
    for a in (items or [])[:limit]:
        day = a.published.strftime("%Y%m%d") if a.published else "undated"
        counts[day] = counts.get(day, 0) + 1
        store.add(
            Evidence(
                f"A.{day}.{counts[day]}",
                "filing",
                a.title,
                a.source or "NSE filing",
                a.published.date().isoformat() if a.published else "",
                a.url,
            )
        )


def add_news(store: EvidenceStore, items: list[NewsItem] | None, limit: int = 15) -> None:
    for i, n in enumerate((items or [])[:limit], 1):
        store.add(
            Evidence(
                f"N.{i}",
                "news",
                n.title,
                n.source or "news",
                n.published.date().isoformat() if n.published else "",
                n.url,
            )
        )


def chunk(text: str, size: int = 1200, overlap: int = 150) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()
    out, i = [], 0
    while i < len(text):
        j = min(len(text), i + size)
        if j < len(text):  # end on a sentence boundary when possible
            k = text.rfind(". ", i + size // 2, j)
            j = k + 1 if k > 0 else j
        out.append(text[i:j].strip())
        if j >= len(text):
            break
        i = max(j - overlap, i + 1)
    return [c for c in out if len(c) > 80]


def add_transcript(store: EvidenceStore, period: str, text: str, url: str | None = None) -> int:
    tag = re.sub(r"[^A-Za-z0-9]", "", period)
    parts = chunk(text)
    for i, c in enumerate(parts, 1):
        store.add(Evidence(f"D.{tag}.{i}", "transcript", c, f"concall transcript {period}", period, url))
    return len(parts)


def add_document(store: EvidenceStore, base_id: str, text: str, source: str, as_of: str = "", url: str | None = None,
                 max_chunks: int = 40) -> list[str]:
    """Chunk a fetched document (e.g. a filing's PDF) into citable passages ``<base_id>.p<n>``."""
    ids = []
    for i, c in enumerate(chunk(text)[:max_chunks], 1):
        eid = f"{base_id}.p{i}"
        store.add(Evidence(eid, "document", c, source, as_of, url))
        ids.append(eid)
    return ids
