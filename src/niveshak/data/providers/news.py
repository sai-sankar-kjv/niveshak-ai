# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""News providers: RSS (Bing, Google, Economic Times) and GDELT. All return list[NewsItem]."""

from __future__ import annotations

import calendar
import re
from datetime import UTC, datetime
from urllib.parse import parse_qs, quote_plus, urlparse

import feedparser

from niveshak.data.http import HttpClient
from niveshak.models import NewsItem

ET_MARKETS_RSS = "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"


def _ts(entry) -> datetime | None:
    st = entry.get("published_parsed") or entry.get("updated_parsed")
    return datetime.fromtimestamp(calendar.timegm(st), UTC).replace(tzinfo=None) if st else None


def _unwrap_bing(url: str | None) -> str | None:
    if url and "bing.com/news/apiclick" in url:
        target = parse_qs(urlparse(url).query).get("url")
        return target[0] if target else url
    return url


def parse_rss(text: str, source_label: str) -> list[NewsItem]:
    feed = feedparser.parse(text)
    items = []
    for e in feed.entries:
        title = (e.get("title") or "").strip()
        if not title:
            continue
        items.append(
            NewsItem(
                title=title,
                url=_unwrap_bing(e.get("link")),
                published=_ts(e),
                source=e.get("news_source") or e.get("source", {}).get("title") or source_label,
            )
        )
    return items


def _norm(title: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", title.lower())[:80]


def dedupe(items: list[NewsItem]) -> list[NewsItem]:
    seen, out = set(), []
    for i in items:
        k = _norm(i.title)
        if k not in seen:
            seen.add(k)
            out.append(i)
    return out


_GENERIC_PREFIXES = {
    "central bank", "state bank", "new india", "general insurance", "life insurance", "gujarat state", "south indian",
    "indian energy", "indian metals", "indian renewable", "share india",
}


def names_company(title: str, name: str | None, symbol: str) -> bool:
    """Stricter than the default ``DataService.news`` relevance: no generic prefixes such as "bank of" or "state bank"."""
    short = re.sub(r"\s+(?:ltd|limited)\.?$", "", (name or symbol).strip(), flags=re.I).strip().lower()
    short = short.removeprefix("the ")
    words = short.split()
    keys = {symbol.lower(), short}
    if len(words) >= 2 and words[1] not in {"of", "and", "&", "the"}:
        prefix = " ".join(words[:2])
        if prefix not in _GENERIC_PREFIXES:
            keys.add(prefix)
        elif len(words) > 2 and words[2] != "of":
            keys.add(" ".join(words[:3]))
    text = title.lower().replace("\u2019", "'")
    return any(re.search(rf"(?<!\w){re.escape(k)}(?!\w)", text) for k in keys if k)


def bing(http: HttpClient, query: str) -> list[NewsItem]:
    return parse_rss(http.get(f"https://www.bing.com/news/search?q={quote_plus(query)}&format=rss").text, "Bing News")


def google(http: HttpClient, query: str) -> list[NewsItem]:
    url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    return parse_rss(http.get(url).text, "Google News")


def gdelt(http: HttpClient, query: str) -> list[NewsItem]:
    url = (
        "https://api.gdeltproject.org/api/v2/doc/doc?mode=artlist&format=json&maxrecords=25&timespan=30d"
        f"&query={quote_plus(query + ' sourcecountry:IN')}"
    )
    payload = http.get_json(url)
    items = []
    for a in payload.get("articles", []):
        try:
            ts = datetime.strptime(a.get("seendate", ""), "%Y%m%dT%H%M%SZ")
        except ValueError:
            ts = None
        items.append(NewsItem(title=a.get("title", ""), url=a.get("url"), published=ts, source=a.get("domain")))
    return items


def et_markets(http: HttpClient, keywords: list[str] | None = None) -> list[NewsItem]:
    """Economic Times markets feed (personal use). Optionally keep only items mentioning a keyword."""
    items = parse_rss(http.get(ET_MARKETS_RSS).text, "Economic Times")
    if keywords:
        kws = [k.lower() for k in keywords if k]
        items = [i for i in items if any(k in i.title.lower() for k in kws)]
    return items
