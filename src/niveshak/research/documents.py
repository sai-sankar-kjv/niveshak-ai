# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Company documents: concall transcripts and annual reports listed on Screener, text-extracted from PDFs."""

from __future__ import annotations

import io
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from niveshak.data.http import HttpClient
from niveshak.data.providers.nse import REFERER as NSE_HEADERS
from niveshak.data.router import NoData

BSE_HEADERS = {"Referer": "https://www.bseindia.com/"}
MAX_PDF_BYTES = 15 * 1024 * 1024


def pdf_provider_and_headers(url: str) -> tuple[str, dict[str, str]]:
    """Route PDF fetches by host so NSE filing failures never trip the BSE concall circuit breaker."""
    host = (urlparse(url).hostname or "").lower()
    if host.endswith(("nseindia.com", "nseindia.in")):
        return "nse_pdf", NSE_HEADERS
    if host.endswith("bseindia.com"):
        return "bse_pdf", BSE_HEADERS
    return "ir_pdf", {}


def parse_documents(html: str) -> dict:
    """Screener company page -> {"concalls": [{period, transcript, ppt}], "annual_reports": [{title, url}]}."""
    soup = BeautifulSoup(html, "lxml")
    out: dict = {"concalls": [], "annual_reports": []}
    for h in soup.select("section#documents h3"):
        title = h.get_text(strip=True)
        box = h.find_parent("div")
        box = box.find_parent("div") if box is not None else None
        ul = box.select_one("ul") if box is not None else None
        if ul is None:
            continue
        if title.startswith("Concalls"):
            for li in ul.select("li"):
                period = li.select_one("div")
                links = {a.get_text(strip=True).lower(): a.get("href") for a in li.select("a[href]")}
                if period is not None and links.get("transcript"):
                    out["concalls"].append(
                        {
                            "period": period.get_text(strip=True),
                            "transcript": links["transcript"],
                            "ppt": links.get("ppt"),
                        }
                    )
        elif title.startswith("Annual reports"):
            for a in ul.select("a[href]"):
                out["annual_reports"].append({"title": a.get_text(" ", strip=True)[:80], "url": a["href"]})
    return out


def pdf_text(content: bytes, max_chars: int = 300_000) -> str:
    from pypdf import PdfReader

    if content[:4] != b"%PDF":
        raise NoData("not a PDF")
    try:
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
    except Exception as e:  # noqa: BLE001 - malformed PDF is a per-document issue, not a provider outage
        raise NoData(f"PDF parse error: {str(e)[:80]}") from e
    if len(text.strip()) < 500:
        raise NoData("PDF has no extractable text (scanned?)")
    return text[:max_chars]


def fetch_pdf_text(http: HttpClient, url: str) -> str:
    u = (url or "").strip()
    if not u.startswith(("http://", "https://")):
        raise NoData(f"no valid attachment URL ({url!r})")
    _, headers = pdf_provider_and_headers(u)
    try:
        raw = http.get_bytes_limited(u, max_bytes=MAX_PDF_BYTES, headers=headers, timeout=60)
    except ValueError as e:
        raise NoData(str(e)) from e
    return pdf_text(raw)
