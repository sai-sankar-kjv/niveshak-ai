# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Macro provider: MoSPI eSankhyiki API (CPI, IIP) plus RBI policy facts from config/macro.yaml."""

from __future__ import annotations

import re
from datetime import date, datetime

from bs4 import BeautifulSoup

from niveshak.data.http import HttpClient

MOSPI = "https://api.mospi.gov.in"
MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
     "November", "December"], start=1)}


def _latest(rows: list[dict], pick) -> dict | None:
    rows = [r for r in rows if pick(r) and r.get("month") in MONTHS]
    if not rows:
        return None
    return max(rows, key=lambda r: (int(r["year"]), MONTHS[r["month"]]))


def parse_cpi(rows: list[dict]) -> dict:
    r = _latest(rows, lambda r: r.get("sector") == "Combined" and "General" in (r.get("division") or ""))
    if not r:
        return {}
    return {"cpi_inflation_pct": float(r["inflation"]), "cpi_period": f"{r['month'][:3]} {r['year']}"}


def parse_iip(rows: list[dict]) -> dict:
    r = _latest(rows, lambda r: r.get("type") == "General")
    if not r:
        return {}
    return {"iip_growth_pct": float(r["growth_rate"]), "iip_period": f"{r['month'][:3]} {r['year']}"}


def mospi_snapshot(http: HttpClient, today: date | None = None) -> dict:
    """Latest headline CPI inflation and IIP growth (tries this year, then last year)."""
    year = (today or date.today()).year
    out: dict = {}
    for y in (year, year - 1):
        if "cpi_inflation_pct" not in out:
            p = http.get_json(f"{MOSPI}/api/cpi/getCPIData",
                              params={"base_year": "2024", "year": y, "state_code": 1, "Format": "JSON", "limit": 100})
            out.update(parse_cpi(p.get("data") or []))
        if "iip_growth_pct" not in out:
            p = http.get_json(f"{MOSPI}/api/iip/getIipData",
                              params={"base_year": "2022-23", "frequency": "Monthly", "year": y, "Format": "JSON",
                                      "limit": 100})
            out.update(parse_iip(p.get("data") or []))
        if "cpi_inflation_pct" in out and "iip_growth_pct" in out:
            break
    return out


RBI_POLICY_PAGE = "https://www.rbi.org.in/scripts/Annualpolicy.aspx"
_DECISION = re.compile(
    r"MPC (?:voted|decided)[^.]{0,80}?(increase|raise|hike|reduce|cut|lower|keep|hold|retain|leave)[^.]{0,120}?repo rate"
    r"[^.]{0,120}?(?:by (\d+) (?:bps|basis points) )?(?:to|at|unchanged at) ([\d.]+) per ?cent", re.I)
_STANCE = re.compile(r"stance (?:of|to|as) ([a-z ]{3,40}?)(?:\.|,| and)", re.I)


def latest_statement_link(listing_html: str) -> tuple[date, str] | None:
    soup = BeautifulSoup(listing_html, "lxml")
    found = []
    for a in soup.find_all("a", href=True):
        m = re.match(r"Governor.s Statement:\s*(.+)$", a.get_text(" ", strip=True))
        if m:
            try:
                found.append((datetime.strptime(m.group(1).strip(), "%B %d, %Y").date(), a["href"]))
            except ValueError:
                continue
    return max(found) if found else None


def parse_policy_statement(text: str) -> dict:
    m = _DECISION.search(text)
    if not m:
        return {}
    verb, bps, rate = m.group(1).lower(), m.group(2), float(m.group(3))
    sign = 1 if verb in ("increase", "raise", "hike") else -1 if verb in ("reduce", "cut", "lower") else 0
    st = _STANCE.search(text)
    return {"repo_rate_pct": rate, "change_bps": sign * int(bps) if bps else 0,
            "stance": st.group(1).strip().lower() if st else None}


def rbi_policy(http: HttpClient) -> dict:
    """Latest MPC decision parsed from the Governor's Statement on rbi.org.in."""
    link = latest_statement_link(http.get(RBI_POLICY_PAGE).text)
    if not link:
        return {}
    when, href = link
    text = BeautifulSoup(http.get(href).text, "lxml").get_text(" ", strip=True)
    out = parse_policy_statement(text)
    if out:
        out.update(last_mpc_date=when, source=href)
    return out
