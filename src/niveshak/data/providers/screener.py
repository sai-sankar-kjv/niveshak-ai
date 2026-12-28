# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Screener.in provider (personal use, throttled, cached). Parsing is pure and fixture-tested."""

from __future__ import annotations

import re

import pandas as pd
from bs4 import BeautifulSoup

from niveshak.data.http import HttpClient

BASE = "https://www.screener.in"

SECTIONS = {
    "quarters": "quarters",
    "profit-loss": "profit_loss",
    "balance-sheet": "balance_sheet",
    "cash-flow": "cash_flow",
    "ratios": "ratios",
}

TOP_RATIO_KEYS = {
    "Market Cap": "market_cap_cr",
    "Current Price": "price",
    "Stock P/E": "pe",
    "Book Value": "book_value",
    "Dividend Yield": "dividend_yield",
    "ROCE": "roce",
    "ROE": "roe",
    "Face Value": "face_value",
    "Pledged percentage": "pledged_pct",
}


class ScreenerParseError(ValueError):
    pass


def _num(text: str | None) -> float | None:
    if text is None:
        return None
    t = text.replace(",", "").replace("₹", "").replace("%", "").replace("Cr.", "").strip()
    if t in {"", "-", "--"}:
        return None
    m = re.search(r"-?\d+(\.\d+)?", t)
    return float(m.group()) if m else None


def _clean_label(label: str) -> str:
    label = re.sub(r"\s+\+$", "", label.strip())
    return re.sub(r"\s+", " ", label)


def _clean_header(text: str) -> str:
    """Normalise Screener column headers (e.g. 'Sep 2026\\n  (S)' -> 'Sep 2026') so schedules align."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s*\([SC]\)\s*$", "", cleaned).strip()


def _table(table) -> pd.DataFrame:
    headers = [_clean_header(th.get_text(" ", strip=True)) for th in table.select("thead th")][1:]
    data = {}
    for tr in table.select("tbody tr"):
        cells = tr.find_all("td")
        if not cells:
            continue
        label = _clean_label(cells[0].get_text(" ", strip=True))
        if label.lower().startswith("raw pdf"):
            continue
        if label.startswith("CFO/EBITDA"):
            label = "CFO/EBITDA"
        data[label] = [_num(td.get_text(strip=True)) for td in cells[1:]][: len(headers)]
    df = pd.DataFrame.from_dict(data, orient="index", columns=headers) if data else pd.DataFrame()
    return df


def _ranges(soup) -> dict[str, dict[str, float | None]]:
    """'Compounded Sales Growth' etc. -> {'10 Years': x, '5 Years': y, '3 Years': z, 'TTM'/'Last Year': w}."""
    out: dict[str, dict[str, float | None]] = {}
    for t in soup.select("section#profit-loss table.ranges-table"):
        title = t.select_one("th").get_text(strip=True)
        vals = {}
        for tr in t.select("tr")[1:]:
            tds = tr.find_all("td")
            if len(tds) == 2:
                vals[tds[0].get_text(strip=True).rstrip(":")] = _num(tds[1].get_text(strip=True))
        out[title] = vals
    return out


def parse_company(html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    h1 = soup.select_one("h1")
    if not h1 or not soup.select_one("#top-ratios"):
        raise ScreenerParseError("company header / top ratios not found (layout change or not a company page)")

    top: dict[str, float | None] = {}
    for li in soup.select("#top-ratios li"):
        name = li.select_one(".name")
        value = li.select_one(".value")
        if not name or not value:
            continue
        n = name.get_text(" ", strip=True)
        if n == "High / Low":
            nums = [_num(x) for x in value.get_text(" ", strip=True).split("/")]
            top["high_52w"], top["low_52w"] = (nums + [None, None])[:2]
        elif n in TOP_RATIO_KEYS:
            top[TOP_RATIO_KEYS[n]] = _num(value.get_text(" ", strip=True))

    tables: dict[str, pd.DataFrame] = {}
    for sec_id, key in SECTIONS.items():
        sec = soup.select_one(f"section#{sec_id}")
        tbl = sec.select_one("table.data-table") if sec else None
        if tbl is not None:
            tables[key] = _table(tbl)

    sh = soup.select("section#shareholding table.data-table")
    if sh:
        tables["shareholding_quarterly"] = _table(sh[0])
        if len(sh) > 1:
            tables["shareholding_yearly"] = _table(sh[1])

    missing_core = [k for k in ("quarters", "profit_loss", "balance_sheet") if k not in tables or tables[k].empty]
    if missing_core:
        raise ScreenerParseError(f"core financial table(s) missing: {', '.join(missing_core)}")

    company_node = soup.select_one("[data-company-id]")
    sector_links = [a.get_text(strip=True) for a in soup.select("section#peers a[href*='/market/']")]
    return {
        "name": h1.get_text(strip=True),
        "company_id": company_node["data-company-id"] if company_node else None,
        "top_ratios": top,
        "tables": tables,
        "ranges": _ranges(soup),
        "pros": [li.get_text(" ", strip=True) for li in soup.select("section#analysis .pros li")],
        "cons": [li.get_text(" ", strip=True) for li in soup.select("section#analysis .cons li")],
        "sector": sector_links[0] if sector_links else None,
        "sub_industry": sector_links[-1] if sector_links else None,
    }


def parse_pledge_from_company(fund: dict | None) -> dict | None:
    """Fallback promoter pledge from Screener top ratios or analysis cons (never fabricates 0%)."""
    if not fund:
        return None
    top = (fund.get("top_ratios") or {}).get("pledged_pct")
    if top is not None:
        return {"as_of": None, "promoter_pledged_pct": float(top), "source_note": "Screener top ratios"}
    for c in fund.get("cons") or []:
        m = re.search(r"promoters\s+have\s+pledged\s+([\d.]+)%\s+of\s+their\s+holding", c, re.I)
        if m:
            return {"as_of": None, "promoter_pledged_pct": float(m.group(1)), "source_note": "Screener cons"}
    return None


def parse_pe_chart(payload: dict) -> dict:
    out: dict = {}
    for ds in payload.get("datasets", []):
        vals = [(d, v) for d, v in (ds.get("values") or []) if v is not None]
        if not vals:
            continue
        if ds.get("metric") == "Price to Earning":
            s = pd.Series({pd.Timestamp(d): float(v) for d, v in vals}, dtype=float)
            out["pe_series"] = s.sort_index()
        elif ds.get("metric") == "Median PE":
            out["median_pe"] = float(vals[-1][1])
        elif ds.get("metric") == "EPS":
            out["eps_ttm_series"] = pd.Series({pd.Timestamp(d): float(v) for d, v in vals}, dtype=float).sort_index()
    return out


def parse_peers(html: str) -> dict:
    """Screener's server-rendered peer table. Keeps numbers (with period and filing link) and drops Screener's
    AI-written peer descriptions, which are not primary evidence."""
    soup = BeautifulSoup(html, "lxml")
    t = soup.select_one("section#peers table")
    if t is None:
        return {}
    ths = t.select("thead th") or t.select("tr th")
    group = ths[0].get_text(" ", strip=True) if ths else ""
    cols = []
    for th in ths[1:]:
        th = BeautifulSoup(str(th), "lxml")  # copy, then strip tooltip and unit to leave the short column name
        unit = th.select_one(".ink-600")
        unit_text = unit.get_text(strip=True) if unit else ""
        for junk in th.select(".tooltip, .ink-600"):
            junk.decompose()
        cols.append({"name": th.get_text(" ", strip=True), "unit": unit_text})
    rows = []
    for tr in t.select("tbody tr"):
        tds = tr.find_all("td")
        if len(tds) < 2:
            continue
        name_div = tds[0].select_one("div") or tds[0]
        link = name_div.select_one("a")
        name = link.get_text(" ", strip=True) if link else next(
            (s.strip() for s in name_div.find_all(string=True, recursive=False) if s.strip()), "")
        if not name:
            continue
        row = {"name": name, "values": {}}
        for col, td in zip(cols, tds[1:], strict=False):
            val = td.select_one("span > span") or td
            text = val.get_text(" ", strip=True)
            if text in ("", "—", "-"):
                continue
            tip = td.select_one(".tooltip .font-weight-500")
            link = td.select_one(".tooltip a[href]")
            period = tip.get_text(" ", strip=True).split("·")[-1].strip() if tip and "·" in tip.get_text() else None
            row["values"][col["name"]] = {"value": _num(text), "raw": text, "unit": col["unit"], "period": period,
                                          "source": link["href"] if link else None}
        rows.append(row)
    return {"group": group, "columns": [c["name"] for c in cols], "rows": rows}


def parse_schedule(payload: dict) -> pd.DataFrame:
    """Screener schedule JSON ({item: {period: "1,234", ...}}) -> numeric DataFrame (items x periods)."""
    rows = {}
    for item, vals in (payload or {}).items():
        if isinstance(vals, dict):
            rows[item] = {k: _num(v) for k, v in vals.items() if k != "isExpandable" and isinstance(v, str)}
    return pd.DataFrame.from_dict(rows, orient="index") if rows else pd.DataFrame()


def fetch(http: HttpClient, symbol: str, consolidated: bool = True) -> dict:
    from niveshak.research.documents import parse_documents

    url = f"{BASE}/company/{symbol}/{'consolidated/' if consolidated else ''}"
    html = http.get(url).text
    data = parse_company(html)
    data["basis"] = "consolidated" if consolidated else "standalone"
    data["peers"] = parse_peers(html)
    data["documents"] = parse_documents(html)
    if data.get("company_id"):
        try:
            payload = http.get_json(
                f"{BASE}/api/company/{data['company_id']}/chart/",
                params={"q": "Price to Earning-Median PE-EPS", "days": 1825, "consolidated": str(consolidated).lower()},
            )
            data["valuation"] = parse_pe_chart(payload)
        except Exception as e:  # noqa: BLE001 - valuation history is an enrichment
            data["valuation"] = {}
            data.setdefault("warnings", []).append(f"P/E history unavailable: {e}")
        try:  # inventories / receivables / cash split, needed for net debt and working-capital checks
            payload = http.get_json(
                f"{BASE}/api/company/{data['company_id']}/schedules/",
                params={"parent": "Other Assets", "section": "balance-sheet", "consolidated": "" if consolidated else None},
                headers={"X-Requested-With": "XMLHttpRequest"},
            )
            data["tables"]["other_assets"] = parse_schedule(payload)
        except Exception as e:  # noqa: BLE001 - forensic enrichment
            data.setdefault("warnings", []).append(f"balance-sheet schedule unavailable: {e}")
    return data
