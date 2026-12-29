# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""NSE provider: archive files (bhavcopy, symbol master, Nifty 500) and the JSON filing endpoints
that remain reachable without a browser session (shareholding, pledge, announcements, results)."""

from __future__ import annotations

import io
import math
import re
import zipfile
from datetime import date, datetime, timedelta

import pandas as pd

from niveshak.data.http import HttpClient
from niveshak.models import NewsItem

ARCHIVES = "https://nsearchives.nseindia.com"
API = "https://www.nseindia.com/api"
NIFTY500_CSV = "https://niftyindices.com/IndexConstituent/ind_nifty500list.csv"
NIFTY_TOTAL_MARKET_CSV = "https://niftyindices.com/IndexConstituent/ind_niftytotalmarket_list.csv"
REFERER = {"Referer": "https://www.nseindia.com/companies-listing/corporate-filings-announcements"}
_REIT_INVIT_RE = re.compile(
    r"\b(?:reit|invit|real estate (?:investment )?trust|infrastructure investment trust)\b", re.I
)
_REIT_SERIES = {"RR", "IV", "SM"}


def _num(x) -> float | None:
    if x is None or x is pd.NA or x is pd.NaT:
        return None
    try:
        val = float(str(x).replace(",", "").strip())
        return None if (math.isnan(val) or math.isinf(val)) else val
    except (TypeError, ValueError):
        return None


def _clean_str(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)) or x is pd.NA or x is pd.NaT:
        return ""
    s = str(x).strip()
    return "" if s.lower() == "nan" else s


# ---------- archives ----------
def bhavcopy_url(d: date) -> str:
    return f"{ARCHIVES}/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"


def parse_bhavcopy(zip_bytes: bytes) -> pd.DataFrame:
    """UDiFF cash-market bhavcopy -> equity (EQ/BE/BZ) rows, normalised column names."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        df = pd.read_csv(z.open(z.namelist()[0]))
    df = df[df["SctySrs"].isin(["EQ", "BE", "BZ"])]
    out = pd.DataFrame(
        {
            "symbol": df["TckrSymb"],
            "isin": df["ISIN"],
            "series": df["SctySrs"],
            "open": df["OpnPric"],
            "high": df["HghPric"],
            "low": df["LwPric"],
            "close": df["ClsPric"],
            "prev_close": df["PrvsClsgPric"],
            "volume": df["TtlTradgVol"],
            "turnover": df["TtlTrfVal"],
            "date": pd.to_datetime(df["TradDt"]).dt.date,
        }
    )
    return out.set_index("symbol")


def latest_bhavcopy(http: HttpClient, today: date | None = None, lookback: int = 7) -> pd.DataFrame:
    d = today or date.today()
    last_err: Exception | None = None
    for _ in range(lookback):
        if d.weekday() < 5:
            try:
                return parse_bhavcopy(http.get(bhavcopy_url(d)).content)
            except Exception as e:  # noqa: BLE001 - holiday / not yet published -> try previous day
                last_err = e
        d -= timedelta(days=1)
    raise RuntimeError(f"no bhavcopy found in last {lookback} days: {last_err}")


def equity_list(http: HttpClient) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(http.get(f"{ARCHIVES}/content/equities/EQUITY_L.csv").text))
    df.columns = [c.strip() for c in df.columns]
    listed = (
        pd.to_datetime(df["DATE OF LISTING"].astype(str).str.strip(), format="%d-%b-%Y", errors="coerce").dt.date
        if "DATE OF LISTING" in df.columns
        else None
    )
    out = pd.DataFrame(
        {"symbol": df["SYMBOL"].str.strip(), "name": df["NAME OF COMPANY"].str.strip(), "isin": df["ISIN NUMBER"]}
    )
    if listed is not None:
        out["listing_date"] = listed
    return out


def nifty500(http: HttpClient) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(http.get(NIFTY500_CSV).text))
    return pd.DataFrame(
        {"symbol": df["Symbol"].str.strip(), "name": df["Company Name"], "industry": df["Industry"], "isin": df["ISIN Code"]}
    )


def is_reit_or_invit(name: str, series: str = "") -> bool:
    """Return True for NSE REIT/InvIT listings (Series RR/IV/SM or REIT/InvIT trust name)."""
    if str(series or "").strip().upper() in _REIT_SERIES:
        return True
    return bool(_REIT_INVIT_RE.search(str(name or "")))


def parse_nifty_total_market(csv_text: str, *, exclude_reits: bool = True) -> pd.DataFrame:
    """Parse niftyindices.com Nifty Total Market CSV (751 rows) with full Industry & Series columns."""
    df = pd.read_csv(io.StringIO(csv_text))
    df.columns = [c.strip() for c in df.columns]
    out = pd.DataFrame(
        {
            "symbol": df["Symbol"].astype(str).str.strip().str.upper(),
            "name": df["Company Name"].astype(str).str.strip(),
            "industry": df["Industry"].astype(str).str.strip(),
            "series": df["Series"].astype(str).str.strip().str.upper() if "Series" in df.columns else "EQ",
            "isin": df["ISIN Code"].astype(str).str.strip() if "ISIN Code" in df.columns else "",
        }
    )
    out = out[out["symbol"] != ""].drop_duplicates("symbol", keep="first")
    if exclude_reits:
        mask = [not is_reit_or_invit(n, s) for n, s in zip(out["name"], out["series"], strict=False)]
        out = out[mask]
    return out.reset_index(drop=True)


def nifty_total_market(http: HttpClient, *, exclude_reits: bool = True) -> pd.DataFrame:
    return parse_nifty_total_market(http.get(NIFTY_TOTAL_MARKET_CSV).text, exclude_reits=exclude_reits)


# ---------- JSON filings ----------
def parse_shareholding(rows: list[dict]) -> pd.DataFrame:
    recs = []
    for r in rows:
        try:
            d = datetime.strptime(r["date"], "%d-%b-%Y").date()
        except (KeyError, ValueError):
            continue
        promoter = _num(r.get("pr_and_prgrp"))
        if promoter is None:
            continue
        recs.append({"date": d, "promoter_pct": promoter, "public_pct": _num(r.get("public_val"))})
    if not recs:
        return pd.DataFrame()
    return pd.DataFrame(recs).drop_duplicates("date", keep="first").sort_values("date").set_index("date")


def shareholding(http: HttpClient, symbol: str) -> pd.DataFrame:
    rows = http.get_json(f"{API}/corporate-share-holdings-master", params={"index": "equities", "symbol": symbol},
                         headers=REFERER)
    return parse_shareholding(rows if isinstance(rows, list) else [])


def parse_pledge(payload: dict) -> dict:
    """Latest pledge disclosure. ``promoter_pledged_pct`` = % of promoter holding that is pledged."""
    rows = payload.get("data") or []
    best = None
    for r in rows:
        try:
            d = datetime.strptime(r["shp"], "%d-%b-%Y").date()
        except (KeyError, ValueError):
            continue
        if best is None or d > best[0]:
            best = (d, r)
    if best is None:
        return {}
    d, r = best
    return {
        "as_of": d,
        "promoter_pledged_pct": _num(r.get("percPromoterShares")),
        "pledged_pct_of_total": _num(r.get("percTotShares")),
        "promoter_holding_pct": _num(r.get("percPromoterHolding")),
    }


def pledge(http: HttpClient, symbol: str) -> dict:
    payload = http.get_json(f"{API}/corporate-pledgedata", params={"index": "equities", "symbol": symbol},
                            headers=REFERER)
    out = parse_pledge(payload if isinstance(payload, dict) else {})
    if not out and isinstance(payload, dict) and payload.get("data") == []:
        # No pledge disclosures on record means nothing pledged.
        return {"as_of": None, "promoter_pledged_pct": 0.0, "pledged_pct_of_total": 0.0, "no_disclosures": True}
    return out


def _clean_url(raw: str | None) -> str | None:
    u = (raw or "").strip()
    return u if u.startswith(("http://", "https://")) else None


def parse_announcements(rows: list[dict], days: int = 120, today: date | None = None) -> list[NewsItem]:
    cutoff = datetime.combine((today or date.today()) - timedelta(days=days), datetime.min.time())
    items: list[NewsItem] = []
    for r in rows:
        try:
            ts = datetime.strptime(r["an_dt"], "%d-%b-%Y %H:%M:%S")
        except (KeyError, ValueError):
            continue
        if ts < cutoff:
            continue
        text = (r.get("attchmntText") or "").strip()
        desc = (r.get("desc") or "").strip()
        title = f"{desc}: {text}" if text else desc
        items.append(
            NewsItem(title=title[:400], url=_clean_url(r.get("attchmntFile")), published=ts, source="NSE filing",
                     kind="announcement")
        )
    items.sort(key=lambda i: i.published or datetime.min, reverse=True)
    return items


def announcements(http: HttpClient, symbol: str, days: int = 120) -> list[NewsItem]:
    to_d = date.today()
    from_d = to_d - timedelta(days=days)
    rows = http.get_json(
        f"{API}/corporate-announcements",
        params={"index": "equities", "symbol": symbol, "from_date": f"{from_d:%d-%m-%Y}", "to_date": f"{to_d:%d-%m-%Y}"},
        headers=REFERER,
    )
    return parse_announcements(rows if isinstance(rows, list) else [], days=days)


def latest_result(http: HttpClient, symbol: str) -> dict:
    """Most recent quarterly result filing (used to detect when cached fundamentals are outdated)."""
    rows = http.get_json(
        f"{API}/corporates-financial-results",
        params={"index": "equities", "symbol": symbol, "period": "Quarterly"},
        headers=REFERER,
    )
    best = None
    for r in rows if isinstance(rows, list) else []:
        try:
            to_d = datetime.strptime(r["toDate"], "%d-%b-%Y").date()
        except (KeyError, ValueError):
            continue
        if best is None or to_d > best["period_end"]:
            best = {"period_end": to_d, "filed": r.get("filingDate"), "consolidated": r.get("consolidated")}
    return best or {}


# ---------- market microstructure: surveillance, bands, delivery %, FII/DII, bulk/block, IPO lock-ins ----------
_ASM_STAGE_RANK = {
    "STAGE I": 1, "I": 1, "STAGE 1": 1, "1": 1,
    "STAGE II": 2, "II": 2, "STAGE 2": 2, "2": 2,
    "STAGE III": 3, "III": 3, "STAGE 3": 3, "3": 3,
    "STAGE IV": 4, "IV": 4, "STAGE 4": 4, "4": 4,
}
_STAGE1_RE = re.compile(r"^(?:STAGE\s*)?(?:I|1)$", re.I)
_STAGE1_FLAG_RE = re.compile(r"^(?:LT|ST)?ASM\s+(?:STAGE\s*)?(?:I|1)$", re.I)


def is_hard_surveillance(info: dict | None) -> bool:
    """Return True for severe NSE surveillance (GSM, ESM, or ASM Stage II/III/IV); False for ASM Stage I alone."""
    if not info:
        return False
    if info.get("gsm") or info.get("esm"):
        return True
    stage = str(info.get("asm_stage") or "").strip()
    if stage and not _STAGE1_RE.fullmatch(stage):
        return True
    flags = info.get("flags") or []
    return any(not _STAGE1_FLAG_RE.fullmatch(str(f).strip()) for f in flags if str(f).strip())


def parse_surveillance(asm_payload: dict | None, gsm_rows: list | None, esm_rows: list | None) -> dict[str, dict]:
    """Combine NSE ASM (long/short term), GSM, and ESM lists into {symbol: {...}}."""
    out: dict[str, dict] = {}

    def entry(sym: str) -> dict:
        s = sym.strip().upper()
        return out.setdefault(s, {"asm_stage": None, "asm_kind": None, "gsm": None, "esm": None, "flags": []})

    for kind in ("longterm", "shortterm"):
        rows = ((asm_payload or {}).get(kind) or {}).get("data") or []
        for r in rows:
            sym = r.get("symbol")
            if not sym:
                continue
            stage = (r.get("asmSurvIndicator") or r.get("survCode") or "ASM").strip()
            e = entry(sym)
            # Prefer higher severity stage (Stage IV > III > II > I) if listed in both longterm & shortterm
            cur_rank = _ASM_STAGE_RANK.get(str(e["asm_stage"] or "").upper(), 0)
            new_rank = _ASM_STAGE_RANK.get(stage.upper(), 9)
            if e["asm_stage"] is None or new_rank > cur_rank:
                e["asm_stage"] = stage
                e["asm_kind"] = kind
            lbl = f"{'LT' if kind == 'longterm' else 'ST'}ASM {stage}"
            if lbl not in e["flags"]:
                e["flags"].append(lbl)
    for r in gsm_rows if isinstance(gsm_rows, list) else []:
        sym = r.get("symbol")
        if not sym:
            continue
        st = (r.get("gsmStage") or r.get("survCode") or "GSM").strip()
        e = entry(sym)
        e["gsm"] = st
        e["flags"].append(f"GSM {st}")
    for r in esm_rows if isinstance(esm_rows, list) else []:
        sym = r.get("symbol")
        if not sym:
            continue
        st = (r.get("esmSurvIndicator") or r.get("survCode") or "ESM").strip()
        e = entry(sym)
        e["esm"] = st
        e["flags"].append(f"ESM {st}")
    return out


def surveillance(http: HttpClient) -> dict[str, dict]:
    """Fetch live NSE ASM, GSM, and ESM surveillance lists (best-effort per list)."""
    asm = gsm = esm = None
    errs = []
    for name, url in (("asm", f"{API}/reportASM"), ("gsm", f"{API}/reportGSM"), ("esm", f"{API}/reportESM")):
        try:
            got = http.get_json(url, headers=REFERER)
            if name == "asm":
                asm = got if isinstance(got, dict) else None
            elif name == "gsm":
                gsm = got if isinstance(got, list) else None
            else:
                esm = got if isinstance(got, list) else None
        except Exception as e:  # noqa: BLE001 - partial surveillance better than none
            errs.append(f"{name}: {e}")
    if asm is None and gsm is None and esm is None:
        raise RuntimeError("all NSE surveillance endpoints failed: " + "; ".join(errs))
    return parse_surveillance(asm, gsm, esm)


def parse_price_bands(csv_text: str) -> dict[str, dict]:
    """NSE sec_list.csv -> {symbol: {band: float|None, band_raw: str, series: str, remarks: str}}."""
    df = pd.read_csv(io.StringIO(csv_text))
    df.columns = [c.strip() for c in df.columns]
    out: dict[str, dict] = {}
    for r in df.to_dict("records"):
        sym = _clean_str(r.get("Symbol")).upper()
        if not sym:
            continue
        raw = _clean_str(r.get("Band"))
        band = _num(raw) if raw and raw.lower() != "no band" else None
        out[sym] = {
            "band": band,
            "band_raw": raw,
            "series": _clean_str(r.get("Series")),
            "remarks": _clean_str(r.get("Remarks")),
        }
    return out


def price_bands(http: HttpClient) -> dict[str, dict]:
    return parse_price_bands(http.get(f"{ARCHIVES}/content/equities/sec_list.csv").text)


def parse_full_bhavcopy(csv_text: str) -> pd.DataFrame:
    """NSE sec_bhavdata_full CSV -> EQ/BE/BZ rows with delivery quantity & delivery %."""
    df = pd.read_csv(io.StringIO(csv_text))
    df.columns = [c.strip() for c in df.columns]
    df["SERIES"] = df["SERIES"].astype(str).str.strip()
    df = df[df["SERIES"].isin(["EQ", "BE", "BZ"])]
    out = pd.DataFrame(
        {
            "symbol": df["SYMBOL"].astype(str).str.strip(),
            "series": df["SERIES"],
            "date": pd.to_datetime(df["DATE1"].astype(str).str.strip(), errors="coerce").dt.date,
            "close": pd.to_numeric(df["CLOSE_PRICE"], errors="coerce"),
            "volume": pd.to_numeric(df["TTL_TRD_QNTY"], errors="coerce"),
            "deliv_qty": pd.to_numeric(df["DELIV_QTY"], errors="coerce"),
            "deliv_pct": pd.to_numeric(df["DELIV_PER"], errors="coerce"),
        }
    )
    return out.drop_duplicates("symbol", keep="first").set_index("symbol")


def latest_full_bhavcopy(http: HttpClient, today: date | None = None, lookback: int = 7) -> pd.DataFrame:
    d = today or date.today()
    last_err: Exception | None = None
    for _ in range(lookback):
        if d.weekday() < 5:
            try:
                url = f"{ARCHIVES}/products/content/sec_bhavdata_full_{d:%d%m%Y}.csv"
                return parse_full_bhavcopy(http.get(url).text)
            except Exception as e:  # noqa: BLE001 - holiday / not yet published
                last_err = e
        d -= timedelta(days=1)
    raise RuntimeError(f"no sec_bhavdata_full found in last {lookback} days: {last_err}")


def parse_fii_dii(rows: list[dict]) -> dict:
    """NSE fiidiiTradeReact JSON -> daily FII/FPI and DII cash-market flows (Rs crore)."""
    out: dict = {}
    for r in rows if isinstance(rows, list) else []:
        cat = str(r.get("category") or "").upper()
        prefix = "fii" if "FII" in cat or "FPI" in cat else "dii" if "DII" in cat else None
        if not prefix:
            continue
        if "date" not in out and r.get("date"):
            try:
                out["date"] = datetime.strptime(str(r["date"]).strip(), "%d-%b-%Y").date()
            except ValueError:
                pass
        out[f"{prefix}_buy_cr"] = _num(r.get("buyValue"))
        out[f"{prefix}_sell_cr"] = _num(r.get("sellValue"))
        out[f"{prefix}_net_cr"] = _num(r.get("netValue"))
    return out


def fii_dii(http: HttpClient) -> dict:
    return parse_fii_dii(http.get_json(f"{API}/fiidiiTradeReact", headers=REFERER))


def _parse_deal_csv(csv_text: str, kind: str) -> list[dict]:
    df = pd.read_csv(io.StringIO(csv_text))
    df.columns = [c.strip() for c in df.columns]
    out = []
    for r in df.to_dict("records"):
        sym = _clean_str(r.get("Symbol")).upper()
        if not sym:
            continue
        d_raw = _clean_str(r.get("Date"))
        try:
            dt = datetime.strptime(d_raw, "%d-%b-%Y").date()
        except ValueError:
            dt = None
        qty = _num(r.get("Quantity Traded"))
        px = _num(r.get("Trade Price / Wght. Avg. Price"))
        out.append({
            "date": dt,
            "symbol": sym,
            "kind": kind,
            "client": _clean_str(r.get("Client Name"))[:120],
            "side": _clean_str(r.get("Buy/Sell")).upper(),
            "qty": int(qty) if qty is not None else 0,
            "price": px,
            "value_cr": round(qty * px / 1e7, 2) if qty and px else None,
        })
    return out


def parse_large_deals(bulk_csv: str | None = None, block_csv: str | None = None, api_payload: dict | None = None) -> list[dict]:
    deals: list[dict] = []
    if bulk_csv:
        deals += _parse_deal_csv(bulk_csv, "bulk")
    if block_csv:
        deals += _parse_deal_csv(block_csv, "block")
    if not deals and isinstance(api_payload, dict):
        for key, kind in (("BULK_DEALS_DATA", "bulk"), ("BLOCK_DEALS_DATA", "block")):
            for r in api_payload.get(key) or []:
                sym = str(r.get("symbol") or "").strip().upper()
                if not sym:
                    continue
                try:
                    dt = datetime.strptime(str(r.get("date") or "").strip(), "%d-%b-%Y").date()
                except ValueError:
                    dt = None
                qty, px = _num(r.get("qty")), _num(r.get("watp"))
                deals.append({
                    "date": dt, "symbol": sym, "kind": kind,
                    "client": str(r.get("clientName") or "").strip()[:120],
                    "side": str(r.get("buySell") or "").strip().upper(),
                    "qty": int(qty) if qty is not None else 0,
                    "price": px,
                    "value_cr": round(qty * px / 1e7, 2) if qty and px else None,
                })
    return deals


def large_deals(http: HttpClient) -> list[dict]:
    bulk_txt = block_txt = None
    try:
        bulk_txt = http.get(f"{ARCHIVES}/content/equities/bulk.csv").text
    except Exception:  # noqa: BLE001 - fallback below
        pass
    try:
        block_txt = http.get(f"{ARCHIVES}/content/equities/block.csv").text
    except Exception:  # noqa: BLE001 - fallback below
        pass
    if bulk_txt or block_txt:
        return parse_large_deals(bulk_txt, block_txt)
    return parse_large_deals(api_payload=http.get_json(f"{API}/snapshot-capital-market-largedeal", headers=REFERER))


def parse_corporate_actions(
    rows: list[dict], today: date | None = None, lookback_days: int = 30, ahead_days: int = 60
) -> list[dict]:
    """Recent and upcoming corporate actions (splits, bonuses, dividends, demergers, rights)."""
    ref = today or date.today()
    lo, hi = ref - timedelta(days=lookback_days), ref + timedelta(days=ahead_days)
    out = []
    for r in rows if isinstance(rows, list) else []:
        try:
            ex = datetime.strptime(str(r.get("exDate") or "").strip(), "%d-%b-%Y").date()
        except ValueError:
            continue
        if lo <= ex <= hi:
            out.append({"ex_date": ex, "subject": str(r.get("subject") or "").strip()[:200]})
    out.sort(key=lambda x: x["ex_date"], reverse=True)
    return out


def corporate_actions(http: HttpClient, symbol: str) -> list[dict]:
    rows = http.get_json(f"{API}/corporates-corporateActions", params={"index": "equities", "symbol": symbol}, headers=REFERER)
    return parse_corporate_actions(rows if isinstance(rows, list) else [])


# SEBI ICDR statutory IPO lock-in milestones (days from listing): anchor 1/2, pre-IPO non-promoter, promoter.
_LOCKIN_MILESTONES = ((30, "anchor 30d"), (90, "anchor 90d"), (180, "pre-IPO 6m"), (548, "promoter 18m"))


def ipo_lockin_status(listing_date: date | None, today: date | None = None, cliff_window_days: int = 21) -> dict:
    """Deterministic SEBI ICDR IPO lock-in status from NSE EQUITY_L listing date."""
    if listing_date is None:
        return {}
    ref = today or date.today()
    age = (ref - listing_date).days
    if age < 0 or age > 600:
        return {"days_since_listing": max(age, 0), "ipo_lockin_cliff": False}
    for days, label in _LOCKIN_MILESTONES:
        rem = days - age
        if rem >= 0:
            return {
                "days_since_listing": age,
                "next_ipo_lockin_label": label,
                "next_ipo_lockin_date": listing_date + timedelta(days=days),
                "next_ipo_lockin_days": rem,
                "ipo_lockin_cliff": rem <= cliff_window_days,
            }
    return {"days_since_listing": age, "ipo_lockin_cliff": False}
