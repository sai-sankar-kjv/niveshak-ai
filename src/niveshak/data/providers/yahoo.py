# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Yahoo Finance (yfinance) provider: adjusted OHLCV, index series, thin fundamentals fallback."""

from __future__ import annotations

import logging

import pandas as pd
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

NIFTY500 = "^CRSLDX"
NIFTY50 = "^NSEI"

# Nifty 500 industry -> NSE sectoral index on Yahoo (only indices with live daily history).
SECTOR_INDEX = {
    "Financial Services": "NIFTY_FIN_SERVICE.NS",
    "Information Technology": "^CNXIT",
    "Automobile and Auto Components": "^CNXAUTO",
    "Healthcare": "^CNXPHARMA",
    "Fast Moving Consumer Goods": "^CNXFMCG",
    "Metals & Mining": "^CNXMETAL",
    "Realty": "^CNXREALTY",
    "Power": "^CNXENERGY",
    "Oil Gas & Consumable Fuels": "^CNXENERGY",
    "Capital Goods": "^CNXINFRA",
    "Construction": "^CNXINFRA",
    "Construction Materials": "^CNXINFRA",
    "Telecommunication": "^CNXINFRA",
    "Consumer Services": "^CNXCONSUM",
    "Consumer Durables": "^CNXCONSUM",
}

MACRO_PROXIES = {"usdinr": "USDINR=X", "brent": "BZ=F", "india_vix": "^INDIAVIX"}


def history(ticker: str, period: str = "5y", interval: str = "1d") -> pd.DataFrame:
    """Split/dividend-adjusted OHLCV with a tz-naive DatetimeIndex. Empty frame when unavailable."""
    df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True, raise_errors=False)
    if df is None or df.empty:
        return pd.DataFrame()
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df[~df.index.duplicated(keep="last")]


def info(ticker: str) -> dict:
    keys = [
        "longName", "sector", "industry", "marketCap", "trailingPE", "forwardPE", "priceToBook",
        "returnOnEquity", "debtToEquity", "heldPercentInsiders", "trailingEps", "bookValue",
        "dividendYield", "currentPrice", "fiftyTwoWeekHigh", "fiftyTwoWeekLow",
    ]
    raw = yf.Ticker(ticker).info or {}
    return {k: raw.get(k) for k in keys if raw.get(k) is not None}


def fundamentals_fallback(ticker: str) -> dict:
    """Thin fundamentals for when Screener is unavailable. Yahoo India statements are often stale."""
    t = yf.Ticker(ticker)
    out: dict = {"source_note": "yfinance (thin, may be stale)", "top_ratios": {}, "tables": {}}
    inf = info(ticker)
    out["name"] = inf.get("longName")
    out["top_ratios"] = {
        "pe": inf.get("trailingPE"),
        "roe": inf["returnOnEquity"] * 100 if inf.get("returnOnEquity") is not None else None,
        "market_cap_cr": inf["marketCap"] / 1e7 if inf.get("marketCap") else None,
        "book_value": inf.get("bookValue"),
        "price": inf.get("currentPrice"),
        "debt_to_equity": inf["debtToEquity"] / 100 if inf.get("debtToEquity") is not None else None,
    }
    try:
        q = t.quarterly_income_stmt
        if q is not None and not q.empty:
            rows = {"Total Revenue": "Sales", "Net Income": "Net Profit", "Diluted EPS": "EPS in Rs"}
            sub = q.loc[[r for r in rows if r in q.index]].rename(index=rows)
            sub = sub[sorted(sub.columns)]
            sub.columns = [pd.Timestamp(c).strftime("%b %Y") for c in sub.columns]
            scale = {"Sales": 1e7, "Net Profit": 1e7, "EPS in Rs": 1}
            out["tables"]["quarters"] = sub.apply(lambda r: r / scale.get(r.name, 1), axis=1)
    except Exception:  # noqa: BLE001 - optional enrichment
        pass
    if not any(v is not None for v in out["top_ratios"].values()):
        return {}
    return out


def momentum_12_1(tickers: list[str], batch_size: int = 100) -> pd.Series:
    """12-1 month price momentum (%) for many tickers in chunked bulk downloads: return from t-12m to t-1m."""
    uniq = list(dict.fromkeys(t for t in tickers if t))
    if not uniq:
        return pd.Series(dtype=float)
    parts: list[pd.Series] = []
    step = max(1, int(batch_size))
    for i in range(0, len(uniq), step):
        batch = uniq[i : i + step]
        raw = yf.download(batch, period="14mo", auto_adjust=True, progress=False, threads=True)
        if raw is None or raw.empty or "Close" not in raw:
            continue
        df = raw["Close"]
        if isinstance(df, pd.Series):
            df = df.to_frame(batch[0])
        df = df.dropna(how="all")
        if len(df) < 253:
            continue
        # Forward-fill tiny 1–2 day Yahoo gaps only (never backfill newly listed IPOs with < 253 bars).
        df = df.ffill(limit=2)
        s = ((df.iloc[-22] / df.iloc[-253] - 1) * 100).dropna()
        if not s.empty:
            parts.append(s)
    if not parts:
        return pd.Series(dtype=float)
    out = pd.concat(parts)
    return out[~out.index.duplicated(keep="last")]
