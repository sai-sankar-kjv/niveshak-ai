# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""DataService: the single entry point agents/analytics use. Wires providers into fallback chains."""

from __future__ import annotations

import io
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

import pandas as pd
from sqlalchemy import Column, Date, Float, Integer, MetaData, String, Table, insert, select

from niveshak.config import get_settings
from niveshak.data.cache import Store
from niveshak.data.http import HttpClient
from niveshak.data.providers import macro, news, nse, screener, yahoo
from niveshak.data.router import CircuitBreaker, NoData, Provider, Router
from niveshak.models import DataEnvelope, Instrument

log = logging.getLogger(__name__)

_ms_meta = MetaData()
fii_dii_history = Table(
    "fii_dii_history",
    _ms_meta,
    Column("as_of", Date, primary_key=True),
    Column("fii_buy_cr", Float),
    Column("fii_sell_cr", Float),
    Column("fii_net_cr", Float),
    Column("dii_buy_cr", Float),
    Column("dii_sell_cr", Float),
    Column("dii_net_cr", Float),
)
large_deals_history = Table(
    "large_deals_history",
    _ms_meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("as_of", Date, index=True),
    Column("symbol", String(32), index=True),
    Column("kind", String(16)),
    Column("client", String(128)),
    Column("side", String(8)),
    Column("qty", Integer),
    Column("price", Float),
    Column("value_cr", Float),
)
surveillance_history = Table(
    "surveillance_history",
    _ms_meta,
    Column("as_of", Date, primary_key=True),
    Column("symbol", String(32), primary_key=True, index=True),
    Column("asm_stage", String(32)),
    Column("asm_kind", String(16)),
    Column("gsm", String(32)),
    Column("esm", String(32)),
    Column("flags", String(256)),
)


def _last_index_date(df: pd.DataFrame) -> date | None:
    return df.index[-1].date() if isinstance(df, pd.DataFrame) and not df.empty else None


def _quarter_end(label: str) -> date | None:
    try:
        return (pd.Timestamp(datetime.strptime(label, "%b %Y")) + pd.offsets.MonthEnd(0)).date()
    except ValueError:
        return None


def validate_prices(df: pd.DataFrame) -> list[str]:
    if len(df) < 5:
        raise ValueError(f"only {len(df)} bars")
    w = []
    if len(df) < 60:
        w.append(
            f"recent IPO / short price history ({len(df)} daily bars < 60); "
            "technical indicators and momentum are unavailable"
        )
    elif len(df) < 250:
        w.append(f"short price history ({len(df)} daily bars); 200-DMA may be unreliable")
    last = _last_index_date(df)
    if last and (date.today() - last).days > 7:
        w.append(f"last price bar is {last}, more than 7 days old")
    return w


def validate_fundamentals(d: dict) -> list[str]:
    t = d.get("tables", {})
    q = t.get("quarters")
    pl = t.get("profit_loss")
    bs = t.get("balance_sheet")
    cf = t.get("cash_flow")
    w = []
    if q is None or q.shape[1] < 8:
        w.append(f"partial fundamentals: {0 if q is None else q.shape[1]} quarters (<8)")
    if pl is None or pl.shape[1] < 5:
        w.append("partial fundamentals: fewer than 5 annual periods")
    if bs is None or bs.empty:
        w.append("partial fundamentals: balance sheet missing")
    is_lender = (
        (q is not None and any(r in q.index for r in ("Gross NPA %", "Financing Profit", "Financing Margin %")))
        or (bs is not None and "Deposits" in bs.index)
    )
    if not is_lender and (cf is None or cf.empty):
        w.append("partial fundamentals: cash flow statement missing")
    return w


def cross_check_fundamentals(fund: dict | None, info: dict | None, last_close: float | None) -> list[str]:
    """Flag material disagreement between Screener (primary) and Yahoo (independent) on headline numbers."""
    if not fund or not info:
        return []
    top = fund.get("top_ratios", {})
    pairs = [
        ("price", top.get("price"), last_close, 0.03, 0),
        ("P/E", top.get("pe"), info.get("trailingPE"), 0.25, 3),
        ("ROE %", top.get("roe"), info["returnOnEquity"] * 100 if info.get("returnOnEquity") is not None else None, 0.25, 3),
    ]
    out = []
    for name, a, b, rel, absolute in pairs:
        if a and b and abs(a - b) > absolute and abs(a - b) / abs(b) > rel:
            out.append(f"cross-check: {name} Screener {a:g} vs Yahoo {b:.4g} ({abs(a - b) / abs(b) * 100:.0f}% apart)")
    return out


def prefilter_by_momentum(
    symbols: list[str],
    cand_mom: pd.Series,
    ref_mom: pd.Series,
    *,
    cutoff_pct: float = 75.0,
    must_include: list[str] | set[str] | None = None,
) -> tuple[list[str], int]:
    """Two-stage scan pre-filter: keep `must_include` (holdings/watchlist) plus symbols scoring >= `cutoff_pct`
    against `ref_mom` (using the same `(ref_mom < m).mean() * 100` rule as live scoring).

    Returns `(finalists, dropped_from_universe)` with `must_include` ordered first, followed by finalists sorted
    descending by 12-1 month momentum.
    """
    norm_uni = list(dict.fromkeys(str(s).strip().upper().removesuffix(".NS").removesuffix(".BO") for s in symbols if s))
    must_list = list(dict.fromkeys(
        str(s).strip().upper().removesuffix(".NS").removesuffix(".BO") for s in (must_include or []) if s
    ))
    must_set = set(must_list)
    if cand_mom is None or len(cand_mom) == 0 or ref_mom is None or len(ref_mom) == 0:
        merged = must_list + [s for s in norm_uni if s not in must_set]
        return merged, 0

    kept_scored: list[tuple[float, str]] = []
    dropped = 0
    for sym in norm_uni:
        if sym in must_set:
            continue
        if sym not in cand_mom.index or pd.isna(cand_mom.loc[sym]):
            dropped += 1
            continue
        val = float(cand_mom.loc[sym])
        pct = float((ref_mom < val).mean() * 100.0)
        if pct >= cutoff_pct:
            kept_scored.append((val, sym))
        else:
            dropped += 1
    kept_scored.sort(key=lambda pair: pair[0], reverse=True)
    return must_list + [sym for _, sym in kept_scored], dropped


def validate_shareholding(df: pd.DataFrame) -> list[str]:
    last = df.iloc[-1]
    if last.get("public_pct") is not None and abs(last["promoter_pct"] + last["public_pct"] - 100) > 2:
        return [f"shareholding does not sum to 100 ({last['promoter_pct']} + {last['public_pct']})"]
    return []


class DataService:
    def __init__(self, store: Store | None = None, http: HttpClient | None = None):
        s = get_settings()
        self.settings = s
        p = s.get("providers", {})
        self.store = store or Store(s["database_url"])
        self.http = http or HttpClient(min_interval_s=p.get("min_interval_s", {}))
        self.breaker = CircuitBreaker(self.store, p.get("breaker_failures", 3), p.get("breaker_cooldown_min", 15))
        ttl = dict(s.get("cache_ttl_hours", {}))
        ttl.setdefault("bhavcopy", 12)
        ttl.setdefault("results", 24)
        for k, v in (("surveillance", 12), ("price_bands", 12), ("full_bhavcopy", 12), ("fii_dii", 12),
                     ("large_deals", 12), ("corp_actions", 24)):
            ttl.setdefault(k, v)
        self.router = Router(self.store, self.breaker, ttl)
        self.screener_enabled = p.get("screener_enabled", True)
        self._surv_logged_date: date | None = None
        _ms_meta.create_all(self.store.engine)

    # ---------- universe ----------
    def nifty500(self) -> DataEnvelope:
        return self.router.fetch("symbols", "nifty500", [Provider("niftyindices", lambda: nse.nifty500(self.http))])

    def nifty_total_market(self, *, exclude_reits: bool = True, refresh: bool = False) -> DataEnvelope:
        key = "niftytotalmarket_ex_reit" if exclude_reits else "niftytotalmarket_all"
        return self.router.fetch(
            "symbols",
            key,
            [Provider("niftyindices", lambda: nse.nifty_total_market(self.http, exclude_reits=exclude_reits))],
            refresh=refresh,
        )

    def equity_list(self) -> DataEnvelope:
        return self.router.fetch("symbols", "equity_l", [Provider("nse_archives", lambda: nse.equity_list(self.http))])

    def index_members(self, name: str) -> list[str]:
        """Constituents of nifty50 / nifty100 / nifty200 / nifty500 / niftytotalmarket (niftyindices.com)."""
        name = name.lower().replace(" ", "").replace("_", "")
        if name == "nifty500":
            env = self.nifty500()
            return env.data["symbol"].tolist() if env.ok else []
        if name in ("niftytotalmarket", "totalmarket"):
            env = self.nifty_total_market(exclude_reits=True)
            return env.data["symbol"].tolist() if env.ok else []
        url = f"https://niftyindices.com/IndexConstituent/ind_{name}list.csv"
        env = self.router.fetch(
            "symbols", name,
            [Provider("niftyindices", lambda: pd.read_csv(io.StringIO(self.http.get(url).text)))],
        )
        return env.data["Symbol"].str.strip().tolist() if env.ok else []

    def momentum_universe(self, universe: str = "nifty200", refresh: bool = False) -> DataEnvelope:
        """Cross-section of 12-1 momentum for the reference universe (for live momentum percentiles)."""
        def fetch():
            syms = self.index_members(universe)
            if not syms:
                raise NoData(f"no members for {universe}")
            m = yahoo.momentum_12_1([f"{x}.NS" for x in syms])
            m.index = [i.removesuffix(".NS") for i in m.index]
            if len(m) < 50:
                raise ValueError(f"only {len(m)} momentum values")
            return m

        return self.router.fetch("momentum", universe, [Provider("yfinance:bulk", fetch)], refresh=refresh)

    def momentum_for_symbols(self, symbols: list[str], cache_key: str | None = None) -> DataEnvelope:
        """Bulk 12-1m momentum for a named index (cached via `momentum_universe`) or a custom symbol list."""
        import hashlib

        key = (cache_key or "").lower().replace(" ", "")
        if key in ("nifty50", "nifty100", "nifty200", "nifty500"):
            return self.momentum_universe(key)
        clean = list(dict.fromkeys(str(s).strip().upper().removesuffix(".NS").removesuffix(".BO") for s in symbols if s))

        def fetch():
            m = yahoo.momentum_12_1([f"{x}.NS" for x in clean])
            m.index = [i.removesuffix(".NS") for i in m.index]
            if m.empty:
                raise NoData("no momentum values returned")
            return m

        digest = hashlib.sha256(",".join(clean).encode("utf-8")).hexdigest()[:12]
        return self.router.fetch("momentum", f"custom:{len(clean)}:{digest}",
                                 [Provider("yfinance:bulk", fetch)])

    def resolve(self, symbol: str) -> Instrument:
        sym = symbol.strip().upper().removesuffix(".NS").removesuffix(".BO")
        eq = self.equity_list()
        listing_date = None
        eq_row = None
        if eq.ok:
            hit = eq.data[eq.data["symbol"] == sym]
            if not hit.empty:
                eq_row = hit.iloc[0]
                if "listing_date" in hit.columns and pd.notna(eq_row["listing_date"]):
                    ld = eq_row["listing_date"]
                    listing_date = ld if isinstance(ld, date) else None
        n5 = self.nifty500()
        if n5.ok:
            row = n5.data[n5.data["symbol"] == sym]
            if not row.empty:
                r = row.iloc[0]
                return Instrument(
                    symbol=sym, name=r["name"], isin=r["isin"], industry=r["industry"], in_nifty500=True,
                    listing_date=listing_date,
                )
        ntm = self.nifty_total_market(exclude_reits=False)
        if ntm.ok:
            row = ntm.data[ntm.data["symbol"] == sym]
            if not row.empty:
                r = row.iloc[0]
                return Instrument(
                    symbol=sym,
                    name=r["name"],
                    isin=r["isin"],
                    industry=r["industry"],
                    series=r.get("series"),
                    in_nifty500=False,
                    listing_date=listing_date,
                )
        if eq.ok:
            if eq_row is not None:
                return Instrument(symbol=sym, name=eq_row["name"], isin=eq_row["isin"], listing_date=listing_date)
            raise ValueError(f"{sym} is not a listed NSE equity symbol")
        return Instrument(symbol=sym)  # symbol masters unavailable: proceed best-effort

    def sector_members(self, industry: str) -> list[str]:
        n5 = self.nifty500()
        if not n5.ok:
            return []
        df = n5.data
        mask = df["industry"].str.lower() == industry.lower()
        if not mask.any():
            mask = df["industry"].str.lower().str.contains(industry.lower(), regex=False)
        return df.loc[mask, "symbol"].tolist()

    # ---------- prices ----------
    def prices(self, symbol: str, refresh: bool = False) -> DataEnvelope:
        env = self.router.fetch(
            "prices",
            symbol,
            [
                Provider("yfinance:NSE", lambda: yahoo.history(f"{symbol}.NS"), _last_index_date),
                Provider("yfinance:BSE", lambda: yahoo.history(f"{symbol}.BO"), _last_index_date),
            ],
            validate=validate_prices,
            refresh=refresh,
        )
        if env.ok and not env.stale:
            env.warnings += self._cross_check_close(symbol, env.data)
        return env

    def index_prices(self, ticker: str, refresh: bool = False) -> DataEnvelope:
        return self.router.fetch(
            "prices", ticker, [Provider("yfinance", lambda: yahoo.history(ticker), _last_index_date)],
            refresh=refresh,
        )

    def bhavcopy(self, refresh: bool = False) -> DataEnvelope:
        return self.router.fetch(
            "bhavcopy", "latest",
            [Provider("nse_bhavcopy", lambda: nse.latest_bhavcopy(self.http),
                      lambda df: df["date"].iloc[0] if not df.empty else None)],
            refresh=refresh,
        )

    def _cross_check_close(self, symbol: str, df: pd.DataFrame) -> list[str]:
        bc = self.bhavcopy()
        if not bc.ok or symbol not in bc.data.index:
            return []
        row = bc.data.loc[symbol]
        bc_date = pd.Timestamp(row["date"])
        if bc_date not in df.index:
            return []
        yclose = float(df.loc[bc_date, "Close"])
        diff = abs(yclose - row["close"]) / row["close"]
        # Adjusted closes drift only on ex-dates; >1% on the same day suggests a bad Yahoo bar.
        if diff > 0.01:
            return [f"price cross-check: Yahoo close {yclose:.2f} vs NSE bhavcopy {row['close']:.2f} on {row['date']}"]
        return []

    # ---------- fundamentals & ownership ----------
    def research_inputs(self, symbol: str, refresh: bool = False) -> DataEnvelope:
        """Documents (concalls, annual reports) and peer table from Screener (reuses cached fundamentals when present)."""
        if not self.screener_enabled:
            return DataEnvelope(dataset="research_inputs", warnings=["Screener disabled in config"])

        from niveshak.research.documents import parse_documents

        def from_cached_fundamentals():
            if refresh:
                raise NoData("refresh requested")
            f = self.store.get(f"fundamentals:{symbol}")
            d = f.data if f and isinstance(f.data, dict) else {}
            if d.get("documents") or d.get("peers"):
                return {"documents": d.get("documents") or {}, "peers": d.get("peers") or {}}
            raise NoData("fundamentals cache has no documents/peers")

        def fetch_page(consolidated: bool):
            url = f"{screener.BASE}/company/{symbol}/{'consolidated/' if consolidated else ''}"
            html = self.http.get(url).text
            return {"documents": parse_documents(html), "peers": screener.parse_peers(html)}

        return self.router.fetch(
            "research_inputs",
            symbol,
            [
                Provider("screener:cached_fund", from_cached_fundamentals),
                Provider("screener:page_consolidated", lambda: fetch_page(True)),
                Provider("screener:page_standalone", lambda: fetch_page(False)),
            ],
            refresh=refresh,
        )

    def transcript_text(self, url: str) -> DataEnvelope:
        from niveshak.research.documents import fetch_pdf_text, pdf_provider_and_headers

        u = (url or "").strip()
        if not u.startswith(("http://", "https://")):
            return DataEnvelope(dataset="transcript", warnings=[f"invalid PDF URL: {url!r}"])
        prov, _ = pdf_provider_and_headers(u)
        return self.router.fetch("transcript", u, [Provider(prov, lambda: fetch_pdf_text(self.http, u))])

    def yahoo_info(self, symbol: str, refresh: bool = False) -> DataEnvelope:
        return self.router.fetch("yahoo_info", symbol, [Provider("yfinance:info", lambda: yahoo.info(f"{symbol}.NS"))],
                                 refresh=refresh)

    def latest_result(self, symbol: str) -> DataEnvelope:
        return self.router.fetch(
            "results", symbol, [Provider("nse_results", lambda: nse.latest_result(self.http, symbol))]
        )

    def fundamentals(self, symbol: str, refresh: bool = False) -> DataEnvelope:
        providers = []
        if self.screener_enabled:
            providers += [
                Provider("screener:consolidated", lambda: screener.fetch(self.http, symbol, True)),
                Provider("screener:standalone", lambda: screener.fetch(self.http, symbol, False)),
            ]
        providers.append(Provider("yfinance:fundamentals", lambda: yahoo.fundamentals_fallback(f"{symbol}.NS")))
        if not refresh:
            refresh = self._fundamentals_outdated(symbol)
        env = self.router.fetch("fundamentals", symbol, providers, validate=validate_fundamentals, refresh=refresh)
        if env.ok:
            q = env.data.get("tables", {}).get("quarters")
            if q is not None and q.shape[1]:
                env.as_of = _quarter_end(q.columns[-1])
            env.warnings += env.data.get("warnings", [])
        return env

    def _fundamentals_outdated(self, symbol: str) -> bool:
        cached = self.store.get(f"fundamentals:{symbol}")
        if not cached:
            return False
        q = cached.data.get("tables", {}).get("quarters")
        if q is None or not q.shape[1]:
            return False
        res = self.latest_result(symbol)
        cached_end = _quarter_end(q.columns[-1])
        return bool(res.ok and cached_end and res.data["period_end"] > cached_end)

    def shareholding(self, symbol: str, refresh: bool = False) -> DataEnvelope:
        def from_screener():
            f = self.store.get(f"fundamentals:{symbol}")
            t = (f.data if f else {}).get("tables", {}).get("shareholding_quarterly")
            if t is None or "Promoters" not in t.index:
                raise NoData("no Screener shareholding table cached")
            s = t.loc["Promoters"].dropna()
            idx = [_quarter_end(c) for c in s.index]
            return pd.DataFrame({"promoter_pct": s.values, "public_pct": None}, index=idx)

        return self.router.fetch(
            "shareholding",
            symbol,
            [Provider("nse_shareholding", lambda: nse.shareholding(self.http, symbol),
                      lambda df: df.index[-1]), Provider("screener_shareholding", from_screener)],
            validate=validate_shareholding,
            refresh=refresh,
        )

    def pledge(self, symbol: str, refresh: bool = False) -> DataEnvelope:
        def from_screener():
            f = self.store.get(f"fundamentals:{symbol}")
            parsed = screener.parse_pledge_from_company(f.data if f else None)
            if not parsed:
                raise NoData("no explicit Screener pledge disclosure")
            return parsed

        return self.router.fetch(
            "pledge",
            symbol,
            [
                Provider("nse_pledge", lambda: nse.pledge(self.http, symbol), lambda d: d.get("as_of")),
                Provider("screener_pledge", from_screener),
            ],
            refresh=refresh,
        )

    # ---------- events, news, macro ----------
    def announcements(self, symbol: str, refresh: bool = False) -> DataEnvelope:
        return self.router.fetch(
            "announcements", symbol, [Provider("nse_announcements", lambda: nse.announcements(self.http, symbol))],
            refresh=refresh,
        )

    def news(self, name: str, symbol: str, refresh: bool = False, *, strict: bool = False) -> DataEnvelope:
        """``strict`` matches the company inside the provider chain, so a wrong-company-only answer falls through to
        the next provider. It is cached apart from the looser results the Trading Kernel uses."""
        short = (name or symbol).replace(" Ltd.", "").replace(" Limited", "").replace(" Ltd", "").strip()
        q = f'"{short}" share'
        # A headline is relevant if it names the symbol, the full short name, or its first two words.
        keys = {symbol.lower(), short.lower(), " ".join(short.lower().split()[:2])}

        def relevant(items):
            kept = [
                i for i in news.dedupe(items)
                if (news.names_company(i.title, name, symbol) if strict else any(k in i.title.lower() for k in keys))
            ]
            if not kept:
                raise NoData("no relevant headlines")
            return kept[:25]

        return self.router.fetch(
            "news",
            f"{symbol}:strict" if strict else symbol,
            [
                Provider("bing_news", lambda: relevant(news.bing(self.http, q))),
                Provider("et_markets", lambda: relevant(news.et_markets(self.http))),
                Provider("google_news", lambda: relevant(news.google(self.http, q))),
                Provider("gdelt", lambda: relevant(news.gdelt(self.http, f'"{short}"'))),
            ],
            refresh=refresh,
        )

    def rbi(self, refresh: bool = False) -> DataEnvelope:
        def from_config():
            rbi = dict(self.settings.get("macro", {}).get("rbi", {}))
            if not rbi:
                raise NoData("config/macro.yaml has no rbi section")
            return rbi

        return self.router.fetch("macro", "rbi", [
            Provider("rbi.org.in", lambda: macro.rbi_policy(self.http), lambda d: d.get("last_mpc_date")),
            Provider("config/macro.yaml", from_config, lambda d: d.get("last_mpc_date")),
        ], refresh=refresh)

    def macro(self, refresh: bool = False) -> DataEnvelope:
        env = self.router.fetch("macro", "mospi", [Provider("mospi", lambda: macro.mospi_snapshot(self.http))],
                                refresh=refresh)
        rbi_env = self.rbi(refresh=refresh)
        rbi = rbi_env.data or {}
        data = dict(env.data or {})
        data.update({f"rbi_{k}": v for k, v in rbi.items()})
        env.warnings += [f"rbi: {w}" for w in rbi_env.warnings]
        if rbi_env.source and "config" in rbi_env.source:
            env.warnings.append("RBI policy from config/macro.yaml fallback (rbi.org.in unavailable)")
        last_mpc = rbi.get("last_mpc_date")
        if isinstance(last_mpc, date) and (date.today() - last_mpc).days > 70:
            env.warnings.append("RBI policy data may be outdated (last MPC > 70 days ago)")
        env.data = data
        return env

    def trading_series(self, symbol: str) -> str | None:
        """Return NSE cash-market series (EQ / BE / BZ) from the latest bhavcopy if available."""
        bc = self.bhavcopy()
        if bc.ok and symbol in bc.data.index and "series" in bc.data.columns:
            return str(bc.data.loc[symbol, "series"])
        return None

    # ---------- market microstructure (surveillance, circuit bands, delivery %, FII/DII, large deals, corp actions) ----------
    def surveillance(self, refresh: bool = False) -> DataEnvelope:
        env = self.router.fetch(
            "surveillance",
            "nse",
            [Provider("nse_surveillance", lambda: nse.surveillance(self.http), lambda _: date.today())],
            refresh=refresh,
        )
        if env.ok and not env.stale and isinstance(env.data, dict) and env.data:
            snap_date = env.as_of or env.fetched_at.astimezone().date()
            if refresh or self._surv_logged_date != snap_date:
                self._record_surveillance_snapshot(snap_date, env.data, replace=refresh)
                self._surv_logged_date = snap_date
        return env

    def _record_surveillance_snapshot(self, as_of: date, surv_map: dict[str, dict], *, replace: bool = False) -> int:
        """Persist one daily snapshot of NSE ASM/GSM/ESM listings into `surveillance_history`."""
        with self.store._lock, self.store.engine.begin() as c:
            if not replace:
                exists = c.execute(
                    select(surveillance_history.c.symbol).where(surveillance_history.c.as_of == as_of).limit(1)
                ).first()
                if exists:
                    return 0
            c.execute(surveillance_history.delete().where(surveillance_history.c.as_of == as_of))
            rows = []
            for sym, info in surv_map.items():
                if not isinstance(info, dict):
                    continue
                s_clean = str(sym).strip().upper()
                if not s_clean:
                    continue
                flags = info.get("flags") or []
                rows.append({
                    "as_of": as_of,
                    "symbol": s_clean,
                    "asm_stage": info.get("asm_stage"),
                    "asm_kind": info.get("asm_kind"),
                    "gsm": info.get("gsm"),
                    "esm": info.get("esm"),
                    "flags": ", ".join(str(f) for f in flags)[:256],
                })
            if rows:
                c.execute(insert(surveillance_history), rows)
            return len(rows)

    def surveillance_events(
        self,
        symbol: str | None = None,
        *,
        days: int = 365,
        as_of: date | None = None,
    ) -> list[dict]:
        """Point-in-time query of recorded daily NSE surveillance snapshots (`as_of <= cutoff`)."""
        ref = as_of or date.today()
        lo = ref - timedelta(days=max(0, int(days)))
        q = (
            select(surveillance_history)
            .where((surveillance_history.c.as_of >= lo) & (surveillance_history.c.as_of <= ref))
            .order_by(surveillance_history.c.as_of.desc(), surveillance_history.c.symbol.asc())
        )
        if symbol:
            q = q.where(surveillance_history.c.symbol == symbol.strip().upper())
        with self.store.engine.connect() as c:
            return [dict(r) for r in c.execute(q).mappings().all()]

    def price_bands(self, refresh: bool = False) -> DataEnvelope:
        return self.router.fetch("price_bands", "nse", [Provider("nse_sec_list", lambda: nse.price_bands(self.http))],
                                 refresh=refresh)

    def full_bhavcopy(self, refresh: bool = False) -> DataEnvelope:
        return self.router.fetch(
            "full_bhavcopy", "latest",
            [Provider("nse_full_bhavcopy", lambda: nse.latest_full_bhavcopy(self.http),
                      lambda df: df["date"].iloc[0] if not df.empty else None)],
            refresh=refresh,
        )

    def fii_dii(self, refresh: bool = False) -> DataEnvelope:
        env = self.router.fetch(
            "fii_dii", "latest",
            [Provider("nse_fii_dii", lambda: nse.fii_dii(self.http), lambda d: d.get("date"))],
            refresh=refresh,
        )
        if env.ok and env.data.get("date"):
            d = dict(env.data)
            as_of = d["date"]
            with self.store._lock, self.store.engine.begin() as c:
                c.execute(fii_dii_history.delete().where(fii_dii_history.c.as_of == as_of))
                c.execute(insert(fii_dii_history).values(
                    as_of=as_of,
                    fii_buy_cr=d.get("fii_buy_cr"), fii_sell_cr=d.get("fii_sell_cr"), fii_net_cr=d.get("fii_net_cr"),
                    dii_buy_cr=d.get("dii_buy_cr"), dii_sell_cr=d.get("dii_sell_cr"), dii_net_cr=d.get("dii_net_cr"),
                ))
            with self.store.engine.connect() as c:
                hist = c.execute(
                    select(fii_dii_history).order_by(fii_dii_history.c.as_of.desc()).limit(20)
                ).mappings().all()
            if len(hist) >= 2:
                d["fii_5d_net_cr"] = round(sum(float(r["fii_net_cr"] or 0) for r in hist[:5]), 2)
                d["dii_5d_net_cr"] = round(sum(float(r["dii_net_cr"] or 0) for r in hist[:5]), 2)
                d["fii_dii_history_days"] = len(hist)
            env.data = d
        return env

    def large_deals(self, symbol: str | None = None, refresh: bool = False) -> DataEnvelope:
        env = self.router.fetch("large_deals", "latest", [Provider("nse_large_deals", lambda: nse.large_deals(self.http))],
                                refresh=refresh)
        if env.ok and env.data:
            with self.store._lock, self.store.engine.begin() as c:
                for row in env.data:
                    if not row.get("date") or not row.get("symbol"):
                        continue
                    exists = c.execute(
                        select(large_deals_history.c.id).where(
                            (large_deals_history.c.as_of == row["date"])
                            & (large_deals_history.c.symbol == row["symbol"])
                            & (large_deals_history.c.kind == row["kind"])
                            & (large_deals_history.c.client == row["client"])
                            & (large_deals_history.c.side == row["side"])
                            & (large_deals_history.c.qty == row["qty"])
                        ).limit(1)
                    ).first()
                    if not exists:
                        c.execute(insert(large_deals_history).values(
                            as_of=row["date"], symbol=row["symbol"], kind=row["kind"], client=row["client"],
                            side=row["side"], qty=row["qty"], price=row["price"], value_cr=row["value_cr"],
                        ))
        if symbol:
            cutoff = date.today() - timedelta(days=90)
            with self.store.engine.connect() as c:
                rows = c.execute(
                    select(large_deals_history)
                    .where((large_deals_history.c.symbol == symbol) & (large_deals_history.c.as_of >= cutoff))
                    .order_by(large_deals_history.c.as_of.desc())
                    .limit(20)
                ).mappings().all()
            items = [{**dict(r), "date": r["as_of"]} for r in rows]
            return DataEnvelope(
                dataset="large_deals", source=env.source or "nse_large_deals", data=items,
                as_of=env.as_of, stale=env.stale, warnings=list(env.warnings),
            )
        return env

    def corporate_actions(self, symbol: str, refresh: bool = False) -> DataEnvelope:
        return self.router.fetch(
            "corp_actions", symbol, [Provider("nse_corp_actions", lambda: nse.corporate_actions(self.http, symbol))],
            refresh=refresh,
        )

    def microstructure(
        self, inst: Instrument, refresh: bool = False, *, ipo_lockin_cliff_days: int | None = None
    ) -> DataEnvelope:
        """Per-symbol India market-microstructure snapshot (surveillance, circuit band, delivery %, IPO lock-in, deals)."""
        sym = inst.symbol
        warns: list[str] = []
        sources: list[str] = []
        out: dict = {}

        surv = self.surveillance(refresh)
        if surv.ok:
            sources.append(surv.source or "nse_surveillance")
            hit = surv.data.get(sym)
            if hit:
                out.update(hit)
        else:
            warns += [f"surveillance: {w}" for w in surv.warnings]

        pb = self.price_bands(refresh)
        if pb.ok:
            sources.append(pb.source or "nse_sec_list")
            hit = pb.data.get(sym)
            if hit:
                out["circuit_band_pct"] = hit.get("band")
                out["circuit_band_raw"] = hit.get("band_raw")
                if hit.get("series"):
                    out["series"] = hit["series"]
        else:
            warns += [f"price_bands: {w}" for w in pb.warnings]

        fb = self.full_bhavcopy(refresh)
        if fb.ok and sym in fb.data.index:
            sources.append(fb.source or "nse_full_bhavcopy")
            row = fb.data.loc[sym]
            if pd.notna(row.get("deliv_pct")):
                out["delivery_pct"] = round(float(row["deliv_pct"]), 1)
            if not out.get("series") and row.get("series"):
                out["series"] = str(row["series"])
        elif not fb.ok:
            warns += [f"delivery: {w}" for w in fb.warnings]

        cliff_days = (
            ipo_lockin_cliff_days
            if ipo_lockin_cliff_days is not None
            else self.settings.get("gates", {}).get("ipo_lockin_cliff_days", 21)
        )
        if inst.listing_date:
            out["listing_date"] = inst.listing_date
            out.update(nse.ipo_lockin_status(inst.listing_date, cliff_window_days=cliff_days))

        deals = self.large_deals(sym, refresh)
        if deals.ok:
            out["large_deals_90d"] = deals.data
        ca = self.corporate_actions(sym, refresh)
        if ca.ok:
            out["corp_actions"] = ca.data

        return DataEnvelope(
            dataset="microstructure",
            source=", ".join(dict.fromkeys(sources)) or "nse_microstructure",
            data=out or None,
            as_of=fb.as_of if fb.ok else date.today(),
            warnings=warns,
        )

    # ---------- bundle ----------
    def gather(
        self, inst: Instrument, refresh: bool = False, *, settings: dict | None = None
    ) -> dict[str, DataEnvelope]:
        """Fetch everything for one instrument; independent sources run concurrently."""
        cfg = settings if settings is not None else self.settings
        sym = inst.symbol
        sector_ticker = yahoo.SECTOR_INDEX.get(inst.industry or "")
        mom_uni = cfg.get("ratings", {}).get("momentum_universe", "nifty200")
        cliff_days = cfg.get("gates", {}).get("ipo_lockin_cliff_days", 21)
        jobs = {
            "prices": lambda: self.prices(sym, refresh),
            "benchmark": lambda: self.index_prices(yahoo.NIFTY500),
            "fundamentals": lambda: self.fundamentals(sym, refresh),
            "announcements": lambda: self.announcements(sym, refresh),
            "news": lambda: self.news(
                inst.name or sym, sym, refresh, strict=bool((cfg.get("incidents") or {}).get("enabled"))
            ),
            "macro": lambda: self.macro(refresh),
            "fii_dii": lambda: self.fii_dii(refresh),
            "microstructure": lambda: self.microstructure(inst, refresh, ipo_lockin_cliff_days=cliff_days),
            "yahoo_info": lambda: self.yahoo_info(sym, refresh),
            "momentum_universe": lambda: self.momentum_universe(mom_uni),
        }
        if sector_ticker:
            jobs["sector_index"] = lambda: self.index_prices(sector_ticker)
        for k, t in yahoo.MACRO_PROXIES.items():
            jobs[f"proxy_{k}"] = lambda t=t: self.index_prices(t)
        with ThreadPoolExecutor(max_workers=6) as ex:
            futures = {k: ex.submit(fn) for k, fn in jobs.items()}
            out = {}
            for k, f in futures.items():
                try:
                    out[k] = f.result()
                except Exception as e:  # noqa: BLE001 - never let one dataset kill the run
                    log.exception("gather %s failed", k)
                    out[k] = DataEnvelope(dataset=k, warnings=[f"unexpected error: {e}"])
        f, px, yi = out["fundamentals"], out["prices"], out.pop("yahoo_info")
        last = float(px.data["Close"].iloc[-1]) if px.ok else None
        f.warnings += cross_check_fundamentals(f.data if f.ok else None, yi.data if yi.ok else None, last)
        # Shareholding and pledge fall back to cached Screener data, so run after fundamentals.
        out["shareholding"] = self.shareholding(sym, refresh)
        out["pledge"] = self.pledge(sym, refresh)
        ms_data = out["microstructure"].data if out.get("microstructure") and out["microstructure"].ok else {}
        series = ms_data.get("series") or self.trading_series(sym)
        if series and series != "EQ":
            px.warnings.append(f"NSE trading series is {series} (surveillance / trade-to-trade)")
            inst.series = series
        elif series:
            inst.series = series
        return out

    def health(self) -> list[dict]:
        return self.store.all_health()


_service: DataService | None = None


def get_service() -> DataService:
    global _service
    if _service is None:
        _service = DataService()
    return _service

