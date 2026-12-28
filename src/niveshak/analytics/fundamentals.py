# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Deterministic fundamental analysis from Screener-style statements (crore units) + NSE ownership data."""

from __future__ import annotations

import pandas as pd

from niveshak.analytics import forensic
from niveshak.analytics.technicals import num
from niveshak.models import Facts, Instrument


def _row(df: pd.DataFrame | None, *labels: str) -> pd.Series | None:
    if df is None or df.empty:
        return None
    for lab in labels:
        if lab in df.index:
            return pd.to_numeric(df.loc[lab], errors="coerce")
    return None


def _annual(s: pd.Series | None) -> pd.Series | None:
    if s is None:
        return None
    return s[[c for c in s.index if c != "TTM"]].dropna()


def cagr(s: pd.Series | None, years: int) -> float | None:
    if s is None or len(s) < years + 1:
        return None
    start, end = float(s.iloc[-1 - years]), float(s.iloc[-1])
    if start <= 0 or end <= 0:
        return None
    return ((end / start) ** (1 / years) - 1) * 100


def yoy(s: pd.Series | None, lag: int = 4) -> float | None:
    if s is None:
        return None
    s = s.dropna()
    if len(s) <= lag or s.iloc[-1 - lag] <= 0:
        return None
    return (s.iloc[-1] / s.iloc[-1 - lag] - 1) * 100


def positive_yoy_quarters(s: pd.Series | None, n: int = 4) -> int | None:
    if s is None:
        return None
    s = s.dropna()
    if len(s) < n + 4:
        return None
    return int(sum(s.iloc[-1 - i] > s.iloc[-5 - i] for i in range(n)))


def _pts(x: float | None, bands: list[tuple[float, float]], floor: float, missing: float) -> float:
    if x is None:
        return missing
    for thr, pts in bands:
        if x >= thr:
            return pts
    return floor


def _pts_low(x: float | None, bands: list[tuple[float, float]], ceil: float, missing: float) -> float:
    """Lower is better: bands [(upper_bound, points)]."""
    if x is None:
        return missing
    for ub, pts in bands:
        if x < ub:
            return pts
    return ceil


def analyze(
    fund: dict | None,
    inst: Instrument,
    shareholding: pd.DataFrame | None = None,
    pledge: dict | None = None,
    forensic_cfg: dict | None = None,
) -> Facts:
    gaps: list[str] = []
    forensic_red: list[str] = []
    fund = fund or {}
    if not fund:
        gaps.append("fundamentals unavailable from all providers")
    t = fund.get("tables", {})
    top = fund.get("top_ratios", {})
    val = fund.get("valuation", {})
    q_tbl, bs_tbl = t.get("quarters"), t.get("balance_sheet")
    has_lender_rows = (
        _row(q_tbl, "Gross NPA %", "Financing Profit", "Financing Margin %") is not None
        or _row(bs_tbl, "Deposits") is not None
    )
    has_non_lender_rows = _row(q_tbl, "Operating Profit") is not None
    fin = True if has_lender_rows else (False if has_non_lender_rows else inst.is_financial)

    pl, q, bs, cf = t.get("profit_loss"), q_tbl, bs_tbl, t.get("cash_flow")
    sales_a = _annual(_row(pl, "Sales", "Revenue"))
    np_a = _annual(_row(pl, "Net Profit"))
    eps_a = _annual(_row(pl, "EPS in Rs"))
    sales_q, np_q = _row(q, "Sales", "Revenue"), _row(q, "Net Profit")
    bv = top.get("book_value")

    m: dict = {
        "basis": fund.get("basis"),
        "market_cap_cr": num(top.get("market_cap_cr"), 0),
        "price": num(top.get("price")),
        "pe": num(top.get("pe"), 1),
        "pb": num(top["price"] / bv) if top.get("price") and bv is not None and bv > 0 else None,
        "roe_pct": num(top.get("roe"), 1),
        "roce_pct": num(top.get("roce"), 1),
        "dividend_yield_pct": num(top.get("dividend_yield")),
        "sales_cagr_3y": num(cagr(sales_a, 3), 1),
        "sales_cagr_5y": num(cagr(sales_a, 5), 1),
        "profit_cagr_3y": num(cagr(np_a, 3), 1),
        "profit_cagr_5y": num(cagr(np_a, 5), 1),
        "cagr_5y_base_period": str(np_a.index[-6]) if np_a is not None and len(np_a) >= 6 else None,
        "eps_cagr_3y": num(cagr(eps_a, 3), 1),
        "eps_cagr_5y": num(cagr(eps_a, 5), 1),
        "last_quarter": q.columns[-1] if q is not None and q.shape[1] else None,
        "sales_yoy_last_q": num(yoy(sales_q), 1),
        "profit_yoy_last_q": num(yoy(np_q), 1),
        "positive_profit_yoy_quarters_of_4": positive_yoy_quarters(np_q),
    }
    roe_rng = fund.get("ranges", {}).get("Return on Equity", {})
    m["roe_5y_avg_pct"] = num(roe_rng.get("5 Years"), 1)

    eps_ttm_series = val.get("eps_ttm_series")
    eps_ttm = float(eps_ttm_series.iloc[-1]) if eps_ttm_series is not None and len(eps_ttm_series) else None
    if eps_ttm is None:
        eps_row = _row(pl, "EPS in Rs")
        eps_ttm = float(eps_row["TTM"]) if eps_row is not None and "TTM" in eps_row.index else None
    m["eps_ttm"] = num(eps_ttm)
    pe_series = val.get("pe_series")
    if pe_series is not None and len(pe_series) > 20:
        m["median_pe_5y"] = num(val.get("median_pe"), 1)
        m["pe_p25_5y"] = num(pe_series.quantile(0.25), 1)
        m["pe_p75_5y"] = num(pe_series.quantile(0.75), 1)
        if m["pe"]:
            m["pe_percentile_5y"] = num((pe_series < m["pe"]).mean() * 100, 0)
    else:
        m["median_pe_5y"] = None
        gaps.append("5-year P/E history unavailable")
    if m["pe"] and m["eps_cagr_3y"] and m["eps_cagr_3y"] > 0:
        m["peg"] = num(m["pe"] / m["eps_cagr_3y"], 2)

    if fin:
        gnpa, nnpa = _row(q, "Gross NPA %"), _row(q, "Net NPA %")
        m["gross_npa_pct"] = num(gnpa.dropna().iloc[-1]) if gnpa is not None and gnpa.notna().any() else None
        m["net_npa_pct"] = num(nnpa.dropna().iloc[-1]) if nnpa is not None and nnpa.notna().any() else None
        if m["gross_npa_pct"] is None:
            gaps.append("asset quality (GNPA/NNPA) not reported in this statement basis")
        fm = _row(q, "Financing Margin %")
        m["financing_margin_pct_4q"] = num(fm.dropna().iloc[-4:].mean(), 1) if fm is not None and fm.notna().any() else None
        ta = _row(bs, "Total Assets")
        np_ttm = _row(pl, "Net Profit")
        if ta is not None and np_ttm is not None and "TTM" in np_ttm.index and ta.dropna().size:
            m["roa_pct"] = num(np_ttm["TTM"] / ta.dropna().iloc[-1] * 100)
    else:
        borrow = _row(bs, "Borrowings", "Borrowing")
        eq = _row(bs, "Equity Capital")
        res = _row(bs, "Reserves")
        if borrow is not None and eq is not None and res is not None:
            networth = eq.iloc[-1] + res.iloc[-1]
            m["debt_to_equity"] = num(borrow.iloc[-1] / networth) if networth > 0 else None
        elif top.get("debt_to_equity") is not None:
            m["debt_to_equity"] = num(top["debt_to_equity"])
        interest, pbt = _row(pl, "Interest"), _row(pl, "Profit before tax")
        if interest is not None and pbt is not None and "TTM" in interest.index:
            i, p = interest["TTM"], pbt["TTM"]
            m["debt_free"] = bool(i == 0)
            m["interest_cover"] = num((p + i) / i, 1) if i and i > 0 else None
        ocf = _annual(_row(cf, "Cash from Operating Activity"))
        fcf = _annual(_row(cf, "Free Cash Flow"))
        if ocf is not None and len(ocf) >= 3:
            m["ocf_3y_cr"] = num(ocf.iloc[-3:].sum(), 0)
            if np_a is not None and len(np_a) >= 3 and np_a.iloc[-3:].sum() > 0:
                m["ocf_to_pat_3y"] = num(ocf.iloc[-3:].sum() / np_a.iloc[-3:].sum())
        if fcf is not None and len(fcf) >= 3:
            m["fcf_3y_cr"] = num(fcf.iloc[-3:].sum(), 0)
            if np_a is not None and len(np_a) >= 3 and np_a.iloc[-3:].sum() > 0:
                m["fcf_to_pat_3y"] = num(fcf.iloc[-3:].sum() / np_a.iloc[-3:].sum())
        if fcf is not None and len(fcf) >= 1:
            fcf_yr = fcf.index[-1]
            m["fcf_latest_cr"] = num(fcf.iloc[-1], 0)
            if np_a is not None and fcf_yr in np_a.index and np_a[fcf_yr] > 0:
                m["fcf_to_pat_latest"] = num(fcf.iloc[-1] / np_a[fcf_yr])
            if m.get("market_cap_cr") and m["market_cap_cr"] > 0:
                m["fcf_yield_pct"] = num(fcf.iloc[-1] / m["market_cap_cr"] * 100, 2)
        if fund:
            f_metrics, f_red, f_severe = forensic.analyze(fund, forensic_cfg)
            m.update(f_metrics)
            m["forensic_severe"] = f_severe
            forensic_red = f_red

    # ---- ownership ----
    if shareholding is not None and not shareholding.empty:
        pr = shareholding["promoter_pct"].dropna()
        m["promoter_pct"] = num(pr.iloc[-1])
        m["promoter_change_4q_pp"] = num(pr.iloc[-1] - pr.iloc[-5], 2) if len(pr) >= 5 else None
    else:
        gaps.append("shareholding pattern unavailable")
    shq = t.get("shareholding_quarterly")
    for lab, key in (("FIIs", "fii"), ("DIIs", "dii")):
        r = _row(shq, lab)
        if r is not None and r.dropna().size >= 5:
            r = r.dropna()
            m[f"{key}_pct"] = num(r.iloc[-1])
            m[f"{key}_change_4q_pp"] = num(r.iloc[-1] - r.iloc[-5])
    if pledge:
        m["promoter_pledged_pct"] = num(pledge.get("promoter_pledged_pct"))
    else:
        gaps.append("promoter pledge data unavailable")

    # ---- score (max 100) ----
    b: dict[str, float] = {}
    roe = m["roe_pct"]
    b["quality_roe"] = _pts(roe, [(20, 15), (15, 11), (12, 7)], 2, 7)
    if fin:
        b["quality_asset"] = _pts_low(m.get("gross_npa_pct"), [(2, 10), (4, 6)], 2, 5)
        b["quality_cash"] = _pts_low(m.get("net_npa_pct"), [(1, 5), (2, 3)], 0, 2.5)
    else:
        b["quality_roce"] = _pts(m["roce_pct"], [(20, 10), (15, 7), (10, 4)], 1, 5)
        # Cash quality is the weaker of the 3-year and latest-year conversion.
        b["quality_cash"] = min(_pts(m.get("ocf_to_pat_3y"), [(0.8, 5), (0.5, 3)], 0, 2.5),
                                _pts(m.get("ocf_to_pat_latest"), [(0.8, 5), (0.5, 3)], 0, 2.5))
    b["growth_eps_3y"] = _pts(m["eps_cagr_3y"], [(20, 12), (12, 9), (5, 5), (0, 2)], 0, 6)
    b["growth_sales_3y"] = _pts(m["sales_cagr_3y"], [(15, 8), (10, 6), (5, 3)], 1, 4)
    b["growth_recent_q"] = _pts(m["profit_yoy_last_q"], [(15, 10), (5, 7), (0, 4)], 0, 5)
    if fin:
        b["balance_sheet"] = _pts(m.get("roa_pct"), [(1.5, 10), (1.0, 7)], 3, 5) + (
            5 if (m.get("net_npa_pct") is not None and m["net_npa_pct"] < 1) else 2
        )
    else:
        de = m.get("debt_to_equity")
        ic_exempt = bool(
            m.get("debt_free")
            or (
                m.get("net_debt_cr") is not None
                and m["net_debt_cr"] <= 0
                and de is not None
                and de <= 0.2
            )
        )
        b["balance_sheet"] = _pts_low(de, [(0.3, 10), (0.7, 7), (1.5, 4)], 0, 5) + (
            5 if ic_exempt else _pts(m.get("interest_cover"), [(5, 5), (3, 3)], 0, 2.5)
        )
    if m["pe"] and m["median_pe_5y"]:
        ratio = m["pe"] / m["median_pe_5y"]
        m["pe_vs_median"] = num(ratio)
        b["valuation"] = _pts_low(ratio, [(0.8, 15), (1.0, 11), (1.2, 7), (1.5, 3)], 0, 7.5)
    else:
        b["valuation"] = 7.5
    pc = m.get("promoter_change_4q_pp")
    if m.get("promoter_pct") == 0:
        b["ownership_trend"] = 4.0  # widely held / no promoter
    else:
        b["ownership_trend"] = _pts(pc, [(0.5, 5), (-0.5, 4), (-2, 1)], 0, 2.5)
    b["pledge"] = _pts_low(m.get("promoter_pledged_pct"), [(0.01, 5), (5, 3), (20, 1)], 0, 2.5)
    score = round(sum(b.values()), 1)

    # ---- signals & red flags ----
    sig, red = [], []
    if roe is not None:
        sig.append(f"ROE {roe:.1f}% (5y avg {m['roe_5y_avg_pct']}%), ROCE {m['roce_pct']}%")
    sig.append(
        f"3y CAGR: sales {m['sales_cagr_3y']}%, profit {m['profit_cagr_3y']}%, EPS {m['eps_cagr_3y']}%; "
        f"last quarter ({m['last_quarter']}) profit YoY {m['profit_yoy_last_q']}%"
    )
    if m.get("cagr_5y_base_period") == "Mar 2021":
        sig.append(
            "note: 5y CAGR starts from Mar 2021 (FY21 COVID-affected base); "
            "judge growth trend on 3y CAGR and recent quarters"
        )
    if m["pe"]:
        if m.get("median_pe_5y") is not None:
            sig.append(f"P/E {m['pe']} vs 5y median {m['median_pe_5y']} (percentile {m.get('pe_percentile_5y')})")
        else:
            sig.append(f"P/E {m['pe']} (5y P/E history unavailable)")
    if m.get("promoter_pct") is not None:
        sig.append(f"promoter holding {m['promoter_pct']}% (4q change {pc} pp), pledged {m.get('promoter_pledged_pct')}%")
    if fin:
        sig.append(f"GNPA {m.get('gross_npa_pct')}%, NNPA {m.get('net_npa_pct')}%, ROA {m.get('roa_pct')}%")
    else:
        sig.append(
            f"D/E {m.get('debt_to_equity')}, interest cover {m.get('interest_cover')}, "
            f"OCF/PAT 3y {m.get('ocf_to_pat_3y')}, FCF/PAT 3y {m.get('fcf_to_pat_3y')}, "
            f"FCF yield {m.get('fcf_yield_pct')}%"
        )
    if (m.get("promoter_pledged_pct") or 0) > 0:
        red.append(f"promoter pledge {m['promoter_pledged_pct']}% of promoter holding")
    if pc is not None and pc < -2:
        red.append(f"promoter stake fell {pc} pp over 4 quarters")
    if m.get("ocf_3y_cr") is not None and m["ocf_3y_cr"] < 0:
        red.append("negative cumulative 3-year operating cash flow")
    if m.get("ocf_to_pat_3y") is not None and m["ocf_to_pat_3y"] < 0.5:
        red.append(f"weak cash conversion (OCF/PAT {m['ocf_to_pat_3y']})")
    if m["profit_yoy_last_q"] is not None and m["profit_yoy_last_q"] < -15:
        red.append(f"profit fell {m['profit_yoy_last_q']}% YoY last quarter")
    if bv is not None and bv <= 0:
        red.append(f"negative book value (Rs {bv:g}/share; eroded net worth)")
    red += forensic_red
    if fin and (m.get("gross_npa_pct") or 0) > 4:
        red.append(f"high gross NPA {m['gross_npa_pct']}%")

    m["screener_pros"] = fund.get("pros", [])[:5]
    m["screener_cons"] = fund.get("cons", [])[:5]
    m["is_financial"] = fin
    return Facts(dimension="fundamental", score=score, score_breakdown=b, metrics=m, signals=sig,
                 red_flags=red, data_gaps=gaps)
