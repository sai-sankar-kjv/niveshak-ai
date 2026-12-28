# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Forensic accounting checks on Screener-style statements (crore units).

Catches what multi-year averages hide: a collapse in latest-year cash conversion, rising net debt,
working-capital build-up, earnings propped up by other income, and large contingent liabilities.
Lenders are skipped (their balance sheets work differently)."""

from __future__ import annotations

import re

import pandas as pd

from niveshak.analytics.technicals import num


def _row(df: pd.DataFrame | None, *labels: str) -> pd.Series | None:
    if df is None or df.empty:
        return None
    for lab in labels:
        if lab in df.index:
            return pd.to_numeric(df.loc[lab], errors="coerce")
    return None


def _annual(s: pd.Series | None) -> pd.Series | None:
    return None if s is None else s[[c for c in s.index if c != "TTM"]].dropna()


def _contingent_cr(cons: list[str]) -> float | None:
    for c in cons:
        m = re.search(r"contingent liabilities of Rs\.?\s*([\d,]+(?:\.\d+)?)\s*Cr", c, re.I)
        if m:
            return float(m.group(1).replace(",", ""))
    return None


def analyze(fund: dict, cfg: dict | None = None) -> tuple[dict, list[str], list[str]]:
    """Returns (metrics, red_flags, severe_flags). severe_flags drive the cash-quality gate."""
    cfg = cfg or {}
    t = fund.get("tables", {})
    pl, bs, cf, ratios = t.get("profit_loss"), t.get("balance_sheet"), t.get("cash_flow"), t.get("ratios")
    m: dict = {}
    red: list[str] = []
    severe: list[str] = []

    # 1. Latest-year cash conversion (also catch loss-makers burning operating cash)
    ocf = _annual(_row(cf, "Cash from Operating Activity"))
    pat = _annual(_row(pl, "Net Profit"))
    if ocf is not None and pat is not None and len(ocf) and len(pat):
        year = ocf.index[-1]
        if year in pat.index and pat[year] > 0:
            ratio = ocf[year] / pat[year]
            m["ocf_to_pat_latest"] = num(ratio)
            m["ocf_to_pat_latest_year"] = year
            if ratio < cfg.get("min_ocf_to_pat_latest", 0.5):
                red.append(f"weak latest-year cash conversion: OCF/PAT {ratio:.2f} in {year}")
                if ratio < cfg.get("severe_ocf_to_pat_latest", 0.3):
                    severe.append(f"OCF/PAT {ratio:.2f} in {year}")
        elif year in pat.index and pat[year] <= 0 and ocf[year] < 0:
            m["ocf_latest_cr"] = num(ocf[year], 0)
            m["ocf_to_pat_latest_year"] = year
            red.append(f"negative latest-year operating cash flow (Rs {ocf[year]:,.0f} Cr) with net loss in {year}")
            severe.append(f"cash burn Rs {ocf[year]:,.0f} Cr in {year}")

    # 2. Net debt level and trend (borrowings minus cash), incl. latest half-year balance sheet.
    # Require Cash Equivalents on BOTH compared periods so a missing schedule column never fakes zero cash.
    borrow = _row(bs, "Borrowings", "Borrowing")
    cash = _row(t.get("other_assets"), "Cash Equivalents")
    equity = None
    if bs is not None and {"Equity Capital", "Reserves"} <= set(bs.index):
        equity = pd.to_numeric(bs.loc["Equity Capital"], errors="coerce") + pd.to_numeric(bs.loc["Reserves"], errors="coerce")
    if borrow is not None:
        bcols = [c for c in borrow.index if pd.notna(borrow[c])]
        if cash is not None:
            cols = [c for c in bcols if c in cash.index and pd.notna(cash[c])]
            nd = pd.Series({c: float(borrow[c] - cash[c]) for c in cols})
            metric_label = "net debt"
        else:
            nd = pd.Series(dtype=float)
            metric_label = "gross borrowings"
        if len(nd) >= 2:
            prev, last = nd.iloc[-2], nd.iloc[-1]
            m["net_debt_cr"] = num(last, 0)
            m["net_debt_prev_cr"] = num(prev, 0)
            m["net_debt_period"] = f"{nd.index[-2]} -> {nd.index[-1]}"
            if equity is not None and nd.index[-1] in equity.index and equity[nd.index[-1]] > 0:
                m["net_debt_to_equity"] = num(last / equity[nd.index[-1]])
            rise = last - prev
            min_cr = cfg.get("min_net_debt_rise_cr", 500)
            if last > 0 and rise > min_cr and (prev <= 0 or rise / prev > cfg.get("max_net_debt_rise_pct", 20) / 100):
                pct = f"{rise / prev * 100:.0f}%" if prev > 0 else "from net cash"
                red.append(f"{metric_label} rose {pct} (Rs {prev:,.0f} Cr -> Rs {last:,.0f} Cr, {m['net_debt_period']})")
                severe.append(f"{metric_label} up {pct}")

    # 3. Working-capital build-up (cash conversion cycle / working capital days vs 3 years earlier)
    for label in ("Cash Conversion Cycle", "Working Capital Days"):
        wc = _annual(_row(ratios, label))
        if wc is not None and len(wc) >= 4:
            p_prev, p_last = wc.index[-4], wc.index[-1]
            delta = wc.iloc[-1] - wc.iloc[-4]
            m["working_capital_metric"] = label
            m["working_capital_days"] = num(wc.iloc[-1], 0)
            m["working_capital_days_change_3y"] = num(delta, 0)
            parts: list[str] = []
            if label == "Cash Conversion Cycle":
                for row_lbl, m_key, short in (
                    ("Debtor Days", "debtor_days_change_3y", "debtors"),
                    ("Inventory Days", "inventory_days_change_3y", "inventory"),
                    ("Days Payable", "payable_days_change_3y", "payables"),
                ):
                    comp = _annual(_row(ratios, row_lbl))
                    if comp is not None and p_prev in comp.index and p_last in comp.index:
                        cd = float(comp[p_last] - comp[p_prev])
                        m[m_key] = num(cd, 0)
                        parts.append(f"{short} {cd:+.0f}d")
            if delta > cfg.get("max_wc_days_rise_3y", 30):
                detail = f"now {wc.iloc[-1]:.0f}; {', '.join(parts)}" if parts else f"now {wc.iloc[-1]:.0f}"
                red.append(f"{label.lower()} up {delta:.0f} days over 3 years ({detail})")
            break

    # 4. Earnings quality: other income share of profit before tax (TTM)
    oi, pbt = _row(pl, "Other Income"), _row(pl, "Profit before tax")
    if oi is not None and pbt is not None and "TTM" in oi.index and "TTM" in pbt.index and pbt["TTM"] > 0:
        share = oi["TTM"] / pbt["TTM"] * 100
        m["other_income_pct_pbt"] = num(share, 1)
        if share > cfg.get("max_other_income_pct_pbt", 30):
            red.append(f"other income is {share:.0f}% of pre-tax profit (earnings quality)")

    # 5. Contingent liabilities vs net worth
    cl = _contingent_cr(fund.get("cons", []))
    if cl is not None:
        m["contingent_liabilities_cr"] = num(cl, 0)
        if equity is not None and equity.dropna().size and equity.dropna().iloc[-1] > 0:
            ratio = cl / equity.dropna().iloc[-1] * 100
            m["contingent_pct_networth"] = num(ratio, 0)
            if ratio > cfg.get("max_contingent_pct_networth", 50):
                red.append(f"contingent liabilities Rs {cl:,.0f} Cr = {ratio:.0f}% of net worth")
    if any("capitaliz" in c.lower() and "interest" in c.lower() for c in fund.get("cons", [])):
        red.append("company may be capitalising interest cost (Screener)")
    m["forensic_red_flags"] = len(red)
    return m, red, severe
