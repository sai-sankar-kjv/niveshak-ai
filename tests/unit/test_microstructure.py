from datetime import date

import pytest

from niveshak.analytics import risk
from niveshak.config import get_settings
from niveshak.data.providers import nse
from niveshak.models import Facts, Rating

V2 = {**get_settings(), "ratings": {**get_settings()["ratings"], "mode": "momentum_v2", "momentum_pct_min": 80}}


def _v2_facts(**tech_over):
    fm = {"promoter_pledged_pct": 0.0, "ocf_3y_cr": 1000, "debt_to_equity": 0.2, "interest_cover": 20,
          "eps_ttm": 100.0, "eps_cagr_3y": 15.0, "pe": 20.0, "median_pe_5y": 25.0}
    tm = {"price": 1000.0, "trend_stage": 2, "sma50": 950.0, "sma200": 900.0, "swing_low_weekly": 920.0,
          "atr_weekly": 30.0, "high_52w": 1200.0, "avg_traded_value_cr_20d": 50.0,
          "momentum_pct_rank": 92.0, "mansfield_rs": 8.0, **tech_over}
    mm = {"adverse_events": [], "announcements_missing": False}
    return {
        "fundamental": Facts(dimension="fundamental", score=80, metrics=fm),
        "technical": Facts(dimension="technical", score=80, metrics=tm),
        "macro_news": Facts(dimension="macro_news", score=70, metrics=mm),
    }


def test_parse_surveillance_combines_asm_gsm_esm():
    asm = {
        "longterm": {"data": [{"symbol": "FOO", "asmSurvIndicator": "Stage II"}]},
        "shortterm": {"data": [{"symbol": "BAR", "asmSurvIndicator": "Stage I"}]},
    }
    gsm = [{"symbol": "BAZ", "gsmStage": "Stage III"}]
    esm = [{"symbol": "BAR", "esmSurvIndicator": "Stage I"}]
    parsed = nse.parse_surveillance(asm, gsm, esm)
    assert parsed["FOO"]["asm_stage"] == "Stage II" and "LTASM Stage II" in parsed["FOO"]["flags"]
    assert parsed["BAR"]["asm_stage"] == "Stage I" and parsed["BAR"]["esm"] == "Stage I"
    assert parsed["BAZ"]["gsm"] == "Stage III"


def test_parse_price_bands_and_full_bhavcopy():
    bands = nse.parse_price_bands(
        "Symbol,Series,Security Name,Band,Remarks\n"
        "TCS,EQ,Tata Consultancy,No Band,-\n"
        "TINY,BE,Tiny Ltd,5,ASM\n"
        "BLANK,EQ,Blank Band,,\n"
    )
    assert bands["TCS"]["band"] is None and bands["TINY"]["band"] == 5.0 and bands["TINY"]["series"] == "BE"
    assert bands["BLANK"]["band"] is None and bands["BLANK"]["band_raw"] == "" and bands["BLANK"]["remarks"] == ""

    bf = nse.parse_full_bhavcopy(
        "SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, "
        "TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n"
        "TCS, EQ, 22-Dec-2026, 2500, 2510, 2540, 2505, 2533, 2533, 2520, 100000, 2520, 5000, 62000, 62.0\n"
        "BOND1, N1, 22-Dec-2026, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 100, 1, 1, -, -\n"
    )
    assert list(bf.index) == ["TCS"] and bf.loc["TCS", "deliv_pct"] == pytest.approx(62.0)


def test_parse_fii_dii_large_deals_and_corp_actions():
    fd = nse.parse_fii_dii([
        {"category": "DII", "date": "22-Dec-2026", "buyValue": "15436.64", "sellValue": "12105.2", "netValue": "3331.44"},
        {"category": "FII/FPI", "date": "22-Dec-2026", "buyValue": "11542.58", "sellValue": "14076.89", "netValue": "-2534.31"},
    ])
    assert fd["date"] == date(2026, 12, 22) and fd["fii_net_cr"] == -2534.31 and fd["dii_net_cr"] == 3331.44

    deals = nse.parse_large_deals(
        bulk_csv="Date,Symbol,Security Name,Client Name,Buy/Sell,Quantity Traded,Trade Price / Wght. Avg. Price,Remarks\n"
                 "22-DEC-2026,TCS,TCS Ltd,BIG FUND,BUY,100000,2500,-\n"
                 "22-DEC-2026,BLANKQTY,Blank Ltd,FUND,BUY,,100,-\n"
    )
    assert len(deals) == 2 and deals[0]["symbol"] == "TCS" and deals[0]["value_cr"] == 25.0
    assert deals[1]["symbol"] == "BLANKQTY" and deals[1]["qty"] == 0 and deals[1]["value_cr"] is None

    ca = nse.parse_corporate_actions(
        [{"exDate": "05-Jan-2027", "subject": "Interim Dividend - Rs 10 Per Share"},
         {"exDate": "05-Jan-2020", "subject": "Old Dividend"}],
        today=date(2026, 12, 23),
    )
    assert len(ca) == 1 and ca[0]["ex_date"] == date(2027, 1, 5)


def test_ipo_lockin_status_flags_upcoming_cliff():
    # Listed 165 days ago -> 180-day pre-IPO lock-in expires in 15 days (within 21d cliff window)
    st = nse.ipo_lockin_status(date(2026, 7, 11), today=date(2026, 12, 23), cliff_window_days=21)
    assert st["ipo_lockin_cliff"] and st["next_ipo_lockin_label"] == "pre-IPO 6m" and st["next_ipo_lockin_days"] == 15
    old = nse.ipo_lockin_status(date(2015, 1, 1), today=date(2026, 12, 23))
    assert not old["ipo_lockin_cliff"]


def test_microstructure_gates_cap_or_halve_positions():
    # 5% circuit band or ASM Stage II / GSM caps BUY to WATCHLIST
    assert risk.decide(_v2_facts(circuit_band_pct=5.0), {}, V2, 1_000_000).rating == Rating.WATCHLIST
    assert risk.decide(
        _v2_facts(surveillance_flags=["LTASM Stage II"], asm_stage="Stage II"), {}, V2, 1_000_000
    ).rating == Rating.WATCHLIST
    assert risk.decide(
        _v2_facts(surveillance_flags=["LTASM Stage IV"], asm_stage="Stage IV"), {}, V2, 1_000_000
    ).rating == Rating.WATCHLIST
    # ASM Stage I and IPO lock-in cliff act as risk flags halving position size
    full_qty = risk.decide(_v2_facts(), {}, V2, 1_000_000).position.qty
    p_asm1 = risk.decide(_v2_facts(surveillance_flags=["STASM Stage I"], asm_stage="Stage I"), {}, V2, 1_000_000)
    p_ipo = risk.decide(
        _v2_facts(ipo_lockin_cliff=True, next_ipo_lockin_label="pre-IPO 6m", next_ipo_lockin_days=10), {}, V2, 1_000_000
    )
    assert p_asm1.rating == Rating.BUY and p_asm1.position.qty == full_qty // 2
    assert p_ipo.rating == Rating.BUY and p_ipo.position.qty == full_qty // 2


def test_is_hard_surveillance_and_daily_history_logging(tmp_path, monkeypatch):
    from niveshak.data.cache import Store
    from niveshak.data.service import DataService

    # Stage I ASM alone is mild (warning / size flag); Stage II/III/IV, GSM, ESM are hard (critical / WATCHLIST cap)
    assert nse.is_hard_surveillance({"asm_stage": "Stage I", "flags": ["LTASM Stage I"]}) is False
    assert nse.is_hard_surveillance({"flags": ["STASM Stage I"]}) is False
    assert nse.is_hard_surveillance({"asm_stage": "Stage II", "flags": ["LTASM Stage II"]}) is True
    assert nse.is_hard_surveillance({"asm_stage": "Stage IV", "flags": ["LTASM Stage IV"]}) is True
    assert nse.is_hard_surveillance({"gsm": "Stage I", "flags": ["GSM Stage I"]}) is True
    assert nse.is_hard_surveillance({"asm_stage": "Stage I", "esm": "Stage I", "flags": ["STASM Stage I", "ESM Stage I"]}) is True

    # Stage IV beats Stage I when present in both longterm & shortterm ASM payloads
    combo = nse.parse_surveillance(
        {
            "shortterm": {"data": [{"symbol": "X", "asmSurvIndicator": "Stage I"}]},
            "longterm": {"data": [{"symbol": "X", "asmSurvIndicator": "Stage IV"}]},
        },
        None,
        None,
    )
    assert combo["X"]["asm_stage"] == "Stage IV" and nse.is_hard_surveillance(combo["X"]) is True

    # DataService.surveillance() logs daily snapshots into surveillance_history and supports PIT queries
    store = Store(f"sqlite:///{tmp_path / 'surv.db'}")
    ds = DataService(store=store)
    snap = {
        "LAURUSLABS": {"asm_stage": "Stage I", "asm_kind": "longterm", "gsm": None, "esm": None, "flags": ["LTASM Stage I"]},
        "BLISSGVS": {"asm_stage": "Stage IV", "asm_kind": "longterm", "gsm": None, "esm": None, "flags": ["LTASM Stage IV"]},
    }
    monkeypatch.setattr(nse, "surveillance", lambda _http: snap)
    env1 = ds.surveillance()
    assert env1.ok and not env1.stale and "LAURUSLABS" in env1.data

    # Second cached call does not duplicate rows
    env2 = ds.surveillance()
    assert env2.ok and "(cache)" in (env2.source or "")
    all_rows = ds.surveillance_events()
    assert len(all_rows) == 2
    laurus_rows = ds.surveillance_events("LAURUSLABS")
    assert len(laurus_rows) == 1 and laurus_rows[0]["asm_stage"] == "Stage I" and laurus_rows[0]["flags"] == "LTASM Stage I"

    # Point-in-time cutoff strictly excludes future snapshots
    d_old = date(2026, 12, 20)
    ds._record_surveillance_snapshot(d_old, {"OLDSTOCK": {"asm_stage": "Stage I", "flags": ["LTASM Stage I"]}})
    pit = ds.surveillance_events(as_of=d_old)
    assert [r["symbol"] for r in pit] == ["OLDSTOCK"]

