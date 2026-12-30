import pytest

from niveshak.analytics import macro, risk
from niveshak.config import get_settings
from niveshak.models import Facts, Rating

S = {**get_settings(), "ratings": {**get_settings()["ratings"], "mode": "legacy"}}
V2 = {**get_settings(), "ratings": {**get_settings()["ratings"], "mode": "momentum_v2", "momentum_pct_min": 80}}


def facts(f_score=85, t_score=80, m_score=70, **over):
    fm = {"promoter_pledged_pct": 0.0, "ocf_3y_cr": 1000, "debt_to_equity": 0.2, "interest_cover": 20,
          "eps_ttm": 100.0, "eps_cagr_3y": 15.0, "pe": 20.0, "median_pe_5y": 25.0, "pe_p75_5y": 30.0}
    tm = {"price": 2000.0, "trend_stage": 2, "sma50": 1900.0, "sma200": 1800.0, "swing_low_weekly": 1850.0,
          "atr_weekly": 60.0, "high_52w": 2400.0, "resistance_levels": [2400.0], "avg_traded_value_cr_20d": 50.0,
          "entry_zone": [1940.0, 2000.0]}
    mm = {"adverse_events": []}
    for k, v in over.items():
        for d in (fm, tm, mm):
            if k in d:
                d[k] = v
    return {
        "fundamental": Facts(dimension="fundamental", score=f_score, metrics=fm),
        "technical": Facts(dimension="technical", score=t_score, metrics=tm),
        "macro_news": Facts(dimension="macro_news", score=m_score, metrics=mm),
    }


def test_strong_setup_is_buy_with_position():
    p = risk.decide(facts(), {}, S, 1_000_000)
    assert p.rating == Rating.BUY
    assert p.stop < p.entry < p.target_zone[0]
    assert p.reward_risk >= 2
    assert p.position.qty > 0 and p.position.pct_capital <= S["risk"]["max_position_pct"]
    assert 3 <= p.horizon_months[0] <= p.horizon_months[1] <= 24


def test_pledge_gate_vetoes():
    p = risk.decide(facts(promoter_pledged_pct=35.0), {}, S, 1_000_000)
    assert p.rating == Rating.AVOID and p.position is None


def test_stage4_caps_at_watchlist():
    p = risk.decide(facts(trend_stage=4), {}, S, 1_000_000)
    assert p.rating == Rating.WATCHLIST


def test_llm_adjustment_is_bounded():
    _, comps = risk.composite_score(facts(), S["weights"], {"fundamental": 50}, 5)
    assert comps["fundamental"] == 90


def test_stop_within_bounds():
    stop, _ = risk.stop_loss(100.0, {"sma200": 99.0, "swing_low_weekly": 98.0, "atr_weekly": 0.5}, S["risk"])
    assert stop == pytest.approx(100 * (1 - S["risk"]["min_stop_pct"] / 100))
    stop, _ = risk.stop_loss(100.0, {"sma200": 40.0}, S["risk"])
    assert stop == pytest.approx(100 * (1 - S["risk"]["max_stop_pct"] / 100))


def test_sizing_respects_risk_and_caps():
    rc = dict(S["risk"], risk_per_position_pct=1.0, max_position_pct=10, max_sector_pct=25)
    pos = risk.size_position(100, 90, rc, 1_000_000, 0, True)
    assert pos.qty == 1000 and pos.risk_amount == pytest.approx(10000)  # 10% cap binds exactly
    pos = risk.size_position(100, 98, rc, 1_000_000, 240_000, True)
    assert pos.amount <= 10_000  # sector room is only Rs 10,000


def test_expensive_stock_without_upside_has_no_target():
    tz, note = risk.target_zone(2000, {"eps_ttm": 40, "eps_cagr_3y": 5, "pe": 50, "median_pe_5y": 30},
                                {"high_52w": 2050, "resistance_levels": []})
    assert tz is None and "stretched" in note


@pytest.mark.parametrize("title,impact,adverse", [
    ("Resignation of Statutory Auditor", -2, True),
    # real NSE filings that must NOT veto (Dec 2026 Nifty 200 scan)
    ("Allotment of Securities: Allotment of Equity Shares pursuant to Scheme of Amalgamation between Sesa Care and Dabur "
     "under Sections 230-232 approved by NCLT", 0, False),
    ("Updates: Samvardhana Motherson has voluntarily submitted a disclosure on receipt of rescission notice on penalty",
     0, False),
    ("News Verification: The Exchange has sought clarification from Yes Bank with respect to news of 32 crore cyber fraud",
     0, False),
    ("Fraud/Default/Arrest: Bank Of India has informed the Exchange about Fraud/Default/Arrest", -1, False),
    ("Corporate Insolvency Resolution Process: Polycab informed about the order passed by NCLAT setting aside the order",
     0, False),
    ("Action(s) taken or orders passed: Dr. Reddy's has informed the Exchange about imposition of penalty", -1, False),
    ("General Updates: Resignation of Statutory Auditors of a material wholly owned subsidiary", -1, False),
    ("Action(s) taken or orders passed: Disclosure under Regulation 30 regarding Settlement order passed by SEBI",
     -1, False),
    # genuine governance events
    ("Default in payment of interest on non-convertible debentures", -2, True),
    ("Intimation of arrest of the Managing Director by Enforcement Directorate", -2, True),
    ("Order passed by SEBI restraining the promoters", -2, True),
    ("Company bags order worth Rs 500 crore", 1, False),
    ("Receipt of purchase order worth Rs 250 crore for transformers", 1, False),
    ("Pendency of Litigation(s)/dispute(s) or the outcome impacting the Company: Sai Life Sciences Limited has informed "
     "the Exchange about Receipt of Order from the Deputy Commissioner of Goods and Services Tax (GST), Telangana", -1, False),
    ("Disclosure of material issue: Sai Life Sciences Limited has informed regarding Receipt of Order from the Deputy "
     "Commissioner of Goods and Services Tax (GST), Telangana", -1, False),
    ("Board meeting intimation", 0, False),
    ("Credit rating upgrade by CRISIL", 1, False),
])
def test_event_classification(title, impact, adverse):
    assert macro.classify_event(title) == (impact, adverse)


def test_dedupe_announcements_collapses_same_day_duplicate_filings():
    from datetime import datetime

    from niveshak.models import NewsItem

    a1 = NewsItem(
        title=(
            "Pendency of Litigation(s)/dispute(s): Sai Life Sciences Limited has informed the Exchange "
            "about Receipt of Order from the Deputy Commissioner of GST, Telangana"
        ),
        published=datetime(2026, 12, 11, 16, 8),
    )
    a2 = NewsItem(
        title=(
            "Disclosure of material issue: Sai Life Sciences Limited has informed regarding "
            "Receipt of Order from the Deputy Commissioner of GST, Telangana"
        ),
        published=datetime(2026, 12, 11, 16, 6),
    )
    a3 = NewsItem(
        title="Commencement of commercial production/operations: Company started Unit IV",
        published=datetime(2026, 12, 1, 15, 0),
    )
    deduped = macro.dedupe_announcements([a1, a2, a3])
    assert len(deduped) == 2 and deduped[0] is a1 and deduped[1] is a3


def test_nearby_52w_high_is_not_used_as_target():
    fm = {"eps_ttm": 50, "eps_cagr_3y": 20, "pe": 30, "median_pe_5y": 40, "pe_p75_5y": 45}
    tz, _ = risk.target_zone(1260, fm, {"high_52w": 1340, "resistance_levels": [1340]})
    assert tz[0] > 1340  # fair value, not the 52-week high 6% away


# ---------------- momentum_v2 ----------------
def v2facts(mom_pct=90.0, rs=5.0, **over):
    f = facts(**over)
    f["technical"].metrics.update(momentum_pct_rank=mom_pct, mansfield_rs=rs)
    return f


def test_v2_momentum_leader_is_buy_now():
    p = risk.decide(v2facts(), {}, V2, 1_000_000)
    assert p.rating == Rating.BUY and p.entry_zone[1] == 2000.0 and p.position.qty > 0
    assert p.horizon_months == (6, 12)


@pytest.mark.parametrize("kw", [{"mom_pct": 70.0}, {"rs": -1.0}, {"mom_pct": None}])
def test_v2_without_momentum_is_watchlist(kw):
    assert risk.decide(v2facts(**kw), {}, V2, 1_000_000).rating == Rating.WATCHLIST


def test_v2_governance_veto_is_avoid():
    assert risk.decide(v2facts(promoter_pledged_pct=35.0), {}, V2, 1_000_000).rating == Rating.AVOID


def test_v2_financial_gate_is_flag_halving_size():
    full = risk.decide(v2facts(), {}, V2, 1_000_000).position
    p = risk.decide(v2facts(debt_to_equity=3.0), {}, V2, 1_000_000)
    assert p.rating == Rating.BUY and p.position.qty == full.qty // 2 and "halved" in p.position.note
    assert any(g.name == "Leverage" and g.effect == "flag" and not g.passed for g in p.gates)


def test_v2_illiquid_is_capped():
    assert risk.decide(v2facts(avg_traded_value_cr_20d=0.5), {}, V2, 1_000_000).rating == Rating.WATCHLIST


def test_governance_gates_fail_closed_and_surveillance_caps_buy():
    # Missing pledge or missing exchange announcements cap BUY at WATCHLIST (never pass silently).
    p_no_pledge = risk.decide(v2facts(promoter_pledged_pct=None), {}, V2, 1_000_000)
    assert p_no_pledge.rating == Rating.WATCHLIST
    f_no_ann = v2facts()
    f_no_ann["macro_news"].metrics["announcements_missing"] = True
    assert risk.decide(f_no_ann, {}, V2, 1_000_000).rating == Rating.WATCHLIST
    f_be = v2facts()
    f_be["technical"].metrics["trading_series"] = "BE"
    assert risk.decide(f_be, {}, V2, 1_000_000).rating == Rating.WATCHLIST
    # Multiple data warnings lower confidence to low.
    assert risk.decide(v2facts(), {}, V2, 1_000_000, data_warnings=3).confidence == "low"
    # Demerger EPS/PE mismatch (VAML) does not blow up target_zone.
    tz, _ = risk.target_zone(344.0, {"eps_ttm": 1_197_957.0, "eps_cagr_3y": 15.0, "pe": 9.0, "median_pe_5y": 15.0}, {})
    assert tz is not None and tz[0] < 1000.0
    # Clarification on SEBI restraining order still vetoes.
    assert macro.classify_event("Clarification regarding SEBI order passed restraining promoters") == (-2, True)


def test_interest_cover_gate_exempts_net_cash_low_debt_but_flags_levered_or_net_debt():
    # Net cash + low D/E (e.g. lease-only liabilities) -> Interest cover gate passes
    f_nc = v2facts(debt_to_equity=0.07, interest_cover=-28.2)
    f_nc["fundamental"].metrics["net_debt_cr"] = -372.0
    g_nc = [g for g in risk.evaluate_gates(f_nc["fundamental"], f_nc["technical"], f_nc["macro_news"], S["gates"])
            if g.name == "Interest cover"][0]
    assert g_nc.passed and "net cash" in g_nc.detail

    # High gross D/E (> 0.2) even if net cash -> still fails Interest cover gate
    f_lev = v2facts(debt_to_equity=0.5, interest_cover=-5.0)
    f_lev["fundamental"].metrics["net_debt_cr"] = -100.0
    g_lev = [g for g in risk.evaluate_gates(f_lev["fundamental"], f_lev["technical"], f_lev["macro_news"], S["gates"])
             if g.name == "Interest cover"][0]
    assert not g_lev.passed

    # Positive net debt with low D/E -> still fails Interest cover gate
    f_nd = v2facts(debt_to_equity=0.1, interest_cover=-5.0)
    f_nd["fundamental"].metrics["net_debt_cr"] = 50.0
    g_nd = [g for g in risk.evaluate_gates(f_nd["fundamental"], f_nd["technical"], f_nd["macro_news"], S["gates"])
            if g.name == "Interest cover"][0]
    assert not g_nd.passed


def test_macro_event_signal_truncates_on_word_boundary():
    from datetime import datetime

    from niveshak.models import Instrument, NewsItem

    long_ann = NewsItem(
        title=(
            "Action(s) taken or orders passed: Urban Company Limited has informed the Exchange about "
            "Disclosure under Regulation 30 of the SEBI (Listing Obligations and Disclosure Requirements) Regulations, 2015"
        ),
        published=datetime(2026, 12, 1, 12, 0),
        kind="announcement",
    )
    mf = macro.analyze(
        Instrument(symbol="URBANCO", industry="Consumer Services"),
        None, None, {}, {}, [long_ann], [], now=datetime(2026, 12, 28, 12, 0),
    )
    ev_sig = [s for s in mf.signals if s.startswith("event:")][0]
    assert "…" in ev_sig and "(Listing (" not in ev_sig


_REG30 = "General Updates: {} has informed the Exchange about Disclosure under Regulation 30 of SEBI (LODR) Regulations"
_PDF = "https://nsearchives.nseindia.com/corporate/"


def test_security_incident_detector_reads_titles_and_pdf_names_but_not_denials_or_vendor_releases():
    from niveshak.models import NewsItem

    def hit(title, url=None):
        return macro.is_security_incident(NewsItem(title=title, url=url))

    generic = _REG30.format("Maruti Suzuki India Limited")
    for name in ("MARUTI_19072024_Intimationof_Cyberattack_signed.pdf", "BANK_CyberBreachIncident.pdf",
                 "BANK_Letter%20to%20SE_Cyber%20breach.pdf", "BANK_ITSecurityIncident.pdf"):
        assert hit(generic, _PDF + name), name
    assert not hit(generic, _PDF + "BANK_Trading_window.pdf")
    # Only PDF attachments are read, not article slugs.
    assert not hit("Bank shares flat", "https://news.example/bank-cyber-attack-history")

    for title in (
        "Disclosure with respect to cyber incident", "Company hit by cyberattack", "Intimation of cyber-attack",
        "Intimation of cyber security incident", "Hackers dupe company of Rs 2 crore",
        "Bank hit by cyber attack; no leak of customer data", "Bank denies negligence after Rs 92 crore cyber fraud",
        "Company reports ransomware attack, says no breach of client data",
        "Bank denies customer data leak after cyber attack",
        "Company denies data breach following ransomware attack",
        "Bank denies customer data compromise amid malware incident",
    ):
        assert hit(title), title
    for title in (
        "YES Bank denies 32 crore cyber fraud report, says no government accounts affected",
        "Clarification on False Data Breach Allegations",
        "TCS Launches Threat Management Centers to Protect Customers from Cyber Attacks",
        "Value at risk from a Data Breach, Finds Infosys-Interbrand Study",
        "Cybersecurity business grows", "Credit security update", "Company wins annual hackathon",
    ):
        assert not hit(title), title


def test_security_incidents_keep_the_naming_pdf_and_become_a_memo_warning_without_changing_the_score():
    from datetime import datetime

    from niveshak.data.providers.news import names_company
    from niveshak.models import Instrument, NewsItem

    title = _REG30.format("Sample Bank")
    day = datetime(2026, 12, 19, 14, 0)
    anns = [  # same title, same day: dedupe_announcements keeps only the first
        NewsItem(title=title, url=_PDF + "SB_Newspaper.pdf", published=day, kind="announcement"),
        NewsItem(title=title, url=_PDF + "SB_Cyber_breach_incident.pdf", published=day, kind="announcement"),
    ]
    assert len(macro.dedupe_announcements(anns)) == 1
    inst = Instrument(symbol="SAMPLEBANK", industry="Financial Services")
    args = (inst, None, None, {}, {}, anns, [])
    now = datetime(2026, 12, 28, 12, 0)
    off = macro.analyze(*args, now=now)
    on = macro.analyze(*args, now=now, incident_lookback_days=30)
    assert on.score == off.score and on.score_breakdown == off.score_breakdown
    assert "security_incident_date" not in off.metrics and not off.red_flags
    assert on.metrics["security_incident_date"] == "2026-12-19" and on.metrics["security_incident_count"] == 1
    assert "cyber breach" in on.red_flags[0]
    assert "security_incident_date" not in macro.analyze(*args, now=datetime(2027, 2, 1), incident_lookback_days=30).metrics
    # Headlines mentioning the BSE are about other companies.
    news = [NewsItem(title="Sample informs BSE of cyber incident", published=day)]
    assert not macro.security_incidents([], news, symbol="BSE", now=now)

    assert not names_company("Bank of India reports cyber fraud", "Bank of Maharashtra", "MAHABANK")
    assert names_company("Bank of Maharashtra shares fall", "Bank of Maharashtra", "MAHABANK")
    assert names_company("Divi\u2019s Laboratories rallies", "Divi's Laboratories Ltd.", "DIVISLAB")
    assert names_company("Apar Industries wins order", "Apar Industries Ltd.", "APARINDS")
    # Leading "The " and "<Word> Bank of India" must not generate generic prefixes like "the new" / "central bank".
    assert not names_company("RBI issues the new cyber rules", "The New India Assurance Company Ltd.", "NIACL")
    assert names_company("New India Assurance posts profit", "The New India Assurance Company Ltd.", "NIACL")
    assert not names_company("The central bank warns on inflation", "Central Bank of India", "CENTRALBK")
    assert not names_company("State Bank of Pakistan raises rates", "State Bank of India", "SBIN")
    assert names_company("Ramco Cements shares rise", "The Ramco Cements Ltd.", "RAMCOCEM")
    assert names_company("Union Bank shares fall", "Union Bank of India", "UNIONBANK")
