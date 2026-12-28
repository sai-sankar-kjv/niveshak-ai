import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from niveshak.data.providers import screener
from niveshak.models import Facts
from niveshak.research import agent as ragent
from niveshak.research import debate as rdebate
from niveshak.research import evidence as ev
from niveshak.research import valuation as val
from niveshak.research.documents import parse_documents
from niveshak.research.memory import snapshot, what_changed


@pytest.fixture
def lodha_store(fixtures):
    store = ev.EvidenceStore()
    ev.add_transcript(store, "Nov 2026", (fixtures / "lodha_concall_nov2026.txt").read_text(), "https://bse/x.pdf")
    store.add(ev.Evidence("F.fundamental.ocf_to_pat_latest", "fact", "fundamental ocf to pat latest = 0.28"))
    return store


# ---------------- evidence & documents ----------------
def test_transcript_search_finds_management_cash_flow_commentary(lodha_store):
    hits = lodha_store.search("operating cash flow collections", ("transcript",), k=3)
    assert hits and any("operating cash flow was about INR 27 billion" in h.text for h in hits)
    assert all(h.id.startswith("D.Nov2026.") for h in hits)


def test_chunks_are_bounded_and_overlap():
    text = ("Sentence number %d is here. " * 400) % tuple(range(400))
    parts = ev.chunk(text, size=500, overlap=80)
    assert all(len(p) <= 520 for p in parts) and len(parts) > 10


def test_parse_documents_and_peers(fixtures):
    html = (fixtures / "screener_LODHA.html").read_text()
    docs = parse_documents(html)
    assert docs["concalls"][0]["period"] == "Nov 2026" and docs["concalls"][0]["transcript"].endswith(".pdf")
    peers = screener.parse_peers(html)
    assert peers["group"] == "Residential real estate developers" and len(peers["rows"]) >= 5
    assert "Pre-sales" in peers["columns"] and "P/E" in peers["columns"]
    pc = val.peer_comparison(peers, "Lodha Developers Ltd.", "LODHA")
    assert pc["own_row"] == "Lodha Developers" and pc["metrics"]["P/E"]["own"] == 29.0


# ---------------- valuation ----------------
def test_reverse_dcf_recovers_growth():
    price = val.value_per_share(50, 0.20, 0.12, 0.12, 0.05)
    inp = val.ValuationInputs(price=price, eps=50, roe=0.20, growth=0.08, coe=0.12, terminal=0.05)
    assert val.reverse_dcf(inp) == pytest.approx(0.12, abs=1e-3)


def test_value_rises_with_growth_when_roe_exceeds_coe():
    assert val.value_per_share(50, 0.25, 0.15, 0.12, 0.05) > val.value_per_share(50, 0.25, 0.05, 0.12, 0.05)
    assert val.value_per_share(-1, 0.2, 0.1, 0.12, 0.05) is None
    assert val.value_per_share(50, 0.2, 0.1, 0.05, 0.06) is None  # coe <= terminal


def test_monte_carlo_is_reproducible():
    inp = val.ValuationInputs(price=1000, eps=50, roe=0.2, growth=0.12, coe=0.12, terminal=0.05)
    a, b = val.monte_carlo(inp, 500, 7), val.monte_carlo(inp, 500, 7)
    assert a == b and a["p10"] < a["p50"] < a["p90"]


def test_run_valuation_records_assumptions():
    idx = pd.bdate_range("2023-01-02", periods=800)
    rng = np.random.default_rng(0)
    bench = pd.DataFrame({"Close": 100 * np.cumprod(1 + rng.normal(0, 0.01, 800))}, index=idx)
    stock = pd.DataFrame({"Close": bench["Close"] * (1 + rng.normal(0, 0.005, 800))}, index=idx)
    cfg = {
        "risk_free_pct": 7.27,
        "risk_free_as_of": "2026-12-22",
        "equity_risk_premium_pct": 5.5,
        "terminal_growth_pct": 5.0,
        "max_growth_pct": 25,
        "monte_carlo_runs": 200,
        "monte_carlo_seed": 1,
    }
    out = val.run_valuation(
        {"eps_ttm": 50, "roe_pct": 20, "eps_cagr_3y": 12, "sales_cagr_3y": 10}, {"price": 900}, stock, bench, cfg
    )
    a = out["assumptions"]
    assert 0.8 < a["beta_3y_weekly_vs_nifty500"] < 1.2 and a["cost_of_equity_pct"] > 7.27
    assert out["reverse_dcf_implied_growth_pct"] is not None and out["market_expectation"]


def test_expectation_label_compounds_the_growth_gap():
    assert val.expectation_label(20.9, 16.6, 10) == "demanding"  # a 4.3 pp gap is ~44% more earnings in 10 years
    assert val.expectation_label(8.6, 5.8, 10) == "somewhat above history"
    assert val.expectation_label(10.0, 10.5, 10) == "in line with history"
    assert val.expectation_label(3.0, 12.0, 10) == "undemanding"


# ---------------- research agent ----------------
def test_agent_verifies_citations_and_repairs(lodha_store, monkeypatch):
    calls = []

    def fake(model, system, user, schema, *a, **k):
        calls.append(user)
        if len(calls) == 1:
            return schema(thought="check cash flow", action="search", args={"query": "operating cash flow", "kind": "transcript"})
        hit = lodha_store.search("operating cash flow", ("transcript",), 1)[0].id
        good = {
            "claim": "Management says operating cash flow was about INR 27 billion in the first half.",
            "evidence_ids": [hit],
            "type": "fact",
            "direction": "positive",
            "materiality": "high",
        }
        made_up = {
            "claim": "Net debt fell 40% to INR 12 billion.",
            "evidence_ids": [hit],
            "type": "fact",
            "direction": "positive",
            "materiality": "high",
        }
        unseen = {
            "claim": "Debt rose.",
            "evidence_ids": ["D.Nov2026.99"],
            "type": "risk",
            "direction": "negative",
            "materiality": "low",
        }
        findings = [good] if "failed verification" in user else [good, made_up, unseen]
        return schema(thought="done", action="finish", findings=findings, open_questions=["q"])

    monkeypatch.setattr(ragent, "complete_json", fake)
    res = ragent.run_research(lodha_store, "brief", "m", {}, {"max_steps": 3, "audit": False})
    assert res.llm_used and len(res.findings) == 1 and res.findings[0].claim.startswith("Management says")
    assert len(calls) == 3  # search, finish, repair


def test_audit_rejects_number_attached_to_wrong_metric(lodha_store, monkeypatch):
    hit = lodha_store.search("operating cash flow", ("transcript",), 1)[0].id
    right = ragent.Finding(
        claim="Management says operating cash flow was about INR 27 billion in the first half.",
        evidence_ids=[hit],
        type="fact",
        direction="positive",
        materiality="high",
    )
    wrong = right.model_copy(update={"claim": "Management says net debt was about INR 27 billion in the first half."})
    structured = right.model_copy(update={"evidence_ids": ["F.fundamental.roe_pct"]})
    lodha_store.add(ev.Evidence("F.fundamental.roe_pct", "fact", "fundamental roe pct = 27", "screener"))
    seen_by_auditor = []

    def fake(model, system, user, schema, *a, **k):
        assert schema is ragent.AuditOut and model == "deep"
        seen_by_auditor.append(user)
        return schema(checks=[{"n": 0, "supported": True}, {"n": 1, "supported": False, "reason": "27bn is OCF, not net debt"}])

    monkeypatch.setattr(ragent, "complete_json", fake)
    ok, bad = ragent.audit_findings([right, wrong, structured], lodha_store, "deep", {})
    assert ok == [right, structured] and bad[0]["reasons"] == ["audit: 27bn is OCF, not net debt"]
    assert "CLAIM 2" not in seen_by_auditor[0]  # findings citing only structured facts are not sent


def test_agent_opens_filing_attachments(monkeypatch):
    store = ev.EvidenceStore()
    store.add(
        ev.Evidence("A.20261030.1", "filing", "Investor Presentation Q2 FY27", "NSE filing", "2026-10-30", "https://x/p.pdf")
    )
    seen: set[str] = set()
    step = ragent.Step(action="read", args={"ids": ["A.20261030.1"]})
    out = ragent._tool(
        store, step, 5000, seen, lambda url: "Net debt stood at INR 52 billion at the end of the quarter. " * 120, set()
    )
    doc_ids = store.ids("document")
    assert "opened attachment" in out and len(doc_ids) > 3
    # Only the first 3 previewed passages are marked seen; later passages require explicit search/read.
    assert set(doc_ids[:3]) <= seen and doc_ids[-1] not in seen

    # Allows up to 4 PDFs per run (1 pre-indexed + 3 explicit opens), caps the 5th cleanly
    opened = {"A.20261030.1"}
    for n in range(2, 6):
        fid = f"A.2026110{n}.1"
        store.add(ev.Evidence(fid, "filing", f"Press Release {n}", "NSE filing", f"2026-11-0{n}", f"https://x/{n}.pdf"))
        msg, _ = ragent._open_filing(store, fid, lambda url: "Quarterly filing passage with numeric detail. " * 20, opened)
        if n <= 4:
            assert "opened attachment" in msg
        else:
            assert "attachment limit (4 PDFs per run) reached" in msg


def test_reverse_dcf_skips_when_roe_below_coe_and_guards_eps_mismatch():
    low_roe = val.ValuationInputs(price=120, eps=20, roe=0.09, growth=0.10, coe=0.128, terminal=0.065)
    assert val.reverse_dcf(low_roe) is None
    cfg = {
        "risk_free_pct": 7.27, "risk_free_as_of": "2026-12-22", "equity_risk_premium_pct": 5.5,
        "terminal_growth_pct": 6.5, "max_growth_pct": 25, "monte_carlo_runs": 100, "monte_carlo_seed": 1,
    }
    # VAML-style corporate-action EPS mismatch: raw EPS 1.2M vs price 344 and P/E 9.0
    v = val.run_valuation({"eps_ttm": 1_197_957.0, "pe": 9.0, "roe_pct": 20.0, "eps_cagr_3y": 12.0}, {"price": 344.0},
                          None, None, cfg)
    assert v["base_upside_pct"] < 500 and "derived from price" in v["assumptions"]["eps_source"]


def test_peer_comparison_prefers_exact_match_over_prefix_collision():
    peers = {
        "group": "NBFCs", "columns": ["P/E"],
        "rows": [
            {"name": "Bajaj Finserv", "values": {"P/E": {"value": 30.0}}},
            {"name": "Bajaj Finance", "values": {"P/E": {"value": 35.0}}},
            {"name": "Chola Invest", "values": {"P/E": {"value": 28.0}}},
            {"name": "Shriram Fin", "values": {"P/E": {"value": 15.0}}},
        ],
    }
    pc = val.peer_comparison(peers, "Bajaj Finance Ltd.", "BAJFINANCE")
    assert pc["own_row"] == "Bajaj Finance" and pc["metrics"]["P/E"]["own"] == 35.0


def test_audit_is_fail_closed_on_omitted_checks_and_pdf_raises_nodata(lodha_store, monkeypatch):
    from niveshak.data.router import NoData
    from niveshak.research.documents import pdf_text

    hit = lodha_store.ids("transcript")[0]
    f = ragent.Finding(claim="Cash flow discussed.", evidence_ids=[hit], type="fact", direction="neutral", materiality="low")
    monkeypatch.setattr(ragent, "complete_json", lambda *a, **k: ragent.AuditOut(checks=[]))
    ok, bad = ragent.audit_findings([f], lodha_store, "deep", {})
    assert ok == [] and bad and "omitted" in bad[0]["reasons"][0]
    with pytest.raises(NoData):
        pdf_text(b"<xml>not a pdf</xml>")


def test_closed_outcomes_reflect_into_company_memory():
    from niveshak.research.memory import closed_outcomes

    rows = [
        {"symbol": "TCS", "status": "closed", "rating": "BUY", "as_of": "2026-01-01", "exit_date": "2026-05-01",
         "exit_reason": "stop", "ret_pct": -11.2, "excess_pct": -14.5},
        {"symbol": "INFY", "status": "closed", "rating": "BUY", "as_of": "2026-01-01", "exit_date": "2026-05-01",
         "exit_reason": "target", "ret_pct": 22.0, "excess_pct": 15.0},
    ]
    out = closed_outcomes(rows, "TCS")
    assert len(out) == 1 and "stop" in out[0] and "-14.5 pp" in out[0]


def test_research_anti_loop_steers_to_primary_docs_and_warns_if_uninspected(lodha_store, monkeypatch):
    lodha_store.add(ev.Evidence("T.cash_flow.Operating", "table", "operating cash flow: 1000"))
    lodha_store.add(ev.Evidence("A.20261218.1", "filing", "Financial Results H1 FY27", "NSE", "2026-12-18", "https://x/r.pdf"))
    prompts = []

    def fake(model, system, user, schema, *a, **k):
        prompts.append(user)
        if len(prompts) <= 2:
            return schema(thought="check table", action="search", args={"query": "operating cash flow", "kind": "table"})
        return schema(thought="done", action="finish", findings=[])

    monkeypatch.setattr(ragent, "complete_json", fake)
    res = ragent.run_research(lodha_store, "summary", "m", {}, {"max_steps": 4, "audit": False})
    assert any("TOOL GUIDANCE" in p and "kind='transcript'" in p for p in prompts)
    assert any("primary sources" in w and "not inspected" in w for w in res.warnings)


def test_build_context_preindexes_latest_results_clarification_pdf(store):
    from datetime import datetime

    from niveshak.config import get_settings
    from niveshak.models import DataEnvelope, Instrument, NewsItem
    from niveshak.research.pipeline import build_context

    class FakeDS:
        def __init__(self, st):
            self.store = st

        def research_inputs(self, sym):
            return DataEnvelope(dataset="research_inputs", data={"documents": {}, "peers": {}})

        def transcript_text(self, url):
            return DataEnvelope(dataset="transcript", data="Trade receivables (8,571) Trade payables 6,011 " * 20)

    inst = Instrument(symbol="APOLLOHOSP", name="Apollo Hospitals", industry="Healthcare")
    ann = NewsItem(
        title="Reply to Clarification - Financial results",
        url="https://nsearchives.nseindia.in/corporate/x.pdf",
        published=datetime(2026, 12, 18, 15, 0),
        kind="announcement",
    )
    data = {
        "prices": DataEnvelope(dataset="prices", data=None),
        "benchmark": DataEnvelope(dataset="benchmark", data=None),
        "fundamentals": DataEnvelope(dataset="fundamentals", data=None),
        "announcements": DataEnvelope(dataset="announcements", data=[ann]),
        "news": DataEnvelope(dataset="news", data=[]),
    }
    facts = {
        "fundamental": Facts(dimension="fundamental", score=80, metrics={}),
        "technical": Facts(dimension="technical", score=80, metrics={"price": 9596.0}),
        "macro_news": Facts(dimension="macro_news", score=70, metrics={}),
    }
    ctx = build_context(inst, data, facts, FakeDS(store), get_settings(), with_documents=True)
    assert any(i.startswith("A.20261218.1.p") for i in ctx["store"].ids("document"))
    assert "PRE-INDEXED FILING PDF PASSAGES" in ctx["brief"]


def test_build_context_skips_non_results_board_outcome_and_agent_accepts_brief_filings(store, monkeypatch):
    from datetime import datetime

    from niveshak.config import get_settings
    from niveshak.models import DataEnvelope, Instrument, NewsItem
    from niveshak.research.pipeline import build_context

    fetched_urls: list[str] = []

    class FakeDS:
        def __init__(self, st):
            self.store = st

        def research_inputs(self, sym):
            return DataEnvelope(dataset="research_inputs", data={"documents": {}, "peers": {}})

        def transcript_text(self, url):
            fetched_urls.append(url)
            return DataEnvelope(dataset="transcript", data="Consolidated Cash Flow Statement Operating cash flow -99 Cr " * 20)

    inst = Instrument(symbol="URBANCO", name="Urban Company Ltd.", industry="Consumer Services")
    anns = [
        NewsItem(
            title="Allotment of Securities: allotment of 160256410 securities pursuant to QIP",
            url="https://nsearchives.nseindia.in/corporate/qip.pdf",
            published=datetime(2026, 11, 19, 23, 50),
            kind="announcement",
        ),
        NewsItem(
            title="Outcome of Board Meeting: Outcome of Board Meeting held on November 19, 2026.",
            url="https://nsearchives.nseindia.in/corporate/bm_ac.pdf",
            published=datetime(2026, 11, 19, 14, 49),
            kind="announcement",
        ),
        NewsItem(
            title="Outcome of Board Meeting: Approval for Financial Results for the Quarter ended September 30, 2026",
            url="https://nsearchives.nseindia.in/corporate/bm_results.pdf",
            published=datetime(2026, 10, 16, 16, 16),
            kind="announcement",
        ),
    ]
    data = {
        "prices": DataEnvelope(dataset="prices", data=None),
        "benchmark": DataEnvelope(dataset="benchmark", data=None),
        "fundamentals": DataEnvelope(dataset="fundamentals", data=None),
        "announcements": DataEnvelope(dataset="announcements", data=anns),
        "news": DataEnvelope(dataset="news", data=[]),
    }
    facts = {
        "fundamental": Facts(dimension="fundamental", score=48, metrics={}),
        "technical": Facts(dimension="technical", score=92, metrics={"price": 201.91}),
        "macro_news": Facts(dimension="macro_news", score=58, metrics={}),
    }
    ctx = build_context(inst, data, facts, FakeDS(store), get_settings(), with_documents=True)
    # Non-results Nov 19 board meeting PDF must NOT hijack the financial-results auto-index slot.
    assert fetched_urls == ["https://nsearchives.nseindia.in/corporate/bm_results.pdf"]
    assert any(i.startswith("A.20261016.1.p") for i in ctx["store"].ids("document"))

    # Filings already shown in LATEST FILINGS inside brief are marked seen for citation verification.
    monkeypatch.setattr(
        ragent,
        "complete_json",
        lambda model, system, user, schema, *a, **k: schema(
            thought="done",
            action="finish",
            findings=[
                {
                    "claim": "NSE filings report allotment of 160256410 securities pursuant to QIP.",
                    "evidence_ids": ["A.20261119.1"],
                    "type": "fact",
                    "direction": "neutral",
                    "materiality": "medium",
                }
            ],
        ),
    )
    res = ragent.run_research(ctx["store"], ctx["brief"], "m", {}, {"max_steps": 2, "audit": False})
    assert len(res.findings) == 1 and res.rejected == []


# ---------------- debate ----------------
def test_debate_drops_arguments_with_invalid_evidence(lodha_store, monkeypatch):
    good_id = lodha_store.ids("transcript")[0]

    def fake(model, system, user, schema, *a, **k):
        if schema is rdebate.SideOut:
            return schema(
                arguments=[
                    {"point": "Collections are strong.", "evidence_ids": [good_id]},
                    {"point": "Margins doubled.", "evidence_ids": ["X.1"]},
                ]
            )
        return schema(
            stronger_side="bear",
            thesis_robustness="moderate",
            swing_factor="cash conversion",
            what_would_change_mind=["OCF/PAT above 0.8"],
            human_review=True,
            human_review_reason="net debt mismatch",
        )

    monkeypatch.setattr(rdebate, "complete_json", fake)
    res = rdebate.run_debate(lodha_store, [good_id], "brief", "q", "d", {})
    assert len(res.bull) == 1 and len(res.bear) == 1 and len(res.dropped) == 2
    assert res.judge.human_review and res.judge.swing_factor == "cash conversion"


# ---------------- memory ----------------
def test_what_changed_reports_material_moves():
    facts = {
        "technical": Facts(dimension="technical", score=1, metrics={"price": 110.0, "momentum_pct_rank": 85}),
        "fundamental": Facts(dimension="fundamental", score=1, metrics={"roe_pct": 15.0, "last_quarter": "Dec 2026"}),
    }
    prev = {
        **snapshot(
            "WATCHLIST",
            {
                "technical": Facts(dimension="technical", score=1, metrics={"price": 100.0, "momentum_pct_rank": 60}),
                "fundamental": Facts(dimension="fundamental", score=1, metrics={"roe_pct": 14.5, "last_quarter": "Sep 2026"}),
            },
            "cash conversion",
            [],
            None,
        ),
        "as_of": str(date(2026, 9, 1)),
    }
    out = what_changed(prev, snapshot("BUY", facts, None, [], None), ["Order win worth Rs 500 crore"])
    text = " | ".join(out)
    assert "rating changed WATCHLIST -> BUY" in text and "momentum percentile: 60 -> 85" in text
    assert "ROE" not in text  # 0.5 pp is below the materiality threshold
    assert "latest reported quarter: Sep 2026 -> Dec 2026" in text and "1 new exchange filing" in text
    assert "previous swing factor to re-check: cash conversion" in text
    assert what_changed(None, {}) == []


def test_evidence_ids_render_with_source():
    e = ev.Evidence("V.reverse_dcf", "valuation", "price implies 12% growth", "Niveshak valuation", "2026-12-22")
    assert e.render().startswith("[V.reverse_dcf]") and "Niveshak valuation" in e.render()
    assert json.dumps(e.__dict__)
