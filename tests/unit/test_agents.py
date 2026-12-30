import json

import numpy as np
import pandas as pd
import pytest

from niveshak.agents import analysts, graph
from niveshak.agents.llm import LLMUnavailable, _extract_json
from niveshak.data.providers import screener
from niveshak.models import DataEnvelope, Facts, Instrument, NewsItem, Rating


def prices(start, end, n=500):
    idx = pd.bdate_range("2024-12-01", periods=n)
    c = pd.Series(np.linspace(start, end, n) * (1 + 0.01 * np.sin(np.arange(n) / 4)), index=idx)
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 5e6})


class FakeService:
    def __init__(self, fixtures):
        self.fund = screener.parse_company((fixtures / "screener_TCS.html").read_text())
        self.fund["valuation"] = screener.parse_pe_chart(json.loads((fixtures / "screener_pe_TCS.json").read_text()))

    def resolve(self, symbol):
        return Instrument(symbol=symbol, name="Test Co", industry="Information Technology", in_nifty500=True)

    def gather(self, inst, refresh=False):
        env = lambda k, d, src="fake": DataEnvelope(dataset=k, source=src, data=d)  # noqa: E731
        return {
            "prices": env("prices", prices(2000, 2600)),
            "benchmark": env("benchmark", prices(100, 110)),
            "sector_index": env("sector_index", prices(100, 115)),
            "fundamentals": env("fundamentals", self.fund),
            "shareholding": env("shareholding", pd.DataFrame({"promoter_pct": [72.0] * 6})),
            "pledge": env("pledge", {"promoter_pledged_pct": 0.0}),
            "announcements": env("announcements", [NewsItem(title="Company bags order worth Rs 900 crore", kind="announcement")]),
            "news": env("news", [NewsItem(title="Test Co shares rise"), NewsItem(title="Test Co wins mega deal")]),
            "macro": env("macro", {"rbi_change_bps": 50, "cpi_inflation_pct": 6.1}),
            "proxy_usdinr": DataEnvelope(dataset="proxy_usdinr", data=None, warnings=["down"]),
        }


@pytest.fixture
def pipeline(fixtures, tmp_path, monkeypatch):
    from niveshak.data.cache import Store

    monkeypatch.setitem(graph.get_settings(), "reports_dir", str(tmp_path / "reports"))
    svc = FakeService(fixtures)
    svc.store = Store(f"sqlite:///{tmp_path / 'store.db'}")
    return graph.Pipeline(service=svc, checkpoint_db=tmp_path / "ck.db")


def test_deterministic_pipeline_produces_complete_memo(pipeline, tmp_path):
    steps = []
    st = pipeline.run("TEST", llm=False, on_step=steps.append)
    m = st["memo"]
    assert {"fundamental_analyst", "technical_analyst", "macro_news_analyst", "risk_manager", "render"} <= set(steps)
    assert m.rating in Rating and m.thesis and m.monitoring_triggers and m.gates
    assert m.invalidation_price < m.price
    assert not m.llm_models and all(not r.llm_used for r in m.agent_reports.values())
    assert any("proxy_usdinr: UNAVAILABLE" in p for p in m.data_provenance)
    for ext in ("md", "html", "json"):
        assert list((tmp_path / "reports").rglob(f"TEST.{ext}"))
    assert "SEBI" in open(st["paths"]["html"]).read()


def test_llm_path_applies_bounded_adjustment_and_headline_impacts(pipeline, monkeypatch):
    def fake_complete(model, system, user, schema, *a, **k):
        if schema is analysts.RiskOut:
            return schema(thesis=["t"], bull_case=["b"], bear_case=["r"], monitoring_triggers=["m"])
        extra = {"headline_impacts": [{"index": 1, "impact": 2}]} if schema is analysts.MacroOut else {}
        return schema(
            stance="bullish", summary="ok", key_points=["ROE is 999999.5%"], score_adjustment=5, adjustment_reason="moat", **extra
        )

    monkeypatch.setattr(analysts, "complete_json", fake_complete)
    monkeypatch.setattr(pipeline, "use_llm", lambda requested: (True, ""))
    m = pipeline.run("TEST", llm=True)["memo"]
    assert all(r.llm_used for r in m.agent_reports.values())
    assert m.facts["macro_news"].metrics["news_impact_sum"] == 2
    assert m.score_components["fundamental"] == pytest.approx(min(100, m.facts["fundamental"].score + 5), abs=0.1)
    assert m.rating.value in ("BUY", "WATCHLIST", "AVOID")  # momentum_v2: LLM cannot move the rating
    assert any("unverified figures" in w and "999999.5" in w for w in m.warnings)
    assert m.thesis == ["t"] and len(m.llm_models) == 2


def test_research_and_debate_nodes_flow_into_memo(pipeline, fixtures, monkeypatch):
    from niveshak.research import agent as ragent
    from niveshak.research import debate as rdebate
    from niveshak.research.documents import parse_documents

    html = (fixtures / "screener_LODHA.html").read_text()
    concall = (fixtures / "lodha_concall_nov2026.txt").read_text()
    svc = pipeline.ds
    svc.research_inputs = lambda sym: DataEnvelope(
        dataset="research_inputs", data={"documents": parse_documents(html), "peers": screener.parse_peers(html)}
    )
    svc.transcript_text = lambda url: DataEnvelope(dataset="transcript", data=concall)
    steps = iter(
        [
            ragent.Step(action="search", args={"query": "operating cash flow guidance", "kind": "transcript"}),
            None,  # finish: built from the IDs the search actually returned
        ]
    )
    searched: list[str] = []
    real_tool = ragent._tool

    def spy_tool(store, step, budget, seen, *a):
        before = set(seen)
        out = real_tool(store, step, budget, seen, *a)
        searched.extend(i for i in seen - before if i.startswith("D."))
        return out

    def fake_complete(model, system, user, schema, *a, **k):
        if schema is ragent.Step:
            step = next(steps, None)
            return step or ragent.Step(
                action="finish",
                findings=[
                    ragent.Finding(
                        claim="Management discusses cash flow on the call",
                        evidence_ids=[searched[0]],
                        type="fact",
                        direction="neutral",
                        materiality="medium",
                    ),
                    ragent.Finding(
                        claim="Invented source", evidence_ids=["D.Never.1"], type="risk", direction="negative", materiality="high"
                    ),
                ],
            )
        if schema is ragent.AuditOut:
            return schema(checks=[{"n": 0, "supported": True}])
        if schema is rdebate.SideOut:
            return schema(
                arguments=[
                    {"point": "cash flow discussed", "evidence_ids": [searched[0]]},
                    {"point": "made up", "evidence_ids": ["X.nope"]},
                ]
            )
        if schema is rdebate.JudgeOut:
            return schema(
                stronger_side="bear",
                thesis_robustness="weak",
                swing_factor="cash conversion",
                what_would_change_mind=["OCF delivery"],
                human_review=True,
                human_review_reason="net debt definitions conflict",
            )
        return fake_analysts(model, system, user, schema)

    def fake_analysts(model, system, user, schema, *a, **k):
        if schema is analysts.RiskOut:
            return schema(thesis=["t"], bull_case=["b"], bear_case=["r"], monitoring_triggers=["m"])
        return schema(stance="neutral", summary="ok", key_points=["k"], score_adjustment=0, adjustment_reason="")

    monkeypatch.setattr(ragent, "_tool", spy_tool)
    for mod in (ragent, rdebate, analysts):
        monkeypatch.setattr(mod, "complete_json", fake_complete)
    monkeypatch.setattr(pipeline, "use_llm", lambda requested: (True, ""))
    steps_run: list[str] = []
    m = pipeline.run("TEST", llm=True, on_step=steps_run.append)["memo"]

    assert {"research", "debate"} <= set(steps_run)
    assert [f["evidence_ids"] for f in m.research["findings"]] == [[searched[0]]]
    assert m.research["rejected"][0]["evidence_ids"] == ["D.Never.1"]
    assert len(m.debate["bull"]) == 1 and m.debate["dropped"]
    assert m.human_review == "net debt definitions conflict" and m.confidence != "high"
    assert searched[0] in m.evidence_index and m.valuation and m.peers


def test_llm_failure_falls_back_to_template():
    f = Facts(dimension="technical", score=70, signals=["Stage 2"], red_flags=[])

    def boom(*a, **k):
        raise LLMUnavailable("timeout")

    orig = analysts.complete_json
    analysts.complete_json = boom
    try:
        rep, _ = analysts.run_analyst("technical", f, "m", True, {})
    finally:
        analysts.complete_json = orig
    assert not rep.llm_used and rep.stance.value == "bullish" and "template used" in rep.warnings[0]


def test_unverified_numbers_tolerates_rounding_and_small_counts():
    facts = {"pe": 16.74, "price": 2533.0}
    assert analysts.unverified_numbers(["P/E 16.7 and price Rs 2,533 over 3 quarters in 2026"], facts) == []
    assert analysts.unverified_numbers(["target 4100"], facts) == ["4100"]
    labels = "Score 76.4/100; Nifty 500 above its 200-DMA; 52-week high; Q3 FY27; RSI(14); 25th percentile; over 90 days"
    assert analysts.unverified_numbers([labels], {"score": 76.4}) == []
    nested = {"fundamental": Facts(dimension="fundamental", score=1, metrics={"roe_pct": 51.8})}
    assert analysts.unverified_numbers(["ROE 51.8%"], nested) == []
    cons = {"cons": ["Contingent liabilities of Rs.35,61,957 Cr."]}
    assert analysts.unverified_numbers(["contingent liabilities of Rs 35,61,957 crore"], cons) == []


def test_extract_json_handles_fences():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert _extract_json('Sure! {"a": 2} hope that helps') == {"a": 2}
    assert _extract_json('{"a": 3}\n{"a": 4}') == {"a": 3}


@pytest.mark.parametrize("model,merged", [("github_copilot/claude-sonnet-5.5", True), ("github_copilot/gpt-6-sol", False)])
def test_copilot_claude_gets_instructions_in_user_turn(monkeypatch, model, merged):
    import litellm
    from pydantic import BaseModel

    from niveshak.agents import llm

    class Out(BaseModel):
        a: int

    seen = {}

    def fake(**kw):
        seen["messages"] = kw["messages"]
        msg = type("M", (), {"content": '{"a": 1}'})
        return type("R", (), {"choices": [type("C", (), {"message": msg})]})

    monkeypatch.setattr(litellm, "completion", fake)
    monkeypatch.setattr(llm, "llm_ready", lambda m: (True, ""))
    assert llm.complete_json(model, "RULES", "question", Out).a == 1
    roles = [m["role"] for m in seen["messages"]]
    assert roles == (["user"] if merged else ["system", "user"])
    assert "RULES" in seen["messages"][0]["content"]


def test_self_repair_fixes_contradicted_claim(monkeypatch):
    tech = {"price": 2533.0, "sma50": 2489.7, "sma200": 2327.3, "sma200_slope_pct_month": -0.9, "trend_stage": 1}
    f = Facts(dimension="technical", score=70, metrics=tech)
    calls = []

    def fake(model, system, user, schema, *a, **k):
        calls.append(user)
        if "contradicts the facts" in user:
            return schema(stance="neutral", summary="Price is above both MAs; the 200-DMA is not yet rising.", key_points=[])
        return schema(stance="bullish", summary="Price is above its rising 200-DMA.", key_points=[])

    monkeypatch.setattr(analysts, "complete_json", fake)
    rep, _ = analysts.run_analyst("technical", f, "m", True, {}, tech=tech)
    assert len(calls) == 2 and rep.llm_used and rep.warnings == []
    assert "not yet rising" in rep.summary


def test_unrepaired_contradiction_is_reported(monkeypatch):
    tech = {"price": 2533.0, "sma200": 2327.3, "sma200_slope_pct_month": -0.9}
    f = Facts(dimension="technical", score=70, metrics=tech)

    def always_wrong(m, s, u, schema, *a, **k):
        return schema(stance="bullish", summary="Above its rising 200-DMA.", key_points=[])

    monkeypatch.setattr(analysts, "complete_json", always_wrong)
    rep, _ = analysts.run_analyst("technical", f, "m", True, {}, tech=tech)
    assert any("contradicted claims" in w for w in rep.warnings)


def test_unverified_numbers_catches_ratios_under_24_and_handles_negative_currency():
    src = {"roe_pct": 13.6, "pe": 16.7, "net_debt_cr": -2250.0, "price": 2533.0}
    fabricated = "ROE jumped to 23.9%, P/E fell to 8.4, OCF/PAT is 1.85, GNPA 0.4%, repo 4.25%."
    bad = analysts.unverified_numbers([fabricated], src)
    assert {"23.9", "8.4", "1.85", "0.4", "4.25"} <= set(bad)
    # Valid negative currency, trailing comma, and unsigned magnitudes of negative figures ("lagged by 8.1 pp").
    src2 = {**src, "stock_vs_sector_3m_pp": -8.1, "stock_vs_sector_6m_pp": -14.4}
    assert analysts.unverified_numbers(
        ["Reported net debt was -Rs 2,250 crore at price Rs 2,533, and lagged its sector by 8.1 pp and 14.4 pp."], src2
    ) == []


def test_pipeline_checkpoint_is_small_and_research_false_does_not_leak_valuation(pipeline, tmp_path):
    st = pipeline.run("TEST", llm=False, research=False)
    assert st["memo"].valuation == {}
    assert (tmp_path / "ck.db").stat().st_size < 512 * 1024
    # Deterministic scan mode (`research=True, with_documents=False`) populates valuation without hitting Screener docs!
    st_scan = pipeline.run("TEST", llm=False, research=True, with_documents=False)
    assert st_scan["memo"].valuation and "assumptions" in st_scan["memo"].valuation


def test_bear_debate_verdict_lowers_buy_confidence_from_high(pipeline, fixtures, monkeypatch):
    from niveshak.research import agent as ragent
    from niveshak.research import debate as rdebate
    from niveshak.research.documents import parse_documents

    html = (fixtures / "screener_LODHA.html").read_text()
    concall = (fixtures / "lodha_concall_nov2026.txt").read_text()
    svc = pipeline.ds
    svc.research_inputs = lambda sym: DataEnvelope(
        dataset="research_inputs", data={"documents": parse_documents(html), "peers": screener.parse_peers(html)}
    )
    svc.transcript_text = lambda url: DataEnvelope(dataset="transcript", data=concall)
    orig_gather = svc.gather

    def gather_buy(inst, refresh=False):
        d = orig_gather(inst, refresh)
        d.pop("proxy_usdinr", None)  # zero missing datasets -> plan.confidence starts at 'high'
        d["momentum_universe"] = DataEnvelope(dataset="momentum_universe", source="fake",
                                              data=pd.Series(np.linspace(-20, 10, 100)))
        return d

    svc.gather = gather_buy

    def fake(model, system, user, schema, *a, **k):
        if schema is ragent.Step:
            return ragent.Step(
                action="finish",
                findings=[ragent.Finding(claim="Strong price momentum", evidence_ids=["F.technical.price"],
                                         type="fact", direction="positive", materiality="medium")],
            )
        if schema is rdebate.SideOut:
            return schema(arguments=[{"point": "price ok", "evidence_ids": ["F.technical.price"]}])
        if schema is rdebate.JudgeOut:
            return schema(stronger_side="bear", thesis_robustness="moderate", swing_factor="valuation",
                          what_would_change_mind=["check filing [A.undated.1]"], human_review=False)
        if schema is analysts.RiskOut:
            return schema(thesis=["t"], bull_case=["b"], bear_case=["r"], monitoring_triggers=["m"])
        return schema(stance="bullish", summary="ok", key_points=["k"], score_adjustment=0, adjustment_reason="")

    for mod in (ragent, rdebate, analysts):
        monkeypatch.setattr(mod, "complete_json", fake)
    monkeypatch.setattr(pipeline, "use_llm", lambda requested: (True, ""))
    m = pipeline.run("TEST", llm=True)["memo"]
    assert m.rating == Rating.BUY and m.confidence == "medium"
    assert any("bear case stronger" in w for w in m.warnings)
    assert "A.undated.1" in m.evidence_index

    # When promoted `judge_hard_cap` triggers on human_review, cap MUST run BEFORE tax scenarios & Risk Manager narrative!
    seen_ratings: list[str] = []

    def fake_hard_cap(model, system, user, schema, *a, **k):
        if schema is rdebate.JudgeOut:
            return schema(stronger_side="bear", thesis_robustness="weak", swing_factor="governance",
                          what_would_change_mind=["verify"], human_review=True, human_review_reason="cash conflict")
        if schema is analysts.RiskOut:
            import json as _json
            seen_ratings.append(_json.loads(user)["decision"]["rating"])
            return schema(thesis=["WATCHLIST due to judge cap"], bull_case=["b"], bear_case=["r"], monitoring_triggers=["m"])
        return fake(model, system, user, schema, *a, **k)

    for mod in (ragent, rdebate, analysts):
        monkeypatch.setattr(mod, "complete_json", fake_hard_cap)
    monkeypatch.setitem(pipeline.s["ratings"], "judge_hard_cap", True)
    m_cap = pipeline.run("TEST", llm=True)["memo"]
    assert m_cap.rating == Rating.WATCHLIST and m_cap.position is None and m_cap.entry_zone is None
    assert m_cap.tax == [] and seen_ratings == ["WATCHLIST"]
    assert not any("do not act on this BUY" in w for w in m_cap.warnings)


def test_pipeline_incident_warning_uses_only_this_company_and_is_off_for_kernel_and_explorer(
    pipeline, tmp_path, monkeypatch
):
    from datetime import datetime

    from niveshak.kernel.cycle import isolate_kernel_settings
    from sandbox.explorer.cycle import _explorer_settings

    gather = pipeline.ds.gather

    def with_incident(inst, refresh=False):
        data = gather(inst, refresh)
        data["announcements"].data.append(
            NewsItem(title="Intimation of cyber security incident", published=datetime.now(), kind="announcement")
        )
        data["news"].data.append(NewsItem(title="Other Bank hit by cyber attack", published=datetime.now()))
        return data

    monkeypatch.setattr(pipeline.ds, "gather", with_incident)
    metrics = pipeline.run("TEST", llm=False)["memo"].facts["macro_news"].metrics
    assert metrics["security_incident_count"] == 1 and metrics["headline_count"] == 2

    kernel = graph.Pipeline(
        service=pipeline.ds, checkpoint=False, settings=isolate_kernel_settings(pipeline.s),
        persist_shared_state=False, reports_dir=tmp_path / "kernel",
    )
    locked = kernel.run("TEST", llm=False)["memo"].facts["macro_news"]
    assert "security_incident_date" not in locked.metrics and locked.metrics["headline_count"] == 3
    assert _explorer_settings(pipeline.s)["incidents"] == {"enabled": False}
