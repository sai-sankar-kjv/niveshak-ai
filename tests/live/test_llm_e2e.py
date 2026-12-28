"""End-to-end with real LLM agents. Run after `niveshak login`: uv run pytest -m llm"""

import pytest

from niveshak.agents.graph import Pipeline

pytestmark = [pytest.mark.llm, pytest.mark.live]


@pytest.mark.parametrize("sym", ["TCS", "HDFCBANK"])
def test_llm_memo(sym, tmp_path):
    pipe = Pipeline(checkpoint_db=tmp_path / "ck.db")
    ok, why = pipe.use_llm(True)
    if not ok:
        pytest.skip(why)
    m = pipe.run(sym, llm=True)["memo"]
    assert all(r.llm_used for r in m.agent_reports.values()), m.warnings
    assert m.llm_models and m.thesis and m.monitoring_triggers
    assert not [w for w in m.warnings if "unverified figures" in w], m.warnings
