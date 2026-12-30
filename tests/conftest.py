from pathlib import Path

import pytest

from niveshak.data.cache import Store

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _isolated_alert_outbox(tmp_path, monkeypatch):
    """Keep test alerts out of the real retry queue, which a scheduled job sends to Telegram."""
    monkeypatch.setenv("NIVESHAK_FAILED_ALERTS_PATH", str(tmp_path / "failed_alerts.jsonl"))


@pytest.fixture
def fixtures() -> Path:
    return FIXTURES


@pytest.fixture
def store(tmp_path) -> Store:
    return Store(f"sqlite:///{tmp_path / 'test.db'}")
