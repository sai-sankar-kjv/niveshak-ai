# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Settings loader: config/settings.yaml with env-var overrides."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(os.environ.get("NIVESHAK_HOME", Path(__file__).resolve().parents[2]))
CONFIG_DIR = ROOT / "config"


class Settings(dict):
    """Nested dict with attribute access (``settings.gates["max_pledge_pct"]``)."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e


def _load_yaml(name: str) -> dict:
    path = CONFIG_DIR / name
    return yaml.safe_load(path.read_text()) if path.exists() else {}


@lru_cache
def get_settings() -> Settings:
    s = Settings(_load_yaml("settings.yaml"))
    s["database_url"] = os.environ.get("DATABASE_URL", s.get("database_url", "sqlite:///data/niveshak.db"))
    if s["database_url"].startswith("sqlite:///") and not s["database_url"].startswith("sqlite:////"):
        rel = s["database_url"].removeprefix("sqlite:///")
        (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
        s["database_url"] = f"sqlite:///{ROOT / rel}"
    llm = s.setdefault("llm", {})
    llm["quick_model"] = os.environ.get("NIVESHAK_QUICK_MODEL", llm.get("quick_model"))
    llm["deep_model"] = os.environ.get("NIVESHAK_DEEP_MODEL", llm.get("deep_model"))
    s["reports_dir"] = str(ROOT / s.get("reports_dir", "reports"))
    s["macro"] = _load_yaml("macro.yaml")
    return s
