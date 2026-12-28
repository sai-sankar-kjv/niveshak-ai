# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Pydantic models shared across the data layer, analytics, agents and reports."""

from __future__ import annotations

from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(UTC)


class DataEnvelope(BaseModel):
    """Any fetched dataset plus its provenance. ``data`` is None when unavailable."""

    model_config = {"arbitrary_types_allowed": True}

    dataset: str
    source: str | None = None
    data: Any = None
    fetched_at: datetime = Field(default_factory=utcnow)
    as_of: date | None = None
    stale: bool = False
    warnings: list[str] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.data is not None

    def provenance(self, label: str | None = None) -> str:
        name = label or self.dataset
        if not self.ok:
            return f"{name}: UNAVAILABLE ({'; '.join(self.warnings) or 'no data'})"
        flag = " [STALE]" if self.stale else ""
        asof = f", as of {self.as_of}" if self.as_of else ""
        return f"{name}: {self.source}{asof}{flag}"


class Instrument(BaseModel):
    symbol: str
    name: str | None = None
    isin: str | None = None
    industry: str | None = None
    in_nifty500: bool = False
    series: str | None = None
    listing_date: date | None = None

    @property
    def is_financial(self) -> bool:
        ind = (self.industry or "").lower()
        return "financial" in ind or "bank" in ind


class Stance(StrEnum):
    BULLISH = "bullish"
    NEUTRAL = "neutral"
    BEARISH = "bearish"


class Rating(StrEnum):
    BUY = "BUY"
    ACCUMULATE = "ACCUMULATE ON DIPS"
    WATCHLIST = "WATCHLIST"
    AVOID = "AVOID"


class Facts(BaseModel):
    """Deterministic fact sheet for one dimension. ``metrics`` values are numbers/str/None."""

    dimension: Literal["fundamental", "technical", "macro_news"]
    score: float  # 0-100, deterministic
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    signals: list[str] = Field(default_factory=list)  # deterministic observations
    red_flags: list[str] = Field(default_factory=list)
    data_gaps: list[str] = Field(default_factory=list)


class AnalystReport(BaseModel):
    """LLM (or template) interpretation of a Facts sheet."""

    agent: str
    stance: Stance
    summary: str
    key_points: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    score_adjustment: float = 0.0
    adjustment_reason: str = ""
    llm_used: bool = False
    warnings: list[str] = Field(default_factory=list)


class NewsItem(BaseModel):
    title: str
    url: str | None = None
    published: datetime | None = None
    source: str | None = None
    kind: Literal["announcement", "news"] = "news"
    impact: int | None = None  # -2..+2 (LLM or keyword classification)


class Gate(BaseModel):
    name: str
    passed: bool
    detail: str
    effect: Literal["veto", "cap_watchlist", "flag"] = "veto"  # flag: rating unchanged, position size reduced


class TaxScenario(BaseModel):
    label: str
    holding_days: int
    gross_gain: float
    tax: float
    costs: float
    net_gain: float
    net_return_pct: float


class Position(BaseModel):
    qty: int
    amount: float
    pct_capital: float
    risk_amount: float
    note: str = ""


class InvestmentMemo(BaseModel):
    symbol: str
    name: str | None = None
    industry: str | None = None
    as_of: date
    price: float | None
    rating: Rating
    composite_score: float
    score_components: dict[str, float]
    confidence: Literal["high", "medium", "low"]
    thesis: list[str]
    bull_case: list[str]
    bear_case: list[str]
    entry_zone: tuple[float, float] | None
    target_zone: tuple[float, float] | None
    invalidation_price: float | None
    invalidation_rule: str
    reward_risk: float | None
    horizon_months: tuple[int, int]
    position: Position | None
    tax: list[TaxScenario] = Field(default_factory=list)
    tax_advice: str = ""
    gates: list[Gate] = Field(default_factory=list)
    monitoring_triggers: list[str] = Field(default_factory=list)
    agent_reports: dict[str, AnalystReport] = Field(default_factory=dict)
    facts: dict[str, Facts] = Field(default_factory=dict)
    events: list[NewsItem] = Field(default_factory=list)
    data_provenance: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    llm_models: list[str] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)  # backtest + live track record for this rating
    valuation: dict[str, Any] = Field(default_factory=dict)  # deterministic reverse DCF / DCF grid / Monte Carlo
    peers: dict[str, Any] = Field(default_factory=dict)
    research: dict[str, Any] = Field(default_factory=dict)  # research-agent findings (with evidence IDs), open questions
    debate: dict[str, Any] = Field(default_factory=dict)  # bull / bear / judge
    what_changed: list[str] = Field(default_factory=list)
    evidence_index: dict[str, dict] = Field(default_factory=dict)  # cited evidence ID -> text/source/url
    human_review: str = ""  # non-empty when the judge flags something the rules cannot assess
    disclaimer: str = (
        "Research output generated by an automated system for educational purposes. Not investment "
        "advice; the author is not a SEBI-registered investment adviser. Verify all data and consult "
        "a registered adviser before investing. Tax figures are estimates."
    )
