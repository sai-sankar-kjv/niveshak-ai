# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Minimal Sandbox Strategy template running purely on SimBroker + isolated SQLite DB.

Demonstrates how to test a new strategy idea on Niveshak's Trading Kernel (`BookStore`,
`RiskGuard`, `Trader`, `SimBroker`, `Scorecard`) without touching `portfolio.yaml`,
`data/niveshak.db`, `niveshak_swarm`, `rules_only`, or `MegaBullBroker`.

Run:
    uv run python sandbox/example_strategy.py
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from niveshak.broker import SimBroker
from niveshak.config import ROOT, get_settings
from niveshak.data.cache import Store
from niveshak.kernel.risk import OrderProposal, RiskGuard
from niveshak.kernel.scorecard import compute_book_nav
from niveshak.kernel.store import BookStore
from niveshak.kernel.strategy import Strategy, StrategyContext, StrategyOutput
from niveshak.kernel.trader import Trader
from niveshak.models import Facts, InvestmentMemo, Rating

IST = ZoneInfo("Asia/Kolkata")
BOOK_ID = "sandbox_example_top_n"


class SandboxTopNMomentumStrategy:
    """Example experimental strategy: equal-weight top-N BUY candidates with stricter sector cap."""

    strategy_id = "sandbox_top_n_v1"

    def __init__(self, top_n: int = 5):
        self.top_n = top_n

    def propose(self, ctx: StrategyContext) -> StrategyOutput:
        if not ctx.rebalance_due:
            return StrategyOutput()
        pf = ctx.book_store.portfolio_dict(ctx.book_id, ctx.current_prices, today=ctx.as_of)
        nav = float(pf["capital"])
        held = ctx.book_store.open_qty_map(ctx.book_id)
        def _mom(m: InvestmentMemo) -> float:
            tm = m.facts["technical"].metrics if "technical" in m.facts else {}
            return float(tm.get("momentum_12_1_pct") or 0.0)

        buys = sorted(
            [m for m in ctx.memos if m.rating == Rating.BUY and m.price and m.price > 0 and m.symbol not in held],
            key=_mom,
            reverse=True,
        )
        slot_amt = nav * min(float(ctx.kernel_cfg.get("max_position_pct", 10.0)), 100.0 / max(self.top_n, 1)) / 100.0
        proposals: list[OrderProposal] = []
        for m in buys[: self.top_n]:
            qty = int(slot_amt // float(m.price))
            if qty <= 0:
                continue
            proposals.append(OrderProposal(
                symbol=m.symbol,
                industry=m.industry or "Unknown",
                side="BUY",
                action="BUY",
                qty=qty,
                decision_price=float(m.price),
                stop_price=m.invalidation_price,
                reason=f"{self.strategy_id} top-{self.top_n} pick",
            ))
        return StrategyOutput(proposals=proposals)


def run_demo(db_path: Path | None = None) -> dict:
    """Self-contained offline smoke run against an isolated SQLite DB under data/sandbox/."""
    s = get_settings()
    scfg = dict((s.get("kernel") or s.get("swarm")) or {})
    tcfg = dict(s.get("tax") or {})
    target_db = db_path or (ROOT / "data" / "sandbox" / "example.db")
    target_db.parent.mkdir(parents=True, exist_ok=True)
    if target_db.exists():
        target_db.unlink()

    bs = BookStore(Store(f"sqlite:///{target_db}"))
    cap = float(scfg.get("capital", 500_000.0))
    bs.ensure_book(BOOK_ID, kind="sim", strategy_id=SandboxTopNMomentumStrategy.strategy_id, initial_capital=cap)

    today = date(2026, 12, 28)
    exec_day = date(2026, 12, 29)
    prices = {"DEMO_A": 1000.0, "DEMO_B": 500.0}
    memos = [
        InvestmentMemo(
            symbol=sym, name=f"{sym} Ltd", industry=ind, as_of=today, price=px,
            rating=Rating.BUY, composite_score=78.0,
            score_components={"fundamental": 75.0, "technical": 82.0, "macro_news": 70.0},
            confidence="high", thesis=["Synthetic sandbox demo"], bull_case=["Momentum"], bear_case=["Demo"],
            entry_zone=(px * 0.99, px * 1.01), target_zone=(px * 1.25, px * 1.4),
            invalidation_price=px * 0.88, invalidation_rule="200-DMA",
            reward_risk=2.1, horizon_months=(6, 12), position=None, gates=[],
            facts={"technical": Facts(dimension="technical", score=80.0, metrics={"price": px, "momentum_12_1_pct": mom})},
        )
        for sym, ind, px, mom in (("DEMO_A", "IT", 1000.0, 65.0), ("DEMO_B", "Pharma", 500.0, 55.0))
    ]

    strategy: Strategy = SandboxTopNMomentumStrategy(top_n=2)
    out = strategy.propose(StrategyContext(
        book_id=BOOK_ID, as_of=today, memos=memos, current_prices=prices, rebalance_due=True,
        portfolio_cfg=dict(s.get("portfolio") or {}), tax_cfg=tcfg, kernel_cfg=scfg, llm_cfg={},
        book_store=bs, use_llm=False,
    ))
    risk_out = RiskGuard(bs, scfg).filter_and_clip(BOOK_ID, out.proposals, prices)
    sim = SimBroker(initial_cash=cap, brokerage_per_order=float(scfg.get("flat_brokerage_rs", 20.0)), price_fn=prices.get)
    for p in risk_out.approved:
        spec = sim.resolve_symbol(p.symbol)
        bs.create_intent(
            BOOK_ID, target_session_date=exec_day, symbol=p.symbol, instrument_token=spec.token,
            industry=p.industry, side=p.side, action=p.action, qty=p.qty,
            decision_price=p.decision_price, stop_price=p.stop_price, reason=p.reason,
        )
    summary = Trader(bs, sim, kernel_cfg=scfg, tax_cfg=tcfg).execute_book(
        BOOK_ID, now_ist=datetime(2026, 12, 29, 9, 35, tzinfo=IST), force_window=True
    )
    nav = compute_book_nav(bs, BOOK_ID, prices, tax_cfg=tcfg)
    return {"book_id": BOOK_ID, "filled_buys": summary.filled_buys, "nav": nav}


if __name__ == "__main__":
    print(run_demo())
