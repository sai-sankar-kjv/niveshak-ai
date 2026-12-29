# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Unbypassable per-book RiskGuard: hard position/sector/cash limits, HALF/DELAY rules, halt & drawdown guards."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field

from niveshak.kernel.store import BookStore


class OrderProposal(BaseModel):
    symbol: str
    industry: str = "Unknown"
    side: Literal["BUY", "SELL"]
    action: Literal["BUY", "ADD", "TRIM", "EXIT"]
    qty: int = Field(..., ge=0)
    decision_price: float = Field(..., gt=0)
    stop_price: float | None = None
    rank_score: float | None = None
    risk_flags: list[str] = Field(default_factory=list)
    reason: str = ""
    reviewer_verdict: Literal["APPROVE", "HALF", "DELAY", "VETO"] | None = None
    reviewer_reason: str = ""
    reviewer_evidence_ids: list[str] = Field(default_factory=list)


class RiskDecision(BaseModel):
    approved: list[OrderProposal] = Field(default_factory=list)
    rejected: list[dict] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class DrawdownCheck(BaseModel):
    daily_drawdown_pct: float
    alert_triggered: bool = False
    pause_triggered: bool = False
    message: str = ""


class RiskGuard:
    """Enforces hard non-LLM safety rails for any Strategy (Phase 1 kernel/rules and Phase 2 sandbox AI traders)."""

    def __init__(
        self, book_store: BookStore, kernel_cfg: dict | None = None, *, swarm_cfg: dict | None = None
    ):
        self.bs = book_store
        self.cfg = kernel_cfg if kernel_cfg is not None else (swarm_cfg or {})

    def evaluate_drawdown(self, book_id: str, latest_dd_pct: float) -> DrawdownCheck:
        """Alert at `drawdown_alert_pct` (default 20%); optionally pause buys at `drawdown_pause_pct` (default 35%)."""
        alert_thr = self.cfg.get("drawdown_alert_pct", 20.0)
        pause_thr = self.cfg.get("drawdown_pause_pct", 35.0)
        res = DrawdownCheck(daily_drawdown_pct=round(float(latest_dd_pct), 2))
        book = self.bs.get_book(book_id)
        if not book:
            return res
        if pause_thr is not None and latest_dd_pct <= -float(pause_thr):
            res.pause_triggered = True
            res.alert_triggered = True
            res.message = (
                f"daily drawdown {latest_dd_pct:.1f}% breached -{float(pause_thr):g}% emergency limit; "
                "new buys paused until `niveshak kernel resume` (exits continue)"
            )
            if book["status"] == "active":
                self.bs.set_book_status(book_id, "paused_drawdown", res.message)
        elif alert_thr is not None and latest_dd_pct <= -float(alert_thr):
            res.alert_triggered = True
            res.message = f"daily drawdown alert: {latest_dd_pct:.1f}% (threshold -{float(alert_thr):g}%; alert-only)"
        return res

    def filter_and_clip(
        self,
        book_id: str,
        proposals: list[OrderProposal],
        current_prices: dict[str, float],
        *,
        broker_avail_cash: float | None = None,
    ) -> RiskDecision:
        """Apply hard limits off current book NAV, never allowing LLMs to enlarge orders or block sells."""
        out = RiskDecision()
        book = self.bs.get_book(book_id)
        if not book:
            raise KeyError(f"unknown book: {book_id}")
        if book["status"] == "halted":
            for p in proposals:
                out.rejected.append({"symbol": p.symbol, "side": p.side, "reason": "book halted"})
            return out

        frozen = self.bs.frozen_symbols(book_id)
        open_lots = self.bs.open_lots(book_id)
        open_qty: dict[str, int] = {}
        open_ind: dict[str, str] = {}
        for lt in open_lots:
            open_qty[lt["symbol"]] = open_qty.get(lt["symbol"], 0) + int(lt["remaining_qty"])
            open_ind[lt["symbol"]] = lt["industry"]

        eq_val = sum(
            q * float(current_prices.get(sym) or next(lt["buy_price"] for lt in open_lots if lt["symbol"] == sym))
            for sym, q in open_qty.items()
        )
        local_cash = float(book["cash"])
        book_nav = max(1.0, local_cash + eq_val)
        avail_cash = min(local_cash, float(broker_avail_cash)) if broker_avail_cash is not None else local_cash

        max_pos = int(self.cfg.get("max_positions", 12))
        max_pos_pct = float(self.cfg.get("max_position_pct", 10.0))
        max_one_sh_pct = float(self.cfg.get("max_single_share_pct", 25.0))
        min_pos_pct = float(self.cfg.get("min_position_pct", 3.0))
        max_sec_pct = float(self.cfg.get("max_sector_pct", 25.0))
        max_buys_day = int(self.cfg.get("max_buys_per_day", 12))
        max_qty = int(self.cfg.get("max_qty_per_order", 9999))
        brokerage = float(self.cfg.get("flat_brokerage_rs", 20.0))
        sell_haircut = float(self.cfg.get("sell_proceeds_haircut_pct", 2.0)) / 100.0

        max_pos_amt = book_nav * max_pos_pct / 100.0
        max_one_sh_amt = book_nav * max(max_one_sh_pct, max_pos_pct) / 100.0
        min_pos_amt = book_nav * min_pos_pct / 100.0
        max_sec_amt = book_nav * max_sec_pct / 100.0

        # Track projected holdings/sectors after approved sells so evening budgeting accounts for freed room.
        proj_qty = dict(open_qty)
        proj_sell_proceeds = 0.0

        # 1. Process SELLs first (exits are NEVER capped and NEVER blocked by drawdown pause or Reviewer).
        sells = [p for p in proposals if p.side == "SELL"]
        buys = [p for p in proposals if p.side == "BUY"]
        seen_sells: set[str] = set()
        for p in sells:
            sym = p.symbol.strip().upper()
            if sym in seen_sells:
                continue
            if sym in frozen:
                out.rejected.append({"symbol": sym, "side": "SELL", "reason": f"symbol frozen: {frozen[sym]['reason']}"})
                continue
            held = proj_qty.get(sym, 0)
            if held <= 0 or p.qty <= 0:
                out.rejected.append({"symbol": sym, "side": "SELL", "reason": "no open shares to sell (no shorting)"})
                continue
            qty = min(int(p.qty), held, max_qty)
            seen_sells.add(sym)
            proj_qty[sym] = held - qty
            proj_sell_proceeds += max(0.0, qty * p.decision_price * (1.0 - sell_haircut) - brokerage)
            out.approved.append(p.model_copy(update={"symbol": sym, "qty": qty}))

        # Compute post-sell active slots and sector usage
        active_syms = {s for s, q in proj_qty.items() if q > 0}
        sec_used: dict[str, float] = {}
        for sym in active_syms:
            px = float(current_prices.get(sym) or next(lt["buy_price"] for lt in open_lots if lt["symbol"] == sym))
            ind = open_ind.get(sym, "Unknown")
            sec_used[ind] = sec_used.get(ind, 0.0) + proj_qty[sym] * px

        # 2. Process BUYs (blocked if drawdown pause is active).
        if book["status"] == "paused_drawdown":
            for p in buys:
                out.rejected.append({"symbol": p.symbol, "side": "BUY", "reason": "drawdown buy-pause active"})
            return out

        proj_cash = max(0.0, avail_cash + proj_sell_proceeds)
        buys_approved = 0
        seen_buys: set[str] = set()
        for p in buys:
            sym = p.symbol.strip().upper()
            if sym in seen_buys:
                continue
            if p.reviewer_verdict in ("VETO", "DELAY"):
                out.rejected.append({
                    "symbol": sym, "side": "BUY",
                    "reason": f"reviewer {p.reviewer_verdict}: {p.reviewer_reason}",
                })
                continue
            if sym in frozen:
                out.rejected.append({"symbol": sym, "side": "BUY", "reason": f"symbol frozen: {frozen[sym]['reason']}"})
                continue
            if buys_approved >= max_buys_day:
                out.rejected.append({"symbol": sym, "side": "BUY", "reason": f"max_buys_per_day ({max_buys_day}) reached"})
                continue
            is_new = sym not in active_syms
            if is_new and len(active_syms) >= max_pos:
                out.rejected.append({"symbol": sym, "side": "BUY", "reason": f"max_positions ({max_pos}) reached"})
                continue

            px = float(p.decision_price)
            qty = min(int(p.qty), max_qty)
            if qty <= 0:
                out.rejected.append({"symbol": sym, "side": "BUY", "reason": "non-positive quantity"})
                continue

            # Apply Reviewer HALF rule carefully (never silently quarter flagged stock below min or floor 1-share ambiguously).
            if p.reviewer_verdict == "HALF":
                if qty == 1:
                    if px > book_nav * 0.05:
                        out.rejected.append({
                            "symbol": sym, "side": "BUY",
                            "reason": f"reviewer HALF on 1-share order (>5% of NAV Rs {book_nav:,.0f}) -> dropped",
                        })
                        continue
                elif p.risk_flags:
                    # Already risk-flag halved by Strategist: keep at min_position_pct floor rather than quartering below min.
                    floor_q = math.ceil(min_pos_amt / px)
                    qty = min(qty, max(floor_q, qty // 2))
                else:
                    qty = max(1, qty // 2)

            existing_val = proj_qty.get(sym, 0) * px
            w = 0.5 if p.risk_flags else 1.0
            pos_cap = max_pos_amt * w
            sec_cap_eff = max(max_sec_amt, max_one_sh_amt) if sec_used.get(p.industry, 0.0) <= 1e-6 else max_sec_amt
            sec_room = max(0.0, sec_cap_eff - sec_used.get(p.industry, 0.0))
            cash_room = max(0.0, proj_cash - brokerage)

            # Enforce hard position, sector, and cash caps (with 1-share indivisible NSE exception).
            add_room = min(max(0.0, pos_cap - existing_val), sec_room, cash_room)
            capped_qty = min(qty, math.floor(add_room / px))
            if capped_qty == 0 and existing_val == 0 and px <= min(max_one_sh_amt, sec_room, cash_room):
                if p.reviewer_verdict != "HALF" or px <= book_nav * 0.05:
                    capped_qty = 1

            total_val = existing_val + capped_qty * px
            if capped_qty <= 0 or total_val < min_pos_amt:
                out.rejected.append({
                    "symbol": sym, "side": "BUY",
                    "reason": (
                        f"clipped below min_position_pct ({min_pos_pct:g}% = Rs {min_pos_amt:,.0f}; "
                        f"cash Rs {proj_cash:,.0f}, sec_room Rs {sec_room:,.0f})"
                    ),
                })
                continue

            seen_buys.add(sym)
            buys_approved += 1
            proj_qty[sym] = proj_qty.get(sym, 0) + capped_qty
            active_syms.add(sym)
            spend = capped_qty * px
            sec_used[p.industry] = sec_used.get(p.industry, 0.0) + spend
            proj_cash = max(0.0, proj_cash - spend - brokerage)
            out.approved.append(p.model_copy(update={"symbol": sym, "qty": capped_qty}))

        return out
