"""Simulation-calibrated shutdown rules and two-stage `closing -> retired` state machine."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta
from typing import Any

from pydantic import BaseModel

from niveshak.broker import SimBroker
from sandbox.explorer.store import ExplorerStore


class ShutdownVerdict(BaseModel):
    should_shutdown: bool = False
    checkpoint_evaluated: bool = False
    reason: str = ""
    status_note: str = ""
    explorer_net_ret_pct: float | None = None
    baseline_net_ret_pct: float | None = None
    lag_vs_baseline_pp: float | None = None
    drawdown_pct: float = 0.0
    calendar_span_days: int = 0
    closed_trades: int = 0
    ai_cost_included: bool = False
    cumulative_ai_cost_rs: float = 0.0


def count_closed_round_trips(
    realized_rows: list[dict[str, Any]],
    open_qty_map: dict[str, int] | None = None,
    *,
    intents: list[dict[str, Any]] | None = None,
) -> int:
    """Count true completed round-trip exits (position returning to 0 shares), never double-counting partial trims.

    When `intents` (`COMPLETE` BUY/SELL intents) are provided, replays fills chronologically per symbol and counts
    each zero-crossing (`running_qty > 0 -> 0`), handling both multiple partial trims and re-entered symbols accurately.
    Falls back to `(symbol, sell_date)` grouping when only `realized_rows` are provided.
    """
    if intents:
        ordered = sorted(
            intents,
            key=lambda x: (
                str(x.get("fill_date") or x.get("target_session_date") or ""),
                int(x.get("id") or 0),
            ),
        )
        running: dict[str, int] = {}
        closed = 0
        for it in ordered:
            sym = str(it.get("symbol") or "").upper()
            qty = int(it.get("qty") or 0)
            if not sym or qty <= 0:
                continue
            prev = running.get(sym, 0)
            if it.get("side") == "BUY":
                running[sym] = prev + qty
            elif it.get("side") == "SELL":
                nxt = max(0, prev - qty)
                if prev > 0 and nxt == 0:
                    closed += 1
                running[sym] = nxt
        return closed

    if not realized_rows:
        return 0
    # Fallback when only realized_rows are supplied: group by (symbol, sell_date).
    by_sym_dates: dict[str, set[date]] = {}
    for r in realized_rows:
        sym = str(r["symbol"]).upper()
        sd = r["sell_date"]
        if isinstance(sd, date):
            by_sym_dates.setdefault(sym, set()).add(sd)
    still_open = {s.upper() for s, q in (open_qty_map or {}).items() if int(q) > 0}
    total = 0
    for sym, dates in by_sym_dates.items():
        if sym in still_open and dates:
            total += max(0, len(dates) - 1)
        else:
            total += len(dates)
    return total


def evaluate_shutdown(
    estore: ExplorerStore,
    *,
    book_id: str,
    baseline_book_id: str,
    shutdown_cfg: dict[str, Any],
    monthly_ai_cost_rs: float | None = None,
    today: date | None = None,
) -> ShutdownVerdict:
    """Evaluate simulation-calibrated shutdown rules (NEVER exposed to LLM prompts):

    - Early stop: drawdown <= -35% below peak OR trailing matched baseline by >= 25 pp (no 6-month lag kill).
    - Skill verdict: requires 12 months AND >= 30 closed round-trip trades to prove skill/graduate.
      At 12 months (and every 90 days thereafter): retire if behind baseline net of trading costs, tax, and prorated
      AI cost; if ahead with < 30 closed trades, continue provisionally and re-check every 90 days until >= 30.
    """
    today = today or date.today()
    max_dd = float(shutdown_cfg.get("max_drawdown_pct", 35.0))
    max_lag = float(shutdown_cfg.get("max_lag_pp", 25.0))
    min_days = int(shutdown_cfg.get("skill_min_days", 365))
    min_closed = int(shutdown_cfg.get("skill_min_closed_trades", 30))
    rejudge_days = int(shutdown_cfg.get("rejudge_interval_days", 90))

    bs = estore.books
    e_book = bs.get_book(book_id)
    b_book = bs.get_book(baseline_book_id)
    if not e_book:
        return ShutdownVerdict(status_note="explorer book not initialized")

    e_hist = bs.nav_history(book_id)
    b_hist = bs.nav_history(baseline_book_id) if b_book else []
    init_cap = float(e_book["initial_capital"])
    ai_included = monthly_ai_cost_rs is not None and float(monthly_ai_cost_rs) > 0

    if not e_hist:
        return ShutdownVerdict(
            ai_cost_included=ai_included,
            cumulative_ai_cost_rs=0.0,
            status_note="no daily NAV history yet",
        )

    span_days = (e_hist[-1]["as_of"] - e_hist[0]["as_of"]).days if len(e_hist) >= 2 else 0
    # Prorate monthly AI cost by elapsed days since start (avoids double-charging across month boundaries like Dec 30 -> Jan 1).
    ai_cost = round(float(monthly_ai_cost_rs) * max(0, span_days) / 30.0, 2) if ai_included else 0.0

    net_series = [float(r["modelled_nav"]) for r in e_hist]
    latest_e_nav = net_series[-1] - ai_cost
    peak_nav = max(max(float(r["peak_daily_nav"]) for r in e_hist), init_cap)
    dd_pct = round((latest_e_nav / peak_nav - 1.0) * 100.0, 2) if peak_nav > 0 else 0.0
    e_ret = round((latest_e_nav / init_cap - 1.0) * 100.0, 2) if init_cap > 0 else 0.0

    b_ret: float | None = None
    lag_pp: float | None = None
    if b_book and b_hist:
        b_cap = float(b_book["initial_capital"])
        b_nav = float(b_hist[-1]["modelled_nav"])
        b_ret = round((b_nav / b_cap - 1.0) * 100.0, 2) if b_cap > 0 else 0.0
        lag_pp = round(e_ret - b_ret, 2)

    complete_intents = bs.list_intents(book_id, statuses=["COMPLETE"], limit=5000)
    closed_trades = count_closed_round_trips(
        bs.realized_rows(book_id),
        bs.open_qty_map(book_id),
        intents=complete_intents if complete_intents else None,
    )

    base_out = ShutdownVerdict(
        explorer_net_ret_pct=e_ret,
        baseline_net_ret_pct=b_ret,
        lag_vs_baseline_pp=lag_pp,
        drawdown_pct=dd_pct,
        calendar_span_days=span_days,
        closed_trades=closed_trades,
        ai_cost_included=ai_included,
        cumulative_ai_cost_rs=ai_cost,
    )

    # 1. Early absolute drawdown stop (-35% default)
    if dd_pct <= -max_dd:
        return base_out.model_copy(
            update={
                "should_shutdown": True,
                "reason": f"early stop: drawdown {dd_pct:.2f}% breached -{max_dd:g}% floor",
            }
        )

    # 2. Early relative lag stop (-25 pp behind matched baseline; no 6m lag kill)
    if lag_pp is not None and lag_pp <= -max_lag:
        return base_out.model_copy(
            update={
                "should_shutdown": True,
                "reason": f"early stop: trailing baseline by {lag_pp:+.2f} pp (limit -{max_lag:g} pp)",
            }
        )

    # 3. 12-month & >= 30 closed trades skill checkpoint (re-evaluated every 90 days thereafter)
    if span_days >= min_days and lag_pp is not None:
        last_chk_raw = bs.get_state("last_skill_checkpoint_date", scope=book_id)
        due = True
        if last_chk_raw:
            try:
                last_chk = date.fromisoformat(last_chk_raw)
                due = today >= (last_chk + timedelta(days=rejudge_days))
            except ValueError:
                due = True
        if due:
            if lag_pp < 0.0:
                return base_out.model_copy(
                    update={
                        "should_shutdown": True,
                        "checkpoint_evaluated": True,
                        "reason": (
                            f"{span_days}d checkpoint: behind baseline by {lag_pp:+.2f} pp "
                            f"({closed_trades} closed trades; AI cost {'included' if ai_included else 'excluded'})"
                        ),
                    }
                )
            if closed_trades < min_closed:
                return base_out.model_copy(
                    update={
                        "checkpoint_evaluated": True,
                        "status_note": (
                            f"ahead by {lag_pp:+.2f} pp at {span_days}d, provisional until >= {min_closed} closed trades "
                            f"(now {closed_trades}); next check in {rejudge_days}d"
                        ),
                    }
                )
            return base_out.model_copy(
                update={
                    "checkpoint_evaluated": True,
                    "status_note": (
                        f"passed {span_days}d skill check ({lag_pp:+.2f} pp, {closed_trades} closed trades); "
                        f"next check in {rejudge_days}d"
                    ),
                }
            )

    return base_out.model_copy(update={"status_note": "active (within limits)"})


def begin_closing(
    estore: ExplorerStore,
    *,
    book_id: str,
    target_session_date: date,
    current_prices: dict[str, float],
    reason: str,
    dry_run: bool = False,
) -> int:
    """Stage 1 of shutdown: transition `active -> closing`, cancel PLANNED buys, and queue sell-all intents.

    In `closing` state, all LLM calls and new buys are blocked while scheduled execution slots keep retrying sells
    (even across lower-circuit locks) until `open_lots == 0`.
    """
    bs = estore.books
    if not dry_run:
        bs.set_book_status(book_id, "closing", reason)
        # Cancel any pending PLANNED BUY intents and their planned journal rows
        for intent in bs.list_intents(book_id, statuses=["PLANNED"]):
            if intent["side"] == "BUY":
                why_c = f"shutdown closing: {reason}"
                bs.update_intent(intent["id"], status="CANCELLED", reason=why_c)
                estore.cancel_planned_journal(intent["symbol"], why_c)

    # Queue SELL intents for every open symbol not already queued for target_session_date
    existing_sells = {
        i["symbol"]
        for i in bs.list_intents(book_id, statuses=["PLANNED", "DEFERRED"], session_date=target_session_date)
        if i["side"] == "SELL"
    }
    sim = SimBroker()
    queued = 0
    lots_by_sym: dict[str, list[dict[str, Any]]] = {}
    for lt in bs.open_lots(book_id):
        lots_by_sym.setdefault(lt["symbol"], []).append(lt)

    for sym, lots in sorted(lots_by_sym.items()):
        qty = sum(int(lt["remaining_qty"]) for lt in lots)
        if qty <= 0 or sym in existing_sells:
            continue
        px = float(current_prices.get(sym) or lots[-1]["buy_price"])
        ind = lots[0]["industry"]
        spec = sim.resolve_symbol(sym)
        if not dry_run:
            bs.create_intent(
                book_id,
                target_session_date=target_session_date,
                symbol=sym,
                instrument_token=spec.token,
                industry=ind,
                side="SELL",
                action="EXIT",
                qty=qty,
                decision_price=px,
                reason=f"shutdown liquidation: {reason}",
            )
        queued += 1
    return queued


def finalize_if_flat(
    estore: ExplorerStore,
    *,
    book_id: str,
    notify_fn: Callable[[str, str], Any] | None = None,
    uninstall_plists_fn: Callable[[str | None], Any] | None = None,
    current_plist_label: str | None = None,
    dry_run: bool = False,
) -> bool:
    """Stage 2 of shutdown: ONLY when `status == 'closing'` and `open_lots == 0`:

    1. Commit `status = 'retired'` in explorer.db (so every CLI/cron entrypoint exits immediately with 0 LLM calls)
    2. Send final Telegram shutdown report
    3. Unload other Explorer launchd plists first and `current_plist_label` LAST (prevents self-SIGTERM mid-report)
    """
    bs = estore.books
    book = bs.get_book(book_id)
    if not book or book["status"] != "closing":
        return False
    if bs.open_qty_map(book_id):
        return False  # Still holding shares (e.g., deferred due to lower circuit); retry on next slot!

    reason = book.get("status_reason") or "shutdown threshold triggered"
    usage = estore.total_llm_usage()
    report = (
        f"**Explorer Shutdown Complete (`{book_id}` -> retired)**\n\n"
        f"- Reason: {reason}\n"
        f"- Final cash: Rs {float(book['cash']):,.2f} (modelled Rs {float(book['modelled_cash']):,.2f})\n"
        f"- Total LLM calls: {usage['calls']} (prompt {usage['prompt_tokens']:,}, completion {usage['completion_tokens']:,})\n"
        f"- Schedule unloaded. Restart requires an explicit manual command."
    )
    if dry_run:
        return True

    # 1. Persist retired FIRST
    bs.set_book_status(book_id, "retired", reason)
    # 2. Send final report BEFORE unloading plists
    if notify_fn is not None:
        notify_fn("Niveshak Explorer Retired", report)
    # 3. Unload other plists first, self LAST
    if uninstall_plists_fn is not None:
        uninstall_plists_fn(current_plist_label)
    return True
