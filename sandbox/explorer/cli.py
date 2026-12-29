"""CLI entrypoint for Niveshak Explorer (`uv run python -m sandbox.explorer ...`)."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import typer

from sandbox.explorer.backtest_charts import main as run_chart_backtest
from sandbox.explorer.cycle import run_evening, run_execute, run_premarket
from sandbox.explorer.schedule import (
    explorer_schedule_status,
    install_explorer_schedules,
    uninstall_explorer_schedules,
)
from sandbox.explorer.shutdown import evaluate_shutdown
from sandbox.explorer.store import ExplorerStore, load_explorer_config

IST = ZoneInfo("Asia/Kolkata")
app = typer.Typer(help="Niveshak Explorer — Phase 2 autonomous paper trader (SimBroker only)")
sched_app = typer.Typer(help="Manage staggered macOS LaunchAgents for Explorer")
app.add_typer(sched_app, name="schedule")


def _make_progress_printer(quiet: bool) -> Callable[[str], None] | None:
    """Return a stderr timestamp+elapsed live progress logger (keeps stdout clean JSON)."""
    if quiet:
        return None
    t0 = time.monotonic()

    def _emit(msg: str) -> None:
        now_s = datetime.now(IST).strftime("%H:%M:%S")
        elapsed = time.monotonic() - t0
        print(f"[{now_s} IST +{elapsed:5.1f}s] {msg}", file=sys.stderr, flush=True)

    return _emit


@app.command()
def evening(
    dry_run: bool = typer.Option(False, help="Run without committing orders or sending notifications"),
    no_llm: bool = typer.Option(False, help="Run deterministically without LLM calls"),
    force_window: bool = typer.Option(False, help="Bypass IST wake-from-sleep window guard"),
    no_baseline: bool = typer.Option(False, help="Skip matched rules_only baseline scan"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress live progress lines on stderr"),
    db: Path | None = typer.Option(None, help="Override Explorer SQLite database path"),
) -> None:
    """Run the 21:00 IST evening discovery, research, chart plan, and decision cycle."""
    res = run_evening(
        db_path=db, use_llm=not no_llm, dry_run=dry_run, notify=not dry_run,
        force_window=force_window, run_baseline=not no_baseline,
        on_progress=_make_progress_printer(quiet),
    )
    typer.echo(json.dumps(res, indent=2, default=str))
    if not res.get("ok") and not res.get("skipped"):
        raise typer.Exit(1)


@app.command()
def premarket(
    dry_run: bool = typer.Option(False, help="Run without modifying queued intents"),
    force_window: bool = typer.Option(False, help="Bypass 08:15-09:10 IST window guard"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress live progress lines on stderr"),
    db: Path | None = typer.Option(None, help="Override Explorer SQLite database path"),
) -> None:
    """Run the 08:30 IST overnight-news pre-market check."""
    res = run_premarket(
        db_path=db, dry_run=dry_run, notify=not dry_run, force_window=force_window,
        on_progress=_make_progress_printer(quiet),
    )
    typer.echo(json.dumps(res, indent=2, default=str))
    if not res.get("ok") and not res.get("skipped"):
        raise typer.Exit(1)


@app.command()
def execute(
    dry_run: bool = typer.Option(False, help="Simulate without recording fills"),
    force_window: bool = typer.Option(False, help="Bypass 09:20-15:15 IST window / holiday guard"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress live progress lines on stderr"),
    db: Path | None = typer.Option(None, help="Override Explorer SQLite database path"),
) -> None:
    """Run the 09:33 / 11:03 / 14:03 IST simulated execution & intraday check."""
    res = run_execute(
        db_path=db, dry_run=dry_run, notify=not dry_run, force_window=force_window,
        on_progress=_make_progress_printer(quiet),
    )
    typer.echo(json.dumps(res, indent=2, default=str))
    if not res.get("ok") and not res.get("skipped"):
        raise typer.Exit(1)


@app.command()
def status(db: Path | None = typer.Option(None, help="Override Explorer SQLite database path")) -> None:
    """Print Explorer & matched baseline book status, LLM usage, and shutdown metrics."""
    ecfg = load_explorer_config()
    estore = ExplorerStore(db or ecfg.get("db_path"))
    bid = str(ecfg.get("book_id", "sandbox_explorer"))
    base_id = str(ecfg.get("baseline_book_id", "sandbox_rules_baseline"))
    verdict = evaluate_shutdown(
        estore,
        book_id=bid,
        baseline_book_id=base_id,
        shutdown_cfg=ecfg.get("shutdown") or {},
        monthly_ai_cost_rs=(ecfg.get("llm_budget") or {}).get("monthly_ai_cost_rs"),
    )
    out = {
        "books": estore.books.list_books(),
        "open_positions": estore.books.open_qty_map(bid),
        "active_watchlist": len(estore.active_watchlist()),
        "open_journal": len(estore.list_journal(status="open")),
        "llm_usage": estore.total_llm_usage(),
        "shutdown_metrics": verdict.model_dump(mode="json"),
        "schedule": explorer_schedule_status(),
    }
    typer.echo(json.dumps(out, indent=2, default=str))


@app.command()
def resume(
    reason: str = typer.Option("manual operator restart", help="Audit reason for reactivating book"),
    db: Path | None = typer.Option(None, help="Override Explorer SQLite database path"),
) -> None:
    """Explicit manual command to reactivate a retired/halted Explorer book."""
    ecfg = load_explorer_config()
    estore = ExplorerStore(db or ecfg.get("db_path"))
    bid = str(ecfg.get("book_id", "sandbox_explorer"))
    estore.books.set_book_status(bid, "active", f"manual resume: {reason}")
    typer.echo(f"Book `{bid}` set to active ({reason}). Re-install schedule manually when ready.")


@app.command("backtest-charts")
def backtest_charts() -> None:
    """Run the 2019-22 dev / 2023-26 holdout chart entry & stop backtest."""
    run_chart_backtest()


@sched_app.command("install")
def sched_install() -> None:
    """Install staggered Explorer LaunchAgents (enable ONLY after clean Jan 1-4 Phase 1 rebalance!)."""
    res = install_explorer_schedules()
    for lbl, (p, ok, msg) in res.items():
        typer.echo(f"{lbl}: ok={ok} ({msg}) [{p}]")


@sched_app.command("uninstall")
def sched_uninstall() -> None:
    """Unload and remove all Explorer LaunchAgents."""
    for lbl, ok, msg in uninstall_explorer_schedules():
        typer.echo(f"{lbl}: ok={ok} ({msg})")


@sched_app.command("status")
def sched_status() -> None:
    """Show installed status of Explorer LaunchAgents."""
    typer.echo(json.dumps(explorer_schedule_status(), indent=2))
