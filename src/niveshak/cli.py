# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Niveshak CLI: analyze, sector, data, doctor, login, serve."""

from __future__ import annotations

import logging
import webbrowser
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from niveshak.models import InvestmentMemo, Rating

app = typer.Typer(
    add_completion=False,
    help="Multi-agent research advisor and autonomous paper-trading kernel for Indian equities (NSE/BSE).",
)
schedule_app = typer.Typer(
    add_completion=False,
    help="Manage unattended weekday macOS launchd scheduling for `niveshak watch`.",
)
kernel_app = typer.Typer(
    add_completion=False,
    help="Autonomous multi-book Trading Kernel on MegaBull (virtual money only; never touches portfolio.yaml).",
)
kernel_sched_app = typer.Typer(add_completion=False, help="Manage macOS launchd LaunchAgents for `niveshak kernel`.")
kernel_app.add_typer(kernel_sched_app, name="schedule")
app.add_typer(schedule_app, name="schedule")
app.add_typer(kernel_app, name="kernel")
app.add_typer(kernel_app, name="swarm", hidden=True)
console = Console()

RATING_STYLE = {Rating.BUY: "bold green", Rating.ACCUMULATE: "green", Rating.WATCHLIST: "yellow", Rating.AVOID: "bold red"}


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.ERROR, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("LiteLLM", "litellm", "httpx", "yfinance"):
        logging.getLogger(noisy).setLevel(logging.WARNING if verbose else logging.CRITICAL)


def _fmt_zone(z) -> str:
    return f"{z[0]:,.0f}–{z[1]:,.0f}" if z else "–"


def print_memo(m: InvestmentMemo, paths: dict | None = None) -> None:
    from rich.markup import escape

    from niveshak.analytics.macro import incident_note
    from niveshak.reports.render import review_badge, tranche_guidance

    needs_rev, badge_label, _ = review_badge(m)
    style = "bold yellow" if needs_rev else RATING_STYLE[m.rating]
    console.rule(f"[{style}]{m.symbol} · {badge_label} · {m.composite_score}/100[/]")
    px_str = f"Rs {m.price:,.2f}" if m.price is not None else "n/a"
    console.print(f"{m.name} · {m.industry} · price {px_str} · confidence {m.confidence}")
    if incident_note(m):
        console.print(f"[bold yellow]⚠️  {escape(incident_note(m))}[/]")
    if m.human_review:
        console.print(f"[bold yellow]⚠️  Human review requested:[/] {m.human_review}")
    t = Table(show_header=False, box=None, padding=(0, 2))
    comps = "  ".join(f"{k.replace('_', ' ')} {v}" for k, v in m.score_components.items())
    t.add_row("Scores", comps)
    t.add_row("Entry zone", _fmt_zone(m.entry_zone))
    t.add_row("Target zone", _fmt_zone(m.target_zone))
    t.add_row("Invalidation", f"{m.invalidation_price:,.2f} ({m.invalidation_rule})" if m.invalidation_price else "–")
    t.add_row("Reward:risk", str(m.reward_risk) if m.reward_risk is not None else "–")
    t.add_row("Horizon", f"{m.horizon_months[0]}–{m.horizon_months[1]} months")
    if m.position:
        t.add_row("Position", f"{m.position.qty} sh ≈ Rs {m.position.amount:,.0f} ({m.position.pct_capital}% of capital), "
                              f"risk Rs {m.position.risk_amount:,.0f}")
    tg = tranche_guidance(m)
    if tg:
        t.add_row("Tranche plan", f"[yellow]{tg}[/]")
    failed = [g.name for g in m.gates if not g.passed]
    t.add_row("Gates", "[red]failed: " + ", ".join(failed) + "[/]" if failed else "[green]all passed[/]")
    console.print(t)
    console.print("[bold]Thesis[/]")
    for b in m.thesis:
        console.print(f"  • {b}")
    if m.tax_advice:
        console.print(f"[bold]Tax[/] {m.tax_advice}")
    llm = ", ".join(m.llm_models) if m.llm_models else "none (deterministic)"
    console.print(f"[dim]LLM: {llm} · warnings: {len(m.warnings)}[/]")
    if paths:
        console.print(f"[dim]Report: {paths.get('html')}  ({paths.get('md')})[/]")


@app.command()
def analyze(
    symbols: list[str] = typer.Argument(..., help="NSE symbols, e.g. RELIANCE TCS"),
    capital: float = typer.Option(None, help="Capital for position sizing (Rs). Default: settings/portfolio."),
    portfolio: Path = typer.Option(None, help="portfolio.yaml with holdings for sector caps and tax advice"),
    no_llm: bool = typer.Option(False, "--no-llm", help="Deterministic report only (no LLM calls)"),
    no_research: bool = typer.Option(False, "--no-research", help="Skip the research agent, debate and valuation layer"),
    refresh: bool = typer.Option(False, help="Bypass cache and refetch data"),
    open_: bool = typer.Option(False, "--open", help="Open the HTML report in the browser"),
    pdf: bool = typer.Option(False, "--pdf", help="Also export an A4 PDF alongside the HTML report"),
    long_: bool = typer.Option(
        False, "--long", help="Generate the full audit-grade Long report instead of the 2-3p Short default"
    ),
    verbose: bool = typer.Option(False, "-v"),
):
    """Run the full multi-agent pipeline for one or more stocks."""
    _setup_logging(verbose)
    from niveshak.agents.graph import Pipeline, load_portfolio
    from niveshak.reports.render import to_html, to_markdown, to_pdf

    pipe = Pipeline()
    use, why = pipe.use_llm(not no_llm)
    if not no_llm and not use:
        console.print(f"[yellow]LLM unavailable ({why}); producing deterministic reports.[/]")
    pf = load_portfolio(portfolio)
    detail = "long" if long_ else "short"
    failures = 0
    for sym in symbols:
        with console.status(f"{sym}: starting") as status:
            try:
                st = pipe.run(sym, capital=capital, portfolio=pf, llm=not no_llm, refresh=refresh,
                              research=False if no_research else None,
                              on_step=lambda n, s=sym: status.update(f"{s}: {n.replace('_', ' ')} done"))
            except Exception as e:  # noqa: BLE001 - report and continue with the next symbol
                failures += 1
                console.print(f"[red]{sym}: failed: {e}[/]")
                continue
        paths = dict(st["paths"])
        if long_:
            base_html = Path(paths["html"])
            long_html = base_html.with_name(f"{st['memo'].symbol}_long.html")
            long_md = base_html.with_name(f"{st['memo'].symbol}_long.md")
            long_html.write_text(to_html(st["memo"], detail="long"), encoding="utf-8")
            long_md.write_text(to_markdown(st["memo"], detail="long"), encoding="utf-8")
            paths["html"], paths["md"] = str(long_html), str(long_md)
        print_memo(st["memo"], paths)
        if pdf:
            try:
                pdf_dest = Path(paths["html"]).with_suffix(".pdf")
                pdf_p = to_pdf(st["memo"], pdf_dest, detail=detail)
                console.print(f"[green]PDF ({detail}):[/] {pdf_p}")
            except Exception as e:  # noqa: BLE001
                console.print(f"[yellow]{sym}: PDF export failed: {e}[/]")
        if open_:
            webbrowser.open(Path(paths["html"]).resolve().as_uri())
    raise typer.Exit(1 if failures == len(symbols) else 0)


@app.command()
def pdf(
    symbols: list[str] = typer.Argument(..., help="Saved NSE symbol(s) to export to PDF, e.g. APARINDS SAILIFE"),
    day: str = typer.Option(None, "--date", help="Report date folder YYYY-MM-DD (default: latest saved memo per symbol)"),
    out: Path = typer.Option(None, "--out", help="Output directory (default: alongside the saved HTML memo)"),
    long_: bool = typer.Option(False, "--long", help="Export the full audit Long report instead of the 2-3p Short default"),
    open_: bool = typer.Option(False, "--open", help="Open generated PDF(s) after export"),
):
    """Export saved memo(s) to A4 PDF on demand (2-3 page Short format by default; pass --long for full audit PDF)."""
    from niveshak.config import get_settings
    from niveshak.reports.render import load_memo, to_pdf

    root = Path(get_settings()["reports_dir"])
    detail = "long" if long_ else "short"
    suffix = "_long" if long_ else ""
    failures = 0
    for raw_sym in symbols:
        sym = raw_sym.strip().upper()
        json_path: Path | None = None
        if day:
            cand = root / day / f"{sym}.json"
            if cand.exists():
                json_path = cand
        elif root.exists():
            for folder in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True):
                cand = folder / f"{sym}.json"
                if cand.exists():
                    json_path = cand
                    break
        if json_path is None:
            for_day = f" for {day}" if day else ""
            console.print(f"[red]{sym}: no saved memo found{for_day}. Run `niveshak analyze {sym}` first.[/]")
            failures += 1
            continue
        memo = load_memo(json_path)
        dest = (out / f"{sym}_{memo.as_of}{suffix}.pdf") if out else json_path.with_name(f"{sym}{suffix}.pdf")
        try:
            written = to_pdf(memo, dest, detail=detail)
            console.print(f"[green]PDF saved ({detail}):[/] {written}")
            if open_:
                webbrowser.open(written.resolve().as_uri())
        except Exception as e:  # noqa: BLE001
            console.print(f"[red]{sym}: PDF export failed: {e}[/]")
            failures += 1
    raise typer.Exit(1 if failures == len(symbols) else 0)


@app.command()
def sector(
    industry: str = typer.Argument(..., help='Nifty 500 industry, e.g. "Information Technology"'),
    top: int = typer.Option(3, help="Run the full pipeline on the top N"),
    shortlist: int = typer.Option(10, help="Show this many momentum leaders"),
    capital: float = typer.Option(None),
    no_llm: bool = typer.Option(False, "--no-llm"),
    verbose: bool = typer.Option(False, "-v"),
):
    """Rank a sector by 12-1 momentum (the evidence-backed factor), then run the full pipeline on the leaders."""
    _setup_logging(verbose)
    from niveshak.config import get_settings
    from niveshak.data.service import get_service

    ds = get_service()
    members = ds.sector_members(industry)
    if not members:
        n5 = ds.nifty500()
        names = sorted(n5.data["industry"].unique()) if n5.ok else []
        console.print(f"[red]No Nifty 500 members for '{industry}'.[/] Industries: {', '.join(names)}")
        raise typer.Exit(1)
    uni = ds.momentum_universe(get_settings()["ratings"].get("momentum_universe", "nifty200"))
    moms = {}
    with console.status(f"Momentum screen of {len(members)} stocks") as status:
        for i, sym in enumerate(members, 1):
            status.update(f"Momentum screen {i}/{len(members)}: {sym}")
            env = ds.prices(sym)
            if env.ok and len(env.data) > 253:
                c = env.data["Close"]
                moms[sym] = float((c.iloc[-22] / c.iloc[-253] - 1) * 100)
    ranked = sorted(moms.items(), key=lambda kv: kv[1], reverse=True)
    t = Table(title=f"{industry}: 12-1 momentum screen ({len(members)} members)")
    for c in ("#", "Symbol", "12-1 momentum %", "Percentile vs universe"):
        t.add_column(c)
    for i, (sym, m) in enumerate(ranked[:shortlist], 1):
        pct = f"{(uni.data < m).mean() * 100:.0f}" if uni.ok else "–"
        t.add_row(str(i), sym, f"{m:+.1f}", pct)
    console.print(t)
    ranked = [{"symbol": sym} for sym, _ in ranked]
    leaders = [r["symbol"] for r in ranked[:top]]
    if leaders:
        analyze(
            leaders, capital=capital, portfolio=None, no_llm=no_llm, no_research=False,
            refresh=False, open_=False, pdf=False, long_=False, verbose=verbose,
        )


@app.command()
def data(symbol: str, refresh: bool = typer.Option(False), verbose: bool = typer.Option(False, "-v")):
    """Show every dataset fetched for a symbol, with source, freshness and warnings."""
    _setup_logging(verbose)
    from niveshak.data.service import get_service

    ds = get_service()
    inst = ds.resolve(symbol)
    console.print(inst)
    t = Table(title=f"{inst.symbol} data")
    for c in ("dataset", "source", "as of", "stale", "size", "warnings"):
        t.add_column(c, overflow="fold")
    for k, env in ds.gather(inst, refresh=refresh).items():
        d = env.data
        size = "–" if d is None else (f"{d.shape[0]}x{d.shape[1]}" if hasattr(d, "shape") else str(len(d)))
        t.add_row(k, env.source or "[red]unavailable[/]", str(env.as_of or ""), "yes" if env.stale else "",
                  size, "; ".join(env.warnings)[:200])
    console.print(t)


@app.command()
def scan(
    universe: str = typer.Argument("nifty50", help="nifty50 | nifty100 | nifty200 | nifty500 | path to a file of symbols"),
    llm: bool = typer.Option(False, "--llm/--no-llm", help="Use LLM agents (costlier); ratings are identical either way"),
    research_buys: bool = typer.Option(
        False,
        "--research-buys",
        help="Tiered mode: screen fast first, then run full LLM + research/debate on BUY candidates only",
    ),
    prefilter: bool | None = typer.Option(
        None,
        "--prefilter/--no-prefilter",
        help="Two-stage fast scan: bulk 12-1m momentum screen first, then full pipeline on top candidates + "
             "holdings/watchlist (auto-enabled for >250-stock universes like nifty500)",
    ),
    portfolio: Path = typer.Option(
        None, help="Optional portfolio.yaml (always includes holdings & watchlist in scan; powers Option 1/2 digest)"
    ),
    notify: bool = typer.Option(
        False, "--notify", help="Send a Telegram/Webex opportunity digest of new BUY upgrades & Option 1/2 picks"
    ),
    capital: float = typer.Option(None),
    limit: int = typer.Option(None, help="Only the first N symbols"),
    verbose: bool = typer.Option(False, "-v"),
):
    """Run the pipeline over a universe or watchlist, record every signal, and show new BUYs / rating changes.
    Designed for unattended scheduling (cron/launchd); checkpointing is disabled to avoid disk bloat."""
    _setup_logging(verbose)
    import traceback

    from niveshak.agents.graph import load_portfolio, portfolio_symbols
    from niveshak.config import get_settings
    from niveshak.data.service import get_service, prefilter_by_momentum
    from niveshak.watch.notify import notify_failure

    wcfg: dict | None = None
    try:
        s = get_settings()
        wcfg = s.get("watch") or {}
        ds = get_service()
        path = Path(universe)
        if path.exists():
            symbols = [ln.strip().upper() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
        else:
            symbols = ds.index_members(universe)
        if not symbols:
            msg = f"No symbols for '{universe}'."
            console.print(f"[red]{msg}[/]")
            if notify:
                notify_failure(f"niveshak scan ({universe})", msg, watch_cfg=wcfg)
            raise typer.Exit(1)

        pf_path = portfolio or (Path("portfolio.yaml") if notify and Path("portfolio.yaml").exists() else None)
        pf = load_portfolio(pf_path)
        held_list, watch_list = portfolio_symbols(pf)
        must_include = held_list + watch_list
        total_universe_size = len(symbols)

        use_prefilter = (len(symbols) > 250) if prefilter is None else bool(prefilter)
        used_prefilter = False
        if use_prefilter:
            ref_uni = str(s["ratings"].get("momentum_universe", "nifty200"))
            pct_min = float(s["ratings"].get("momentum_pct_min", 80))
            buf = float((s.get("watch") or {}).get("scan_prefilter_buffer_pct", 5.0))
            cutoff_pct = max(0.0, pct_min - buf)
            with console.status(f"Stage 1 momentum pre-filter ({len(symbols)} stocks vs {ref_uni})"):
                cand_env = ds.momentum_for_symbols(symbols, cache_key=None if path.exists() else universe)
                ref_env = ds.momentum_universe(ref_uni)
            if cand_env.ok and ref_env.ok and len(cand_env.data) > 0 and len(ref_env.data) > 0:
                symbols, dropped = prefilter_by_momentum(
                    symbols, cand_env.data, ref_env.data, cutoff_pct=cutoff_pct, must_include=must_include
                )
                used_prefilter = True
                console.print(
                    f"[cyan]Stage 1 pre-filter:[/] {len(symbols)} finalists "
                    f"(top {100.0 - cutoff_pct:g}% vs {ref_uni} + {len(must_include)} held/watchlist; "
                    f"skipped {dropped} below-cutoff stocks)"
                )
            else:
                console.print("[yellow]Stage 1 momentum pre-filter unavailable; falling back to full scan.[/]")
                existing_set = set(symbols)
                symbols = list(symbols) + [x for x in must_include if x not in existing_set]
        elif must_include and not limit:
            existing_set = set(symbols)
            extra = [x for x in must_include if x not in existing_set]
            if extra:
                symbols = list(symbols) + extra
                console.print(
                    f"[dim]Included {len(extra)} portfolio/watchlist symbol(s) outside {universe}: "
                    f"{', '.join(extra)}[/]"
                )

        symbols = symbols[:limit] if limit else symbols
        from niveshak.kernel.cycle import run_universe_scan

        with console.status("scanning") as status:
            rows, failures = run_universe_scan(
                symbols,
                ds=ds,
                capital=capital,
                llm=llm,
                research_buys=research_buys,
                persist_shared_state=True,
                on_progress=lambda i, tot, sym: status.update(f"[{i}/{tot}] {sym}"),
            )
        order = {"BUY": 0, "ACCUMULATE ON DIPS": 1, "WATCHLIST": 2, "AVOID": 3}
        rows.sort(key=lambda r: (order[r[0].rating.value], -r[0].composite_score))
        scope_lbl = f"{len(rows)}/{total_universe_size} finalists" if used_prefilter else f"{len(rows)} analysed"
        t = Table(title=f"Scan: {universe} ({scope_lbl}, {len(failures)} failed)")
        for c in ("Symbol", "Rating", "Score", "Price", "Target", "Stop", "R:R", "Change", "Confidence"):
            t.add_column(c)
        for m, prev in rows:
            change = "" if prev in (None, m.rating.value) else f"{prev} → {m.rating.value}"
            px = f"{m.price:,.2f}" if m.price is not None else "–"
            t.add_row(m.symbol, f"[{RATING_STYLE[m.rating]}]{m.rating.value}[/]", str(m.composite_score), px,
                      _fmt_zone(m.target_zone), f"{m.invalidation_price:,.0f}" if m.invalidation_price else "–",
                      str(m.reward_risk or "–"), change, m.confidence)
        console.print(t)
        cr = None
        if len(rows) >= 10:
            from niveshak.analytics.crowding import analyze_momentum_crowding, load_latest_crowding, save_crowding

            scanned_memos = [m for m, _ in rows]
            pmap = {}
            for m in scanned_memos:
                if m.rating == Rating.BUY or ((m.facts.get("technical").metrics if m.facts.get("technical") else {}).get(
                    "momentum_pct_rank") or 0) >= 80:
                    env = ds.prices(m.symbol)
                    if env.ok and env.data is not None and not env.data.empty:
                        pmap[m.symbol] = env.data
            prev_rest_pe = None
            if used_prefilter:
                prev_cr = load_latest_crowding(Path(s["reports_dir"]))
                if prev_cr and prev_cr[1].rest_median_pe:
                    prev_rest_pe = prev_cr[1].rest_median_pe
            cr = analyze_momentum_crowding(
                scanned_memos,
                pmap,
                prefiltered=used_prefilter,
                baseline_rest_pe=prev_rest_pe,
                total_universe_size=total_universe_size,
            )
            save_crowding(Path(s["reports_dir"]) / cr.as_of.isoformat(), cr)
            cstyle = {"LOW": "green", "MODERATE": "cyan", "ELEVATED": "yellow", "CROWDED": "bold red"}[cr.level]
            console.print(
                f"[{cstyle}]Momentum crowding: {cr.level} ({cr.crowding_score}/100)[/] · "
                f"Top P/E {cr.top_median_pe}x vs rest {cr.rest_median_pe}x ({cr.pe_premium_ratio}x) · "
                f"Top sector {cr.top_sector} {cr.top_sector_pct}% (HHI {cr.sector_hhi}) · "
                f"Corr 63d/252d: {cr.corr_63d}/{cr.corr_252d}"
            )
            console.print(f"[dim]{cr.guidance}[/]")
        if notify:
            if not rows:
                notify_failure(
                    f"niveshak scan ({universe})",
                    f"Scan analysed 0/{len(symbols)} stocks ({len(failures)} failed)",
                    detail="\n".join(failures[:10]),
                    watch_cfg=wcfg,
                )
            else:
                from niveshak.watch.notify import dispatch_markdown, format_scan_digest

                held_syms = set(held_list)
                watch_syms = set(watch_list)
                pcfg = s.get("portfolio") or {}
                digest = format_scan_digest(
                    universe,
                    rows,
                    held_symbols=held_syms,
                    watchlist_symbols=watch_syms,
                    crowding=cr,
                    ranking_metric=str(pcfg.get("ranking_metric", "momentum_12_1")),
                    top_n=int(wcfg.get("scan_top_opportunities", 5)),
                    portfolio=pf if pf else None,
                    portfolio_cfg=pcfg,
                    tax_cfg=s.get("tax") or {},
                    total_universe_size=total_universe_size if used_prefilter else None,
                    capital=capital,
                )
                if digest:
                    day_dir = Path(s["reports_dir"]) / rows[0][0].as_of.isoformat()
                    day_dir.mkdir(parents=True, exist_ok=True)
                    digest_p = day_dir / "scan_digest.md"
                    digest_p.write_text(digest + "\n", encoding="utf-8")
                    delivery = dispatch_markdown(f"Niveshak Scan ({universe})", digest, wcfg, spool_on_failure=True)
                    for ch, (ok, msg) in delivery.items():
                        tag = "[green]sent[/]" if ok else "[yellow]not sent[/]"
                        if ch == "outbox":
                            tag = "[yellow]queued for Telegram retry[/]"
                        console.print(f"  notify:{ch:9s} {tag} ({msg})")
                    console.print(f"[dim]Scan digest saved: {digest_p}[/]")
                else:
                    console.print("[dim]No new BUY upgrades or opportunities to notify.[/]")
                if failures and (len(failures) / max(len(symbols), 1) >= 0.20):
                    notify_failure(
                        f"niveshak scan ({universe})",
                        f"Scan degraded: {len(failures)}/{len(symbols)} symbols failed",
                        detail="\n".join(failures[:10]),
                        watch_cfg=wcfg,
                    )
        for f in failures:
            console.print(f"[red]{f}[/]")
    except (typer.Exit, KeyboardInterrupt):
        raise
    except Exception as e:
        if notify:
            notify_failure(
                f"niveshak scan ({universe})",
                f"Unhandled {type(e).__name__}: {e}",
                detail=traceback.format_exc()[-1400:],
                watch_cfg=wcfg,
            )
        raise


@app.command()
def allocate(
    day: str = typer.Option(None, "--date", help="Report date folder YYYY-MM-DD (default: latest reports dir)"),
    capital: float = typer.Option(None, help="Total portfolio capital in Rs (default: portfolio/settings)"),
    portfolio: Path = typer.Option(None, help="portfolio.yaml with existing holdings for sector caps and LTCG hysteresis"),
    max_single_share_pct: float = typer.Option(
        None,
        "--max-single-share-pct",
        help="Allow 1 share of an expensive NSE stock up to this % of capital (default: settings.portfolio.max_single_share_pct)",
    ),
    max_trades_per_day: int = typer.Option(
        None,
        "--max-trades-per-day",
        "--max-trades",
        help="Cap actionable orders (BUY/ADD/TRIM/EXIT) for today; excess orders queue for next session (0 = unlimited)",
    ),
    audit: bool | None = typer.Option(
        None,
        "--audit/--no-audit",
        help="Auto-LLM-audit selected unaudited BUY/ADD picks (skips already-audited memos; default from settings)",
    ),
    audit_all: bool = typer.Option(
        False,
        "--audit-all",
        help="Audit queued next-day BUY/ADD orders too, not only today's batch under max_trades_per_day",
    ),
    exclude_human_review: bool = typer.Option(
        False,
        "--exclude-human-review",
        help="Automatically swap out BUY picks flagged with Debate Judge human_review hold for the next-ranked BUY",
    ),
    verbose: bool = typer.Option(False, "-v"),
):
    """Build a capital-constrained, sector-capped, regime-throttled, LTCG-aware portfolio plan from saved scan memos."""
    _setup_logging(verbose)
    from datetime import date

    from niveshak.agents.graph import Pipeline, load_portfolio
    from niveshak.agents.llm import ensure_ssl_cert_file, llm_ready
    from niveshak.analytics.portfolio import allocate as build_plan
    from niveshak.analytics.portfolio import allocate_with_audit, unaudited_buy_symbols
    from niveshak.config import get_settings
    from niveshak.reports.render import load_memo

    s = get_settings()
    root = Path(s["reports_dir"])
    if day:
        folder = root / day
    else:
        dirs = sorted([p for p in root.iterdir() if p.is_dir() and any(p.glob("*.json"))], reverse=True) if root.exists() else []
        if not dirs:
            console.print("[red]No saved memos found. Run `niveshak scan nifty200` first.[/]")
            raise typer.Exit(1)
        folder = dirs[0]
    today_folder = root / date.today().isoformat()
    memos = []
    skip_json = {"portfolio_plan.json", "crowding.json"}
    for p in sorted(folder.glob("*.json")):
        if p.name in skip_json:
            continue
        try:
            m = load_memo(p)
            # If viewing an older --date folder, reuse any LLM-audited memo already generated today without mutating `folder`.
            if folder != today_folder and not m.llm_models:
                today_p = today_folder / p.name
                if today_p.exists():
                    try:
                        m_today = load_memo(today_p)
                        if m_today.llm_models:
                            m = m_today
                    except Exception:  # noqa: BLE001
                        pass
            memos.append(m)
        except Exception:  # noqa: BLE001
            continue
    if not memos:
        console.print(f"[red]No readable memos in {folder}.[/]")
        raise typer.Exit(1)
    pf = load_portfolio(portfolio)
    cap = float(capital or pf.get("capital") or s["risk"]["capital"])
    pcfg = dict(s.get("portfolio", {}))
    if max_single_share_pct is not None:
        pcfg["max_single_share_pct"] = max_single_share_pct
    if max_trades_per_day is not None:
        pcfg["max_trades_per_day"] = max_trades_per_day
    elif pf.get("max_trades_per_day") is not None:
        pcfg["max_trades_per_day"] = int(pf["max_trades_per_day"])
    if exclude_human_review:
        pcfg["exclude_human_review"] = True

    do_audit = bool(pcfg.get("audit_buys", True)) if audit is None else bool(audit)
    audit_errors: list[str] = []
    audited_syms: list[str] = []
    if do_audit:
        ensure_ssl_cert_file()
        probe = build_plan(memos, cap, pcfg, s.get("tax", {}), pf)
        pending = unaudited_buy_symbols(probe, today_only=not audit_all)
        if pending:
            ok_q, why_q = llm_ready(s["llm"]["quick_model"])
            ok_d, why_d = llm_ready(s["llm"]["deep_model"])
            if not (ok_q and ok_d):
                console.print(
                    f"[yellow]LLM audit skipped ({why_q or why_d}); showing deterministic memos. "
                    "Run `niveshak login` or pass `--no-audit`.[/]"
                )
                plan = probe
            else:
                pipe = Pipeline(checkpoint=False)
                done_count = 0
                with console.status(f"LLM-auditing {len(pending)} selected BUY pick(s)...") as status:
                    def _run_audit(sym: str):
                        nonlocal done_count
                        done_count += 1
                        tot = max(len(pending), done_count)
                        status.update(f"[{done_count}/{tot}] LLM-auditing {sym} (concalls, filings, debate)...")
                        st = pipe.run(sym, capital=cap, portfolio=pf, llm=True, research=True)
                        m_out = st["memo"]
                        html_p = (st.get("paths") or {}).get("html")
                        # Historical `--date` folders stay immutable; audited memos live in `reports/<today>/`.
                        return m_out, str(html_p) if html_p else None

                    plan, audited_map, audit_errors, _ = allocate_with_audit(
                        memos, cap, pcfg, s.get("tax", {}), pf, auditor=_run_audit, audit_all=audit_all
                    )
                    audited_syms = list(audited_map.keys())
        else:
            plan = probe
    else:
        plan = build_plan(memos, cap, pcfg, s.get("tax", {}), pf)

    for r in plan.rows:
        if not r.report_path:
            if r.llm_audited and (today_folder / f"{r.symbol}.html").exists():
                r.report_path = str(today_folder / f"{r.symbol}.html")
            elif (folder / f"{r.symbol}.html").exists():
                r.report_path = str(folder / f"{r.symbol}.html")

    console.rule(f"[bold]Portfolio Plan ({folder.name}) · Capital Rs {cap:,.0f}[/]")
    if audited_syms:
        console.print(f"[green]LLM-audited {len(audited_syms)} selected BUY pick(s):[/] {', '.join(audited_syms)}")
    for err in audit_errors:
        console.print(f"[yellow]Audit warning:[/] {err}")
    if len(memos) < 20:
        console.print(
            f"[yellow]Note:[/] {folder.name} only contains {len(memos)} memo(s). "
            f"Pass `--date YYYY-MM-DD` for a full scan folder or run `niveshak scan nifty200` first."
        )
    memo_syms = {m.symbol for m in memos}
    missing_held = sorted({str(h.get("symbol") or "").upper() for h in (pf.get("holdings") or [])} - memo_syms - {""})
    if missing_held:
        console.print(f"[yellow]Holdings not present in {folder.name} memos:[/] {', '.join(missing_held)}")
    limit_str = f" · Daily trade limit: {plan.max_trades_per_day}" if plan.max_trades_per_day else ""
    console.print(
        f"Regime: {plan.market_regime} · VIX: {plan.india_vix} · Target deployed: {plan.target_invested_pct}% · "
        f"Actual deployed: Rs {plan.deployed_amount:,.0f} ({plan.deployed_pct}%) · "
        f"Cash: Rs {plan.cash_amount:,.0f} ({plan.cash_pct}%){limit_str}"
    )

    def _render_alloc_table(title: str, sub_rows: list) -> None:
        t = Table(title=title)
        for c in (
            "Action", "Symbol", "Industry", "Rank", "Price", "Stop",
            "Existing", "Target Qty", "Delta", "Amount (Rs)", "% Cap", "Audit", "Conf", "Note",
        ):
            t.add_column(c)
        for r in sub_rows:
            stop_str = f"{r.stop_price:,.2f}" if r.stop_price is not None else "–"
            aud_str = "[green]LLM[/]" if r.llm_audited else "[dim]det[/]"
            conf_short = {"high": "high", "medium": "med", "low": "low"}.get(r.confidence, r.confidence or "–")
            if r.judge_side:
                conf_str = f"{conf_short} ({r.judge_side.title()})"
            else:
                conf_str = conf_short
            t.add_row(
                r.action, r.symbol, r.industry, str(r.rank_score or "–"), f"{r.price:,.2f}", stop_str,
                str(r.existing_qty), str(r.target_qty), f"{r.delta_qty:+d}",
                f"{r.target_amount:,.0f}", f"{r.target_pct:.1f}%", aud_str, conf_str, r.reason,
            )
        console.print(t)

    if plan.deferred_trades > 0:
        today_rows = [r for r in plan.rows if r.delta_qty != 0 and r.execute_today]
        queued_rows = [r for r in plan.rows if r.delta_qty != 0 and not r.execute_today]
        hold_rows = [r for r in plan.rows if r.delta_qty == 0]
        total_orders = plan.today_trades + plan.deferred_trades
        _render_alloc_table(
            f"Today's trades ({plan.today_trades} of {total_orders} orders · daily limit {plan.max_trades_per_day})",
            today_rows,
        )
        _render_alloc_table(f"Queued for next trading day ({plan.deferred_trades} order(s))", queued_rows)
        if hold_rows:
            _render_alloc_table(f"Current holdings to keep ({len(hold_rows)} position(s))", hold_rows)
    else:
        _render_alloc_table(f"Target allocations ({len(plan.rows)} rows from {len(memos)} memos)", plan.rows)
    console.print("[dim]Stop = weekly-close stop-loss (invalidation price); check Friday's close before exiting.[/]")
    review_rows = [
        r for r in plan.rows
        if r.action in ("BUY", "ADD") and r.execute_today
        and (r.human_review or r.judge_side == "bear" or r.security_incident)
    ]
    if review_rows:
        console.print("[bold yellow]Review before buying (Debate Judge caution / human review hold / incident):[/]")
        for r in review_rows:
            tags = []
            if r.human_review:
                tags.append("⚠️ human review hold")
            elif r.judge_side == "bear":
                tags.append(f"Bear stronger ({r.confidence})")
            if r.security_incident:
                tags.append(r.security_incident)
            console.print(f"  [yellow]{r.symbol}[/] ({'; '.join(tags)}) → {r.report_path or 'run niveshak analyze'}")
    buy_reports = [
        r for r in plan.rows
        if r.action in ("BUY", "ADD") and r.execute_today and r.report_path and r not in review_rows
    ]
    if buy_reports:
        console.print("[dim]Reports for today's buys: " + "  ".join(f"{r.symbol}={r.report_path}" for r in buy_reports) + "[/]")
    if plan.swap_suggestions:
        sw = Table(title="Option 2 · Funded Swap Ideas (sell weaker holding → buy stronger skipped BUY)")
        for c in (
            "Buy", "Buy Rank", "Buy Qty (Rs)", "Sell", "Sell Rank", "Sell Qty",
            "Net Proceeds", "Est. Tax+Cost", "Upgrade", "Note",
        ):
            sw.add_column(c)
        for s_item in plan.swap_suggestions:
            friction = s_item.est_sell_tax + s_item.est_switch_costs
            topup_s = f" (+Rs {s_item.cash_topup_needed:,.0f} cash)" if s_item.cash_topup_needed > 0 else ""
            sw.add_row(
                f"{s_item.buy_symbol} ({s_item.buy_industry})",
                f"{s_item.buy_rank:g}",
                f"{s_item.buy_qty} sh (Rs {s_item.buy_amount:,.0f}){topup_s}",
                f"{s_item.sell_symbol} ({s_item.sell_industry})",
                f"{s_item.sell_rank:g}",
                f"{s_item.sell_qty} sh",
                f"Rs {s_item.sell_proceeds_net:,.0f}",
                f"Rs {friction:,.0f}",
                f"+{s_item.rank_upgrade:g}",
                s_item.note,
            )
        console.print(sw)
    if plan.sector_weights:
        console.print("[bold]Sector weights:[/] " + "  ".join(f"{k} {v}%" for k, v in plan.sector_weights.items()))
    if plan.skipped_buys:
        top_skip = ", ".join(f"{x['symbol']} ({x['reason']})" for x in plan.skipped_buys[:5])
        console.print(f"[dim]Skipped {len(plan.skipped_buys)} BUY(s): {top_skip}[/]")
    out_json = folder / "portfolio_plan.json"
    out_json.write_text(plan.model_dump_json(indent=2))
    console.print(f"[dim]Saved: {out_json}[/]")


@app.command()
def review(verbose: bool = typer.Option(False, "-v")):
    """Mark recorded signals to market, close those whose exit triggered, run deterministic post-mortems,
    check rolling live drift, and show whether the autonomy criteria are met."""
    _setup_logging(verbose)
    from niveshak.config import get_settings
    from niveshak.data.providers.yahoo import NIFTY500
    from niveshak.data.service import get_service
    from niveshak.learning.calibration import drift_status
    from niveshak.learning.reflector import run_postmortems
    from niveshak.ledger import Ledger, readiness, rules_version, track_record

    ds = get_service()
    ledger = Ledger(ds.store)
    bench = ds.index_prices(NIFTY500)
    if not bench.ok:
        console.print("[red]Nifty 500 prices unavailable; cannot review.[/]")
        raise typer.Exit(1)
    champ_rule = rules_version()
    closed = ledger.review(lambda s: ds.prices(s).data, bench.data)
    champ_closed = [c for c in closed if c.get("rules") == champ_rule]
    shadow_closed = [c for c in closed if c.get("rules") != champ_rule]
    for c in champ_closed:
        console.print(f"closed {c['symbol']} ({c['rating']} {c['as_of']}): {c['exit_reason']} on {c['exit_date']}, "
                      f"return {c['ret_pct']}%, excess {c['excess_pct']} pp")
    if shadow_closed:
        console.print(f"[dim]Also closed {len(shadow_closed)} shadow-challenger signal(s): "
                      + ", ".join(f"{c['symbol']}[{c['rules']}]" for c in shadow_closed[:8])
                      + ("..." if len(shadow_closed) > 8 else "") + "[/]")
    created = run_postmortems(ledger, ds.store, prices_for=lambda s: ds.prices(s).data, use_llm=False)
    if created:
        console.print(f"[cyan]Recorded {len(created)} new post-mortem lesson(s) into memory.[/]")
    rows = ledger.rows()
    rec = track_record(rows)
    t = Table(title="Live paper track record (excess vs Nifty 500)")
    for col in ("Rating", "Signals", "Open", "Closed", "Closed mean excess", "Hit rate", "t-stat", "Open mean excess", "Exits"):
        t.add_column(col)
    for rating in ("BUY", "ACCUMULATE ON DIPS", "WATCHLIST", "AVOID"):
        r = rec.get(rating)
        if r:
            t.add_row(rating, str(r["signals"]), str(r["open"]), str(r["closed"]), str(r["closed_mean_excess_pct"]),
                      str(r["closed_hit_rate_pct"]), str(r["closed_t_stat"]), str(r["open_mean_excess_pct"]), str(r["exits"]))
    console.print(t)
    drift = drift_status(rows, get_settings().get("learning"))
    if drift["alert"]:
        console.print("[bold red]⚠️  LIVE DRIFT / ROLLBACK ALERT:[/] " + "; ".join(drift["reasons"]))
    ready = readiness(rec)
    console.rule("[bold green]AUTONOMY: READY[/]" if ready["ready"] else "[bold yellow]AUTONOMY: NOT READY[/]")
    for name, ok in ready["checks"].items():
        console.print(f"  {'✅' if ok else '❌'} {name}")
    if not ready["ready"]:
        console.print("[dim]Until every check passes, treat ratings as research to verify, not instructions.[/]")


@app.command()
def learn(
    llm: bool = typer.Option(False, "--llm/--no-llm", help="Use LLM for deeper post-mortem root-cause synthesis"),
    verbose: bool = typer.Option(False, "-v"),
):
    """Run all 3 closed-loop learning tiers: post-mortem lessons, calibration/error diagnostics, and shadow
    challenger evaluation (generates HITL promotion proposals; never mutates live config automatically)."""
    _setup_logging(verbose)
    from niveshak.config import get_settings
    from niveshak.data.service import get_service
    from niveshak.learning.calibration import calibration_report, drift_status, error_digest
    from niveshak.learning.challengers import CHALLENGERS, ProposalStore, compare_challengers
    from niveshak.learning.reflector import LessonStore, run_postmortems
    from niveshak.ledger import Ledger

    s = get_settings()
    ds = get_service()
    led = Ledger(ds.store)
    lcfg = s.get("learning", {})

    # Loop 1: Post-mortems
    new_lessons = run_postmortems(
        led, ds.store, prices_for=lambda sym: ds.prices(sym).data, use_llm=llm,
        model=s["llm"].get("quick_model"), llm_cfg=s["llm"],
    )
    all_lessons = LessonStore(ds.store).all(limit=10)
    console.rule(f"[bold]Loop 1 · Episodic Lessons ({len(new_lessons)} new, {len(all_lessons)} recent shown)[/]")
    if all_lessons:
        lt = Table()
        for c in ("ID", "Date", "Symbol", "Class", "Excess", "Lesson"):
            lt.add_column(c, overflow="fold")
        for ls in all_lessons:
            lt.add_row(f"L.{ls['id']}", str(ls["resolved_at"]), ls["symbol"], ls["error_class"],
                       f"{ls['excess_pct']:+.1f} pp" if ls["excess_pct"] is not None else "–", ls["lesson_text"])
        console.print(lt)
    else:
        console.print("[dim]No closed signals yet; lessons populate automatically as `niveshak review` closes trades.[/]")

    # Loop 2: Calibration & error telemetry
    rows = led.rows()
    cal = calibration_report(rows)
    drift = drift_status(rows, lcfg)
    err = error_digest(led.error_rows())
    console.rule(
        f"[bold]Loop 2 · Calibration & Error Telemetry ({cal['closed_buy_total']} closed BUY, {err['total']} errors)[/]"
    )
    for sec, label in (("by_confidence", "By confidence"), ("by_human_review", "By Judge human_review"),
                       ("by_judge_side", "By Judge side"), ("by_regime", "By market regime"), ("by_risk_flag", "By risk flag")):
        grp = cal.get(sec)
        if grp:
            ct = Table(title=label)
            for c in ("Bucket", "N", "Mean excess", "Hit rate", "Stop rate", "Mean MAE"):
                ct.add_column(c)
            for k, v in grp.items():
                ct.add_row(k, str(v["n"]), str(v["mean_excess_pct"]), str(v["hit_rate_pct"]),
                           str(v["stop_rate_pct"]), str(v["mean_mae_pct"]))
            console.print(ct)
    if drift["alert"]:
        console.print("[bold red]⚠️  DRIFT ALERT:[/] " + "; ".join(drift["reasons"]))
    if err["by_agent_kind"]:
        et = Table(title="Recurring verification / data errors")
        for c in ("Agent", "Kind", "Count", "Latest example"):
            et.add_column(c, overflow="fold")
        for item in err["by_agent_kind"][:8]:
            et.add_row(item["agent"], item["kind"], str(item["count"]), item["example"])
        console.print(et)
        for h in err["hints"]:
            console.print(f"  [yellow]Hint:[/] {h}")

    # Loop 3: Shadow challengers & HITL proposals
    cmp = compare_challengers(led, lcfg)
    pstore = ProposalStore(ds.store)
    console.rule(f"[bold]Loop 3 · Shadow Challengers vs Champion ({cmp['champion_rule']})[/]")
    stbl = Table()
    for c in (
        "Strategy", "Open", "Closed", "Mean excess", "Net after tax", "Hit rate",
        "t-stat", "Delta net", "Top-10% Kept", "Stop Δ", "Eligible",
    ):
        stbl.add_column(c)
    ch = cmp["champion"]
    stbl.add_row(f"[bold]{cmp['champion_rule']} (champion)[/]", str(ch["open"]), str(ch["closed"]),
                 str(ch["mean_excess_pct"]), str(ch["mean_net_ret_pct"]), str(ch["hit_rate_pct"]),
                 str(ch["t_stat"]), "–", "100%", f"{ch['stop_rate_pct']}%" if ch.get("stop_rate_pct") is not None else "–",
                 "active")
    for b in cmp["challengers"]:
        tail_s = f"{b['right_tail_retained_pct']}%" if b["right_tail_retained_pct"] is not None else "–"
        stop_d = f"{b['stop_rate_delta_pp']:+.1f} pp" if b["stop_rate_delta_pp"] is not None else "–"
        stbl.add_row(
            f"shadow:{b['name']}", str(b["open"]), str(b["closed"]), str(b["mean_excess_pct"]),
            str(b["mean_net_ret_pct"]), str(b["hit_rate_pct"]), str(b["t_stat"]),
            f"{b['delta_net_ret_pp']:+.2f} pp" if b["delta_net_ret_pp"] is not None else "–",
            tail_s, stop_d,
            "[green]YES[/]" if b["eligible"] else "no",
        )
        if b["eligible"]:
            spec = CHALLENGERS[b["name"]]
            pid = pstore.create_if_new(
                b["name"],
                f"Promote {b['name']}: net return {b['delta_net_ret_pp']:+.2f} pp vs champion (n={b['closed']}, t={b['t_stat']})",
                b,
                spec.config_patch,
            )
            if pid:
                console.print(f"[bold green]Created HITL proposal #{pid} for shadow:{b['name']}.[/] "
                              f"Review & apply with `niveshak promote {pid}`.")
    console.print(stbl)
    pending = pstore.list("pending")
    if pending:
        console.print("[bold]Pending proposals awaiting approval:[/]")
        for p in pending:
            console.print(
                f"  #{p['id']} [{p['challenger']}] {p['summary']} -> "
                f"`niveshak promote {p['id']}` (or `niveshak reject {p['id']}`)"
            )


@app.command()
def promote(proposal_id: int = typer.Argument(..., help="Pending proposal ID from `niveshak learn`")):
    """Apply an approved HITL learning proposal to config/settings.yaml (saves rollback snapshot)."""
    from niveshak.data.service import get_service
    from niveshak.learning.challengers import ProposalStore

    pstore = ProposalStore(get_service().store)
    try:
        res = pstore.promote(proposal_id)
    except ValueError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from e
    console.print(f"[bold green]Promoted proposal #{res['id']} ({res['challenger']})[/] -> {res['path']}")
    console.print(f"Applied patch: {res['patch']}")
    console.print(f"[dim]To undo cleanly: `niveshak rollback {res['id']}`[/]")


@app.command()
def reject(proposal_id: int = typer.Argument(..., help="Pending proposal ID to dismiss")):
    """Dismiss a pending HITL learning proposal without changing settings.yaml."""
    from niveshak.data.service import get_service
    from niveshak.learning.challengers import ProposalStore

    pstore = ProposalStore(get_service().store)
    try:
        res = pstore.reject(proposal_id)
    except ValueError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from e
    console.print(f"[yellow]Rejected proposal #{res['id']} ({res['challenger']})[/] — no config changes applied.")


@app.command()
def rollback(proposal_id: int = typer.Argument(..., help="Previously promoted proposal ID")):
    """Restore config/settings.yaml to the exact snapshot saved before proposal_id was promoted."""
    from niveshak.data.service import get_service
    from niveshak.learning.challengers import ProposalStore

    pstore = ProposalStore(get_service().store)
    try:
        res = pstore.rollback(proposal_id)
    except ValueError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from e
    console.print(f"[bold yellow]Rolled back proposal #{res['id']} ({res['challenger']})[/] -> {res['path']}")


@app.command()
def diagnose(
    portfolio: Path = typer.Option(None, help="portfolio.yaml with actual holdings (defaults to ./portfolio.yaml if present)"),
    days: int = typer.Option(126, "--days", help="Lookback trading days for Brinson attribution (default 126 ≈ 6m)"),
    corr_threshold: float = typer.Option(0.60, "--corr-threshold", help="Flag holding pairs with |corr| >= threshold"),
    day: str = typer.Option(None, "--date", help="Optional scan folder YYYY-MM-DD for momentum crowding check"),
    verbose: bool = typer.Option(False, "-v"),
):
    """X-ray your actual portfolio: P&L, Brinson attribution, Ledoit-Wolf correlations, risk parity, drawdowns & crowding."""
    _setup_logging(verbose)
    from niveshak.agents.graph import load_portfolio
    from niveshak.analytics.crowding import analyze_momentum_crowding
    from niveshak.analytics.diagnose import diagnose_portfolio
    from niveshak.config import get_settings
    from niveshak.data.service import get_service
    from niveshak.reports.render import load_memo

    s = get_settings()
    pf_path = portfolio or (Path("portfolio.yaml") if Path("portfolio.yaml").exists() else None)
    pf = load_portfolio(pf_path)
    ds = get_service()
    d = diagnose_portfolio(pf, ds, s, lookback_days=days, corr_threshold=corr_threshold)

    console.rule(f"[bold]Portfolio Diagnosis ({d.as_of}) · Capital Rs {d.capital:,.0f}[/]")
    pnl_col = "green" if d.unrealised_pnl_rs >= 0 else "red"
    console.print(
        f"Invested: Rs {d.total_value:,.0f} ({d.invested_pct}%) · Cost: Rs {d.total_cost:,.0f} · "
        f"Cash: Rs {d.cash:,.0f} · Unrealised P&L: [{pnl_col}]Rs {d.unrealised_pnl_rs:+,.0f} ({d.unrealised_pnl_pct:+.2f}%)[/]"
    )
    if d.portfolio_vol_pct is not None:
        console.print(
            f"Risk: ann vol {d.portfolio_vol_pct:.1f}% · beta vs Nifty 500 {d.portfolio_beta} · "
            f"diversification ratio {d.diversification_ratio} · "
            f"effective N {d.effective_n_weights} (eigen {d.effective_n_eigen}, LW α={d.shrinkage_alpha})"
        )
    if not d.holdings:
        console.print("[yellow]No holdings in portfolio.yaml.[/]")
        return

    ht = Table(title=f"Holdings X-Ray ({len(d.holdings)} stocks)")
    for c in ("Symbol", "Industry", "Qty", "Avg", "Price", "P&L", "Wt%", "Risk%", "RP Wt%", "Beta", "Stop Gap", "Tax"):
        ht.add_column(c)
    for h in d.holdings:
        sg = f"{h.stop_gap_pct:+.1f}%" if h.stop_gap_pct is not None else "–"
        ht.add_row(
            h.symbol, h.industry, str(h.qty), f"{h.avg_cost:,.2f}", f"{h.price:,.2f}",
            f"{h.pnl_rs:+,.0f} ({h.pnl_pct:+.1f}%)", f"{h.weight_pct:.1f}%",
            f"{h.risk_contrib_pct:.1f}%" if h.risk_contrib_pct is not None else "–",
            f"{h.risk_parity_weight_pct:.1f}%" if h.risk_parity_weight_pct is not None else "–",
            str(h.beta if h.beta is not None else "–"), sg, h.ltcg_status,
        )
    console.print(ht)

    if d.brinson_summary:
        bs = d.brinson_summary
        bt = Table(title=f"Brinson-Fachler Attribution ({bs.window_days}d constant-weight lookback vs Nifty 500)")
        for c in ("Sector", "Port Wt", "Bench Wt", "Port Ret", "Bench Ret", "Alloc pp", "Select pp", "Inter pp", "Total pp"):
            bt.add_column(c)
        for r in d.brinson_sectors:
            bt.add_row(
                r.sector, f"{r.port_weight_pct:.1f}%", f"{r.bench_weight_pct:.1f}%",
                f"{r.port_ret_pct:+.1f}%", f"{r.bench_ret_pct:+.1f}%",
                f"{r.allocation_pp:+.2f}", f"{r.selection_pp:+.2f}", f"{r.interaction_pp:+.2f}", f"{r.total_pp:+.2f}",
            )
        console.print(bt)
        console.print(
            f"Active return: [bold]{bs.active_return_pp:+.2f} pp[/] "
            f"(Portfolio {bs.port_return_pct:+.2f}% vs Nifty 500 {bs.bench_return_pct:+.2f}%) = "
            f"Allocation {bs.allocation_pp:+.2f} + Selection {bs.selection_pp:+.2f} + Interaction {bs.interaction_pp:+.2f} pp"
        )

    if d.high_corr_pairs:
        pairs_txt = ", ".join(
            f"{p.a}–{p.b} ({p.corr:.2f}{'' if p.same_sector else ', cross-sector'})" for p in d.high_corr_pairs[:8]
        )
        console.print(f"[yellow]High-correlation pairs (|r| >= {corr_threshold:.2f}):[/] {pairs_txt}")
    elif len(d.holdings) >= 2:
        console.print(f"[green]No holding pairs exceed |r| >= {corr_threshold:.2f} (Ledoit-Wolf 252d).[/]")

    if d.drawdown:
        dd = d.drawdown
        rec = str(dd.recovery_date) if dd.recovery_date else ("at peak" if dd.current_drawdown_pct >= -0.05 else "unrecovered")
        console.print(
            f"[bold]Trailing {dd.window_days}d constant-weight lookback:[/] ann ret {dd.ann_return_pct:+.1f}% · "
            f"max DD {dd.max_drawdown_pct:.1f}% ({dd.peak_date} → {dd.trough_date}, recovery: {rec}) · "
            f"current DD {dd.current_drawdown_pct:.1f}% · longest underwater {dd.longest_underwater_days}d · "
            f"Sharpe {dd.sharpe} · Sortino {dd.sortino}"
        )

    if d.stress_scenarios:
        st = Table(title="India Stress Replay (constant-weight lookback on current holdings)")
        for c in ("Scenario", "Window", "Portfolio", "Nifty 500", "Est. Rs Impact", "Coverage"):
            st.add_column(c)
        for sc in d.stress_scenarios:
            br = f"{sc.bench_ret_pct:+.1f}%" if sc.bench_ret_pct is not None else "–"
            st.add_row(
                sc.name, f"{sc.start_date}..{sc.end_date}", f"{sc.portfolio_ret_pct:+.1f}%", br,
                f"Rs {sc.est_rupee_impact:+,.0f}", f"{sc.covered_holdings}/{sc.total_holdings} ({sc.covered_weight_pct:.0f}% wt)",
            )
        console.print(st)

    # Momentum crowding: read cached crowding.json first, or compute-and-cache from latest full scan folder
    from niveshak.analytics.crowding import load_latest_crowding, save_crowding

    rep_root = Path(s["reports_dir"])
    loaded_cr = load_latest_crowding(rep_root, day=day)
    cr = None
    cr_label = None
    if loaded_cr is not None:
        cr_label, cr = loaded_cr
    else:
        skip_json = {"portfolio_plan.json", "crowding.json"}
        folder = (rep_root / day) if day else next(
            (p for p in sorted(rep_root.iterdir(), reverse=True)
             if p.is_dir() and sum(1 for f in p.glob("*.json") if f.name not in skip_json) >= 50),
            None,
        ) if rep_root.exists() else None
        if folder and folder.exists():
            memos = []
            for p in sorted(folder.glob("*.json")):
                if p.name in skip_json:
                    continue
                try:
                    memos.append(load_memo(p))
                except Exception:  # noqa: BLE001
                    continue
            if len(memos) >= 10:
                pmap = {}
                for m in memos:
                    tm = m.facts["technical"].metrics if "technical" in m.facts else {}
                    if m.rating == Rating.BUY or (tm.get("momentum_pct_rank") or 0) >= 80:
                        env = ds.prices(m.symbol)
                        if env.ok and env.data is not None and not env.data.empty:
                            pmap[m.symbol] = env.data
                cr = analyze_momentum_crowding(memos, pmap)
                save_crowding(folder, cr)
                cr_label = folder.name
    if cr is not None:
        cstyle = {"LOW": "green", "MODERATE": "cyan", "ELEVATED": "yellow", "CROWDED": "bold red"}[cr.level]
        console.print(
            f"[{cstyle}]Momentum crowding ({cr_label}): {cr.level} ({cr.crowding_score}/100)[/] · "
            f"Top P/E {cr.top_median_pe}x vs rest {cr.rest_median_pe}x ({cr.pe_premium_ratio}x) · "
            f"Top sector {cr.top_sector} {cr.top_sector_pct}% (HHI {cr.sector_hhi}) · "
            f"Corr 63d/252d: {cr.corr_63d}/{cr.corr_252d}"
        )
        console.print(f"[dim]{cr.guidance}[/]")

    for w in d.warnings:
        console.print(f"[yellow]⚠️  {w}[/]")


@app.command("tax-plan")
def tax_plan_cmd(
    portfolio: Path = typer.Option(None, help="portfolio.yaml with lots (defaults to ./portfolio.yaml if present)"),
    raise_cash: float = typer.Option(0.0, "--raise-cash", help="Optional rupee target for FIFO tax-cheapest liquidation plan"),
    cliff_days: int = typer.Option(90, "--cliff-days", help="Show profitable STCG lots qualifying for LTCG within N days"),
    verbose: bool = typer.Option(False, "-v"),
):
    """Indian FY portfolio tax optimizer: Rs 1.25L LTCG gain-harvesting, STCL/LTCL loss-harvesting & FIFO cash planner."""
    _setup_logging(verbose)
    from niveshak.agents.graph import load_portfolio
    from niveshak.analytics.tax_plan import plan_taxes
    from niveshak.config import get_settings
    from niveshak.data.service import get_service

    s = get_settings()
    pf_path = portfolio or (Path("portfolio.yaml") if Path("portfolio.yaml").exists() else None)
    pf = load_portfolio(pf_path)
    ds = get_service()
    prices: dict[str, float] = {}
    for h in pf.get("holdings") or []:
        sym = str(h.get("symbol") or "").upper().strip()
        if sym and sym not in prices:
            env = ds.prices(sym)
            if env.ok and env.data is not None and not env.data.empty:
                prices[sym] = float(env.data["Close"].iloc[-1])

    tp = plan_taxes(pf, prices, s.get("tax", {}), cliff_days=cliff_days, raise_cash=raise_cash)
    console.rule(f"[bold]Indian FY Tax Plan ({tp.fy_label}) · {tp.days_to_fy_end}d to {tp.fy_end}[/]")
    console.print(
        f"Effective rates (incl. surcharge & 4% cess): STCG {tp.eff_stcg_rate_pct}% · LTCG {tp.eff_ltcg_rate_pct}% · "
        f"Remaining LTCG exemption: Rs {tp.ltcg_exemption_left:,.0f} / Rs {tp.ltcg_exemption_total:,.0f}"
    )

    if tp.ltcg_harvest:
        lt = Table(title=f"LTCG Gain-Harvesting (use Rs {tp.ltcg_harvest_total_gain:,.0f} tax-free exemption)")
        for c in (
            "Symbol", "Buy Date", "Qualifies", "Harvest Qty", "Avg",
            "Price", "Gain", "RT Cost", "Tax Saved", "Net Benefit",
        ):
            lt.add_column(c)
        for x in tp.ltcg_harvest:
            lt.add_row(
                x.symbol, str(x.buy_date), "now" if x.ready_now else str(x.qualifies_on),
                f"{x.harvest_qty}/{x.total_qty}", f"{x.avg_cost:,.2f}", f"{x.price:,.2f}",
                f"Rs {x.harvest_gain_rs:,.0f}", f"Rs {x.round_trip_cost_rs:,.0f}",
                f"Rs {x.future_tax_saved_rs:,.0f}", f"[green]Rs {x.net_benefit_rs:+,.0f}[/]",
            )
        console.print(lt)
    else:
        console.print("[dim]No LTCG gain-harvesting opportunities eligible on/before 31 March.[/]")

    if tp.loss_harvest:
        lh = Table(
            title=(
                f"Tax-Loss Harvesting (STCL Rs {tp.loss_harvest_total_stcl:,.0f} · "
                f"LTCL Rs {tp.loss_harvest_total_ltcl:,.0f})"
            )
        )
        for c in ("Symbol", "Buy Date", "Type", "Qty", "Avg", "Price", "Loss", "RT Cost", "Est. Tax Shield", "Net Benefit"):
            lh.add_column(c)
        for x in tp.loss_harvest:
            lh.add_row(
                x.symbol, str(x.buy_date), x.kind, str(x.qty), f"{x.avg_cost:,.2f}", f"{x.price:,.2f}",
                f"Rs {x.loss_rs:,.0f}", f"Rs {x.round_trip_cost_rs:,.0f}",
                f"Rs {x.est_tax_saved_rs:,.0f}", f"[green]Rs {x.net_benefit_rs:+,.0f}[/]",
            )
        console.print(lh)
    else:
        console.print("[dim]No underwater lots worth tax-loss harvesting (net of STT & delivery costs).[/]")

    if tp.ltcg_cliffs:
        ct = Table(title=f"Upcoming LTCG Cliff Calendar (next {cliff_days} days)")
        for c in ("Symbol", "Buy Date", "Qualifies", "Days Left", "Qty", "Gain", "STCG Now", "LTCG After", "Saving"):
            ct.add_column(c)
        for x in tp.ltcg_cliffs:
            ct.add_row(
                x.symbol, str(x.buy_date), str(x.qualifies_on), f"{x.days_left}d", str(x.qty),
                f"Rs {x.unrealised_gain_rs:,.0f}", f"Rs {x.stcg_now_rs:,.0f}", f"Rs {x.ltcg_after_rs:,.0f}",
                f"[green]Rs {x.tax_saving_rs:,.0f}[/]",
            )
        console.print(ct)

    if tp.cash_raise_lots:
        rt = Table(
            title=(
                f"FIFO Cash-Raising Plan (target Rs {tp.raise_cash_target:,.0f} → "
                f"net Rs {tp.cash_raise_total_net:,.0f}, tax Rs {tp.cash_raise_total_tax:,.0f})"
            )
        )
        for c in ("Symbol", "Buy Date", "Bucket", "Sell Qty", "Price", "Proceeds", "Gain/Loss", "Tax", "Costs", "Net Cash"):
            rt.add_column(c)
        for x in tp.cash_raise_lots:
            rt.add_row(
                x.symbol, str(x.buy_date), x.kind, str(x.sell_qty), f"{x.price:,.2f}",
                f"Rs {x.gross_proceeds_rs:,.0f}", f"Rs {x.gross_gain_rs:+,.0f}",
                f"Rs {x.est_tax_rs:,.0f}", f"Rs {x.est_costs_rs:,.0f}", f"Rs {x.net_proceeds_rs:,.0f}",
            )
        console.print(rt)

    for n in tp.notes:
        console.print(f"[dim]• {n}[/]")


@app.command()
def watch(
    portfolio: Path = typer.Option(None, help="portfolio.yaml with holdings (defaults to ./portfolio.yaml if present)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Evaluate triggers and print alerts without notifying or saving state"),
    force: bool = typer.Option(False, "--force", help="Ignore prior dedup keys and re-emit matching alerts"),
    llm: bool | None = typer.Option(
        None, "--llm/--no-llm", help="Auto-run LLM deep check on critical alerts (default: settings.watch.llm_on_critical)"
    ),
    refresh: bool = typer.Option(True, "--refresh/--no-refresh", help="Refresh latest prices for holdings"),
    test_notify: bool = typer.Option(False, "--test-notify", help="Send a test ping to enabled channels (Telegram/Webex)"),
    verbose: bool = typer.Option(False, "-v"),
):
    """Run the daily portfolio watchdog: silent on quiet days, notifies Telegram/Webex when triggers fire."""
    _setup_logging(verbose)
    import traceback

    from niveshak.agents.graph import load_portfolio
    from niveshak.config import get_settings
    from niveshak.data.service import get_service
    from niveshak.watch.monitor import run_watch
    from niveshak.watch.notify import format_report_markdown, notify_failure, send_test_notification

    wcfg: dict | None = None
    try:
        s = get_settings()
        wcfg = s.get("watch") or {}
        if test_notify:
            res = send_test_notification(wcfg)
            if not res:
                console.print("[yellow]No notification channels enabled in config/settings.yaml → watch.channels.[/]")
                raise typer.Exit(1)
            for ch, (ok, msg) in res.items():
                tag = "[green]OK[/]" if ok else "[yellow]FAIL/SKIP[/]"
                console.print(f"  {ch:10s} {tag}  {msg}")
            return

        pf_path = portfolio or (Path("portfolio.yaml") if Path("portfolio.yaml").exists() else None)
        pf = load_portfolio(pf_path)
        ds = get_service()
        rep = run_watch(ds, pf, s, dry_run=dry_run, force=force, use_llm=llm, refresh_prices=refresh)
    except (typer.Exit, KeyboardInterrupt):
        raise
    except Exception as e:
        if not dry_run and not test_notify:
            notify_failure(
                "niveshak watch",
                f"Unhandled {type(e).__name__}: {e}",
                detail=traceback.format_exc()[-1400:],
                watch_cfg=wcfg,
            )
        raise

    mode = "DRY RUN" if dry_run else "LIVE"
    hol = " · holiday/no new bar" if rep.is_holiday else ""
    console.rule(f"[bold]Niveshak Watch ({rep.as_of}) · {mode}[/]")
    console.print(
        f"Regime: {rep.market_regime} · VIX: {rep.india_vix} · Holdings: {rep.holdings_checked}{hol} · "
        f"Alerts: {len(rep.alerts)} (deduped: {rep.suppressed_duplicates})"
    )
    if not rep.alerts:
        if rep.stale_symbols:
            console.print(f"[yellow]No new alerts, but price data is incomplete for {', '.join(rep.stale_symbols)}.[/]")
        else:
            console.print("[green]Quiet day — no alerts triggered. Zero notifications sent.[/]")
        return

    sev_style = {"critical": "bold red", "warning": "yellow", "info": "cyan"}
    t = Table(title=f"Watch alerts ({len(rep.alerts)})")
    for c in ("Severity", "Symbol", "Category", "Title", "Detail"):
        t.add_column(c, overflow="fold")
    for a in rep.alerts:
        t.add_row(f"[{sev_style[a.severity]}]{a.severity.upper()}[/]", a.symbol or "MARKET", a.category, a.title, a.detail)
    console.print(t)
    if rep.llm_notes:
        console.print("[bold]AI Deep-Check (critical alerts):[/]")
        for sym, note in rep.llm_notes.items():
            console.print(f"  [bold]{sym}:[/] {note}")
    if dry_run:
        console.print("\n[dim]--- Message preview (not sent) ---[/]")
        console.print(format_report_markdown(rep))
    elif rep.delivery:
        for ch, (ok, msg) in rep.delivery.items():
            tag = "[green]sent[/]" if ok else "[yellow]not sent[/]"
            if ch == "outbox":
                tag = "[yellow]queued for Telegram retry[/]"
            console.print(f"  notify:{ch:9s} {tag} ({msg})")
    if rep.report_path:
        console.print(f"[dim]Archived: {rep.report_path}[/]")


@schedule_app.command("install")
def schedule_install(
    portfolio: Path = typer.Option(Path("portfolio.yaml"), help="Path to portfolio.yaml to monitor"),
    hour: int = typer.Option(None, help="Daily watch local hour (0-23; default: settings.watch.schedule_hour = 18)"),
    minute: int = typer.Option(None, help="Daily watch local minute (0-59; default: settings.watch.schedule_minute = 30)"),
    no_llm: bool = typer.Option(False, "--no-llm", help="Disable auto-LLM checks in daily watch runs"),
    scan_cadence: str = typer.Option(
        None, "--scan-cadence", help="Opportunity scan cadence: weekly | monthly | off (default: settings.watch.scan_schedule)"
    ),
    scan_universe: str = typer.Option(
        None, "--scan-universe", help="Universe for scheduled opportunity scan (default: nifty500 with fast pre-filter)"
    ),
    scan_hour: int = typer.Option(None, "--scan-hour", help="Opportunity scan local hour (default: 19)"),
    scan_minute: int = typer.Option(None, "--scan-minute", help="Opportunity scan local minute (default: 0)"),
):
    """Install and activate macOS launchd jobs: daily watch, weekly/monthly scan and the queued-alert retry."""
    from niveshak.config import get_settings
    from niveshak.watch.schedule import (
        install_flush_schedule,
        install_scan_schedule,
        install_schedule,
        uninstall_scan_schedule,
    )

    wcfg = get_settings().get("watch") or {}
    h = int(wcfg.get("schedule_hour", 18)) if hour is None else hour
    m = int(wcfg.get("schedule_minute", 30)) if minute is None else minute
    if not portfolio.exists():
        console.print(f"[yellow]Warning:[/] {portfolio} does not exist yet; create it before the first scheduled run.")
    plist, ok, msg = install_schedule(portfolio, hour=h, minute=m, no_llm=no_llm)
    console.print(f"[bold]Watchdog plist:[/] {plist}")
    console.print(f"[green]Installed:[/] {msg}" if ok else f"[yellow]Notice:[/] {msg}")

    fplist, fok, fmsg = install_flush_schedule()
    console.print(f"[bold]Alert retry plist:[/] {fplist}")
    console.print(f"[green]Installed:[/] {fmsg}" if fok else f"[yellow]Notice:[/] {fmsg}")

    cad = (scan_cadence or str(wcfg.get("scan_schedule", "weekly"))).lower().strip()
    if cad in ("weekly", "monthly"):
        uni = scan_universe or str(wcfg.get("scan_universe", "nifty500"))
        sh = int(wcfg.get("scan_hour", 19)) if scan_hour is None else scan_hour
        sm = int(wcfg.get("scan_minute", 0)) if scan_minute is None else scan_minute
        swd = int(wcfg.get("scan_weekday", 5))
        sday = int(wcfg.get("scan_day", 1))
        splist, sok, smsg = install_scan_schedule(
            portfolio, universe=uni, cadence=cad, weekday=swd, day=sday, hour=sh, minute=sm
        )
        console.print(f"[bold]Opportunity scan plist:[/] {splist}")
        console.print(f"[green]Installed:[/] {smsg}" if sok else f"[yellow]Notice:[/] {smsg}")
    else:
        _, umsg = uninstall_scan_schedule()
        console.print(f"[dim]Opportunity scan disabled (--scan-cadence off): {umsg}[/]")


@schedule_app.command("status")
def schedule_status_cmd():
    """Show macOS launchd state for the watchdog, opportunity scanner and queued-alert retry jobs."""
    from niveshak.data.service import get_service
    from niveshak.watch.monitor import WatchStore
    from niveshak.watch.schedule import flush_schedule_status, scan_schedule_status, schedule_status

    st = schedule_status()
    sst = scan_schedule_status()
    ws = WatchStore(get_service().store)
    console.rule(f"[bold]Daily Watchdog ({st['label']})[/]")
    console.print(f"Plist:     {st['plist_path']} ({'installed' if st['installed'] else 'not installed'})")
    console.print(f"Launchd:   {'[green]loaded[/]' if st['loaded'] else '[yellow]not loaded[/]'}")
    console.print(f"Schedule:  {st['schedule'] or '–'}")
    console.print(f"Last run:  {ws.get_state('last_run_at') or 'never'} · {ws.get_state('last_run_summary') or '–'}")
    if st["log_tail"]:
        console.print(f"[bold]Recent log ({st['log_path']}):[/]")
        for ln in st["log_tail"]:
            console.print(f"  [dim]{ln}[/]")

    console.rule(f"[bold]Opportunity Scanner ({sst['label']})[/]")
    console.print(f"Plist:     {sst['plist_path']} ({'installed' if sst['installed'] else 'not installed'})")
    console.print(f"Launchd:   {'[green]loaded[/]' if sst['loaded'] else '[yellow]not loaded[/]'}")
    console.print(f"Schedule:  {sst['schedule'] or '–'}")
    if sst["log_tail"]:
        console.print(f"[bold]Recent log ({sst['log_path']}):[/]")
        for ln in sst["log_tail"]:
            console.print(f"  [dim]{ln}[/]")

    fst = flush_schedule_status()
    console.rule(f"[bold]Queued-Alert Retry ({fst['label']})[/]")
    console.print(f"Plist:     {fst['plist_path']} ({'installed' if fst['installed'] else 'not installed'})")
    console.print(f"Launchd:   {'[green]loaded[/]' if fst['loaded'] else '[yellow]not loaded[/]'}")
    console.print(f"Schedule:  {fst['schedule'] or '–'}")
    if fst["log_tail"]:
        console.print(f"[bold]Recent log ({fst['log_path']}):[/]")
        for ln in fst["log_tail"]:
            console.print(f"  [dim]{ln}[/]")


@schedule_app.command("uninstall")
def schedule_uninstall(
    job: str = typer.Option("all", "--job", help="Which job(s) to remove: all | watch | scan | flush"),
):
    """Unload and remove scheduled macOS launchd job(s)."""
    from niveshak.watch.schedule import uninstall_flush_schedule, uninstall_scan_schedule, uninstall_schedule

    j = job.lower().strip()
    if j in ("all", "watch"):
        _, msg = uninstall_schedule()
        console.print(f"[yellow]Watchdog removed:[/] {msg}")
    if j in ("all", "scan"):
        _, smsg = uninstall_scan_schedule()
        console.print(f"[yellow]Opportunity scanner removed:[/] {smsg}")
    if j in ("all", "flush"):
        _, fmsg = uninstall_flush_schedule()
        console.print(f"[yellow]Queued-alert retry removed:[/] {fmsg}")


@app.command("flush-alerts")
def flush_alerts():
    """Send failure alerts that could not be delivered earlier. Prints nothing when none are queued."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from niveshak.watch.notify import flush_failed_alerts

    res = flush_failed_alerts()
    if any(res.values()):
        now_ist = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M IST")
        console.print(f"{now_ist} queued alerts: {res}", highlight=False)


@app.command()
def doctor():
    """Provider health (circuit breakers) and LLM readiness."""
    _setup_logging(False)
    from niveshak.agents.llm import llm_ready
    from niveshak.config import get_settings
    from niveshak.data.service import get_service

    s = get_settings()
    for role in ("quick_model", "deep_model"):
        ok, why = llm_ready(s["llm"][role])
        console.print(f"LLM {role}: {s['llm'][role]} → " + ("[green]ready[/]" if ok else f"[red]{why}[/]"))
    console.print(f"Database: {s['database_url']}")
    t = Table(title="Provider health")
    for c in ("provider", "failures", "circuit open until", "last ok", "last error"):
        t.add_column(c, overflow="fold")
    rows = get_service().health()
    for h in rows:
        t.add_row(h["provider"], str(h["consecutive_failures"]), str(h["open_until"] or ""), str(h["last_ok"] or ""),
                  (h["last_error"] or "")[:120])
    console.print(t if rows else "[dim]No provider calls recorded yet. Run `niveshak data RELIANCE`.[/]")


@app.command()
def login():
    """One-time GitHub Copilot device login for the LLM agents."""
    from niveshak.agents.llm import login as do_login

    do_login()
    console.print("[green]GitHub Copilot login stored.[/]")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000):
    """Start the local web dashboard."""
    import uvicorn

    _setup_logging(False)
    console.print(f"Niveshak dashboard: http://{host}:{port}")
    uvicorn.run("niveshak.web.app:app", host=host, port=port, log_level="warning")


# -------------------- Trading Kernel CLI (MegaBull virtual money only) --------------------


@kernel_app.command("doctor")
def kernel_doctor(
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON (read-only)"),
    verbose: bool = typer.Option(False, "-v"),
):
    """Read-only readiness check: MegaBull auth, key age, clean account, Nifty 200 coverage, and live LTP."""
    import json

    _setup_logging(verbose)
    from niveshak.kernel.cycle import run_doctor

    res = run_doctor()
    if as_json:
        typer.echo(json.dumps(res, indent=2, default=str))
        raise typer.Exit(0 if res["ok"] else 1)
    console.rule("[bold green]KERNEL DOCTOR: READY[/]" if res["ok"] else "[bold red]KERNEL DOCTOR: NOT READY[/]")
    for name, info in res["checks"].items():
        icon = "✅" if info.get("ok") else "❌"
        console.print(f"  {icon} [bold]{name}[/]: {info}")
    for w in res["warnings"]:
        console.print(f"  [yellow]⚠️  {w}[/]")
    raise typer.Exit(0 if res["ok"] else 1)


def _print_kernel_cycle_result(label: str, res: dict) -> None:
    """Print cycle digest, or explicit timestamped error/alerts + delivery status so launchd logs are never silent."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    if res.get("digest"):
        console.print(res["digest"])
    elif not res.get("ok"):
        now_ist = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M IST")
        console.print(f"[bold red]Niveshak {label} FAILED ({now_ist})[/]")
        if res.get("error"):
            console.print(f"  Error: {res['error']}")
        for alert in res.get("alerts") or []:
            if alert != res.get("error"):
                console.print(f"  ⚠️  {alert}")
    delivery = res.get("delivery") or {}
    if delivery and (not res.get("ok") or any(not ok for ok, _ in delivery.values())):
        for ch, (ok, msg) in delivery.items():
            tag = "[green]sent[/]" if ok else "[yellow]not sent[/]"
            console.print(f"  notify:{ch:14s} {tag} ({msg})")
    flushed = int(res.get("flushed_alerts") or 0)
    if flushed > 0:
        console.print(f"[dim]Flushed {flushed} delayed failure alert(s) to Telegram.[/]")


@kernel_app.command("decide")
def kernel_decide(
    dry_run: bool = typer.Option(False, "--dry-run", help="Evaluate cycle and print planned intents without saving or notifying"),
    force: bool = typer.Option(False, "--force", help="Bypass the 08:30-16:30 IST blocked time-window guard"),
    no_llm: bool = typer.Option(False, "--no-llm", help="Skip LLM deep audit & Reviewer (deterministic approval)"),
    no_notify: bool = typer.Option(False, "--no-notify", help="Suppress Telegram/Webex digest"),
    verbose: bool = typer.Option(False, "-v"),
):
    """Evening decision cycle: reconcile, post-close EOD Data Gate, Sentinel exits, monthly rebalance & Reviewer."""
    _setup_logging(verbose)
    from niveshak.kernel.cycle import run_decide

    res = run_decide(dry_run=dry_run, force=force, use_llm=not no_llm, notify=not no_notify)
    if res.get("skipped"):
        console.print(f"[yellow]{res['reason']}[/]")
        _print_kernel_cycle_result("Kernel Decide", res)
        return
    _print_kernel_cycle_result("Kernel Decide", res)
    if not res.get("ok"):
        raise typer.Exit(1)


@kernel_app.command("execute")
def kernel_execute(
    dry_run: bool = typer.Option(False, "--dry-run", help="Simulate execution without placing orders on MegaBull"),
    no_notify: bool = typer.Option(False, "--no-notify", help="Suppress Telegram/Webex digest"),
    verbose: bool = typer.Option(False, "-v"),
):
    """Morning execution cycle (09:20-15:15 IST): sells first, refreshes cash, LTP gap check, MKT CNC buys."""
    _setup_logging(verbose)
    from niveshak.kernel.cycle import run_execute

    res = run_execute(dry_run=dry_run, notify=not no_notify)
    _print_kernel_cycle_result("Kernel Execute", res)
    if not res.get("ok"):
        raise typer.Exit(1)


@kernel_app.command("status")
def kernel_status(
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON (read-only)"),
    verbose: bool = typer.Option(False, "-v"),
):
    """Show multi-book dual NAV, benchmarks (Nifty 500 & MOMENTUM.NS), paired Reviewer stats, and two-tier scorecard."""
    import json

    _setup_logging(verbose)
    from niveshak.config import get_settings
    from niveshak.data.service import get_service
    from niveshak.kernel.cycle import isolate_kernel_settings
    from niveshak.kernel.scorecard import build_scorecard, load_scorecard_prices
    from niveshak.kernel.store import BookStore

    s = isolate_kernel_settings(get_settings())
    scfg = s["kernel"]
    ds = get_service()
    bs = BookStore(ds.store)
    prices = load_scorecard_prices(ds, bs, horizon_days=int(scfg.get("attribution_horizon_days", 90)))
    sc = build_scorecard(bs, current_prices=prices, kernel_cfg=scfg, tax_cfg=s["tax"])
    if as_json:
        typer.echo(json.dumps(sc, indent=2, default=str))
        return

    t = Table(title=f"Trading Kernel Books ({sc['as_of']})")
    for c in ("Book", "Kind", "Status", "Modelled NAV", "Ret%", "Raw NAV", "Daily Max DD", "Pos", "Frozen"):
        t.add_column(c)
    for bid, b in sc["books"].items():
        t.add_row(
            bid, b["kind"], b["status"], f"Rs {b['modelled_nav']:,.0f}", f"{b['modelled_return_pct']:+.2f}%",
            f"Rs {b['raw_nav']:,.0f}", f"{b['daily_max_drawdown_pct']:.1f}%", str(b["open_positions"]),
            ", ".join(b["frozen_symbols"]) or "–",
        )
    console.print(t)
    bm = sc["benchmarks"]
    console.print(
        f"Benchmarks (after LTCG): Nifty 500 {bm['nifty500_net_return_pct']}% · "
        f"MOMENTUM.NS {bm['momentum30_net_return_pct']}%"
    )
    attr = sc["reviewer_attribution"]
    console.print(
        f"Reviewer (all BUYs): {attr['counts']} (selected {attr['selected_counts']}, candidate-only {attr['shadow_counts']}) · "
        f"paired veto spread {attr['mean_veto_spread_pp']} pp (hit {attr['veto_hit_rate_pct']}%, n={attr['paired_vetoes']})"
    )
    if attr.get("cohort_vetoes"):
        console.print(
            f"Reviewer (all-BUY cohort APPROVE − VETO): {attr['approve_minus_veto_pp']:+.2f} pp "
            f"(hit {attr['cohort_veto_hit_rate_pct']}%, n={attr['cohort_vetoes']})"
        )
    console.rule("[bold]Tier 1 · Operational Readiness (180d)[/]")
    console.print(f"[dim]{sc['tier1_operational']['note']}[/]")
    for name, ok in sc["tier1_operational"]["checks"].items():
        console.print(f"  {'✅' if ok else '❌'} {name}")
    console.rule("[bold]Tier 2 · Strategy / Funding Criteria[/]")
    for name, ok in sc["tier2_strategy"]["checks"].items():
        console.print(f"  {'✅' if ok else '❌'} {name}")


@kernel_app.command("book")
def kernel_book(
    book_id: str = typer.Option("niveshak_swarm", "--book", help="Book ID (e.g. niveshak_swarm or rules_only)"),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON (read-only)"),
):
    """Inspect open FIFO lots, cash, pending intents, and frozen symbols for a Trading Kernel book."""
    import json

    from niveshak.data.service import get_service
    from niveshak.kernel.store import BookStore

    bs = BookStore(get_service().store)
    book = bs.get_book(book_id)
    if not book:
        console.print(f"[yellow]Book '{book_id}' not initialized yet.[/]")
        raise typer.Exit(1)
    payload = {
        "book": book,
        "lots": bs.open_lots(book_id),
        "pending_intents": bs.list_intents(book_id, statuses=["PLANNED", "SUBMITTED", "UNKNOWN"]),
        "frozen": bs.frozen_symbols(book_id),
    }
    if as_json:
        typer.echo(json.dumps(payload, indent=2, default=str))
        return
    console.rule(f"[bold]Kernel Book: {book_id} ({book['status']}) · Cash Rs {book['cash']:,.0f}[/]")
    lt = Table(title=f"Open FIFO Lots ({len(payload['lots'])})")
    for c in ("Symbol", "Industry", "Qty", "Buy Price", "Buy Date", "Stop"):
        lt.add_column(c)
    for r in payload["lots"]:
        lt.add_row(
            r["symbol"], r["industry"], str(r["remaining_qty"]), f"{r['buy_price']:,.2f}",
            str(r["buy_date"]), f"{r['stop_price']:,.2f}" if r["stop_price"] else "–",
        )
    console.print(lt)
    if payload["frozen"]:
        console.print("[bold red]Frozen symbols:[/]")
        for sym, info in payload["frozen"].items():
            console.print(f"  {sym}: {info['reason']}")


@kernel_app.command("decisions")
def kernel_decisions(
    book_id: str = typer.Option("niveshak_swarm", "--book"),
    limit: int = typer.Option(50, "--limit"),
    selected_only: bool = typer.Option(False, "--selected-only", help="Show only portfolio-selected BUY/ADD decisions"),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON (read-only)"),
):
    """Show recent Reviewer verdicts, scope (selected vs candidate-only), citations, and paired veto records."""
    import json

    from niveshak.data.service import get_service
    from niveshak.kernel.store import BookStore

    bs = BookStore(get_service().store)
    rows = bs.list_decisions(book_id, selected=True if selected_only else None, limit=limit)
    if as_json:
        typer.echo(json.dumps(rows, indent=2, default=str))
        return
    t = Table(title=f"Reviewer Decisions ({book_id}, latest {len(rows)})")
    for c in ("Date", "Symbol", "Scope", "Verdict", "Replacement", "Citations", "Reason"):
        t.add_column(c, overflow="fold")
    for r in rows:
        scope = "selected" if (r.get("selected", True) and r.get("action_proposed") != "BUY_CANDIDATE") else "candidate"
        t.add_row(
            str(r["as_of"]), r["symbol"], scope, r["verdict"], r.get("replacement_symbol") or "–",
            ", ".join(r.get("evidence_ids") or []), r["reason"],
        )
    console.print(t)


@kernel_app.command("halt")
def kernel_halt(
    book_id: str = typer.Option("all", "--book", help="Book ID or 'all'"),
    reason: str = typer.Option("manual halt", "--reason"),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON (fail-closed kill switch)"),
):
    """Manual kill switch: stop all orders immediately (exits and buys)."""
    import json

    from niveshak.data.service import get_service
    from niveshak.kernel.store import BookStore

    bs = BookStore(get_service().store)
    targets = [b["book_id"] for b in bs.list_books()] if book_id == "all" else [book_id]
    for bid in targets:
        if bs.get_book(bid):
            bs.set_book_status(bid, "halted", reason)
    out = {"halted": targets, "reason": reason}
    if as_json:
        typer.echo(json.dumps(out, indent=2))
        return
    console.print(f"[bold red]Halted kernel book(s):[/] {', '.join(targets) or 'none'} ({reason})")


@kernel_app.command("resume")
def kernel_resume(
    book_id: str = typer.Option("niveshak_swarm", "--book", help="Book ID or 'all' (human CLI-only)"),
):
    """Clear manual halt or drawdown buy-pause (human CLI-only; never exposed on web or JSON agent surface)."""
    from niveshak.data.service import get_service
    from niveshak.kernel.store import BookStore

    bs = BookStore(get_service().store)
    targets = [b["book_id"] for b in bs.list_books()] if book_id == "all" else [book_id]
    for bid in targets:
        if bs.get_book(bid):
            bs.set_book_status(bid, "active", "resumed via CLI")
    console.print(f"[bold green]Resumed kernel book(s):[/] {', '.join(targets) or 'none'}")


@kernel_app.command("cancel")
def kernel_cancel():
    """Bulk-cancel any open PENDING orders on MegaBull (human CLI-only hygiene command)."""
    from niveshak.broker import MegaBullBroker
    from niveshak.watch.notify import load_dotenv

    load_dotenv()
    brk = MegaBullBroker()
    open_o, _ = brk.orders_today()
    if not open_o:
        console.print("[green]No open PENDING orders on MegaBull.[/]")
        return
    ids = [o.order_id for o in open_o]
    res = brk.cancel_orders(ids)
    for r in res:
        console.print(f"  order #{r.order_id}: {r.status} {r.msg or ''}")


@kernel_app.command("reconcile")
def kernel_reconcile(
    accept_broker: str = typer.Option(None, "--accept-broker", help="Align local FIFO lots to MegaBull for SYM and unfreeze"),
    sync_cash: bool = typer.Option(
        False, "--sync-cash", help="Also sync local cash to MegaBull available cash (for unrecorded fills)"
    ),
    unfreeze: str = typer.Option(None, "--unfreeze", help="Unfreeze SYM after manual check (requires matching qty or --force)"),
    force: bool = typer.Option(False, "--force", help="Force --unfreeze even if quantities still differ"),
):
    """Reconcile niveshak_swarm against MegaBull and resolve frozen symbols/splits (human CLI-only)."""
    from niveshak.broker import MegaBullBroker
    from niveshak.data.service import get_service
    from niveshak.kernel.cycle import PRIMARY_BOOK
    from niveshak.kernel.store import BookStore
    from niveshak.watch.notify import load_dotenv

    load_dotenv()
    bs = BookStore(get_service().store)
    brk = MegaBullBroker()
    if accept_broker:
        res = bs.accept_broker_symbol(PRIMARY_BOOK, accept_broker, brk, sync_cash=sync_cash)
        console.print(f"[green]Accepted broker state for {res['symbol']}:[/] {res}")
    if unfreeze:
        sym = unfreeze.strip().upper()
        rep = bs.reconcile_book(PRIMARY_BOOK, brk)
        bad = {m.symbol for m in rep.mismatches}
        if sym in bad and not force:
            console.print(f"[red]{sym} still mismatches broker; use --accept-broker {sym} or pass --force.[/]")
            raise typer.Exit(1)
        bs.unfreeze_symbol(PRIMARY_BOOK, sym, "manual CLI unfreeze")
        console.print(f"[green]Unfroze {sym}.[/]")
    rep = bs.reconcile_book(PRIMARY_BOOK, brk)
    tag = "[green]OK[/]" if rep.ok else "[red]MISMATCH[/]"
    console.print(
        f"Reconcile {PRIMARY_BOOK}: {tag} · broker cash Rs {rep.broker_available_cash:,.0f} "
        f"vs local Rs {rep.local_cash:,.0f} (diff Rs {rep.cash_diff_rs:+,.0f})"
    )
    for m in rep.mismatches:
        console.print(f"  [red]{m.symbol}[/]: {m.detail}")


@kernel_sched_app.command("install")
def kernel_schedule_install(
    no_llm: bool = typer.Option(False, "--no-llm", help="Disable LLM audit/Reviewer in scheduled decide runs"),
):
    """Install both macOS launchd LaunchAgents (`com.niveshak.kernel.decide` and `com.niveshak.kernel.execute`)."""
    from niveshak.config import get_settings
    from niveshak.watch.schedule import install_kernel_schedules

    s = get_settings()
    scfg = s.get("kernel") or s.get("swarm") or {}
    dh, dm = int(scfg.get("decide_hour", 20)), int(scfg.get("decide_minute", 0))
    raw_times = scfg.get("execute_times") or [[9, 30], [11, 0], [14, 0]]
    slots = [(int(x[0]), int(x[1])) for x in raw_times]
    (dp, dok, dmsg), (ep, eok, emsg) = install_kernel_schedules(
        decide_hour=dh, decide_minute=dm, execute_times=slots, no_llm=no_llm
    )
    console.print(f"[bold]Kernel decide plist:[/]  {dp} → {'[green]' if dok else '[yellow]'}{dmsg}[/]")
    console.print(f"[bold]Kernel execute plist:[/] {ep} → {'[green]' if eok else '[yellow]'}{emsg}[/]")


@kernel_sched_app.command("status")
def kernel_schedule_status_cmd():
    """Show macOS launchd state for `com.niveshak.kernel.decide` and `com.niveshak.kernel.execute`."""
    from niveshak.watch.schedule import kernel_schedule_status

    st = kernel_schedule_status()
    for name, info in st.items():
        console.rule(f"[bold]Kernel {name} ({info['label']})[/]")
        console.print(f"Plist:    {info['plist_path']} ({'installed' if info['installed'] else 'not installed'})")
        console.print(f"Launchd:  {'[green]loaded[/]' if info['loaded'] else '[yellow]not loaded[/]'}")
        console.print(f"Schedule: {info['schedule'] or '–'}")
        for ln in info["log_tail"]:
            console.print(f"  [dim]{ln}[/]")


@kernel_sched_app.command("uninstall")
def kernel_schedule_uninstall():
    """Unload and remove both kernel macOS launchd LaunchAgents."""
    from niveshak.watch.schedule import uninstall_kernel_schedules

    (_, dmsg), (_, emsg) = uninstall_kernel_schedules()
    console.print(f"[yellow]Kernel decide removed:[/]  {dmsg}")
    console.print(f"[yellow]Kernel execute removed:[/] {emsg}")


if __name__ == "__main__":
    app()
