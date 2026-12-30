# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Local dashboard: run analyses, watch agent progress, browse reports, check provider health."""

from __future__ import annotations

import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote_plus, urlparse
from zoneinfo import ZoneInfo

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from niveshak.config import get_settings
from niveshak.reports import render

HERE = Path(__file__).parent
STEPS = ["resolve", "gather_data", "compute_features", "fundamental_analyst", "technical_analyst",
         "macro_news_analyst", "research", "debate", "risk_manager", "render"]

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "testserver"}


def _check_same_origin(request: Request) -> None:
    """Block cross-site POSTs to the local dashboard (CSRF guard)."""
    for header in ("origin", "referer"):
        val = request.headers.get(header)
        if val:
            host = (urlparse(val).hostname or "").lower()
            req_host = (request.url.hostname or "").lower()
            if host not in (_LOCAL_HOSTS | {req_host}):
                raise HTTPException(403, f"cross-origin request blocked ({header})")

app = FastAPI(title="Niveshak")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
templates = Jinja2Templates(directory=HERE / "templates")
templates.env.filters["inr"] = render.inr
templates.env.globals["CSS"] = (render.TEMPLATES / "memo.css").read_text()

JOBS: dict[str, dict] = {}
_run_lock = threading.Lock()  # one pipeline run at a time (shared SQLite checkpointer + polite to data sources)
_pipeline = None


def pipeline():
    global _pipeline
    if _pipeline is None:
        from niveshak.agents.graph import Pipeline

        _pipeline = Pipeline()
    return _pipeline


def _run_job(job_id: str) -> None:
    job = JOBS[job_id]
    with _run_lock:
        job["status"] = "running"
        try:
            st = pipeline().run(job["symbol"], capital=job["capital"], llm=job["use_llm"],
                                on_step=lambda n: job["steps"].append(n))
            memo = st["memo"]
            job.update(status="done", rating=memo.rating.value, score=memo.composite_score,
                       url=f"/reports/{memo.as_of}/{memo.symbol}")
        except Exception as e:  # noqa: BLE001 - surface error in UI
            job.update(status="error", error=f"{type(e).__name__}: {e}")


def list_reports(limit: int = 50) -> list[dict]:
    root = Path(get_settings()["reports_dir"])
    out = []
    skip_names = {"portfolio_plan.json", "crowding.json"}
    for p in sorted(root.glob("*/*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        if p.name in skip_names:
            continue
        try:
            m = render.load_memo(p)
        except Exception:  # noqa: BLE001 - skip unreadable/old reports
            continue
        needs_rev, badge_label, _ = render.review_badge(m)
        out.append({
            "date": p.parent.name,
            "symbol": m.symbol,
            "name": m.name,
            "industry": m.industry or "",
            "rating": m.rating.value,
            "badge_label": badge_label,
            "needs_review": needs_rev,
            "confidence": m.confidence or "",
            "score": m.composite_score,
            "scores": {
                "fundamental": m.score_components.get("fundamental"),
                "technical": m.score_components.get("technical"),
                "macro_news": m.score_components.get("macro_news"),
            },
            "price": m.price,
            "stop": m.invalidation_price,
            "reward_risk": m.reward_risk,
            "llm": bool(m.llm_models),
        })
        if len(out) >= limit:
            break
    return out


def _latest_report_map(reports: list[dict] | None = None) -> dict[str, str]:
    reps = reports if reports is not None else list_reports(limit=120)
    mapping: dict[str, str] = {}
    for r in reps:
        sym = r["symbol"]
        if sym not in mapping:
            mapping[sym] = f"/reports/{r['date']}/{sym}"
    return mapping


def _kernel_reports_root() -> Path:
    from niveshak.kernel.cycle import KERNEL_REPORTS_DIR

    s = get_settings()
    raw = ((s.get("kernel") or s.get("swarm")) or {}).get("reports_dir")
    return Path(raw or KERNEL_REPORTS_DIR).resolve()


def _latest_kernel_report_map(limit: int = 120) -> dict[str, str]:
    """Scan Track 2 `data/kernel_reports/` exclusively, preferring the latest LLM-audited memo over deterministic scans."""
    root = _kernel_reports_root()
    if not root.exists():
        return {}
    llm_map: dict[str, str] = {}
    det_map: dict[str, str] = {}
    skip_names = {"portfolio_plan.json", "crowding.json"}
    for p in sorted(root.glob("*/*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.name in skip_names:
            continue
        sym = p.stem.upper()
        if sym in llm_map:
            continue
        url = f"/kernel/reports/{p.parent.name}/{sym}"
        is_llm = False
        try:
            m = render.load_memo(p)
            is_llm = bool(m.llm_models)
        except Exception:  # noqa: BLE001 - best-effort metadata probe
            pass
        if is_llm:
            llm_map[sym] = url
        elif sym not in det_map:
            det_map[sym] = url
        if len(llm_map) >= limit:
            break
    merged = dict(det_map)
    merged.update(llm_map)
    return dict(list(merged.items())[:limit])


def _quick_symbols() -> list[str]:
    from niveshak.agents.graph import load_portfolio
    from niveshak.config import ROOT

    syms: list[str] = []
    pf_path = ROOT / "portfolio.yaml"
    if pf_path.exists():
        try:
            pf = load_portfolio(pf_path)
            for h in pf.get("holdings") or []:
                s = str(h.get("symbol", "")).strip().upper()
                if s and s not in syms:
                    syms.append(s)
        except Exception:  # noqa: BLE001
            pass
    for default_sym in ("RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "BHARTIARTL"):
        if default_sym not in syms and len(syms) < 12:
            syms.append(default_sym)
    return syms[:12]


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    from niveshak.agents.llm import llm_ready

    llm_ok, llm_why = llm_ready(get_settings()["llm"]["quick_model"])
    reports = list_reports()
    rating_counts = {"BUY": 0, "ACCUMULATE": 0, "WATCHLIST": 0, "AVOID": 0}
    for r in reports:
        rat = r["rating"]
        if rat in rating_counts:
            rating_counts[rat] += 1
        elif rat == "ACCUMULATE ON DIPS":
            rating_counts["ACCUMULATE"] += 1
    avg_score = round(sum(r["score"] for r in reports) / len(reports), 1) if reports else None
    buys = [r for r in reports if r["rating"] == "BUY"]
    top_pick = max(buys, key=lambda r: r["score"]) if buys else (max(reports, key=lambda r: r["score"]) if reports else None)
    jobs_list = list(JOBS.items())[-10:][::-1]
    active_jobs = sum(1 for _, j in JOBS.items() if j["status"] in ("queued", "running"))
    return templates.TemplateResponse(request, "home.html", {
        "reports": reports,
        "jobs": jobs_list,
        "steps": STEPS,
        "active_jobs": active_jobs,
        "rating_counts": rating_counts,
        "avg_score": avg_score,
        "top_pick": top_pick,
        "quick_symbols": _quick_symbols(),
        "llm_ok": llm_ok,
        "llm_why": llm_why,
        "capital": get_settings()["risk"]["capital"],
    })


@app.post("/run", response_class=HTMLResponse)
def run(request: Request, symbols: str = Form(...), capital: float = Form(None), use_llm: bool = Form(False)):
    _check_same_origin(request)
    ids = []
    for sym in [s.strip().upper() for s in symbols.replace(",", " ").split() if s.strip()][:10]:
        jid = uuid.uuid4().hex[:8]
        JOBS[jid] = {"symbol": sym, "capital": capital, "use_llm": use_llm, "status": "queued", "steps": []}
        threading.Thread(target=_run_job, args=(jid,), daemon=True).start()
        ids.append(jid)
    return templates.TemplateResponse(request, "_jobs.html", {"jobs": [(i, JOBS[i]) for i in ids], "steps": STEPS})


@app.get("/jobs/{job_id}", response_class=HTMLResponse)
def job(request: Request, job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404)
    return templates.TemplateResponse(request, "_job.html", {"jid": job_id, "job": JOBS[job_id], "steps": STEPS})


@app.get("/reports/{day}/{symbol}", response_class=HTMLResponse)
def report(request: Request, day: str, symbol: str, format: str | None = None):  # noqa: A002
    root = Path(get_settings()["reports_dir"]).resolve()
    sym = symbol.upper()
    path = (root / day / f"{sym}.json").resolve()
    if root not in path.parents or not path.exists():
        raise HTTPException(404, "report not found")
    memo = render.load_memo(path)
    raw_fmt = (format or render.default_report_detail()).lower()
    mode = "long" if raw_fmt == "long" else "short"
    pdf_url = f"/reports/{day}/{sym}/pdf?format={mode}"
    other = "short" if mode == "long" else "long"
    switch_url = f"/reports/{day}/{sym}?format={other}"
    return templates.TemplateResponse(request, "report.html", {
        "body": render.to_html(memo, standalone=False, pdf_url=pdf_url, detail=mode, switch_url=switch_url),
        "memo": memo,
        "day": day,
        "mode": mode,
        "pdf_url": pdf_url,
        "switch_url": switch_url,
    })


@app.get("/reports/{day}/{symbol}/pdf")
def report_pdf(day: str, symbol: str, format: str | None = None):  # noqa: A002
    import tempfile

    root = Path(get_settings()["reports_dir"]).resolve()
    sym = symbol.upper()
    path = (root / day / f"{sym}.json").resolve()
    if root not in path.parents or not path.exists():
        raise HTTPException(404, "report not found")
    memo = render.load_memo(path)
    raw_fmt = (format or render.default_report_detail()).lower()
    mode = "long" if raw_fmt == "long" else "short"
    suffix = "_long" if mode == "long" else ""
    fname = f"{sym}_{day}{suffix}.pdf"
    try:
        with tempfile.TemporaryDirectory(prefix="niveshak-web-pdf-") as tmpdir:
            pdf_path = render.to_pdf(memo, Path(tmpdir) / fname, detail=mode)
            data = pdf_path.read_bytes()
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


def _ist(ts: datetime | None) -> str | None:
    """Format a stored UTC timestamp (naive from SQLite) for display."""
    if not ts:
        return None
    return ts.replace(tzinfo=ts.tzinfo or UTC).astimezone(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M IST")


@app.get("/health", response_class=HTMLResponse)
def health(request: Request):
    from niveshak.agents.llm import llm_ready
    from niveshak.data.service import get_service

    s = get_settings()
    llm = [(r, s["llm"][r], *llm_ready(s["llm"][r])) for r in ("quick_model", "deep_model")]
    rows = [{**h, **{k: _ist(h.get(k)) for k in ("open_until", "last_ok", "last_failure")}} for h in get_service().health()]
    return templates.TemplateResponse(request, "health.html", {"rows": rows, "llm": llm})


@app.get("/learning", response_class=HTMLResponse)
def learning(request: Request):
    from niveshak.data.service import get_service
    from niveshak.learning.calibration import calibration_report, drift_status, error_digest
    from niveshak.learning.challengers import ProposalStore, compare_challengers
    from niveshak.learning.reflector import LessonStore
    from niveshak.ledger import Ledger, readiness, track_record

    s = get_settings()
    ds = get_service()
    led = Ledger(ds.store)
    rows = led.rows()
    rec = track_record(rows)
    return templates.TemplateResponse(request, "learning.html", {
        "record": rec,
        "ready": readiness(rec),
        "drift": drift_status(rows, s.get("learning")),
        "cal": calibration_report(rows),
        "cmp": compare_challengers(led, s.get("learning")),
        "proposals": ProposalStore(ds.store).list()[:10],
        "lessons": LessonStore(ds.store).all(limit=15),
        "errors": error_digest(led.error_rows()),
    })


@app.get("/alerts", response_class=HTMLResponse)
def alerts(request: Request):
    from niveshak.data.service import get_service
    from niveshak.watch.monitor import WatchStore
    from niveshak.watch.schedule import scan_schedule_status, schedule_status

    ws = WatchStore(get_service().store)
    return templates.TemplateResponse(request, "alerts.html", {
        "alerts": ws.recent_alerts(limit=50),
        "last_run_at": ws.get_state("last_run_at"),
        "last_run_summary": ws.get_state("last_run_summary"),
        "last_regime": ws.get_state("last_regime"),
        "sched": schedule_status(),
        "scan_sched": scan_schedule_status(),
    })


@app.get("/portfolio", response_class=HTMLResponse)
def portfolio_view(request: Request):
    from niveshak.agents.graph import load_portfolio
    from niveshak.analytics.crowding import load_latest_crowding
    from niveshak.analytics.diagnose import diagnose_portfolio
    from niveshak.analytics.tax_plan import plan_taxes
    from niveshak.config import ROOT
    from niveshak.data.service import get_service

    s = get_settings()
    pf_path = ROOT / "portfolio.yaml"
    pf = load_portfolio(pf_path) if pf_path.exists() else {}
    ds = get_service()
    diag = diagnose_portfolio(pf, ds, s) if pf.get("holdings") else None
    prices = {h.symbol: h.price for h in diag.holdings} if diag else {}
    tp = plan_taxes(pf, prices, s.get("tax", {})) if pf.get("holdings") else None

    # Read pre-computed crowding.json from latest scan (non-blocking; avoids parsing 200 memos & 40 price fetches on HTTP GET)
    loaded_cr = load_latest_crowding(Path(s["reports_dir"]))
    crowding = loaded_cr[1] if loaded_cr else None

    return templates.TemplateResponse(request, "portfolio.html", {
        "has_portfolio": bool(pf.get("holdings")),
        "diag": diag,
        "tax_plan": tp,
        "crowding": crowding,
        "report_links": _latest_report_map() if pf.get("holdings") else {},
    })


def _kernel_page_context(halt_notice: str = "") -> dict:
    from niveshak.data.service import get_service
    from niveshak.kernel.cycle import PRIMARY_BOOK, isolate_kernel_settings
    from niveshak.kernel.scorecard import build_scorecard, load_scorecard_prices
    from niveshak.kernel.store import BookStore
    from niveshak.watch.schedule import kernel_schedule_status

    s = isolate_kernel_settings(get_settings())
    scfg = s["kernel"]
    ds = get_service()
    bs = BookStore(ds.store)
    prices = load_scorecard_prices(
        ds, bs, cache_only=True, horizon_days=int(scfg.get("attribution_horizon_days", 90))
    )
    sc = build_scorecard(bs, current_prices=prices, kernel_cfg=scfg, tax_cfg=s["tax"])
    return {
        "scorecard": sc,
        "lots": bs.open_lots(PRIMARY_BOOK),
        "intents": list(reversed(bs.list_intents(PRIMARY_BOOK, limit=40))),
        "decisions": bs.list_decisions(PRIMARY_BOOK, limit=100),
        "nav_history": list(reversed(bs.nav_history(PRIMARY_BOOK)[-30:])),
        "sched": kernel_schedule_status(),
        "last_decide_at": bs.get_state("last_decide_at"),
        "last_execute_at": bs.get_state("last_execute_at"),
        "halt_notice": halt_notice,
        "report_links": _latest_kernel_report_map(),
    }


@app.get("/kernel", response_class=HTMLResponse)
def kernel_view(request: Request, halted: str | None = None):
    ctx = _kernel_page_context()
    if halted:
        requested = [b.strip() for b in halted.split(",") if b.strip()]
        still_halted = [
            bid for bid in requested
            if (ctx["scorecard"]["books"].get(bid) or {}).get("status") == "halted"
        ]
        if still_halted:
            ctx["halt_notice"] = f"Halted book(s): {', '.join(still_halted)}"
    return templates.TemplateResponse(request, "kernel.html", ctx)


@app.get("/swarm", response_class=RedirectResponse)
def swarm_legacy_redirect(halted: str | None = None):
    qs = f"?halted={quote_plus(halted)}" if halted else ""
    return RedirectResponse(url=f"/kernel{qs}", status_code=307)


@app.get("/kernel/reports/{day}/{symbol}", response_class=HTMLResponse)
def kernel_report(request: Request, day: str, symbol: str, format: str | None = None):  # noqa: A002
    root = _kernel_reports_root()
    sym = symbol.upper()
    path = (root / day / f"{sym}.json").resolve()
    if root not in path.parents or not path.exists():
        raise HTTPException(404, "kernel report not found")
    memo = render.load_memo(path)
    raw_fmt = (format or render.default_report_detail()).lower()
    mode = "long" if raw_fmt == "long" else "short"
    other = "short" if mode == "long" else "long"
    switch_url = f"/kernel/reports/{day}/{sym}?format={other}"
    return templates.TemplateResponse(request, "report.html", {
        "body": render.to_html(memo, standalone=False, pdf_url=None, detail=mode, switch_url=switch_url),
        "memo": memo,
        "day": day,
        "mode": mode,
        "pdf_url": None,
        "switch_url": switch_url,
    })


@app.get("/swarm/reports/{day}/{symbol}", response_class=RedirectResponse)
def swarm_report_legacy_redirect(day: str, symbol: str, format: str | None = None):  # noqa: A002
    qs = f"?format={quote_plus(format)}" if format else ""
    return RedirectResponse(url=f"/kernel/reports/{day}/{symbol}{qs}", status_code=307)


@app.post("/kernel/halt")
@app.post("/swarm/halt")
def kernel_halt_web(request: Request):
    _check_same_origin(request)
    from niveshak.data.service import get_service
    from niveshak.kernel.store import BookStore

    bs = BookStore(get_service().store)
    halted = []
    for b in bs.list_books():
        if str(b["book_id"]).startswith("sandbox_"):
            continue
        bs.set_book_status(b["book_id"], "halted", "halted via local web dashboard")
        halted.append(b["book_id"])
    # Post-Redirect-Get (303) so browser Reload on /kernel never re-submits POST /kernel/halt after CLI resume.
    qs = f"?halted={quote_plus(','.join(halted))}" if halted else ""
    return RedirectResponse(url=f"/kernel{qs}", status_code=303)


def _rebase_return_pct(rows: list[dict], start_date: str | None, key: str = "modelled_nav") -> float | None:
    if not rows:
        return None
    sub = [r for r in rows if not start_date or str(r.get("as_of") or "") >= start_date]
    if len(sub) < 2:
        return None
    v0 = sub[0].get(key)
    v1 = sub[-1].get(key)
    if v0 is None or v1 is None or float(v0) <= 0:
        return None
    return round((float(v1) / float(v0) - 1.0) * 100.0, 2)


def _explorer_page_context(explorer_db: Path | None = None) -> dict:
    """Read-only dual-DB dashboard context: reads `data/sandbox/explorer.db` (?mode=ro) alongside Phase 1 DB."""
    import json
    import sqlite3

    from niveshak.config import ROOT
    from niveshak.data.service import get_service
    from niveshak.kernel.store import BookStore

    db_path = (explorer_db or (ROOT / "data" / "sandbox" / "explorer.db")).resolve()
    if not db_path.exists():
        return {"initialized": False, "db_path": str(db_path), "error": ""}

    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.OperationalError as exc:
        return {"initialized": False, "db_path": str(db_path), "error": f"Could not open Explorer DB read-only: {exc}"}
    con.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

        def _rows(sql: str, params: tuple = ()) -> list[dict]:
            return [dict(r) for r in con.execute(sql, params).fetchall()]

        books = {b["book_id"]: b for b in _rows("SELECT * FROM swarm_books")} if "swarm_books" in tables else {}
        e_id = "sandbox_explorer"
        b_id = "sandbox_rules_baseline"
        e_book = books.get(e_id)
        b_book = books.get(b_id)

        e_nav = _rows("SELECT * FROM swarm_nav WHERE book_id = ? ORDER BY as_of ASC", (e_id,)) if "swarm_nav" in tables else []
        b_nav = _rows("SELECT * FROM swarm_nav WHERE book_id = ? ORDER BY as_of ASC", (b_id,)) if "swarm_nav" in tables else []
        start_date = str(e_nav[0]["as_of"]) if e_nav else None

        lots = (
            _rows("SELECT * FROM swarm_lots WHERE book_id = ? AND remaining_qty > 0 ORDER BY symbol", (e_id,))
            if "swarm_lots" in tables
            else []
        )
        runs = _rows("SELECT * FROM explorer_runs ORDER BY started_at DESC LIMIT 20") if "explorer_runs" in tables else []
        pending = (
            _rows(
                "SELECT book_id, side, symbol, target_session_date FROM swarm_intents "
                "WHERE status IN ('PLANNED', 'DEFERRED') ORDER BY target_session_date, id"
            )
            if "swarm_intents" in tables
            else []
        )
        latest_evening = next((r for r in runs if r.get("slot") == "evening"), runs[0] if runs else None)
        mood = json.loads(latest_evening["mood_json"]) if latest_evening and latest_evening.get("mood_json") else {}
        sectors = json.loads(latest_evening["sectors_json"]) if latest_evening and latest_evening.get("sectors_json") else []

        events = (
            _rows(
                "SELECT * FROM explorer_events WHERE action != 'watch' ORDER BY first_seen_at DESC LIMIT 40"
            )
            if "explorer_events" in tables
            else []
        )
        for ev in events:
            ev["symbols"] = json.loads(ev.get("symbols_json") or "[]")
            ev["sectors"] = json.loads(ev.get("sectors_json") or "[]")
            ev["publishers"] = json.loads(ev.get("publishers_json") or "[]")

        watchlist = (
            _rows("SELECT * FROM explorer_watchlist WHERE status = 'watching' ORDER BY conviction DESC")
            if "explorer_watchlist" in tables
            else []
        )
        for w in watchlist:
            w["source_tags"] = json.loads(w.get("source_tags_json") or "[]")

        journal = (
            _rows("SELECT * FROM explorer_journal ORDER BY created_at DESC LIMIT 40")
            if "explorer_journal" in tables
            else []
        )
        for j in journal:
            j["source_tags"] = json.loads(j.get("source_tags_json") or "[]")
            j["entry_plan"] = json.loads(j.get("entry_plan_json") or "{}")

        usage_row = (
            con.execute(
                "SELECT COALESCE(SUM(llm_calls),0), COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(completion_tokens),0) "
                "FROM explorer_runs"
            ).fetchone()
            if "explorer_runs" in tables
            else (0, 0, 0)
        )
        ai_cost = (
            float(con.execute("SELECT COALESCE(SUM(amount_rs),0) FROM explorer_ai_costs").fetchone()[0] or 0.0)
            if "explorer_ai_costs" in tables
            else 0.0
        )
    except sqlite3.OperationalError as exc:
        return {"initialized": False, "db_path": str(db_path), "error": f"Explorer DB read error: {exc}"}
    finally:
        con.close()

    # Aggregate multi-lot FIFO holdings per symbol and attach journal entry-plan levels for inline holding charts
    j_by_sym = {j["symbol"]: j for j in journal if j.get("status") == "open"}
    agg_lots: dict[str, dict] = {}
    for lt in lots:
        sym = lt["symbol"]
        q = int(lt["remaining_qty"])
        px = float(lt["buy_price"])
        stp = float(lt["stop_price"]) if lt.get("stop_price") else None
        if sym not in agg_lots:
            agg_lots[sym] = {
                **lt,
                "remaining_qty": q,
                "_cost": q * px,
                "stop_price": stp,
            }
        else:
            cur = agg_lots[sym]
            cur["remaining_qty"] += q
            cur["_cost"] += q * px
            if stp is not None and (cur["stop_price"] is None or stp > cur["stop_price"]):
                cur["stop_price"] = stp
    holding_charts = []
    for sym, cur in agg_lots.items():
        tot_q = max(int(cur["remaining_qty"]), 1)
        buy_px = round(float(cur.pop("_cost")) / tot_q, 2)
        stop_px = float(cur["stop_price"]) if cur.get("stop_price") else round(buy_px * 0.85, 2)
        plan = (j_by_sym.get(sym) or {}).get("entry_plan") or {}
        add_px = float(plan["add_level"]) if plan.get("add_level") else round(buy_px * 1.10, 2)
        lo_p = min(stop_px, buy_px) * 0.96
        hi_p = max(add_px, buy_px) * 1.04
        span = max(hi_p - lo_p, 1.0)
        holding_charts.append({
            **cur,
            "buy_price": buy_px,
            "stop_price": stop_px,
            "add_level": add_px,
            "exit_rule": plan.get("exit_rule", "weekly-close trailing stop"),
            "pct_stop": round((stop_px - lo_p) / span * 100.0, 1),
            "pct_entry": round((buy_px - lo_p) / span * 100.0, 1),
            "pct_add": round((add_px - lo_p) / span * 100.0, 1),
        })

    # Rebased-to-start-date comparisons against Phase 1 live books in data/niveshak.db (read-only)
    e_latest_nav = (
        round(float(e_nav[-1]["modelled_nav"]) - ai_cost, 2)
        if e_nav
        else (float(e_book["initial_capital"]) if e_book else 0.0)
    )
    if e_nav and len(e_nav) >= 2 and float(e_nav[0]["modelled_nav"]) > 0:
        e_ret_pct: float | None = round((e_latest_nav / float(e_nav[0]["modelled_nav"]) - 1.0) * 100.0, 2)
    else:
        e_ret_pct = _rebase_return_pct(e_nav, start_date, "modelled_nav")
    comparisons: list[dict] = [
        {
            "label": "Explorer (sandbox_explorer)",
            "ret_pct": e_ret_pct,
            "nav": e_latest_nav,
            "status": (e_book or {}).get("status", "uninitialized"),
        },
        {
            "label": "Matched Baseline (sandbox_rules_baseline)",
            "ret_pct": _rebase_return_pct(b_nav, start_date, "modelled_nav"),
            "nav": float(b_nav[-1]["modelled_nav"]) if b_nav else (float(b_book["initial_capital"]) if b_book else 0.0),
            "status": (b_book or {}).get("status", "uninitialized"),
        },
        {
            "label": "Nifty 500 (^CRSLDX)",
            "ret_pct": _rebase_return_pct(e_nav, start_date, "bench_nifty500"),
            "nav": None,
            "status": "benchmark",
        },
        {
            "label": "MOMENTUM.NS ETF",
            "ret_pct": _rebase_return_pct(e_nav, start_date, "bench_mom30"),
            "nav": None,
            "status": "benchmark",
        },
    ]
    try:
        p1_bs = BookStore(get_service().store)
        p1_pairs = (
            ("niveshak_swarm", "Phase 1 niveshak_swarm (rebased)"),
            ("rules_only", "Phase 1 rules_only (rebased)"),
        )
        for p1_id, lbl in p1_pairs:
            p1_hist = p1_bs.nav_history(p1_id)
            if p1_hist:
                comparisons.append({
                    "label": lbl,
                    "ret_pct": _rebase_return_pct(p1_hist, start_date, "modelled_nav"),
                    "nav": float(p1_hist[-1]["modelled_nav"]),
                    "status": (p1_bs.get_book(p1_id) or {}).get("status", "active"),
                })
    except Exception:  # noqa: BLE001 - dashboard still renders if Phase 1 DB unavailable
        pass

    # Checked by plist name: `sandbox/` is not part of the packaged app, so it is not imported here.
    agents = Path.home() / "Library" / "LaunchAgents"
    installed = sum((agents / f"com.niveshak.explorer.{s}.plist").exists() for s in ("evening", "premarket", "execute"))
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    today = now.date().isoformat()
    grouped: dict[tuple[str, str], list[str]] = {}
    for p in pending:
        book = "Explorer" if p["book_id"] == e_id else ("Baseline" if p["book_id"] == b_id else str(p["book_id"]))
        grouped.setdefault((book, str(p["target_session_date"])), []).append(f"{p['side']} {p['symbol']}")
    last = runs[0] if runs else None
    run_status = {
        "schedule": {0: "off", 3: "on"}.get(installed, "partly installed"),
        "last_run": last and {
            "slot": last["slot"],
            "status": last["status"],
            "at": _ist(datetime.fromisoformat(last["completed_at"] or last["started_at"])),
        },
        "pending": [
            {"book": book, "date": day, "orders": orders, "missed": (day, "15:15") < (today, now.strftime("%H:%M"))}
            for (book, day), orders in grouped.items()
        ],
    }

    return {
        "initialized": True,
        "run_status": run_status,
        "db_path": str(db_path),
        "start_date": start_date,
        "explorer_book": e_book,
        "baseline_book": b_book,
        "mood": mood,
        "sectors": sectors[:12],
        "comparisons": comparisons,
        "holdings": holding_charts,
        "events": events,
        "watchlist": watchlist,
        "journal": journal,
        "llm_usage": {
            "calls": int(usage_row[0]),
            "prompt_tokens": int(usage_row[1]),
            "completion_tokens": int(usage_row[2]),
            "ai_cost_rs": round(ai_cost, 2),
        },
    }


@app.get("/explorer", response_class=HTMLResponse)
def explorer_view(request: Request):
    return templates.TemplateResponse(request, "explorer.html", _explorer_page_context())
