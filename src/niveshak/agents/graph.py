# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""LangGraph pipeline: resolve -> gather -> features -> {analysts, research} -> debate -> risk -> render."""

from __future__ import annotations

import inspect
import logging
import operator
import re
import sqlite3
import threading
import uuid
from datetime import date
from pathlib import Path
from typing import Annotated, Any, TypedDict

import yaml
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from niveshak.agents.analysts import run_analyst, run_risk_manager
from niveshak.agents.claims import check_facts
from niveshak.agents.llm import llm_ready
from niveshak.analytics import fundamentals, macro, risk, tax, technicals
from niveshak.config import ROOT, get_settings
from niveshak.data.providers.news import names_company
from niveshak.data.service import DataService, get_service
from niveshak.models import AnalystReport, Facts, Instrument, InvestmentMemo, NewsItem, Rating

log = logging.getLogger(__name__)


def merge(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


class State(TypedDict, total=False):
    run_id: str
    symbol: str
    capital: float | None
    portfolio: dict
    use_llm: bool
    use_research: bool
    research_only: bool
    with_documents: bool
    refresh: bool
    instrument: Instrument
    facts: Annotated[dict[str, Facts], merge]
    reports: Annotated[dict[str, AnalystReport], merge]
    news: list[NewsItem]
    memo: InvestmentMemo
    paths: dict
    research: dict
    debate: dict
    freshness: dict
    warnings: Annotated[list[str], operator.add]
    llm_models: Annotated[list[str], operator.add]


def load_portfolio(path: str | Path | None) -> dict:
    if not path:
        return {}
    p = Path(path)
    return yaml.safe_load(p.read_text()) or {} if p.exists() else {}


def _norm_sym(raw: Any) -> str:
    return str(raw or "").strip().upper().removesuffix(".NS").removesuffix(".BO")


def portfolio_symbols(portfolio: dict | None) -> tuple[list[str], list[str]]:
    """Return deduplicated `(held_symbols, watchlist_symbols)` from a parsed `portfolio.yaml` dict."""
    pf = portfolio or {}
    held: list[str] = []
    held_seen: set[str] = set()
    for h in pf.get("holdings") or []:
        if not isinstance(h, dict):
            continue
        sym = _norm_sym(h.get("symbol"))
        if sym and int(h.get("qty") or 0) > 0 and sym not in held_seen:
            held_seen.add(sym)
            held.append(sym)
    watch: list[str] = []
    watch_seen: set[str] = set()
    for item in pf.get("watchlist") or []:
        raw = item.get("symbol") if isinstance(item, dict) else item
        sym = _norm_sym(raw)
        if sym and sym not in held_seen and sym not in watch_seen:
            watch_seen.add(sym)
            watch.append(sym)
    return held, watch


class Pipeline:
    def __init__(
        self,
        service: DataService | None = None,
        checkpoint_db: str | Path | None = None,
        checkpoint: bool = True,
        reports_dir: str | Path | None = None,
        persist_shared_state: bool = True,
        save_reports: bool = True,
        settings: dict | None = None,
    ):
        self.s = settings if settings is not None else get_settings()
        self.ds = service or get_service()
        self.llm = self.s["llm"]
        self.reports_dir = str(reports_dir) if reports_dir is not None else self.s["reports_dir"]
        self.persist_shared_state = bool(persist_shared_state)
        self.save_reports = bool(save_reports)
        # Run-scoped large objects (DataFrames, EvidenceStore) live in memory rather than checkpoints.db,
        # eliminating multi-GB checkpoint bloat and avoiding pickle_fallback deserialization entirely.
        self._runtime: dict[str, dict[str, Any]] = {}
        self._rt_lock = threading.Lock()
        self.checkpointer = None
        if checkpoint:
            db = Path(checkpoint_db or ROOT / "data" / "checkpoints.db")
            db.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(db), check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            allowed = [
                ("niveshak.models", name)
                for name in ("Instrument", "Facts", "Stance", "AnalystReport", "NewsItem", "Rating",
                             "Gate", "TaxScenario", "Position", "InvestmentMemo")
            ]
            self.checkpointer = SqliteSaver(
                conn, serde=JsonPlusSerializer(pickle_fallback=False, allowed_msgpack_modules=allowed)
            )
        self.graph = self._build().compile(checkpointer=self.checkpointer)

    def _rt(self, st: State) -> dict[str, Any]:
        rid = st["run_id"]
        with self._rt_lock:
            return self._runtime.setdefault(rid, {})

    # ---------- nodes ----------
    def resolve(self, st: State) -> dict:
        return {"instrument": self.ds.resolve(st["symbol"])}

    def gather(self, st: State) -> dict:
        gather_fn = self.ds.gather
        if "settings" in inspect.signature(gather_fn).parameters:
            data = gather_fn(st["instrument"], refresh=st.get("refresh", False), settings=self.s)
        else:
            data = gather_fn(st["instrument"], refresh=st.get("refresh", False))
        warns = [f"{k}: {w}" for k, env in data.items() for w in env.warnings]
        if not data["prices"].ok:
            raise RuntimeError(f"no price data for {st['symbol']}: {data['prices'].warnings}")
        self._rt(st)["data"] = data
        if macro.incident_lookback(self.s) is not None and "news" in data and data["news"].ok:
            # Filtered here so scoring, research evidence and the timeline never see another company's headline.
            inst = st["instrument"]
            data["news"] = data["news"].model_copy(update={"data": [
                n for n in data["news"].data if names_company(n.title, inst.name, inst.symbol)
            ]})
        # Capture lightweight freshness snapshot in State so callers (e.g. Explorer) inspect full data freshness
        # cleanly even after Pipeline.run()'s finally block pops self._runtime[run_id].
        freshness: dict[str, Any] = {}
        for k in ("prices", "fundamentals", "announcements", "news"):
            env = data.get(k)
            if env is not None:
                p_as_of = env.as_of
                if p_as_of is None and k == "prices" and env.ok and env.data is not None and not env.data.empty:
                    p_as_of = env.data.index[-1].date()
                freshness[k] = {
                    "ok": bool(env.ok),
                    "stale": bool(env.stale),
                    "as_of": p_as_of.isoformat() if isinstance(p_as_of, date) else None,
                    "fetched_at": env.fetched_at.isoformat() if getattr(env, "fetched_at", None) else None,
                }
        if bool((self.s.get("research") or {}).get("latest_facts", False)) and hasattr(self.ds, "latest_result"):
            try:
                lr = self.ds.latest_result(st["instrument"].symbol)
                if lr.ok and isinstance(lr.data, dict) and isinstance(lr.data.get("period_end"), date):
                    freshness["latest_result"] = {
                        "ok": True,
                        "stale": bool(lr.stale),
                        "period_end": lr.data["period_end"].isoformat(),
                    }
            except Exception:  # noqa: BLE001 - best-effort latest_result check
                pass
        return {"instrument": st["instrument"], "freshness": freshness, "warnings": warns}

    def features(self, st: State) -> dict:
        d, inst = self._rt(st)["data"], st["instrument"]
        val = lambda k: d[k].data if k in d and d[k].ok else None  # noqa: E731
        tf = technicals.analyze(val("prices"), val("benchmark"), val("sector_index"))
        ms = val("microstructure") or {}
        if inst.series or ms.get("series"):
            tf.metrics["trading_series"] = inst.series or ms.get("series")
        for mk in (
            "delivery_pct", "circuit_band_pct", "circuit_band_raw", "asm_stage", "asm_kind", "gsm", "esm",
            "days_since_listing", "next_ipo_lockin_label", "next_ipo_lockin_date", "next_ipo_lockin_days",
            "ipo_lockin_cliff",
        ):
            if ms.get(mk) is not None:
                tf.metrics[mk] = ms[mk]
        if ms.get("flags"):
            tf.metrics["surveillance_flags"] = ms["flags"]
            tf.red_flags.append("NSE surveillance: " + ", ".join(ms["flags"]))
        if ms.get("delivery_pct") is not None:
            tf.signals.append(f"latest NSE delivery {ms['delivery_pct']}% of traded volume")
        min_band = self.s.get("gates", {}).get("min_circuit_band_pct", 5)
        if ms.get("circuit_band_pct") is not None and ms["circuit_band_pct"] <= min_band:
            tf.red_flags.append(f"tight {ms['circuit_band_pct']:g}% daily circuit band")
        if ms.get("ipo_lockin_cliff"):
            tf.red_flags.append(
                f"IPO lock-in cliff ({ms.get('next_ipo_lockin_label')}) in {ms.get('next_ipo_lockin_days')} days"
            )
        uni, mom = val("momentum_universe"), tf.metrics.get("momentum_12_1_pct")
        if uni is not None and len(uni) and mom is not None:
            uni_name = self.s["ratings"].get("momentum_universe", "nifty200")
            uni_label = "Nifty 200" if uni_name.lower() == "nifty200" else uni_name
            in_uni = inst.symbol in uni.index
            tf.metrics["momentum_pct_rank"] = round(float((uni < mom).mean() * 100), 1)
            tf.metrics["in_momentum_universe"] = bool(in_uni)
            if in_uni:
                tf.signals.append(f"12-1 month momentum {mom:+.1f}%: percentile {tf.metrics['momentum_pct_rank']:.0f} "
                                  f"in the {uni_label}")
            else:
                scope_note = "Nifty 500 member, outside Nifty 200" if inst.in_nifty500 else f"outside {uni_label}"
                tf.signals.append(
                    f"12-1 month momentum {mom:+.1f}%: percentile {tf.metrics['momentum_pct_rank']:.0f} "
                    f"against the {uni_label} reference distribution ({inst.symbol} is {scope_note})"
                )
        else:
            tf.data_gaps.append("momentum universe unavailable: momentum percentile not computed")
        ff = fundamentals.analyze(val("fundamentals"), inst, val("shareholding"), val("pledge"), self.s.get("forensic"))
        news = list(val("news") or [])
        mf = macro.analyze(
            inst, val("benchmark"), val("sector_index"), val("macro"),
            {k.removeprefix("proxy_"): val(k) for k in d if k.startswith("proxy_")},
            val("announcements"), news,
            fii_dii=val("fii_dii"), large_deals=ms.get("large_deals_90d"), corp_actions=ms.get("corp_actions"),
            incident_lookback_days=macro.incident_lookback(self.s),
        )
        return {"facts": {"technical": tf, "fundamental": ff, "macro_news": mf}, "news": news}

    def _analyst(self, agent: str, st: State, **kw) -> tuple[AnalystReport, list[int]]:
        model = self.llm["quick_model"]
        use_analyst_llm = bool(st.get("use_llm", False)) and not bool(st.get("research_only", False))
        return run_analyst(agent, st["facts"][agent], model, use_analyst_llm, self.llm,
                           tech=check_facts(st["facts"]), **kw)

    def fundamental_agent(self, st: State) -> dict:
        rep, _ = self._analyst("fundamental", st)
        return {"reports": {"fundamental": rep}, "llm_models": [self.llm["quick_model"]] if rep.llm_used else []}

    def technical_agent(self, st: State) -> dict:
        rep, _ = self._analyst("technical", st)
        return {"reports": {"technical": rep}, "llm_models": [self.llm["quick_model"]] if rep.llm_used else []}

    def macro_news_agent(self, st: State) -> dict:
        news = st.get("news") or []
        rep, impacts = self._analyst("macro_news", st, headlines=news)
        out: dict[str, Any] = {"reports": {"macro_news": rep},
                               "llm_models": [self.llm["quick_model"]] if rep.llm_used else []}
        if impacts:
            scored = [n.model_copy(update={"impact": i}) for n, i in zip(news, impacts, strict=False)]
            d, inst = self._rt(st)["data"], st["instrument"]
            val = lambda k: d[k].data if k in d and d[k].ok else None  # noqa: E731
            ms = val("microstructure") or {}
            out["facts"] = {"macro_news": macro.analyze(
                inst, val("benchmark"), val("sector_index"), val("macro"),
                {k.removeprefix("proxy_"): val(k) for k in d if k.startswith("proxy_")}, val("announcements"), scored,
                fii_dii=val("fii_dii"), large_deals=ms.get("large_deals_90d"), corp_actions=ms.get("corp_actions"),
                incident_lookback_days=macro.incident_lookback(self.s),
            )}
            out["news"] = scored
        return out

    def research_node(self, st: State) -> dict:
        from niveshak.research.agent import run_research
        from niveshak.research.pipeline import build_context

        rcfg = self.s.get("research", {})
        enabled = st.get("use_research", rcfg.get("enabled", True))
        if not enabled:
            self._rt(st)["rctx"] = {}
            return {"research": {}}
        data = self._rt(st)["data"]
        with_docs = st.get("with_documents", True)
        latest_facts = bool(rcfg.get("latest_facts", False))
        explorer_lessons = bool(rcfg.get("explorer_lessons", False))
        try:
            ctx = build_context(
                st["instrument"], data, st["facts"], self.ds, self.s,
                with_documents=bool(with_docs), use_shared_state=self.persist_shared_state,
                latest_facts=latest_facts, explorer_lessons=explorer_lessons,
            )
        except Exception as e:  # noqa: BLE001 - research is an enrichment; the memo must still be produced
            log.exception("research context failed")
            self._rt(st)["rctx"] = {}
            return {"research": {}, "warnings": [f"research context failed: {e}"]}
        self._rt(st)["rctx"] = ctx
        out: dict[str, Any] = {"warnings": [f"research: {w}" for w in ctx["warnings"]]}
        if st.get("use_llm"):
            def fetch_pdf(url: str) -> str:
                env = self.ds.transcript_text(url)
                if not env.ok:
                    raise ValueError("; ".join(env.warnings)[:120])
                return env.data

            res = run_research(
                ctx["store"],
                ctx["brief"],
                self.llm["quick_model"],
                self.llm,
                rcfg,
                check_facts(st["facts"]),
                fetch_pdf,
                latest_facts=latest_facts,
                timeline=ctx.get("timeline") if latest_facts else None,
            )
            r_dump = res.model_dump()
            if latest_facts:
                r_dump["timeline"] = ctx.get("timeline") or []
            out["research"] = r_dump
            out["warnings"] += [f"research: {w}" for w in res.warnings]
            models = []
            if res.llm_used:
                models.append(res.model_used or self.llm["quick_model"])
            if res.audit_used:
                models.append(self.llm["deep_model"])
            out["llm_models"] = models
        else:
            out["research"] = {"timeline": ctx.get("timeline") or []} if latest_facts else {}
        return out

    def debate_node(self, st: State) -> dict:
        from niveshak.research.debate import run_debate
        from niveshak.research.pipeline import KEY_FACTS

        ctx, research = self._rt(st).get("rctx") or {}, st.get("research") or {}
        if not (st.get("use_llm") and ctx and research.get("findings")):
            return {"debate": {}}
        store = ctx["store"]
        ids = [f"F.{d}.{k}" for d, ks in KEY_FACTS.items() for k in ks]
        ids += [i for i in store.ids("fact") if ".red_flag_" in i]
        ids += store.ids("valuation") + store.ids("peer") + store.ids("change") + store.ids("lesson")
        if bool((self.s.get("research") or {}).get("latest_facts", False)):
            ids += store.ids("timeline")
        # Include opened filing PDF passages (document) alongside filing titles so Bull/Bear/Judge read the actual
        # financial/cash-flow statement even if a research finding citing those pages was dropped during verification.
        ids += store.ids("document")[:6] + store.ids("filing")[:8]
        ids += [i for f in research["findings"] for i in f["evidence_ids"]]
        ids = [i for i in dict.fromkeys(ids) if store.has(i)]
        findings = "\n".join(f"- ({f['type']}, {f['direction']}, {f['materiality']}) {f['claim']} {f['evidence_ids']}"
                             for f in research["findings"])
        brief = f"{ctx['brief']}\n\nRESEARCH FINDINGS (verified):\n{findings}"
        res = run_debate(store, ids, brief, self.llm["quick_model"], self.llm["deep_model"], self.llm,
                         check_facts(st["facts"]))
        return {"debate": res.model_dump(), "warnings": [f"debate: {w}" for w in res.warnings],
                "llm_models": [self.llm["quick_model"], self.llm["deep_model"]] if res.llm_used else []}

    def risk_manager(self, st: State) -> dict:
        rt = self._rt(st)
        data = rt["data"]
        facts, reports, inst = st["facts"], st["reports"], st["instrument"]
        pf = st.get("portfolio") or {}
        capital = float(st.get("capital") or pf.get("capital") or self.s["risk"]["capital"])
        price = facts["technical"].metrics["price"]
        holdings = pf.get("holdings") or []

        def _holding_val(h: dict) -> float:
            px = price if h.get("symbol") == inst.symbol else float(h.get("current_price") or h["avg_cost"])
            return float(h["qty"]) * px

        # Include current mark-to-market exposure in BOTH same-sector peers and existing lots of this symbol.
        existing_self_val = sum(_holding_val(h) for h in holdings if h.get("symbol") == inst.symbol)
        sector_exposure = sum(
            _holding_val(h) for h in holdings
            if (h.get("sector") and h["sector"] == inst.industry) or h.get("symbol") == inst.symbol
        )
        adjustments = {k: r.score_adjustment for k, r in reports.items() if r.llm_used}
        data_warn = sum(1 for env in data.values() if env.stale or not env.ok)
        data_warn += sum(1 for w in data["fundamentals"].warnings if w.startswith("cross-check"))
        plan = risk.decide(facts, adjustments, self.s, capital, sector_exposure, data_warn)
        if plan.position and existing_self_val > 0 and plan.entry:
            max_amt = capital * self.s["risk"]["max_position_pct"] / 100
            room = max(0.0, max_amt - existing_self_val)
            if plan.position.amount > room:
                new_qty = int(room // plan.entry)
                per_share = max(plan.entry - (plan.stop or 0), 0.0)
                note = "; ".join(filter(None, [
                    plan.position.note,
                    f"reduced for existing {inst.symbol} holding (Rs {existing_self_val:,.0f})",
                ]))
                plan.position = plan.position.model_copy(update={
                    "qty": new_qty,
                    "amount": round(new_qty * plan.entry, 2),
                    "pct_capital": round(new_qty * plan.entry / capital * 100, 2),
                    "risk_amount": round(new_qty * per_share, 2),
                    "note": note,
                })

        ctx, research, debate = rt.get("rctx") or {}, st.get("research") or {}, st.get("debate") or {}
        judge = (debate or {}).get("judge") or {}
        human_review = ""
        if judge.get("human_review"):
            human_review = (judge.get("human_review_reason") or "").strip() or "Debate judge requested manual review"

        # Promoted `judge_veto_v2` challenger: apply hard-cap BEFORE tax scenarios and Risk Manager narrative so the
        # entire memo (rating, thesis, entry_zone, position, tax scenarios, warnings, what_changed) stays 100% consistent.
        if (
            self.s.get("ratings", {}).get("judge_hard_cap")
            and plan.rating == Rating.BUY
            and (human_review or (judge.get("stronger_side") == "bear" and judge.get("thesis_robustness") == "weak"))
        ):
            why_cap = human_review or "debate judge found bear stronger with weak thesis robustness"
            plan.rating = Rating.WATCHLIST
            plan.entry_zone = None
            plan.position = None
            plan.rating_reasons.append(f"promoted rule (judge_hard_cap): capped BUY to WATCHLIST ({why_cap})")

        tcfg = dict(self.s["tax"], surcharge=tax.surcharge_rate(pf.get("taxable_income")))
        exemption_left = max(0.0, tcfg["ltcg_exemption"] - float(pf.get("realised_ltcg_this_fy") or 0))
        scenarios, tax_advice = [], ""
        if plan.position and plan.target_zone and plan.position.qty:
            scenarios, tax_advice = tax.new_position_scenarios(
                plan.entry, plan.target_zone[0], plan.position.qty, plan.horizon_months[0] * 30, tcfg, exemption_left)
        if scenarios and not pf.get("taxable_income"):
            tax_advice += " (Surcharge not applied; set taxable_income in portfolio.yaml if total income exceeds Rs 50 lakh.)"
        held = [h for h in holdings if h.get("symbol") == inst.symbol]
        if held:
            lot_msgs = []
            for h in held:
                bd = h["buy_date"] if isinstance(h["buy_date"], date) else date.fromisoformat(str(h["buy_date"]))
                lot_msgs.append(tax.holding_advice(inst.symbol, h["qty"], h["avg_cost"], bd, price, tcfg, exemption_left))
            tax_advice = " ".join(lot_msgs) + (" " + tax_advice if tax_advice else "")

        plan_payload = {
            "symbol": inst.symbol, "price": price, "rating": plan.rating.value, "composite_score": plan.composite,
            "score_components": plan.components, "rating_reasons": plan.rating_reasons,
            "gates": [g.model_dump() for g in plan.gates],
            "entry": plan.entry if plan.entry_zone else None, "entry_zone": plan.entry_zone,
            "stop": plan.stop, "stop_rule": plan.stop_rule, "target_zone": plan.target_zone,
            "target_note": plan.target_note, "reward_risk": plan.reward_risk, "horizon_months": plan.horizon_months,
            "position": plan.position.model_dump() if plan.position else None, "tax_advice": tax_advice,
        }
        store = ctx.get("store")
        if research.get("findings"):
            plan_payload["research_findings"] = research["findings"]
        if debate.get("judge"):
            plan_payload["debate_judge"] = debate["judge"]
        if ctx.get("valuation") and not ctx["valuation"].get("unavailable"):
            plan_payload["valuation"] = {k: ctx["valuation"].get(k) for k in (
                "reverse_dcf_implied_growth_pct", "reverse_dcf_note", "historical_growth_pct", "market_expectation",
                "base_fair_value", "base_upside_pct", "monte_carlo")}
        if ctx.get("changes"):
            plan_payload["what_changed"] = ctx["changes"]
        if ctx.get("lessons"):
            plan_payload["past_lessons"] = [
                {"id": f"L.{ls['id']}", "class": ls["error_class"], "lesson": ls["lesson_text"], "check": ls["check_next_time"]}
                for ls in ctx["lessons"]
            ]
        if store is not None:  # pass full cited chunks + pre-indexed filing PDF pages + latest filings (up to 2000 chars)
            cited = [i for f in research.get("findings", []) for i in f["evidence_ids"]]
            cited += [i for side in ("bull", "bear") for a in debate.get(side, []) for i in a["evidence_ids"]]
            judge_txts = [
                judge.get("swing_factor") or "",
                *(judge.get("what_would_change_mind") or []),
                *(judge.get("key_disagreements") or []),
                judge.get("human_review_reason") or "",
            ]
            cited += [i.strip() for grp in re.findall(r"\[([^\]]+)\]", " ".join(judge_txts)) for i in grp.split(",")]
            cited += store.ids("document")[:6] + store.ids("filing")[:8]
            plan_payload["evidence"] = {i: store.get(i).text[:2000] for i in dict.fromkeys(cited) if store.has(i)}
        use_rm_llm = bool(st.get("use_llm", False)) and not bool(st.get("research_only", False))
        narrative, nwarn, deep_used = run_risk_manager(plan, facts, reports, self.llm["deep_model"], use_rm_llm,
                                            self.llm, plan_payload)
        ann_events = macro.dedupe_announcements(data["announcements"].data or []) if data["announcements"].ok else []
        events = [n for n in ann_events if n.impact]
        events += [n for n in (st.get("news") or []) if n.impact]
        llm_models = sorted(set((st.get("llm_models") or []) + ([self.llm["deep_model"]] if deep_used else [])))
        warnings = list(dict.fromkeys((st.get("warnings") or []) + nwarn
                                      + [f"{k} agent: {w}" for k, r in reports.items() for w in r.warnings]))
        # Residual LLM errors after self-repair, or a judge's human-review flag, lower confidence one notch.
        down = {"high": "medium", "medium": "low", "low": "low"}
        confidence = plan.confidence
        if any("contradicted claims" in w or "unverified figures" in w for w in warnings):
            confidence = down[confidence]
            warnings.append("confidence lowered: LLM narrative still had issues after self-repair")
        if human_review:
            confidence = down[confidence]
            warnings.append(f"confidence lowered: judge requested human review ({human_review})")
            if plan.rating == Rating.BUY:
                warnings.append("autonomy hold: do not act on this BUY without manual review")
        elif plan.rating in (Rating.BUY, Rating.ACCUMULATE) and judge.get("stronger_side") == "bear":
            confidence = down[confidence]
            warnings.append(
                f"confidence lowered: debate judge found the bear case stronger than the bull case "
                f"(robustness: {judge.get('thesis_robustness')})"
            )
        elif judge.get("thesis_robustness") == "weak" and confidence == "high":
            confidence = "medium"
        memo = InvestmentMemo(
            symbol=inst.symbol, name=inst.name, industry=inst.industry, as_of=date.today(), price=price,
            rating=plan.rating, composite_score=plan.composite, score_components=plan.components,
            confidence=confidence, thesis=narrative.thesis, bull_case=narrative.bull_case,
            bear_case=narrative.bear_case + ([f"Analyst conflict: {narrative.conflicts}"] if narrative.conflicts else []),
            entry_zone=plan.entry_zone, target_zone=plan.target_zone, invalidation_price=plan.stop,
            invalidation_rule=plan.stop_rule, reward_risk=plan.reward_risk, horizon_months=plan.horizon_months,
            position=plan.position, tax=scenarios, tax_advice=tax_advice, gates=plan.gates,
            monitoring_triggers=narrative.monitoring_triggers, agent_reports=reports, facts=facts, events=events[:12],
            data_provenance=[env.provenance(k) for k, env in data.items()],
            warnings=warnings + [f"rating: {r}" for r in plan.rating_reasons], llm_models=llm_models,
        )
        memo.facts["technical"].metrics["target_note"] = plan.target_note
        memo.evidence = self._evidence(memo)
        memo.valuation = ctx.get("valuation") or {}
        memo.peers = ctx.get("peers") or {}
        memo.research = research
        memo.debate = debate
        memo.human_review = human_review
        prev = ctx.get("prev")
        memo.what_changed = (ctx.get("changes") or []) + (
            [f"rating changed {prev['rating']} -> {plan.rating.value}"] if prev and prev["rating"] != plan.rating.value else [])
        if store is not None:
            cited = [i for f in research.get("findings", []) for i in f["evidence_ids"]]
            cited += [i for side in ("bull", "bear") for a in debate.get(side, []) for i in a["evidence_ids"]]
            judge_txts = [
                judge.get("swing_factor") or "",
                *(judge.get("what_would_change_mind") or []),
                *(judge.get("key_disagreements") or []),
                judge.get("human_review_reason") or "",
            ]
            narrative_txt = " ".join([
                *memo.thesis, *memo.bull_case, *memo.bear_case, *memo.monitoring_triggers, *judge_txts,
            ])
            cited += [i.strip() for grp in re.findall(r"\[([^\]]+)\]", narrative_txt) for i in grp.split(",")]
            memo.evidence_index = {i: {"text": store.get(i).text[:2000], "source": store.get(i).source,
                                       "as_of": store.get(i).as_of, "url": store.get(i).url}
                                   for i in dict.fromkeys(cited) if store.has(i)}
        return {"memo": memo}

    def _evidence(self, memo: InvestmentMemo) -> dict:
        from niveshak.ledger import Ledger, load_calibration, track_record

        calib = load_calibration()
        live_rec = None
        prev_sig = None
        if self.persist_shared_state:
            ledger = Ledger(self.ds.store)
            prev = ledger.previous(memo.symbol, memo.as_of)
            live_rec = track_record(ledger.rows()).get(memo.rating.value)
            prev_sig = {"as_of": str(prev["as_of"]), "rating": prev["rating"]} if prev else None
        return {
            "backtest": (calib.get("ratings") or {}).get(memo.rating.value),
            "backtest_method": calib.get("method"),
            "backtest_period": calib.get("holdout_period"),
            "live": live_rec,
            "previous_signal": prev_sig,
        }

    def render(self, st: State) -> dict:
        from niveshak.learning.challengers import record_shadow_signals
        from niveshak.ledger import Ledger
        from niveshak.reports.render import save_memo
        from niveshak.research.memory import CompanyMemory, snapshot

        data = self._rt(st)["data"]
        m = st["memo"]
        paths = save_memo(m, self.reports_dir) if self.save_reports else {}
        if not self.persist_shared_state:
            return {"paths": paths}
        bench = data.get("benchmark")
        bench_px = float(bench.data["Close"].iloc[-1]) if bench is not None and bench.ok else None
        led = Ledger(self.ds.store)
        led.record(m, paths.get("html"), bench_px)

        # Loop 2 & 3 telemetry: log structured verification/cross-check anomalies and score shadow challengers.
        lcfg = self.s.get("learning", {})
        if lcfg.get("enabled", True):
            err_rows: list[tuple[str, str, str]] = []
            for w in m.warnings:
                if "unverified figures" in w:
                    agent = w.split(" agent:")[0] if " agent:" in w else "risk_manager"
                    err_rows.append((agent, "unverified_numbers", w))
                elif "contradicted claims" in w:
                    agent = w.split(" agent:")[0] if " agent:" in w else "risk_manager"
                    err_rows.append((agent, "contradiction", w))
                elif "research finding(s) rejected" in w:
                    err_rows.append(("research", "audit_rejected", w))
                elif "debate argument(s) dropped" in w:
                    err_rows.append(("debate", "debate_dropped", w))
                elif "cross-check:" in w:
                    err_rows.append(("data", "cross_check", w))
            led.log_errors(m.as_of, m.symbol, err_rows)
            record_shadow_signals(led, m, paths.get("html"), bench_px, lcfg.get("shadow_challengers"))

        anns = data["announcements"].data if data.get("announcements") and data["announcements"].ok else []
        CompanyMemory(self.ds.store).save(m.symbol, m.as_of, snapshot(
            m.rating.value, m.facts, (m.debate.get("judge") or {}).get("swing_factor"), m.thesis,
            anns[0].published.date().isoformat() if anns and anns[0].published else None))
        return {"paths": paths}

    # ---------- graph ----------
    def _build(self) -> StateGraph:
        g = StateGraph(State)
        g.add_node("resolve", self.resolve)
        g.add_node("gather_data", self.gather)
        g.add_node("compute_features", self.features)
        g.add_node("fundamental_analyst", self.fundamental_agent)
        g.add_node("technical_analyst", self.technical_agent)
        g.add_node("macro_news_analyst", self.macro_news_agent)
        g.add_node("research", self.research_node)
        g.add_node("debate", self.debate_node)
        g.add_node("risk_manager", self.risk_manager)
        g.add_node("render", self.render)
        g.add_edge(START, "resolve")
        g.add_edge("resolve", "gather_data")
        g.add_edge("gather_data", "compute_features")
        # Research runs concurrently with the 3 analysts (it reads facts/data, not analyst prose).
        parallel = ["fundamental_analyst", "technical_analyst", "macro_news_analyst", "research"]
        for node in parallel:
            g.add_edge("compute_features", node)
        g.add_edge(parallel, "debate")
        g.add_edge("debate", "risk_manager")
        g.add_edge("risk_manager", "render")
        g.add_edge("render", END)
        return g

    def use_llm(self, requested: bool) -> tuple[bool, str]:
        if not requested or not self.llm.get("enabled", True):
            return False, "LLM disabled"
        ok_q, why_q = llm_ready(self.llm["quick_model"])
        ok_d, why_d = llm_ready(self.llm["deep_model"])
        return (ok_q and ok_d), (why_q or why_d)

    def run(
        self,
        symbol: str,
        capital: float | None = None,
        portfolio: dict | None = None,
        llm: bool = True,
        refresh: bool = False,
        on_step=None,
        research: bool | None = None,
        with_documents: bool = True,
        research_only: bool = False,
    ) -> State:
        use, why = self.use_llm(llm)
        use_res = self.s.get("research", {}).get("enabled", True) if research is None else research
        run_id = f"{symbol.upper()}-{date.today()}-{uuid.uuid4().hex[:8]}"
        init: State = {
            "run_id": run_id,
            "symbol": symbol.upper(),
            "capital": capital,
            "portfolio": portfolio or {},
            "use_llm": use,
            "use_research": use_res,
            "research_only": bool(research_only),
            "with_documents": with_documents,
            "refresh": refresh,
            "warnings": [] if use or not llm else [f"LLM not used: {why}"],
        }
        cfg = {"configurable": {"thread_id": run_id}} if self.checkpointer is not None else {}
        final_state: dict[str, Any] = dict(init)
        try:
            for update in self.graph.stream(init, cfg, stream_mode="updates"):
                for node, delta in update.items():
                    if isinstance(delta, dict):
                        for k, v in delta.items():
                            if k in ("facts", "reports") and isinstance(v, dict):
                                final_state[k] = {**(final_state.get(k) or {}), **v}
                            elif k in ("warnings", "llm_models") and isinstance(v, list):
                                final_state[k] = list(final_state.get(k) or []) + v
                            else:
                                final_state[k] = v
                    if on_step:
                        on_step(node)
            return self.graph.get_state(cfg).values if self.checkpointer is not None else final_state
        finally:
            with self._rt_lock:
                self._runtime.pop(run_id, None)
