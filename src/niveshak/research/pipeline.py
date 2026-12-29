# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Builds the research context for one company: evidence store, valuation, peers, what-changed, and the brief
that the research agent and debate start from."""

from __future__ import annotations

import logging
from datetime import date

from niveshak.models import Facts, Instrument
from niveshak.research import evidence as ev
from niveshak.research.memory import CompanyMemory, closed_outcomes, snapshot, what_changed
from niveshak.research.valuation import peer_comparison, run_valuation

log = logging.getLogger(__name__)

KEY_FACTS = {
    "fundamental": [
        "roe_pct",
        "roe_5y_avg_pct",
        "roce_pct",
        "sales_cagr_3y",
        "eps_cagr_3y",
        "profit_yoy_last_q",
        "sales_yoy_last_q",
        "pe",
        "median_pe_5y",
        "pe_percentile_5y",
        "debt_to_equity",
        "interest_cover",
        "ocf_to_pat_3y",
        "ocf_to_pat_latest",
        "fcf_3y_cr",
        "fcf_to_pat_3y",
        "fcf_to_pat_latest",
        "fcf_yield_pct",
        "net_debt_cr",
        "net_debt_prev_cr",
        "other_income_pct_pbt",
        "promoter_pct",
        "promoter_change_4q_pp",
        "promoter_pledged_pct",
        "gross_npa_pct",
        "net_npa_pct",
        "roa_pct",
    ],
    "technical": [
        "price",
        "momentum_pct_rank",
        "momentum_12_1_pct",
        "mansfield_rs",
        "trend_stage",
        "sma200",
        "sma200_slope_pct_month",
        "pct_below_52w_high",
        "rel_return_12m_pp",
        "stock_vs_sector_3m_pp",
        "stock_vs_sector_6m_pp",
        "stock_vs_sector_12m_pp",
    ],
    "macro_news": ["sector_rel_6m_pp", "market_regime", "rbi_repo_rate_pct", "rbi_stance", "cpi_inflation_pct"],
}


def _val_evidence(store: ev.EvidenceStore, v: dict, price: float | None) -> None:
    a = v.get("assumptions") or {}
    if v.get("unavailable"):
        store.add(
            ev.Evidence(
                "V.unavailable", "valuation", f"valuation not computed: {v['unavailable']}", "Niveshak valuation"
            )
        )
        return
    store.add(
        ev.Evidence(
            "V.cost_of_equity",
            "valuation",
            f"cost of equity {a['cost_of_equity_pct']}% = risk-free {a['risk_free_pct']}% (India 10y G-sec, "
            f"{a['risk_free_as_of']}) + beta {a['beta_3y_weekly_vs_nifty500']} x ERP {a['equity_risk_premium_pct']}%",
            "Niveshak valuation",
        )
    )
    if v.get("reverse_dcf_implied_growth_pct") is not None:
        store.add(
            ev.Evidence(
                "V.reverse_dcf",
                "valuation",
                f"reverse DCF: price Rs {price} implies "
                f"{v['reverse_dcf_implied_growth_pct']}% a year EPS growth for {a['years']} years (fading to "
                f"{a['terminal_growth_pct']}% terminal), at cost of equity {a['cost_of_equity_pct']}% and ROE "
                f"{a['roe_used_pct']}%; historical growth {v.get('historical_growth_pct')}% -> market expectation "
                f"{v.get('market_expectation')}",
                "Niveshak valuation",
            )
        )
    elif v.get("reverse_dcf_note"):
        store.add(ev.Evidence("V.reverse_dcf", "valuation", f"reverse DCF: {v['reverse_dcf_note']}", "Niveshak valuation"))
    if v.get("base_fair_value"):
        store.add(
            ev.Evidence(
                "V.base_dcf",
                "valuation",
                f"historical-growth DCF: fair value Rs {v['base_fair_value']} ({v['base_upside_pct']}% vs price Rs {price}) "
                f"assuming {a['base_growth_pct']}% growth ({a['base_growth_source']})",
                "Niveshak valuation",
            )
        )
    if v.get("sensitivity"):
        store.add(
            ev.Evidence(
                "V.sensitivity",
                "valuation",
                "DCF sensitivity (Rs/share): " + "; ".join(f"{k}: {val}" for k, val in v["sensitivity"].items()),
                "Niveshak valuation",
            )
        )
    mc = v.get("monte_carlo") or {}
    if mc:
        store.add(
            ev.Evidence(
                "V.monte_carlo",
                "valuation",
                f"Monte Carlo ({mc['runs']} runs, seed {mc['seed']}): fair value P10 Rs {mc['p10']}, P50 Rs {mc['p50']}, "
                f"P90 Rs {mc['p90']}; probability fair value exceeds price {mc['prob_above_price_pct']}%",
                "Niveshak valuation",
            )
        )


def _peer_evidence(store: ev.EvidenceStore, pc: dict) -> None:
    if pc.get("unavailable"):
        return
    store.add(
        ev.Evidence("P.group", "peer", f"peer group '{pc['group']}': {', '.join(pc['peers'])}", "Screener peer table")
    )
    for col, m in (pc.get("metrics") or {}).items():
        key = "".join(ch for ch in col if ch.isalnum())
        per = f" ({m['own_period']})" if m.get("own_period") else ""
        store.add(
            ev.Evidence(
                f"P.{key}",
                "peer",
                f"{col}: company {m['own']}{per} vs peer median {m['peer_median']} ({m['n_peers']} peers)",
                "Screener peer table",
            )
        )


def build_context(
    inst: Instrument,
    data: dict,
    facts: dict[str, Facts],
    ds,
    settings: dict,
    with_documents: bool = True,
    use_shared_state: bool = True,
    latest_facts: bool | None = None,
    explorer_lessons: bool | None = None,
) -> dict:
    """Returns {store, brief, valuation, peers, changes, warnings, prev, timeline}."""
    lf = bool(settings.get("research", {}).get("latest_facts", False)) if latest_facts is None else bool(latest_facts)
    exp_less = (
        bool(settings.get("research", {}).get("explorer_lessons", False))
        if explorer_lessons is None
        else bool(explorer_lessons)
    )
    warnings: list[str] = []
    val = lambda k: data[k].data if k in data and data[k].ok else None  # noqa: E731
    store = ev.EvidenceStore()
    ev.add_facts(store, facts, {k: e.provenance() for k, e in data.items()})
    ev.add_tables(store, val("fundamentals"))

    anns_raw = val("announcements")
    news_raw = val("news")
    if lf:
        from niveshak.agents.llm import sanitize_untrusted_text

        anns_in = [
            a.model_copy(update={"title": sanitize_untrusted_text(a.title)}) for a in (anns_raw or [])
        ]
        news_in = [
            n.model_copy(update={"title": sanitize_untrusted_text(n.title)}) for n in (news_raw or [])
        ]
        ev.add_announcements(store, anns_in)
        ev.add_news(store, news_in)
    else:
        ev.add_announcements(store, anns_raw)
        ev.add_news(store, news_raw)

    timeline_matters = []
    if lf:
        from niveshak.research.timeline import add_timeline_to_store

        timeline_matters = add_timeline_to_store(store)

    v = run_valuation(
        facts["fundamental"].metrics,
        facts["technical"].metrics,
        val("prices"),
        val("benchmark"),
        settings.get("valuation", {}),
    )
    _val_evidence(store, v, facts["technical"].metrics.get("price"))

    peers, n_transcript = {}, 0
    if with_documents:
        ri = ds.research_inputs(inst.symbol)
        if ri.ok:
            peers = peer_comparison(ri.data.get("peers"), inst.name, inst.symbol)
            _peer_evidence(store, peers)
            for c in (ri.data.get("documents") or {}).get("concalls", [])[
                : settings.get("research", {}).get("transcripts", 2)
            ]:
                t = ds.transcript_text(c["transcript"])
                if t.ok:
                    n_transcript += ev.add_transcript(store, c["period"], t.data, c["transcript"])
                else:
                    warnings.append(f"transcript {c['period']} unavailable: {'; '.join(t.warnings)[:120]}")
        else:
            warnings.append("Screener documents/peers unavailable")
        # Auto-index the latest financial-results / Reg-33 clarification filing PDF (max 1) so detailed cash-flow
        # statements (receivables/payables/leases) are always available to Research and Debate from step 0.
        # Only match "outcome of board meeting" when it explicitly concerns financial results, so unrelated
        # product/fundraise board-outcome PDFs do not hijack the financial-results slot.
        for eid in store.ids("filing"):
            fe = store.get(eid)
            title_l = (fe.text or "").lower()
            is_results_filing = (
                "reply to clarification" in title_l
                or "financial result" in title_l
                or ("outcome of board meeting" in title_l and any(w in title_l for w in ("result", "financial")))
            )
            if fe.url and fe.url.startswith(("http://", "https://")) and is_results_filing:
                pdf_env = ds.transcript_text(fe.url)
                if pdf_env.ok:
                    ev.add_document(store, eid, pdf_env.data, f"filing attachment: {fe.text[:60]}", fe.as_of, fe.url)
                    break

    prev = None
    changes: list[str] = []
    past_lessons: list[dict] = []
    if use_shared_state:
        mem = CompanyMemory(ds.store)
        prev = mem.last(inst.symbol, date.today())
        anns = val("announcements") or []
        new_filings = [a.title for a in anns if prev and a.published and a.published.date().isoformat() > prev["as_of"]]
        cur = snapshot(
            "pending", facts, None, [], anns[0].published.date().isoformat() if anns and anns[0].published else None
        )
        changes = [c for c in what_changed(prev, cur, new_filings) if "rating changed" not in c]
        try:
            from niveshak.ledger import Ledger

            changes += closed_outcomes(Ledger(ds.store).rows("closed"), inst.symbol)
        except Exception:  # noqa: BLE001 - ledger reflection is optional enrichment
            pass
        for i, c in enumerate(changes, 1):
            store.add(ev.Evidence(f"M.{i}", "change", c, "company memory"))

        # Loop 1 PIT episodic lessons: strictly resolved_at < today
        lcfg = settings.get("learning", {})
        if lcfg.get("enabled", True):
            try:
                from niveshak.analytics.risk import evaluate_gates
                from niveshak.learning.reflector import LessonStore

                gates_now = evaluate_gates(
                    facts["fundamental"], facts["technical"], facts["macro_news"], settings.get("gates", {})
                )
                failed_flags = [g.name for g in gates_now if not g.passed]
                regime_txt = facts["macro_news"].metrics.get("market_regime")
                past_lessons = LessonStore(ds.store).retrieve(
                    inst.symbol, inst.industry, regime_txt, failed_flags, date.today(),
                    limit=int(lcfg.get("max_lessons_injected", 5)),
                )
                for ls in past_lessons:
                    store.add(ev.Evidence(
                        f"L.{ls['id']}",
                        "lesson",
                        f"[{ls['error_class']}] {ls['lesson_text']} Check: {ls['check_next_time']}",
                        f"closed {ls['symbol']} {ls['rating']} post-mortem",
                        str(ls["resolved_at"]),
                    ))
            except Exception:  # noqa: BLE001 - lessons are an enrichment
                pass
    elif exp_less and ds is not None and getattr(ds, "store", None) is not None:
        # Explorer isolated lessons (strictly PIT from Explorer's own DB; never touches Track 1 Ledger/CompanyMemory).
        try:
            from niveshak.learning.reflector import LessonStore

            regime_txt = facts["macro_news"].metrics.get("market_regime")
            max_l = int(settings.get("learning", {}).get("max_lessons_injected", 5))
            past_lessons = LessonStore(ds.store).retrieve(
                inst.symbol, inst.industry, regime_txt, [], date.today(), limit=max_l,
            )
            for ls in past_lessons:
                store.add(ev.Evidence(
                    f"L.{ls['id']}",
                    "lesson",
                    f"[{ls['error_class']}] {ls['lesson_text']} Check: {ls['check_next_time']}",
                    f"explorer closed {ls['symbol']} post-mortem",
                    str(ls["resolved_at"]),
                ))
        except Exception:  # noqa: BLE001 - lessons are an enrichment
            pass

    lines = [f"COMPANY {inst.symbol} ({inst.name}), industry {inst.industry}"]
    for dim, keys in KEY_FACTS.items():
        f = facts[dim]
        shown = [
            f"{k}={f.metrics[k]}" + (f" ({ev.GLOSSARY[k]})" if k in ev.GLOSSARY else "") + f" [F.{dim}.{k}]"
            for k in keys
            if f.metrics.get(k) is not None
        ]
        lines.append(f"{dim.upper()} score {f.score}: " + "; ".join(shown))
        if f.red_flags:
            lines.append("  red flags: " + " | ".join(f"{r} [F.{dim}.red_flag_{i}]" for i, r in enumerate(f.red_flags)))
        if f.data_gaps:
            lines.append(f"  data gaps: {'; '.join(f.data_gaps)}")
    lines.append("VALUATION: " + " | ".join(store.get(i).render(260) for i in store.ids("valuation")))
    if store.ids("peer"):
        lines.append("PEERS: " + " | ".join(store.get(i).render(140) for i in store.ids("peer")[:8]))
    if changes:
        lines.append("SINCE LAST MEMO: " + " | ".join(store.get(i).render(160) for i in store.ids("change")))
    if store.ids("lesson"):
        lines.append("PAST LESSONS (verified closed outcomes): "
                     + " | ".join(store.get(i).render(220) for i in store.ids("lesson")))
    counts = {k: len(store.ids(k)) for k in ("table", "filing", "document", "news", "transcript", "lesson")}
    lines.append(f"EVIDENCE AVAILABLE: {counts} (use search/list/read)")
    if store.ids("document"):
        lines.append("PRE-INDEXED FILING PDF PASSAGES: "
                     + " | ".join(store.get(i).render(240) for i in store.ids("document")[:3]))
    lines.append("LATEST FILINGS: " + " | ".join(store.get(i).render(120) for i in store.ids("filing")[:8]))
    if lf and store.ids("timeline"):
        lines.append(
            "EVENT TIMELINE (authoritative latest status — cite newest item): "
            + " | ".join(store.get(i).render(240) for i in store.ids("timeline")[:8])
        )
    if not n_transcript and with_documents:
        warnings.append("no concall transcript ingested")
    return {
        "store": store,
        "brief": "\n".join(lines),
        "valuation": v,
        "peers": peers,
        "changes": changes,
        "lessons": past_lessons,
        "timeline": [m.model_dump() for m in timeline_matters],
        "warnings": warnings,
        "prev": prev,
    }
