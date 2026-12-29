# Niveshak — Multi-Agent Advisor for Indian Equities (NSE/BSE)

> Open-ended positional equity trading for now (horizon belongs to each strategy, not a fixed platform window). **No intraday, no F&O.**
> Output is research, not SEBI-registered investment advice. Every report carries that disclaimer.

---

## 1. Phase 1 findings (research, 22 Dec 2026)

### 1.1 Live endpoint probe (run from this machine)

| Source | Endpoint / library | Result | Use |
|---|---|---|---|
| yfinance 1.9 | `RELIANCE.NS` weekly 2y, `^CRSLDX` (Nifty 500), `.info` | ✅ works | Primary adjusted OHLCV, benchmark, sector indices |
| yfinance | `HDFCBANK.NS.quarterly_income_stmt` | ⚠️ only 2 quarters, last = Jun-2025 (stale) | Fundamentals **fallback only** |
| NSE archives | `nsearchives.nseindia.com/.../BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip` (UDiFF) | ✅ 200 | EOD price cross-check + local price store fallback |
| NSE archives | `EQUITY_L.csv` | ✅ | Symbol master (symbol, name, ISIN) |
| niftyindices.com | `ind_nifty500list.csv` | ✅ | Universe + industry for sector queries |
| NSE API | `quote-equity`, homepage | ❌ 403 (anti-bot) | Not used |
| NSE API | `corporate-share-holdings-master` | ✅ JSON | Promoter / FII / DII / public holding |
| NSE API | `corporate-pledgedata` | ✅ JSON | Promoter pledge |
| NSE API | `corporates-financial-results` | ✅ JSON | Latest result date / freshness check |
| NSE API | `corporate-announcements` | ✅ JSON | Corporate events (primary news) |
| BSE API | `getScripHeaderData` | ✅ JSON | Price fallback |
| Screener.in | `/company/<SYM>/consolidated/` | ✅ 200, all sections (quarters, P&L, BS, CF, ratios, shareholding) | Primary fundamentals |
| Bing News RSS | `bing.com/news/search?format=rss` | ✅ | News fallback |
| Google News RSS | `news.google.com/rss/search` | ❌ 503 from this IP | Last-resort fallback |
| ET Markets RSS | `economictimes.indiatimes.com/...cms` | ✅ (personal use only per ToS) | Sector/macro news |
| GDELT DOC 2.0 | `api.gdeltproject.org` | ⚠️ empty/non-JSON (throttled) | Optional fallback |
| MoSPI eSankhyiki API | `api.mospi.gov.in` | ✅ reachable, keyless | CPI / IIP / GDP |
| RBI DBIE | `data.rbi.org.in` | ✅ reachable (no stable JSON API) | Repo rate via news + config fallback |

### 1.2 Library landscape

| Library | Status | Verdict |
|---|---|---|
| yfinance | Active; 429s / empty frames under load | Primary prices; never trust its India fundamentals alone |
| nselib (Apache-2.0) | Active | Reference for UDiFF bhavcopy + XBRL patterns; many calls hit blocked `www.nseindia.com` |
| nsepython (GPL-3.0) | Active; equity-history 404 reported in 2026 | Avoid (licence + breakage) |
| jugaad-data | Active; licence “YOLO” | Avoid (licence unclear) |
| nsepy | Stale since 2020 | Avoid |
| bsedata | Low maintenance | Not needed; call BSE JSON directly |
| Zerodha Kite / Upstox MCP | Require broker OAuth; order-capable | Out of scope (research-only system, no broker dependency) |
| MoSPI MCP (official) | Active, keyless | Possible future macro integration |

### 1.3 Top 3 existing solutions & their limitations

| # | Project | What it does | Limitations | How Niveshak fixes it |
|---|---|---|---|---|
| 1 | [TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents) (127k★) | Coordinator + equity / macro / quant / risk specialists; bull/bear debate (original Python/LangGraph design) | Now a **TypeScript CLI**; filings, statements and news need a **paid Tauric key**; for India only Yahoo quotes + daily history; US-centric (no promoter pledge, no Indian tax); LLM does the arithmetic | Python + LangGraph; free India-native sources (Screener, NSE filings, bhavcopy); deterministic metrics; Indian tax/STT engine |
| 2 | [pradeepsiddappa/indian-trading-agent](https://github.com/pradeepsiddappa/indian-trading-agent) | Python/LangGraph fork of TradingAgents for NSE/BSE | Uses Yahoo for prices, fundamentals **and** news; NSE FII/DII, bulk-deal and delivery tools are **stubs**; no caching/fallback; short-term trading bias | Multi-source fallback chain with circuit breakers + SQLite cache; real NSE shareholding/pledge; positional framing |
| 3 | [ashutoshsinghpr7/ai-hedge-fund-india](https://github.com/ashutoshsinghpr7/ai-hedge-fund-india) (fork of virattt/ai-hedge-fund) | India-specific persona agents | Yahoo-only; FII/DII “flows” inferred from price/volume; RBI agent has no policy feed; no tax handling; no memo with stop/target | Actual holdings data from filings, macro from MoSPI + market proxies + policy news; structured memo with thesis / target zone / invalidation / horizon / tax |

**Common gaps we close:** scrapers break silently, missing values become zeros, no provenance, LLMs hallucinate numbers, no Indian tax awareness, and no position sizing.

---

## 2. Design principles

1. **Numbers in Python, judgement in the LLM.** Indicators, ratios, scores, gates, sizing and tax are computed deterministically and unit-tested. LLM agents *interpret* a pre-computed fact sheet, must cite its fields, and cannot invent figures.
2. **Every datum has provenance.** All data is wrapped in a `DataEnvelope` (source, fetched_at, as_of, stale flag, warnings). Missing data is `None` plus a warning, **never `0`**.
3. **Degrade, don't crash.** Ordered provider chains, per-provider circuit breakers, cache-first reads and stale-on-error. If an entire dimension is unavailable, the agent reports a data gap and the Risk Manager lowers confidence.
4. **Built for positional investing.** Use weekly and monthly bars, 50/200-DMA, relative strength against the Nifty 500, and ATR-based stops. Never produce intraday signals.
5. **Pluggable LLM.** LiteLLM is the single gateway. The default is `github_copilot/*` (one-time device-flow login). OpenAI, Anthropic, Gemini and Ollama are config changes only. `--no-llm` produces a deterministic-only report.

---

## 3. System overview

```
             ┌──────────────── CLI (Typer + Rich) ───────────────┐
             │   analyze / sector / data / doctor / serve / login │
             └──────────────┬─────────────────────▲──────────────┘
  Web (FastAPI+HTMX) ───────┤                     │ memo (MD / JSON / HTML)
                            ▼                     │
                 ┌────────── LangGraph pipeline ──┴───────────────┐
                 │ resolve → gather_data → compute_features        │
                 │        ┌──────────┼───────────┐  (parallel)     │
                 │   Fundamental  Technical  Macro&News  agents    │
                 │        └──────────┼───────────┘                 │
                 │        Risk & Portfolio Manager → render         │
                 └────────────────────┬───────────────────────────┘
                                      ▼
         ┌──────────────── Data layer (router + cache) ────────────────┐
         │ PriceRouter  FundamentalsRouter  HoldingsRouter  NewsRouter   │
         │ MacroRouter  SymbolMaster   ── circuit breakers, TTL cache ── │
         └───┬────────┬──────────┬──────────┬──────────┬─────────┬───────┘
          yfinance  NSE arch.  NSE JSON   Screener   BSE JSON  RSS/MoSPI
                                      ▼
                        SQLite (default) / PostgreSQL via SQLAlchemy
```

---

## 4. Data layer

### 4.1 Provider chains (primary → fallbacks)

| Dataset | Chain | Cache TTL | Validation |
|---|---|---|---|
| Daily/weekly OHLCV (adjusted) | yfinance `.NS` → yfinance `.BO` → stale cache | until next 18:30 IST close | last close vs NSE bhavcopy within ±1%, else warning |
| Benchmarks & sector indices | yfinance (`^CRSLDX` Nifty 500, `^NSEI`, `^CNXIT`, `^NSEBANK`, …) | daily | — |
| Fundamentals (10y annual, ~12 quarters, ratios) | Screener consolidated → Screener standalone → yfinance financials | 7 days, refreshed early when NSE `financial-results` shows a newer filing | require ≥ 8 quarters and ≥ 5 years, else `partial` |
| Shareholding (promoter/FII/DII/public, quarterly trend) | NSE `corporate-share-holdings-master` → Screener shareholding table | 30 days | percentages sum to about 100 |
| Promoter pledge | NSE `corporate-pledgedata` → Screener “pledged %” | 30 days | — |
| Corporate events | NSE `corporate-announcements` | 6 h | — |
| News | Bing News RSS → ET Markets RSS → Google News RSS → GDELT | 6 h | dedupe by normalised title + URL |
| Macro | MoSPI API (CPI, IIP, GDP) + market proxies (USDINR, Brent, Nifty sector RS) + `config/macro.yaml` (repo rate, last MPC date) | 1 day | stale > 45 days → warning |
| Symbol master / universe | NSE `EQUITY_L.csv` + niftyindices `ind_nifty500list.csv` (industry) | 7 days | — |

### 4.2 Reliability mechanics
- **HTTP client** (`requests.Session`) provides browser headers and a per-host token-bucket throttle (Screener 1 request every 3 s, NSE 2 requests/s). Retries use `tenacity` exponential back-off on 429/5xx, and a separate cookie warm-up handles NSE.
- **Circuit breaker per provider.** After 3 consecutive failures, the provider is skipped for 15 minutes, and its state is persisted so `doctor` can show it.
- **Cache-first with stale-on-error.** Reads come from the SQLite `http_cache` and normalised tables. If every provider fails, the system returns the last good value with `stale=True` and the agents are told.
- **Parsers are isolated from fetchers.** Screener and NSE parsers are pure functions tested against saved HTML/JSON fixtures, so a layout change produces a clear parse error rather than corrupt data.
- **Storage.** SQLAlchemy Core runs on SQLite by default (`data/niveshak.db`), and setting `DATABASE_URL` switches it to PostgreSQL. Tables are `http_cache`, `prices`, `fundamentals`, `shareholding`, `news`, `provider_health`, `runs` and `reports`.

---

## 5. Agent team & workflow (LangGraph)

### 5.1 Shared state
`AnalysisState` carries the following fields:
- `symbol`, `as_of`, `portfolio_ctx`
- data envelopes
- `FundamentalFacts`, `TechnicalFacts`, `MacroFacts` (deterministic)
- one `AnalystReport` per agent
- `InvestmentMemo`
- `warnings[]`

LangGraph's SQLite checkpointer makes runs resumable.

### 5.2 Nodes

| Node | Deterministic inputs (Python) | LLM role | Output |
|---|---|---|---|
| **resolve** | Symbol master → NSE symbol, ISIN, BSE code, industry, Nifty 500 membership | — | `Instrument` |
| **gather_data** | Parallel fetches through the routers | — | envelopes |
| **compute_features** | Indicator, ratio and score engines (below) | — | `*Facts` |
| **Fundamental Analyst** | Revenue/PAT/EPS CAGR (3y/5y), quarterly YoY trend, ROE/ROCE (5y avg + latest), D/E, interest cover, OCF/PAT and FCF, P/E and P/B vs the stock's 5y median and sector median, PEG, promoter holding trend (4–8 quarters), pledge %. Bank/NBFC profile: ROA, NIM proxy, GNPA/NNPA when available, CASA not assumed | Interpret quality, growth durability and valuation comfort; flag accounting or governance red flags in announcements | `AnalystReport{score 0–100, stance, key_points, red_flags, data_gaps, citations}` |
| **Technical & Trend** | Weekly and monthly bars; 50/200-DMA (daily) and 10/40-week MA; slope of the 200-DMA; RSI(14) weekly and monthly; Mansfield RS vs Nifty 500 (52-week); distance from 52-week high; base/breakout detection (weekly range contraction + volume); weekly ATR(14); swing lows; average daily traded value (liquidity) | Describe trend stage (Stage 1–4), entry quality, and whether to buy now or wait for a pullback or breakout | `AnalystReport` + `entry_zone`, `technical_stop`, `resistance_levels` |
| **Macro & News Sentiment** | Sector index RS vs Nifty 500 (3/6/12 months); macro snapshot (CPI, IIP, repo rate, USDINR, Brent); last 90 days of announcements (results, orders, M&A, pledge creation/release, auditor/KMP resignations, SEBI actions); news headlines | Classify each item (impact −2…+2, materiality, horizon); summarise sector tailwinds/headwinds and policy sensitivity (rates, PLI, capex, regulation) | `AnalystReport` + `events[]` |
| **Risk & Portfolio Manager** | Composite score, hard gates, position sizing, target zone, invalidation, horizon and tax engine (below) | Synthesise the three reports, resolve conflicts explicitly, and write the thesis, bull/bear case and monitoring triggers. **Cannot override hard gates** | `InvestmentMemo` |
| **render** | Jinja2 → Markdown, HTML and JSON | — | files in `reports/YYYY-MM-DD/` |

The three analysts run **in parallel** (LangGraph fan-out/fan-in). Each LLM call uses Pydantic-validated JSON output with one repair retry. If the LLM call fails, the node falls back to a deterministic, template-written report and records a warning.

### 5.3 Decision logic (deterministic, configurable in `config/settings.yaml`)

> **v1.1:** the default rating rule is now **momentum_v2** (`ratings.mode`), adopted after the Nifty 200 point-in-time backtest showed the composite-score rules below have no edge (`benchmarks/BENCHMARK.md`, Benchmark D).
> - **BUY:** 12-1 momentum in the top 20% of the Nifty 200, Mansfield RS above 0, no governance veto (pledge above 20%, or an adverse regulatory or auditor event); buy now, with no pullback wait.
> - **AVOID:** a governance veto.
> - **WATCHLIST:** everything else.
>
> Financial, forensic and trend gates are **risk flags** that halve the position. Liquidity caps the rating at WATCHLIST. The composite score below is still computed and shown as context. The legacy rules remain available as `ratings.mode: legacy`.
- **Composite score.** Fundamentals 40%, technical 35%, and macro/news 25%. LLM qualitative adjustments are bounded at ±5 points and must cite a reason.
- **Ratings.**
  - `BUY` (≥ 70, all gates pass, trend Stage 2)
  - `ACCUMULATE ON DIPS` (≥ 60)
  - `WATCHLIST` (45–60, or a good business in a poor trend)
  - `AVOID` (< 45 or any hard gate failed)
- **Hard gates (veto BUY):**
  - promoter pledge > 20%
  - negative cumulative 3-year OCF
  - D/E > 1.5 (non-financials only)
  - interest cover < 2
  - fresh adverse regulatory/auditor event
  - price below a falling 200-DMA, which caps the rating at `WATCHLIST`
  - average daily traded value < ₹2 Cr, which caps the rating at `WATCHLIST`
- **Invalidation / stop.** The stop is the tighter of (a) a weekly close below the 200-DMA and (b) the last weekly swing low − 1×weekly ATR. It is capped at a 15–25% drawdown depending on volatility.
- **Target zone.** The lower bound is the nearer of technical resistance and fair value at the 5-year median P/E × forward EPS. Forward EPS is TTM EPS × (1 + 3-year EPS CAGR, capped at 25%). The upper bound is the optimistic value, using the 75th-percentile P/E. Reward:risk must be ≥ 2, otherwise the rating is downgraded.
- **Horizon.** Strategy-defined (in legacy memo rules, estimated from distance to target, historical EPS growth rate, and trend stage; in the Trading Kernel, open-ended until momentum/stop/governance invalidation).
- **Position sizing.** Risk per position is 1% of capital (configurable). Quantity = (capital × risk%) / (entry − stop). The position is capped at 10% of capital and sector exposure at 25%, both including existing holdings from `portfolio.yaml`.
- **Tax engine (Indian listed equity, STT paid).**
  - STCG 20% for holdings of ≤ 12 months.
  - LTCG 12.5% for holdings of > 12 months, on gains above ₹1.25 lakh per financial year. The remaining exemption comes from realised gains in `portfolio.yaml`.
  - 4% cess.
  - STT 0.1% on both buy and sell, plus approximate exchange, stamp duty and GST costs.
  - The memo shows net-of-tax outcomes for exiting at the target before and after 12 months. For existing holdings close to 12 months, it flags *“wait N days for LTCG”*. Rates are configurable, and the sections are referenced as Income-tax Act 2025 s.196/198 (formerly 111A/112A).

### 5.4 Investment memo (Pydantic `InvestmentMemo`)
The memo contains:
- `symbol`, `as_of`, `price`
- `rating`, `composite_score`, `confidence` (lowered by data gaps or stale data)
- `thesis` (3–5 bullets) and `bull_case` / `bear_case`
- `entry_zone`, `target_zone{low, high}`, `invalidation{price, rule}`, `reward_risk`
- `horizon_months`
- `position{qty, amount, pct_capital, risk_amount}`
- `tax{stcg_scenario, ltcg_scenario, holding_advice}`
- `monitoring_triggers[]`
- `agent_reports{fundamental, technical, macro_news}`
- `data_provenance[]`, `warnings[]`, `disclaimer`

---

## 6. Interfaces

**CLI** (`niveshak …`, Typer + Rich):
- `analyze RELIANCE TCS [--capital 1000000] [--portfolio portfolio.yaml] [--no-llm] [--open]` runs the full pipeline and prints a Rich summary. It saves MD, JSON and HTML reports.
- `sector "Information Technology" --top 3` ranks Nifty 500 constituents in that industry by deterministic score (no LLM), then runs the full pipeline on the top N.
- `data RELIANCE` dumps the fetched facts with their sources, staleness and warnings.
- `doctor` checks provider health and circuit-breaker state.
- `login` runs the one-time GitHub Copilot device-flow authentication through LiteLLM.
- `serve [--port 8000]` starts the local dashboard.

**Web dashboard** (FastAPI + Jinja2 + HTMX, local only, bound to 127.0.0.1):
- a home form for ticker(s) or sector
- run progress per node, polled via HTMX
- the report view with score breakdown, gates, levels and tax table
- report history
- provider-health page

---

## 7. Tech stack

| Concern | Choice |
|---|---|
| Runtime | Python 3.12, `uv` for env/lock |
| Orchestration | `langgraph` (StateGraph, parallel branches, SQLite checkpointer) |
| LLM gateway | `litellm` (default `github_copilot/<model>`, quick model for analysts and deep model for the Risk Manager) |
| Schemas | `pydantic` v2 |
| Data | `pandas`, `numpy`, `yfinance`, `requests`, `tenacity`, `beautifulsoup4` + `lxml`, `feedparser` |
| Indicators | Hand-written in pandas (SMA, RSI, ATR, Mansfield RS); no TA-lib dependency |
| Storage | `sqlalchemy` Core (SQLite default, PostgreSQL via `DATABASE_URL`) |
| CLI / UI | `typer`, `rich`, `fastapi`, `uvicorn`, `jinja2`, vendored `htmx.min.js` |
| Tests / quality | `pytest` (markers `live`, `llm`), `ruff` |

## 8. Project layout

```
finance/
├── ARCHITECTURE.md  README.md  pyproject.toml  .env.example
├── config/settings.yaml  config/macro.yaml  portfolio.example.yaml
├── src/niveshak/
│   ├── config.py  cli.py
│   ├── models/        # envelopes, facts, reports, memo (pydantic)
│   ├── data/          # http.py, cache.py, router.py, symbols.py
│   │   └── providers/ # yahoo.py, nse.py, bse.py, screener.py, news.py, macro.py
│   ├── analytics/     # technicals.py, fundamentals.py, macro.py, scoring.py, risk.py, tax.py
│   ├── agents/        # llm.py, prompts/*.md, fundamental.py, technical.py, macro_news.py, risk_manager.py, graph.py
│   ├── reports/       # render.py, templates/*.j2
│   └── web/           # app.py, templates/, static/
├── tests/unit/  tests/live/  tests/fixtures/
├── data/      (git-ignored: SQLite DB, raw cache)
└── reports/   (git-ignored: generated memos)
```

## 9. Testing & verification
- **Unit tests (offline, run by default):**
  - indicators on synthetic series
  - scoring, gates, sizing and tax computations with worked examples (STCG/LTCG boundary at 365 days, ₹1.25 lakh exemption)
  - router fallback, circuit breaker and stale-on-error using fake providers
  - Screener and NSE parsers against saved fixtures
- **Live tests (`pytest -m live`)** for RELIANCE, TCS and HDFCBANK:
  - at least 200 daily bars, with the last bar no more than 5 trading days old
  - at least 8 quarters of fundamentals, with ROE present
  - promoter % between 0 and 100
  - announcements non-empty
  - last close cross-checked against bhavcopy
- **End-to-end:** `niveshak analyze TCS HDFCBANK` with a real LLM. Check the memo schema and that every number cited in the narrative exists in the fact sheet. Then view the HTML in the browser through `niveshak serve`.

## 10. Risks & mitigations
| Risk | Mitigation |
|---|---|
| Screener layout change / throttling / ToS | Personal use, throttled, cached for 7 days; fixture-tested parser; yfinance fallback; opt-out via config |
| NSE anti-bot tightening | Only archive files plus JSON endpoints verified to work; cookie warm-up; BSE fallback; circuit breaker |
| Yahoo 429 / gaps | Cache, back-off, `.BO` fallback, bhavcopy store |
| LLM hallucinating numbers | Facts-only prompts; post-check that cited numbers exist in the facts; deterministic rating |
| Copilot API availability / terms | LiteLLM provider swap via config; `--no-llm` mode |
| Not licensed advice | Prominent disclaimer; zero real-money broker code or stubs exist (optional `niveshak kernel` places virtual paper orders only on `https://api.megabull.in`) |

## 11. Out of scope (v1) → future work
- Backtesting harness
- XBRL parsing of exchange filings
- FII/DII flow data
- A bull/bear debate round (TradingAgents-style)
- MoSPI MCP integration
- Portfolio rebalancing across many holdings
- Alerts and scheduling

## 12. Implementation notes (v1 as built)
- **Bhavcopy.** The NSE UDiFF bhavcopy is used to cross-check the latest Yahoo close; a gap of more than 1% produces a warning. It is not kept as a long local price history, because unadjusted bhavcopies would need corporate-action adjustment. BSE coverage comes from yfinance `.BO`, so there is no separate BSE module.
- **Valuation history.** The 5-year P/E series, median P/E and TTM EPS history come from Screener's chart API (`/api/company/<id>/chart/`). This history drives the P/E percentile and fair-value band.
- **Fair value.** It assumes only a *partial* re-rating: when the stock trades below its 5-year median P/E, the low end uses the midpoint between the current and median P/E. The first target is the nearer of fair value and the 52-week high. A 52-week high less than 10% away counts as a breakout level, not a target.
- **Trend stages** use price against the 50/200-DMA and the 200-DMA slope:
  - Stage 2: above a rising 200-DMA, including pullbacks.
  - Stage 4: below a falling 200-DMA.
  - Stage 1→2 (early recovery): above both MAs while the 200-DMA is still flat or falling.
  - Stage 1 (base): at or above a flat or falling 200-DMA but not in recovery.
  - Stage 3: below a still-rising 200-DMA.
- **Macro.** RBI policy (repo rate, change, stance, MPC date) is parsed from the latest Governor's Statement on rbi.org.in, with `config/macro.yaml` as a fallback. The memo warns when the last MPC is more than 70 days old. CPI (base 2024) and IIP (base 2022-23) come from the MoSPI API.
- **LLM.** The default models are `github_copilot/gpt-6-luna` for the analysts and `github_copilot/gpt-6-sol` for the Risk Manager. The pipeline checks for a stored Copilot token before starting and never triggers an interactive login mid-run.
- **Number guard.** After each LLM call, the system flags any number in the narrative that does not appear in the fact sheet or decision payload, using a 0.6% rounding tolerance. These are recorded as memo warnings.
- **Checkpointing.** LangGraph state is checkpointed to `data/checkpoints.db` with pickle fallback, because the state carries DataFrames.

## 13. Autonomy hardening (v1.1)
These changes came from the TradingAgents head-to-head and the backtests (see `benchmarks/BENCHMARK.md`).

| Component | What it does |
|---|---|
| `analytics/forensic.py` | Latest-year OCF/PAT, net-debt trend (borrowings minus cash, using Screener's `schedules` API split), cash-conversion-cycle drift, other income as a share of PBT, contingent liabilities vs net worth. Two or more severe flags fail the **Cash & balance-sheet quality** gate and cap the rating at WATCHLIST. This was the blind spot TradingAgents exposed on LODHA |
| `agents/claims.py` + `verified_completion` | Checks directional claims (price vs 50/200-DMA, 200-DMA slope, trend stage, out/underperformance) against the computed facts. It skips index, sector and conditional statements, and had 0 false positives on the benchmark memos. Unverified numbers or contradictions trigger **one corrective re-prompt**; anything left over becomes a warning and lowers confidence |
| `data/service.py` cross-check | Screener vs Yahoo on price, P/E and ROE (material gaps only). Flags lower confidence |
| `tax.surcharge_rate` | Capital-gains surcharge: 10% above ₹50 lakh total income, 15% above ₹1 crore (capped for listed equity), before 4% cess |
| `ledger.py` + `niveshak scan` / `review` | Paper-trading ledger of every signal, closed using the backtest's exit rules. Live track record per rating, drift check against the backtest, and an **autonomy gate** with thresholds in `settings.autonomy` |
| `risk.decide_v2` | Momentum_v2 rating rule (see 5.3), chosen on 2019–22 and validated on 2023–26: BUY spread vs universe +4.5 pp over 6 months (t = 1.7) on the holdout |
| `config/calibration.json` | Holdout statistics per rating from `benchmarks/backtest_v2.py`, embedded in every memo's "Evidence" section |

## 14. Research layer (v1.2): patterns borrowed from Dexter and FinRobot
Goal: better **open-ended** analysis, meaning finding what the fixed fact sheet does not show, without giving up verifiability. The ratings rule stays deterministic (momentum_v2). The research layer changes the narrative, the confidence level, and the human-review flag. It never changes the rating.

Graph: `fundamental / technical / macro analysts → research → debate → risk_manager → render`. Turn it off with `research.enabled: false`.

| Borrowed from | Pattern | Niveshak implementation |
|---|---|---|
| FinRobot | Every claim cites an evidence ID | `research/evidence.py` `EvidenceStore`. IDs: `F.<dim>.<metric>` facts, `T.<table>.<row>` financial tables, `A.<yyyymmdd>.<n>` NSE filings, `<A-id>.p<n>` pages of a filing PDF, `D.<period>.<n>` concall transcript chunks, `N.<n>` news, `V.*` valuation, `P.*` peers, `M.*` changes since the last run |
| FinRobot | Deterministic valuation operators, so the LLM never does arithmetic | `research/valuation.py`. Blume-adjusted weekly beta vs Nifty 500; CoE = G-sec + β × ERP; two-stage earnings model (FCFE = E·(1 − g/ROE), terminal ROE floored at CoE); **reverse DCF** for the growth the price implies vs 3-year history, labelled by compounded earnings ratio (demanding > 1.35×); sensitivity grid; seeded Monte Carlo. Also a peer table with industry KPIs from Screener, plus medians |
| Dexter | Bounded agentic research loop over tools | `research/agent.py`. JSON actions `search / read / list / finish`, at most 8 steps, then a forced finish. Filing PDFs are fetched only when opened (max 3). The latest 2 concall transcripts (BSE PDFs, read with pypdf) are pre-indexed |
| Dexter + FinRobot narrative audit | Evidence-first verification | `verify_findings`: every cited ID must exist *and have been retrieved in this run*, every number must appear in the cited text, and the directional claim checker must pass. One repair round, then invalid findings are dropped |
| FinRobot narrative audit | LLM entailment check | `audit_findings`: one deep-model call checks findings that cite unstructured text (transcripts, filing PDFs, news). It catches numbers that appear in the passage but belong to another metric or period, and guidance described as actuals. Failures join the repair round. Switch: `research.audit` |
| (own addition) | Metric meanings | `GLOSSARY` in `research/evidence.py` gives the direction of easily inverted metrics, such as P/E percentile (0 = cheapest vs own history). It is added to fact text, the brief and agent payloads. `claims.py` deterministically flags inverted P/E-percentile claims |
| FinRobot | Bull / bear / judge debate | `research/debate.py`. Bull and bear (quick model) must cite evidence IDs, and arguments citing unknown IDs are dropped. The judge (deep model) returns the stronger side, thesis robustness, the **swing factor**, what would change its mind, key disagreements, and `human_review` with a reason |
| Dexter memory | Per-company memory across runs | `research/memory.py` `company_memory` table. `what_changed` reports material moves (price, P/E, ROE, promoter, pledge, rating), new filings, and the previous swing factor |
| Dexter evals | Atomic, contradiction-aware grading | `benchmarks/eval_research.py`. A cross-family judge model grades each narrative claim against the memo's evidence pack, and measures recall of material issues, A (research off) vs B (on). Results are in BENCHMARK.md §E |

How the outputs are used:
- The Risk Manager receives the findings, the judge's verdict, the valuation and the changes. Narrative claims must cite IDs.
- The confidence level drops when the judge asks for human review or rates the thesis as weak.
- The memo gains these sections: human-review banner, what changed, research findings (fact / insight / conflict / risk), bull vs bear + judge, valuation, peers, evidence index.

**Deliberately not borrowed**
- LLM-decided ratings: the backtest showed that only the momentum rule had an edge.
- Dexter's general bash, filesystem and web-browse tools: the attack surface is too large and the results can't be reproduced. Tools here are read-only and scoped to one company's evidence.
- FinRobot's 30+ operators and multi-format report generation: only the operators that answer "what is priced in" were kept.

**Known limits**
- The research layer adds about 14 LLM calls per stock (about 18 in total, similar to TradingAgents), so expect roughly 2 minutes per stock (measured in Benchmark E).
- The valuation inputs (`valuation.risk_free_pct` and its as-of date, `erp_pct`) need periodic updates.
- A reverse DCF on very high-ROE or low-base companies is sensitive to assumptions. Implied growth is compared with history capped at 25%.
- Some exchange PDFs are malformed (pypdf errors). These are skipped, with a provider warning.
- Screener net debt and management's definition can differ, for example LODHA. The agent reports this as a `conflict` rather than resolving it.

## 15. India Market-Microstructure, Portfolio Allocator & Closed-Loop Learning (v1.3 / P2)

| Component | What it does |
|---|---|
| `data/providers/nse.py` + `service.py` | Live NSE `reportASM`/`GSM`/`ESM` surveillance, `sec_list.csv` circuit price bands (`2%`/`5%`/`10%`/`20%`), `sec_bhavdata_full` delivery %, `fiidiiTradeReact` daily FII/DII flows (persisted into `fii_dii_history`), `bulk.csv`/`block.csv` deals (`large_deals_history`), `corporates-corporateActions`, and deterministic SEBI ICDR IPO lock-in cliffs from `EQUITY_L.csv` `DATE OF LISTING` |
| `analytics/risk.py` microstructure gates | `ASM Stage II`/GSM/ESM and tight circuit bands (`<= 5%`) cap `BUY` at `WATCHLIST`; `ASM Stage I` and upcoming IPO lock-in cliffs (`<= 21d`) act as risk flags halving position size |
| `analytics/portfolio.py` + `niveshak allocate` | Capital-constrained multi-stock portfolio allocator: vol-adjusted momentum ranking, 10–15 position cap, book-wide 25% sector cap, bear-regime & high-VIX cash throttle, and LTCG exit hysteresis (`HOLD FOR LTCG` for profitable buffer-zone holdings within 60d of 12m LTCG) |
| `benchmarks/backtest_portfolio.py` | Survivorship-mitigated portfolio backtest using archived 2018–2026 Wayback Nifty 200 constituent lists + Indian FY FIFO STCG/LTCG/STT/slippage simulation benchmarked directly against `MOMENTUM.NS`, `^CNX200`, and `^CRSLDX` |
| `learning/reflector.py` (Loop 1) | Automatic deterministic (+ optional LLM) post-mortems on every closed signal (`lessons` table), retrieved strictly with `resolved_at < as_of` as citable `L.<id>` evidence items |
| `learning/calibration.py` (Loop 2) | Closed-trade attribution by confidence, Debate Judge (`human_review`, `stronger_side`), regime, sector, and risk flag; `error_events` telemetry digest; rolling live drift/rollback alerts in `niveshak review` |
| `learning/challengers.py` (Loop 3) | Zero-extra-LLM shadow challengers (`vol_adj_momentum`, `regime_throttle_v2`, `judge_veto_v2`, `ltcg_hysteresis_v2`, `microstructure_strict`) tracked in `signals` (`rules="shadow:*"`), plus HITL `proposals` (`niveshak learn`, `promote`, `rollback`) and `/learning` dashboard tab |
