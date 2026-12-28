# Niveshak vs TradingAgents: comparison & benchmark

*Run on 22 Dec 2026 on macOS against live NSE, Screener, Yahoo and MoSPI data. TradingAgents is pinned to **v0.7.1**, the last Python/LangGraph release (Oct 2026), so both systems share the same framework. The newer TradingAgents v1.x is a TypeScript CLI whose filings, statements and news need a paid Tauric key; without one it only gets Yahoo prices for NSE stocks.*

## TL;DR

| | TradingAgents v0.7.1 | Niveshak |
|---|---|---|
| Built for | Short-horizon trading, US-first; reflection measures **5-day** outcomes | Indian equities, **3–24 month positional** decisions |
| Who decides | LLM agents debate (bull/bear, three risk personas); a final LLM picks a 5-tier rating | An evidence-tested Python rule decides the rating (v2: momentum percentile + relative strength + governance vetoes; Benchmark D). Python also sets levels, sizing and tax. LLMs interpret and write; their output is checked and self-repaired against the facts |
| Indian data | `.NS` suffix on Yahoo. Fundamentals are SEC EDGAR (US only), then Yahoo; macro is FRED (US, needs key); "global news" queries are Fed/S&P/ECB | Screener statements (12 years) and 5-year P/E history, NSE shareholding, pledge and announcements, NSE bhavcopy cross-check, sector indices, MoSPI CPI/IIP, RBI policy |
| Failure handling | A vendor chain per tool; the LLM sees `NO_DATA_AVAILABLE` text | Cache-first router with circuit breakers and stale-on-error; gaps lower confidence and are listed in the memo |
| Output | Prose plus Rating, Price Target and Time Horizon; the trader *may* give entry, stop and sizing | A typed memo: rating, entry zone, target zone, invalidation, reward:risk, horizon, position size, STCG/LTCG + STT scenarios, gates, provenance |
| Number safety | Prompt instructions ("do not fabricate") | Facts-only prompts plus a post-hoc check that flags any LLM number not in the fact sheet |
| LLM cost per stock (measured, same models) | **18.4 calls, ~126k tokens, ~121 s** | **4 calls, ~12k tokens, ~21 s** without the research layer; about 18 calls and 2 minutes with it (default since v1.2; Benchmark E); 0 calls in `--no-llm` mode |
| Works without an LLM | No | Yes, deterministic memo (same rating and levels) |
| Backtest | Built-in reflection on 5-day holding | Point-in-time engine backtest (below) |

The two systems answer different questions. TradingAgents is a general-purpose *debate* framework that reasons over whatever generic data it can find. Niveshak is a *decision engine* tuned to Indian markets: the rules are explicit and testable, and LLMs only explain them.

---

## Benchmark A: data layer on Indian stocks (no LLM)

The same four NSE stocks went through each system's own data tools. For TradingAgents, its `route_to_vendor` was called for every tool its analysts can use (`benchmarks/ta_data_probe.py`); for Niveshak, the `DataService.gather` call (`benchmarks/nv_data_probe.py`, cold cache).

| Data point | TradingAgents v0.7.1 | Niveshak |
|---|---|---|
| Quarterly income statement (periods / latest) | TCS 7 / Sep-26 · **HDFCBANK 2 / Jun-25 (stale)** · RELIANCE 6 / Sep-26 · LODHA 7 / Sep-26 | 13 / Sep-26 for all four |
| Annual statements | 4–5 years | 12 years |
| Quarterly / annual cash flow | **Missing for HDFCBANK, RELIANCE, LODHA** (`NO_DATA_AVAILABLE`); TCS 7 quarters | 12 years for all four |
| P/E vs own history | Current P/E only | 262-point 5-year weekly P/E series + median |
| Promoter holding trend | ✗ | 27–48 quarters (NSE filings) |
| Promoter pledge | ✗ | ✓ (NSE) |
| FII / DII holding | ✗ | ✓ |
| Bank asset quality (GNPA/NNPA) | ✗ | ✓ (HDFCBANK) |
| Exchange announcements | ✗ (Yahoo news only) | 34–53 NSE filings in 120 days per stock |
| Company news | Yahoo; **LODHA empty** | 9–12 relevance-filtered headlines (Bing → ET → Google → GDELT) |
| India macro (RBI, CPI, IIP) | ✗. FRED needs a key and is US-only; "global news" returned US crypto/fintech items | Repo 6.00% (calibrated tightening), CPI 6.17% (Nov-26), IIP 13.2% (Oct-26) |
| Sector-relative strength | ✗ | Sector index vs Nifty 500, 3/6/12 months |
| Price cross-check against the exchange | ✗ | Yahoo close vs NSE UDiFF bhavcopy (±1%) |
| Insider data | Yahoo insider (US-style; sparse for India) | n/a; uses promoter and pledge filings |
| Time per stock | ~2.7–4.3 s (no cache) | ~5–6 s cold (throttled Screener), **~0.6 s warm** |

Where both systems report the same figure, the sources disagree. Yahoo, via TradingAgents, gives HDFCBANK a P/E of 18.9 and ROE of 11.0%; Screener's filing-based figures are 16.6 and 13.6%. For TCS, Yahoo's P/E is 17.8 against Screener's 16.7. Niveshak records the source and date of every number so you can see which one was used.

---

## Benchmark B: first point-in-time backtest (Nifty 50; superseded by Benchmark D)

> **Superseded.** The +9.2 pp BUY edge below did not survive the larger, out-of-sample test in Benchmark D. It was a small-sample result (26 signals, one regime). It is kept here for the record.

**Setup:**
- **Universe:** current Nifty 50 (49 stocks had enough data).
- **Rebalance dates:** quarter-ends from 31 Dec 2024 to 31 Mar 2026, giving 292 stock-date observations.
- **Point-in-time inputs:** only data public on each date (filing lags of 45/60 days, annual reports after 60 days, shareholding after 21 days, P/E and EPS history truncated). TTM and ROE are recomputed from the truncated statements.
- **Neutral inputs:** pledge, macro and news are only available as current snapshots, so they are left neutral.
- **Outcome:** forward return minus the Nifty 500.
- **Trade simulation:** enter at the close; exit at the first target, a weekly close below the stop, or the end of the horizon.

| Selection rule | Obs | Mean 6m excess | Hit rate | Mean 12m excess |
|---|---|---|---|---|
| Universe (equal-weight Nifty 50) | 292 | +1.9 pp | 52% | +4.0 pp |
| Naive: Stage 2 trend only | 133 | +2.0 pp | 53% | +4.0 pp |
| Naive: top-quintile technical score (momentum) | 60 | −0.4 pp | 43% | +2.9 pp |
| Naive: top-quintile fundamental score | 62 | +2.4 pp | 50% | +7.1 pp |
| Naive: top-quintile composite score (no gates) | 60 | +1.5 pp | 48% | +6.2 pp |
| **Niveshak BUY** (score ≥ 70 + Stage 2 + gates + R:R ≥ 2) | **26** | **+9.2 pp** | **69%** | **+11.2 pp** |
| Niveshak ACCUMULATE ON DIPS | 14 | −2.2 pp | 43% | +17.3 pp (n = 5) |
| Niveshak WATCHLIST | 184 | +0.4 pp | 48% | +2.3 pp |
| Niveshak AVOID | 68 | +4.1 pp | 59% | +3.7 pp |

- **BUY vs the universe:** +7.3 pp over 6 months, 90% bootstrap CI **[+2.9, +12.0] pp**. BUY beat the universe on 4 of the 5 dates that had BUYs.
- **BUY by stock:** there were 14 distinct BUY stocks, and 11 of them (79%) had a positive average excess.
- **Gates add value:** stocks scoring ≥ 70 that the gates kept out of BUY returned only +1.2 pp. The edge comes from *combining* trend, reward:risk and quality gates; no single factor alone produces it.
- **Simulated BUY/ACCUMULATE trades:** 40 trades, 55% win rate, mean +8.6% absolute and **+7.5 pp vs Nifty 500**, average 200 days held. Exits were 16 at target, 17 at stop, 4 at horizon end, and 3 still open.

**Where it does not work (honest negatives):**
- The continuous composite score has **no ranking skill**. Mean rank IC is −0.02, and the top-minus-bottom quintile spread is about 0 pp. Only the BUY rule adds value, not the score as a ranking.
- AVOID beat WATCHLIST, which suggests mean-reversion among beaten-down Nifty 50 large caps over this window. AVOID should not be read as "short". The AVOID rules (Stage 4, low score) were built for capital protection, not to predict underperformance.
- ACCUMULATE ON DIPS was weak over 6 months, although the few 12-month observations were strong.

**Caveats:**
- **Small sample:** 26 BUY signals is small, and repeated stocks make observations overlap.
- **Survivorship bias:** the universe is *today's* Nifty 50.
- **Restated data:** Screener data reflects restated figures.
- **Not tested:** pledge, macro and news components were held neutral, so their contribution is untested here.
- **Short window:** the period covers about two years of one market regime.

### Why TradingAgents is not in this backtest
Every TradingAgents decision costs about 18 LLM calls and 126k tokens (see C1), so 292 stock-dates would mean roughly 37M tokens. Historical LLM runs carry another risk too: the model may already know what happened after the analysis date, which inflates results. The harness below supports a small historical sample with `TRADE_DATE=YYYY-MM-DD`, and its results should be read with that caveat.

---

## Benchmark C: live LLM head-to-head (measured)

**Setup:** 22 Dec 2026, TCS, HDFCBANK, RELIANCE and LODHA, **two independent runs per system per stock** (16 runs, 0 failures).
- **Models:** both systems used the same GitHub Copilot models through one LiteLLM proxy, `gpt-6-luna` (quick) and `gpt-6-sol` (deep). These are TradingAgents v0.7.1's own default pair.
- **Attribution:** every call and token is attributed through separate proxy aliases.
- **Configuration:** TradingAgents ran with its defaults (4 analysts, 1 debate round, 1 risk round).
- **Cache:** Niveshak's data cache was warm, worth about 5 s per stock when cold.

### C1. Cost and speed

| Per stock (mean of 8 runs) | TradingAgents v0.7.1 | Niveshak | Ratio |
|---|---|---|---|
| Wall-clock time | 120.6 s | 21.1 s | **5.7× faster** |
| LLM calls | 18.4 (17–20) | 4.0 (always 4) | 4.6× fewer |
| Tokens (prompt + completion) | 126,134 (107k–152k) | 12,171 (11.6k–13.1k) | **10.4× fewer** |
| Data tool calls made by agents | 24.8 | 0 (data gathered once, deterministically) | – |

Niveshak's cost is fixed: 4 calls on every run. TradingAgents varies by up to 42% in tokens from run to run, because its agents decide how many tool rounds to make.

### C2. Decisions and consistency

| Stock | TradingAgents (run 1 / run 2) | Niveshak (run 1 / run 2) | Same direction? |
|---|---|---|---|
| TCS | OVERWEIGHT / OVERWEIGHT | ACCUMULATE ON DIPS / ACCUMULATE ON DIPS | ✅ positive |
| HDFCBANK | UNDERWEIGHT / UNDERWEIGHT | WATCHLIST / WATCHLIST | ❌ negative vs neutral |
| RELIANCE | UNDERWEIGHT / UNDERWEIGHT | AVOID / AVOID | ✅ negative |
| LODHA | UNDERWEIGHT / UNDERWEIGHT | BUY / BUY | ❌ opposite |

- **Self-consistency was 100% for both systems in these 8 pairs.** However, a TradingAgents smoke run on TCS just before the matrix, on the same data and models, rated it **UNDERWEIGHT / SELL**, so TradingAgents flipped direction on TCS in 1 of 3 runs. Niveshak's rating cannot flip between runs: rules fix it, and the LLM can move each score by at most ±5 points.
- **Why they disagree:**
  - **HDFCBANK:** TradingAgents leaned negative largely because deposits, funding costs, margins and credit quality were "unverified"; Yahoo has no bank-specific data. Niveshak had ROA, the P/E history and a bank profile, scored the stock 66.9, and held it at WATCHLIST only because reward:risk was 1.3, below the 2.0 minimum.
  - **LODHA:** see C5. TradingAgents found a cash-conversion and leverage risk that Niveshak under-weights.

### C3. Is the output something you can act on?

| Field in the final decision | TradingAgents (8 runs) | Niveshak (8 runs) |
|---|---|---|
| Price target | **0 / 8**: "not provided" in every run | 8 / 8 target zone |
| Stop-loss / invalidation | 2 / 8 | 8 / 8 (price + rule) |
| Time horizon | 6 / 8, but qualitative ("coming quarters", "through the next earnings update") | 8 / 8 in months (e.g. 10–24) |
| Entry price / zone | 4 / 8 | 6 / 8 (none by design for Stage 4 RELIANCE) |
| Position sizing | 8 / 8 qualitative ("trim toward 50–75% of standard allocation") | 8 / 8 shares, ₹ amount, % of capital, ₹ at risk (or explicitly no position) |
| Indian tax (STCG/LTCG/STT) | **0 / 8** | 4 / 8 (only when a position is proposed) |
| Core levels (target + stop + horizon) | **33%** | **100%** |

TradingAgents' guardrails explicitly refuse to set stops or targets from historical data ("dated references, not current risk limits"). That is safe, but it leaves the decision unspecified. For a 3–24 month positional investor, Niveshak's memo is directly executable and testable.

### C4. Numbers: fabricated or grounded?

Every number in the final decision was checked against the data that system actually received: tool outputs for TradingAgents, the fact sheet and plan for Niveshak.

| | TradingAgents | Niveshak |
|---|---|---|
| Unmatched numbers per run (literal match) | 2.75 | 0.25 |
| Unmatched after unit re-expression (₹ bn / crore / lakh, ratio → %) | **0.12** | **0.25** |
| Remaining items, classified by hand | "75" = an allocation range (50–75%) | "45" = the rating threshold in the rule text |

- **Neither system fabricated financial figures.** TradingAgents' raw count was inflated by unit conversions (₹94.7bn from a raw INR value) and correct arithmetic (four quarterly free-cash-flow figures summed to ₹48,619 crore; 2,588 − 2,462 = ₹126). Credit to TradingAgents' v0.7 "do not fabricate" guardrails.
- **Qualitative errors still occur.** Checked against price data:
  - TradingAgents' TCS decisions in the smoke run and run 2 called the 200-DMA "rising". It actually fell from 2,512 to 2,327 over 3 months and was flat for the last 2 weeks, and run 2's own market report called it "comparatively flat".
  - Its 200-DMA claims for HDFCBANK, RELIANCE and LODHA were correct.
  - Niveshak's trend wording comes from computed slopes (TCS: −0.90% a month, "200-DMA not yet rising").

### C5. Indian-market depth

| | TradingAgents | Niveshak |
|---|---|---|
| Runs using promoter holding / pledge | 0 / 8 | 8 / 8 |
| Runs using RBI / Indian macro | 3 / 8 (news-derived, called "inconclusive") | 8 / 8 (repo 6.00%, CPI 6.17%, IIP 13.2%) |
| Agent tool calls returning no data | **46 / 198 (23%)**: macro 30/30 (FRED is US-only and keyless runs fail), news 8/16, cash flow 6/13, insider 2/8; StockTwits 403, Reddit 404 | 0 datasets unavailable; every source recorded in the memo |

**Where TradingAgents was better.** On LODHA it worked out FY26 single-year cash conversion (operating cash flow ₹9.6bn against net income ₹34.3bn), a rise in net debt from ₹71.8bn to ₹91.3bn, and inventory at about 64% of assets, all from quarterly balance-sheet data. Niveshak only looks at **3-year** OCF/PAT (0.65, which it called "moderate") and debt/equity *levels*, so it flagged the issue but didn't act on it. It has no latest-year cash-conversion check and no net-debt *trend* check. This is a real gap and the most useful lesson from the head-to-head (see Improvements).

### C6. Verdict

| Criterion | Winner |
|---|---|
| Cost / latency | **Niveshak** (5.7× faster, 10× fewer tokens, fixed cost) |
| Executable plan (target, stop, horizon, size, tax) | **Niveshak** (100% vs 33% core levels; tax only in Niveshak) |
| India-specific evidence (ownership, pledge, RBI/CPI/IIP, NSE filings) | **Niveshak** |
| Run-to-run determinism | **Niveshak** (by construction; TradingAgents flipped once on TCS) |
| Numeric grounding | Tie (both ≈ 0 fabricated figures after unit normalisation) |
| Open-ended forensic reasoning on statements | **TradingAgents** (spotted LODHA's FY26 cash and net-debt deterioration) |
| Track record | Niveshak only: in the 182-stock, 7-year point-in-time test the v2 momentum rule beat the universe by +4.5 pp over 6 months on the 2023–26 holdout (t = 1.74); see Benchmark D. TradingAgents has no comparable evidence |

**Caveats:** 4 stocks, 1 date and 2 runs per pair is a small, qualitative sample with no forward outcomes yet. TradingAgents was designed for shorter horizons and US data. Its "Underweight" is a relative allocation call, while Niveshak's ratings are absolute.

### Improvements carried back into Niveshak (implemented)
1. **Forensic checks** (`analytics/forensic.py`): latest-year OCF/PAT, net-debt trend (using Screener's balance-sheet schedules), cash-conversion-cycle drift, other income as a share of PBT, contingent liabilities. LODHA now shows OCF/PAT 0.28 and net debt +24% as severe flags. Benchmark D showed these flags don't predict underperformance, so they reduce position size rather than block the rating.
2. **Directional claim checking with self-repair** (`agents/claims.py`): this would have caught TradingAgents' "rising 200-DMA" error on TCS. On the 16 head-to-head outputs it caught that error with 0 false positives on Niveshak's memos.
3. A bull/bear debate was not added. Benchmark D shows the decision quality comes from the selection rule, not from more LLM deliberation.

## Benchmark D: Nifty 200 point-in-time backtest, 2019–2026, with development/holdout validation

**Why:** Benchmark B was too small to support autonomy. This test uses **4,668 stock-quarter observations: 182 stocks × 28 quarter-ends (Jun-2019 to Mar-2026)**.
- **Point-in-time data:** 10-year prices and P/E history, annual statements before the quarterly history starts, filing lags (quarterly results 45/60 days, annual reports 60, shareholding 21), NSE announcements by timestamp, and forensic checks.
- **Validation protocol:** rules are chosen on the **development** period (2019-06 to 2022-12, 2,406 observations) and scored on the **holdout** (2023-03 to 2026-03, 2,262 observations).
- **Benchmark for comparison:** the per-date spread against the equal-weight universe, with a t-statistic across dates. The universe itself beat the Nifty 500 by about 8 pp over 6 months, because it is made of today's Nifty 200 (survivorship), so raw excess returns overstate everything.

**1. The original rules have no edge.**
- **Composite rating rules:** BUY spread +1.5 pp (t = 0.34) in development and +1.4 pp (t = 0.69) in the holdout.
- **The score as a ranking:** rank correlation of about −0.02 in both periods.
- **Tuning doesn't help:** re-tuning the thresholds on development data gave about +1 pp in the holdout.

**2. Which factors work?** Top 20% against the universe, 6-month spread:

| Factor | Development | Holdout |
|---|---|---|
| **12-1 momentum** | **+3.2 pp (t = 1.69)** | **+4.6 pp (t = 1.98)** |
| Quality (ROE) | -2.3 pp (t = -1.87) | -1.5 pp (t = -1.48) |
| Value (P/E vs own 5-year history, cheapest 20%) | -2.5 pp (t = -0.93) | -0.9 pp (t = -0.64) |
| Niveshak composite | -1.6 pp (t = -1.04) | -1.4 pp (t = -0.82) |
| Stage 2 trend only | +1.5 pp (t = 0.94) | -0.0 pp (t = -0.05) |

The composite leaned on quality and value, which lost in this period. Its technical score also *penalised* extended, overbought stocks, which works against the one factor that worked. Momentum is also well documented in decades of research, including in India.

**3. Gates, tested on development data, within momentum leaders:**
- **Financial vetoes:** leverage, interest cover and negative cash flow excluded the *best* momentum stocks (+17.2 pp, mostly deleveraging cyclicals and PSUs) and did not reduce tail losses (12.6% vs 13.0% of positions down more than 20%). They are now **risk flags that halve the position** rather than vetoes.
- **Forensic gate:** flagged stocks did *not* underperform (n = 96), so it is also a risk flag.
- **Governance vetoes:** genuine adverse governance events, after tightening the event classifier against real filings, are **too rare to test** (30 stock-quarters in 7 years). The pledge veto can't be tested either, because NSE keeps no pledge history. Both are kept as **policy** (protection against rare catastrophic events), not as a proven return signal.
- **Extension:** momentum leaders more than 15% above their 50-DMA beat the universe by +28.7 pp (t = 3.1, n = 55). The old "wait for a pullback to the 50-DMA" entry rule was backwards, so v2 buys immediately.

**4. The v2 rule, selected on development data and tested on the holdout.** BUY means 12-1 momentum in the top 20% of the Nifty 200, Mansfield relative strength above 0, and no governance veto. AVOID means a governance veto. Everything else is WATCHLIST.

| v2 rating (6-month spread vs universe) | Development | **Holdout** |
|---|---|---|
| BUY | +3.8 pp (t = 1.86), n = 445 | **+4.5 pp (t = 1.74), n = 419, positive on 61.5% of dates** |
| WATCHLIST | -1.0 pp (t = -1.82) | -1.1 pp (t = -1.86) |
| AVOID (governance) | n = 11: too few to evaluate | n = 19: too few to evaluate |
| BUY trades (stop + valuation target + horizon) | 445 trades, 66.5% won, mean excess vs Nifty 500 +16.4 pp (median +7.2) | 419 trades, 60.9% won, mean +11.6 pp (median +3.8), about 224 days |

**How to read this:**
- The edge is consistent in sign and size across both periods, but modest.
- A t of about 1.7–1.9 is *suggestive, not conclusive*: roughly a 1-in-10 chance of a result this good from luck alone.

**Disclosures:**
- **I saw holdout data before choosing.** The factor baseline table, including momentum's holdout row, was printed before the v2 rule was chosen. The v2 *choice* rests on development statistics alone, and momentum is an established factor, but this isn't a perfectly blind test.
- **A selection bug was fixed mid-analysis.** A direction bug in the quintile helper (it selected the *bottom* 20%) briefly made "quality" look like the winner. It is fixed and guarded by `tests/unit/test_backtest_helpers.py`.
- **The event classifier was tightened after seeing live false positives.** These were scheme approvals, rescinded penalties, exchange news-verification queries and bank borrower-fraud reports. The backtest was re-run with the corrected classifier, and the v2 BUY result barely moved.
- **Known biases:** survivorship (today's constituents), pledge and macro held neutral, and a single regime family. Momentum strategies can suffer sharp crashes when markets reverse.

**First live use (22 Dec 2026):** `niveshak scan nifty200` with v2 rated 199 stocks and recorded them in the paper ledger. The ledger starts the live track record that `niveshak review` compares with this holdout.

## Benchmark E: does the research layer (Dexter/FinRobot patterns) improve open-ended analysis?

*Run on 23 Dec 2026. 8 stocks (TCS, HDFCBANK, RELIANCE, LODHA, APOLLOHOSP, BHEL, INDUSINDBK, MPHASIS) cover IT, private banks, a conglomerate, real estate, healthcare, capital goods and two governance-vetoed names. A = research layer off. B = on (research agent + narrative audit + bull/bear/judge). Same data, same models (`gpt-6-luna` quick, `gpt-6-sol` deep).*

**Judge.** `claude-sonnet-5.5`, a different model family from the system under test, grades every narrative claim as supported / unsupported / contradicted against an evidence pack. The pack holds the fact sheet, signals, red flags, plan, gates, events, analyst reports, valuation, peers, the judge verdict and the full text of every cited evidence ID.

**Recall.** Measured against a deterministic list of material issues built from the memo's own fact sheet (red flags, failed gates, pledge, profit decline, promoter selling, P/E well above its median, Stage 4, weak momentum). The list is identical for A and B. Script: `benchmarks/eval_research.py`.

### E1. Three iterations: measure, fix, re-measure

| Run | Variant | Claims | Supported | **Contradicted** | Issue recall | Primary-doc citations | Conflicts surfaced | Human-review flags | s/stock |
|---|---|---|---|---|---|---|---|---|---|
| v1 | A | 88 | 81.8% | 0 | 85.2% | 0 | 0 | 0 | 26 |
| v1 | B | 139 | 81.3% | **6** | 96.3% | 27 | 4 | 4 | 84 |
| v2 | A | 85 | 96.5% | 2 | 85.2% | 0 | 0 | 0 | 29 |
| v2 | B | 126 | 98.4% | **2** | 92.6% | 25 | 5 | 1 | 90 |
| v3 | A | 87 | 90.8% | 2 | 96.3% | 0 | 0 | 0 | 32 |
| v3 | B | 141 | **98.6%** | **0** | 88.9% (96.3% after correcting a judge miss) | 23 | 3 | 2 | 120 |

v1 → v2 also enriched the evidence pack. It had lacked the composite score and analyst reports, so many "unsupported" labels in v1 were grader artefacts for both variants. Compare A with B *within* a run, and contradictions across runs.

### E2. What v1 got wrong, and the fixes

| Failure in v1 (B) | Example | Fix |
|---|---|---|
| Figure from a flattened PDF table tied to the wrong quarter | TCS: Rs 668 Cr legal settlement attributed to the latest quarter (it was June's column) | Prompt rule: PDF tables lose layout, so use `T.*` rows for period figures. Evidence index now stores full chunk text (it truncated at 400 chars) |
| Inverted metric meaning | HDFCBANK: P/E at its 13th percentile called a "historical valuation concern" | `GLOSSARY` of metric directions in fact text, brief and agent payloads, plus a deterministic **P/E-percentile direction check** in `claims.py`. 0 false positives on 209 existing memos |
| Unsupported synthesis / padding a weak side | RELIANCE: "several quarters sustain the improvement" (only one quarter did) | Risk Manager rules: trend words need every period cited; fewer, narrower bullets when evidence is thin |
| Invented entry reference on a WATCHLIST | TCS: "retains Rs 2,533 as its entry reference" when `entry_zone` is null | `entry` is nulled in the payload when there is no entry zone, plus a prompt rule |
| Number present in the passage but belonging to another metric (v2) | INDUSINDBK: deposits "grew 9%" (9% was loans; deposits 7%) | **Narrative audit** (FinRobot-style): one deep-model entailment check on findings that cite transcripts, filings or news. Failures go to the repair round. In v3 it rejected HDFCBANK's "23.5% loan growth", which the transcript attributes to MSME/mid-market only |
| Infra: Copilot's Claude route silently drops system messages | The judge said "no schema was provided" | `complete_json` folds instructions into the user turn for `github_copilot/claude*` (unit-tested) |

### E3. What the research layer finds that A cannot (verified against the cited text)

- **RELIANCE (v3):** read the KG-D6 settlement filing PDF. Found a **Rs 16,371 Cr** gas-migration settlement for its 66.67% share, payable in equal instalments in Dec 2026 and Apr 2027. It became a monitoring trigger and was tied to the net-debt path.
- **INDUSINDBK (v3):** two conflicts and a human-review request:
  - the press release compares Q2 profit of Rs 1,242 Cr with a *normalised* Q1 of Rs 824 Cr, while the reported series shows Rs 1,037 Cr;
  - the peer table's GNPA of 3.43% does not match the latest quarterly 2.73% (a period-alignment issue in the peer data).
- **HDFCBANK:**
  - v3: concall deposit/loan growth and 15.3% AUM growth against reported profit growth of 5.8%; CASA 34.0% vs a peer median of 39.5%.
  - v2: the MD & CEO change, read from the filing PDF.
  - v3 also caught **a defect in our own valuation operator**: it labelled "implied 20.9% vs historical 16.6%" as *in line with history*. Fixed: the label now compares compounded earnings, since a 4.3 pp gap is ~44% more earnings over 10 years. It is "demanding" above 1.35×, "somewhat above history" between 1.1× and 1.35×, and "undemanding" below 0.9×.
- **LODHA:**
  - v3: FY26 OCF fell from Rs 1,566 Cr to Rs 959 Cr against management's H1 FY27 OCF of ~INR 27 bn and full-year guidance of ~INR 85 bn, explicitly labelled guidance; peer pre-sales and collections well above the median.
  - The 22 Dec run also flagged management's "net debt under INR 50 bn" against Screener's Rs 7,813 Cr as a definition conflict.

### E4. Honest reading
- **Faithfulness.** With the fixes, B is at least as faithful as A (0 vs 2 contradictions in v3; 98.6% vs 90.8% supported) while making 60% more claims, many from primary documents. v1 shows the opposite is easy: an unconstrained research layer *added* errors. The verification stack (cited IDs retrieved, numbers in cited text, direction checks, entailment audit, one repair round) is what makes it net-positive.
- **Recall.** It is not better than A on this metric, because the issue list comes from the fact sheet that A already sees (both are ~96% after correcting the judge). The research layer's value is in issues *outside* the fact sheet (E3), which this metric cannot count. The only issue both variants miss is LODHA's 1.6 pp promoter-holding decline. I chose not to add a prompt rule for it, because the rule would be tuned to the eval's own issue list.
- **Judge noise.** It goes both ways. Two of A's "contradicted" labels have reasons that conclude the claim holds. RELIANCE B was marked as missing the Stage 4 issue that its bear case states explicitly. Treat single-stock differences as noise; the 6 → 2 → 0 trend in B's contradictions and the hand-checked examples are the signal.
- **Cost.** About 18 LLM calls and roughly 2 minutes per stock (A: 4 calls, about 30 s), the same order as TradingAgents (18.4 calls, 121 s in Benchmark C). The research layer changes the narrative, confidence and human-review flag, never the rating, so the backtested rule (Benchmark D) is unaffected.
- **Not yet measured:** whether research-layer memos lead to better *decisions* over time. Only the paper-trading ledger can show that.

## Reproduce

```bash
cd benchmarks
uv venv --python 3.12 .venv-ta && VIRTUAL_ENV=.venv-ta uv pip install -e vendor/TradingAgents-v0.7.1   # git worktree of tag v0.7.1
uv venv --python 3.12 .venv-proxy && VIRTUAL_ENV=.venv-proxy uv pip install "litellm[proxy]>=1.114"
.venv-ta/bin/python ta_data_probe.py                       # A: TradingAgents data tools
cd .. && uv run python benchmarks/nv_data_probe.py         # A: Niveshak data layer
uv run python benchmarks/backtest.py                       # B: point-in-time backtest (~5 min, Screener throttled)
uv run python benchmarks/backtest.py --summarize           # B: re-summarise results/backtest_rows.csv
uv run python benchmarks/backtest_v2.py collect           # D: Nifty 200 PIT rows (~40 min first run, cached afterwards)
uv run python benchmarks/backtest_v2.py evaluate          # D: dev/holdout evaluation -> results/backtest_v2_summary.json + config/calibration.json
# C needs `uv run niveshak login` (or configured LiteLLM provider keys).
benchmarks/run_llm_benchmark.sh TCS,HDFCBANK,RELIANCE,LODHA 2
uv run python benchmarks/score_llm.py                      # C: re-score results/raw -> results/llm_summary.json
uv run python benchmarks/eval_research.py                  # E: A/B research-layer eval (~25 min)
```

Raw outputs are written to `benchmarks/results/`: `ta_data_probe.json`, `nv_data_probe.json`, `backtest_rows.csv`, `backtest_summary.json`, `backtest_baselines.json` and `llm_summary.json`. Full per-run transcripts and tool outputs are in `results/raw/`, which is gitignored.
