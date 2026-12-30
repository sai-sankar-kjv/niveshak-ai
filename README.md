# Niveshak

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](LICENSE)

> **Disclaimer:** Research and paper-trading software only. Niveshak is **not** investment advice, does **not** connect to any real-money broker, and its author is **not** a SEBI-registered investment adviser or research analyst. Tax figures are estimates and ignore individual circumstances.

A multi-agent equity research and autonomous paper-trading framework for **Indian equities (NSE/BSE)** — currently positional delivery trading, with a timeframe-agnostic kernel built for autonomous traders. It does not support intraday trading or F&O, and it never connects to or places orders on any real-money broker. An optional autonomous **Trading Kernel** (`niveshak kernel`) executes virtual-money CNC orders on the [MegaBull](https://megabull.in) simulator alongside a rules-only shadow book to measure live performance before real capital is ever considered.

Four core agents run on LangGraph, and every number they discuss is computed in Python:

| Agent | Looks at |
|---|---|
| Fundamental Analyst | ROE/ROCE (or NPA/ROA for lenders), 3/5-year CAGR, recent quarters, leverage, cash conversion, P/E vs its own 5-year history, promoter holding and pledge |
| Technical & Trend | Weekly/monthly view, 50/200-DMA, trend stage, RSI, Mansfield relative strength vs Nifty 500, ATR, 52-week levels, liquidity |
| Macro & News Sentiment | Sector index vs Nifty 500, market regime, RBI rate/stance, CPI and IIP (MoSPI), USD/INR, Brent, NSE announcements, headlines |
| Risk & Portfolio Manager | Composite score, hard gates, rating, entry/target/stop, reward:risk, horizon, position size, Indian STCG/LTCG + STT tax scenarios |

A **research layer**, built on patterns from [Dexter](https://github.com/virattt/dexter) and [FinRobot](https://github.com/AI4Finance-Foundation/FinRobot), sits between the analysts and the Risk Manager:

- **Research agent.** Runs a bounded loop of at most 8 tool steps over an evidence store: concall transcripts (latest 2), NSE filings (it opens the PDFs it needs), Screener tables, peers, news and the computed facts. Every finding must cite evidence IDs such as `D.Nov2026.4` or `T.cash_flow.operating`. Verification runs in two stages:
  - Deterministic checks catch IDs that were not retrieved, numbers that are not in the cited text, and inverted directions.
  - A deep-model **narrative audit** then checks entailment for findings that cite transcripts, filings or news.

  Failures are repaired once and then dropped.
- **Deterministic valuation.** A reverse DCF shows the growth the price implies vs history, with a sensitivity grid and Monte Carlo, plus a peer comparison.
- **Bull/bear/judge debate.** Both sides must cite evidence. The judge names the swing factor and can request **human review**, which lowers confidence.
- **Company memory.** "What changed since the last run."

The research layer changes the narrative and the confidence level, never the rating. It adds about 14 LLM calls and roughly 90 seconds per stock. In an A/B eval on 8 stocks it raised supported claims from 91% to 99% with 0 contradictions, and surfaced primary-source items the fact sheet cannot show (see [BENCHMARK.md §E](benchmarks/BENCHMARK.md)). Disable it with `research.enabled: false`.

The output is an investment memo in Markdown, HTML and JSON. It contains the thesis, bull and bear cases, gates, trade plan, tax table, the three agent reports, the key metrics, monitoring triggers and full data provenance.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the research findings and design, [benchmarks/BENCHMARK.md](benchmarks/BENCHMARK.md) for the comparison with TradingAgents and the point-in-time backtest, and [AGENT.md](AGENT.md) for cross-session continuity and isolation rules.

## Three-Track Isolation Boundaries (Do Not Mix Up)

This repository maintains three strictly isolated tracks so experimental changes never corrupt your real holdings or restart the paper-trading track record:

| Track | Files / Books | Broker | Purpose & Isolation Rule |
|---|---|---|---|
| **1. Real Personal Portfolio** | `portfolio.yaml` (gitignored), `reports/`, `niveshak watch` / `scan` / `allocate` | None (manual execution) | Your actual holdings & alerts. **Never** read or written by the trading kernel or sandbox. |
| **2. Phase 1 Paper Kernel** | `config/settings.yaml → kernel:`, `data/kernel_reports/`, books `niveshak_swarm` & `rules_only` | `MegaBullBroker` (virtual money) + `SimBroker` | Locked Phase 1 rules (`kernel.rules`) building a clean 6–12 month live paper track record. **Do not tweak rules mid-run** or you reset the clock. |
| **3. Sandbox Experiments** | [sandbox/](sandbox/) (tracked in git), `data/sandbox/` (gitignored scratch DBs), `SimBroker` books prefixed `sandbox_*` | **`SimBroker` only** | Test all new strategy ideas, alternative Reviewer prompts, and Phase 2 free-roaming AI traders/swarms here. Never use `MegaBullBroker` in `sandbox/`. |

## Setup

Clone the repository and install dependencies with [uv](https://docs.astral.sh/uv/) (Python 3.12+; `git clone` + `uv sync` is the supported install layout because `config/` lives at the repository root):

```bash
git clone https://github.com/sai-sankar-kjv/niveshak-ai.git
cd niveshak-ai
uv sync                      # Python 3.12 environment + dependencies
```

**LLM configuration (optional):**

- **Zero-key deterministic mode:** Run any command with `--no-llm` (or without configuring an LLM key). Ratings, gates, stops, sizing, and tax scenarios are 100% deterministic and identical either way; the LLM only writes narrative, runs the research/debate layer, and may shift each pillar score by at most ±5 points (never overriding a gate).
- **Any LiteLLM provider (recommended for most users):** Copy `.env.example` to `.env`, set your provider API key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, etc.), and point `NIVESHAK_QUICK_MODEL` / `NIVESHAK_DEEP_MODEL` at any LiteLLM model ID (for example `openai/gpt-4o-mini` and `openai/gpt-4o`).
- **GitHub Copilot (optional):** If you use GitHub Copilot, run `uv run niveshak login` for a one-time device login (matches the default models in `config/settings.yaml`).

## Usage

```bash
uv run niveshak analyze TCS HDFCBANK            # full pipeline, prints summary, writes reports/YYYY-MM-DD/*.{md,html,json}
uv run niveshak analyze INFY --portfolio portfolio.yaml --capital 1500000 --open --pdf  # 2-3p Short report by default (pass --long for full audit)
uv run niveshak pdf APARINDS SAILIFE --open                                             # Short PDF by default (`--long` for full audit PDF)
uv run niveshak sector "Information Technology" --top 3   # screen a Nifty 500 industry, then analyse the leaders
uv run niveshak data RELIANCE                   # every dataset with source, freshness and warnings
uv run niveshak doctor                          # provider circuit-breaker state + LLM readiness
uv run niveshak serve                           # dashboard at http://127.0.0.1:8000 (incl. /learning)
uv run niveshak scan nifty500 --portfolio portfolio.yaml                # two-stage fast pre-filter (~5-6m): top 25% momentum + holdings + watchlist (`--no-prefilter` for all 500)
uv run niveshak scan nifty500 --notify --portfolio portfolio.yaml       # scan Nifty 500 & send Option 1 (Buy) / Option 2 (Funded Swap) digest to Telegram/Webex
uv run niveshak scan nifty200 --research-buys   # tiered: fast screen, then full LLM + research/debate on BUY candidates only
uv run niveshak allocate --portfolio portfolio.yaml                     # Option 1 direct buys + Option 2 FIFO tax-aware funded swaps + auto-LLM audit (`--no-audit` for instant preview)
uv run niveshak diagnose --portfolio portfolio.yaml                     # portfolio X-ray: Brinson, Ledoit-Wolf corr, drawdowns, crowding
uv run niveshak tax-plan --portfolio portfolio.yaml --raise-cash 25000  # Indian FY LTCG/STCL harvesting & FIFO cash planner
uv run niveshak watch --portfolio portfolio.yaml --dry-run              # preview daily watchdog triggers without sending
uv run niveshak watch --test-notify                                     # send a test ping to Telegram & Webex
uv run niveshak schedule install --portfolio portfolio.yaml             # schedule Mon-Fri 18:30 IST macOS launchd watchdog
uv run niveshak schedule status                                         # check launchd job, last run & watch.log
uv run niveshak review                          # mark signals to market, run post-mortems, check drift, autonomy readiness
uv run niveshak learn                           # 3-tier closed-loop learning: lessons, calibration, shadow challengers
uv run niveshak promote <id>                    # apply an approved HITL challenger proposal (`niveshak reject <id>` to dismiss, `rollback <id>` to undo)
uv run niveshak kernel doctor                    # read-only MegaBull auth, key age, clean account & Nifty 200 coverage check
uv run niveshak kernel decide --dry-run          # preview evening Trading Kernel decision cycle (Data Gate, Sentinel, monthly rebalance & Reviewer)
uv run niveshak kernel execute --dry-run         # preview morning execution cycle (09:20-15:15 IST, sells first, 3% gap-skip)
uv run niveshak kernel status                    # multi-book dual NAV, Nifty 500 & MOMENTUM.NS comparison, Reviewer attribution & scorecard
uv run niveshak kernel decisions                 # inspect all Reviewer verdicts (`--selected-only` for allocated picks only)
uv run niveshak kernel halt                      # kill switch: stop all kernel orders immediately (`kernel resume` is CLI-only)
uv run niveshak kernel schedule install          # schedule Mon-Fri 20:00 decide + 09:30/11:00/14:00 execute LaunchAgents
```

## Autonomous Trading Kernel (`niveshak kernel`) & Sandbox (`sandbox/`)

An optional multi-book Trading Kernel (`src/niveshak/broker/`, `src/niveshak/kernel/`) runs unattended paper trading on the free [MegaBull](https://megabull.in) simulator (`https://api.megabull.in`, virtual money only; zero real-money broker code exists in this repo):

- **Two independent Phase 1 books (Rs 5,00,000 virtual capital each):**
  - `niveshak_swarm` (`MegaBullBroker`): deterministic `momentum_v2` + `allocate` (monthly rebalance + 10% `TRIM`, daily trailing Sentinel + weekly-close stops, 3% morning gap-skip, alert-only drawdown) with a bounded buy-side LLM **Reviewer** (`APPROVE | HALF | DELAY | VETO`, never adds stocks, increases size, or blocks sells; degrades to `DELAY` on failure).
  - `rules_only` (`SimBroker`): deterministic rules-only shadow baseline executing on identical morning live LTPs, measuring whether the LLM Reviewer adds or subtracts value.
- **Full-BUY Reviewer coverage (`kernel.review_all_buys: true`):** On rebalance days (after real orders and `last_rebalance_period` are safely committed), a post-commit shadow pass judges **every** remaining unheld BUY candidate (~32–33 stocks, not just the ~12 allocated). Unallocated candidates are recorded as `selected=False` (`BUY_CANDIDATE`), never place orders or enter the `DELAY` retry queue, get next-morning live LTP stamps, and feed equal-weighted horizon-frozen `APPROVE − VETO` attribution alongside selected-book paired veto spreads (`niveshak kernel status`, `niveshak kernel decisions`, and `/kernel` in `niveshak serve`).
- **Complete isolation from `portfolio.yaml` & core promotions:** Kernel memos write to `data/kernel_reports/` with `persist_shared_state=False` (reading/writing zero Track 1 `CompanyMemory`, `Ledger`, or `LessonStore` state), and locked strategy rules (`kernel.rules`) prevent core `settings.yaml` edits or `niveshak promote` changes from leaking into Phase 1; `portfolio.yaml` and `reports/` are never read or modified.
- **Testing new ideas ([sandbox/](sandbox/)):** Never change Phase 1 kernel rules mid-track-record. Put every new strategy idea, Reviewer prompt variant, or Phase 2 free-roaming AI trader/swarm experiment in [sandbox/](sandbox/) using `SimBroker` only (see [sandbox/README.md](sandbox/README.md) and [sandbox/example_strategy.py](sandbox/example_strategy.py)).
- **Session handoff ([AGENT.md](AGENT.md)):** AI coding agents follow [AGENT.md](AGENT.md) and keep private cross-session state in local gitignored `agent-handoff/` (`CURRENT_STATE.md` and `LOG.md`).

## Daily watchdog & alerts (`niveshak watch`)

Rebalancing belongs on a monthly cadence, not daily — but holdings still benefit from an automatic passive watchdog every weekday evening:

- **Silent on normal days:** Zero messages sent when nothing triggers.
- **18 deduplicated triggers** (`config/settings.yaml` → `watch`): Friday weekly-close stop-loss breaches, severe mid-week crash breaches (`>5%` below stop), NSE `ASM`/`GSM`/`ESM` surveillance & `2%`/`5%` circuit bands, `<= -5%` / `>= +8%` single-day price shocks (holiday-guarded), **slow falls** (`<= -15%` over 10 sessions, once per fall), **cyber/data incidents** (filing titles, attachment file names and headlines from the last 30 days; `incidents:` settings), **incomplete price data** (missing bars are first filled from NSE's daily file), high-impact NSE filings, **1-call daily LLM news triage** over fresh 48h holding headlines, **scheduled weekly/monthly closed-loop learning** (auto-runs post-mortems & shadow challenger comparisons and alerts Telegram/Webex whenever a promotion proposal is ready for `niveshak promote <id>`), approaching stops (`<= 3%`), Nifty 500 regime & India VIX (`>= 22`) shifts, 30-day LTCG milestones, bulk/block deals, paper-ledger drift, queued order reminders, monthly rebalance reminders, and momentum crowding.
- **Incidents are review warnings, not sell signals:** an incident alert is `critical` only when the AI triage finds it serious (unrecovered loss, data leak, outage, regulator action, insider or repeat). Memos show **BUY · REVIEW** and buy lists note the incident date; rating, score and size are unchanged, and the Trading Kernel and Explorer ignore it.
- **Offline delivery:** undelivered watch and scan messages are queued and resent with the failure alerts.
- **Auto-LLM deep check on critical alerts only:** Quiet days spend zero LLM tokens; critical holding alerts automatically run a bounded LLM/research check (capped at 2 symbols/run) and attach the summary + report path.
- **Channels:** **Telegram** (`TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` in gitignored `.env`, primary channel; also receives automatic fail-safe 🚨 failure alerts with secret redaction for any API key expiry, LLM access failure, broker/lock error, degraded scan, or uncaught exception across `watch`, `scan --notify`, `kernel decide`, and `kernel execute`, with offline local outbox replay) and **Webex** (uses local authenticated `@webex/cli` with `WEBEX_SPACE_ID`, or `WEBEX_BOT_TOKEN` / `WEBEX_WEBHOOK_URL`), plus `/alerts` in `niveshak serve`.
- **Unattended macOS scheduling:** `uv run niveshak schedule install --portfolio portfolio.yaml` installs three `launchd` LaunchAgents: a queued-alert retry (`com.niveshak.alerts.flush`, every 15 minutes, runs `niveshak flush-alerts` so failure alerts, weekday watch alerts and scan digests that could not reach Telegram arrive soon after the network returns; Webex sends are not retried) + daily **Mon–Fri 18:30 IST** watchdog (`com.niveshak.watch`) + weekly **Fri 19:00 IST** (or `--scan-cadence monthly`) deterministic `niveshak scan nifty500 --notify` opportunity scanner (`com.niveshak.scan`, auto two-stage fast pre-filter + optional `watchlist:` symbols in `portfolio.yaml`) that sends a Telegram/Webex digest with **Option 1 (Buy directly with cash)** and **Option 2 (Tax-aware funded swaps)** alongside new `WATCHLIST → BUY` upgrades and held downgrades.

## Closed-loop learning (3-tier guardrailed HITL)

Niveshak improves from closed paper outcomes without silently overfitting live rules:
1. **Loop 1 — Episodic post-mortem memory (`learning/reflector.py`).** Every closed signal (target, stop, horizon, or missed `WATCHLIST` winner) is classified (`premature_stop`, `momentum_reversal`, `fundamental_cash_miss`, `valuation_derating`, `missed_winner`, `clean_winner`) and saved to the `lessons` table. Future runs retrieve relevant lessons strictly with `resolved_at < as_of` (zero look-ahead) as citable `L.<id>` evidence items in Research, Debate, and Risk Manager.
2. **Loop 2 — Calibration & error telemetry (`learning/calibration.py`).** Breaks down closed BUY outcomes by confidence tier, Debate Judge (`human_review`, `stronger_side`), market regime, sector, and failed risk flags; logs recurring LLM verification/cross-check anomalies (`error_events`); and raises a rolling live drift alert in `niveshak review`.
3. **Loop 3 — Shadow challengers & HITL promotion (`learning/challengers.py`).** Scores five zero-extra-LLM shadow strategies (`vol_adj_momentum`, `regime_throttle_v2`, `judge_veto_v2`, `ltcg_hysteresis_v2`, `microstructure_strict`) alongside the champion on every run. `niveshak learn` creates versioned proposals only when statistical gates pass; live config changes only on explicit `niveshak promote <id>` (reversible via `niveshak rollback <id>`).

## Autonomy: when can ratings be acted on without checking?

Niveshak treats this as a measurable question rather than a claim:

1. **Self-verification on every run.** Each agent's text is checked:
   - figures that aren't in the fact sheet, matched after unit conversion
   - directional claims that contradict the computed facts, such as a "rising 200-DMA" when it is falling

   The agent gets one corrective re-prompt. Anything left over is flagged and lowers confidence.
2. **Data checks.** Sources are cross-checked: Screener against Yahoo, and Yahoo against the NSE bhavcopy. Forensic accounting gates cover cash conversion, net debt, working capital, other income and contingent liabilities.
3. **Backtest evidence.** Every memo shows the point-in-time backtest record of its own rating, taken from `config/calibration.json`. In that backtest, rating rules are chosen on 2019–2022 and reported on an untouched 2023–2026 holdout.
4. **Live paper track record.** Every signal is recorded in a ledger, and `niveshak review` closes positions with the same rules as the backtest. **AUTONOMY: READY** is shown only when all of these hold:
   - at least 30 closed live BUY signals
   - mean excess return vs the Nifty 500 of at least 0
   - t-statistic of at least 1.5
   - no drift against the backtest

   The thresholds are in `config/settings.yaml` → `autonomy`.

Schedule it to build the record without manual work (weekdays after market close):

```cron
30 19 * * 1-5  cd /path/to/niveshak-ai && uv run niveshak scan nifty200 && uv run niveshak review
```

- `portfolio.yaml` is optional; see `portfolio.example.yaml`. When given, it enables:
  - sector-exposure caps
  - the remaining ₹1.25 lakh LTCG exemption
  - "wait N days for LTCG" advice on existing holdings
- All thresholds live in `config/settings.yaml`: weights, gates, risk per trade, tax rates and cache TTLs.
- RBI policy is fetched from rbi.org.in. `config/macro.yaml` is only the fallback.
- The valuation inputs (`valuation.risk_free_pct` and `erp_pct`) should be refreshed when the 10-year G-sec yield moves materially.

## Data sources (free)

| Data | Primary → fallback |
|---|---|
| Prices (adjusted) | yfinance `.NS` → yfinance `.BO` → stale cache. The last close is cross-checked against the NSE UDiFF bhavcopy |
| Fundamentals, 5-year P/E history | Screener.in consolidated → standalone → yfinance (thin) |
| Shareholding, promoter pledge | NSE filings JSON → Screener shareholding table |
| Announcements | NSE corporate announcements + corporate actions |
| Microstructure & flows | NSE `reportASM`/`GSM`/`ESM` surveillance, `sec_list.csv` circuit price bands, `sec_bhavdata_full` delivery %, `fiidiiTradeReact` daily FII/DII flows (rolling history), `bulk.csv`/`block.csv` deals, and SEBI ICDR IPO lock-in milestones from `EQUITY_L.csv` `DATE OF LISTING` |
| News | Bing News RSS → ET Markets RSS → Google News RSS → GDELT |
| Macro | MoSPI eSankhyiki API (CPI, IIP) + `config/macro.yaml` (RBI) + Yahoo proxies (USD/INR, Brent, India VIX) |

Every fetch goes through a SQLite cache with these safeguards:
- **TTL:** each dataset has its own cache lifetime.
- **Circuit breakers:** a failing provider is skipped for a cooldown period.
- **Stale-on-error:** if every source fails, the last good data is served and flagged as stale.
- **No silent zeros:** missing data stays `None` and becomes a visible data gap.

Set `DATABASE_URL` to use PostgreSQL; install a driver first with `uv add "psycopg[binary]"` and use a `postgresql+psycopg://...` URL. Screener.in is scraped politely (one request every 3 s, cached for 7 days) for personal use only; turn it off with `providers.screener_enabled: false`.

## Tests

```bash
uv run pytest                 # offline unit tests (fixtures, synthetic data, mocked LLM)
uv run pytest -m live         # live data retrieval for RELIANCE, TCS, HDFCBANK
uv run pytest -m llm          # end-to-end with real LLM agents (requires configured LLM credentials)
uv run ruff check src tests sandbox
```

## License

Licensed under the [MIT + No Capture License (MITNC-1.1)](LICENSE) (`LicenseRef-MITNC-1.1`) — a source-available, MIT-style permissive license (free for commercial and non-commercial use) that reserves all rights, including text-and-data-mining rights (EU Directive 2019/790 Art. 4(3)), against Excluded Parties as defined in [LICENSE](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for bundled third-party assets.
