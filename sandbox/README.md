# Niveshak Sandbox (`sandbox/`)

This directory is **tracked in git (not gitignored)** and holds all experimental trading strategies, alternative Reviewer prompts, parameter studies, and Phase 2 free-roaming AI trader prototypes (Python/LangGraph, OpenClaw, Hermes, etc.).

## Why this folder exists

Changing rules, caps, or Reviewer prompts on the live Phase 1 books (`niveshak_swarm` and `rules_only`) mid-run **invalidates and restarts their 6–12 month track record**. Every new idea must be developed and evaluated here in an isolated simulated book (`SimBroker`) on the exact same prices, risk rails, and Indian FIFO tax/cost accounting.

## Three-Track Isolation Boundaries

| Track | Location / Book IDs | Broker | Mutability |
|---|---|---|---|
| **1. Real Portfolio** | `portfolio.yaml` (gitignored), `reports/`, `niveshak watch`/`scan`/`allocate` | None (manual user execution) | **Never** read or written by kernel or sandbox |
| **2. Phase 1 Paper Kernel** | `config/settings.yaml → kernel:`, `data/kernel_reports/`, books `niveshak_swarm` & `rules_only` | `MegaBullBroker` (`niveshak_swarm`) + `SimBroker` (`rules_only`) | **Locked rules** during 6–12m validation — do not mutate mid-run |
| **3. Sandbox Experiments** | `sandbox/<experiment>/`, `book_id` prefixed `sandbox_*` (or isolated DB in `data/sandbox/`) | **`SimBroker` ONLY** | Free to iterate, fork, and compare |

## Hard Rules for Everything in `sandbox/`

1. **`SimBroker` only:** Never import, instantiate, or wrap `MegaBullBroker` (or any real-money broker) inside `sandbox/`.
2. **Never touch production state:** Never read or modify `portfolio.yaml`, `reports/`, `niveshak_swarm`, `rules_only`, or `config/settings.yaml → kernel:` from sandbox scripts.
3. **Keep runtime DBs out of git:** Put scratch SQLite databases and run logs under gitignored `data/sandbox/<experiment>.db` — never commit `.db`, `.sqlite`, `.log`, or secret files into `sandbox/`.
4. **Reuse the Trading Kernel:** Implement the `Strategy` protocol (`niveshak.kernel.strategy.Strategy`) and run proposals through `RiskGuard`, `BookStore`, `Trader`, and `Scorecard` so comparisons against `niveshak_swarm`, `rules_only`, Nifty 500, and `MOMENTUM.NS` share identical FIFO STCG/LTCG tax, Rs 20 brokerage, and 10 bps slippage accounting.
5. **Prefix shared-DB books with `sandbox_`:** While prototyping, use an isolated DB (`data/sandbox/<experiment>.db`). Once an experiment is stable enough for ongoing side-by-side tracking in `niveshak kernel status` / `/kernel`, give it a `book_id` starting with `sandbox_` (`kind="sim"`). Tier 1 and Tier 2 go-live checks in `scorecard.py` only evaluate `niveshak_swarm` vs `rules_only`, so `sandbox_*` books never affect the Phase 1 track record.

## Organizing an Experiment

Create one subfolder per idea:

```text
sandbox/
├── README.md
├── example_strategy.py        # minimal working Strategy + SimBroker reference
├── explorer/                  # Phase 2 free-roaming AI paper trader (~748 Nifty Total Market, SimBroker)
│   ├── config.yaml            # 25%/40% caps, 2% min starter, 9999 limits, calibrated shutdown rules
│   ├── cycle.py               # evening (21:00), premarket (08:30), execute/intraday (09:33/11:03/14:03)
│   └── cli.py                 # `uv run python -m sandbox.explorer ...`
└── <experiment_name>/
    ├── README.md              # hypothesis, rule diff vs Phase 1, stop/success criteria
    ├── strategy.py            # implements niveshak.kernel.strategy.Strategy
    └── results.md             # summary metrics vs rules_only, Nifty 500, MOMENTUM.NS
```

Run the included template (isolated to `data/sandbox/example.db`, offline-safe):

```bash
uv run python sandbox/example_strategy.py
```
