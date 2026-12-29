# AGENT.md — Session Protocol & Project Guardrails for Niveshak

Read this file at the start of every session in the repository root.

## 1. Mandatory Start-of-Session Protocol

Before making plans, editing code, or running swarm commands:

1. If local gitignored `agent-handoff/CURRENT_STATE.md` and `agent-handoff/LOG.md` exist, read them first.
2. Run `git status --short` and `git --no-pager log --oneline -5` to confirm the repo state matches the latest handoff.
3. Check whether a scheduled `niveshak kernel decide` or `niveshak kernel execute` process is running (`ps aux | grep niveshak` / `data/kernel.lock`) before touching `data/niveshak.db` or running kernel CLI commands.

## 2. Mandatory End-of-Session / Interaction Handoff Protocol

After **every** session or substantive interaction (any code change, config/rule change, backtest/analysis decision, schedule update, or operational action):

1. **Update `agent-handoff/CURRENT_STATE.md`** (gitignored local file) in place so it always reflects the true, current state of the repo, locked rules, active schedules, and open follow-ups (remove stale items rather than letting it bloat).
2. **Prepend a new entry to `agent-handoff/LOG.md`** (reverse-chronological, newest on top) with:
   - Timestamp in IST (`YYYY-MM-DD HH:MM IST`) and a short title
   - What changed (key files, commits, or config/schedule changes)
   - Decisions made and why
   - Verification run (exact commands + pass/fail counts)
   - Open items / next steps for the next session
3. **Optional deep notes:** If a session produces a long audit or experiment report, save it as `agent-handoff/YYYY-MM-DD-<topic>.md` and link it from `LOG.md`.
4. **Never commit sensitive data into tracked files:** `agent-handoff/` is gitignored so local session notes stay private. Never paste API keys, bot tokens, `.env` values, or personal real-portfolio holdings/balances from gitignored `portfolio.yaml` into any tracked file.

## 3. Hard Track-Isolation Boundaries (Never Mix Up)

This repository runs **three strictly isolated tracks**:

| Track | Files / Books | Rule |
|---|---|---|
| **Real Personal Portfolio** | `portfolio.yaml` (gitignored), `reports/`, `niveshak watch` / `scan` / `allocate` / `diagnose` / `tax-plan` | Managed manually by the user. Kernel and sandbox code must **never** read or write `portfolio.yaml` or `reports/`. |
| **Phase 1 Production Trading Kernel** | `config/settings.yaml → kernel:`, `data/kernel_reports/`, books `niveshak_swarm` (MegaBull) & `rules_only` (`SimBroker`) | **Rules are locked** (`kernel.rules` + `isolate_kernel_settings()`) to preserve a clean 6–12 month evaluation track record. Do **not** alter strategy rules, risk caps, or Reviewer logic silently mid-run without explicit user approval. |
| **Sandbox Experiments** | `sandbox/` (tracked in git; e.g. `sandbox/explorer/`), `data/sandbox/` (gitignored scratch DBs like `explorer.db`), `SimBroker` books prefixed `sandbox_*` | Put **all** new strategy ideas, Reviewer prompt tests, and Phase 2 free-roaming AI trader/swarm experiments here. Never use `MegaBullBroker` in `sandbox/` and never open `data/niveshak.db` from `sandbox/` (the local `/explorer` web tab reads `explorer.db` strictly read-only). |

## 4. Non-Negotiable Safety Invariants

- **Zero real-money broker code:** Never add a real-money broker client or stub. Only `MegaBullBroker` (hardcoded to `https://api.megabull.in`, `api-key` header only) and `SimBroker` exist.
- **No LLM touches a broker:** LLM agents only analyze/review. In Phase 1, the `Reviewer` is buy-side only (`APPROVE | HALF | DELAY | VETO`), can never add stocks, increase size, or block a sell, and degrades safely to `DELAY` on LLM or verification failure.
- **Idempotency on MegaBull:** Always persist order intents before `POST /api/order/buysell`, never blindly retry a timed-out POST, and freeze ambiguous symbols (`UNKNOWN`) for explicit human resolution via `niveshak kernel reconcile`.
- **Test isolation:** Offline unit tests must use `tmp_path` SQLite databases and monkeypatched services — never touch live `data/niveshak.db` or `data/kernel.lock`.
- **Verification before finishing:** Run `uv run pytest` and `uv run ruff check src tests sandbox` after code changes.
