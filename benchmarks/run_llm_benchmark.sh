#!/usr/bin/env bash
# Head-to-head LLM benchmark: TradingAgents v0.7.1 vs Niveshak on the same Copilot models via one LiteLLM proxy.
# Prereq: `uv run niveshak login` (GitHub Copilot device login). Usage: benchmarks/run_llm_benchmark.sh [TICKERS] [RUNS]
set -euo pipefail
cd "$(dirname "$0")"
TICKERS=${1:-TCS,HDFCBANK,RELIANCE,LODHA}
RUNS=${2:-2}
mkdir -p results/raw && umask 077
[ -f results/raw/.proxy_key ] || echo "sk-bench-$(openssl rand -hex 16)" > results/raw/.proxy_key
# Optional custom CA bundle if present.
[ -f results/raw/ca-bundle.pem ] && export SSL_CERT_FILE=$PWD/results/raw/ca-bundle.pem REQUESTS_CA_BUNDLE=$PWD/results/raw/ca-bundle.pem
if ! curl -sf http://127.0.0.1:4011/health/liveliness >/dev/null; then
  LITELLM_MASTER_KEY=$(cat results/raw/.proxy_key) .venv-proxy/bin/litellm --config litellm_proxy.yaml --port 4011 \
    > results/raw/proxy.log 2>&1 &
  PROXY_PID=$!
  trap 'kill $PROXY_PID 2>/dev/null' EXIT
  for _ in $(seq 1 60); do curl -sf http://127.0.0.1:4011/health/liveliness >/dev/null && break; sleep 1; done
fi
for run in $(seq 1 "$RUNS"); do
  RUN_TAG=r$run .venv-ta/bin/python run_ta.py "$TICKERS"
  (cd .. && RUN_TAG=r$run uv run python benchmarks/run_nv.py "$TICKERS")
done
(cd .. && uv run python benchmarks/score_llm.py)
