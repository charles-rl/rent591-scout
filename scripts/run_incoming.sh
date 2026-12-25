#!/usr/bin/env bash
# Periodic local ingest: sync relay payloads from GitHub, then run the hybrid
# pipeline. Pull failure (offline / diverged) is logged but never blocks the
# run — --incoming is idempotent via relay_state, so processing the payloads
# already on disk is always safe.
set -u
cd "$(dirname "$0")/.."

# This host reaches 591/ntfy directly (no PC devtunnel): empty PROXY_URL
# switches the pipeline to direct-egress mode (see src/utils/proxy_check.py).
# Re-set to http://127.0.0.1:8999 on hosts that still need the tunnel.
export PROXY_URL="${PROXY_URL:-}"

# Local rater: the Strata OpenAI-compatible server (qwen3.8-flash-next). The /v1
# suffix auto-selects the OpenAI protocol in src/vision_llm.py. Re-set
# OLLAMA_BASE_URL/OLLAMA_MODEL (no /v1) to go back to a native Ollama host.
export OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://127.0.0.1:8878/v1}"
export OLLAMA_MODEL="${OLLAMA_MODEL:-qwen3.8-flash-next-iq3_s}"

if ! git pull --ff-only origin "$(git rev-parse --abbrev-ref HEAD)"; then
  echo "WARN: git pull failed (offline or diverged) - ingesting existing payloads" >&2
fi

exec .venv/bin/python main.py --incoming
