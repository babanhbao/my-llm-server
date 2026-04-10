#!/usr/bin/env bash
# Start all LLM servers.
# Usage: ./start.sh [start|stop|restart|status] [--server chat|embeddings]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
exec python3 -m llm "${@:-status}"
