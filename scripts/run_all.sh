#!/usr/bin/env bash
# Index -> screening -> agent -> report, for the given datasets (default: all four). The agent step calls the LLM API.
# Resumable: finished queries are skipped. Usage: scripts/run_all.sh [Telecom Bank ...]
set -euo pipefail
cd "$(dirname "$0")/.."
if [ $# -eq 0 ]; then set -- Telecom Bank Market/cloudbed-1 Market/cloudbed-2; fi
python -m basil.index.build "$@"
for ds in "$@"; do
  python -m basil.screening.run --dataset "$ds"
  python -m basil.agent.run --dataset "$ds"
done
python -m basil.evaluation.report --dataset "$@"
