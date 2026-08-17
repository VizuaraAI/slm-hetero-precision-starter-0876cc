#!/usr/bin/env bash
# Trace the quality versus latency frontier by re-solving at several budgets.
# Run this after `profile`; it does not need fine-tuning, so it is fast and it
# is the quickest way to see whether heterogeneity buys anything on your chip.
#
#   ./scripts/sweep_budget.sh
#   ./scripts/sweep_budget.sh configs/my_chip.yaml "8 10 12 16 20 30"

set -euo pipefail

CONFIG="${1:-configs/default.yaml}"
BUDGETS="${2:-8 10 12 16 20 26 34 50}"
cd "$(dirname "$0")/.."

for ms in $BUDGETS; do
  echo "=== latency budget ${ms} ms/token ==="
  python -m src.cli assign \
    --config "$CONFIG" \
    --set "hardware.latency_budget_ms=${ms}" \
    --set "name=sweep_${ms}ms"
  echo
done

echo "Each budget wrote runs/sweep_<ms>ms/plan.json. Compare their"
echo "quality_loss and latency_ms fields to draw the frontier in Figure 2(a)."
