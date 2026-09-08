#!/usr/bin/env bash
# Trace the quality versus latency frontier by re-solving at several budgets.
# Run this after `profile`; it does not need fine-tuning, so it is fast and it
# is the quickest way to see whether the backend choice buys anything on your GPU.
#
#   ./scripts/sweep_budget.sh
#   ./scripts/sweep_budget.sh configs/my_gpu.yaml "0.45 0.55 0.65 0.80 1.00"

set -euo pipefail

CONFIG="${1:-configs/default.yaml}"
BUDGETS="${2:-0.45 0.50 0.55 0.60 0.65 0.75 0.90 1.20}"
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
