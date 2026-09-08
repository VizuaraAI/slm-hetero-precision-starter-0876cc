#!/usr/bin/env bash
# The whole pipeline, end to end, on the default config.
#
#   ./scripts/run_pipeline.sh                        # default config
#   ./scripts/run_pipeline.sh configs/my_gpu.yaml    # your own config
#
# Stages are independent: each one writes to runs/<name>/ and the next one
# reads from there, so you can re-run a single stage without redoing the rest.

set -euo pipefail

CONFIG="${1:-configs/default.yaml}"
cd "$(dirname "$0")/.."

echo "=== 0. inspect: check the model wires up and the profile loads ==="
python -m src.cli inspect --config "$CONFIG"

echo
echo "=== 1. profile: measure per-layer, per-precision sensitivity ==="
python -m src.cli profile --config "$CONFIG"

echo
echo "=== 2. assign: solve the layer-to-backend precision plan ==="
python -m src.cli assign --config "$CONFIG"

echo
echo "=== 3. finetune: compression-aware fine-tuning under the plan ==="
python -m src.cli finetune --config "$CONFIG"

echo
echo "=== 4. evaluate: quality and modelled cost for every method ==="
python -m src.cli evaluate --config "$CONFIG"

echo
echo "Done. Results are in runs/, and results_table.tex can be pasted into the paper."
