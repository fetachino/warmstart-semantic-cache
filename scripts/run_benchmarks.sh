#!/usr/bin/env bash
# Runs the full benchmark matrix for one embedding configuration.
# Usage: run_benchmarks.sh <config.json> <thresholds-csv> <results-prefix>
set -euo pipefail
CONFIG="$1"
THRESHOLDS="$2"
PREFIX="$3"

mkdir -p "$(dirname "$PREFIX")"
# Ensure Ollama is warm before timing anything.
curl -s -m 60 http://localhost:11434/api/embeddings >/dev/null 2>&1 || true

echo "=== none ==="
./build/warmstart-bench --workload benchmarks/workload.json --config "$CONFIG" \
  --mode none --output "$PREFIX.none.json" 2>/dev/null
echo "=== exact ==="
./build/warmstart-bench --workload benchmarks/workload.json --config "$CONFIG" \
  --mode exact --output "$PREFIX.exact.json" 2>/dev/null
for T in ${THRESHOLDS//,/ }; do
  echo "=== semantic@$T ==="
  ./build/warmstart-bench --workload benchmarks/workload.json --config "$CONFIG" \
    --mode semantic --threshold "$T" --output "$PREFIX.semantic-$T.json" 2>/dev/null
done
