#!/usr/bin/env bash
# Runs ONE benchmark mode in the foreground.
# Usage: bench_one.sh <config.json> <mode:none|exact|semantic> <threshold|-> <output.json>
set -euo pipefail
CONFIG="$1"; MODE="$2"; THRESHOLD="$3"; OUTPUT="$4"

ARGS=(--workload benchmarks/workload.json --config "$CONFIG" --mode "$MODE")
if [[ "$THRESHOLD" != "-" ]]; then ARGS+=(--threshold "$THRESHOLD"); fi
ARGS+=(--output "$OUTPUT")

./build/warmstart-bench "${ARGS[@]}"
