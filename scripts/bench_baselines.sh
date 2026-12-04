#!/usr/bin/env bash
# Baseline runs (no-cache and exact-match) for the shared matrix.
cd "$(dirname "$0")/.."
mkdir -p run/logs benchmarks/results
LOG=run/logs/baselines.log
echo "=== baselines start $(date) ===" > "$LOG"
for cfg in hashed-ngram; do
  for mode in none exact; do
    echo "--- $cfg $mode @ $(date +%H:%M:%S)" >> "$LOG"
    ./build/warmstart-bench --workload benchmarks/workload.json --config "configs/$cfg.json" \
      --mode "$mode" --output "benchmarks/results/$cfg-$mode.json" >> "$LOG" 2>&1
    echo "--- done $cfg-$mode @ $(date +%H:%M:%S)" >> "$LOG"
  done
done
echo "=== baselines complete $(date) ===" >> "$LOG"
