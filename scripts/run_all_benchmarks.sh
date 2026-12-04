#!/usr/bin/env bash
# Full benchmark matrix. Runs sequentially to avoid GPU contention.
# Logs progress to run/logs/all.log; results land in benchmarks/results/.
cd "$(dirname "$0")/.."
mkdir -p run/logs benchmarks/results
LOG=run/logs/all.log
echo "=== matrix start $(date) ===" > "$LOG"

run() {
  local cfg="$1" mode="$2" thr="${3:-}"
  local suffix=""
  local thr_arg=()
  if [[ -n "$thr" && "$thr" != "-" ]]; then thr_arg=(--threshold "$thr"); suffix="-$thr"; fi
  echo "--- $cfg $mode $thr @ $(date +%H:%M:%S)" >> "$LOG"
  ./build/warmstart-bench --workload benchmarks/workload.json --config "configs/$cfg.json" \
    --mode "$mode" "${thr_arg[@]}" --output "benchmarks/results/$cfg-$mode$suffix.json" >> "$LOG" 2>&1
  echo "--- done $cfg-$mode$suffix @ $(date +%H:%M:%S)" >> "$LOG"
}

# Evidence set A: offline lexical embeddings.
# (none and exact baselines run via scripts/bench_baselines.sh after this matrix,
#  because GPU work is serialized intentionally.)
run hashed-ngram semantic 0.70

# Evidence set B: MiniLM (384d) transformer embeddings.
run minilm semantic 0.85

# Evidence set C: mxbai-embed-large (1024d).
run mxbai semantic 0.85
run mxbai semantic 0.90

# LLM-judged correctness on reused responses (mxbai @ 0.90, the optimized point).
echo "--- judge @ $(date +%H:%M:%S)" >> "$LOG"
./build/warmstart-bench --workload benchmarks/workload.json --config configs/mxbai.json \
  --mode semantic --threshold 0.90 --judge-samples 30 \
  --output benchmarks/results/mxbai-judge.json >> "$LOG" 2>&1
# Concurrency throughput.
echo "--- concurrency @ $(date +%H:%M:%S)" >> "$LOG"
./build/warmstart-bench --workload benchmarks/workload.json --config configs/hashed-ngram.json \
  --mode semantic --threshold 0.70 --concurrency 16 --req-per-thread 24 \
  --output benchmarks/results/concurrency-hashed.json >> "$LOG" 2>&1

echo "=== matrix complete $(date) ===" >> "$LOG"
