# The Warmstart Benchmark Pipeline

How evaluation numbers in this repository are produced, and what each stage
guarantees.

## Workload

`scripts/generate_workload.py` emits `benchmarks/workload.json` from a fixed
seed. One run = 1,070+ support-domain requests in a deliberately interleaved
order with five labeled classes:

| class          | share | expected_reuse (first occurrence) | what it tests                          |
|----------------|-------|-----------------------------------|----------------------------------------|
| unique         | ~2%   | false                             | cold start, no match possible          |
| exact_repeat   | ~37%  | true                              | canonical-key hit, no embedding        |
| paraphrase     | ~37%  | true                              | safe semantic reuse                    |
| unrelated      | ~8%   | false                             | cross-topic discrimination             |
| unsafe_similar | ~15%  | false                             | rejection gates (guard, tenant, model, version) |

`expected_reuse` is positional: a request is evidence of a *false hit* only if
the cache served it at a point where no cached answer was valid for it — same
key seen before ⇒ true; otherwise true only for `exact_repeat`/`paraphrase`.

## Modes

`warmstart-bench` compares:

- `none` — no cache: provider called for every request.
- `exact` — exact-match cache: `enable_semantic=false`, zero embedding cost on
  the miss path.
- `semantic@T` — full engine at similarity threshold T, optionally with the
  content guard (`policy.content_guard`).

Each mode starts from an empty in-memory store so modes are independent.

## Phases

1. **Sequenced latency** — one thread, near-serialized wall time per request;
   the ledger is `per_request[]` in each JSON: lookup µs, provider ms, e2e ms,
   cache status.
2. **Judge** — sample semantic hits; re-ask fresh inference for the same
   variant; ask the LLM whether cached and fresh answers are equivalent.
   A weak, self-reported agreement rate (one model family grading itself) —
   reported as such, not as ground truth.
3. **Concurrency** — N threads hammer one warm canonical key (reads-only) to
   measure concurrent throughput against the real provider and single-flight
   behaviour.

## Binding to evidence

- Every mode writes a full `per_request` ledger (`<run>.json`) so reported
  aggregates can be re-derived from raw samples.
- Unsafe rejections carry `rejection_reason` (tenant/model/prompt-version/
  params/content-guard/threshold), which lets the correctness narrative be
  attributed to specific policy gates rather than asserted globally.
- Cost and savings statements are marked as estimates with their assumptions
  recorded in `benchmarks/results/ASSUMPTIONS.md`; the provider in this run is
  a local GPU model, so money figures are hypothetical per-token rates, not
  billing data.
- All latency figures are measured wall-clock; none are constants baked into
  the harness.

## Regenerating

```
python3 scripts/generate_workload.py benchmarks/workload.json
bash scripts/run_all_benchmarks.sh           # ~1-2h, serialized GPU calls
bash scripts/bench_baselines.sh              # no-cache + exact baselines
```

The result JSONs in `benchmarks/results/` are committed; posterior analysis
is in `benchmarks/results/SUMMARY.md`.
