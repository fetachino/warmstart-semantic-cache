# Warmstart

**Semantic response cache & inference-optimization layer for LLM applications, written in C++17.**

Warmstart recognizes when a new request is *sufficiently similar* to a
previously answered one, decides whether reuse is **safe**, and returns a
cached response only when the cache policy permits it. The hard part is not
maximizing hits — it is maximizing hits *without* serving wrong answers.

*(demo video and screenshots added below once recorded)*

## Why this exists

LLM applications re-run large amounts of inference on questions they have
already answered: a user repeats a question verbatim, words it slightly
differently, or asks a known FAQ. A string-keyed cache covers only the first
case. A semantic cache covers all three but can confidently return the
*wrong* answer ("how do I reset my **username**" ≈ "how do I reset my
**password**"). Warmstart is built around that tension, with measured numbers
instead of vibes.

## Architecture

```
                 ┌────────────────────────────────────────────┐
 request ─────►  │ CachedCompleter (single-flight per key)     │
                 │   │ lookup                                  │
                 │   ▼                                         │
                 │ CacheEngine                                 │
                 │   1. exact key: sha256(namespace,tenant,    │
                 │      model,prompt_version,params,prompt)    │
                 │   2. embed query (once; reused on store)    │
                 │   3. cosine scan of similarity index        │
                 │   4. policy gates → EXACT / SEMANTIC /      │
                 │      UNSAFE_REJECTED / MISS                 │
                 │   hit? return stored response               │
                 │   miss? provider.complete() → store()       │
                 └───────────────┬────────────────────────────┘
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                  ▼
      EmbeddingProvider   ICacheStore        IInferenceProvider
      • hashed_ngram      • memory (LRU)     • openai-chat (any
      • openai_compat     • file: snapshot      OpenAI-compatible
        (/v1/embeddings)    + WAL, crash-        server: Ollama,
                            recovery             vLLM, OpenAI)
```

A request path in detail lives in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### The cache decision flow

| decision           | condition                                                          | provider call? |
|--------------------|--------------------------------------------------------------------|----------------|
| **exact hit**      | canonical key match (whitespace-folded prompt + full metadata)      | no             |
| **semantic hit**   | cosine ≥ threshold **and** tenant/namespace/model/version identical, params within tolerance, content guard passes | no |
| **unsafe rejected**| above-threshold candidate exists but any gate fails                 | yes            |
| **miss**           | nothing above threshold, or exact-only mode                         | yes            |

Rejections are *decisions, not silence*: they are counted
(`unsafe_rejections`), attributed to a specific reason (`different_tenant`,
`content_guard`, …) and surfaced in the dashboard, because a semantic cache
that only counts hits is unmeasurable when it is wrong.

## Cache policy (what makes reuse safe)

1. **Metadata-aware keys.** A cache key is never just the prompt: namespace,
   tenant, model, prompt-template version and generation parameters are
   length-prefixed into one SHA-256. Model swap, template bump, or
   temperature change structurally cannot return stale-content hits.
2. **Namespace / tenant isolation.** Semantic candidates from another tenant
   are rejected with `different_tenant` (fail-closed by default; relaxing a
   gate is an explicit config change).
3. **Content guard (deterministic token-conflict check).** Embedding
   similarity alone does not separate a *safe paraphrase* from an
   *answer-changing edit*: on every transformer model I measured, the negated
   variant "Why **can't** I reset my password…" scored **higher** (≈0.91)
   than many valid paraphrases (0.5–0.9). The guard compares membership of
   negation and risk-bearing tokens ("not/never/without/free/fees/refund/
   cancel/delete/…") between the stored and incoming prompts; disagreement
   means no reuse. It is a targeted defense, not an equivalence oracle — its
   honest scope and failure families are in
   [Limitations](#limitations-and-open-work).
4. **TTL + capacity + eviction.** Time-bound entries, LRU within a
   configured cap; `purge_expired()` and scoped invalidation
   (key/prompt/namespace/tenant/model) for operational control.
5. **Single-flight.** Concurrent misses on one key elect one leader; a
   stampede of 12 threads costs 1 provider call (unit-tested with a timed
   mock and exercised against the real model in the concurrency phase).

## Build

Requirements: CMake ≥ 3.16, a C++17 compiler, libcurl. Tests vendor
[doctest](https://github.com/doctest/doctest) and
[nlohmann/json](https://github.com/nlohmann/json) under `third_party/`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/warmstart-tests        # unit + integration + concurrency
```

Sanitizer builds (both run in CI):

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DWARMSTART_SANITIZE=ON \
  && cmake --build build-asan -j && ./build-asan/warmstart-tests

cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Debug -DWARMSTART_TSAN=ON \
  -DCMAKE_CXX_COMPILER=clang++ \
  && cmake --build build-tsan -j && ./build-tsan/warmstart-tests
```

## Run

The system runs against **real local inference + embeddings** (Ollama here;
any OpenAI-compatible server works):

```sh
ollama pull qwen2.5:0.5b-instruct   # chat provider
ollama pull mxbai-embed-large       # embeddings (all-minilm also supported)
cp configs/ollama-local.json config.json
./build/warmstart serve --config config.json
# dashboard: http://localhost:8125
```

CLI demo (the narrated video is driven through the same code path):

```sh
./build/warmstart demo --config config.json
```

`./build/warmstart-bench --help` documents the benchmark matrix (below).
Docker: `docker build -t warmstart . && docker run -p 8125:8125 warmstart`.

## Reproducing the benchmarks

```sh
python3 scripts/generate_workload.py benchmarks/workload.json   # seeded, labeled
bash scripts/run_all_benchmarks.sh                              # matrix + judge + concurrency
```

Full methodology — workload classes, positional `expected_reuse` ground
truth, what each mode means, and the environment caveats — in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md). Raw per-request ledgers are
committed under `benchmarks/results/`; the aggregate view lives in
`benchmarks/results/SUMMARY.md`.

## Measured results

<!-- RESULTS -->

## Correctness evidence

- 46 doctest cases / ~690 assertions covering keys, policy, both stores,
  engine semantics, expiry, invalidation, embedding math, and the completer.
- Concurrency: mixed-op stress + stampede single-flight + post-population
  read tests; **clean under TSan (clang)** after the races found during
  development; ASan/UBSan clean.
- Crash recovery: corrupted-WAL test asserts truncation accounting and
  operational continuity, not just "file parses".
- Semantic realism: every reported number comes from a live Ollama
  embedding/chat endpoint (or the documented offline hashed-ngram mode);
  nothing is mocked outside unit tests.

## Limitations and open work

- **Threshold cannot carry false-hit safety alone.** Across three embedding
  models, answer-changing edits (negations, scope clauses) scored *above*
  much of the safe-paraphrase band; a cosine threshold high enough to
  suppress them (≥0.95 on MiniLM) also rejects most legitimate paraphrases.
  The content guard defends the token families it covers; entity swaps
  outside the guard lexicon (password→username) remain rate-limited by
  threshold only, and that residual is measured, not hidden.
- **The guard is lexical.** Compounding paraphrase drift ("individuals can no
  longer…" vs "users now reset…") is out of scope; embeddings + policy gates
  carry that load imperfectly.
- **Judge is a weak oracle.** LLM-judged reuse equivalence was graded by the
  same model family that generated the answers; treat judge scores as
  supporting evidence, not ground truth.
- **Workload domain.** E-commerce support; cross-domain generalization is
  unmeasured. Per-user personalization ("my last order") is out of scope in
  the workload; tenant isolation covers the multi-tenant case today.
- **File-store index hydration.** On restart, the similarity index hydrates
  from persisted embeddings (O(entries × dim) memory). Entries stored by a
  different embedding model have mismatched dimensions and are treated as
  non-comparable until re-stored — documented, not silently wrong.
- The single-process HTTP server exists for demo/dev use; production hosting
  is deliberately out of scope for cache-engine correctness.
- Provider path is non-streaming, single-turn; conversation-context keying
  (multi-turn) is future work.

## License

Apache-2.0. Vendored components: doctest (MIT), nlohmann/json (MIT).
