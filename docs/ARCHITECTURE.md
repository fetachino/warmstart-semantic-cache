# Warmstart Architecture

## Data flow of one request

```
Client
  │  CacheRequest{prompt, model, prompt_version, namespace, tenant, params}
  ▼
CachedCompleter                      ── src/adapters/cached_completer.cpp
  │ lookup(req)
  ▼
CacheEngine                          ── src/cache_engine.cpp
  │ 1. make_cache_key()              ── src/cache_key.cpp   (sha256 over
  │    exact probe in similarity index    length-prefixed metadata +
  │                                       canonicalized prompt)
  │ 2. miss → embed(prompt)          ── embedding provider
  │ 3. scan index, dot-product       ── (cosine over L2-normalized vectors)
  │ 4. policy gates per candidate    ── src/policy.cpp
  │      namespace/tenant/model/version → content guard → params → threshold
  ▼
LookupStatus: EXACT | SEMANTIC | UNSAFE_REJECTED | MISS
  │
  ├ hit ──────────────► return stored response (0 provider calls)
  └ miss/rejected ────► ICacheStore.get/put  + provider.complete()
                        (one provider call per running key, single-flight:
                         semantically identical concurrent misses elect one
                         leader, deduplicated followers wait on its result)
                        store(req, response, embedding_reused_from_lookup)
```

## Concurrency contracts

- `index_mutex_` (shared_mutex) guards the in-memory similarity index
  (key → embedding + gates metadata). Lookups take a **shared** lock across
  their candidate scan **and** the store payload reads, so a lookup can never
  return an entry that an invalidation already removed.
- `write_mutex_` serializes store/invalidate/purge/flush against each other,
  which keeps the index and the backing store in agreement at operation
  boundaries under concurrent writers.
- The backing `ICacheStore` implementations lock internally.
- `CachedCompleter`'s single-flight map uses its own mutex + condition
  variable; leadership is per canonical key.

## Storage backends (`src/storage/`)

| backend | file_store semantics                              |
|---------|---------------------------------------------------|
| memory  | LRU eviction at write                              |
| file    | JSONL snapshot (atomic rename) + append-only WAL; every `put` is durable before it returns (fsync when enabled) |

FileStore recovery: load snapshot → replay valid WAL lines → on a torn/corrupt
tail, truncate the corrupt bytes, keep and continue operating rest of the
state; stats (replayed ops, truncated bytes) surface through `FileStoreStats`.

## Embedding providers

| provider        | network        | determinism  | semantic breadth |
|-----------------|----------------|--------------|------------------|
| hashed_ngram    | none (offline) | perfect      | lexical/subword  |
| openai_compat   | any /v1/embeddings endpoint (Ollama, vLLM, OpenAI) | per model | transformer-quality |

Vectors are L2-normalized at the provider boundary so the scan reduces to a
dot product. The lookup result carries its query embedding so a miss-then-store
cycle embeds once per request instead of twice.

## The policy file (`src/policy.cpp`)

Numeric-only gates for production reuse decisions require reflexivity beyond a
scalar score. This repo earns its false-hit claims with two layers: metadata
gates, then a deterministic content guard intercepting negation/scope/risk
token mismatches. The guard is opt-in, pure, and unit-tested — it does not
claim to be a general answer-equivalence oracle (see README Limitations).

## Why these files exist

- `sha256.cpp` — vendored two-function SHA-256 so keys survive cross-platform
  without OpenSSL; measured <2 µs for typical metadata payloads.
- `metrics.cpp` — counters atomics; latencies in a mutex-guarded reservoir
  (bounded memory under stress) for percentile queries.
- `engine_factory.cpp` — the only place that knows about concrete
  embedding/storage implementations; the engine stays dependency-inverted.
- `net/http_server.cpp`, `server/routes.cpp` — dependency-free HTTP/1.1
  (POSIX sockets, thread-per-connection) exclusively for local API + dashboard.
