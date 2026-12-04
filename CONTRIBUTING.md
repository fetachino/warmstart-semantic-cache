# Contributing to Warmstart

## Development setup

The reference toolchain is GCC 13 / CMake 3.16+ (Linux or WSL2). The core
engine has no third-party runtime dependencies beyond libcurl (only used by
the network providers); tests vendor doctest and nlohmann/json.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/warmstart-tests          # 680+ assertions, deterministic
```

Sanitizer builds (recommended before opening a PR):

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DWARMSTART_SANITIZE=ON
cmake --build build-asan -j && ./build-asan/warmstart-tests

cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Debug -DWARMSTART_TSAN=ON -DCMAKE_CXX_COMPILER=clang++
cmake --build build-tsan -j && ./build-tsan/warmstart-tests
```

## Code style

- C++17, no exceptions at API boundaries of the engine (providers may throw;
  the completer and HTTP layer convert to errors).
- Threads: the similarity index is guarded by a shared mutex; write operations
  additionally take the engine write lock. Keep lookups free of exclusive
  locks.
- All new subsystem primary interfaces go in `include/warmstart/`,
  implementations in the matching `src/` subdirectory:

  | subsystem        | include                    | src                        |
  |------------------|----------------------------|----------------------------|
  | core types/keys  | `types.hpp`, `cache_key.hpp` | `*.cpp`                  |
  | embeddings       | `embedding.hpp` + backend hdr | `src/embedding/`        |
  | storage          | `storage.hpp`              | `src/storage/`             |
  | policy           | `policy.hpp`               | `policy.cpp`               |
  | inference        | `inference_provider.hpp`   | `src/adapters/`            |

## Tests

Every behavioral change needs a test in `tests/`. Policy/net changes also
need a case proving the workload labels remain honest. Slow network paths
(outside unit tests) use the probe/retry adapters, not `sleep`.

## Benchmarks as evidence

Changes to policy, thresholds, or the engine should be accompanied by a
regeneration of the affected benchmark artifacts:

```sh
python3 scripts/generate_workload.py benchmarks/workload.json
bash scripts/run_all_benchmarks.sh      # serialized: >1h on a shared GPU
```

Do not report cache hits, latency, or cost savings you have not measured on
a real provider (hashed-ngram runs are the documented offline mode).
See `docs/BENCHMARKS.md`.

## Commit convention

Conventional commits scoped to the subsystem, e.g.:

- `feat(cache): add prefix-scoped invalidation`
- `fix(storage): truncate wal tail on half-line reads`
- `test(policy): content guard negation families`
- `perf(bench): prune candidate scan with dot-bound early exit`
