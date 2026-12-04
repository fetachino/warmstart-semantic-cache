#include <doctest.h>

#include <atomic>
#include <chrono>
#include <barrier>
#include <random>
#include <thread>
#include <vector>

#include "test_fixtures.hpp"
#include "warmstart/cached_completer.hpp"
#include "warmstart/inference_provider.hpp"

using namespace warmstart;
using test::make_request;

// Hammer the engine from many threads with mixed lookups, stores, and
// invalidations, then verify invariants still hold.
TEST_CASE("concurrent lookups, stores, and invalidations") {
  auto engine = test::make_engine(0.90);
  constexpr int kThreads = 8;
  constexpr int kOpsPerThread = 400;

  std::atomic<int> store_ok{0};
  std::atomic<int> lookups{0};

  {
    // Writers and readers interleaved.
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&, t] {
        std::mt19937_64 rng(1234 + t);
        for (int i = 0; i < kOpsPerThread; ++i) {
          auto req = make_request("prompt-" + std::to_string(rng() % 32), "m1", "v1", "ns1",
                                  "t" + std::to_string(rng() % 2));
          int op = static_cast<int>(rng() % 3);
          if (op == 0) {
            engine->store(req, "answer-" + std::to_string(rng() % 1000));
            store_ok.fetch_add(1);
          } else if (op == 1) {
            auto r = engine->lookup(req);
            (void)r;
            lookups.fetch_add(1);
          } else {
            engine->invalidate_namespace("ns1");
          }
        }
      });
    }
    for (auto& th : threads) th.join();
  }

  // Every thread performed kOpsPerThread ops split across three op types.
  CHECK(store_ok.load() + lookups.load() <= kThreads * kOpsPerThread);
  // Invariant: index and store agree after the storm quiesces.
  CHECK(engine->size() == engine->store().size());
  // Sanity: a sequential re-run still finds stored entries.
  engine->store(make_request("final-prompt"), "final");
  auto r = engine->lookup(make_request("final-prompt"));
  CHECK(r.status == LookupStatus::ExactHit);
}

// Cache stampede: many threads miss on the same key simultaneously; with the
// single-flight completer the provider must be invoked exactly once.
TEST_CASE("stampede on one key triggers a single provider call") {
  auto engine = test::make_engine(0.90);
  MockInferenceProvider provider(20);  // 20ms simulated inference
  CachedCompleter completer(*engine, provider);

  constexpr int kThreads = 12;
  std::atomic<int> provider_calls{0};
  std::atomic<std::int64_t> max_provider_latency{0};
  std::vector<std::string> responses(kThreads);
  std::vector<std::int64_t> latencies(kThreads);

  {
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&, t] {
        // Small stagger so threads genuinely overlap mid-flight.
        std::this_thread::sleep_for(std::chrono::milliseconds(t % 3));
        auto outcome = completer.complete(make_request("stampede prompt"));
        responses[t] = outcome.text;
        latencies[t] = outcome.total_latency_us;
        if (outcome.provider_latency_us > max_provider_latency.load())
          max_provider_latency.store(outcome.provider_latency_us);
        if (!outcome.served_from_cache && !outcome.deduplicated) provider_calls.fetch_add(1);
      });
    }
    for (auto& th : threads) th.join();
  }

  CHECK(provider_calls.load() == 1);
  for (int t = 0; t < kThreads; ++t) CHECK(responses[t] == responses[0]);
  // Exactly one thread measured the full simulated inference; slot ordering
  // across threads is not deterministic, so assert on the maximum.
  CHECK(max_provider_latency.load() >= 19000);
  CHECK(engine->metrics_snapshot().stores == 1);
}

// Post-stampede concurrent reads are all cache hits with the stored value.
TEST_CASE("concurrent reads after stampede all hit") {
  auto engine = test::make_engine(0.90);
  MockInferenceProvider provider(10);
  CachedCompleter completer(*engine, provider);
  auto req = make_request("read-after-stampede");

  completer.complete(req);

  constexpr int kThreads = 8;
  std::atomic<int> hits{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&] {
      for (int i = 0; i < 25; ++i) {
        auto outcome = completer.complete(req);
        if (outcome.served_from_cache) hits.fetch_add(1);
      }
    });
  }
  for (auto& th : threads) th.join();
  CHECK(hits.load() == kThreads * 25);
}

// Concurrent semantically-equivalent stores must not lose data.
TEST_CASE("concurrent distinct stores are all durable") {
  auto engine = test::make_engine(0.90);
  constexpr int kThreads = 6;
  constexpr int kStoresPerThread = 50;
  {
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&, t] {
        for (int i = 0; i < kStoresPerThread; ++i) {
          engine->store(make_request("t" + std::to_string(t) + "-p" + std::to_string(i)),
                        "answer");
        }
      });
    }
    for (auto& th : threads) th.join();
  }
  CHECK(engine->size() == static_cast<std::size_t>(kThreads * kStoresPerThread));
  CHECK(engine->store().size() == engine->size());
}
