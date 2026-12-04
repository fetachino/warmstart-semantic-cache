// Warmstart - engine metrics.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

#include "warmstart/types.hpp"

namespace warmstart {

struct MetricsSnapshot {
  std::uint64_t lookups = 0;
  std::uint64_t exact_hits = 0;
  std::uint64_t semantic_hits = 0;
  std::uint64_t misses = 0;
  std::uint64_t unsafe_rejections = 0;  // lookups rejected by policy
  std::uint64_t stores = 0;
  std::uint64_t store_updates = 0;      // stores that replaced an existing key
  std::uint64_t evictions = 0;
  std::uint64_t expirations = 0;
  std::uint64_t invalidations = 0;
  std::uint64_t embedding_calls = 0;

  double hit_rate() const {
    std::uint64_t hits = exact_hits + semantic_hits;
    return lookups == 0 ? 0.0 : static_cast<double>(hits) / lookups;
  }
};

// Latency percentile summary in microseconds.
struct LatencySummary {
  double p50_us = 0.0;
  double p95_us = 0.0;
  double p99_us = 0.0;
  double mean_us = 0.0;
  std::size_t samples = 0;
};

// Thread-safe counters plus a bounded reservoir of lookup latencies
// for percentile computation.
class Metrics {
 public:
  void record_lookup(LookupStatus status, std::int64_t duration_us);
  void record_store(bool update);
  void record_eviction();
  void record_expiration();
  void record_invalidation();
  void record_embedding_call();

  MetricsSnapshot snapshot() const;

  void record_lookup_latency(std::int64_t duration_us);
  LatencySummary lookup_latency_summary() const;
  void reset_latencies();

 private:
  static constexpr std::size_t kMaxLatencySamples = 20000;

  std::atomic<std::uint64_t> lookups_{0};
  std::atomic<std::uint64_t> exact_hits_{0};
  std::atomic<std::uint64_t> semantic_hits_{0};
  std::atomic<std::uint64_t> misses_{0};
  std::atomic<std::uint64_t> unsafe_rejections_{0};
  std::atomic<std::uint64_t> stores_{0};
  std::atomic<std::uint64_t> store_updates_{0};
  std::atomic<std::uint64_t> evictions_{0};
  std::atomic<std::uint64_t> expirations_{0};
  std::atomic<std::uint64_t> invalidations_{0};
  std::atomic<std::uint64_t> embedding_calls_{0};

  // Latency reservoir guarded by an internal mutex.
  mutable std::mutex latency_mutex_;
  std::vector<std::int64_t> latencies_;
};

}  // namespace warmstart
