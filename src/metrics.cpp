#include "warmstart/metrics.hpp"

#include <mutex>

namespace warmstart {

void Metrics::record_lookup(LookupStatus status, std::int64_t duration_us) {
  lookups_.fetch_add(1, std::memory_order_relaxed);
  switch (status) {
    case LookupStatus::ExactHit: exact_hits_.fetch_add(1, std::memory_order_relaxed); break;
    case LookupStatus::SemanticHit: semantic_hits_.fetch_add(1, std::memory_order_relaxed); break;
    case LookupStatus::Miss: misses_.fetch_add(1, std::memory_order_relaxed); break;
    case LookupStatus::UnsafeRejected: unsafe_rejections_.fetch_add(1, std::memory_order_relaxed); break;
  }
  record_lookup_latency(duration_us);
}

void Metrics::record_store(bool update) {
  stores_.fetch_add(1, std::memory_order_relaxed);
  if (update) store_updates_.fetch_add(1, std::memory_order_relaxed);
}

void Metrics::record_eviction() { evictions_.fetch_add(1, std::memory_order_relaxed); }
void Metrics::record_expiration() { expirations_.fetch_add(1, std::memory_order_relaxed); }
void Metrics::record_invalidation() { invalidations_.fetch_add(1, std::memory_order_relaxed); }
void Metrics::record_embedding_call() { embedding_calls_.fetch_add(1, std::memory_order_relaxed); }

MetricsSnapshot Metrics::snapshot() const {
  MetricsSnapshot s;
  s.lookups = lookups_.load(std::memory_order_relaxed);
  s.exact_hits = exact_hits_.load(std::memory_order_relaxed);
  s.semantic_hits = semantic_hits_.load(std::memory_order_relaxed);
  s.misses = misses_.load(std::memory_order_relaxed);
  s.unsafe_rejections = unsafe_rejections_.load(std::memory_order_relaxed);
  s.stores = stores_.load(std::memory_order_relaxed);
  s.store_updates = store_updates_.load(std::memory_order_relaxed);
  s.evictions = evictions_.load(std::memory_order_relaxed);
  s.expirations = expirations_.load(std::memory_order_relaxed);
  s.invalidations = invalidations_.load(std::memory_order_relaxed);
  s.embedding_calls = embedding_calls_.load(std::memory_order_relaxed);
  return s;
}

void Metrics::record_lookup_latency(std::int64_t duration_us) {
  std::lock_guard<std::mutex> lock(latency_mutex_);
  if (latencies_.size() >= kMaxLatencySamples) {
    // Reservoir: replace a random slot to keep the sample unbiased-ish.
    latencies_[static_cast<std::size_t>(std::rand()) % latencies_.size()] = duration_us;
  } else {
    latencies_.push_back(duration_us);
  }
}

LatencySummary Metrics::lookup_latency_summary() const {
  std::vector<std::int64_t> copy;
  {
    std::lock_guard<std::mutex> lock(latency_mutex_);
    copy = latencies_;
  }
  LatencySummary s;
  if (copy.empty()) return s;
  std::sort(copy.begin(), copy.end());
  auto pct = [&](double p) {
    std::size_t idx = static_cast<std::size_t>(p * static_cast<double>(copy.size() - 1) + 0.5);
    return static_cast<double>(copy[idx]);
  };
  s.p50_us = pct(0.50);
  s.p95_us = pct(0.95);
  s.p99_us = pct(0.99);
  double sum = 0;
  for (auto v : copy) sum += static_cast<double>(v);
  s.mean_us = sum / static_cast<double>(copy.size());
  s.samples = copy.size();
  return s;
}

void Metrics::reset_latencies() {
  std::lock_guard<std::mutex> lock(latency_mutex_);
  latencies_.clear();
}

}  // namespace warmstart
