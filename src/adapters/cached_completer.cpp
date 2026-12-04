#include "warmstart/cached_completer.hpp"

#include <chrono>

#include "warmstart/cache_key.hpp"

namespace warmstart {

CompletionOutcome CachedCompleter::complete(const CacheRequest& req) {
  CompletionOutcome outcome;
  auto t0 = std::chrono::steady_clock::now();

  auto lookup = engine_.lookup(req);
  outcome.cache_status = lookup.status;
  outcome.similarity = lookup.similarity;
  outcome.rejection = lookup.rejection;
  outcome.lookup_latency_us = lookup.lookup_duration_us;

  if (lookup.status == LookupStatus::ExactHit || lookup.status == LookupStatus::SemanticHit) {
    outcome.text = lookup.entry->response;
    outcome.served_from_cache = true;
    outcome.provider_name = "cache";
    auto t1 = std::chrono::steady_clock::now();
    outcome.total_latency_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    return outcome;
  }

  // Miss (or unsafe rejection): fetch from provider, single-flight per key
  // so a stampede of identical misses triggers one provider call.
  const std::string key = make_cache_key(req);
  std::shared_ptr<InFlight> flight;
  bool leader = false;
  {
    std::lock_guard<std::mutex> lock(inflight_mutex_);
    auto it = inflight_.find(key);
    if (it == inflight_.end()) {
      flight = std::make_shared<InFlight>();
      flight->leader = true;
      leader = true;
      inflight_.emplace(key, flight);
    } else {
      flight = it->second;
    }
  }

  if (leader) {
    flight->completion = provider_.complete(req);
    std::lock_guard<std::mutex> lock(inflight_mutex_);
    flight->done = true;
    inflight_.erase(key);
    flight->cv.notify_all();
  } else {
    outcome.deduplicated = true;
    std::unique_lock<std::mutex> lock(inflight_mutex_);
    flight->cv.wait(lock, [&] { return flight->done; });
  }

  outcome.provider_latency_us = flight->completion.latency_us;
  outcome.text = flight->completion.text;
  outcome.provider_name = flight->completion.provider_name;

  if (leader) {
    engine_.store(req, outcome.text, &lookup.query_embedding);
  }

  auto t1 = std::chrono::steady_clock::now();
  outcome.total_latency_us =
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
  return outcome;
}

}  // namespace warmstart
