// Warmstart - cached completion path with single-flight stampede control.
#pragma once

#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "warmstart/cache_engine.hpp"
#include "warmstart/inference_provider.hpp"

namespace warmstart {

// What the completer did for one request.
struct CompletionOutcome {
  LookupStatus cache_status = LookupStatus::Miss;  // final classification
  std::string text;
  double similarity = 0.0;
  RejectionReason rejection = RejectionReason::None;
  std::int64_t total_latency_us = 0;       // end-to-end for this request
  std::int64_t provider_latency_us = 0;    // 0 when served from cache
  std::int64_t lookup_latency_us = 0;
  bool served_from_cache = false;
  std::string provider_name;
  bool deduplicated = false;  // another thread was already fetching this key
};

// Wraps an IInferenceProvider with the cache engine:
//   lookup -> hit: return cached response
//   miss: invoke provider once per key (single-flight), store, return.
class CachedCompleter {
 public:
  CachedCompleter(CacheEngine& engine, IInferenceProvider& provider)
      : engine_(engine), provider_(provider) {}

  CompletionOutcome complete(const CacheRequest& req);

  CacheEngine& engine() { return engine_; }

 private:
  CacheEngine& engine_;
  IInferenceProvider& provider_;

  // Single-flight state: the first miss for a key calls the provider while
  // other misses for the same key wait for it.
  struct InFlight {
    std::condition_variable cv;
    bool done = false;
    IInferenceProvider::Completion completion;
    bool leader = false;
  };
  std::mutex inflight_mutex_;
  std::map<std::string, std::shared_ptr<InFlight>> inflight_;
};

}  // namespace warmstart
