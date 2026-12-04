// Shared test fixtures.
#pragma once

#include <doctest.h>

#include <memory>
#include <string>

#include "warmstart/cache_engine.hpp"
#include "warmstart/hashed_ngram.hpp"
#include "warmstart/storage.hpp"

namespace warmstart {
namespace test {

inline CacheRequest make_request(const std::string& prompt, const std::string& model = "m1",
                                 const std::string& prompt_version = "v1",
                                 const std::string& ns = "ns1", const std::string& tenant = "t1",
                                 GenerationParams params = {0.3, 1.0, 512}) {
  CacheRequest req;
  req.prompt = prompt;
  req.model = model;
  req.prompt_version = prompt_version;
  req.namespace_id = ns;
  req.tenant_id = tenant;
  req.params = params;
  return req;
}

// Builds an engine with the built-in hashed n-gram embedding and a memory
// store, with a small threshold for lexical-model behavior in tests.
struct EngineBundle {
  std::unique_ptr<CacheEngine> engine;
};

inline std::unique_ptr<CacheEngine> make_engine(double threshold = 0.90,
                                                std::size_t max_entries = 1000,
                                                std::int64_t ttl_ms = 60'000) {
  EngineOptions options;
  options.policy.semantic_threshold = threshold;
  options.policy.ttl_ms = ttl_ms;
  options.policy.max_entries = max_entries;
  options.embedding = std::make_unique<HashedNGramEmbedding>();
  options.store = make_memory_store(max_entries);
  return std::make_unique<CacheEngine>(std::move(options));
}

}  // namespace test
}  // namespace warmstart
