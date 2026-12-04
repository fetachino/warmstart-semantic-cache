// Warmstart - inference provider interface and the request path that wraps
// it with the cache.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "warmstart/types.hpp"

namespace warmstart {

// An LLM completion provider. Implementations produce a response for a
// request; the CachedCompleter decides whether the provider is actually
// invoked.
class IInferenceProvider {
 public:
  virtual ~IInferenceProvider() = default;

  struct Completion {
    std::string text;
    std::int64_t latency_us = 0;   // measured wall time of the provider call
    std::string provider_name;
  };

  virtual Completion complete(const CacheRequest& req) = 0;
  virtual const char* name() const = 0;
};

// Deterministic mock provider for tests only: returns a stable response
// derived from the prompt and simulates inference latency so cache-vs-miss
// latency differences are measurable in tests. NOT used for reported
// benchmark numbers.
class MockInferenceProvider : public IInferenceProvider {
 public:
  explicit MockInferenceProvider(int simulated_latency_ms = 0)
      : simulated_latency_ms_(simulated_latency_ms) {}

  Completion complete(const CacheRequest& req) override;
  const char* name() const override { return "mock"; }

 private:
  int simulated_latency_ms_;
};

using InferenceProviderPtr = std::unique_ptr<IInferenceProvider>;

}  // namespace warmstart
