// Warmstart - builds a CacheEngine from a Config, constructing the
// embedding provider and storage backend named in the config.
#pragma once

#include <memory>
#include <string>

#include "warmstart/cache_engine.hpp"
#include "warmstart/config.hpp"
#include "warmstart/inference_provider.hpp"

namespace warmstart {

// Returns nullptr and sets `error` if the configured embedding provider
// cannot be reached/constructed.
std::unique_ptr<CacheEngine> make_engine_from_config(const Config& config, std::string* error);

// Same for the LLM inference provider.
InferenceProviderPtr make_provider_from_config(const Config& config, std::string* error);

}  // namespace warmstart
