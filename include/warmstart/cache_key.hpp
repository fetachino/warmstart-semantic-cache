// Warmstart - metadata-aware canonical cache keys.
#pragma once

#include <string>

#include "warmstart/types.hpp"

namespace warmstart {

// Canonicalizes a prompt for exact matching: trims and collapses all
// internal runs of whitespace to single spaces.
std::string canonicalize_prompt(const std::string& prompt);

// Builds the exact-match key from all identity metadata:
// namespace, tenant, model, prompt version, generation params, prompt.
// Components are length-prefixed so no separator ambiguity is possible.
std::string make_cache_key(const CacheRequest& req);

}  // namespace warmstart
