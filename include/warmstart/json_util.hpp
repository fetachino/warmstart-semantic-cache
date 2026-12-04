// Warmstart - small JSON helpers shared across the project.
#pragma once

#include <string>

#include <nlohmann/json.hpp>

#include "warmstart/metrics.hpp"
#include "warmstart/types.hpp"

namespace warmstart {

nlohmann::json entry_to_json(const CacheEntry& e, bool include_embedding);
CacheEntry entry_from_json(const nlohmann::json& j);

nlohmann::json request_to_json(const CacheRequest& r);
CacheRequest request_from_json(const nlohmann::json& j);

nlohmann::json metrics_to_json(const MetricsSnapshot& m,
                               const LatencySummary* latency);

}  // namespace warmstart
