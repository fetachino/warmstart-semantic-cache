#include "warmstart/json_util.hpp"

#include "warmstart/types.hpp"

namespace warmstart {

nlohmann::json entry_to_json(const CacheEntry& e, bool include_embedding) {
  nlohmann::json j;
  j["key"] = e.key;
  j["response"] = e.response;
  j["request_prompt"] = e.request_prompt;
  j["model"] = e.model;
  j["prompt_version"] = e.prompt_version;
  j["namespace_id"] = e.namespace_id;
  j["tenant_id"] = e.tenant_id;
  j["params"] = {{"temperature", e.params.temperature}, {"top_p", e.params.top_p},
                 {"max_tokens", e.params.max_tokens}};
  j["created_at_ms"] = e.created_at_ms;
  j["expires_at_ms"] = e.expires_at_ms;
  j["version"] = e.version;
  j["hits"] = e.hits;
  if (include_embedding) {
    j["embedding"] = e.embedding;
  }
  return j;
}

CacheEntry entry_from_json(const nlohmann::json& j) {
  CacheEntry e;
  e.key = j.at("key").get<std::string>();
  e.response = j.value("response", std::string());
  e.request_prompt = j.value("request_prompt", std::string());
  e.model = j.value("model", std::string());
  e.prompt_version = j.value("prompt_version", std::string());
  e.namespace_id = j.value("namespace_id", std::string());
  e.tenant_id = j.value("tenant_id", std::string());
  if (j.contains("params")) {
    const auto& p = j.at("params");
    e.params.temperature = p.value("temperature", 0.7);
    e.params.top_p = p.value("top_p", 1.0);
    e.params.max_tokens = p.value("max_tokens", 1024);
  }
  e.created_at_ms = j.value("created_at_ms", std::int64_t(0));
  e.expires_at_ms = j.value("expires_at_ms", std::int64_t(0));
  e.version = j.value("version", std::uint64_t(1));
  e.hits = j.value("hits", std::uint64_t(0));
  if (j.contains("embedding")) {
    for (const auto& v : j.at("embedding")) {
      e.embedding.push_back(static_cast<float>(v.get<double>()));
    }
  }
  return e;
}

nlohmann::json request_to_json(const CacheRequest& r) {
  nlohmann::json j;
  j["prompt"] = r.prompt;
  j["model"] = r.model;
  j["prompt_version"] = r.prompt_version;
  j["namespace_id"] = r.namespace_id;
  j["tenant_id"] = r.tenant_id;
  j["params"] = {{"temperature", r.params.temperature}, {"top_p", r.params.top_p},
                 {"max_tokens", r.params.max_tokens}};
  return j;
}

CacheRequest request_from_json(const nlohmann::json& j) {
  CacheRequest r;
  r.prompt = j.value("prompt", std::string());
  r.model = j.value("model", std::string());
  r.prompt_version = j.value("prompt_version", std::string());
  r.namespace_id = j.value("namespace_id", std::string());
  r.tenant_id = j.value("tenant_id", std::string());
  if (j.contains("params")) {
    const auto& p = j.at("params");
    r.params.temperature = p.value("temperature", 0.7);
    r.params.top_p = p.value("top_p", 1.0);
    r.params.max_tokens = p.value("max_tokens", 1024);
  }
  return r;
}

nlohmann::json metrics_to_json(const MetricsSnapshot& m, const LatencySummary* latency) {
  nlohmann::json j;
  j["lookups"] = m.lookups;
  j["exact_hits"] = m.exact_hits;
  j["semantic_hits"] = m.semantic_hits;
  j["misses"] = m.misses;
  j["unsafe_rejections"] = m.unsafe_rejections;
  j["stores"] = m.stores;
  j["store_updates"] = m.store_updates;
  j["evictions"] = m.evictions;
  j["expirations"] = m.expirations;
  j["invalidations"] = m.invalidations;
  j["embedding_calls"] = m.embedding_calls;
  j["hit_rate"] = m.hit_rate();
  if (latency) {
    j["lookup_latency_us"] = {
        {"p50", latency->p50_us}, {"p95", latency->p95_us},
        {"p99", latency->p99_us}, {"mean", latency->mean_us},
        {"samples", latency->samples}};
  }
  return j;
}

}  // namespace warmstart
