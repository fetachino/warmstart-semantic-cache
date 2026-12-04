#include "warmstart/config.hpp"

#include <fstream>
#include <sstream>

#include <nlohmann/json.hpp>

namespace warmstart {

namespace {

void apply_policy_json(const nlohmann::json& j, CachePolicy& p) {
  if (j.contains("semantic_threshold")) p.semantic_threshold = j.at("semantic_threshold").get<double>();
  if (j.contains("enable_semantic")) p.enable_semantic = j.at("enable_semantic").get<bool>();
  if (j.contains("ttl_ms")) p.ttl_ms = j.at("ttl_ms").get<std::int64_t>();
  if (j.contains("max_entries")) p.max_entries = j.at("max_entries").get<std::size_t>();
  if (j.contains("require_same_model")) p.require_same_model = j.at("require_same_model").get<bool>();
  if (j.contains("require_same_prompt_version"))
    p.require_same_prompt_version = j.at("require_same_prompt_version").get<bool>();
  if (j.contains("require_same_tenant")) p.require_same_tenant = j.at("require_same_tenant").get<bool>();
  if (j.contains("require_same_namespace"))
    p.require_same_namespace = j.at("require_same_namespace").get<bool>();
  if (j.contains("content_guard")) p.content_guard = j.at("content_guard").get<bool>();
  if (j.contains("param_tolerance")) {
    const auto& t = j.at("param_tolerance");
    if (t.contains("max_temperature_delta"))
      p.param_tolerance.max_temperature_delta = t.at("max_temperature_delta").get<double>();
    if (t.contains("max_top_p_delta"))
      p.param_tolerance.max_top_p_delta = t.at("max_top_p_delta").get<double>();
    if (t.contains("allow_max_tokens_delta"))
      p.param_tolerance.allow_max_tokens_delta = t.at("allow_max_tokens_delta").get<bool>();
  }
}

nlohmann::json policy_to_json(const CachePolicy& p) {
  nlohmann::json j;
  j["semantic_threshold"] = p.semantic_threshold;
  j["enable_semantic"] = p.enable_semantic;
  j["ttl_ms"] = p.ttl_ms;
  j["max_entries"] = p.max_entries;
  j["require_same_model"] = p.require_same_model;
  j["require_same_prompt_version"] = p.require_same_prompt_version;
  j["require_same_tenant"] = p.require_same_tenant;
  j["require_same_namespace"] = p.require_same_namespace;
  j["content_guard"] = p.content_guard;
  j["param_tolerance"] = {
      {"max_temperature_delta", p.param_tolerance.max_temperature_delta},
      {"max_top_p_delta", p.param_tolerance.max_top_p_delta},
      {"allow_max_tokens_delta", p.param_tolerance.allow_max_tokens_delta}};
  return j;
}

}  // namespace

Config Config::from_json_string(const std::string& json) {
  auto j = nlohmann::json::parse(json);
  Config c;
  if (j.contains("embedding")) {
    const auto& e = j.at("embedding");
    c.embedding.provider = e.value("provider", c.embedding.provider);
    c.embedding.dim = e.value("dim", c.embedding.dim);
    c.embedding.ngram_min = e.value("ngram_min", c.embedding.ngram_min);
    c.embedding.ngram_max = e.value("ngram_max", c.embedding.ngram_max);
    c.embedding.base_url = e.value("base_url", std::string());
    c.embedding.model = e.value("model", std::string());
    c.embedding.timeout_ms = e.value("timeout_ms", c.embedding.timeout_ms);
    c.embedding.api_key = e.value("api_key", std::string());
  }
  if (j.contains("storage")) {
    const auto& s = j.at("storage");
    c.storage.backend = s.value("backend", c.storage.backend);
    c.storage.path = s.value("path", std::string());
    c.storage.max_entries = s.value("max_entries", c.storage.max_entries);
    c.storage.fsync = s.value("fsync", c.storage.fsync);
  }
  if (j.contains("server")) {
    const auto& s = j.at("server");
    c.server.port = s.value("port", c.server.port);
    c.server.static_dir = s.value("static_dir", c.server.static_dir);
  }
  if (j.contains("llm")) {
    const auto& l = j.at("llm");
    c.llm.base_url = l.value("base_url", std::string());
    c.llm.model = l.value("model", std::string());
    c.llm.timeout_ms = l.value("timeout_ms", c.llm.timeout_ms);
    c.llm.api_key = l.value("api_key", std::string());
  }
  if (j.contains("policy")) apply_policy_json(j.at("policy"), c.policy);
  return c;
}

Config Config::from_json_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open config file: " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  return from_json_string(ss.str());
}

std::string Config::to_json_string() const {
  nlohmann::json j;
  j["embedding"] = {{"provider", embedding.provider},
                    {"dim", embedding.dim},
                    {"ngram_min", embedding.ngram_min},
                    {"ngram_max", embedding.ngram_max},
                    {"base_url", embedding.base_url},
                    {"model", embedding.model},
                    {"timeout_ms", embedding.timeout_ms}};
  j["storage"] = {{"backend", storage.backend},
                  {"path", storage.path},
                  {"max_entries", storage.max_entries},
                  {"fsync", storage.fsync}};
  j["server"] = {{"port", server.port}, {"static_dir", server.static_dir}};
  j["llm"] = {{"base_url", llm.base_url},
              {"model", llm.model},
              {"timeout_ms", llm.timeout_ms}};
  j["policy"] = policy_to_json(policy);
  return j.dump(2);
}

}  // namespace warmstart
