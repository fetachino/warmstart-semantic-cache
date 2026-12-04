#include "server/routes.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>

#include <nlohmann/json.hpp>

#include "warmstart/json_util.hpp"

namespace warmstart {

namespace fs = std::filesystem;

namespace {

std::string content_type_for(const std::string& path) {
  auto ext = fs::path(path).extension().string();
  if (ext == ".html") return "text/html; charset=utf-8";
  if (ext == ".js") return "application/javascript";
  if (ext == ".css") return "text/css";
  if (ext == ".png") return "image/png";
  if (ext == ".svg") return "image/svg+xml";
  if (ext == ".json") return "application/json";
  return "application/octet-stream";
}

std::string escape_json(const std::string& s) {
  return nlohmann::json(s).dump();
}

}  // namespace

HttpResponse ApiRoutes::handle(const HttpRequest& req) {
  if (req.path == "/health") {
    HttpResponse r;
    r.body = "{\"status\":\"ok\"}";
    return r;
  }
  if (req.path == "/api/complete" && req.method == "POST") return api_complete(req);
  if (req.path == "/api/metrics") return api_metrics();
  if (req.path == "/api/entries") return api_entries();
  if (req.path == "/api/invalidate" && req.method == "POST") return api_invalidate(req);
  if (req.method == "GET") {
    return static_file(req.path == "/" ? "/index.html" : req.path);
  }
  HttpResponse r;
  r.status = 404;
  r.body = "{\"error\":\"not found\"}";
  return r;
}

HttpResponse ApiRoutes::api_complete(const HttpRequest& req) {
  HttpResponse r;
  try {
    auto j = nlohmann::json::parse(req.body);
    CacheRequest creq = request_from_json(j);
    if (creq.prompt.empty()) {
      r.status = 400;
      r.body = "{\"error\":\"prompt is required\"}";
      return r;
    }
    if (creq.model.empty()) creq.model = config_.llm.model;
    if (creq.namespace_id.empty()) creq.namespace_id = "default";
    if (creq.tenant_id.empty()) creq.tenant_id = "default";
    if (creq.prompt_version.empty()) creq.prompt_version = "v1";

    auto outcome = completer_.complete(creq);
    nlohmann::json out;
    out["cache_status"] = lookup_status_name(outcome.cache_status);
    out["served_from_cache"] = outcome.served_from_cache;
    out["similarity"] = outcome.similarity;
    out["rejection_reason"] = rejection_reason_name(outcome.rejection);
    out["total_latency_us"] = outcome.total_latency_us;
    out["provider_latency_us"] = outcome.provider_latency_us;
    out["lookup_latency_us"] = outcome.lookup_latency_us;
    out["provider"] = outcome.provider_name;
    out["deduplicated"] = outcome.deduplicated;
    out["response"] = outcome.text;
    out["request"] = request_to_json(creq);
    r.body = out.dump();
  } catch (const std::exception& e) {
    r.status = 400;
    r.body = std::string("{\"error\":\"") + escape_json(e.what()) + "\"}";
  }
  return r;
}

HttpResponse ApiRoutes::api_metrics() {
  HttpResponse r;
  auto m = engine_.metrics_snapshot();
  auto lat = engine_.lookup_latency_summary();
  auto j = metrics_to_json(m, &lat);
  j["cache_size"] = engine_.size();
  r.body = j.dump();
  return r;
}

HttpResponse ApiRoutes::api_entries() {
  HttpResponse r;
  nlohmann::json arr = nlohmann::json::array();
  auto infos = engine_.list_entries();
  std::int64_t now = CacheEngine::now_ms();
  for (const auto& e : infos) {
    nlohmann::json je;
    je["key"] = e.key;
    je["model"] = e.model;
    je["prompt_version"] = e.prompt_version;
    je["namespace_id"] = e.namespace_id;
    je["tenant_id"] = e.tenant_id;
    je["created_at_ms"] = e.created_at_ms;
    je["expires_at_ms"] = e.expires_at_ms;
    je["expired"] = e.expires_at_ms <= now;
    je["hits"] = e.hits;
    arr.push_back(je);
  }
  r.body = arr.dump();
  return r;
}

HttpResponse ApiRoutes::api_invalidate(const HttpRequest& req) {
  HttpResponse r;
  try {
    auto j = nlohmann::json::parse(req.body);
    std::string scope = j.value("scope", std::string());
    std::size_t removed = 0;
    if (scope == "namespace") removed = engine_.invalidate_namespace(j.value("namespace_id", "default"));
    else if (scope == "tenant") removed = engine_.invalidate_tenant(j.value("namespace_id", "default"), j.value("tenant_id", "default"));
    else if (scope == "model") removed = engine_.invalidate_model(j.value("model", std::string()));
    else if (scope == "all") removed = engine_.invalidate_all();
    else {
      r.status = 400;
      r.body = "{\"error\":\"scope must be namespace|tenant|model|all\"}";
      return r;
    }
    r.body = nlohmann::json{{"removed", removed}}.dump();
  } catch (const std::exception& e) {
    r.status = 400;
    r.body = std::string("{\"error\":\"") + escape_json(e.what()) + "\"}";
  }
  return r;
}

HttpResponse ApiRoutes::static_file(const std::string& url_path) {
  HttpResponse r;
  // Resolve under the configured static dir; reject traversal.
  fs::path root = fs::absolute(config_.server.static_dir);
  std::string rel = url_path;
  if (!rel.empty() && rel.front() == '/') rel.erase(0, 1);
  fs::path target = fs::weakly_canonical(root / rel);
  if (target.string().rfind(root.string(), 0) != 0) {
    r.status = 403;
    r.body = "{\"error\":\"forbidden\"}";
    return r;
  }
  std::ifstream in(target, std::ios::binary);
  if (!in) {
    r.status = 404;
    r.body = "{\"error\":\"not found\"}";
    return r;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  r.body = ss.str();
  r.content_type = content_type_for(target.string());
  return r;
}

}  // namespace warmstart
