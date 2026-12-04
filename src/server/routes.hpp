// Warmstart - HTTP routes wiring the engine into the API + dashboard.
#pragma once

#include <memory>

#include "warmstart/cache_engine.hpp"
#include "warmstart/cached_completer.hpp"
#include "warmstart/config.hpp"
#include "net/http_server.hpp"

namespace warmstart {

class ApiRoutes {
 public:
  ApiRoutes(CacheEngine& engine, CachedCompleter& completer, const Config& config)
      : engine_(engine), completer_(completer), config_(config) {}

  HttpResponse handle(const HttpRequest& req);

 private:
  HttpResponse api_complete(const HttpRequest& req);
  HttpResponse api_metrics();
  HttpResponse api_entries();
  HttpResponse api_invalidate(const HttpRequest& req);
  HttpResponse static_file(const std::string& path);

  CacheEngine& engine_;
  CachedCompleter& completer_;
  const Config& config_;
};

}  // namespace warmstart
