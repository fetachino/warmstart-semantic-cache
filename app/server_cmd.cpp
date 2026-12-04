// `warmstart serve` - build the engine from config and run the HTTP API.
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>

#include "net/http_server.hpp"
#include "server/routes.hpp"
#include "warmstart/cached_completer.hpp"
#include "warmstart/config.hpp"
#include "warmstart/engine_factory.hpp"

namespace warmstart {

namespace {

std::string get_arg(int argc, char** argv, const std::string& name, const std::string& fallback) {
  for (int i = 0; i + 1 < argc; ++i) {
    if (name == argv[i]) return argv[i + 1];
  }
  return fallback;
}

bool has_flag(int argc, char** argv, const std::string& name) {
  for (int i = 0; i < argc; ++i) {
    if (name == argv[i]) return true;
  }
  return false;
}

}  // namespace

int run_serve(int argc, char** argv) {
  if (has_flag(argc, argv, "--help")) {
    std::printf("warmstart serve --config <config.json> [--port N]\n");
    return 0;
  }
  std::string config_path = get_arg(argc, argv, "--config", "config.json");
  Config config;
  try {
    config = Config::from_json_file(config_path);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  std::string port_arg = get_arg(argc, argv, "--port", "");
  if (!port_arg.empty()) config.server.port = std::stoi(port_arg);

  std::string error;
  auto engine = make_engine_from_config(config, &error);
  if (!engine) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return 1;
  }
  auto provider = make_provider_from_config(config, &error);
  if (!provider) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return 1;
  }

  CachedCompleter completer(*engine, *provider);
  ApiRoutes routes(*engine, completer, config);

  HttpServer server;
  server.set_handler([&routes](const HttpRequest& req) { return routes.handle(req); });
  if (!server.listen(config.server.port)) {
    std::fprintf(stderr, "error: cannot bind port %d\n", config.server.port);
    return 1;
  }
  std::printf(
      "warmstart serving on http://localhost:%d\n"
      "  embedding: %s\n  storage:   %s\n  llm:       %s\n"
      "  threshold: %.2f  ttl: %lld ms\n",
      server.port(), engine->embedding().name(), engine->store().name(), config.llm.model.c_str(),
      config.policy.semantic_threshold, static_cast<long long>(config.policy.ttl_ms));
  std::fflush(stdout);
  server.serve();
  return 0;
}

}  // namespace warmstart
