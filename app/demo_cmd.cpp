// `warmstart demo` - scripted end-to-end demonstration with measured
// latencies: cold request, exact repeat, semantic match, unsafe rejection,
// and the resulting metrics.
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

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

CacheRequest make_request(const Config& cfg, const std::string& prompt,
                          const std::string& prompt_version, const std::string& tenant) {
  CacheRequest req;
  req.prompt = prompt;
  req.model = cfg.llm.model;
  req.prompt_version = prompt_version;
  req.namespace_id = "support-bot";
  req.tenant_id = tenant;
  req.params = {0.3, 1.0, 64};
  return req;
}

double ms(std::int64_t us) { return static_cast<double>(us) / 1000.0; }

void print_step(const char* title, const CompletionOutcome& o, const std::string& prompt) {
  std::printf("\n[%s]\n", title);
  std::printf("  prompt:    \"%s\"\n", prompt.c_str());
  std::printf("  cache:     %s", lookup_status_name(o.cache_status));
  if (o.cache_status == LookupStatus::SemanticHit)
    std::printf(" (similarity %.3f)", o.similarity);
  if (o.cache_status == LookupStatus::UnsafeRejected)
    std::printf(" (%s, similarity %.3f)", rejection_reason_name(o.rejection), o.similarity);
  std::printf("\n");
  std::printf("  latency:   %.1f ms total", ms(o.total_latency_us));
  if (o.served_from_cache) {
    std::printf("  <- served from cache, 0 provider tokens\n");
  } else {
    std::printf("  (inference %.1f ms)\n", ms(o.provider_latency_us));
  }
  std::printf("  response:  \"%.60s%s\"\n", o.text.c_str(), o.text.size() > 60 ? "..." : "");
}

}  // namespace

int run_demo(int argc, char** argv) {
  std::string config_path = get_arg(argc, argv, "--config", "config.json");
  Config config;
  try {
    config = Config::from_json_file(config_path);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }

  // The demo is a cold-start story: point it at its own store directory and
  // clear it, unless the caller asks to keep prior state.
  if (get_arg(argc, argv, "--keep", "") != "true") {
    if (!config.storage.path.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(config.storage.path, ec);
    } else {
      config.storage.backend = "memory";
    }
  }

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

  std::printf("Warmstart demo - cache decision flow with measured latencies\n");
  if (!config.storage.path.empty()) {
    std::printf("  store dir: %s (cleared at demo start)\n", config.storage.path.c_str());
  }
  std::printf("  embedding: %s\n  storage:   %s\n  llm:       %s\n  threshold: %.2f\n",
              engine->embedding().name(), engine->store().name(), config.llm.model.c_str(),
              config.policy.semantic_threshold);

  // 1) Cold request: full inference.
  auto r1 = make_request(config, "How do I reset my password in the mobile app?", "v1", "acme");
  print_step("1. cold request - cache MISS, full inference", completer.complete(r1), r1.prompt);

  // 2) Byte-identical repeat: exact hit.
  print_step("2. repeated request - EXACT hit", completer.complete(r1), r1.prompt);

  // 3) Semantically equivalent rewording: semantic hit.
  auto r3 = make_request(
      config, "password reset instructions for the mobile application", "v1", "acme");
  print_step("3. reworded request - SEMANTIC hit", completer.complete(r3), r3.prompt);

  // 4) Similar wording, answer-changing edit: content guard rejects.
  auto r4 = make_request(
      config, "Why can't I reset my password in the mobile app?", "v1", "acme");
  print_step("4. negated variant - UNSAFE, rejected by content guard", completer.complete(r4),
             r4.prompt);

  // 5) Same wording, different tenant: unsafe, rejected (isolation).
  auto r5 = make_request(config, "How do I reset my password in the mobile app?", "v1", "globex");
  print_step("5. same wording, different tenant - UNSAFE, rejected", completer.complete(r5),
             r5.prompt);

  // 6) Unrelated request: miss + inference.
  auto r6 = make_request(config, "Can I export an invoice as a PDF?", "v1", "acme");
  print_step("6. unrelated request - MISS, full inference", completer.complete(r6), r6.prompt);

  // Metrics summary.
  auto m = engine->metrics_snapshot();
  auto lat = engine->lookup_latency_summary();
  std::printf("\n[metrics]\n");
  std::printf("  lookups %llu  exact hits %llu  semantic hits %llu  misses %llu  unsafe rejections %llu\n",
              (unsigned long long)m.lookups, (unsigned long long)m.exact_hits,
              (unsigned long long)m.semantic_hits, (unsigned long long)m.misses,
              (unsigned long long)m.unsafe_rejections);
  std::printf("  hit rate %.1f%%  lookup latency p50 %.0f us  p95 %.0f us\n", 100.0 * m.hit_rate(),
              lat.p50_us, lat.p95_us);
  return 0;
}

}  // namespace warmstart
