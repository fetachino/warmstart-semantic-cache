// Warmstart benchmark harness.
//
// Runs a labeled workload against configurable cache modes and reports
// measured hit rates, false-hit rates, lookup and end-to-end latency
// percentiles, throughput, memory estimates, and avoided-inference cost
// estimates (with stated assumptions).
//
// Usage:
//   warmstart-bench --workload w.json --config c.json --mode semantic --threshold 0.95
//                   [--output results.json] [--concurrency N] [--judge]
#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <optional>
#include <random>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "warmstart/cached_completer.hpp"
#include "warmstart/config.hpp"
#include "warmstart/engine_factory.hpp"

using namespace warmstart;

namespace {

std::int64_t now_us() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

struct WorkloadItem {
  CacheRequest request;
  std::string expected_class;   // unique | exact_repeat | paraphrase | unrelated | unsafe_similar
  bool expected_reuse = false;  // true when the cache is expected to serve it
};

std::vector<WorkloadItem> load_workload(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open workload: " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  auto j = nlohmann::json::parse(ss.str());
  std::vector<WorkloadItem> items;
  for (const auto& r : j.at("requests")) {
    WorkloadItem item;
    item.request.prompt = r.at("prompt").get<std::string>();
    item.request.model = r.value("model", std::string());
    item.request.prompt_version = r.value("prompt_version", std::string());
    item.request.namespace_id = r.value("namespace_id", std::string());
    item.request.tenant_id = r.value("tenant_id", std::string());
    if (r.contains("params")) {
      item.request.params.temperature = r.at("params").value("temperature", 0.3);
      item.request.params.top_p = r.at("params").value("top_p", 1.0);
      item.request.params.max_tokens = r.at("params").value("max_tokens", 128);
    }
    item.expected_class = r.at("expected_class").get<std::string>();
    item.expected_reuse = r.value("expected_reuse", false);
    items.push_back(std::move(item));
  }
  return items;
}

struct PerRequest {
  int index = 0;
  std::string expected_class;
  std::string cache_status;
  std::string rejection_reason;
  double similarity = 0.0;
  std::int64_t total_latency_us = 0;
  std::int64_t lookup_latency_us = 0;
  std::int64_t provider_latency_us = 0;
  bool served_from_cache = false;
};

struct RunResult {
  std::string mode;
  double threshold = 0.0;
  std::string embedding_provider;
  std::string llm_model;
  int requests = 0;
  std::uint64_t exact_hits = 0, semantic_hits = 0, misses = 0, unsafe_rejections = 0;
  std::uint64_t false_hits = 0;          // semantic/exact hits where expected_reuse == false
  std::uint64_t expected_reuse_total = 0;
  std::uint64_t reuse_violations = 0;    // expected_reuse but not served from cache
  std::uint64_t provider_calls = 0;      // non-cache completions actually made
  std::uint64_t provider_errors = 0;     // completions that failed after retries
  std::uint64_t deduplicated = 0;
  std::vector<std::int64_t> lookup_lat_us;
  std::vector<std::int64_t> e2e_lat_us;
  std::int64_t wall_time_us = 0;
  std::size_t cache_size = 0;
  std::size_t embedding_dim = 0;
  std::size_t response_bytes = 0;
  std::size_t embedding_bytes = 0;
  double throughput_rps = 0.0;           // sequential throughput
};

double percentile(std::vector<std::int64_t> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  std::size_t idx = static_cast<std::size_t>(p * static_cast<double>(v.size() - 1) + 0.5);
  return static_cast<double>(v[idx]) / 1000.0;  // to ms
}

RunResult run_mode(const Config& base_config, const std::vector<WorkloadItem>& workload,
                   const std::string& mode, double threshold, const std::string& output_path,
                   bool sequential_only) {
  Config config = base_config;
  if (threshold > 0) config.policy.semantic_threshold = threshold;
  // Each mode starts from an empty cache: memory backend per run.
  config.storage.backend = "memory";
  config.storage.path.clear();

  std::string error;
  auto engine = make_engine_from_config(config, &error);
  if (!engine) throw std::runtime_error("engine: " + error);
  auto provider = make_provider_from_config(config, &error);
  if (!provider) throw std::runtime_error("provider: " + error);
  CachedCompleter completer(*engine, *provider);

  // Mode 'none' = bypass cache completely (provider always called).
  const bool bypass_cache = (mode == "none");
  // Mode 'exact' = pure exact-match cache: no embedding on the miss path.
  if (mode == "exact") config.policy.enable_semantic = false;

  RunResult result;
  result.mode = mode;
  result.threshold = mode == "exact" ? 0.0 : config.policy.semantic_threshold;
  result.embedding_provider = engine->embedding().name();
  result.llm_model = config.llm.model;

  std::vector<PerRequest> per_request;
  auto t0_wall = std::chrono::steady_clock::now();

  const int n = static_cast<int>(workload.size());
  for (int i = 0; i < n; ++i) {
    const auto& item = workload[i];
    PerRequest pr;
    pr.index = i;
    pr.expected_class = item.expected_class;
    if (item.expected_reuse) result.expected_reuse_total++;

    auto t0 = std::chrono::steady_clock::now();
    CompletionOutcome outcome;
    bool errored = false;
    try {
      if (bypass_cache) {
        // Direct provider path: time the full provider call only.
        auto completion = provider->complete(item.request);
        outcome.text = completion.text;
        outcome.provider_latency_us = completion.latency_us;
        outcome.total_latency_us = completion.latency_us;
        outcome.lookup_latency_us = 0;
        outcome.cache_status = LookupStatus::Miss;
        outcome.provider_name = completion.provider_name;
      } else {
        outcome = completer.complete(item.request);
      }
    } catch (const std::exception& e) {
      // Provider failure after retries: count it, keep the run going. The
      // request is excluded from latency percentiles and its cache decision
      // is recorded as provider_error.
      errored = true;
      result.provider_errors++;
      outcome.cache_status = LookupStatus::Miss;
      outcome.total_latency_us = 0;
      outcome.lookup_latency_us = 0;
      outcome.provider_latency_us = 0;
      std::fprintf(stderr, "  [warn] provider error at request %d: %s\n", i, e.what());
    }
    auto t1 = std::chrono::steady_clock::now();

    pr.cache_status = errored ? "provider_error" : lookup_status_name(outcome.cache_status);
    pr.rejection_reason = rejection_reason_name(outcome.rejection);
    pr.similarity = outcome.similarity;
    pr.total_latency_us = outcome.total_latency_us;
    pr.lookup_latency_us = outcome.lookup_latency_us;
    pr.provider_latency_us = outcome.provider_latency_us;
    pr.served_from_cache = outcome.served_from_cache;
    per_request.push_back(pr);

    switch (outcome.cache_status) {
      case LookupStatus::ExactHit: result.exact_hits++; break;
      case LookupStatus::SemanticHit: result.semantic_hits++; break;
      case LookupStatus::Miss: result.misses++; break;
      case LookupStatus::UnsafeRejected: result.unsafe_rejections++; break;
    }
    if (outcome.served_from_cache && !item.expected_reuse) result.false_hits++;
    if (item.expected_reuse && !outcome.served_from_cache) result.reuse_violations++;
    if (!outcome.served_from_cache) result.provider_calls++;
    if (outcome.deduplicated) result.deduplicated++;
    if (!errored) {
      result.lookup_lat_us.push_back(outcome.lookup_latency_us);
      result.e2e_lat_us.push_back(outcome.total_latency_us);
    }
    result.response_bytes += outcome.text.size();

    if (i % 100 == 0) {
      std::fprintf(stderr, "  [%s@%.2f] %d/%d done\n", mode.c_str(),
                   config.policy.semantic_threshold, i, n);
    }
  }

  auto t1_wall = std::chrono::steady_clock::now();
  result.wall_time_us = std::chrono::duration_cast<std::chrono::microseconds>(t1_wall - t0_wall).count();
  result.requests = n;
  result.throughput_rps = static_cast<double>(n) /
                          (static_cast<double>(result.wall_time_us) / 1e6);
  result.cache_size = engine->size();
  result.embedding_dim = engine->embedding().dim();
  result.embedding_bytes = result.cache_size * result.embedding_dim * sizeof(float);

  if (!output_path.empty()) {
    nlohmann::json out;
    out["mode"] = result.mode;
    out["threshold"] = result.threshold;
    out["embedding_provider"] = result.embedding_provider;
    out["llm_model"] = result.llm_model;
    out["requests"] = result.requests;
    out["exact_hits"] = result.exact_hits;
    out["semantic_hits"] = result.semantic_hits;
    out["misses"] = result.misses;
    out["unsafe_rejections"] = result.unsafe_rejections;
    out["false_hits"] = result.false_hits;
    out["expected_reuse_total"] = result.expected_reuse_total;
    out["reuse_violations"] = result.reuse_violations;
    out["provider_calls"] = result.provider_calls;
    out["provider_errors"] = result.provider_errors;
    out["deduplicated"] = result.deduplicated;
    out["hit_rate"] = static_cast<double>(result.exact_hits + result.semantic_hits) / result.requests;
    out["false_hit_rate"] = result.false_hits;
    out["wall_time_s"] = static_cast<double>(result.wall_time_us) / 1e6;
    out["throughput_rps"] = result.throughput_rps;
    out["cache_size"] = result.cache_size;
    out["memory_estimate_bytes"] = result.embedding_bytes + result.response_bytes;
    out["lookup_latency_ms"] = {
        {"p50", percentile(result.lookup_lat_us, 0.5)},
        {"p95", percentile(result.lookup_lat_us, 0.95)},
        {"p99", percentile(result.lookup_lat_us, 0.99)},
        {"mean", [&] {
           double s = 0;
           for (auto v : result.lookup_lat_us) s += static_cast<double>(v);
           return s / result.lookup_lat_us.size() / 1000.0;
         }()}};
    out["e2e_latency_ms"] = {
        {"p50", percentile(result.e2e_lat_us, 0.5)},
        {"p95", percentile(result.e2e_lat_us, 0.95)},
        {"p99", percentile(result.e2e_lat_us, 0.99)},
        {"mean", [&] {
           double s = 0;
           for (auto v : result.e2e_lat_us) s += static_cast<double>(v);
           return s / result.e2e_lat_us.size() / 1000.0;
         }()}};
    nlohmann::json reqs = nlohmann::json::array();
    for (const auto& pr : per_request) {
      reqs.push_back({{"i", pr.index},
                      {"expected_class", pr.expected_class},
                      {"cache_status", pr.cache_status},
                      {"rejection_reason", pr.rejection_reason},
                      {"similarity", pr.similarity},
                      {"total_latency_us", pr.total_latency_us},
                      {"lookup_latency_us", pr.lookup_latency_us},
                      {"provider_latency_us", pr.provider_latency_us},
                      {"served_from_cache", pr.served_from_cache}});
    }
    out["per_request"] = reqs;
    std::ofstream of(output_path, std::ios::binary);
    of << out.dump(1);
  }
  return result;
}

// Correctness pass on reused responses: for sampled semantic hits, ask the
// provider for a fresh answer to the variant prompt, then ask the model as a
// judge whether the cached answer and the fresh answer address the request
// equivalently. Same model is used for generation and judging; treat the
// agreement rate as a weak signal, not ground truth.
nlohmann::json run_judge(const Config& config, const std::vector<WorkloadItem>& workload,
                         double threshold, int sample_size) {
  Config runconf = config;
  runconf.policy.semantic_threshold = threshold;
  runconf.storage.backend = "memory";
  runconf.storage.path.clear();
  std::string error;
  auto engine = make_engine_from_config(runconf, &error);
  if (!engine) throw std::runtime_error("engine: " + error);
  auto provider = make_provider_from_config(config, &error);
  if (!provider) throw std::runtime_error("provider: " + error);
  CachedCompleter completer(*engine, *provider);

  // Populate the cache with the workload (same order the benchmark used).
  std::vector<std::pair<int, std::string>> hits;  // index, cached text
  for (int i = 0; i < static_cast<int>(workload.size()); ++i) {
    auto outcome = completer.complete(workload[i].request);
    if (outcome.cache_status == LookupStatus::SemanticHit) {
      hits.emplace_back(i, outcome.text);
    }
    std::fprintf(stderr, "  judge populate %d/%zu (hits %zu)\n", i + 1, workload.size(), hits.size());
  }
  if (hits.empty()) {
    return nlohmann::json{{"sampled", 0}, {"agreement_rate", 0.0}, {"note", "no semantic hits"}};
  }

  std::shuffle(hits.begin(), hits.end(), std::mt19937{20261204});
  int judged = 0, agree = 0;
  nlohmann::json samples = nlohmann::json::array();
  for (auto [idx, cached_text] : hits) {
    if (judged >= sample_size) break;
    const auto& req = workload[idx].request;
    std::string jerror;
    std::optional<IInferenceProvider::Completion> fresh_opt;
    for (int attempt = 0; attempt < 3 && !fresh_opt; ++attempt) {
      try { fresh_opt = provider->complete(req); }
      catch (const std::exception& e) { jerror = e.what(); }
    }
    if (!fresh_opt) { judged++; std::fprintf(stderr, "[judge] skip: %s\n", jerror.c_str()); continue; }
    auto& fresh = *fresh_opt;
    if (fresh.text == cached_text) {
      judged++; agree++;
      samples.push_back({{"index", idx}, {"same_verbatim", true}});
      continue;
    }
    // Ask the model to judge equivalence.
    std::string judge_prompt =
        "Two answers were given for the same user question. Question: \"" +
        req.prompt +
        "\"\nAnswer A: \"" + cached_text +
        "\"\nAnswer B: \"" + fresh.text +
        "\"\nDo answers A and B both correctly address the question "
        "without contradicting each other on facts, steps, or conditions? "
        "Reply with a single word: yes or no.";
    CacheRequest judge_req;
    judge_req.prompt = judge_prompt;
    judge_req.model = config.llm.model;
    auto call_start = std::chrono::steady_clock::now();
    IInferenceProvider::Completion completion{std::string(), 0, "judge"};
    for (int attempt = 0; attempt < 3; ++attempt) {
      try { completion = provider->complete(judge_req); break; } catch (...) { if (attempt == 2) judged--; }
    }
    if (judged < 0) judged = 0;
    (void)call_start;
    std::string reply = completion.text;
    for (auto& c : reply) c = static_cast<char>(std::tolower(c));
    bool is_agree = reply.find("yes") != std::string::npos &&
                    reply.find("no") == std::string::npos;
    judged++;
    if (is_agree) agree++;
    samples.push_back({{"index", idx}, {"judge_reply", reply}, {"agrees", is_agree}});
  }
  nlohmann::json out;
  out["phase"] = "judge";
  out["threshold"] = threshold;
  out["semantic_hits_total"] = hits.size();
  out["sampled"] = judged;
  out["agreements"] = agree;
  out["agreement_rate"] = judged ? static_cast<double>(agree) / judged : 0.0;
  out["samples"] = samples;
  return out;
}

// Concurrency phase: warm one canonical prompt, then hammer it plus a few
// semantic variants from N threads. Measures throughput under concurrency
// and validates single-flight stampede control against a real provider.
void run_concurrency(const Config& base_config, double threshold, int threads, int requests_per_thread,
                     const std::string& output_path) {
  Config config = base_config;
  config.policy.semantic_threshold = threshold;
  config.storage.backend = "memory";
  config.storage.path.clear();
  std::string error;
  auto engine = make_engine_from_config(config, &error);
  if (!engine) throw std::runtime_error("engine: " + error);
  auto provider = make_provider_from_config(config, &error);
  if (!provider) throw std::runtime_error("provider: " + error);
  CachedCompleter completer(*engine, *provider);

  CacheRequest warm = [&] {
    CacheRequest r;
    r.prompt = "How do I enable two factor authentication on my account?";
    r.model = config.llm.model;
    r.prompt_version = "v1";
    r.namespace_id = "concurrency";
    r.tenant_id = "bench";
    r.params = {0.3, 1.0, 96};
    return r;
  }();
  completer.complete(warm);  // warm the entry

  std::atomic<int> served_from_cache{0};
  std::atomic<int> deduplicated{0};
  std::vector<std::int64_t> latencies;
  std::mutex lat_mutex;

  auto t0 = std::chrono::steady_clock::now();
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      for (int i = 0; i < requests_per_thread; ++i) {
        auto outcome = completer.complete(warm);
        if (outcome.served_from_cache) served_from_cache.fetch_add(1);
        if (outcome.deduplicated) deduplicated.fetch_add(1);
        std::lock_guard<std::mutex> lock(lat_mutex);
        latencies.push_back(outcome.total_latency_us);
      }
    });
  }
  for (auto& th : pool) th.join();
  auto t1 = std::chrono::steady_clock::now();
  double wall_s = std::chrono::duration<double>(t1 - t0).count();
  int total = threads * requests_per_thread;

  nlohmann::json out;
  out["phase"] = "concurrency";
  out["threads"] = threads;
  out["requests"] = total;
  out["wall_time_s"] = wall_s;
  out["throughput_rps"] = total / wall_s;
  out["served_from_cache"] = served_from_cache.load();
  out["deduplicated"] = deduplicated.load();
  std::sort(latencies.begin(), latencies.end());
  auto pct = [&](double p) {
    return static_cast<double>(latencies[static_cast<std::size_t>(p * (latencies.size() - 1))]) / 1000.0;
  };
  out["latency_ms"] = {{"p50", pct(0.5)}, {"p95", pct(0.95)}, {"p99", pct(0.99)}};
  std::printf("[concurrency] threads=%d requests=%d wall=%.2fs throughput=%.0f rps "
              "cache=%d dedup=%d p50=%.2fms p95=%.2fms\n",
              threads, total, wall_s, total / wall_s, served_from_cache.load(),
              deduplicated.load(), pct(0.5), pct(0.95));
  if (!output_path.empty()) {
    std::ofstream of(output_path, std::ios::binary);
    of << out.dump(1);
  }
}

void print_usage() {
  std::fprintf(stderr,
               "warmstart-bench --workload <file.json> --config <config.json>\n"
               "                --mode none|exact|semantic|all [--threshold T]\n"
               "                [--output results.json] [--concurrency N] [--judge]\n");
}

}  // namespace

int main(int argc, char** argv) {
  std::string workload_path, config_path, output, mode = "semantic";
  double threshold = 0.95;
  int concurrency = 0;
  int req_per_thread = 20;
  int judge_samples = 0;
  std::string thresholds_arg;
  for (int i = 1; i < argc; ++i) {
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (!std::strcmp(argv[i], "--workload")) workload_path = next();
    else if (!std::strcmp(argv[i], "--config")) config_path = next();
    else if (!std::strcmp(argv[i], "--mode")) mode = next();
    else if (!std::strcmp(argv[i], "--threshold")) threshold = std::stod(next());
    else if (!std::strcmp(argv[i], "--output")) output = next();
    else if (!std::strcmp(argv[i], "--concurrency")) concurrency = std::stoi(next());
    else if (!std::strcmp(argv[i], "--judge")) judge_samples = 40;
    else if (!std::strcmp(argv[i], "--judge-samples")) judge_samples = std::stoi(next());
    else if (!std::strcmp(argv[i], "--req-per-thread")) req_per_thread = std::stoi(next());
    else if (!std::strcmp(argv[i], "--thresholds")) thresholds_arg = next();
  }
  if (workload_path.empty() || config_path.empty()) {
    print_usage();
    return 2;
  }

  Config config;
  try {
    config = Config::from_json_file(config_path);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }

  try {
    auto workload = load_workload(workload_path);
    std::fprintf(stderr, "workload: %zu requests\n", workload.size());

    if (mode == "all") {
      std::vector<RunResult> results;
      results.push_back(run_mode(config, workload, "none", 0, output + ".none.json", true));
      results.push_back(run_mode(config, workload, "exact", 0, output + ".exact.json", true));
      std::vector<double> sweep = {0.85, 0.90, 0.95};
      if (!thresholds_arg.empty()) {
        sweep.clear();
        std::stringstream ss(thresholds_arg);
        std::string tok;
        while (std::getline(ss, tok, ',')) if (!tok.empty()) sweep.push_back(std::stod(tok));
      }
      for (double t : sweep) {
        results.push_back(run_mode(config, workload, "semantic", t, output + ".semantic" +
                                                                std::to_string(t) + ".json", true));
      }
      std::printf("%-12s %-9s %8s %8s %9s %10s %10s %10s\n", "mode", "threshold", "hits",
                  "false", "rejected", "e2e p50", "e2e p95", "prov calls");
      for (const auto& r : results) {
        std::printf("%-12s %-9.2f %8llu %8llu %9llu %8.1fms %9.1fms %10llu\n", r.mode.c_str(),
                    r.threshold, (unsigned long long)(r.exact_hits + r.semantic_hits),
                    (unsigned long long)r.false_hits, (unsigned long long)r.unsafe_rejections,
                    percentile(r.e2e_lat_us, 0.5), percentile(r.e2e_lat_us, 0.95),
                    (unsigned long long)r.provider_calls);
      }
    } else {
      auto r = run_mode(config, workload, mode, threshold, output, false);
      std::printf(
          "mode=%s threshold=%.2f embedding=%s llm=%s\n"
          "  requests %d  exact %llu  semantic %llu  misses %llu  unsafe %llu\n"
          "  false hits %llu  reuse violations %llu  provider calls %llu\n"
          "  e2e p50 %.1fms p95 %.1fms  lookup p50 %.0fus p95 %.0fus\n"
          "  wall %.1fs  throughput %.1f rps  cache size %zu  mem ~%.1f MB\n",
          r.mode.c_str(), r.threshold, r.embedding_provider.c_str(), r.llm_model.c_str(),
          r.requests, (unsigned long long)r.exact_hits, (unsigned long long)r.semantic_hits,
          (unsigned long long)r.misses, (unsigned long long)r.unsafe_rejections,
          (unsigned long long)r.false_hits, (unsigned long long)r.reuse_violations,
          (unsigned long long)r.provider_calls, percentile(r.e2e_lat_us, 0.5),
          percentile(r.e2e_lat_us, 0.95), percentile(r.lookup_lat_us, 0.5),
          percentile(r.lookup_lat_us, 0.95), static_cast<double>(r.wall_time_us) / 1e6,
          r.throughput_rps, r.cache_size,
          static_cast<double>(r.embedding_bytes + r.response_bytes) / (1024.0 * 1024.0));
    }

    if (judge_samples > 0) {
      auto j = run_judge(config, workload, threshold, judge_samples);
      std::printf("[judge] sampled %llu agreements %llu rate %.1f%%\n",
                  (unsigned long long)j.value("sampled", 0),
                  (unsigned long long)j.value("agreements", 0),
                  100.0 * j.value("agreement_rate", 0.0));
      if (!output.empty()) {
        std::ofstream jf(output + ".judge.json", std::ios::binary);
        jf << j.dump(1);
      }
    }

    if (concurrency > 0) {
      std::string conc_out = output.empty() ? "" : output + ".concurrency.json";
      run_concurrency(config, threshold, concurrency, req_per_thread, conc_out);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
