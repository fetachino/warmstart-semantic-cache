// Warmstart - the semantic response cache engine.
//
// Architecture:
//   * ICacheStore is the source of truth for entry payloads (memory or
//     durable file backend), internally locked.
//   * The engine keeps a lightweight in-memory similarity index
//     (key -> embedding + metadata) under a shared_mutex, so lookups can
//     scan candidates concurrently without copying payloads.
//   * Policy gates (model / prompt version / tenant / namespace / params /
//     expiry / threshold) decide whether reuse is safe.
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "warmstart/embedding.hpp"
#include "warmstart/metrics.hpp"
#include "warmstart/policy.hpp"
#include "warmstart/storage.hpp"
#include "warmstart/types.hpp"

namespace warmstart {

struct EngineOptions {
  CachePolicy policy;
  EmbeddingProviderPtr embedding;   // required
  std::unique_ptr<ICacheStore> store;
};

// Result of storing a response.
struct StoreResult {
  bool stored = false;
  bool updated = false;   // replaced an existing entry with same key
};

class CacheEngine {
 public:
  explicit CacheEngine(EngineOptions options);

  // Look up a reusable response for `req`.
  LookupResult lookup(const CacheRequest& req);

  // Store a response produced for `req`. When `precomputed_embedding` is
  // provided (e.g. from the lookup that missed), it is reused instead of
  // embedding the prompt again.
  StoreResult store(const CacheRequest& req, const std::string& response,
                    const std::vector<float>* precomputed_embedding = nullptr);

  // Invalidate entries. Returns number removed.
  std::size_t invalidate_key(const std::string& key);
  std::size_t invalidate_prompt(const CacheRequest& req);
  std::size_t invalidate_namespace(const std::string& namespace_id);
  std::size_t invalidate_tenant(const std::string& namespace_id, const std::string& tenant_id);
  std::size_t invalidate_model(const std::string& model);
  std::size_t invalidate_all();

  // Drop expired entries. Returns number removed.
  std::size_t purge_expired();

  std::size_t size() const;

  // Current wall-clock time in milliseconds (epoch).
  static std::int64_t now_ms();

  // Compacts the backing store to the live index state.
  void flush();

  Metrics& metrics() { return metrics_; }
  MetricsSnapshot metrics_snapshot() const { return metrics_.snapshot(); }
  LatencySummary lookup_latency_summary() const { return metrics_.lookup_latency_summary(); }
  const CachePolicy& policy() const { return options_.policy; }
  EmbeddingProvider& embedding() { return *options_.embedding; }
  ICacheStore& store() { return *options_.store; }

  // List live entry metadata (without embeddings) for dashboards.
  struct EntryInfo {
    std::string key, model, prompt_version, namespace_id, tenant_id, prompt;
    std::int64_t created_at_ms, expires_at_ms;
    std::uint64_t hits;
  };
  std::vector<EntryInfo> list_entries() const;

 private:
  struct IndexRec {
    std::vector<float> embedding;
    std::string model, prompt_version, namespace_id, tenant_id;
    std::int64_t expires_at_ms = 0;
    std::uint64_t version = 1;
    std::uint64_t hits = 0;
  };

  // Load persisted entries into the similarity index at startup.
  void hydrate_from_store();

  // Remove index records + backing store entries for `pred` matches.
  template <typename Pred>
  std::size_t invalidate_if(Pred pred);

  // Serializes all mutating engine operations (store / invalidate / purge /
  // flush) against each other so index and store can never disagree.
  // Lookups take no part in this mutex; they run concurrently.
  mutable std::mutex write_mutex_;

  // Access recency for LRU eviction, guarded by its own mutex so the hot
  // lookup path never contends with writers.
  mutable std::mutex access_mutex_;
  std::unordered_map<std::string, std::int64_t> access_;
  void touch_access(const std::string& key, std::int64_t now);
  std::vector<std::string> lru_keys_locked() const;

  EngineOptions options_;
  mutable std::shared_mutex index_mutex_;
  std::unordered_map<std::string, IndexRec> index_;
  Metrics metrics_;
};

}  // namespace warmstart
