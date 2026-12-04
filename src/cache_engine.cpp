#include "warmstart/cache_engine.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

#include "warmstart/cache_key.hpp"

namespace warmstart {

std::int64_t CacheEngine::now_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

CacheEngine::CacheEngine(EngineOptions options) : options_(std::move(options)) {
  if (!options_.embedding) throw std::invalid_argument("CacheEngine requires an embedding provider");
  if (!options_.store) throw std::invalid_argument("CacheEngine requires a storage backend");
  hydrate_from_store();
}

void CacheEngine::hydrate_from_store() {
  std::unique_lock<std::shared_mutex> lock(index_mutex_);
  for (const auto& e : options_.store->entries()) {
    if (e.embedding.empty()) continue;  // entry without embedding cannot be reused semantically
    IndexRec rec;
    rec.embedding = e.embedding;
    rec.model = e.model;
    rec.prompt_version = e.prompt_version;
    rec.namespace_id = e.namespace_id;
    rec.tenant_id = e.tenant_id;
    rec.expires_at_ms = e.expires_at_ms;
    rec.version = e.version;
    rec.hits = e.hits;
    index_.emplace(e.key, std::move(rec));
    std::lock_guard<std::mutex> access_lock(access_mutex_);
    access_[e.key] = e.created_at_ms;
  }
}

void CacheEngine::touch_access(const std::string& key, std::int64_t now) {
  std::lock_guard<std::mutex> lock(access_mutex_);
  access_[key] = now;
}

std::vector<std::string> CacheEngine::lru_keys_locked() const {
  // Caller holds access_mutex_.
  std::vector<std::pair<std::int64_t, const std::string*>> ordered;
  ordered.reserve(access_.size());
  for (const auto& [k, t] : access_) ordered.emplace_back(t, &k);
  std::sort(ordered.begin(), ordered.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  std::vector<std::string> out;
  out.reserve(ordered.size());
  for (auto& [t, k] : ordered) out.push_back(*k);
  return out;
}

LookupResult CacheEngine::lookup(const CacheRequest& req) {
  auto t0 = std::chrono::steady_clock::now();
  const std::int64_t now = now_ms();

  // 1) Exact match first (metadata-aware canonical key). The index shared
  // lock is held across the store read and hit-count update so a concurrent
  // invalidation cannot interleave between "found" and "returned".
  const std::string key = make_cache_key(req);
  LookupResult out;

  {
    std::shared_lock<std::shared_mutex> lock(index_mutex_);
    auto it = index_.find(key);
    if (it != index_.end() && it->second.expires_at_ms > now) {
      auto entry = options_.store->get(key);
      if (entry) {
        entry->hits++;
        options_.store->put(*entry);  // persist hit count
        out.status = LookupStatus::ExactHit;
        out.similarity = 1.0;
        out.entry = std::move(*entry);
      }
    }
  }
  if (out.status == LookupStatus::ExactHit) {
    touch_access(key, now);
    auto t1 = std::chrono::steady_clock::now();
    out.lookup_duration_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    metrics_.record_lookup(out.status, out.lookup_duration_us);
    return out;
  }

  if (!options_.policy.enable_semantic) {
    // Exact-only cache: miss without paying any embedding cost.
    auto t1 = std::chrono::steady_clock::now();
    out.status = LookupStatus::Miss;
    out.lookup_duration_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    metrics_.record_lookup(out.status, out.lookup_duration_us);
    return out;
  }

  // 2) Semantic path. Embed the prompt (call is always counted).
  std::vector<float> qvec = options_.embedding->embed(req.prompt);
  metrics_.record_embedding_call();
  out.query_embedding = qvec;  // handed to store() on a miss

  // Scan the whole similarity index. Candidates above threshold are checked
  // against the full reuse-safety policy; candidates above threshold that
  // fail a metadata gate are reported as unsafe rejections instead of
  // silently becoming misses.
  std::string best_key;
  double best_sim = 0.0;
  RejectionReason best_rejection = RejectionReason::None;
  double best_rejected_sim = 0.0;

  {
    std::shared_lock<std::shared_mutex> lock(index_mutex_);
    for (const auto& [k, rec] : index_) {
      if (rec.expires_at_ms <= now) continue;
      if (rec.embedding.size() != qvec.size()) continue;

      double sim = dot_bounded(qvec.data(), rec.embedding.data(), qvec.size(), 0.0);
      if (sim < 0.0) sim = 0.0;
      if (sim < options_.policy.semantic_threshold) continue;

      // Fetch the full entry for the policy check (still under the index
      // shared lock, so invalidation cannot remove it between check and use).
      auto entry = options_.store->get(k);
      if (!entry) continue;
      RejectionReason r = options_.policy.check_reuse_safety(req, *entry, sim);
      if (r == RejectionReason::None) {
        if (sim > best_sim) {
          best_sim = sim;
          best_key = k;
          entry->hits++;
          options_.store->put(*entry);
          out.entry = std::move(*entry);
        }
      } else if (sim > best_rejected_sim) {
        best_rejected_sim = sim;
        best_rejection = r;
      }
    }
  }

  if (!best_key.empty() && out.entry) {
    out.status = LookupStatus::SemanticHit;
    out.similarity = best_sim;
    touch_access(best_key, now);
  } else if (best_rejection != RejectionReason::None) {
    out.status = LookupStatus::UnsafeRejected;
    out.similarity = best_rejected_sim;
    out.rejection = best_rejection;
  } else {
    out.status = LookupStatus::Miss;
  }

  auto t1 = std::chrono::steady_clock::now();
  out.lookup_duration_us =
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
  metrics_.record_lookup(out.status, out.lookup_duration_us);
  return out;
}

StoreResult CacheEngine::store(const CacheRequest& req, const std::string& response,
                               const std::vector<float>* precomputed_embedding) {
  StoreResult result;
  const std::int64_t now = now_ms();
  const std::string key = make_cache_key(req);

  // Reuse the query embedding from the failed lookup when available; this
  // keeps one embedding provider call per request on the miss path.
  std::vector<float> vec;
  if (precomputed_embedding && !precomputed_embedding->empty()) {
    vec = *precomputed_embedding;
  } else {
    vec = options_.embedding->embed(req.prompt);
    metrics_.record_embedding_call();
  }

  // Writers are serialized against invalidation/purge so index and store
  // always agree at operation boundaries.
  std::lock_guard<std::mutex> write_lock(write_mutex_);

  CacheEntry entry;
  entry.key = key;
  entry.response = response;
  entry.request_prompt = req.prompt;
  entry.embedding = vec;
  entry.model = req.model;
  entry.prompt_version = req.prompt_version;
  entry.namespace_id = req.namespace_id;
  entry.tenant_id = req.tenant_id;
  entry.params = req.params;
  entry.created_at_ms = now;
  entry.expires_at_ms = now + options_.policy.ttl_ms;

  if (auto existing = options_.store->get(key)) {
    result.updated = true;
    entry.version = existing->version + 1;
    entry.hits = existing->hits;
  }

  {
    std::unique_lock<std::shared_mutex> lock(index_mutex_);
    IndexRec rec;
    rec.embedding = vec;
    rec.model = req.model;
    rec.prompt_version = req.prompt_version;
    rec.namespace_id = req.namespace_id;
    rec.tenant_id = req.tenant_id;
    rec.expires_at_ms = entry.expires_at_ms;
    rec.version = entry.version;
    rec.hits = entry.hits;
    index_[key] = std::move(rec);

    // Capacity eviction: drop least-recently-accessed while over capacity.
    // Runs under the already-held index write lock.
    if (index_.size() > options_.policy.max_entries) {
      std::vector<std::string> lru;
      {
        std::lock_guard<std::mutex> access_lock(access_mutex_);
        lru = lru_keys_locked();
      }
      std::size_t overflow = index_.size() - options_.policy.max_entries;
      std::size_t evicted = 0;
      for (const auto& k : lru) {
        if (evicted >= overflow) break;
        if (index_.erase(k) > 0) {
          ++evicted;
          options_.store->erase(k);
          std::lock_guard<std::mutex> access_lock(access_mutex_);
          access_.erase(k);
          metrics_.record_eviction();
        }
      }
    }
  }

  options_.store->put(entry);
  result.stored = true;
  metrics_.record_store(result.updated);
  touch_access(key, now);
  return result;
}

template <typename Pred>
std::size_t CacheEngine::invalidate_if(Pred pred) {
  std::lock_guard<std::mutex> write_lock(write_mutex_);
  std::vector<std::string> doomed;
  {
    std::shared_lock<std::shared_mutex> lock(index_mutex_);
    for (const auto& [k, rec] : index_) {
      if (pred(k, rec)) doomed.push_back(k);
    }
  }
  for (const auto& k : doomed) {
    options_.store->erase(k);
    std::unique_lock<std::shared_mutex> lock(index_mutex_);
    index_.erase(k);
    metrics_.record_invalidation();
  }
  {
    std::lock_guard<std::mutex> access_lock(access_mutex_);
    for (const auto& k : doomed) access_.erase(k);
  }
  return doomed.size();
}

std::size_t CacheEngine::invalidate_key(const std::string& key) {
  return invalidate_if([&](const std::string& k, const IndexRec&) { return k == key; });
}

std::size_t CacheEngine::invalidate_prompt(const CacheRequest& req) {
  const std::string key = make_cache_key(req);
  return invalidate_key(key);
}

std::size_t CacheEngine::invalidate_namespace(const std::string& namespace_id) {
  return invalidate_if([&](const std::string&, const IndexRec& rec) {
    return rec.namespace_id == namespace_id;
  });
}

std::size_t CacheEngine::invalidate_tenant(const std::string& namespace_id,
                                           const std::string& tenant_id) {
  return invalidate_if([&](const std::string&, const IndexRec& rec) {
    return rec.namespace_id == namespace_id && rec.tenant_id == tenant_id;
  });
}

std::size_t CacheEngine::invalidate_model(const std::string& model) {
  return invalidate_if([&](const std::string&, const IndexRec& rec) { return rec.model == model; });
}

std::size_t CacheEngine::invalidate_all() {
  return invalidate_if([](const std::string&, const IndexRec&) { return true; });
}

std::size_t CacheEngine::purge_expired() {
  std::lock_guard<std::mutex> write_lock(write_mutex_);
  const std::int64_t now = now_ms();
  std::vector<std::string> expired;
  {
    std::shared_lock<std::shared_mutex> lock(index_mutex_);
    for (const auto& [k, rec] : index_) {
      if (rec.expires_at_ms <= now) expired.push_back(k);
    }
  }
  for (const auto& k : expired) {
    options_.store->erase(k);
    std::unique_lock<std::shared_mutex> lock(index_mutex_);
    index_.erase(k);
    metrics_.record_expiration();
  }
  {
    std::lock_guard<std::mutex> access_lock(access_mutex_);
    for (const auto& k : expired) access_.erase(k);
  }
  return expired.size();
}

std::size_t CacheEngine::size() const {
  std::shared_lock<std::shared_mutex> lock(index_mutex_);
  return index_.size();
}

void CacheEngine::flush() {
  std::lock_guard<std::mutex> write_lock(write_mutex_);
  // Write the live index state as a fresh snapshot; FileStore stores all
  // puts anyway, so a flush mainly bounds WAL growth.
  std::vector<CacheEntry> live;
  {
    std::shared_lock<std::shared_mutex> lock(index_mutex_);
    const std::int64_t now = now_ms();
    for (const auto& [k, rec] : index_) {
      if (rec.expires_at_ms > now) {
        auto e = options_.store->get(k);
        if (e) live.push_back(std::move(*e));
      }
    }
  }
  options_.store->clear();
  for (auto& e : live) options_.store->put(e);
}

std::vector<CacheEngine::EntryInfo> CacheEngine::list_entries() const {
  std::vector<EntryInfo> out;
  std::shared_lock<std::shared_mutex> lock(index_mutex_);
  out.reserve(index_.size());
  for (const auto& [k, rec] : index_) {
    EntryInfo info;
    info.key = k;
    info.model = rec.model;
    info.prompt_version = rec.prompt_version;
    info.namespace_id = rec.namespace_id;
    info.tenant_id = rec.tenant_id;
    info.created_at_ms = 0;
    {
      std::lock_guard<std::mutex> access_lock(access_mutex_);
      auto it = access_.find(k);
      info.created_at_ms = it != access_.end() ? it->second : 0;
    }
    info.expires_at_ms = rec.expires_at_ms;
    info.hits = rec.hits;
    out.push_back(info);
  }
  return out;
}

}  // namespace warmstart
