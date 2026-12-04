// Warmstart - pluggable cache storage backends.
#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "warmstart/types.hpp"

namespace warmstart {

// A storage backend holds cache entries keyed by exact key.
// Implementations must be safe to use from a single writer at a time;
// the cache engine serializes access externally.
class ICacheStore {
 public:
  virtual ~ICacheStore() = default;

  // Insert or update an entry. Bumps into the recency order.
  virtual void put(const CacheEntry& entry) = 0;

  // Fetch by exact key. Touches recency order on hit.
  virtual std::optional<CacheEntry> get(const std::string& key) = 0;

  // Remove by exact key. Returns true if the key existed.
  virtual bool erase(const std::string& key) = 0;

  // All live entries (unspecified order).
  virtual std::vector<CacheEntry> entries() = 0;

  virtual std::size_t size() const = 0;

  virtual void clear() = 0;

  // Human-readable backend name.
  virtual const char* name() const = 0;
};

// In-memory LRU store with capacity limit.
std::unique_ptr<ICacheStore> make_memory_store(std::size_t max_entries);

// Durable file-backed store: JSONL snapshot + append-only WAL with
// atomic rename and tail-corruption recovery.
struct FileStoreStats {
  std::size_t replayed_ops = 0;       // WAL ops replayed on open
  std::size_t corrupted_tail_bytes = 0; // truncated corrupt WAL tail
  std::size_t snapshot_entries = 0;   // entries loaded from snapshot
};
std::unique_ptr<ICacheStore> make_file_store(const std::string& directory,
                                             std::size_t max_entries,
                                             FileStoreStats* stats = nullptr);

}  // namespace warmstart
