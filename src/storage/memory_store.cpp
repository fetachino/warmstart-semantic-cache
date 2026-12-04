#include <list>
#include <mutex>
#include <unordered_map>

#include "warmstart/storage.hpp"

namespace warmstart {
namespace {

// In-memory LRU store. Capacity-bounded; evicts least-recently-used entries.
class MemoryStore : public ICacheStore {
 public:
  explicit MemoryStore(std::size_t max_entries) : max_(max_entries ? max_entries : 1) {}

  void put(const CacheEntry& entry) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = index_.find(entry.key);
    if (it != index_.end()) {
      recency_.erase(it->second.recency);
      it->second.entry = entry;
      recency_.push_back(entry.key);
      it->second.recency = std::prev(recency_.end());
      return;
    }
    while (index_.size() >= max_) evict_lru();
    recency_.push_back(entry.key);
    Entry e;
    e.entry = entry;
    e.recency = std::prev(recency_.end());
    index_.emplace(entry.key, std::move(e));
  }

  std::optional<CacheEntry> get(const std::string& key) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = index_.find(key);
    if (it == index_.end()) return std::nullopt;
    recency_.erase(it->second.recency);
    recency_.push_back(key);
    it->second.recency = std::prev(recency_.end());
    return it->second.entry;
  }

  bool erase(const std::string& key) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = index_.find(key);
    if (it == index_.end()) return false;
    recency_.erase(it->second.recency);
    index_.erase(it);
    return true;
  }

  std::vector<CacheEntry> entries() override {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<CacheEntry> out;
    out.reserve(index_.size());
    for (auto& [k, e] : index_) out.push_back(e.entry);
    return out;
  }

  std::size_t size() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return index_.size();
  }

  void clear() override {
    std::lock_guard<std::mutex> lock(mutex_);
    index_.clear();
    recency_.clear();
  }

  const char* name() const override { return "memory"; }

 private:
  struct Entry {
    CacheEntry entry;
    std::list<std::string>::iterator recency;
  };

  void evict_lru() {
    if (recency_.empty()) return;
    index_.erase(recency_.front());
    recency_.pop_front();
  }

  std::size_t max_;
  mutable std::mutex mutex_;
  std::list<std::string> recency_;  // front = LRU
  std::unordered_map<std::string, Entry> index_;
};

}  // namespace

std::unique_ptr<ICacheStore> make_memory_store(std::size_t max_entries) {
  return std::make_unique<MemoryStore>(max_entries);
}

}  // namespace warmstart
