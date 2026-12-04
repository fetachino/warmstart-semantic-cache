#include <cstdio>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#endif

#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "warmstart/json_util.hpp"
#include "warmstart/storage.hpp"

namespace warmstart {
namespace {

namespace fs = std::filesystem;

// Durable store: JSONL snapshot (full state) + append-only WAL of put/erase
// ops. Opening loads the snapshot then replays the WAL; a corrupt WAL tail
// (e.g. torn write or bitrot) is truncated and counted rather than fatal.
class FileStore : public ICacheStore {
 public:
  FileStore(std::string dir, std::size_t max_entries, bool fsync, FileStoreStats* stats)
      : dir_(std::move(dir)), max_(max_entries ? max_entries : 1), fsync_(fsync) {
    fs::create_directories(dir_);
    load_snapshot();
    replay_wal();
    if (stats) *stats = stats_;
  }

  void put(const CacheEntry& entry) override {
    std::lock_guard<std::mutex> lock(mutex_);
    apply_put(entry);
    wal_append("p", entry.key, entry);
  }

  std::optional<CacheEntry> get(const std::string& key) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = index_.find(key);
    if (it == index_.end()) return std::nullopt;
    return it->second;
  }

  bool erase(const std::string& key) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (index_.erase(key) == 0) return false;
    wal_append("e", key, std::nullopt);
    return true;
  }

  std::vector<CacheEntry> entries() override {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<CacheEntry> out;
    out.reserve(index_.size());
    for (const auto& [k, e] : index_) out.push_back(e);
    return out;
  }

  std::size_t size() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return index_.size();
  }

  void clear() override {
    std::lock_guard<std::mutex> lock(mutex_);
    index_.clear();
    write_snapshot_locked();  // writes empty snapshot, truncates WAL
  }

  const char* name() const override { return "file"; }

 private:
  void apply_put(const CacheEntry& e) {
    if (index_.size() >= max_ && index_.find(e.key) == index_.end()) {
      index_.erase(index_.begin());  // backstop eviction; engine drives LRU
    }
    index_[e.key] = e;
  }

  void wal_append(const char* op, const std::string& key, const std::optional<CacheEntry>& e) {
    std::ofstream wal(wal_path(), std::ios::app | std::ios::binary);
    if (!wal) return;
    nlohmann::json j;
    j["op"] = op;
    j["k"] = key;
    if (e) j["e"] = entry_to_json(*e, true);
    wal << j.dump() << "\n";
    wal.flush();
    if (fsync_) {
#if defined(__unix__) || defined(__APPLE__)
      int fd = ::open(wal_path().c_str(), O_RDONLY);
      if (fd >= 0) { ::fsync(fd); ::close(fd); }
#endif
    }
  }

  void load_snapshot() {
    std::ifstream in(snapshot_path(), std::ios::binary);
    if (!in) return;
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty()) continue;
      try {
        CacheEntry e = entry_from_json(nlohmann::json::parse(line));
        index_[e.key] = e;
        stats_.snapshot_entries++;
      } catch (...) {
        // Corrupt snapshot line: skip.
      }
    }
  }

  void replay_wal() {
    std::ifstream in(wal_path(), std::ios::binary);
    if (!in) return;
    std::string line;
    std::streamoff good_bytes = 0;
    while (std::getline(in, line)) {
      std::streamoff line_bytes = static_cast<std::streamoff>(line.size()) + 1;
      if (line.empty()) { good_bytes += line_bytes; continue; }
      try {
        auto j = nlohmann::json::parse(line);
        const std::string op = j.at("op").get<std::string>();
        const std::string key = j.at("k").get<std::string>();
        if (op == "p") {
          apply_put(entry_from_json(j.at("e")));
        } else if (op == "e") {
          index_.erase(key);
        }
        stats_.replayed_ops++;
        good_bytes += line_bytes;
      } catch (...) {
        // Corrupt WAL tail: stop replay, count remaining bytes.
        stats_.corrupted_tail_bytes = static_cast<std::size_t>(fs::file_size(wal_path())) -
                                      static_cast<std::size_t>(good_bytes);
        break;
      }
    }
    if (stats_.corrupted_tail_bytes > 0) truncate_wal(good_bytes);
  }

  void truncate_wal(std::streamoff keep_bytes) {
    std::error_code ec;
    fs::resize_file(wal_path(), static_cast<std::uintmax_t>(keep_bytes), ec);
  }

  void write_snapshot_locked() {
    std::string tmp = snapshot_path() + ".tmp";
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      for (const auto& [k, e] : index_) {
        out << entry_to_json(e, true).dump() << "\n";
      }
      out.flush();
    }
    fs::rename(tmp, snapshot_path());
    // Truncate WAL: all state now in snapshot.
    std::ofstream wal(wal_path(), std::ios::binary | std::ios::trunc);
  }

  std::string snapshot_path() const { return (fs::path(dir_) / "snapshot.jsonl").string(); }
  std::string wal_path() const { return (fs::path(dir_) / "wal.log").string(); }

  std::string dir_;
  std::size_t max_;
  bool fsync_;
  FileStoreStats stats_;
  mutable std::mutex mutex_;
  std::unordered_map<std::string, CacheEntry> index_;
};

}  // namespace

std::unique_ptr<ICacheStore> make_file_store(const std::string& directory,
                                             std::size_t max_entries,
                                             FileStoreStats* stats) {
  return std::make_unique<FileStore>(directory, max_entries, true, stats);
}

}  // namespace warmstart
