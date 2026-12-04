#include <doctest.h>

#include <filesystem>
#include <fstream>
#include <string>

#include "warmstart/storage.hpp"

using namespace warmstart;

namespace {

CacheEntry make_entry(const std::string& key, const std::string& response = "r") {
  CacheEntry e;
  e.key = key;
  e.response = response;
  e.model = "m1";
  e.prompt_version = "v1";
  e.namespace_id = "ns";
  e.tenant_id = "t";
  e.created_at_ms = 1000;
  e.expires_at_ms = 9000;
  return e;
}

std::size_t write_garbage(const std::filesystem::path& dir, const std::string& garbage) {
  std::ofstream out(dir / "wal.log", std::ios::binary | std::ios::app);
  out << garbage;
  out.close();
  return garbage.size();
}

std::filesystem::path tmp_dir(const std::string& name) {
  auto dir = std::filesystem::temp_directory_path() / ("warmstart-test-" + name);
  std::filesystem::remove_all(dir);
  return dir;
}

}  // namespace

TEST_CASE("file store persists across reopen") {
  auto dir = tmp_dir("persist");
  {
    auto store = make_file_store(dir.string(), 100);
    store->put(make_entry("k1", "persisted"));
    store->put(make_entry("k2", "second"));
    store->erase("k2");
  }
  {
    auto store = make_file_store(dir.string(), 100);
    CHECK(store->size() == 1);
    auto v = store->get("k1");
    REQUIRE(v.has_value());
    CHECK(v->response == "persisted");
    CHECK(v->model == "m1");
    CHECK(!store->get("k2").has_value());
  }
  std::filesystem::remove_all(dir);
}

TEST_CASE("file store recovers from corrupted WAL tail") {
  auto dir = tmp_dir("corrupt");
  {
    auto store = make_file_store(dir.string(), 100);
    store->put(make_entry("good1", "one"));
    store->put(make_entry("good2", "two"));
  }
  FileStoreStats stats;
  {
    // Append a torn/partial write to the WAL.
    write_garbage(dir, "{\"op\":\"p\",\"k\":\"bad\",\"e\":{\"key\":\"bad\",...unfin");
    auto store = make_file_store(dir.string(), 100, &stats);
    // Valid prefix survived; corrupt tail truncated.
    CHECK(stats.corrupted_tail_bytes > 0);
    CHECK(stats.replayed_ops >= 2);
    CHECK(store->get("good1").has_value());
    CHECK(store->get("good2").has_value());
    CHECK(!store->get("bad").has_value());
    // Store remains fully operational after recovery.
    store->put(make_entry("after", "recovered"));
    CHECK(store->get("after").has_value());
  }
  {
    FileStoreStats stats2;
    auto store = make_file_store(dir.string(), 100, &stats2);
    CHECK(stats2.corrupted_tail_bytes == 0);
    CHECK(store->get("after").has_value());
  }
  std::filesystem::remove_all(dir);
}

TEST_CASE("file store snapshot round-trips embedding vectors") {
  auto dir = tmp_dir("embedding");
  {
    auto store = make_file_store(dir.string(), 100);
    auto e = make_entry("k1", "resp");
    e.embedding = {0.5f, -0.5f, 1.0f};
    e.params = {0.4, 0.9, 256};
    e.hits = 3;
    store->put(e);
  }
  {
    auto store = make_file_store(dir.string(), 100);
    auto v = store->get("k1");
    REQUIRE(v.has_value());
    REQUIRE(v->embedding.size() == 3);
    CHECK(v->embedding[0] == doctest::Approx(0.5f));
    CHECK(v->embedding[2] == doctest::Approx(1.0f));
    CHECK(v->params.temperature == doctest::Approx(0.4));
    CHECK(v->params.max_tokens == 256);
    CHECK(v->hits == 3);
  }
  std::filesystem::remove_all(dir);
}

TEST_CASE("file store clear wipes state") {
  auto dir = tmp_dir("clear");
  auto store = make_file_store(dir.string(), 100);
  store->put(make_entry("a"));
  store->put(make_entry("b"));
  store->clear();
  CHECK(store->size() == 0);
  auto reopened = make_file_store(dir.string(), 100);
  CHECK(reopened->size() == 0);
  std::filesystem::remove_all(dir);
}
