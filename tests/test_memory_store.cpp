#include <doctest.h>

#include <set>

#include "warmstart/storage.hpp"

using namespace warmstart;

namespace {

CacheEntry make_entry(const std::string& key, const std::string& response = "r") {
  CacheEntry e;
  e.key = key;
  e.response = response;
  e.created_at_ms = 1000;
  e.expires_at_ms = 2000;
  return e;
}

}  // namespace

TEST_CASE("memory store put/get/erase") {
  auto store = make_memory_store(10);
  CHECK(store->size() == 0);
  store->put(make_entry("k1", "hello"));
  auto v = store->get("k1");
  REQUIRE(v.has_value());
  CHECK(v->response == "hello");
  CHECK(store->size() == 1);

  CHECK(store->erase("k1"));
  CHECK(!store->get("k1").has_value());
  CHECK(store->size() == 0);
  CHECK(!store->erase("k1"));
}

TEST_CASE("memory store upsert updates in place") {
  auto store = make_memory_store(10);
  store->put(make_entry("k1", "v1"));
  store->put(make_entry("k1", "v2"));
  CHECK(store->size() == 1);
  CHECK(store->get("k1")->response == "v2");
}

TEST_CASE("memory store enforces capacity with LRU eviction") {
  auto store = make_memory_store(2);
  store->put(make_entry("a"));
  store->put(make_entry("b"));
  // Touch "a" so "b" becomes LRU.
  store->get("a");
  store->put(make_entry("c"));
  CHECK(store->size() == 2);
  CHECK(store->get("a").has_value());   // survived (recently used)
  CHECK(store->get("b").has_value() == false);  // evicted
  CHECK(store->get("c").has_value());
}

TEST_CASE("memory store clear and entries") {
  auto store = make_memory_store(10);
  store->put(make_entry("a"));
  store->put(make_entry("b"));
  auto all = store->entries();
  CHECK(all.size() == 2);
  std::set<std::string> keys;
  for (const auto& e : all) keys.insert(e.key);
  CHECK(keys.count("a") == 1);
  CHECK(keys.count("b") == 1);
  store->clear();
  CHECK(store->size() == 0);
}
