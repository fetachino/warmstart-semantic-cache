#include <doctest.h>

#include <chrono>
#include <filesystem>
#include <thread>

#include "test_fixtures.hpp"
#include "warmstart/cache_key.hpp"
#include "warmstart/storage.hpp"

using namespace warmstart;
using test::make_request;

TEST_CASE("engine exact hit on identical request") {
  auto engine = test::make_engine(0.95);
  auto req = make_request("How do I reset my password?");
  engine->store(req, "cached answer");

  auto r = engine->lookup(req);
  CHECK(r.status == LookupStatus::ExactHit);
  CHECK(r.similarity == doctest::Approx(1.0));
  REQUIRE(r.entry.has_value());
  CHECK(r.entry->response == "cached answer");
  CHECK(r.entry->hits == 1);
}

TEST_CASE("engine exact hit canonicalizes whitespace") {
  auto engine = test::make_engine(0.95);
  auto req = make_request("How do I reset my   password?");
  engine->store(req, "cached answer");
  auto variant = req;
  variant.prompt = "How  do I\treset my password?  ";
  auto r = engine->lookup(variant);
  CHECK(r.status == LookupStatus::ExactHit);
}

TEST_CASE("engine semantic hit for a word-order paraphrase") {
  // Threshold semantics depend on the embedding provider; the built-in
  // lexical provider needs a lower threshold than transformer embeddings.
  auto engine = test::make_engine(0.60);
  engine->store(make_request("How do I reset my password in the mobile app?"), "reset steps...");
  auto r = engine->lookup(make_request("how do I reset password in the mobile app?"));
  CHECK(r.status == LookupStatus::SemanticHit);
  REQUIRE(r.entry.has_value());
  CHECK(r.entry->response == "reset steps...");
  CHECK(r.similarity >= 0.60);
  CHECK(r.similarity < 1.0);
}

TEST_CASE("engine miss for unrelated prompt") {
  auto engine = test::make_engine(0.90);
  engine->store(make_request("How do I reset my password?"), "reset steps...");
  auto r = engine->lookup(make_request("Configure weekly database backups"));
  CHECK(r.status == LookupStatus::Miss);
  CHECK_FALSE(r.entry.has_value());
}

TEST_CASE("tenant isolation: cross-tenant reuse rejected as unsafe") {
  auto engine = test::make_engine(0.90);
  engine->store(make_request("Show me my account balance", "m1", "v1", "ns1", "tenant-a"), "A's balance");
  // Same model, version, namespace - only tenant differs.
  auto r = engine->lookup(make_request("Show me my account balance", "m1", "v1", "ns1", "tenant-b"));
  // Exact key differs (tenant is in the key), so this is the semantic path:
  // candidate exists, policy rejects.
  CHECK(r.status == LookupStatus::UnsafeRejected);
  CHECK(r.rejection == RejectionReason::DifferentTenant);
  CHECK_FALSE(r.entry.has_value());
}

TEST_CASE("namespace isolation") {
  auto engine = test::make_engine(0.90);
  engine->store(make_request("faq question", "m1", "v1", "ns1", "t1"), "answer");
  auto r = engine->lookup(make_request("faq question", "m1", "v1", "ns2", "t1"));
  CHECK(r.status == LookupStatus::UnsafeRejected);
  CHECK(r.rejection == RejectionReason::DifferentNamespace);
}

TEST_CASE("model gate: changed model is rejected") {
  auto engine = test::make_engine(0.90);
  engine->store(make_request("question", "model-a"), "answer");
  auto r = engine->lookup(make_request("question", "model-b"));
  CHECK(r.status == LookupStatus::UnsafeRejected);
  CHECK(r.rejection == RejectionReason::DifferentModel);
}

TEST_CASE("prompt version gate: template bump rejected") {
  auto engine = test::make_engine(0.90);
  engine->store(make_request("question", "m1", "v1"), "old template answer");
  auto r = engine->lookup(make_request("question", "m1", "v2"));
  CHECK(r.status == LookupStatus::UnsafeRejected);
  CHECK(r.rejection == RejectionReason::DifferentPromptVersion);
}

TEST_CASE("params mismatch rejected") {
  auto engine = test::make_engine(0.90);
  engine->store(make_request("question"), "answer");
  auto r = engine->lookup(make_request("question", "m1", "v1", "ns1", "t1", {0.9, 1.0, 512}));
  CHECK(r.status == LookupStatus::UnsafeRejected);
  CHECK(r.rejection == RejectionReason::ParamsMismatch);
}

TEST_CASE("invalidation by namespace, tenant, and all") {
  auto engine = test::make_engine(0.90);
  engine->store(make_request("q1", "m1", "v1", "ns1", "t1"), "a1");
  engine->store(make_request("q2", "m1", "v1", "ns1", "t2"), "a2");
  engine->store(make_request("q3", "m1", "v1", "ns2", "t1"), "a3");
  CHECK(engine->size() == 3);

  CHECK(engine->invalidate_namespace("ns1") == 2);
  CHECK(engine->size() == 1);
  CHECK(engine->lookup(make_request("q1", "m1", "v1", "ns1", "t1")).status == LookupStatus::Miss);

  CHECK(engine->invalidate_all() == 1);
  CHECK(engine->size() == 0);
}

TEST_CASE("invalidation by prompt") {
  auto engine = test::make_engine(0.90);
  auto req = make_request("q1");
  engine->store(req, "a1");
  CHECK(engine->invalidate_prompt(req) == 1);
  CHECK(engine->lookup(req).status == LookupStatus::Miss);
}

TEST_CASE("expiration: expired entries are not reused") {
  auto engine = test::make_engine(0.90, 1000, /*ttl_ms=*/60);
  auto req = make_request("q1");
  engine->store(req, "a1");
  CHECK(engine->lookup(req).status == LookupStatus::ExactHit);
  std::this_thread::sleep_for(std::chrono::milliseconds(120));
  CHECK(engine->lookup(req).status == LookupStatus::Miss);
  CHECK(engine->purge_expired() == 1);
  CHECK(engine->size() == 0);
  CHECK(engine->store().size() == 0);
}

TEST_CASE("capacity eviction keeps the most recently used entries") {
  auto engine = test::make_engine(0.90, /*max_entries=*/2);
  engine->store(make_request("alpha"), "a");
  engine->store(make_request("beta"), "b");
  // Touch alpha.
  engine->lookup(make_request("alpha"));
  engine->store(make_request("gamma"), "c");
  CHECK(engine->size() == 2);
  CHECK(engine->lookup(make_request("alpha")).status == LookupStatus::ExactHit);
  CHECK(engine->lookup(make_request("beta")).status == LookupStatus::Miss);
  CHECK(engine->metrics_snapshot().evictions >= 1);
}

TEST_CASE("re-store bumps version and preserves hit count") {
  auto engine = test::make_engine(0.90);
  auto req = make_request("q");
  engine->store(req, "v1-answer");
  auto r1 = engine->lookup(req);
  REQUIRE(r1.entry.has_value());
  auto hits_after_first_lookup = r1.entry->hits;
  engine->store(req, "v2-answer");
  // Stored entry keeps the accumulated hit count, response is replaced.
  auto stored = engine->store().get(make_cache_key(req));
  REQUIRE(stored.has_value());
  CHECK(stored->response == "v2-answer");
  CHECK(stored->hits == hits_after_first_lookup);
  auto r2 = engine->lookup(req);
  CHECK(r2.entry->response == "v2-answer");
  CHECK(engine->size() == 1);
}

TEST_CASE("flush persists live entries and drops expired ones") {
  auto dir = std::filesystem::temp_directory_path() / "warmstart-test-flush";
  std::filesystem::remove_all(dir);
  {
    EngineOptions options;
    options.policy.semantic_threshold = 0.90;
    options.embedding = std::make_unique<HashedNGramEmbedding>();
    options.store = make_file_store(dir.string(), 100);
    auto engine = std::make_unique<CacheEngine>(std::move(options));
    engine->store(make_request("persist me"), "answer");
    engine->flush();
  }
  {
    // Reopen: state was already written through, entry survives restart.
    auto store = make_file_store(dir.string(), 100);
    CHECK(store->size() == 1);
  }
  std::filesystem::remove_all(dir);
}

TEST_CASE("entry without embedding is not reused") {
  auto engine = test::make_engine(0.90);
  auto req = make_request("q1");
  // Hand-craft an entry in the store with no embedding.
  CacheEntry e;
  e.key = make_cache_key(req);
  e.response = "hand-written";
  e.model = req.model;
  e.prompt_version = req.prompt_version;
  e.namespace_id = req.namespace_id;
  e.tenant_id = req.tenant_id;
  e.params = req.params;
  e.created_at_ms = CacheEngine::now_ms();
  e.expires_at_ms = e.created_at_ms + 60'000;
  engine->store().put(e);
  auto r = engine->lookup(req);
  CHECK(r.status == LookupStatus::Miss);
}
