#include <doctest.h>

#include "test_fixtures.hpp"
#include "warmstart/cached_completer.hpp"
#include "warmstart/inference_provider.hpp"

using namespace warmstart;
using test::make_request;

TEST_CASE("completer: cold miss then exact hit with measured latencies") {
  auto engine = test::make_engine(0.90);
  MockInferenceProvider provider(50);
  CachedCompleter completer(*engine, provider);
  auto req = make_request("cold request");

  auto first = completer.complete(req);
  CHECK(first.cache_status == LookupStatus::Miss);
  CHECK(first.provider_latency_us >= 45000);  // paid the simulated 50ms
  CHECK_FALSE(first.served_from_cache);

  auto second = completer.complete(req);
  CHECK(second.cache_status == LookupStatus::ExactHit);
  CHECK(second.served_from_cache);
  CHECK(second.provider_latency_us == 0);
  CHECK(second.total_latency_us < first.total_latency_us / 4);
  CHECK(second.text == first.text);
}

TEST_CASE("completer: semantic hit avoids provider") {
  // Threshold is provider-relative; the built-in lexical provider needs a
  // lower threshold than transformer embeddings (see README).
  auto engine = test::make_engine(0.70);
  MockInferenceProvider provider(30);
  CachedCompleter completer(*engine, provider);
  completer.complete(make_request("reset my password please"));
  auto outcome = completer.complete(make_request("please reset my password"));
  CHECK(outcome.cache_status == LookupStatus::SemanticHit);
  CHECK(outcome.served_from_cache);
  CHECK(outcome.similarity >= 0.70);
}

TEST_CASE("completer: unsafe rejection still invokes the provider") {
  auto engine = test::make_engine(0.90);
  MockInferenceProvider provider(5);
  CachedCompleter completer(*engine, provider);
  completer.complete(make_request("account balance question", "m1", "v1", "ns1", "tenant-a"));
  auto outcome = completer.complete(make_request("account balance question", "m1", "v1", "ns1", "tenant-b"));
  CHECK(outcome.cache_status == LookupStatus::UnsafeRejected);
  CHECK_FALSE(outcome.served_from_cache);
  CHECK(outcome.rejection == RejectionReason::DifferentTenant);
  CHECK(outcome.provider_latency_us > 0);
}

TEST_CASE("completer metrics track the decision flow") {
  auto engine = test::make_engine(0.90);
  MockInferenceProvider provider(1);
  CachedCompleter completer(*engine, provider);
  auto req = make_request("metrics prompt");
  completer.complete(req);
  completer.complete(req);
  auto m = engine->metrics_snapshot();
  CHECK(m.lookups == 2);
  CHECK(m.exact_hits == 1);
  CHECK(m.misses == 1);
  CHECK(m.stores == 1);
  CHECK(m.hit_rate() == doctest::Approx(0.5));
}
