#include <doctest.h>

#include "test_fixtures.hpp"
#include "warmstart/policy.hpp"

using namespace warmstart;
using test::make_request;

namespace {

CacheEntry entry_from(const CacheRequest& req) {
  CacheEntry e;
  e.key = "k";
  e.response = "resp";
  e.model = req.model;
  e.prompt_version = req.prompt_version;
  e.namespace_id = req.namespace_id;
  e.tenant_id = req.tenant_id;
  e.params = req.params;
  e.created_at_ms = 1000;
  e.expires_at_ms = 10'000;
  return e;
}

}  // namespace

TEST_CASE("policy accepts matching metadata above threshold") {
  CachePolicy p;
  p.semantic_threshold = 0.90;
  auto req = make_request("x");
  auto entry = entry_from(req);
  CHECK(p.check_reuse_safety(req, entry, 0.95) == RejectionReason::None);
}

TEST_CASE("policy rejects below threshold") {
  CachePolicy p;
  p.semantic_threshold = 0.90;
  auto req = make_request("x");
  CHECK(p.check_reuse_safety(req, entry_from(req), 0.89) == RejectionReason::BelowThreshold);
}

TEST_CASE("policy metadata gates") {
  CachePolicy p;
  p.semantic_threshold = 0.90;
  auto req = make_request("x");

  SUBCASE("model mismatch") {
    auto entry = entry_from(req);
    entry.model = "other-model";
    CHECK(p.check_reuse_safety(req, entry, 0.99) == RejectionReason::DifferentModel);
  }
  SUBCASE("prompt version mismatch") {
    auto entry = entry_from(req);
    entry.prompt_version = "v2";
    CHECK(p.check_reuse_safety(req, entry, 0.99) == RejectionReason::DifferentPromptVersion);
  }
  SUBCASE("tenant mismatch") {
    auto entry = entry_from(req);
    entry.tenant_id = "other";
    CHECK(p.check_reuse_safety(req, entry, 0.99) == RejectionReason::DifferentTenant);
  }
  SUBCASE("namespace mismatch") {
    auto entry = entry_from(req);
    entry.namespace_id = "other";
    CHECK(p.check_reuse_safety(req, entry, 0.99) == RejectionReason::DifferentNamespace);
  }
  SUBCASE("temperature beyond tolerance") {
    auto entry = entry_from(req);
    entry.params.temperature = req.params.temperature + 0.1;
    CHECK(p.check_reuse_safety(req, entry, 0.99) == RejectionReason::ParamsMismatch);
  }
  SUBCASE("temperature within tolerance passes") {
    CachePolicy tolerant = p;
    tolerant.param_tolerance.max_temperature_delta = 0.2;
    auto entry = entry_from(req);
    entry.params.temperature = req.params.temperature + 0.1;
    CHECK(tolerant.check_reuse_safety(req, entry, 0.99) == RejectionReason::None);
  }
  SUBCASE("relaxed gates allow cross-model reuse") {
    CachePolicy relaxed = p;
    relaxed.require_same_model = false;
    auto entry = entry_from(req);
    entry.model = "other-model";
    CHECK(relaxed.check_reuse_safety(req, entry, 0.99) == RejectionReason::None);
  }
}

TEST_CASE("content guard rejects answer-changing token conflicts") {
  CachePolicy p;
  p.semantic_threshold = 0.80;
  p.content_guard = true;
  auto req = make_request("How do I reset my password in the mobile app?");

  SUBCASE("negated variant") {
    auto entry = entry_from(req);
    entry.request_prompt = "Why can't I reset my password in the mobile app?";
    CHECK(p.check_reuse_safety(req, entry, 0.91) == RejectionReason::ContentGuard);
  }
  SUBCASE("scope edit adds a risk token") {
    auto entry = entry_from(req);
    entry.request_prompt = "How do I reset my password in the mobile app without paying any fees?";
    CHECK(p.check_reuse_safety(req, entry, 0.87) == RejectionReason::ContentGuard);
  }
  SUBCASE("safe paraphrase with identical guard tokens passes") {
    auto entry = entry_from(req);
    entry.request_prompt = "How do you reset a password on the mobile app?";
    CHECK(p.check_reuse_safety(req, entry, 0.87) == RejectionReason::None);
  }
  SUBCASE("word swap outside the guard lexicon is not caught (documented limitation)") {
    auto entry = entry_from(req);
    entry.request_prompt = "How do I reset my username in the mobile app?";
    CHECK(p.check_reuse_safety(req, entry, 0.95) == RejectionReason::None);
  }
  SUBCASE("guard disabled ignores the conflict") {
    CachePolicy off = p;
    off.content_guard = false;
    auto entry = entry_from(req);
    entry.request_prompt = "Why can't I reset my password in the mobile app?";
    CHECK(off.check_reuse_safety(req, entry, 0.91) == RejectionReason::None);
  }
}

TEST_CASE("expiry detection") {
  CachePolicy p;
  auto entry = entry_from(make_request("x"));
  CHECK_FALSE(p.is_expired(entry, 9'999));
  CHECK(p.is_expired(entry, 10'000));
}
