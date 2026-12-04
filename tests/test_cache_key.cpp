#include <doctest.h>

#include "test_fixtures.hpp"
#include "warmstart/cache_key.hpp"
#include "warmstart/sha256.hpp"

using namespace warmstart;
using test::make_request;

TEST_CASE("sha256 matches known vectors") {
  // FIPS 180-4 test vectors.
  CHECK(sha256_hex("") ==
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(sha256_hex("abc") ==
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  // > 64-byte input exercises multi-block path.
  CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

TEST_CASE("canonicalize_prompt collapses whitespace") {
  CHECK(canonicalize_prompt("  hello   world  ") == "hello world");
  CHECK(canonicalize_prompt("a\t\r\nb") == "a b");
}

TEST_CASE("cache key is metadata-aware") {
  auto base = make_request("What is the refund policy?");
  auto key = make_cache_key(base);

  SUBCASE("whitespace differences canonicalize to the same key") {
    auto variant = base;
    variant.prompt = "What   is\nthe refund   policy?\t";
    CHECK(make_cache_key(variant) == key);
  }

  SUBCASE("different model changes the key") {
    auto variant = base;
    variant.model = "m2";
    CHECK(make_cache_key(variant) != key);
  }

  SUBCASE("different prompt version changes the key") {
    auto variant = base;
    variant.prompt_version = "v2";
    CHECK(make_cache_key(variant) != key);
  }

  SUBCASE("different tenant changes the key") {
    auto variant = base;
    variant.tenant_id = "other";
    CHECK(make_cache_key(variant) != key);
  }

  SUBCASE("different namespace changes the key") {
    auto variant = base;
    variant.namespace_id = "other-ns";
    CHECK(make_cache_key(variant) != key);
  }

  SUBCASE("different temperature changes the key") {
    auto variant = base;
    variant.params.temperature = 0.9;
    CHECK(make_cache_key(variant) != key);
  }
}

TEST_CASE("key components are length-prefixed (no separator ambiguity)") {
  // "ab" + "c" vs "a" + "bc" must not collide.
  CacheRequest r1 = test::make_request("c");
  r1.namespace_id = "ab";
  CacheRequest r2 = test::make_request("bc");
  r2.namespace_id = "a";
  r2.tenant_id = "t1";
  // Both would flatten to "abc" without length prefixes.
  CHECK(make_cache_key(r1) != make_cache_key(r2));
}
