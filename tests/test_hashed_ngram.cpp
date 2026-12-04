#include <doctest.h>

#include <cmath>
#include <string>

#include "warmstart/embedding.hpp"
#include "warmstart/hashed_ngram.hpp"

using namespace warmstart;

TEST_CASE("hashed n-gram embedding is deterministic and normalized") {
  HashedNGramEmbedding emb;
  auto a = emb.embed("How do I reset my password?");
  auto b = emb.embed("How do I reset my password?");
  CHECK(a.size() == emb.dim());
  REQUIRE(a.size() == b.size());
  for (std::size_t i = 0; i < a.size(); ++i) CHECK(a[i] == doctest::Approx(b[i]).epsilon(1e-9));

  double norm = 0.0;
  for (double v : a) norm += v * v;
  CHECK(norm == doctest::Approx(1.0).epsilon(1e-6));
}

TEST_CASE("similarity ordering matches intuition") {
  HashedNGramEmbedding emb;
  auto identical = cosine_similarity(emb.embed("refund policy for orders"), emb.embed("refund policy for orders"));
  auto paraphrase = cosine_similarity(emb.embed("refund policy for orders"),
                                      emb.embed("what is the policy for refunds on orders"));
  auto unrelated = cosine_similarity(emb.embed("refund policy for orders"),
                                     emb.embed("configure database backups weekly"));

  CHECK(identical == doctest::Approx(1.0).epsilon(1e-6));
  CHECK(paraphrase > unrelated);
  CHECK(paraphrase > 0.3);
  CHECK(unrelated < paraphrase);
}

TEST_CASE("empty and non-ASCII input do not crash") {
  HashedNGramEmbedding emb;
  auto e = emb.embed("");
  double norm = 0.0;
  for (double v : e) norm += v * v;
  CHECK(std::fabs(norm) < 1e-12);
  auto u = emb.embed("naïve café — résumé");  // UTF-8 bytes
  CHECK(u.size() == emb.dim());
}

TEST_CASE("cosine_similarity handles mismatched dims") {
  std::vector<float> a = {1.0f, 0.0f};
  std::vector<float> b = {1.0f, 0.0f, 0.0f};
  CHECK(cosine_similarity(a, b) == 0.0);
  CHECK(cosine_similarity(a, a) == doctest::Approx(1.0));
}
