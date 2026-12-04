// Warmstart - built-in hashed n-gram embedding provider.
//
// A deterministic, dependency-free subword embedding: text is lowercased,
// tokenized into words, and word unigrams plus character n-grams are
// FNV-1a-hashed into a fixed-size signed bag-of-features vector that is
// L2-normalized. Similarity is cosine distance on the resulting vector.
//
// This is the offline default provider (same model family as fastText-style
// subword hashing). It is lexical: it captures shared wording and word
// morphology, not deep paraphrase. For transformer-quality semantic matching
// point `embedding.provider = "openai_compat"` at a real embeddings endpoint.
#pragma once

#include <string>

#include "warmstart/embedding.hpp"

namespace warmstart {

struct HashedNGramOptions {
  std::size_t dim = 512;
  int ngram_min = 2;  // token n-gram range (word level)
  int ngram_max = 4;
};

class HashedNGramEmbedding : public EmbeddingProvider {
 public:
  explicit HashedNGramEmbedding(HashedNGramOptions opts = {}) : opts_(opts) {}

  std::vector<float> embed(std::string_view text) override;
  std::size_t dim() const override { return opts_.dim; }
  const char* name() const override { return "hashed_ngram"; }

 private:
  HashedNGramOptions opts_;
};

}  // namespace warmstart
