// Warmstart - embedding provider interface.
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace warmstart {

// A text embedding provider. Implementations must return L2-normalized
// vectors so cosine similarity reduces to a dot product.
class EmbeddingProvider {
 public:
  virtual ~EmbeddingProvider() = default;

  // Embed a single text. Deterministic for the same input and config.
  virtual std::vector<float> embed(std::string_view text) = 0;

  // Dimensionality of returned vectors.
  virtual std::size_t dim() const = 0;

  // Human-readable provider name for logs and metrics.
  virtual const char* name() const = 0;
};

// Cosine similarity of (assumed L2-normalized) vectors.
double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b);

// Dot product with early-exit: stops once the remaining weight cannot lift
// the partial sum above `abort_below` (used to prune candidate scans).
double dot_bounded(const float* a, const float* b, std::size_t n, double abort_below);

using EmbeddingProviderPtr = std::unique_ptr<EmbeddingProvider>;

}  // namespace warmstart
