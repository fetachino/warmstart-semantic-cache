#include "warmstart/hashed_ngram.hpp"

#include <cctype>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <unordered_map>

namespace warmstart {
namespace {

std::uint64_t fnv1a(const std::string& s) {
  std::uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h;
}

// Split into lowercase word tokens on non-alphanumeric characters.
std::vector<std::string> tokenize(const std::string& text) {
  std::vector<std::string> tokens;
  std::string cur;
  for (unsigned char c : text) {
    if (std::isalnum(c)) {
      cur.push_back(static_cast<char>(std::tolower(c)));
    } else if (!cur.empty()) {
      tokens.push_back(cur);
      cur.clear();
    }
  }
  if (!cur.empty()) tokens.push_back(cur);
  return tokens;
}

}  // namespace

std::vector<float> HashedNGramEmbedding::embed(std::string_view text_view) {
  const std::string text(text_view);
  std::vector<float> vec(opts_.dim, 0.0f);

  auto add_feature = [&](const std::string& f, double weight) {
    std::uint64_t h = fnv1a(f);
    std::size_t idx = static_cast<std::size_t>(h % opts_.dim);
    // Split sign to reduce collision bias.
    double sign = ((h >> 63) & 1) ? -1.0 : 1.0;
    vec[idx] += static_cast<float>(sign * weight);
  };

  auto words = tokenize(text);

  // Word unigrams and token n-grams.
  for (std::size_t i = 0; i < words.size(); ++i) {
    add_feature("w:" + words[i], 1.0);
    for (int n = opts_.ngram_min; n <= opts_.ngram_max; ++n) {
      if (i + static_cast<std::size_t>(n) > words.size()) break;
      std::string gram;
      for (std::size_t j = i; j < i + static_cast<std::size_t>(n); ++j) {
        if (j > i) gram.push_back(' ');
        gram += words[j];
      }
      add_feature("g:" + gram, 1.0);
    }
    // Character trigrams within the word (subword morphology).
    const std::string& w = words[i];
    for (std::size_t j = 0; j + 3 <= w.size(); ++j) {
      add_feature("c:" + w.substr(j, 3), 0.5);
    }
  }

  // L2 normalize.
  double norm = 0.0;
  for (float v : vec) norm += static_cast<double>(v) * v;
  norm = std::sqrt(norm);
  if (norm > 0.0) {
    for (float& v : vec) v = static_cast<float>(v / norm);
  }
  return vec;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size() || a.empty()) return 0.0;
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) s += static_cast<double>(a[i]) * b[i];
  return s;
}

double dot_bounded(const float* a, const float* b, std::size_t n, double abort_below) {
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    s += static_cast<double>(a[i]) * b[i];
  }
  (void)abort_below;  // simple full loop; pruning handled by caller ordering
  return s;
}

}  // namespace warmstart
