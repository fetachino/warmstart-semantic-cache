// Warmstart - OpenAI-compatible embeddings client.
//
// Talks to any endpoint implementing POST {base_url}/embeddings with
// {"input": ..., "model": ...} and response shape
// {"data":[{"embedding":[...]}]}. Works with Ollama (http://localhost:11434/v1)
// and OpenAI itself.
#pragma once

#include <string>

#include "warmstart/embedding.hpp"

namespace warmstart {

struct OpenAICompatOptions {
  std::string base_url;   // e.g. http://localhost:11434/v1
  std::string model;      // e.g. all-minilm
  int timeout_ms = 10000;
  std::string api_key;    // optional
};

// Returns nullptr (and sets `error`) when the endpoint is unreachable or
// returns a malformed payload.
EmbeddingProviderPtr make_openai_compat_embedding(const OpenAICompatOptions& opts,
                                                  std::string* error = nullptr);

// Cheap reachability probe: performs one embedding call and reports the
// dimension or the error.
bool probe_openai_compat_embedding(const OpenAICompatOptions& opts,
                                   std::size_t* dim_out, std::string* error);

}  // namespace warmstart
