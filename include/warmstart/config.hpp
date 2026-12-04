// Warmstart - runtime configuration.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "warmstart/policy.hpp"

namespace warmstart {

struct EmbeddingConfig {
  // "hashed_ngram" (built-in, offline) or "openai_compat" (any
  // OpenAI-compatible /v1/embeddings endpoint, e.g. Ollama).
  std::string provider = "hashed_ngram";
  std::size_t dim = 512;              // hashed_ngram dimensionality
  int ngram_min = 2;                  // hashed_ngram token n-gram range
  int ngram_max = 4;
  std::string base_url;               // openai_compat, e.g. http://localhost:11434/v1
  std::string model;                  // openai_compat model name
  int timeout_ms = 10000;
  std::string api_key;                // optional Bearer token
};

struct StorageConfig {
  std::string backend = "memory";     // "memory" or "file"
  std::string path;                   // directory for "file"
  std::size_t max_entries = 100000;
  bool fsync = true;                  // durability of WAL writes
};

struct ServerConfig {
  int port = 8125;
  std::string static_dir = "demo/dashboard";  // dashboard assets
};

struct LlmConfig {
  // OpenAI-compatible chat endpoint, e.g. Ollama http://localhost:11434/v1
  std::string base_url;
  std::string model;
  int timeout_ms = 120000;
  std::string api_key;
};

struct Config {
  EmbeddingConfig embedding;
  StorageConfig storage;
  ServerConfig server;
  LlmConfig llm;
  CachePolicy policy;

  static Config from_json_file(const std::string& path);
  static Config from_json_string(const std::string& json);
  std::string to_json_string() const;
};

}  // namespace warmstart
