#include "warmstart/engine_factory.hpp"

#include "warmstart/hashed_ngram.hpp"
#include "warmstart/openai_chat.hpp"
#include "warmstart/openai_compat.hpp"

namespace warmstart {

std::unique_ptr<CacheEngine> make_engine_from_config(const Config& config, std::string* error) {
  EmbeddingProviderPtr embedding;
  if (config.embedding.provider == "hashed_ngram") {
    HashedNGramOptions opts;
    opts.dim = config.embedding.dim;
    opts.ngram_min = config.embedding.ngram_min;
    opts.ngram_max = config.embedding.ngram_max;
    embedding = std::make_unique<HashedNGramEmbedding>(opts);
  } else if (config.embedding.provider == "openai_compat") {
    OpenAICompatOptions opts;
    opts.base_url = config.embedding.base_url;
    opts.model = config.embedding.model;
    opts.timeout_ms = config.embedding.timeout_ms;
    opts.api_key = config.embedding.api_key;
    std::string local_error;
    embedding = make_openai_compat_embedding(opts, &local_error);
    if (!embedding) {
      if (error) *error = "embedding provider '" + config.embedding.provider + "': " + local_error;
      return nullptr;
    }
  } else {
    if (error) *error = "unknown embedding provider: " + config.embedding.provider;
    return nullptr;
  }

  std::unique_ptr<ICacheStore> store;
  if (config.storage.backend == "memory") {
    store = make_memory_store(config.storage.max_entries);
  } else if (config.storage.backend == "file") {
    FileStoreStats stats;
    store = make_file_store(config.storage.path, config.storage.max_entries, &stats);
  } else {
    if (error) *error = "unknown storage backend: " + config.storage.backend;
    return nullptr;
  }

  EngineOptions options;
  options.policy = config.policy;
  options.embedding = std::move(embedding);
  options.store = std::move(store);
  return std::make_unique<CacheEngine>(std::move(options));
}

InferenceProviderPtr make_provider_from_config(const Config& config, std::string* error) {
  OpenAIChatOptions opts;
  opts.base_url = config.llm.base_url;
  opts.model = config.llm.model;
  opts.timeout_ms = config.llm.timeout_ms;
  opts.api_key = config.llm.api_key;
  std::string local_error;
  auto provider = make_openai_chat_provider(opts, &local_error);
  if (!provider) {
    if (error) *error = "llm provider '" + config.llm.model + "': " + local_error;
    return nullptr;
  }
  return provider;
}

}  // namespace warmstart
