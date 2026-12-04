// Warmstart - OpenAI-compatible chat completion client.
//
// Works with any POST {base_url}/chat/completions endpoint (OpenAI,
// Ollama /v1, vLLM, LM Studio).
#pragma once

#include "warmstart/inference_provider.hpp"

namespace warmstart {

struct OpenAIChatOptions {
  std::string base_url;    // e.g. http://localhost:11434/v1
  std::string model;       // e.g. qwen2.5:1.5b
  int timeout_ms = 120000;
  std::string api_key;     // optional
  // System prompt prepended to every completion.
  std::string system_prompt;
};

InferenceProviderPtr make_openai_chat_provider(const OpenAIChatOptions& opts,
                                               std::string* error = nullptr);

// Cheap reachability probe: POSTs one tiny completion.
bool probe_openai_chat(const OpenAIChatOptions& opts, std::string* error);

}  // namespace warmstart
