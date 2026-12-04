#include "warmstart/openai_chat.hpp"

#include <curl/curl.h>

#include <optional>

#include <nlohmann/json.hpp>

namespace warmstart {
namespace {

std::size_t curl_write_cb(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  auto* out = static_cast<std::string*>(userdata);
  out->append(ptr, size * nmemb);
  return size * nmemb;
}

class OpenAIChatProvider : public IInferenceProvider {
 public:
  explicit OpenAIChatProvider(OpenAIChatOptions opts) : opts_(std::move(opts)) {
    curl_global_init(CURL_GLOBAL_DEFAULT);
  }
  ~OpenAIChatProvider() override { curl_global_cleanup(); }

  Completion complete(const CacheRequest& req) override {
    Completion c;
    auto t0 = std::chrono::steady_clock::now();
    // Retries: local inference servers can stall behind other GPU work; a
    // single slow call should not fail the whole request path.
    std::string error;
    std::optional<std::string> text;
    for (int attempt = 0; attempt < 2 && !text; ++attempt) {
      text = chat_once(req.prompt, &error);
    }
    auto t1 = std::chrono::steady_clock::now();
    c.latency_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    if (!text) {
      throw std::runtime_error("chat completion failed: " + error);
    }
    c.text = *text;
    c.provider_name = name();
    return c;
  }

  const char* name() const override { return "openai_compat_chat"; }

  std::optional<std::string> chat_once(const std::string& prompt, std::string* error) {
    CURL* curl = curl_easy_init();
    if (!curl) {
      if (error) *error = "curl init failed";
      return std::nullopt;
    }
    nlohmann::json body;
    body["model"] = opts_.model;
    nlohmann::json messages = nlohmann::json::array();
    if (!opts_.system_prompt.empty()) {
      messages.push_back({{"role", "system"}, {"content", opts_.system_prompt}});
    }
    messages.push_back({{"role", "user"}, {"content", prompt}});
    body["messages"] = messages;
    body["stream"] = false;
    std::string payload = body.dump();

    std::string url = opts_.base_url;
    while (!url.empty() && url.back() == '/') url.pop_back();
    url += "/chat/completions";

    std::string response;
    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    if (!opts_.api_key.empty()) {
      headers = curl_slist_append(headers, ("Authorization: Bearer " + opts_.api_key).c_str());
    }
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(payload.size()));
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, static_cast<long>(opts_.timeout_ms));
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);

    CURLcode rc = curl_easy_perform(curl);
    long http_code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    if (rc != CURLE_OK) {
      if (error) *error = std::string("curl: ") + curl_easy_strerror(rc);
      return std::nullopt;
    }
    if (http_code != 200) {
      if (error) *error = "http " + std::to_string(http_code) + ": " + response.substr(0, 300);
      return std::nullopt;
    }
    try {
      auto j = nlohmann::json::parse(response);
      return j.at("choices").at(0).at("message").at("content").get<std::string>();
    } catch (const std::exception& e) {
      if (error) *error = std::string("parse: ") + e.what();
      return std::nullopt;
    }
  }

 private:
  OpenAIChatOptions opts_;
};

}  // namespace

InferenceProviderPtr make_openai_chat_provider(const OpenAIChatOptions& opts, std::string* error) {
  std::string local_error;
  if (!probe_openai_chat(opts, &local_error)) {
    if (error) *error = local_error;
    return nullptr;
  }
  return InferenceProviderPtr(new OpenAIChatProvider(opts));
}

bool probe_openai_chat(const OpenAIChatOptions& opts, std::string* error) {
  // The first call may pay cold model-load time on the server; probe with a
  // generous timeout and retry.
  for (int attempt = 0; attempt < 3; ++attempt) {
    OpenAIChatOptions quick = opts;
    quick.timeout_ms = 60000;
    OpenAIChatProvider probe(quick);
    std::string local_error;
    auto text = probe.chat_once("Reply with the single word: ready", &local_error);
    if (text) return true;
    if (error) *error = local_error;
  }
  return false;
}

}  // namespace warmstart
