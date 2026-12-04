#include "warmstart/openai_compat.hpp"

#include <curl/curl.h>

#include <cmath>
#include <optional>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace warmstart {
namespace {

std::size_t curl_write_cb(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  auto* out = static_cast<std::string*>(userdata);
  out->append(ptr, size * nmemb);
  return size * nmemb;
}

class OpenAICompatEmbedding : public EmbeddingProvider {
 public:
  explicit OpenAICompatEmbedding(OpenAICompatOptions opts) : opts_(std::move(opts)) {
    curl_global_init(CURL_GLOBAL_DEFAULT);
  }
  ~OpenAICompatEmbedding() override { curl_global_cleanup(); }

  std::vector<float> embed(std::string_view text) override {
    std::string error;
    auto vec = embed_once(text, &error);
    if (vec) return *vec;
    throw std::runtime_error("embedding request failed: " + error);
  }

  std::optional<std::vector<float>> try_embed(std::string_view text, std::string* error) {
    return embed_once(text, error);
  }

  std::size_t dim() const override { return dim_; }
  void set_dim(std::size_t d) { dim_ = d; }
  const char* name() const override { return "openai_compat"; }

  const OpenAICompatOptions& options() const { return opts_; }

 private:
  std::optional<std::vector<float>> embed_once(std::string_view text, std::string* error);

  OpenAICompatOptions opts_;
  std::size_t dim_ = 0;
};

std::optional<std::vector<float>> OpenAICompatEmbedding::embed_once(std::string_view text,
                                                                    std::string* error) {
  CURL* curl = curl_easy_init();
  if (!curl) {
    if (error) *error = "curl init failed";
    return std::nullopt;
  }

  nlohmann::json body;
  body["input"] = std::string(text);
  body["model"] = opts_.model;
  std::string payload = body.dump();

  std::string url = opts_.base_url;
  while (!url.empty() && url.back() == '/') url.pop_back();
  url += "/embeddings";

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
    if (error) *error = "http " + std::to_string(http_code) + ": " + response.substr(0, 200);
    return std::nullopt;
  }

  try {
    auto j = nlohmann::json::parse(response);
    auto data = j.at("data");
    if (!data.is_array() || data.empty()) throw std::runtime_error("empty data");
    auto emb = data.at(0).at("embedding");
    std::vector<float> vec;
    vec.reserve(emb.size());
    for (const auto& v : emb) vec.push_back(static_cast<float>(v.get<double>()));
    // L2 normalize (server embeddings are usually normalized, but be safe).
    double norm = 0.0;
    for (float v : vec) norm += static_cast<double>(v) * v;
    norm = std::sqrt(norm);
    if (norm > 0.0) {
      for (float& v : vec) v = static_cast<float>(v / norm);
    }
    if (dim_ == 0) dim_ = vec.size();
    return vec;
  } catch (const std::exception& e) {
    if (error) *error = std::string("parse: ") + e.what();
    return std::nullopt;
  }
}

}  // namespace

EmbeddingProviderPtr make_openai_compat_embedding(const OpenAICompatOptions& opts,
                                                  std::string* error) {
  std::size_t dim = 0;
  std::string local_error;
  if (!probe_openai_compat_embedding(opts, &dim, &local_error)) {
    if (error) *error = local_error;
    return nullptr;
  }
  auto impl = std::make_unique<OpenAICompatEmbedding>(opts);
  impl->set_dim(dim);
  return EmbeddingProviderPtr(impl.release());
}

bool probe_openai_compat_embedding(const OpenAICompatOptions& opts, std::size_t* dim_out,
                                   std::string* error) {
  OpenAICompatEmbedding impl(opts);
  // First call may pay cold model-load time on the server; retry.
  for (int attempt = 0; attempt < 3; ++attempt) {
    auto vec = impl.try_embed("warmstart probe", error);
    if (vec) {
      if (dim_out) *dim_out = vec->size();
      return true;
    }
  }
  return false;
}

}  // namespace warmstart
