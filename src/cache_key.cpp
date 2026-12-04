#include "warmstart/cache_key.hpp"

#include <cctype>

#include "warmstart/sha256.hpp"

namespace warmstart {

std::string canonicalize_prompt(const std::string& prompt) {
  std::string out;
  out.reserve(prompt.size());
  bool in_ws = false;
  bool started = false;
  for (unsigned char c : prompt) {
    if (std::isspace(c)) {
      in_ws = true;
      continue;
    }
    if (in_ws && started) out.push_back(' ');
    in_ws = false;
    started = true;
    out.push_back(static_cast<char>(c));
  }
  return out;
}

// Length-prefix component to avoid ambiguity.
namespace {
void append_lp(std::string& out, const std::string& s) {
  out += std::to_string(s.size());
  out.push_back(':');
  out += s;
  out.push_back('|');
}
}  // namespace

std::string make_cache_key(const CacheRequest& req) {
  std::string canon = canonicalize_prompt(req.prompt);
  std::string composite;
  append_lp(composite, req.namespace_id);
  append_lp(composite, req.tenant_id);
  append_lp(composite, req.model);
  append_lp(composite, req.prompt_version);
  append_lp(composite, std::to_string(req.params.temperature));
  append_lp(composite, std::to_string(req.params.top_p));
  append_lp(composite, std::to_string(req.params.max_tokens));
  append_lp(composite, canon);
  return sha256_hex(composite);
}

}  // namespace warmstart
