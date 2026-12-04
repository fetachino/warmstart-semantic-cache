#include "warmstart/policy.hpp"

#include <cmath>
#include <cctype>
#include <unordered_set>

namespace warmstart {

bool CachePolicy::is_expired(const CacheEntry& candidate, std::int64_t now_ms) const {
  return now_ms >= candidate.expires_at_ms;
}

RejectionReason CachePolicy::check_reuse_safety(const CacheRequest& req,
                                                const CacheEntry& candidate,
                                                double similarity) const {
  if (similarity < semantic_threshold) return RejectionReason::BelowThreshold;

  if (require_same_namespace && candidate.namespace_id != req.namespace_id) {
    return RejectionReason::DifferentNamespace;
  }
  if (require_same_tenant && candidate.tenant_id != req.tenant_id) {
    return RejectionReason::DifferentTenant;
  }
  if (require_same_model && candidate.model != req.model) {
    return RejectionReason::DifferentModel;
  }
  if (require_same_prompt_version && candidate.prompt_version != req.prompt_version) {
    return RejectionReason::DifferentPromptVersion;
  }

  const auto& tol = param_tolerance;
  if (std::fabs(candidate.params.temperature - req.params.temperature) > tol.max_temperature_delta ||
      std::fabs(candidate.params.top_p - req.params.top_p) > tol.max_top_p_delta ||
      (!tol.allow_max_tokens_delta && candidate.params.max_tokens != req.params.max_tokens)) {
    return RejectionReason::ParamsMismatch;
  }
  if (content_guard && content_guard_conflict(req.prompt, candidate.request_prompt)) {
    return RejectionReason::ContentGuard;
  }
  return RejectionReason::None;
}

namespace {

// Tokenize: lowercase alphanumeric runs; apostrophes removed so
// "can't" -> "cant", "don't" -> "dont".
std::unordered_set<std::string> tokenize(const std::string& text) {
  std::unordered_set<std::string> tokens;
  std::string cur;
  for (unsigned char c : text) {
    if (c == '\'') continue;  // drop apostrophes
    if (std::isalnum(c)) {
      cur.push_back(static_cast<char>(std::tolower(c)));
    } else if (!cur.empty()) {
      tokens.insert(cur);
      cur.clear();
    }
  }
  if (!cur.empty()) tokens.insert(cur);
  return tokens;
}

// Negation and risk-bearing token families. Membership of these tokens must
// agree between the stored prompt and the incoming prompt for semantic reuse
// to be considered safe.
const std::unordered_set<std::string>& guard_tokens() {
  static const std::unordered_set<std::string> kTokens = {
      // negation / conditionality
      "not", "no", "never", "without", "cannot", "cant", "dont", "doesnt",
      "didnt", "wont", "isnt", "arent", "wasnt", "werent", "instead",
      "except", "unless", "exclude", "excluding", "only",
      // money / scope
      "free", "fee", "fees", "refund", "refunds", "charge", "charges",
      "charged", "price", "pricing", "cost", "costs", "paid", "pay",
      "paying", "trial", "upgrade", "downgrade",
      // destructive / scope
      "delete", "deleted", "deleting", "permanently", "permanently-removed",
      "remove", "removed", "cancel", "canceled", "cancelation", "purge",
      "wipe", "erase", "recover", "restore",
      // data movement / privacy
      "share", "shared", "sharing", "export", "transfer", "private",
      "public",
  };
  return kTokens;
}

}  // namespace

bool CachePolicy::content_guard_conflict(const std::string& a, const std::string& b) {
  auto ta = tokenize(a);
  auto tb = tokenize(b);
  const auto& watch = guard_tokens();
  for (const auto& t : watch) {
    bool in_a = ta.count(t) > 0;
    bool in_b = tb.count(t) > 0;
    if (in_a != in_b) return true;
  }
  return false;
}

}  // namespace warmstart
