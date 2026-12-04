// Warmstart - cache admission/reuse policy.
#pragma once

#include <cstdint>
#include <string>

#include "warmstart/types.hpp"

namespace warmstart {

// Tolerances for generation parameters during semantic reuse.
struct ParamTolerance {
  double max_temperature_delta = 0.0;  // |Δ temperature| allowed
  double max_top_p_delta = 0.0;
  bool allow_max_tokens_delta = true;  // max_tokens does not change text
};

// Controls when a cached response may be reused.
struct CachePolicy {
  // Semantic matching.
  double semantic_threshold = 0.94;
  ParamTolerance param_tolerance;

  // When false, the engine behaves as a pure exact-match cache: lookups
  // never embed the query (zero embedding cost on the miss path). Entries
  // still store embeddings so the flag can be enabled later without
  // invalidating the cache.
  bool enable_semantic = true;

  // Metadata gates (all default to strict).
  bool require_same_model = true;
  bool require_same_prompt_version = true;
  bool require_same_tenant = true;
  bool require_same_namespace = true;

  // Content guard: a deterministic second-stage check applied to
  // above-threshold semantic candidates. Rejects reuse when the candidate's
  // original prompt and the incoming prompt disagree on membership of
  // negation or risk-bearing tokens (free/fees/refund/delete/not/never/...).
  // Embedding similarity alone cannot reliably separate "reworded question"
  // from "question with an answer-changing word"; this guard closes that gap
  // for the token families it covers. See README (Limitations).
  bool content_guard = false;

  // Expiration and capacity.
  std::int64_t ttl_ms = 24 * 60 * 60 * 1000;  // 24h
  std::size_t max_entries = 100000;

  // Evaluate whether reusing `candidate` for `req` is permitted.
  // Returns RejectionReason::None if safe to reuse. `similarity` must already
  // be >= semantic_threshold for a semantic hit; this function checks the
  // metadata gates only.
  RejectionReason check_reuse_safety(const CacheRequest& req,
                                     const CacheEntry& candidate,
                                     double similarity) const;

  // Token-level conflict check used by the content guard.
  static bool content_guard_conflict(const std::string& a, const std::string& b);

  // True when a candidate may be considered at all (not expired).
  bool is_expired(const CacheEntry& candidate, std::int64_t now_ms) const;
};

}  // namespace warmstart
