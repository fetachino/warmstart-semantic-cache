// Warmstart - semantic response cache and inference optimization layer.
// Core data types shared across the engine.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace warmstart {

// Generation parameters that are part of a request's cache identity.
struct GenerationParams {
  double temperature = 0.7;
  double top_p = 1.0;
  int max_tokens = 1024;

  bool operator==(const GenerationParams& o) const {
    return temperature == o.temperature && top_p == o.top_p && max_tokens == o.max_tokens;
  }
};

// A request as it enters the cache layer.
struct CacheRequest {
  std::string prompt;           // raw prompt text
  std::string model;            // e.g. "qwen2.5:1.5b"
  std::string prompt_version;   // version of the prompt template, e.g. "v2"
  std::string namespace_id;     // logical cache namespace, e.g. "support-bot"
  std::string tenant_id;        // tenant isolation key
  GenerationParams params;
};

// A stored cache entry.
struct CacheEntry {
  std::string key;              // canonical exact-match key (sha256)
  std::string response;         // cached completion text
  std::string request_prompt;   // prompt that produced the response (debug/demo)
  std::vector<float> embedding; // L2-normalized embedding of the prompt
  std::string model;
  std::string prompt_version;
  std::string namespace_id;
  std::string tenant_id;
  GenerationParams params;
  std::int64_t created_at_ms = 0;
  std::int64_t expires_at_ms = 0;
  std::uint64_t version = 1;    // entry version, bumped on re-store
  std::uint64_t hits = 0;       // number of times reused
};

// Outcome of a cache lookup.
enum class LookupStatus {
  Miss,            // nothing reusable found
  ExactHit,        // canonical key match
  SemanticHit,     // similarity above threshold, all policy gates passed
  UnsafeRejected,  // similar candidate found but policy rejected reuse
};

const char* lookup_status_name(LookupStatus s);

// Why a semantically similar candidate was rejected (UnsafeRejected).
enum class RejectionReason {
  None,
  DifferentModel,
  DifferentPromptVersion,
  DifferentTenant,
  DifferentNamespace,
  ParamsMismatch,
  ContentGuard,
  BelowThreshold,
  Expired,
};

const char* rejection_reason_name(RejectionReason r);

struct LookupResult {
  LookupStatus status = LookupStatus::Miss;
  std::optional<CacheEntry> entry;
  double similarity = 0.0;          // similarity of returned/rejected candidate
  RejectionReason rejection = RejectionReason::None;
  std::int64_t lookup_duration_us = 0; // measured wall time of the lookup call
  // Embedding computed for the query on the semantic path; store() can reuse
  // it so a request pays one embedding call, not two.
  std::vector<float> query_embedding;
};

// Which request class a benchmark request belongs to.
enum class WorkloadClass {
  Unique,          // first occurrence, no match possible
  ExactRepeat,     // byte-identical repeat
  Paraphrase,      // semantically equivalent rewording (safe reuse)
  Unrelated,       // different topic, must not match
  UnsafeSimilar,   // similar wording but reuse must be rejected
};

}  // namespace warmstart
