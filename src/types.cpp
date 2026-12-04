#include "warmstart/types.hpp"

namespace warmstart {

const char* lookup_status_name(LookupStatus s) {
  switch (s) {
    case LookupStatus::Miss: return "miss";
    case LookupStatus::ExactHit: return "exact_hit";
    case LookupStatus::SemanticHit: return "semantic_hit";
    case LookupStatus::UnsafeRejected: return "unsafe_rejected";
  }
  return "unknown";
}

const char* rejection_reason_name(RejectionReason r) {
  switch (r) {
    case RejectionReason::None: return "none";
    case RejectionReason::DifferentModel: return "different_model";
    case RejectionReason::DifferentPromptVersion: return "different_prompt_version";
    case RejectionReason::DifferentTenant: return "different_tenant";
    case RejectionReason::DifferentNamespace: return "different_namespace";
    case RejectionReason::ParamsMismatch: return "params_mismatch";
    case RejectionReason::ContentGuard: return "content_guard";
    case RejectionReason::BelowThreshold: return "below_threshold";
    case RejectionReason::Expired: return "expired";
  }
  return "unknown";
}

}  // namespace warmstart
