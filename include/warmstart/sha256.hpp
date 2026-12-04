// Warmstart - SHA-256 used for canonical cache keys.
#pragma once

#include <cstdint>
#include <string>

namespace warmstart {

// Returns lowercase hex digest of the input.
std::string sha256_hex(const std::string& data);

}  // namespace warmstart
