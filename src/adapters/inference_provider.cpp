#include "warmstart/inference_provider.hpp"

#include <chrono>
#include <sstream>
#include <thread>

#include "warmstart/sha256.hpp"

namespace warmstart {

MockInferenceProvider::Completion MockInferenceProvider::complete(const CacheRequest& req) {
  Completion c;
  auto t0 = std::chrono::steady_clock::now();
  if (simulated_latency_ms_ > 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(simulated_latency_ms_));
  }
  std::ostringstream os;
  os << "mock-response:" << sha256_hex(req.prompt).substr(0, 12);
  c.text = os.str();
  c.provider_name = name();
  auto t1 = std::chrono::steady_clock::now();
  c.latency_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
  return c;
}

}  // namespace warmstart
