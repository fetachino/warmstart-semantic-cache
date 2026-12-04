// SHA-256 (FIPS 180-4), self-contained implementation for cache keys.
#include "warmstart/sha256.hpp"

#include <algorithm>
#include <cstring>

namespace warmstart {
namespace {

struct Sha256Ctx {
  std::uint32_t h[8];
  std::uint64_t len_bits = 0;
  unsigned char buf[64];
  std::size_t buf_len = 0;
};

const std::uint32_t kK[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
    0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

inline std::uint32_t rotr(std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

void sha256_block(Sha256Ctx& ctx, const unsigned char* p) {
  std::uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = (static_cast<std::uint32_t>(p[i * 4]) << 24) |
           (static_cast<std::uint32_t>(p[i * 4 + 1]) << 16) |
           (static_cast<std::uint32_t>(p[i * 4 + 2]) << 8) |
           static_cast<std::uint32_t>(p[i * 4 + 3]);
  }
  for (int i = 16; i < 64; ++i) {
    std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }

  std::uint32_t a = ctx.h[0], b = ctx.h[1], c = ctx.h[2], d = ctx.h[3];
  std::uint32_t e = ctx.h[4], f = ctx.h[5], g = ctx.h[6], h = ctx.h[7];

  for (int i = 0; i < 64; ++i) {
    std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
    std::uint32_t ch = (e & f) ^ (~e & g);
    std::uint32_t t1 = h + S1 + ch + kK[i] + w[i];
    std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
    std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    std::uint32_t t2 = S0 + maj;
    h = g; g = f; f = e; e = d + t1;
    d = c; c = b; b = a; a = t1 + t2;
  }

  ctx.h[0] += a; ctx.h[1] += b; ctx.h[2] += c; ctx.h[3] += d;
  ctx.h[4] += e; ctx.h[5] += f; ctx.h[6] += g; ctx.h[7] += h;
}

void sha256_update(Sha256Ctx& ctx, const unsigned char* data, std::size_t len) {
  ctx.len_bits += static_cast<std::uint64_t>(len) * 8;
  while (len > 0) {
    if (ctx.buf_len == 0 && len >= 64) {
      sha256_block(ctx, data);
      data += 64;
      len -= 64;
    } else {
      std::size_t take = std::min(len, std::size_t{64} - ctx.buf_len);
      std::memcpy(ctx.buf + ctx.buf_len, data, take);
      ctx.buf_len += take;
      data += take;
      len -= take;
      if (ctx.buf_len == 64) {
        sha256_block(ctx, ctx.buf);
        ctx.buf_len = 0;
      }
    }
  }
}

std::string sha256_final_hex(Sha256Ctx& ctx) {
  std::uint64_t bits = ctx.len_bits;
  unsigned char pad = 0x80;
  sha256_update(ctx, &pad, 1);
  unsigned char zero = 0;
  while (ctx.buf_len != 56) {
    sha256_update(ctx, &zero, 1);
  }
  unsigned char len_bytes[8];
  for (int i = 0; i < 8; ++i) len_bytes[i] = static_cast<unsigned char>(bits >> (56 - i * 8));
  // Update directly without touching len_bits further (final padding).
  std::memcpy(ctx.buf + 56, len_bytes, 8);
  sha256_block(ctx, ctx.buf);
  ctx.buf_len = 0;

  static const char* hex = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (int i = 0; i < 8; ++i) {
    for (int shift = 28; shift >= 0; shift -= 4) {
      out.push_back(hex[(ctx.h[i] >> shift) & 0xf]);
    }
  }
  return out;
}

}  // namespace

std::string sha256_hex(const std::string& data) {
  Sha256Ctx ctx;
  ctx.h[0] = 0x6a09e667; ctx.h[1] = 0xbb67ae85; ctx.h[2] = 0x3c6ef372; ctx.h[3] = 0xa54ff53a;
  ctx.h[4] = 0x510e527f; ctx.h[5] = 0x9b05688c; ctx.h[6] = 0x1f83d9ab; ctx.h[7] = 0x5be0cd19;
  sha256_update(ctx, reinterpret_cast<const unsigned char*>(data.data()), data.size());
  return sha256_final_hex(ctx);
}

}  // namespace warmstart
