#include "rml/core/hash.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace rml {
namespace {

// Odd constants from the fractional digits of the golden ratio and of the
// square roots of 2, 3 and 5.
constexpr std::uint64_t kPhi = 0x9E3779B97F4A7C15;
constexpr std::uint64_t kRoot2 = 0x6A09E667F3BCC909;
constexpr std::uint64_t kRoot3 = 0xBB67AE8584CAA73B;
constexpr std::uint64_t kRoot5 = 0x3C6EF372FE94F82B;

std::uint64_t Load64(const std::byte* p) {
  std::uint64_t word;
  std::memcpy(&word, p, sizeof(word));
  return word;
}

// A bijection in which every input bit reaches every output bit.
std::uint64_t Mix(std::uint64_t x) {
  x = (x ^ (x >> 32)) * kPhi;
  x = (x ^ (x >> 29)) * kRoot3;
  return x ^ (x >> 32);
}

std::uint64_t Round(std::uint64_t lane, std::uint64_t word) {
  return std::rotl(lane ^ (word * kRoot2), 31) * kPhi;
}

}  // namespace

std::uint64_t HashCombine(std::uint64_t hash, std::uint64_t value) {
  return Mix(std::rotl(hash, 23) * kRoot5 + Mix(value + kPhi));
}

std::uint64_t Hash64(std::span<const std::byte> bytes, std::uint64_t seed) {
  const std::byte* p = bytes.data();
  std::size_t left = bytes.size();
  std::uint64_t lanes[4] = {seed + kPhi, seed ^ kRoot2, seed + kRoot3, seed ^ kRoot5};
  for (; left >= 32; left -= 32, p += 32) {
    for (std::size_t i = 0; i < 4; ++i) lanes[i] = Round(lanes[i], Load64(p + 8 * i));
  }
  std::uint64_t hash = Mix(seed + bytes.size());
  for (const std::uint64_t lane : lanes) hash = HashCombine(hash, lane);
  for (; left >= 8; left -= 8, p += 8) hash = HashCombine(hash, Load64(p));
  if (left > 0) {
    std::uint64_t word = 0;
    std::memcpy(&word, p, left);
    hash = HashCombine(hash, word);
  }
  return hash;
}

}  // namespace rml
