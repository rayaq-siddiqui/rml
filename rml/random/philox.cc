#include "rml/random/philox.h"

#include <cmath>
#include <cstdint>
#include <numbers>

#include "rml/core/check.h"

namespace rml::random {
namespace {

constexpr std::uint32_t kMul0 = 0xD2511F53;
constexpr std::uint32_t kMul1 = 0xCD9E8D57;
// Key schedule increments: the golden ratio and sqrt(3) - 1, as 32-bit fractions.
constexpr std::uint32_t kWeyl0 = 0x9E3779B9;
constexpr std::uint32_t kWeyl1 = 0xBB67AE85;

void MulHiLo(std::uint32_t a, std::uint32_t b, std::uint32_t& hi, std::uint32_t& lo) {
  std::uint64_t product = static_cast<std::uint64_t>(a) * b;
  hi = static_cast<std::uint32_t>(product >> 32);
  lo = static_cast<std::uint32_t>(product);
}

PhiloxCounter Round(const PhiloxCounter& c, const PhiloxKey& key) {
  std::uint32_t hi0, lo0, hi1, lo1;
  MulHiLo(kMul0, c[0], hi0, lo0);
  MulHiLo(kMul1, c[2], hi1, lo1);
  return {hi1 ^ c[1] ^ key[0], lo1, hi0 ^ c[3] ^ key[1], lo0};
}

}  // namespace

PhiloxCounter Philox4x32(PhiloxCounter counter, PhiloxKey key) {
  for (int round = 0; round < 10; ++round) {
    if (round > 0) {
      key[0] += kWeyl0;
      key[1] += kWeyl1;
    }
    counter = Round(counter, key);
  }
  return counter;
}

Generator::Generator(std::uint64_t seed, std::uint64_t stream) : seed_(seed), stream_(stream) {}

void Generator::Refill() {
  std::uint64_t block = position_ / 4;
  block_ =
      Philox4x32({static_cast<std::uint32_t>(block), static_cast<std::uint32_t>(block >> 32),
                  static_cast<std::uint32_t>(stream_), static_cast<std::uint32_t>(stream_ >> 32)},
                 {static_cast<std::uint32_t>(seed_), static_cast<std::uint32_t>(seed_ >> 32)});
}

std::uint32_t Generator::NextU32() {
  if (position_ % 4 == 0) Refill();
  return block_[position_++ % 4];
}

std::uint64_t Generator::NextU64() {
  std::uint64_t hi = NextU32();
  return (hi << 32) | NextU32();
}

float Generator::NextFloat() { return static_cast<float>(NextU32() >> 8) * 0x1p-24f; }

double Generator::NextDouble() { return static_cast<double>(NextU64() >> 11) * 0x1p-53; }

std::uint64_t Generator::UniformInt(std::uint64_t n) {
  RML_CHECK(n > 0, "UniformInt needs n > 0");
  // 2^64 mod n words at the bottom of the range would make the smallest
  // residues more likely; reject them so the remaining range is a multiple of n.
  std::uint64_t threshold = -n % n;
  std::uint64_t x = NextU64();
  while (x < threshold) x = NextU64();
  return x % n;
}

float Generator::NextNormal() {
  // 1 - u lies in (0, 1], so the log is finite.
  double u1 = 1.0 - NextDouble();
  double u2 = NextDouble();
  return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * std::numbers::pi * u2));
}

void Generator::Skip(std::uint64_t words) {
  position_ += words;
  if (position_ % 4 != 0) Refill();
}

void Generator::set_state(const State& state) {
  seed_ = state.seed;
  stream_ = state.stream;
  position_ = state.position;
  if (position_ % 4 != 0) Refill();
}

}  // namespace rml::random
