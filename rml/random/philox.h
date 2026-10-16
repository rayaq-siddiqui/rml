#ifndef RML_RANDOM_PHILOX_H_
#define RML_RANDOM_PHILOX_H_

// Counter-based random numbers: Philox4x32-10.
// https://rayaq.ca/ml-models/reproducibility
//
// Philox (Salmon et al., "Parallel Random Numbers: As Easy as 1, 2, 3", SC 2011)
// is a keyed bijection on 128-bit counters: block i of the stream is
// Philox(counter = i, key = seed), computed directly, with no state carried from
// block i - 1. So any element of a random stream can be produced on its own,
// work split across threads gets the same numbers as a serial run, and a
// generator's entire state is (seed, stream, position).

#include <array>
#include <cstdint>

namespace rml::random {

using PhiloxCounter = std::array<std::uint32_t, 4>;
using PhiloxKey = std::array<std::uint32_t, 2>;

// Ten rounds of Philox4x32 on one counter.
PhiloxCounter Philox4x32(PhiloxCounter counter, PhiloxKey key);

// A stream of 32-bit words: word w is lane w % 4 of
// Philox4x32({block, block >> 32, stream, stream >> 32}, seed) with block = w / 4.
// Different `stream` values give independent sequences for the same seed.
class Generator {
 public:
  struct State {
    std::uint64_t seed = 0;
    std::uint64_t stream = 0;
    std::uint64_t position = 0;  // words consumed
  };

  explicit Generator(std::uint64_t seed = 0, std::uint64_t stream = 0);

  std::uint32_t NextU32();
  std::uint64_t NextU64();
  // Uniform in [0, 1) with 24 random bits, so every value is an exact float.
  float NextFloat();
  // Uniform in [0, 1) with 53 random bits.
  double NextDouble();
  // Uniform integer in [0, n) without modulo bias (by rejection). n > 0.
  std::uint64_t UniformInt(std::uint64_t n);
  // Standard normal by the Box-Muller transform.
  float NextNormal();

  // Advances by `words` 32-bit words in O(1).
  void Skip(std::uint64_t words);

  State state() const { return {seed_, stream_, position_}; }
  void set_state(const State& state);

 private:
  void Refill();

  std::uint64_t seed_;
  std::uint64_t stream_;
  std::uint64_t position_ = 0;
  PhiloxCounter block_{};
};

}  // namespace rml::random

#endif  // RML_RANDOM_PHILOX_H_
