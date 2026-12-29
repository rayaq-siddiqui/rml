#ifndef RML_FUZZ_MUTATE_H_
#define RML_FUZZ_MUTATE_H_

// Damages valid files at random, from a fixed seed, to test that loaders
// answer bad input with an error.

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <string_view>

namespace rml::fuzz {

// mt19937_64's output is the same on every platform; the standard library's
// distributions are not, so draws are taken modulo a bound.
class Rng {
 public:
  explicit Rng(std::uint64_t seed) : engine_(seed) {}
  std::uint64_t Next() { return engine_(); }
  std::size_t Below(std::size_t bound) { return static_cast<std::size_t>(engine_() % bound); }

 private:
  std::mt19937_64 engine_;
};

// One to three edits: a flipped bit, a boundary integer written over the
// bytes, or a truncated, removed, repeated or random run. Half of them fall in the
// first `header` bytes, where a binary format keeps its counts and offsets.
std::string MutateBytes(std::string bytes, std::size_t header, Rng& rng);

// One to three edits to the JSON tree: a value replaced by another type or a
// boundary number, removed, or repeated. Sometimes damages the text instead.
// `json` must parse.
std::string MutateJson(std::string_view json, Rng& rng);

}  // namespace rml::fuzz

#endif  // RML_FUZZ_MUTATE_H_
