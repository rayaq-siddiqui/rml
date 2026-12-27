#ifndef RML_CORE_HASH_H_
#define RML_CORE_HASH_H_

// A fast 64-bit checksum and fingerprint for files rml writes for itself. It
// catches corruption and mix-ups, not forgery: do not use it on data an
// attacker controls. The value may differ between rml versions and between
// little- and big-endian machines.

#include <cstddef>
#include <cstdint>
#include <span>

namespace rml {

// Reads about 10 GB/s: four lanes of 64-bit multiplies, mixed at the end.
std::uint64_t Hash64(std::span<const std::byte> bytes, std::uint64_t seed = 0);

// Folds one value into a running hash; the order matters.
std::uint64_t HashCombine(std::uint64_t hash, std::uint64_t value);

}  // namespace rml

#endif  // RML_CORE_HASH_H_
