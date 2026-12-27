#include "rml/core/hash.h"

#include <cstddef>
#include <cstdint>
#include <set>
#include <span>
#include <vector>

#include "gtest/gtest.h"

namespace rml {
namespace {

TEST(HashTest, EveryFlippedBitChangesTheHash) {
  for (std::size_t size : {1u, 7u, 8u, 31u, 32u, 33u, 100u}) {
    std::vector<std::byte> data(size);
    for (std::size_t i = 0; i < size; ++i) data[i] = static_cast<std::byte>(i * 37);
    std::set<std::uint64_t> seen = {Hash64(data)};
    for (std::size_t bit = 0; bit < 8 * size; ++bit) {
      data[bit / 8] ^= std::byte{1} << (bit % 8);
      EXPECT_TRUE(seen.insert(Hash64(data)).second) << "size " << size << " bit " << bit;
      data[bit / 8] ^= std::byte{1} << (bit % 8);
    }
  }
}

TEST(HashTest, ZerosOfDifferentLengthsDiffer) {
  const std::vector<std::byte> zeros(130);
  std::set<std::uint64_t> seen;
  for (std::size_t size = 0; size <= zeros.size(); ++size) {
    EXPECT_TRUE(seen.insert(Hash64(std::span(zeros).first(size))).second) << size;
  }
}

TEST(HashTest, SeedAndOrderMatter) {
  const std::vector<std::byte> data(40);
  EXPECT_NE(Hash64(data, 1), Hash64(data, 2));
  EXPECT_NE(HashCombine(HashCombine(0, 1), 2), HashCombine(HashCombine(0, 2), 1));
  EXPECT_EQ(Hash64(data, 3), Hash64(data, 3));
}

}  // namespace
}  // namespace rml
