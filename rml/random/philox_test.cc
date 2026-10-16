#include "rml/random/philox.h"

#include <cmath>
#include <cstdint>
#include <set>
#include <vector>

#include "gtest/gtest.h"

namespace rml::random {
namespace {

// Known-answer vectors from the Random123 distribution (kat_vectors).
TEST(PhiloxTest, KnownAnswers) {
  EXPECT_EQ(Philox4x32({0, 0, 0, 0}, {0, 0}),
            (PhiloxCounter{0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8}));
  EXPECT_EQ(Philox4x32({0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff}, {0xffffffff, 0xffffffff}),
            (PhiloxCounter{0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd}));
  EXPECT_EQ(Philox4x32({0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344}, {0xa4093822, 0x299f31d0}),
            (PhiloxCounter{0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1}));
}

TEST(GeneratorTest, WordsAreTheCounterBlocks) {
  Generator gen(/*seed=*/0x0123456789abcdefULL, /*stream=*/7);
  for (std::uint32_t block = 0; block < 3; ++block) {
    PhiloxCounter expected = Philox4x32({block, 0, 7, 0}, {0x89abcdef, 0x01234567});
    for (int lane = 0; lane < 4; ++lane) EXPECT_EQ(gen.NextU32(), expected[lane]);
  }
}

TEST(GeneratorTest, SameSeedSameStream) {
  Generator a(42), b(42), c(43), d(42, 1);
  int same_as_c = 0, same_as_d = 0;
  for (int i = 0; i < 100; ++i) {
    std::uint32_t x = a.NextU32();
    EXPECT_EQ(x, b.NextU32());
    same_as_c += x == c.NextU32();
    same_as_d += x == d.NextU32();
  }
  EXPECT_LT(same_as_c, 3);
  EXPECT_LT(same_as_d, 3);
}

TEST(GeneratorTest, SkipAndStateRestoreMatchSequentialDraws) {
  Generator serial(5);
  std::vector<std::uint32_t> words;
  for (int i = 0; i < 20; ++i) words.push_back(serial.NextU32());

  for (std::uint64_t skip : {0u, 1u, 3u, 4u, 9u}) {
    Generator jumped(5);
    jumped.Skip(skip);
    EXPECT_EQ(jumped.NextU32(), words[skip]) << "skip " << skip;
  }

  Generator gen(5);
  for (int i = 0; i < 6; ++i) gen.NextU32();
  Generator::State saved = gen.state();
  EXPECT_EQ(saved.position, 6u);
  Generator restored(99);
  restored.set_state(saved);
  for (int i = 6; i < 20; ++i) EXPECT_EQ(restored.NextU32(), words[i]);
}

TEST(GeneratorTest, FloatsAreInTheUnitInterval) {
  Generator gen(1);
  double sum = 0;
  constexpr int kDraws = 100000;
  for (int i = 0; i < kDraws; ++i) {
    float f = gen.NextFloat();
    double d = gen.NextDouble();
    ASSERT_GE(f, 0.0f);
    ASSERT_LT(f, 1.0f);
    ASSERT_GE(d, 0.0);
    ASSERT_LT(d, 1.0);
    sum += f;
  }
  // Mean of U(0, 1) is 1/2 with standard error sqrt(1/12 / n) ~ 0.0009.
  EXPECT_NEAR(sum / kDraws, 0.5, 0.005);
}

TEST(GeneratorTest, UniformIntIsUnbiased) {
  Generator gen(2);
  constexpr int kBins = 7, kDraws = 70000;
  std::vector<int> counts(kBins);
  for (int i = 0; i < kDraws; ++i) {
    std::uint64_t x = gen.UniformInt(kBins);
    ASSERT_LT(x, static_cast<std::uint64_t>(kBins));
    ++counts[x];
  }
  // Each bin expects 10000 with standard deviation ~93.
  for (int c : counts) EXPECT_NEAR(c, kDraws / kBins, 500);
  EXPECT_EQ(gen.UniformInt(1), 0u);
}

TEST(GeneratorTest, UniformIntDiesOnZero) {
  Generator gen;
  EXPECT_DEATH(gen.UniformInt(0), "n > 0");
}

TEST(GeneratorTest, NormalMoments) {
  Generator gen(3);
  constexpr int kDraws = 100000;
  double sum = 0, sum_sq = 0, sum_4 = 0;
  for (int i = 0; i < kDraws; ++i) {
    double x = gen.NextNormal();
    ASSERT_TRUE(std::isfinite(x));
    sum += x;
    sum_sq += x * x;
    sum_4 += x * x * x * x;
  }
  EXPECT_NEAR(sum / kDraws, 0.0, 0.015);
  EXPECT_NEAR(sum_sq / kDraws, 1.0, 0.02);
  EXPECT_NEAR(sum_4 / kDraws, 3.0, 0.1);  // kurtosis of a Gaussian
}

}  // namespace
}  // namespace rml::random
