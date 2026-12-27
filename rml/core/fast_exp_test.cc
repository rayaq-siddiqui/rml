#include "rml/core/fast_exp.h"

#include <cmath>
#include <limits>
#include <vector>

#include "gtest/gtest.h"

namespace rml {
namespace {

TEST(FastExpTest, MatchesStdExp) {
  std::vector<float> x;
  for (float v = -86.9f; v < 88.5f; v += 0.0137f) x.push_back(v);
  std::vector<float> y = x;
  ExpInPlace(y);
  for (std::size_t i = 0; i < x.size(); ++i) {
    const float expected = std::exp(x[i]);
    EXPECT_NEAR(y[i], expected, 3e-7f * expected) << x[i];
  }
}

TEST(FastExpTest, HandlesTheEndsOfTheRange) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  std::vector<float> x = {0.0f, -kInf, -1000.0f, 1000.0f, kInf, std::nanf("")};
  ExpInPlace(x);
  EXPECT_EQ(x[0], 1.0f);
  EXPECT_EQ(x[1], 0.0f);
  EXPECT_EQ(x[2], 0.0f);
  EXPECT_EQ(x[3], kInf);
  EXPECT_EQ(x[4], kInf);
  EXPECT_TRUE(std::isnan(x[5]));
}

}  // namespace
}  // namespace rml
