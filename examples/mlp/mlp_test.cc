#include "examples/mlp/mlp.h"

#include <cstdint>

#include "gtest/gtest.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::examples {
namespace {

TEST(SyntheticDigitsTest, IsSeededAndCoversEveryClass) {
  const Digits a = SyntheticDigits(500, 1, 2);
  const Digits b = SyntheticDigits(500, 1, 2);
  EXPECT_TRUE(AllClose(a.images, b.images, 0, 0));
  EXPECT_EQ(a.images.shape(), (Shape{500, kDigitPixels}));
  int seen[kDigitClasses] = {};
  for (std::int64_t i = 0; i < 500; ++i) ++seen[a.labels.data<std::int32_t>()[i]];
  for (int count : seen) EXPECT_GT(count, 20);
}

TEST(MlpTest, ReachesStatedAccuracyAndIsReproducible) {
  const MlpResult first = TrainMlp({});
  EXPECT_GE(first.test_accuracy, 0.95f);
  EXPECT_LT(first.epoch_loss.back(), first.epoch_loss.front() / 4);

  const MlpResult second = TrainMlp({});
  EXPECT_EQ(first.epoch_loss, second.epoch_loss);
  EXPECT_EQ(first.test_accuracy, second.test_accuracy);
}

}  // namespace
}  // namespace rml::examples
