#include "examples/cnn/cnn.h"

#include <cstdint>

#include "gtest/gtest.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::examples {
namespace {

TEST(SyntheticGlyphsTest, IsSeededAndCoversEveryClass) {
  const Glyphs a = SyntheticGlyphs(600, 1);
  const Glyphs b = SyntheticGlyphs(600, 1);
  EXPECT_TRUE(AllClose(a.images, b.images, 0, 0));
  EXPECT_EQ(a.images.shape(), (Shape{600, 1, kGlyphImageSize, kGlyphImageSize}));
  int seen[kGlyphClasses] = {};
  for (std::int64_t i = 0; i < 600; ++i) ++seen[a.labels.data<std::int32_t>()[i]];
  for (int count : seen) EXPECT_GT(count, 60);
}

TEST(CnnTest, BeatsTheMlpWithFewerParameters) {
  const CnnResult first = TrainCnnAndMlp({});
  EXPECT_GE(first.cnn_test_accuracy, 0.92f);
  EXPECT_GT(first.cnn_test_accuracy, first.mlp_test_accuracy + 0.3f);
  EXPECT_LT(first.cnn_parameters, first.mlp_parameters);
  EXPECT_LT(first.epoch_loss.back(), first.epoch_loss.front() / 4);

  const CnnResult second = TrainCnnAndMlp({});
  EXPECT_EQ(first.epoch_loss, second.epoch_loss);
  EXPECT_EQ(first.cnn_test_accuracy, second.cnn_test_accuracy);
}

}  // namespace
}  // namespace rml::examples
