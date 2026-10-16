#include "examples/rnn/rnn.h"

#include <cstdint>

#include "gtest/gtest.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::examples {
namespace {

TEST(AddingProblemTest, TargetIsTheSumOfTheTwoMarkedValues) {
  constexpr std::int64_t kLength = 10;
  const AddingProblem data = MakeAddingProblem(200, kLength, 3);
  ASSERT_EQ(data.inputs.shape(), (Shape{200, kLength, 2}));
  ASSERT_EQ(data.targets.shape(), (Shape{200, 1}));
  for (std::int64_t i = 0; i < 200; ++i) {
    float sum = 0;
    int first_half = 0, second_half = 0;
    for (std::int64_t t = 0; t < kLength; ++t) {
      const float value = data.inputs.At<float>({i, t, 0});
      EXPECT_GE(value, 0.0f);
      EXPECT_LT(value, 1.0f);
      if (data.inputs.At<float>({i, t, 1}) == 1.0f) {
        sum += value;
        (t < kLength / 2 ? first_half : second_half) += 1;
      }
    }
    EXPECT_EQ(first_half, 1) << i;
    EXPECT_EQ(second_half, 1) << i;
    EXPECT_FLOAT_EQ(data.targets.At<float>({i, 0}), sum) << i;
  }
  EXPECT_TRUE(
      AllClose(MakeAddingProblem(50, kLength, 3).inputs, data.inputs.Slice(0, 0, 50), 0.0f));
}

TEST(TrainRnnAndLstmTest, OnlyTheLstmLearnsALongMemory) {
  const RnnResult result = TrainRnnAndLstm({});
  ASSERT_FALSE(result.lstm_epoch_loss.empty());
  // Across seeds the LSTM ends near 0.002 to 0.01 and the RNN stays at the
  // 1/6 of predicting the mean.
  EXPECT_LT(result.lstm_test_mse, 0.1f * kAddingBaselineMse);
  EXPECT_GT(result.rnn_test_mse, 0.8f * kAddingBaselineMse);
  EXPECT_LT(result.lstm_epoch_loss.back(), 0.1f * result.lstm_epoch_loss.front());
}

}  // namespace
}  // namespace rml::examples
