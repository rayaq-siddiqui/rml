#include "examples/distillation/distillation.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::examples {
namespace {

TEST(DistillationTest, LabelsFollowTheTrueDistribution) {
  const DistillationDataOptions options;
  const std::int64_t n = 20000;
  const LabelledSet set = MakeLabelledSet(options, n, /*draw=*/0);
  ASSERT_EQ(set.inputs.shape(), (Shape{n, options.features}));
  ASSERT_EQ(set.true_probabilities.shape(), (Shape{n, options.classes}));
  ASSERT_EQ(set.labels.size(), static_cast<std::size_t>(n));
  const float* p = set.true_probabilities.data<float>();
  std::vector<double> expected(static_cast<std::size_t>(options.classes));
  std::vector<double> observed(static_cast<std::size_t>(options.classes));
  for (std::int64_t i = 0; i < n; ++i) {
    double row = 0;
    for (std::int64_t c = 0; c < options.classes; ++c) {
      row += p[i * options.classes + c];
      expected[static_cast<std::size_t>(c)] += p[i * options.classes + c] / n;
    }
    EXPECT_NEAR(row, 1, 1e-5);
    observed[static_cast<std::size_t>(set.labels[static_cast<std::size_t>(i)])] += 1.0 / n;
  }
  // Each frequency has a standard error under 0.004 at n = 20000.
  for (std::size_t c = 0; c < expected.size(); ++c) EXPECT_NEAR(observed[c], expected[c], 0.015);
}

TEST(DistillationTest, DrawsShareTheTaskButNotTheInputs) {
  const DistillationDataOptions options;
  const LabelledSet a = MakeLabelledSet(options, 4, 0);
  const LabelledSet again = MakeLabelledSet(options, 4, 0);
  const LabelledSet b = MakeLabelledSet(options, 4, 1);
  EXPECT_EQ(a.inputs.data<float>()[0], again.inputs.data<float>()[0]);
  EXPECT_EQ(a.labels, again.labels);
  EXPECT_NE(a.inputs.data<float>()[0], b.inputs.data<float>()[0]);
}

TEST(DistillationTest, DistilledStudentBeatsHardLabels) {
  DistillationOptions options;
  options.data.teacher_train_size = 8000;
  options.data.transfer_size = 500;
  options.data.test_size = 2000;
  options.training.teacher_epochs = 5;
  options.training.student_epochs = 100;
  options.temperature_sweep = {1};
  const DistillationResult result = CompareStudents(options);
  ASSERT_EQ(result.models.size(), 4u);
  const ModelScore& teacher = result.models[0];
  const ModelScore& hard = result.models[1];
  const ModelScore& distilled = result.models[2];
  EXPECT_GT(result.bayes.accuracy, teacher.accuracy);
  EXPECT_GT(teacher.accuracy, hard.accuracy);
  EXPECT_GT(distilled.accuracy, hard.accuracy + 0.01);
  EXPECT_LT(distilled.cross_entropy, hard.cross_entropy);
  EXPECT_EQ(distilled.parameters, hard.parameters);
  EXPECT_GT(teacher.parameters, 100 * hard.parameters);
  ASSERT_EQ(result.sweep.size(), 1u);
  EXPECT_GT(result.sweep[0].accuracy, hard.accuracy);
}

}  // namespace
}  // namespace rml::examples
