#include "rml/io/checkpoint.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>

#include "gtest/gtest.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/io/safetensors.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/optim/adam.h"
#include "rml/random/philox.h"

namespace rml::io {
namespace {

using autograd::Variable;

std::string TempPath(const std::string& name) {
  const char* dir = std::getenv("TEST_TMPDIR");
  return std::string(dir ? dir : "/tmp") + "/" + name;
}

class Net : public nn::Module {
 public:
  explicit Net(std::uint64_t seed) {
    random::Generator gen(seed);
    fc1_ = RegisterModule("fc1", std::make_shared<nn::Linear>(3, 4, gen));
    fc2_ = RegisterModule("fc2", std::make_shared<nn::Linear>(4, 2, gen));
    scale_ = RegisterBuffer("scale", Tensor::Full(Shape{2}, static_cast<float>(seed)));
  }

  Variable Forward(const Variable& x) {
    return autograd::Mul(fc2_->Forward(autograd::Tanh(fc1_->Forward(x))), Variable(scale_));
  }

 private:
  std::shared_ptr<nn::Linear> fc1_;
  std::shared_ptr<nn::Linear> fc2_;
  Tensor scale_;
};

void TrainStep(Net& net, optim::Optimizer& opt) {
  const Variable x(Tensor::FromValues(Shape{2, 3}, {0.5f, -1, 2, 1, 0, -0.5f}));
  opt.ZeroGrad();
  autograd::MeanAll(autograd::Square(net.Forward(x))).Backward();
  opt.Step();
}

void ExpectSameModel(const Net& a, const Net& b) {
  const auto pa = a.NamedParameters();
  const auto pb = b.NamedParameters();
  ASSERT_EQ(pa.size(), pb.size());
  for (std::size_t i = 0; i < pa.size(); ++i) {
    EXPECT_EQ(pa[i].first, pb[i].first);
    EXPECT_TRUE(AllClose(pa[i].second.value(), pb[i].second.value(), 0, 0)) << pa[i].first;
  }
  EXPECT_TRUE(AllClose(a.NamedBuffers()[0].second, b.NamedBuffers()[0].second, 0, 0));
}

TEST(CheckpointTest, ResumedTrainingMatchesUninterruptedTraining) {
  Net original(1);
  optim::Adam original_opt(original.Parameters(), {.lr = 0.05f});
  for (int i = 0; i < 3; ++i) TrainStep(original, original_opt);

  const std::string path = TempPath("resume.safetensors");
  ASSERT_TRUE(SaveCheckpoint(path, original, &original_opt, {{"epoch", "3"}}).ok());

  Net resumed(2);
  optim::Adam resumed_opt(resumed.Parameters(), {.lr = 0.05f});
  Expected<Metadata> metadata = LoadCheckpoint(path, resumed, &resumed_opt);
  ASSERT_TRUE(metadata.has_value()) << metadata.status().ToString();
  EXPECT_EQ(metadata->at("epoch"), "3");
  EXPECT_EQ(resumed_opt.step_count(), 3);
  ExpectSameModel(original, resumed);

  for (int i = 0; i < 3; ++i) {
    TrainStep(original, original_opt);
    TrainStep(resumed, resumed_opt);
  }
  ExpectSameModel(original, resumed);
}

TEST(CheckpointTest, LoadedModelDoesNotAliasTheFile) {
  Net saved(1);
  const std::string path = TempPath("alias.safetensors");
  ASSERT_TRUE(SaveCheckpoint(path, saved).ok());
  Net loaded(2);
  ASSERT_TRUE(LoadCheckpoint(path, loaded).has_value());
  // Writing to a loaded parameter must not fault on the read-only mapping.
  loaded.NamedParameters()[0].second.value().CopyFrom(Tensor::Zeros(Shape{4, 3}));
  EXPECT_EQ(loaded.NamedParameters()[0].second.value().data<float>()[0], 0.0f);
}

TEST(CheckpointTest, KeysAreModelAndOptimPrefixed) {
  Net net(1);
  optim::Adam opt(net.Parameters());
  TrainStep(net, opt);
  const std::string path = TempPath("keys.safetensors");
  ASSERT_TRUE(SaveCheckpoint(path, net, &opt).ok());
  const SafetensorsReader reader = SafetensorsReader::Open(path).value();
  EXPECT_TRUE(reader.Contains("model.fc1.weight"));
  EXPECT_TRUE(reader.Contains("model.fc2.bias"));
  EXPECT_TRUE(reader.Contains("model.scale"));
  EXPECT_TRUE(reader.Contains("optim.step"));
}

TEST(CheckpointTest, RejectsMismatchedModels) {
  const std::string path = TempPath("mismatch.safetensors");
  ASSERT_TRUE(WriteSafetensors(path, {{"model.fc1.weight", Tensor::Zeros(Shape{4, 3})}}).ok());
  Net net(1);
  EXPECT_EQ(LoadCheckpoint(path, net).status().code(), StatusCode::kNotFound);

  Net source(1);
  NamedTensors tensors;
  for (const auto& [name, p] : source.NamedParameters())
    tensors.emplace_back("model." + name, p.value());
  tensors.emplace_back("model.scale", Tensor::Zeros(Shape{2}));
  tensors.emplace_back("model.extra", Tensor::Zeros(Shape{1}));
  ASSERT_TRUE(WriteSafetensors(path, tensors).ok());
  EXPECT_EQ(LoadCheckpoint(path, net).status().code(), StatusCode::kInvalidArgument);

  tensors.pop_back();
  tensors[0].second = Tensor::Zeros(Shape{3, 4});
  ASSERT_TRUE(WriteSafetensors(path, tensors).ok());
  EXPECT_EQ(LoadCheckpoint(path, net).status().code(), StatusCode::kInvalidArgument);
}

TEST(CheckpointTest, OptimizerStateIsRequiredWhenAsked) {
  Net net(1);
  const std::string path = TempPath("no_optim.safetensors");
  ASSERT_TRUE(SaveCheckpoint(path, net).ok());
  optim::Adam opt(net.Parameters());
  EXPECT_EQ(LoadCheckpoint(path, net, &opt).status().code(), StatusCode::kNotFound);
  EXPECT_TRUE(LoadCheckpoint(path, net).has_value());
}

}  // namespace
}  // namespace rml::io
