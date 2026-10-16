#include "examples/char_gpt/char_gpt.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

CharGptConfig TinyConfig(std::int64_t vocab_size) {
  return {
      .vocab_size = vocab_size, .block_size = 32, .embed_dim = 32, .num_heads = 4, .num_layers = 2};
}

TEST(CharVocabTest, RoundTrips) {
  const CharVocab vocab("hello world");
  EXPECT_EQ(vocab.size(), 8);
  EXPECT_EQ(vocab.Decode(vocab.Encode("hold lower")), "hold lower");
  EXPECT_EQ(vocab.Encode(" ")[0], 0);
}

TEST(CharGptTest, DefaultConfigIsAboutTenMillionParameters) {
  const CharVocab vocab(TinyCorpus());
  random::Generator gen(0);
  const CharGpt model({.vocab_size = vocab.size()}, gen);
  EXPECT_GT(model.NumParameters(), 9'000'000);
  EXPECT_LT(model.NumParameters(), 12'000'000);
}

TEST(CharGptTest, ForwardShape) {
  random::Generator gen(0);
  CharGpt model(TinyConfig(10), gen);
  const Tensor ids = Tensor::Zeros(Shape{3, 7}, DType::kI32);
  EXPECT_EQ(model.Forward(ids).shape(), (Shape{3, 7, 10}));
}

TEST(CharGptTest, LossFallsAndTrainingIsReproducible) {
  const CharVocab vocab(TinyCorpus());
  const std::vector<std::int32_t> tokens = vocab.Encode(TinyCorpus());
  TrainOptions options;
  options.steps = 150;
  options.batch_size = 8;
  options.lr = 3e-3f;
  options.warmup_steps = 10;

  random::Generator gen(7);
  CharGpt model(TinyConfig(vocab.size()), gen);
  const TrainResult first = TrainCharGpt(model, tokens, options);
  // An untrained model is near uniform: loss about log(vocab).
  EXPECT_NEAR(first.losses.front(), std::log(static_cast<float>(vocab.size())), 0.5f);
  float tail = 0;
  for (std::size_t i = first.losses.size() - 10; i < first.losses.size(); ++i) {
    tail += first.losses[i] / 10;
  }
  EXPECT_LT(tail, 2.6f);

  random::Generator gen2(7);
  CharGpt again(TinyConfig(vocab.size()), gen2);
  EXPECT_EQ(TrainCharGpt(again, tokens, options).losses, first.losses);

  random::Generator sample_a(1);
  random::Generator sample_b(1);
  const std::vector<std::int32_t> a = model.Generate(vocab.Encode("The "), 40, 0.8f, sample_a);
  const std::vector<std::int32_t> b = again.Generate(vocab.Encode("The "), 40, 0.8f, sample_b);
  EXPECT_EQ(a, b);
  EXPECT_EQ(a.size(), 44u);
}

TEST(CharGptTest, GreedyGenerationSlidesPastBlockSize) {
  random::Generator gen(0);
  CharGpt model(TinyConfig(5), gen);
  const std::vector<std::int32_t> out = model.Generate({1, 2}, 40, 0, gen);
  ASSERT_EQ(out.size(), 42u);
  for (std::int32_t id : out) {
    EXPECT_GE(id, 0);
    EXPECT_LT(id, 5);
  }
}

}  // namespace
}  // namespace rml::examples
