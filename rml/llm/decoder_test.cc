#include "rml/llm/decoder.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

constexpr char kDir[] = "rml/llm/testdata/models/";

struct Reference {
  std::vector<TokenId> tokens;
  std::vector<std::vector<float>> logits;
};

Reference ReadExpected(const std::string& variant, const std::string& weights) {
  std::ifstream in(std::string(kDir) + variant + "/logits.json");
  const nlohmann::json json = nlohmann::json::parse(in)[weights];
  return {json["tokens"].get<std::vector<TokenId>>(),
          json["logits"].get<std::vector<std::vector<float>>>()};
}

struct Case {
  const char* variant;
  const char* file;     // Under kDir: a .gguf, or a Hugging Face directory.
  const char* weights;  // The logits.json entry.
  // Logits from a float32 forward pass track the float64 reference to a few
  // ulps of the logit range. Quantized weights are dotted against activations
  // rounded to int8 (as llama.cpp does), which the float reference does not
  // model, so those cases get a looser bound.
  float tolerance = 2e-4f;
};

void ExpectClose(std::span<const float> actual, const std::vector<float>& expected,
                 const std::string& where) {
  ASSERT_EQ(actual.size(), expected.size());
  const float tol = testing::TestWithParam<Case>::GetParam().tolerance;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(actual[i], expected[i], tol + tol * std::abs(expected[i]))
        << where << " logit " << i;
  }
}

class DecoderGoldenTest : public testing::TestWithParam<Case> {};

TEST_P(DecoderGoldenTest, PrefillMatchesReference) {
  Expected<DecoderLM> model = DecoderLM::Load(std::string(kDir) + GetParam().file);
  ASSERT_TRUE(model.has_value()) << model.status().message();
  const Reference expected = ReadExpected(GetParam().variant, GetParam().weights);
  const std::int64_t vocab = model->config().vocab_size;
  const std::int64_t n = static_cast<std::int64_t>(expected.tokens.size());

  Expected<KvCache> cache = model->NewCache(64, DType::kF32);
  ASSERT_TRUE(cache.has_value());
  std::vector<float> logits(static_cast<std::size_t>(n * vocab));
  const Status status = model->Forward(expected.tokens, *cache, logits, /*all_logits=*/true);
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(cache->size(), n);
  for (std::int64_t i = 0; i < n; ++i) {
    ExpectClose(std::span<const float>(logits).subspan(static_cast<std::size_t>(i * vocab),
                                                       static_cast<std::size_t>(vocab)),
                expected.logits[static_cast<std::size_t>(i)], "position " + std::to_string(i));
  }
}

TEST_P(DecoderGoldenTest, DecodingTokenByTokenMatchesReference) {
  Expected<DecoderLM> model = DecoderLM::Load(std::string(kDir) + GetParam().file);
  ASSERT_TRUE(model.has_value()) << model.status().message();
  model->set_thread_pool(nullptr);
  const Reference expected = ReadExpected(GetParam().variant, GetParam().weights);
  // A page size of 4 makes the sequence span several cache pages.
  Expected<KvCache> cache = KvCache::Create(model->config(), 32, /*page_size=*/4);
  ASSERT_TRUE(cache.has_value());
  std::vector<float> logits(static_cast<std::size_t>(model->config().vocab_size));
  // A three-token prefill, then one token at a time.
  const std::span<const TokenId> tokens(expected.tokens);
  ASSERT_TRUE(model->Forward(tokens.first(3), *cache, logits).ok());
  ExpectClose(logits, expected.logits[2], "prefill");
  for (std::size_t i = 3; i < tokens.size(); ++i) {
    ASSERT_TRUE(model->Forward(tokens.subspan(i, 1), *cache, logits).ok());
    ExpectClose(logits, expected.logits[i], "step " + std::to_string(i));
  }
}

// What checking guesses together relies on.
TEST_P(DecoderGoldenTest, LogitsHaveTheSameBitsHoweverTokensAreGrouped) {
  Expected<DecoderLM> model = DecoderLM::Load(std::string(kDir) + GetParam().file);
  ASSERT_TRUE(model.has_value()) << model.status().message();
  const std::vector<TokenId> tokens = ReadExpected(GetParam().variant, GetParam().weights).tokens;
  const auto vocab = static_cast<std::size_t>(model->config().vocab_size);
  for (DType dtype : {DType::kF32, DType::kF16, DType::kI8}) {
    Expected<KvCache> singles = model->NewCache(64, dtype);
    ASSERT_TRUE(singles.has_value());
    std::vector<float> expected(tokens.size() * vocab);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      ASSERT_TRUE(model
                      ->Forward(std::span<const TokenId>(tokens).subspan(i, 1), *singles,
                                std::span<float>(expected).subspan(i * vocab, vocab))
                      .ok());
    }
    for (std::size_t group : {2u, 3u, 5u, 7u, 64u}) {
      Expected<KvCache> cache = model->NewCache(64, dtype);
      ASSERT_TRUE(cache.has_value());
      std::vector<float> logits(expected.size());
      for (std::size_t i = 0; i < tokens.size(); i += group) {
        const std::size_t n = std::min(group, tokens.size() - i);
        ASSERT_TRUE(model
                        ->Forward(std::span<const TokenId>(tokens).subspan(i, n), *cache,
                                  std::span<float>(logits).subspan(i * vocab, n * vocab),
                                  /*all_logits=*/true)
                        .ok());
      }
      EXPECT_EQ(logits, expected) << "groups of " << group << ", " << DTypeName(dtype);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Models, DecoderGoldenTest,
    testing::Values(Case{"llama", "llama", "f16"}, Case{"llama", "llama.gguf", "f16"},
                    Case{"llama", "llama.q8_0.gguf", "q8_0", 3e-2f}, Case{"qwen2", "qwen2", "f16"},
                    Case{"qwen2", "qwen2.gguf", "f16"}, Case{"qwen3", "qwen3", "f16"},
                    Case{"qwen3", "qwen3.gguf", "f16"}, Case{"mistral", "mistral", "f16"},
                    Case{"mistral", "mistral.gguf", "f16"}, Case{"mixtral", "mixtral", "f16"},
                    Case{"mixtral", "mixtral.gguf", "f16"}, Case{"qwen3_moe", "qwen3_moe", "f16"},
                    Case{"qwen3_moe", "qwen3_moe.gguf", "f16"}, Case{"gemma3", "gemma3", "f16"},
                    Case{"gemma3", "gemma3.gguf", "f16"}, Case{"olmoe", "olmoe", "f16"},
                    Case{"olmoe", "olmoe.gguf", "f16"}),
    [](const testing::TestParamInfo<Case>& param_info) {
      std::string name = param_info.param.file;
      std::replace(name.begin(), name.end(), '.', '_');
      return name;
    });

TEST(DecoderTest, RejectsBadInputsWithoutTouchingTheCache) {
  Expected<DecoderLM> model = DecoderLM::Load(std::string(kDir) + "llama.gguf");
  ASSERT_TRUE(model.has_value()) << model.status().message();
  const std::int64_t vocab = model->config().vocab_size;
  Expected<KvCache> cache = KvCache::Create(model->config(), 4, /*page_size=*/4);
  ASSERT_TRUE(cache.has_value());
  std::vector<float> logits(static_cast<std::size_t>(vocab));
  const std::vector<TokenId> bad_id = {1, static_cast<TokenId>(vocab)};
  EXPECT_EQ(model->Forward(bad_id, *cache, logits).code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(model->Forward({}, *cache, logits).code(), StatusCode::kInvalidArgument);
  const std::vector<TokenId> two = {1, 2};
  EXPECT_EQ(model->Forward(two, *cache, logits, /*all_logits=*/true).code(),
            StatusCode::kInvalidArgument);
  const std::vector<TokenId> five = {1, 2, 3, 4, 5};
  EXPECT_EQ(model->Forward(five, *cache, logits).code(), StatusCode::kOutOfRange);
  EXPECT_EQ(cache->size(), 0);

  Expected<DecoderLM> other = DecoderLM::Load(std::string(kDir) + "qwen3.gguf");
  ASSERT_TRUE(other.has_value());
  Expected<KvCache> other_cache = other->NewCache(4);
  ASSERT_TRUE(other_cache.has_value());
  EXPECT_EQ(model->Forward(two, *other_cache, logits).code(), StatusCode::kInvalidArgument);
}

TEST(DecoderTest, F16CacheStaysCloseToF32) {
  Expected<DecoderLM> model = DecoderLM::Load(std::string(kDir) + "llama.gguf");
  ASSERT_TRUE(model.has_value()) << model.status().message();
  const std::vector<TokenId> tokens = ReadExpected("llama", "f16").tokens;
  const std::size_t size = tokens.size() * static_cast<std::size_t>(model->config().vocab_size);
  std::vector<float> f32(size), f16(size);
  for (auto [dtype, logits] : {std::pair{DType::kF32, &f32}, std::pair{DType::kF16, &f16}}) {
    Expected<KvCache> cache = model->NewCache(64, dtype);
    ASSERT_TRUE(cache.has_value());
    ASSERT_TRUE(model->Forward(tokens, *cache, *logits, /*all_logits=*/true).ok());
  }
  for (std::size_t i = 0; i < size; ++i) {
    EXPECT_NEAR(f16[i], f32[i], 1e-2f + 1e-2f * std::abs(f32[i])) << i;
  }
}

// Every position's logits stay within a few percent of an f32 cache's, and
// the int8 cache's top token is the f32 top token or ties with it within that
// error (the toy models' random weights leave near-ties).
TEST(DecoderTest, Int8CacheStaysCloseToF32) {
  for (const char* name : {"llama", "qwen3", "mixtral"}) {
    SCOPED_TRACE(name);
    Expected<DecoderLM> model = DecoderLM::Load(std::string(kDir) + name + ".gguf");
    ASSERT_TRUE(model.has_value()) << model.status().message();
    const std::vector<TokenId> tokens = ReadExpected(name, "f16").tokens;
    const auto vocab = static_cast<std::ptrdiff_t>(model->config().vocab_size);
    std::vector<float> f32(tokens.size() * static_cast<std::size_t>(vocab)), i8(f32.size());
    for (auto [dtype, logits] : {std::pair{DType::kF32, &f32}, std::pair{DType::kI8, &i8}}) {
      Expected<KvCache> cache = model->NewCache(64, dtype);
      ASSERT_TRUE(cache.has_value());
      ASSERT_TRUE(model->Forward(tokens, *cache, *logits, /*all_logits=*/true).ok());
    }
    for (std::size_t i = 0; i < f32.size(); ++i) {
      EXPECT_NEAR(i8[i], f32[i], 5e-2f * (1.0f + std::abs(f32[i]))) << i;
    }
    for (std::ptrdiff_t t = 0; t < static_cast<std::ptrdiff_t>(tokens.size()); ++t) {
      const auto f32_row = f32.begin() + t * vocab;
      const auto i8_row = i8.begin() + t * vocab;
      const float best = *std::max_element(f32_row, f32_row + vocab);
      const float chosen = f32_row[std::max_element(i8_row, i8_row + vocab) - i8_row];
      EXPECT_NEAR(chosen, best, 0.1f * (1.0f + std::abs(best))) << t;
    }
  }
}

TEST(DecoderTest, ThreadedMatchesSerial) {
  Expected<DecoderLM> model = DecoderLM::Load(std::string(kDir) + "mixtral.gguf");
  ASSERT_TRUE(model.has_value()) << model.status().message();
  const std::vector<TokenId> tokens = {1, 5, 9, 14, 3, 30};
  const std::size_t vocab = static_cast<std::size_t>(model->config().vocab_size);
  std::vector<float> serial(vocab), threaded(vocab);
  Expected<KvCache> cache = model->NewCache(16);
  ASSERT_TRUE(cache.has_value());
  model->set_thread_pool(nullptr);
  ASSERT_TRUE(model->Forward(tokens, *cache, serial).ok());
  ThreadPool pool(4);
  model->set_thread_pool(&pool);
  cache->Clear();
  ASSERT_TRUE(model->Forward(tokens, *cache, threaded).ok());
  EXPECT_EQ(serial, threaded);
}

TEST(DecoderTest, MissingTensorsAreReported) {
  EXPECT_FALSE(DecoderLM::Load(std::string(kDir) + "no_such_model.gguf").has_value());
}

}  // namespace
}  // namespace rml::llm
