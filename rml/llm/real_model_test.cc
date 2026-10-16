// Checks rml against goldens from real checkpoints (tools/
// make_real_model_goldens.py). The checkpoints are too large to commit, so
// each case runs only when $RML_MODELS_DIR holds the model's directory:
//
//   bazel test --config=opt //rml/llm:real_model_test
//       --test_env=RML_MODELS_DIR=$PWD/models

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/llm/chat_template.h"
#include "rml/llm/decoder.h"
#include "rml/llm/hf_tokenizer.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

// The reference runs in float32 too but sums in a different order, and the
// golden rounds logits to four decimals.
constexpr float kLogitTolerance = 2e-3f;

class RealModelTest : public testing::TestWithParam<const char*> {
 protected:
  void SetUp() override {
    std::ifstream in(std::string("rml/llm/testdata/goldens/") + GetParam() + ".json");
    ASSERT_TRUE(in) << "no golden for " << GetParam();
    golden_ = nlohmann::json::parse(in);
    const char* models = std::getenv("RML_MODELS_DIR");
    if (models == nullptr) {
      GTEST_SKIP() << "RML_MODELS_DIR is not set";
    }
    directory_ = std::string(models) + "/" + GetParam();
    if (!std::filesystem::is_directory(directory_)) {
      GTEST_SKIP() << directory_ << " is not downloaded";
    }
  }

  nlohmann::json golden_;
  std::string directory_;
};

TEST_P(RealModelTest, TokenizerMatchesHuggingFace) {
  Expected<Tokenizer> tokenizer = LoadHfTokenizer(directory_ + "/tokenizer.json");
  ASSERT_TRUE(tokenizer.has_value()) << tokenizer.status().message();
  EncodeOptions options;
  options.add_bos = false;
  for (const nlohmann::json& c : golden_["tokenizer"]) {
    const std::string text = c["text"].get<std::string>();
    EXPECT_EQ(tokenizer->Encode(text, options), c["ids"].get<std::vector<TokenId>>()) << text;
  }
}

TEST_P(RealModelTest, ChatPromptMatchesTemplate) {
  const nlohmann::json& chat = golden_["chat"];
  Expected<ChatFormat> format = DetectChatFormat(chat["format"].get<std::string>());
  ASSERT_TRUE(format.has_value());
  std::vector<ChatMessage> messages;
  for (const nlohmann::json& m : chat["messages"]) {
    messages.push_back({m["role"].get<std::string>(), m["content"].get<std::string>()});
  }
  Expected<std::string> prompt = FormatChat(*format, messages);
  ASSERT_TRUE(prompt.has_value()) << prompt.status().message();
  EXPECT_EQ(*prompt, chat["prompt"].get<std::string>());

  Expected<Tokenizer> tokenizer = LoadHfTokenizer(directory_ + "/tokenizer.json");
  ASSERT_TRUE(tokenizer.has_value()) << tokenizer.status().message();
  EXPECT_EQ(tokenizer->Encode(*prompt), chat["ids"].get<std::vector<TokenId>>());
}

TEST_P(RealModelTest, LogitsAndGreedyMatchReference) {
  Expected<DecoderLM> model = DecoderLM::FromHf(directory_);
  ASSERT_TRUE(model.has_value()) << model.status().message();
  const std::vector<TokenId> prompt = golden_["chat"]["ids"].get<std::vector<TokenId>>();
  const auto greedy = golden_["greedy"].get<std::vector<TokenId>>();
  const auto n = static_cast<std::int64_t>(prompt.size());
  const std::int64_t vocab = model->config().vocab_size;
  Expected<KvCache> cache =
      model->NewCache(n + static_cast<std::int64_t>(greedy.size()), DType::kF32);
  ASSERT_TRUE(cache.has_value());

  std::vector<float> logits(static_cast<std::size_t>(n * vocab));
  ASSERT_TRUE(model->Forward(prompt, *cache, logits, /*all_logits=*/true).ok());
  const nlohmann::json& top = golden_["logits"];
  ASSERT_EQ(top.size(), prompt.size());
  float worst = 0.0f;
  for (std::int64_t t = 0; t < n; ++t) {
    for (const nlohmann::json& entry : top[static_cast<std::size_t>(t)]) {
      const auto id = entry[0].get<std::int64_t>();
      const float got = logits[static_cast<std::size_t>(t * vocab + id)];
      worst = std::max(worst, std::abs(got - entry[1].get<float>()));
      EXPECT_NEAR(got, entry[1].get<float>(), kLogitTolerance)
          << "position " << t << ", token " << id;
    }
  }
  RecordProperty("worst_logit_error", std::to_string(worst));

  std::vector<float> last(logits.end() - vocab, logits.end());
  for (TokenId expected : greedy) {
    const auto argmax =
        static_cast<TokenId>(std::max_element(last.begin(), last.end()) - last.begin());
    EXPECT_EQ(argmax, expected);
    const TokenId next[] = {expected};
    ASSERT_TRUE(model->Forward(next, *cache, last).ok());
  }
}

std::string TestName(const testing::TestParamInfo<const char*>& param) {
  std::string name = param.param;
  for (char& c : name) {
    if (!std::isalnum(static_cast<unsigned char>(c))) {
      c = '_';
    }
  }
  return name;
}

INSTANTIATE_TEST_SUITE_P(Goldens, RealModelTest,
                         testing::Values("SmolLM2-135M-Instruct", "TinyLlama-1.1B-Chat-v1.0",
                                         "Qwen3-0.6B", "gemma-3-1b-it",
                                         "OLMoE-1B-7B-0924-Instruct"),
                         TestName);

}  // namespace
}  // namespace rml::llm
