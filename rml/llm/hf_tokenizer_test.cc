#include "rml/llm/hf_tokenizer.h"

#include <fstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "rml/core/status.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

const nlohmann::json& Cases() {
  static const nlohmann::json cases = [] {
    std::ifstream in("rml/llm/testdata/tokenizer_cases.json");
    return nlohmann::json::parse(in);
  }();
  return cases;
}

struct Fixture {
  const char* name;
  TokenizerKind kind;
};

class HfTokenizerTest : public testing::TestWithParam<Fixture> {};

TEST_P(HfTokenizerTest, MatchesHuggingFaceIds) {
  const std::string name = GetParam().name;
  Expected<Tokenizer> tokenizer = LoadHfTokenizer("rml/llm/testdata/" + name + ".tokenizer.json");
  ASSERT_TRUE(tokenizer.has_value()) << tokenizer.status().message();
  EXPECT_EQ(tokenizer->kind(), GetParam().kind);
  const nlohmann::json& cases = Cases()[name];
  ASSERT_FALSE(cases.empty());
  for (const nlohmann::json& c : cases) {
    const auto text = c["text"].get<std::string>();
    const auto ids = c["ids"].get<std::vector<TokenId>>();
    EncodeOptions plain;
    EXPECT_EQ(tokenizer->Encode(text, plain), ids) << text;
    EXPECT_EQ(tokenizer->Encode(text), c["ids_with_bos"].get<std::vector<TokenId>>()) << text;
    EXPECT_EQ(tokenizer->Decode(ids), c["decoded"].get<std::string>()) << text;
  }
}

INSTANTIATE_TEST_SUITE_P(Fixtures, HfTokenizerTest,
                         testing::Values(Fixture{"llama3", TokenizerKind::kByteLevelBpe},
                                         Fixture{"qwen2", TokenizerKind::kByteLevelBpe},
                                         Fixture{"gpt2_digits", TokenizerKind::kByteLevelBpe},
                                         Fixture{"spm_bpe", TokenizerKind::kSentencePieceBpe}),
                         [](const testing::TestParamInfo<Fixture>& param_info) {
                           return std::string(param_info.param.name);
                         });

TEST(ParseHfTokenizerTest, ReadsSpecialTokens) {
  Expected<TokenizerSpec> spec = ParseHfTokenizer(R"({
    "added_tokens": [{"id": 3, "content": "<|eot|>", "special": true},
                     {"id": 4, "content": "<tool>", "special": false}],
    "normalizer": null,
    "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
    "post_processor": {"type": "Sequence", "processors": [
      {"type": "ByteLevel"},
      {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<|eot|>"}},
                                                {"Sequence": {"id": "A"}}],
       "special_tokens": {"<|eot|>": {"ids": [3]}}}]},
    "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2},
              "merges": ["a b"], "ignore_merges": true}
  })");
  ASSERT_TRUE(spec.has_value()) << spec.status().message();
  EXPECT_EQ(spec->kind, TokenizerKind::kByteLevelBpe);
  EXPECT_EQ(spec->tokens, (std::vector<std::string>{"a", "b", "ab", "<|eot|>", "<tool>"}));
  EXPECT_EQ(spec->types,
            (std::vector<TokenType>{TokenType::kNormal, TokenType::kNormal, TokenType::kNormal,
                                    TokenType::kControl, TokenType::kUserDefined}));
  EXPECT_EQ(spec->merges, (std::vector<std::pair<std::string, std::string>>{{"a", "b"}}));
  EXPECT_EQ(spec->pre_splits, (std::vector<PreSplit>{PreSplit::kGpt2}));
  EXPECT_TRUE(spec->ignore_merges);
  EXPECT_EQ(spec->bos_id, 3);
  EXPECT_TRUE(spec->add_bos);
}

TEST(ParseHfTokenizerTest, IgnoresASpaceSplitAfterSpacesAreReplaced) {
  Expected<TokenizerSpec> spec = ParseHfTokenizer(R"({
    "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
    "pre_tokenizer": {"type": "Split", "pattern": {"String": " "},
                      "behavior": "MergedWithPrevious", "invert": false},
    "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}
  })");
  ASSERT_TRUE(spec.has_value()) << spec.status().message();
  EXPECT_EQ(spec->kind, TokenizerKind::kSentencePieceBpe);
  EXPECT_TRUE(spec->pre_splits.empty());
}

TEST(ParseHfTokenizerTest, RejectsHostileFiles) {
  // An id that would need a table of two billion strings.
  EXPECT_EQ(ParseHfTokenizer(R"({"pre_tokenizer": {"type": "ByteLevel"},
                                 "model": {"vocab": {"a": 2147483646}, "merges": []}})")
                .status()
                .code(),
            StatusCode::kInvalidArgument);
  // Nesting that would overflow the stack when copied.
  const int depth = 1 << 20;
  EXPECT_EQ(ParseHfTokenizer(R"({"normalizer": )" + std::string(depth, '[') +
                             std::string(depth, ']') + "}")
                .status()
                .code(),
            StatusCode::kInvalidArgument);
}

TEST(ParseHfTokenizerTest, IgnoresABosTokenWithoutIds) {
  for (const char* token : {"{}", "7", R"({"ids": 1})", R"({"ids": [-1]})"}) {
    Expected<TokenizerSpec> spec = ParseHfTokenizer(
        R"({"pre_tokenizer": {"type": "ByteLevel"},
            "post_processor": {"type": "TemplateProcessing",
                               "single": [{"SpecialToken": {"id": "s"}}],
                               "special_tokens": {"s": )" +
        std::string(token) + R"(}},
            "model": {"vocab": {"a": 0}, "merges": []}})");
    ASSERT_TRUE(spec.has_value()) << spec.status().message();
    EXPECT_FALSE(spec->bos_id.has_value()) << token;
  }
}

TEST(ParseHfTokenizerTest, RejectsWhatItCannotRun) {
  const char* unsupported[] = {
      R"({"model": {"type": "WordPiece", "vocab": {}}})",
      R"({"normalizer": {"type": "Lowercase"}, "pre_tokenizer": {"type": "ByteLevel"},
          "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}})",
      R"({"pre_tokenizer": {"type": "Split", "pattern": {"Regex": "\\w+"},
                            "behavior": "Isolated"},
          "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}})",
      R"({"pre_tokenizer": {"type": "Split", "pattern": {"String": " "},
                            "behavior": "MergedWithPrevious"},
          "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}})",
      R"({"pre_tokenizer": null, "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}})",
  };
  for (const char* json : unsupported) {
    EXPECT_EQ(ParseHfTokenizer(json).status().code(), StatusCode::kUnsupported) << json;
  }
  const char* malformed[] = {
      "not json",
      R"({"model": {"type": "BPE", "vocab": {"a": -1}, "merges": []}})",
      R"({"model": {"type": "BPE", "vocab": {"a": 0}, "merges": ["ab"]}})",
      R"({"model": {"type": "BPE", "vocab": {"a": 0}}})",
      R"({"pre_tokenizer": {"type": "ByteLevel"},
          "model": {"type": "BPE", "vocab": {"a": 0}, "merges": [], "unk_token": "<unk>"}})",
  };
  for (const char* json : malformed) {
    EXPECT_EQ(ParseHfTokenizer(json).status().code(), StatusCode::kInvalidArgument) << json;
  }
  EXPECT_EQ(LoadHfTokenizer("rml/llm/testdata/missing.json").status().code(),
            StatusCode::kNotFound);
}

}  // namespace
}  // namespace rml::llm
