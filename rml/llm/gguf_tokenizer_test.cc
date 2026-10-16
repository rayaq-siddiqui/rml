#include "rml/llm/gguf_tokenizer.h"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "rml/core/status.h"
#include "rml/io/gguf.h"
#include "rml/llm/hf_tokenizer.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

using io::GgufMetadata;
using io::GgufType;
using io::GgufValue;

nlohmann::json ReadJson(const std::string& path) {
  std::ifstream in(path);
  return nlohmann::json::parse(in);
}

std::string TempPath(const std::string& name) {
  const char* dir = std::getenv("TEST_TMPDIR");
  return std::string(dir != nullptr ? dir : "/tmp") + "/" + name;
}

io::GgufReader WriteAndOpen(const std::string& name, const GgufMetadata& metadata) {
  const std::string path = TempPath(name);
  const Status written = io::WriteGguf(path, metadata, std::vector<io::GgufTensorData>{});
  EXPECT_TRUE(written.ok()) << written.message();
  Expected<io::GgufReader> reader = io::GgufReader::Open(path);
  EXPECT_TRUE(reader.has_value()) << reader.status().message();
  return *std::move(reader);
}

std::vector<std::int64_t> TypesOf(const TokenizerSpec& spec) {
  std::vector<std::int64_t> types;
  for (TokenType t : spec.types) {
    types.push_back(static_cast<std::int64_t>(t));
  }
  return types;
}

// What llama.cpp's converter writes for a byte-level tokenizer.json.
GgufMetadata ByteLevelMetadata(const TokenizerSpec& spec, const std::string& pre) {
  std::vector<std::string> merges;
  for (const auto& [a, b] : spec.merges) {
    merges.push_back(a + " " + b);
  }
  GgufMetadata metadata = {
      {"tokenizer.ggml.model", GgufValue::String("gpt2")},
      {"tokenizer.ggml.pre", GgufValue::String(pre)},
      {"tokenizer.ggml.tokens", GgufValue::StringArray(spec.tokens)},
      {"tokenizer.ggml.token_type", GgufValue::IntArray(GgufType::kI32, TypesOf(spec))},
      {"tokenizer.ggml.merges", GgufValue::StringArray(merges)},
      {"tokenizer.ggml.add_bos_token", GgufValue::Bool(spec.add_bos)},
  };
  if (spec.bos_id) {
    metadata.emplace_back("tokenizer.ggml.bos_token_id", GgufValue::U32(*spec.bos_id));
  }
  return metadata;
}

struct Fixture {
  const char* name;
  const char* pre;
};

class GgufByteLevelTest : public testing::TestWithParam<Fixture> {};

TEST_P(GgufByteLevelTest, MatchesHuggingFaceIds) {
  const std::string name = GetParam().name;
  Expected<TokenizerSpec> hf =
      ParseHfTokenizer(ReadJson("rml/llm/testdata/" + name + ".tokenizer.json").dump());
  ASSERT_TRUE(hf.has_value()) << hf.status().message();
  const io::GgufReader gguf = WriteAndOpen(name + ".gguf", ByteLevelMetadata(*hf, GetParam().pre));
  Expected<Tokenizer> tokenizer = LoadGgufTokenizer(gguf);
  ASSERT_TRUE(tokenizer.has_value()) << tokenizer.status().message();
  const nlohmann::json cases = ReadJson("rml/llm/testdata/tokenizer_cases.json")[name];
  ASSERT_FALSE(cases.empty());
  for (const nlohmann::json& c : cases) {
    const auto text = c["text"].get<std::string>();
    EXPECT_EQ(tokenizer->Encode(text), c["ids_with_bos"].get<std::vector<TokenId>>()) << text;
  }
}

INSTANTIATE_TEST_SUITE_P(Fixtures, GgufByteLevelTest,
                         testing::Values(Fixture{"llama3", "llama-bpe"}, Fixture{"qwen2", "qwen2"},
                                         Fixture{"gpt2_digits", "smollm"}),
                         [](const testing::TestParamInfo<Fixture>& param_info) {
                           return std::string(param_info.param.name);
                         });

GgufMetadata SentencePieceMetadata() {
  std::vector<std::string> tokens;
  std::vector<double> scores;
  std::vector<std::int64_t> types;
  for (const nlohmann::json& entry : ReadJson("rml/llm/testdata/spm.vocab.json")) {
    tokens.push_back(entry["piece"].get<std::string>());
    scores.push_back(entry["score"].get<double>());
    types.push_back(entry["type"].get<std::int64_t>());
  }
  return {
      {"tokenizer.ggml.model", GgufValue::String("llama")},
      {"tokenizer.ggml.tokens", GgufValue::StringArray(tokens)},
      {"tokenizer.ggml.scores", GgufValue::FloatArray(GgufType::kF32, scores)},
      {"tokenizer.ggml.token_type", GgufValue::IntArray(GgufType::kI32, types)},
      {"tokenizer.ggml.unknown_token_id", GgufValue::U32(0)},
      {"tokenizer.ggml.bos_token_id", GgufValue::U32(1)},
      {"tokenizer.ggml.eos_token_id", GgufValue::U32(2)},
      {"tokenizer.ggml.eot_token_id", GgufValue::U32(2)},
  };
}

TEST(GgufTokenizerTest, SentencePieceMatchesReference) {
  const io::GgufReader gguf = WriteAndOpen("spm.gguf", SentencePieceMetadata());
  Expected<Tokenizer> tokenizer = LoadGgufTokenizer(gguf);
  ASSERT_TRUE(tokenizer.has_value()) << tokenizer.status().message();
  EXPECT_EQ(tokenizer->kind(), TokenizerKind::kSentencePieceBpe);
  EXPECT_TRUE(tokenizer->add_bos());
  EXPECT_EQ(tokenizer->eos_ids(), std::vector<TokenId>{2});
  const nlohmann::json cases = ReadJson("rml/llm/testdata/tokenizer_cases.json")["spm"];
  ASSERT_FALSE(cases.empty());
  for (const nlohmann::json& c : cases) {
    const auto text = c["text"].get<std::string>();
    std::vector<TokenId> ids = {1};
    for (TokenId id : c["ids"].get<std::vector<TokenId>>()) {
      ids.push_back(id);
    }
    EXPECT_EQ(tokenizer->Encode(text), ids) << text;
  }
}

TEST(GgufTokenizerTest, RejectsUnknownModelsAndBadIds) {
  GgufMetadata bert = SentencePieceMetadata();
  bert[0].second = GgufValue::String("bert");
  EXPECT_EQ(TokenizerSpecFromGguf(WriteAndOpen("bert.gguf", bert)).status().code(),
            StatusCode::kUnsupported);

  GgufMetadata unknown_pre = {
      {"tokenizer.ggml.model", GgufValue::String("gpt2")},
      {"tokenizer.ggml.pre", GgufValue::String("mystery")},
  };
  EXPECT_EQ(TokenizerSpecFromGguf(WriteAndOpen("pre.gguf", unknown_pre)).status().code(),
            StatusCode::kUnsupported);

  GgufMetadata bad_bos = SentencePieceMetadata();
  bad_bos[5].second = GgufValue::U32(100000);
  EXPECT_EQ(TokenizerSpecFromGguf(WriteAndOpen("bos.gguf", bad_bos)).status().code(),
            StatusCode::kInvalidArgument);

  GgufMetadata no_tokens = {{"tokenizer.ggml.model", GgufValue::String("llama")}};
  EXPECT_EQ(TokenizerSpecFromGguf(WriteAndOpen("empty.gguf", no_tokens)).status().code(),
            StatusCode::kNotFound);
}

}  // namespace
}  // namespace rml::llm
