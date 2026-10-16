#include "rml/llm/tokenizer.h"

#include <cstdint>
#include <fstream>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "rml/core/status.h"
#include "rml/llm/unicode.h"

namespace rml::llm {
namespace {

nlohmann::json ReadJson(const std::string& path) {
  std::ifstream in(path);
  return nlohmann::json::parse(in);
}

// The sentencepiece-trained vocabulary, stored as GGUF stores it: pieces,
// scores and types, with no merge list.
TokenizerSpec SentencePieceSpec() {
  TokenizerSpec spec;
  spec.kind = TokenizerKind::kSentencePieceBpe;
  for (const nlohmann::json& entry : ReadJson("rml/llm/testdata/spm.vocab.json")) {
    spec.tokens.push_back(entry["piece"].get<std::string>());
    spec.scores.push_back(entry["score"].get<float>());
    spec.types.push_back(static_cast<TokenType>(entry["type"].get<int>()));
  }
  spec.unk_id = 0;
  spec.bos_id = 1;
  spec.eos_ids = {2};
  return spec;
}

TEST(TokenizerTest, SentencePieceScoresMatchReference) {
  Expected<Tokenizer> tokenizer = Tokenizer::Create(SentencePieceSpec());
  ASSERT_TRUE(tokenizer.has_value()) << tokenizer.status().message();
  const nlohmann::json cases = ReadJson("rml/llm/testdata/tokenizer_cases.json")["spm"];
  ASSERT_FALSE(cases.empty());
  for (const nlohmann::json& c : cases) {
    const auto text = c["text"].get<std::string>();
    const auto ids = c["ids"].get<std::vector<TokenId>>();
    EXPECT_EQ(tokenizer->Encode(text), ids) << text;
    EXPECT_EQ(tokenizer->Decode(ids), c["decoded"].get<std::string>()) << text;
  }
}

TEST(TokenizerTest, AddsBosOnRequest) {
  Expected<Tokenizer> tokenizer = Tokenizer::Create(SentencePieceSpec());
  ASSERT_TRUE(tokenizer.has_value());
  EncodeOptions options;
  options.add_bos = true;
  const std::vector<TokenId> ids = tokenizer->Encode("Hello", options);
  ASSERT_FALSE(ids.empty());
  EXPECT_EQ(ids.front(), 1);
  EXPECT_EQ(std::vector<TokenId>(ids.begin() + 1, ids.end()), tokenizer->Encode("Hello"));
  EXPECT_EQ(tokenizer->Decode(ids, /*skip_special=*/true), "Hello");
  EXPECT_TRUE(tokenizer->IsEos(2));
  EXPECT_FALSE(tokenizer->IsEos(1));
}

TEST(TokenizerTest, ByteAlphabetIsABijection) {
  std::set<char32_t> seen;
  for (int b = 0; b < 256; ++b) {
    const char32_t cp = ByteToUnicode(static_cast<std::uint8_t>(b));
    EXPECT_TRUE(seen.insert(cp).second) << b;
    EXPECT_EQ(UnicodeToByte(cp), std::optional<std::uint8_t>(static_cast<std::uint8_t>(b)));
  }
  EXPECT_EQ(ByteToUnicode(' '), U'Ġ');   // "Ġ"
  EXPECT_EQ(ByteToUnicode('\n'), U'Ċ');  // "Ċ"
  EXPECT_EQ(ByteToUnicode('a'), U'a');
  EXPECT_EQ(UnicodeToByte(U'一'), std::nullopt);
}

// A byte-level vocabulary of the 256 bytes plus "ab", "abc" and a special.
TokenizerSpec TinyByteLevelSpec() {
  TokenizerSpec spec;
  for (int b = 0; b < 256; ++b) {
    spec.tokens.push_back(EncodeUtf8(ByteToUnicode(static_cast<std::uint8_t>(b))));
  }
  spec.tokens.push_back("ab");
  spec.tokens.push_back("abc");
  spec.tokens.push_back("<|end|>");
  spec.types.assign(spec.tokens.size(), TokenType::kNormal);
  spec.types.back() = TokenType::kControl;
  spec.merges = {{"a", "b"}, {"ab", "c"}};
  spec.pre_splits = {PreSplit::kGpt2};
  spec.eos_ids = {258};
  return spec;
}

TEST(TokenizerTest, ByteLevelMergesAndSpecials) {
  Expected<Tokenizer> tokenizer = Tokenizer::Create(TinyByteLevelSpec());
  ASSERT_TRUE(tokenizer.has_value()) << tokenizer.status().message();
  EXPECT_EQ(tokenizer->Encode("abcab"), (std::vector<TokenId>{257, 256}));
  EXPECT_EQ(tokenizer->Encode("ab<|end|>c"), (std::vector<TokenId>{256, 258, 'c'}));
  EncodeOptions literal;
  literal.parse_special = false;
  const std::vector<TokenId> ids = tokenizer->Encode("<|end|>", literal);
  EXPECT_EQ(ids.size(), 7u);
  EXPECT_EQ(tokenizer->Decode(ids), "<|end|>");
  EXPECT_EQ(tokenizer->TokenBytes(' '), " ");
  EXPECT_EQ(tokenizer->TokenText(' '), "\xC4\xA0");
  const std::vector<TokenId> with_end = {256, 258};
  EXPECT_EQ(tokenizer->Decode(with_end), "ab<|end|>");
  EXPECT_EQ(tokenizer->Decode(with_end, /*skip_special=*/true), "ab");
}

TEST(TokenizerTest, ByteLevelDropsBytesOutsideTheVocabulary) {
  TokenizerSpec spec = TinyByteLevelSpec();
  spec.tokens[0] = "unused";
  Expected<Tokenizer> dropping = Tokenizer::Create(spec);
  ASSERT_TRUE(dropping.has_value()) << dropping.status().message();
  EXPECT_EQ(dropping->Encode(std::string("a\0b", 3)), (std::vector<TokenId>{'a', 'b'}));

  spec.unk_id = 1;
  Expected<Tokenizer> unknown = Tokenizer::Create(spec);
  ASSERT_TRUE(unknown.has_value()) << unknown.status().message();
  EXPECT_EQ(unknown->Encode(std::string("a\0b", 3)), (std::vector<TokenId>{'a', 1, 'b'}));
}

TEST(TokenizerTest, RejectsBadSpecs) {
  EXPECT_EQ(Tokenizer::Create(TokenizerSpec{}).status().code(), StatusCode::kInvalidArgument);

  TokenizerSpec bad_merge = TinyByteLevelSpec();
  bad_merge.merges.push_back({"x", "y"});
  EXPECT_EQ(Tokenizer::Create(bad_merge).status().code(), StatusCode::kInvalidArgument);

  TokenizerSpec bad_eos = TinyByteLevelSpec();
  bad_eos.eos_ids = {1000};
  EXPECT_EQ(Tokenizer::Create(bad_eos).status().code(), StatusCode::kInvalidArgument);

  TokenizerSpec no_scores = SentencePieceSpec();
  no_scores.scores.clear();
  EXPECT_EQ(Tokenizer::Create(no_scores).status().code(), StatusCode::kInvalidArgument);

  TokenizerSpec bos_without_id = SentencePieceSpec();
  bos_without_id.bos_id.reset();
  bos_without_id.add_bos = true;
  EXPECT_EQ(Tokenizer::Create(bos_without_id).status().code(), StatusCode::kInvalidArgument);
}

TEST(TokenizerDeathTest, TokenIdOutOfRange) {
  Expected<Tokenizer> tokenizer = Tokenizer::Create(TinyByteLevelSpec());
  ASSERT_TRUE(tokenizer.has_value());
  EXPECT_DEATH(tokenizer->TokenBytes(-1), "out of range");
  EXPECT_DEATH(tokenizer->TokenText(tokenizer->vocab_size()), "out of range");
}

}  // namespace
}  // namespace rml::llm
