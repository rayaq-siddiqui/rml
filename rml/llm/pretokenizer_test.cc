#include "rml/llm/pretokenizer.h"

#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

namespace rml::llm {
namespace {

const nlohmann::json& Fixture() {
  static const nlohmann::json fixture = [] {
    std::ifstream in("rml/llm/testdata/pretokenizer.json");
    return nlohmann::json::parse(in);
  }();
  return fixture;
}

std::vector<std::string> Strings(const std::vector<std::string_view>& views) {
  return {views.begin(), views.end()};
}

struct Case {
  const char* name;
  PreSplit split;
};

class PreSplitFixtureTest : public testing::TestWithParam<Case> {};

TEST_P(PreSplitFixtureTest, MatchesPythonRegex) {
  const auto texts = Fixture()["texts"].get<std::vector<std::string>>();
  const nlohmann::json& expected = Fixture()["splits"][GetParam().name];
  ASSERT_EQ(expected.size(), texts.size());
  for (std::size_t i = 0; i < texts.size(); ++i) {
    EXPECT_EQ(Strings(PreSplitText(texts[i], GetParam().split)),
              expected[i].get<std::vector<std::string>>())
        << "text " << i << ": " << texts[i];
  }
}

INSTANTIATE_TEST_SUITE_P(Patterns, PreSplitFixtureTest,
                         testing::Values(Case{"gpt2", PreSplit::kGpt2},
                                         Case{"llama3", PreSplit::kLlama3},
                                         Case{"qwen2", PreSplit::kQwen2}),
                         [](const testing::TestParamInfo<Case>& param_info) {
                           return std::string(param_info.param.name);
                         });

TEST(PreSplitTest, DigitsAreIsolated) {
  EXPECT_EQ(Strings(PreSplitText("ab 123c4", PreSplit::kDigits)),
            (std::vector<std::string>{"ab ", "1", "2", "3", "c", "4"}));
}

TEST(PreSplitTest, SequenceSplitsEachPiece) {
  const PreSplit splits[] = {PreSplit::kDigits, PreSplit::kGpt2};
  EXPECT_EQ(Strings(PreSplitText("year 2024 ok", splits)),
            (std::vector<std::string>{"year", " ", "2", "0", "2", "4", " ok"}));
  EXPECT_TRUE(PreSplitText("", splits).empty());
}

TEST(PreSplitTest, PiecesCoverMalformedUtf8) {
  const std::string text = "ab\xFF\xFE cd";
  std::string joined;
  for (std::string_view piece : PreSplitText(text, PreSplit::kLlama3)) {
    joined += piece;
  }
  EXPECT_EQ(joined, text);
}

TEST(PreSplitTest, PatternsRoundTrip) {
  for (PreSplit split : {PreSplit::kGpt2, PreSplit::kLlama3, PreSplit::kQwen2}) {
    EXPECT_EQ(PreSplitFromPattern(*PreSplitPattern(split)), split);
  }
  EXPECT_FALSE(PreSplitPattern(PreSplit::kDigits).has_value());
  EXPECT_FALSE(PreSplitFromPattern("\\w+").has_value());
}

}  // namespace
}  // namespace rml::llm
