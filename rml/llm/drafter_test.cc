#include "rml/llm/drafter.h"

#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

TEST(FindSuffixTest, FindsTheLongestEarlierOccurrence) {
  const std::vector<TokenId> context = {1, 2, 3, 4, 9, 3, 7, 1, 2, 3};
  const LookupMatch match = FindSuffix(context);
  EXPECT_EQ(match.length, 3);
  EXPECT_EQ(match.next, 3u);
}

TEST(FindSuffixTest, PrefersTheLatestAmongEquals) {
  const std::vector<TokenId> context = {5, 8, 6, 8, 7, 8};
  const LookupMatch match = FindSuffix(context);
  EXPECT_EQ(match.length, 1);
  EXPECT_EQ(match.next, 4u);
}

TEST(FindSuffixTest, MatchesMayOverlapAndAreCapped) {
  const std::vector<TokenId> context(10, 4);
  EXPECT_EQ(FindSuffix(context).length, 9);
  EXPECT_EQ(FindSuffix(context, 3).length, 3);
}

TEST(FindSuffixTest, NothingToFind) {
  EXPECT_EQ(FindSuffix({}).length, 0);
  EXPECT_EQ(FindSuffix(std::vector<TokenId>{1}).length, 0);
  EXPECT_EQ(FindSuffix(std::vector<TokenId>{1, 2, 3}).length, 0);
}

TEST(DraftPolicyTest, LearnsWhatPassesCost) {
  DraftPolicy policy;
  EXPECT_EQ(policy.PassSeconds(4), 0.0);
  policy.RecordPass(1, 0.1);
  EXPECT_DOUBLE_EQ(policy.PassSeconds(1), 0.1);
  EXPECT_GT(policy.PassSeconds(8), policy.PassSeconds(4));
  for (int i = 0; i < 50; ++i) policy.RecordPass(4, 0.4);
  EXPECT_NEAR(policy.PassSeconds(4), 0.4, 1e-3);
  EXPECT_DOUBLE_EQ(policy.PassSeconds(1), 0.1);
}

TEST(DraftPolicyTest, LearnsHowOftenGuessesHold) {
  DraftPolicy policy;
  EXPECT_EQ(policy.LookupChance(0), 0.0);
  for (int i = 0; i < 300; ++i) {
    policy.RecordLookup(2, false);
    policy.RecordDraft(0.99f, false);
    policy.RecordDraft(0.1f, true);
  }
  EXPECT_LT(policy.LookupChance(3), 0.05);  // Same range as 2.
  EXPECT_GT(policy.LookupChance(8), 0.5);
  EXPECT_LT(policy.DraftChance(0.99f), 0.05);
  EXPECT_GT(policy.DraftChance(0.2f), 0.95);
}

TEST(DraftPolicyTest, ChecksGuessesOnlyWhenTheyPay) {
  DraftPolicy policy;
  policy.RecordPass(1, 0.10);
  policy.RecordPass(2, 0.12);
  policy.RecordPass(4, 0.14);
  policy.RecordPass(8, 0.18);
  EXPECT_EQ(policy.BestLength({}), 0);
  EXPECT_EQ(policy.BestLength(std::vector<double>(7, 0.99)), 7);
  EXPECT_EQ(policy.BestLength(std::vector<double>(7, 0.05)), 0);
  EXPECT_EQ(policy.BestLength(std::vector<double>{0.9, 0.9, 0.01, 0.99}), 2);
}

}  // namespace
}  // namespace rml::llm
