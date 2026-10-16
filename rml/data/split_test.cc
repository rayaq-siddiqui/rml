#include "rml/data/split.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::data {
namespace {

// Asserts train and test are disjoint and together cover 0..n-1.
void ExpectPartition(const Split& s, std::int64_t n) {
  std::vector<std::int64_t> all = s.train;
  all.insert(all.end(), s.test.begin(), s.test.end());
  std::sort(all.begin(), all.end());
  ASSERT_EQ(static_cast<std::int64_t>(all.size()), n);
  for (std::int64_t i = 0; i < n; ++i) EXPECT_EQ(all[static_cast<std::size_t>(i)], i);
}

std::int64_t CountLabel(const std::vector<std::int64_t>& idx, const std::vector<std::int32_t>& y,
                        std::int32_t label) {
  return std::count_if(idx.begin(), idx.end(),
                       [&](std::int64_t i) { return y[static_cast<std::size_t>(i)] == label; });
}

// 90 of class 0 and 10 of class 1.
std::vector<std::int32_t> Imbalanced() {
  std::vector<std::int32_t> y(100, 0);
  for (int i = 0; i < 100; i += 10) y[static_cast<std::size_t>(i)] = 1;
  return y;
}

TEST(TrainTestSplitTest, HoldsOutTheFraction) {
  random::Generator gen(1);
  const Split s = TrainTestSplit(50, 0.2, gen);
  EXPECT_EQ(s.test.size(), 10u);
  ExpectPartition(s, 50);
}

TEST(TrainTestSplitTest, SameSeedSameSplit) {
  random::Generator a(7);
  random::Generator b(7);
  EXPECT_EQ(TrainTestSplit(30, 0.3, a).test, TrainTestSplit(30, 0.3, b).test);
}

TEST(StratifiedSplitTest, KeepsClassProportions) {
  const std::vector<std::int32_t> y = Imbalanced();
  random::Generator gen(3);
  const Split s = StratifiedSplit(Tensor::FromValues<std::int32_t>({100}, y), 0.2, gen);
  ExpectPartition(s, 100);
  EXPECT_EQ(CountLabel(s.test, y, 1), 2);
  EXPECT_EQ(CountLabel(s.test, y, 0), 18);
}

TEST(KFoldTest, FoldsPartitionAndTestChunksCoverEverything) {
  const std::vector<Split> folds = KFold(10, 3);
  ASSERT_EQ(folds.size(), 3u);
  EXPECT_EQ(folds[0].test, (std::vector<std::int64_t>{0, 1, 2, 3}));
  EXPECT_EQ(folds[2].test, (std::vector<std::int64_t>{7, 8, 9}));
  std::vector<std::int64_t> tested;
  for (const Split& f : folds) {
    ExpectPartition(f, 10);
    tested.insert(tested.end(), f.test.begin(), f.test.end());
  }
  std::sort(tested.begin(), tested.end());
  EXPECT_EQ(tested.size(), 10u);
  EXPECT_EQ(std::adjacent_find(tested.begin(), tested.end()), tested.end());
}

TEST(KFoldTest, ShufflesWithAGenerator) {
  random::Generator gen(5);
  const std::vector<Split> folds = KFold(20, 4, &gen);
  for (const Split& f : folds) ExpectPartition(f, 20);
  EXPECT_NE(folds[0].test, (std::vector<std::int64_t>{0, 1, 2, 3, 4}));
}

TEST(StratifiedKFoldTest, EveryFoldSeesEveryClass) {
  const std::vector<std::int32_t> y = Imbalanced();
  random::Generator gen(9);
  const std::vector<Split> folds =
      StratifiedKFold(Tensor::FromValues<std::int32_t>({100}, y), 5, gen);
  for (const Split& f : folds) {
    ExpectPartition(f, 100);
    EXPECT_EQ(f.test.size(), 20u);
    EXPECT_EQ(CountLabel(f.test, y, 1), 2);
  }
}

TEST(KFoldDeathTest, NeedsAtLeastTwoFolds) { EXPECT_DEATH(KFold(10, 1), "2 <= k"); }

}  // namespace
}  // namespace rml::data
