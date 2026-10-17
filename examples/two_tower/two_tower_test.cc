#include "examples/two_tower/two_tower.h"

#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::examples {
namespace {

TEST(MakeClicksTest, ColdItemsAndTestUsersStayOutOfTraining) {
  const ClickData data = MakeClicks({.users = 200, .items = 100});
  EXPECT_EQ(data.first_cold_item, 80);
  EXPECT_EQ(data.true_logits.shape(), (Shape{200, 100}));
  bool any_cold_test_click = false;
  for (const Click& c : data.train) {
    EXPECT_LT(c.user, 160);
    EXPECT_LT(c.item, data.first_cold_item);
  }
  for (const Click& c : data.test) {
    EXPECT_GE(c.user, 160);
    any_cold_test_click |= c.item >= data.first_cold_item;
  }
  EXPECT_TRUE(any_cold_test_click);
  EXPECT_EQ(data.test.size(), 400u);
}

TEST(RecallTest, RanksWarmAndColdClicksSeparatelyAndBreaksTiesByIndex) {
  ClickData data;
  data.first_cold_item = 3;
  // Item 1 is second of the warm items 0..2; item 4 ties item 3 and so
  // ranks after it among the cold items 3..4.
  data.test = {{.user = 0, .item = 1}, {.user = 0, .item = 4}};
  const Tensor scores = Tensor::FromValues<float>(Shape{1, 5}, std::vector<float>{5, 4, 3, 9, 9});
  const RecallAtK top1 = Recall(data, scores, 1);
  EXPECT_FLOAT_EQ(top1.warm, 0);
  EXPECT_FLOAT_EQ(top1.cold, 0);
  const RecallAtK top2 = Recall(data, scores, 2);
  EXPECT_FLOAT_EQ(top2.warm, 1);
  EXPECT_FLOAT_EQ(top2.cold, 1);
}

TEST(CompareRetrieversTest, LogqCorrectionBeatsInBatchAndTowersHandleColdItems) {
  TwoTowerOptions options;
  options.data.users = 1000;
  options.data.items = 500;
  options.tower.epochs = 10;
  const TwoTowerResult result = CompareRetrievers(options);
  ASSERT_EQ(result.scores.size(), 4u);
  const RecallAtK oracle = result.scores[0].recall;
  const RecallAtK popularity = result.scores[1].recall;
  const RecallAtK in_batch = result.scores[2].recall;
  const RecallAtK logq = result.scores[3].recall;
  EXPECT_GT(oracle.warm, logq.warm);
  EXPECT_GT(logq.warm, in_batch.warm);
  EXPECT_GT(logq.warm, popularity.warm);
  EXPECT_GT(logq.cold, 2 * popularity.cold);
  EXPECT_GT(result.ivf_recall, 0.6f);
  EXPECT_LT(result.ivf_scanned_fraction, 0.5f);
}

}  // namespace
}  // namespace rml::examples
