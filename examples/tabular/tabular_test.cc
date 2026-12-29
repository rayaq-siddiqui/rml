#include "examples/tabular/tabular.h"

#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/status.h"
#include "rml/fuzz/mutate.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

Expected<Table> Parse(const std::string& text) {
  std::istringstream in(text);
  return ReadCsv(in);
}

TEST(ReadCsvTest, HandlesQuotesBlankLinesAndCarriageReturns) {
  const Expected<Table> table = Parse("a,b\r\n1,\"x, \"\"y\"\"\"\r\n\r\n,z");
  ASSERT_TRUE(table.has_value()) << table.status().message();
  EXPECT_EQ(table->columns, (std::vector<std::string>{"a", "b"}));
  EXPECT_EQ(table->rows, (std::vector<std::vector<std::string>>{{"1", "x, \"y\""}, {"", "z"}}));
}

TEST(ReadCsvTest, DropsSpacesAroundFields) {
  const Expected<Table> table = Parse("a, b\n , x y \n");
  ASSERT_TRUE(table.has_value());
  EXPECT_EQ(table->columns, (std::vector<std::string>{"a", "b"}));
  EXPECT_EQ(table->rows, (std::vector<std::vector<std::string>>{{"", "x y"}}));
}

TEST(ReadCsvTest, RejectsMalformedFiles) {
  for (const char* text : {"", "a,b\n", "a,b\n1\n", "a\n\"open"}) {
    EXPECT_EQ(Parse(text).status().code(), StatusCode::kInvalidArgument) << text;
  }
}

TEST(MakeDatasetTest, EncodesNumbersCategoriesAndGaps) {
  const Expected<Table> table =
      Parse("id,age,plan,left\nu1,30,pro,yes\nu2,,free,no\nu3,50,pro,no\n");
  ASSERT_TRUE(table.has_value());
  const Expected<Dataset> data = MakeDataset(*table, "left", /*max_categories=*/2);
  ASSERT_TRUE(data.has_value()) << data.status().message();
  EXPECT_EQ(data->features, (std::vector<std::string>{"age", "plan=free", "plan=pro"}));
  EXPECT_EQ(data->classes, (std::vector<std::string>{"no", "yes"}));
  const float* x = data->x.data<float>();
  EXPECT_EQ(x[0], 30.0f);
  EXPECT_EQ(x[2], 1.0f);
  EXPECT_TRUE(std::isnan(x[3]));
  EXPECT_EQ(x[4], 1.0f);
  EXPECT_EQ(data->y.data<std::int32_t>()[0], 1);
  EXPECT_EQ(data->y.data<std::int32_t>()[2], 0);
}

TEST(MakeDatasetTest, RejectsABadTarget) {
  const Expected<Table> table = Parse("a,b,c\n1,x,\n2,y,p\n3,z,q\n");
  ASSERT_TRUE(table.has_value());
  for (const char* target : {"missing", "b", "c"}) {
    EXPECT_EQ(MakeDataset(*table, target).status().code(), StatusCode::kInvalidArgument) << target;
  }
}

// The label is an exclusive or of two signs: only the trees can learn it.
TEST(CompareModelsTest, RejectsTooFewRowsToSplit) {
  const Expected<Table> table = Parse("a,left\n1,yes\n2,no\n3,no\n4,no\n");
  ASSERT_TRUE(table.has_value());
  const Expected<Dataset> data = MakeDataset(*table, "left");
  ASSERT_TRUE(data.has_value()) << data.status().message();
  EXPECT_EQ(CompareModels(*data, 0).status().code(), StatusCode::kInvalidArgument);
}

TEST(CompareModelsTest, SurvivesDamagedFiles) {
  std::string csv = "age,plan,note,left\n";
  for (int i = 0; i < 12; ++i) {
    csv += std::to_string(20 + i) + (i % 2 == 0 ? ",pro,\"a, b\"," : ",free,,") +
           (i % 3 == 0 ? "yes\n" : "no\n");
  }
  csv += "nan,1e39,-inf,yes\n";
  int accepted = 0;
  for (std::uint64_t seed = 0; seed < 500; ++seed) {
    fuzz::Rng rng(seed);
    const Expected<Table> table = Parse(fuzz::MutateBytes(csv, 32, rng));
    if (!table.has_value()) continue;
    const Expected<Dataset> data = MakeDataset(*table, "left");
    if (data.has_value() && CompareModels(*data, seed).has_value()) ++accepted;
  }
  EXPECT_GT(accepted, 0);
}

TEST(CompareModelsTest, TreesLearnAnInteraction) {
  random::Generator gen(3);
  std::ostringstream csv;
  csv << "u,v,label\n";
  for (int i = 0; i < 1000; ++i) {
    const float u = gen.NextNormal();
    const float v = gen.NextNormal();
    csv << u << "," << v << "," << ((u > 0) != (v > 0) ? "differ" : "agree") << "\n";
  }
  const Expected<Table> table = Parse(csv.str());
  ASSERT_TRUE(table.has_value());
  const Expected<Dataset> data = MakeDataset(*table, "label");
  ASSERT_TRUE(data.has_value());
  const Expected<TabularResult> result = CompareModels(*data, 1);
  ASSERT_TRUE(result.has_value()) << result.status().message();
  EXPECT_EQ(result->test_rows, 200);
  ASSERT_EQ(result->models.size(), 2u);
  EXPECT_LT(result->models[0].roc_auc, 0.7f);
  EXPECT_GT(result->models[1].roc_auc, 0.97f);
}

}  // namespace
}  // namespace rml::examples
