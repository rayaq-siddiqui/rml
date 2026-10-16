#include "rml/core/status.h"

#include <memory>
#include <string>

#include "gtest/gtest.h"

namespace rml {
namespace {

Expected<int> ParsePositive(int x) {
  if (x <= 0) return InvalidArgumentError("not positive: " + std::to_string(x));
  return x;
}

Expected<int> Doubled(int x) {
  RML_ASSIGN_OR_RETURN(int v, ParsePositive(x));
  return v * 2;
}

Status Validate(int x) {
  RML_RETURN_IF_ERROR(ParsePositive(x).status());
  return OkStatus();
}

TEST(Status, DefaultIsOk) {
  Status s;
  EXPECT_TRUE(s.ok());
  EXPECT_EQ(s.ToString(), "OK");
}

TEST(Status, CarriesCodeAndMessage) {
  Status s = NotFoundError("tensor 'w'");
  EXPECT_FALSE(s.ok());
  EXPECT_EQ(s.code(), StatusCode::kNotFound);
  EXPECT_EQ(s.ToString(), "NOT_FOUND: tensor 'w'");
}

TEST(Expected, HoldsValue) {
  Expected<int> e = ParsePositive(3);
  ASSERT_TRUE(e.has_value());
  EXPECT_EQ(*e, 3);
  EXPECT_TRUE(e.status().ok());
}

TEST(Expected, HoldsError) {
  Expected<int> e = ParsePositive(-1);
  ASSERT_FALSE(e.has_value());
  EXPECT_EQ(e.status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(e.value_or(7), 7);
}

TEST(Expected, MacrosPropagate) {
  EXPECT_EQ(*Doubled(4), 8);
  EXPECT_EQ(Doubled(0).status().code(), StatusCode::kInvalidArgument);
  EXPECT_TRUE(Validate(1).ok());
  EXPECT_FALSE(Validate(-5).ok());
}

TEST(Expected, SupportsMoveOnlyTypes) {
  Expected<std::unique_ptr<int>> e = std::make_unique<int>(5);
  std::unique_ptr<int> p = std::move(e).value();
  EXPECT_EQ(*p, 5);
}

TEST(CheckDeathTest, AbortsWithMessage) {
  EXPECT_DEATH(RML_CHECK(1 == 2, "math is broken"), "math is broken");
  EXPECT_DEATH((void)ParsePositive(-1).value(), "INVALID_ARGUMENT");
}

}  // namespace
}  // namespace rml
