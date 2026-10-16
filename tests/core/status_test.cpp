#include "rml/core/status.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>

namespace rml {
namespace {

Expected<int> parse_positive(int x) {
  if (x <= 0) return invalid_argument("not positive: " + std::to_string(x));
  return x;
}

Expected<int> doubled(int x) {
  RML_ASSIGN_OR_RETURN(int v, parse_positive(x));
  return v * 2;
}

Status validate(int x) {
  RML_RETURN_IF_ERROR(parse_positive(x).status());
  return Status::ok();
}

TEST(Status, DefaultIsOk) {
  Status s;
  EXPECT_TRUE(s.is_ok());
  EXPECT_EQ(s.to_string(), "OK");
}

TEST(Status, CarriesCodeAndMessage) {
  Status s = not_found("tensor 'w'");
  EXPECT_FALSE(s.is_ok());
  EXPECT_EQ(s.code(), StatusCode::kNotFound);
  EXPECT_EQ(s.to_string(), "NOT_FOUND: tensor 'w'");
}

TEST(Expected, HoldsValue) {
  Expected<int> e = parse_positive(3);
  ASSERT_TRUE(e.has_value());
  EXPECT_EQ(*e, 3);
  EXPECT_TRUE(e.status().is_ok());
}

TEST(Expected, HoldsError) {
  Expected<int> e = parse_positive(-1);
  ASSERT_FALSE(e.has_value());
  EXPECT_EQ(e.status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(e.value_or(7), 7);
}

TEST(Expected, MacrosPropagate) {
  EXPECT_EQ(*doubled(4), 8);
  EXPECT_EQ(doubled(0).status().code(), StatusCode::kInvalidArgument);
  EXPECT_TRUE(validate(1).is_ok());
  EXPECT_FALSE(validate(-5).is_ok());
}

TEST(Expected, SupportsMoveOnlyTypes) {
  Expected<std::unique_ptr<int>> e = std::make_unique<int>(5);
  std::unique_ptr<int> p = std::move(e).value();
  EXPECT_EQ(*p, 5);
}

TEST(CheckDeathTest, AbortsWithMessage) {
  EXPECT_DEATH(RML_CHECK(1 == 2, "math is broken"), "math is broken");
  EXPECT_DEATH((void)parse_positive(-1).value(), "INVALID_ARGUMENT");
}

}  // namespace
}  // namespace rml
