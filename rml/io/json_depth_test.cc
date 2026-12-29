#include "rml/io/json_depth.h"

#include <string>

#include "gtest/gtest.h"

namespace rml::io {
namespace {

TEST(JsonDepthTest, CountsOpenArraysAndObjects) {
  EXPECT_TRUE(JsonDepthWithin("", 0));
  EXPECT_TRUE(JsonDepthWithin("7", 0));
  EXPECT_FALSE(JsonDepthWithin("[]", 0));
  EXPECT_TRUE(JsonDepthWithin(R"([{"a": []}, [[]]])", 3));
  EXPECT_FALSE(JsonDepthWithin(R"([{"a": []}, [[]]])", 2));
  EXPECT_FALSE(JsonDepthWithin(std::string(1 << 20, '[')));
}

TEST(JsonDepthTest, IgnoresBracketsInStrings) {
  EXPECT_TRUE(JsonDepthWithin(R"(["[[[", "\"[[[", "\\"])", 1));
}

}  // namespace
}  // namespace rml::io
