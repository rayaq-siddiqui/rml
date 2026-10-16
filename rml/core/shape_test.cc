#include "rml/core/shape.h"

#include <cstdint>
#include <optional>

#include "gtest/gtest.h"

namespace rml {
namespace {

TEST(ShapeTest, BasicsAndNumElements) {
  Shape s{2, 3, 4};
  EXPECT_EQ(s.rank(), 3);
  EXPECT_EQ(s[1], 3);
  EXPECT_EQ(s.NumElements(), 24);
  EXPECT_EQ(s.ToString(), "[2, 3, 4]");
  EXPECT_EQ(Shape{}.NumElements(), 1);
  EXPECT_EQ((Shape{3, 0, 2}).NumElements(), 0);
}

TEST(ShapeTest, InsertEraseAndEquality) {
  Shape s{2, 4};
  s.Insert(1, 3);
  EXPECT_EQ(s, (Shape{2, 3, 4}));
  s.Insert(3, 1);
  EXPECT_EQ(s, (Shape{2, 3, 4, 1}));
  s.Erase(0);
  EXPECT_EQ(s, (Shape{3, 4, 1}));
  EXPECT_NE(s, (Shape{3, 4}));
}

TEST(ShapeTest, RankLimitAndNegativeDimDie) {
  EXPECT_DEATH((Shape{1, 1, 1, 1, 1, 1, 1, 1, 1}), "kMaxRank");
  EXPECT_DEATH((Shape{2, -1}), "negative");
}

TEST(ShapeTest, ContiguousStrides) {
  EXPECT_EQ(ContiguousStrides(Shape{2, 3, 4}), (Strides{12, 4, 1}));
  EXPECT_EQ(ContiguousStrides(Shape{5}), (Strides{1}));
  EXPECT_EQ(ContiguousStrides(Shape{}), (Strides{}));
}

TEST(ShapeTest, NormalizeAxis) {
  EXPECT_EQ(NormalizeAxis(-1, 3), 2);
  EXPECT_EQ(NormalizeAxis(0, 3), 0);
  EXPECT_DEATH(NormalizeAxis(3, 3), "axis out of range");
  EXPECT_DEATH(NormalizeAxis(-4, 3), "axis out of range");
}

TEST(BroadcastTest, CompatibleShapes) {
  EXPECT_EQ(BroadcastShapes(Shape{2, 3}, Shape{2, 3}), (Shape{2, 3}));
  EXPECT_EQ(BroadcastShapes(Shape{2, 1}, Shape{1, 3}), (Shape{2, 3}));
  EXPECT_EQ(BroadcastShapes(Shape{4, 2, 3}, Shape{3}), (Shape{4, 2, 3}));
  EXPECT_EQ(BroadcastShapes(Shape{}, Shape{5, 2}), (Shape{5, 2}));
  EXPECT_EQ(BroadcastShapes(Shape{0, 1}, Shape{1, 4}), (Shape{0, 4}));
}

TEST(BroadcastTest, IncompatibleShapes) {
  EXPECT_EQ(BroadcastShapes(Shape{2, 3}, Shape{3, 2}), std::nullopt);
  EXPECT_EQ(BroadcastShapes(Shape{4}, Shape{3}), std::nullopt);
}

TEST(BroadcastTest, Strides) {
  // A [3, 1] column broadcast to [2, 3, 4].
  EXPECT_EQ(BroadcastStrides(Shape{3, 1}, Strides{1, 1}, Shape{2, 3, 4}), (Strides{0, 1, 0}));
  EXPECT_EQ(BroadcastStrides(Shape{4}, Strides{1}, Shape{2, 4}), (Strides{0, 1}));
  EXPECT_DEATH(BroadcastStrides(Shape{3}, Strides{1}, Shape{4}), "broadcast");
}

}  // namespace
}  // namespace rml
