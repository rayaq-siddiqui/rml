#include "rml/quant/ggml_type.h"

#include <cstdint>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"

namespace rml::quant {
namespace {

TEST(GgmlTypeTest, BlockLayouts) {
  EXPECT_EQ(GgmlBlockElems(GgmlType::kF32), 1u);
  EXPECT_EQ(GgmlBlockElems(GgmlType::kQ4_K), 256u);
  EXPECT_EQ(GgmlBlockBytes(GgmlType::kQ4_K), 144u);
  EXPECT_EQ(GgmlBlockBytes(GgmlType::kQ6_K), 210u);
  EXPECT_EQ(GgmlBlockBytes(GgmlType::kQ8_0), DTypeStorageBytes(DType::kQ8_0, 32));
  EXPECT_EQ(GgmlBlockBytes(GgmlType::kQ4_0), DTypeStorageBytes(DType::kQ4_0, 32));
  EXPECT_EQ(GgmlTypeName(GgmlType::kQ5_K), "Q5_K");
}

TEST(GgmlTypeTest, UnknownTypes) {
  EXPECT_TRUE(GgmlTypeIsKnown(30));
  EXPECT_FALSE(GgmlTypeIsKnown(4));
  EXPECT_FALSE(GgmlTypeIsKnown(99));
  EXPECT_EQ(GgmlBlockBytes(static_cast<GgmlType>(4)), 0u);
  EXPECT_EQ(GgmlTypeName(static_cast<GgmlType>(99)), "unknown");
}

}  // namespace
}  // namespace rml::quant
