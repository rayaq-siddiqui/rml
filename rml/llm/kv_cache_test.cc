#include "rml/llm/kv_cache.h"

#include <cstdint>
#include <set>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/llm/config.h"

namespace rml::llm {
namespace {

ModelConfig Config() {
  ModelConfig config;
  config.num_layers = 3;
  config.num_heads = 4;
  config.num_kv_heads = 2;
  config.head_dim = 8;
  return config;
}

TEST(KvCacheTest, GrowsAPageAtATime) {
  Expected<KvCache> cache = KvCache::Create(Config(), 40, 16);
  ASSERT_TRUE(cache.has_value()) << cache.status().message();
  EXPECT_EQ(cache->capacity(), 48);
  EXPECT_EQ(cache->kv_size(), 16);
  EXPECT_EQ(cache->pages_in_use(), 0);
  ASSERT_TRUE(cache->Extend(1).ok());
  EXPECT_EQ(cache->pages_in_use(), 1);
  ASSERT_TRUE(cache->Extend(15).ok());
  EXPECT_EQ(cache->pages_in_use(), 1);
  ASSERT_TRUE(cache->Extend(1).ok());
  EXPECT_EQ(cache->size(), 17);
  EXPECT_EQ(cache->pages_in_use(), 2);
}

TEST(KvCacheTest, SlotsAreDisjointAndKeepTheirValues) {
  Expected<KvCache> cache = KvCache::Create(Config(), 20, 4);
  ASSERT_TRUE(cache.has_value());
  ASSERT_TRUE(cache->Extend(20).ok());
  std::set<const float*> slots;
  for (std::int64_t layer = 0; layer < 3; ++layer) {
    for (std::int64_t pos = 0; pos < 20; ++pos) {
      float* k = cache->Key(layer, pos);
      float* v = cache->Value(layer, pos);
      EXPECT_TRUE(slots.insert(k).second);
      EXPECT_TRUE(slots.insert(v).second);
      for (std::int64_t i = 0; i < 16; ++i) {
        k[i] = static_cast<float>(layer * 1000 + pos * 10 + i);
        v[i] = -k[i];
      }
    }
  }
  for (std::int64_t layer = 0; layer < 3; ++layer) {
    for (std::int64_t pos = 0; pos < 20; ++pos) {
      EXPECT_EQ(cache->Key(layer, pos)[15], static_cast<float>(layer * 1000 + pos * 10 + 15));
      EXPECT_EQ(cache->Value(layer, pos)[0], -static_cast<float>(layer * 1000 + pos * 10));
    }
  }
}

TEST(KvCacheTest, TruncateReturnsPagesForReuse) {
  Expected<KvCache> cache = KvCache::Create(Config(), 16, 4);
  ASSERT_TRUE(cache.has_value());
  ASSERT_TRUE(cache->Extend(10).ok());
  EXPECT_EQ(cache->pages_in_use(), 3);
  cache->Truncate(5);
  EXPECT_EQ(cache->size(), 5);
  EXPECT_EQ(cache->pages_in_use(), 2);
  ASSERT_TRUE(cache->Extend(11).ok());
  EXPECT_EQ(cache->pages_in_use(), 4);
  cache->Clear();
  EXPECT_EQ(cache->pages_in_use(), 0);
  EXPECT_TRUE(cache->Extend(16).ok());
}

TEST(KvCacheTest, ExtendPastCapacityChangesNothing) {
  Expected<KvCache> cache = KvCache::Create(Config(), 8, 4);
  ASSERT_TRUE(cache.has_value());
  ASSERT_TRUE(cache->Extend(6).ok());
  EXPECT_EQ(cache->Extend(3).code(), StatusCode::kOutOfRange);
  EXPECT_EQ(cache->size(), 6);
  EXPECT_TRUE(cache->Extend(2).ok());
}

TEST(KvCacheTest, RejectsEmptyShapes) {
  EXPECT_EQ(KvCache::Create(ModelConfig{}, 8).status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(KvCache::Create(Config(), 0).status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(KvCache::Create(Config(), 8, 4, DType::kBF16).status().code(),
            StatusCode::kInvalidArgument);
}

TEST(KvCacheDeathTest, TruncateBeyondSizeDies) {
  Expected<KvCache> cache = KvCache::Create(Config(), 8);
  ASSERT_TRUE(cache.has_value());
  EXPECT_DEATH(cache->Truncate(1), "truncate");
}

TEST(KvCacheTest, StoreRoundsToF16) {
  Expected<KvCache> cache = KvCache::Create(Config(), 8, 4, DType::kF16);
  ASSERT_TRUE(cache.has_value());
  EXPECT_EQ(cache->dtype(), DType::kF16);
  ASSERT_TRUE(cache->Extend(6).ok());
  std::vector<float> k(16), v(16);
  for (std::size_t i = 0; i < 16; ++i) {
    k[i] = 0.1f * static_cast<float>(i);
    v[i] = -1000.0f / static_cast<float>(i + 1);
  }
  cache->Store(2, 5, k.data(), v.data());
  for (std::size_t i = 0; i < 16; ++i) {
    EXPECT_EQ(cache->KeyF16(2, 5)[i].bits, Float16::FromFloat(k[i]).bits);
    EXPECT_EQ(cache->ValueF16(2, 5)[i].bits, Float16::FromFloat(v[i]).bits);
  }
}

TEST(KvCacheTest, StoreCopiesF32) {
  Expected<KvCache> cache = KvCache::Create(Config(), 8, 4);
  ASSERT_TRUE(cache.has_value());
  ASSERT_TRUE(cache->Extend(1).ok());
  std::vector<float> k(16, 0.1f), v(16, -3.0f);
  cache->Store(0, 0, k.data(), v.data());
  EXPECT_EQ(cache->Key(0, 0)[7], 0.1f);
  EXPECT_EQ(cache->Value(0, 0)[15], -3.0f);
}

}  // namespace
}  // namespace rml::llm
