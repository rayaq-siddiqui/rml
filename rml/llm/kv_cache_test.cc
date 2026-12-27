#include "rml/llm/kv_cache.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <set>
#include <utility>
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

TEST(KvCacheTest, PagesHoldTheirPositionsWhole) {
  Expected<KvCache> from = KvCache::Create(Config(), 8, 4);
  Expected<KvCache> to = KvCache::Create(Config(), 8, 4);
  ASSERT_TRUE(from.has_value() && to.has_value());
  ASSERT_TRUE(from->Extend(8).ok() && to->Extend(8).ok());
  for (std::int64_t layer = 0; layer < 3; ++layer) {
    for (std::int64_t pos = 0; pos < 8; ++pos) {
      std::fill_n(from->Key(layer, pos), 16, static_cast<float>(100 * layer + pos));
      std::fill_n(from->Value(layer, pos), 16, static_cast<float>(-100 * layer - pos));
    }
  }
  ASSERT_EQ(from->Page(1).size(), from->page_bytes());
  std::copy(from->Page(1).begin(), from->Page(1).end(), to->MutablePage(1).begin());
  for (std::int64_t layer = 0; layer < 3; ++layer) {
    for (std::int64_t pos = 0; pos < 8; ++pos) {
      const bool copied = pos >= 4;
      EXPECT_EQ(to->Key(layer, pos)[9], copied ? static_cast<float>(100 * layer + pos) : 0.0f);
      EXPECT_EQ(to->Value(layer, pos)[15], copied ? static_cast<float>(-100 * layer - pos) : 0.0f);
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

TEST(KvCacheTest, QuantGroupIsTheLargestPowerOfTwoDividingHeadDim) {
  for (auto [head_dim, group] : {std::pair<std::int64_t, std::int64_t>{8, 8},
                                 {12, 4},
                                 {6, 2},
                                 {64, 32},
                                 {128, 32},
                                 {80, 16},
                                 {7, 1}}) {
    ModelConfig config = Config();
    config.head_dim = head_dim;
    Expected<KvCache> cache = KvCache::Create(config, 4, 4, DType::kI8);
    ASSERT_TRUE(cache.has_value());
    EXPECT_EQ(cache->quant_group(), group) << head_dim;
  }
  Expected<KvCache> f16 = KvCache::Create(Config(), 4, 4, DType::kF16);
  ASSERT_TRUE(f16.has_value());
  EXPECT_EQ(f16->quant_group(), 1);
}

// Each entry is within half a quantization step of its group's scale, the
// group's largest magnitude maps to +-127, and slots stay disjoint.
TEST(KvCacheTest, StoreQuantizesToInt8PerGroup) {
  ModelConfig config = Config();
  config.head_dim = 12;  // Groups of 4; kv_size 24 is not a multiple of 32.
  Expected<KvCache> cache = KvCache::Create(config, 8, 4, DType::kI8);
  ASSERT_TRUE(cache.has_value());
  ASSERT_TRUE(cache->Extend(8).ok());
  const std::int64_t kv = cache->kv_size();
  auto fill = [&](std::int64_t layer, std::int64_t pos, std::vector<float>& k,
                  std::vector<float>& v) {
    for (std::int64_t i = 0; i < kv; ++i) {
      const auto f = static_cast<float>(i + 1 + 100 * layer + 7 * pos);
      k[static_cast<std::size_t>(i)] = std::sin(f) * f;
      v[static_cast<std::size_t>(i)] = i % 4 == 0 ? 0.0f : std::cos(f);
    }
  };
  std::vector<float> k(static_cast<std::size_t>(kv)), v(k.size());
  for (std::int64_t l = 0; l < 3; ++l) {
    for (std::int64_t p = 0; p < 8; ++p) {
      fill(l, p, k, v);
      cache->Store(l, p, k.data(), v.data());
    }
  }
  for (std::int64_t l = 0; l < 3; ++l) {
    for (std::int64_t p = 0; p < 8; ++p) {
      fill(l, p, k, v);
      for (auto [row, x] :
           {std::pair{cache->KeyI8(l, p), &k}, std::pair{cache->ValueI8(l, p), &v}}) {
        for (std::int64_t g = 0; g < kv / 4; ++g) {
          const float scale = row.scales[g];
          int peak = 0;
          for (std::int64_t i = g * 4; i < g * 4 + 4; ++i) {
            const float actual = (*x)[static_cast<std::size_t>(i)];
            EXPECT_NEAR(row.values[i] * scale, actual, 0.5f * scale + 1e-6f) << l << " " << p;
            peak = std::max(peak, std::abs(int{row.values[i]}));
          }
          EXPECT_EQ(peak, 127);
        }
      }
    }
  }
}

TEST(KvCacheTest, Int8StoresAZeroRowAsZeros) {
  Expected<KvCache> cache = KvCache::Create(Config(), 4, 4, DType::kI8);
  ASSERT_TRUE(cache.has_value());
  ASSERT_TRUE(cache->Extend(1).ok());
  std::vector<float> zeros(16, 0.0f);
  cache->Store(1, 0, zeros.data(), zeros.data());
  for (std::int64_t i = 0; i < 16; ++i) EXPECT_EQ(cache->ValueI8(1, 0).values[i], 0);
  EXPECT_EQ(cache->ValueI8(1, 0).scales[0], 0.0f);
}

}  // namespace
}  // namespace rml::llm
