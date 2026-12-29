#include "rml/llm/attention.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/llm/config.h"
#include "rml/llm/kv_cache.h"
#include "rml/random/philox.h"

namespace rml::llm {
namespace {

struct Case {
  std::int64_t num_heads;
  std::int64_t num_kv_heads;
  std::int64_t head_dim;
  std::optional<std::int64_t> window;
  std::int64_t start;  // Positions cached before the queries.
  std::int64_t n;      // Queries.
};

// A two-layer cache holding start + n random positions in pages of 4, so the
// keys cross page boundaries and attention tiles.
KvCache FilledCache(const Case& c, random::Generator& gen, DType dtype = DType::kF32,
                    float magnitude = 1.0f) {
  ModelConfig config;
  config.num_layers = 2;
  config.num_heads = c.num_heads;
  config.num_kv_heads = c.num_kv_heads;
  config.head_dim = c.head_dim;
  Expected<KvCache> cache = KvCache::Create(config, c.start + c.n, /*page_size=*/4, dtype);
  RML_CHECK(cache.has_value(), "cache");
  RML_CHECK(cache->Extend(c.start + c.n).ok(), "extend");
  std::vector<float> k(static_cast<std::size_t>(cache->kv_size()));
  std::vector<float> v(k.size());
  for (std::int64_t l = 0; l < 2; ++l) {
    for (std::int64_t j = 0; j < c.start + c.n; ++j) {
      for (std::size_t d = 0; d < k.size(); ++d) {
        k[d] = magnitude * gen.NextNormal();
        v[d] = gen.NextNormal();
      }
      cache->Store(l, j, k.data(), v.data());
    }
  }
  return std::move(*cache);
}

AttentionShape ShapeOf(const Case& c) {
  return {c.num_heads, c.num_kv_heads, c.head_dim, c.window,
          1.0f / std::sqrt(static_cast<float>(c.head_dim))};
}

std::vector<float> RandomQueries(const Case& c, random::Generator& gen, float magnitude = 1.0f) {
  std::vector<float> q(static_cast<std::size_t>(c.n * c.num_heads * c.head_dim));
  for (float& v : q) v = magnitude * gen.NextNormal();
  return q;
}

class AttendTest : public testing::TestWithParam<Case> {};

TEST_P(AttendTest, MatchesReference) {
  const Case& c = GetParam();
  for (DType dtype : {DType::kF32, DType::kF16, DType::kI8}) {
    SCOPED_TRACE(DTypeName(dtype));
    random::Generator gen(5);
    const KvCache cache = FilledCache(c, gen, dtype);
    const std::vector<float> q = RandomQueries(c, gen);
    const AttentionShape shape = ShapeOf(c);
    std::vector<float> expected(q.size()), serial(q.size()), threaded(q.size());
    AttendRef(shape, cache, 1, q.data(), c.n, c.start, expected.data());
    Attend(shape, cache, 1, q.data(), c.n, c.start, serial.data(), nullptr);
    ThreadPool pool(3);
    Attend(shape, cache, 1, q.data(), c.n, c.start, threaded.data(), &pool);
    for (std::size_t i = 0; i < q.size(); ++i) {
      // Outputs are convex combinations of N(0, 1) values; only the summation
      // order differs from the reference, which reads the same f16 or int8
      // entries.
      EXPECT_NEAR(serial[i], expected[i], 2e-5f) << i;
      EXPECT_EQ(threaded[i], serial[i]) << i;
    }
  }
}

TEST_P(AttendTest, StaysFiniteForLargeScores) {
  const Case& c = GetParam();
  random::Generator gen(9);
  const KvCache cache = FilledCache(c, gen, DType::kF32, 30.0f);
  const std::vector<float> q = RandomQueries(c, gen, 30.0f);
  const AttentionShape shape = ShapeOf(c);
  std::vector<float> expected(q.size()), actual(q.size());
  AttendRef(shape, cache, 0, q.data(), c.n, c.start, expected.data());
  Attend(shape, cache, 0, q.data(), c.n, c.start, actual.data(), nullptr);
  for (std::size_t i = 0; i < q.size(); ++i) {
    ASSERT_TRUE(std::isfinite(actual[i])) << i;
    // Scores reach the thousands, where f32 rounds a dot product by about 2e-4.
    EXPECT_NEAR(actual[i], expected[i], 4e-4f) << i;
  }
}

INSTANTIATE_TEST_SUITE_P(
    Shapes, AttendTest,
    testing::Values(Case{1, 1, 8, std::nullopt, 0, 1}, Case{4, 4, 16, std::nullopt, 0, 7},
                    Case{4, 2, 16, std::nullopt, 40, 1}, Case{8, 2, 64, std::nullopt, 70, 5},
                    Case{16, 1, 32, std::nullopt, 33, 3}, Case{4, 2, 8, 5, 20, 6},
                    Case{6, 3, 12, 40, 90, 2}, Case{4, 4, 128, 1, 3, 3},
                    Case{2, 1, 6, std::nullopt, 0, 37}, Case{4, 2, 16, std::nullopt, 50, 100},
                    Case{8, 2, 128, std::nullopt, 60, 13}, Case{8, 4, 144, std::nullopt, 0, 9},
                    Case{4, 2, 16, 20, 30, 150}, Case{16, 1, 32, 70, 0, 80}),
    [](const testing::TestParamInfo<Case>& p) {
      const Case& c = p.param;
      return "h" + std::to_string(c.num_heads) + "kv" + std::to_string(c.num_kv_heads) + "d" +
             std::to_string(c.head_dim) + "w" + std::to_string(c.window.value_or(0)) + "s" +
             std::to_string(c.start) + "n" + std::to_string(c.n);
    });

TEST(AttendTest, SingleKeyCopiesItsValue) {
  const Case c{2, 1, 4, std::nullopt, 0, 1};
  random::Generator gen(1);
  const KvCache cache = FilledCache(c, gen);
  const std::vector<float> q = RandomQueries(c, gen);
  std::vector<float> out(q.size());
  Attend(ShapeOf(c), cache, 0, q.data(), 1, 0, out.data(), nullptr);
  for (std::int64_t h = 0; h < 2; ++h) {
    for (std::int64_t d = 0; d < 4; ++d) {
      EXPECT_FLOAT_EQ(out[static_cast<std::size_t>(h * 4 + d)], cache.Value(0, 0)[d]);
    }
  }
}

TEST(AttendDeathTest, RejectsOversizedGroups) {
  const Case c{32, 1, 4, std::nullopt, 0, 1};
  random::Generator gen(1);
  const KvCache cache = FilledCache(c, gen);
  std::vector<float> q(32 * 4), out(32 * 4);
  EXPECT_DEATH(Attend(ShapeOf(c), cache, 0, q.data(), 1, 0, out.data(), nullptr), "group");
}

}  // namespace
}  // namespace rml::llm
