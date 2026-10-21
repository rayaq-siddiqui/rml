#include "rml/core/buffer_pool.h"

#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml {
namespace {

TEST(BufferPoolTest, ReusesABlockOfTheSameSize) {
  BufferPool pool;
  void* a = pool.Acquire(1024);
  ASSERT_NE(a, nullptr);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(a) % 64, 0u);
  pool.Release(a, 1024);
  EXPECT_EQ(pool.cached_bytes(), 1024u);
  EXPECT_EQ(pool.Acquire(1024), a);
  EXPECT_EQ(pool.cached_bytes(), 0u);
  void* b = pool.Acquire(2048);  // Another size never gets that block.
  EXPECT_NE(b, a);
  pool.Release(a, 1024);
  pool.Release(b, 2048);
  EXPECT_EQ(pool.cached_blocks(), 2u);
}

TEST(BufferPoolTest, TensorsAllocateFromTheScopedPool) {
  auto pool = std::make_shared<BufferPool>();
  const std::byte* first = nullptr;
  {
    ScopedBufferPool scope(pool);
    EXPECT_EQ(CurrentBufferPool(), pool.get());
    Tensor t = Tensor::Zeros(Shape{64, 64});
    first = t.storage()->data();
  }
  EXPECT_EQ(CurrentBufferPool(), nullptr);
  EXPECT_EQ(pool->cached_blocks(), 1u);
  {
    ScopedBufferPool scope(pool);
    Tensor t = Tensor::Empty(Shape{64, 64});
    EXPECT_EQ(t.storage()->data(), first);  // The same warm block.
  }
  Tensor outside = Tensor::Empty(Shape{64, 64});  // No pool: a fresh allocation.
  EXPECT_NE(outside.storage()->data(), first);
}

TEST(BufferPoolTest, ATensorOutlivingTheScopeReturnsItsBufferLater) {
  auto pool = std::make_shared<BufferPool>();
  Tensor kept;
  {
    ScopedBufferPool scope(pool);
    kept = Tensor::Full(Shape{10}, 3.0f);
  }
  EXPECT_EQ(pool->cached_blocks(), 0u);
  EXPECT_FLOAT_EQ(kept.At<float>({9}), 3.0f);
  kept = Tensor();
  EXPECT_EQ(pool->cached_blocks(), 1u);
}

TEST(BufferPoolTest, AlsoOutlivesThePoolHandle) {
  Tensor kept;
  {
    auto pool = std::make_shared<BufferPool>();
    ScopedBufferPool scope(pool);
    kept = Tensor::Full(Shape{4}, 1.0f);
  }
  EXPECT_FLOAT_EQ(kept.At<float>({0}), 1.0f);  // The block keeps its pool alive.
}

TEST(BufferPoolTest, ScopesNest) {
  auto outer = std::make_shared<BufferPool>();
  auto inner = std::make_shared<BufferPool>();
  ScopedBufferPool a(outer);
  {
    ScopedBufferPool b(inner);
    EXPECT_EQ(CurrentBufferPool(), inner.get());
  }
  EXPECT_EQ(CurrentBufferPool(), outer.get());
}

TEST(BufferPoolTest, ReleaseFromOtherThreads) {
  auto pool = std::make_shared<BufferPool>();
  std::vector<Tensor> tensors;
  {
    ScopedBufferPool scope(pool);
    for (int i = 0; i < 64; ++i) tensors.push_back(Tensor::Empty(Shape{128}));
  }
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&tensors, t] {
      for (int i = t; i < 64; i += 4) tensors[static_cast<std::size_t>(i)] = Tensor();
    });
  }
  for (std::thread& th : threads) th.join();
  EXPECT_EQ(pool->cached_blocks(), 64u);
}

}  // namespace
}  // namespace rml
