// Decoding one token at a time after a prefill must not touch the heap: every
// buffer is sized up front. This counts every operator new in the process.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/llm/decoder.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"

// ASan installs its own operator new; replacing it here would mismatch with
// allocations made inside the sanitizer runtime, so count only in plain builds.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define RML_COUNT_ALLOCATIONS 0
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define RML_COUNT_ALLOCATIONS 0
#endif
#endif
#ifndef RML_COUNT_ALLOCATIONS
#define RML_COUNT_ALLOCATIONS 1
#endif

std::atomic<std::int64_t> g_heap_allocations{0};

#if RML_COUNT_ALLOCATIONS
// GCC flags free() on memory from operator new once inlined, not knowing that
// operator new is the malloc wrapper just above.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void* operator new(std::size_t size) {
  g_heap_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(size == 0 ? 1 : size)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#endif

namespace rml::llm {
namespace {

constexpr char kDir[] = "rml/llm/testdata/models/";

struct Case {
  const char* file;
  int threads;  // 0 runs on the calling thread.
  DType kv_dtype = DType::kF16;
};

class DecodeAllocationTest : public testing::TestWithParam<Case> {};

TEST_P(DecodeAllocationTest, DecodingAllocatesNothing) {
  if (!RML_COUNT_ALLOCATIONS) GTEST_SKIP() << "operator new is the sanitizer's";
  Expected<DecoderLM> model = DecoderLM::Load(std::string(kDir) + GetParam().file);
  ASSERT_TRUE(model.has_value()) << model.status().message();
  ThreadPool pool(GetParam().threads == 0 ? 1 : GetParam().threads);
  model->set_thread_pool(GetParam().threads == 0 ? nullptr : &pool);
  Expected<KvCache> cache = model->NewCache(64, GetParam().kv_dtype);
  ASSERT_TRUE(cache.has_value());
  std::vector<float> logits(static_cast<std::size_t>(model->config().vocab_size));

  const std::vector<TokenId> prompt = {1, 5, 9, 2, 7};
  ASSERT_TRUE(model->Forward(prompt, *cache, logits).ok());
  TokenId token = 3;
  ASSERT_TRUE(model->Forward({&token, 1}, *cache, logits).ok());

  const std::int64_t before = g_heap_allocations.load();
  ASSERT_GT(before, 0) << "the counter is not seeing allocations";
  for (int step = 0; step < 16; ++step) {
    token = static_cast<TokenId>(step % 11);
    const Status status = model->Forward({&token, 1}, *cache, logits);
    ASSERT_TRUE(status.ok()) << status.message();
  }
  EXPECT_EQ(g_heap_allocations.load() - before, 0);
}

INSTANTIATE_TEST_SUITE_P(Models, DecodeAllocationTest,
                         testing::Values(Case{"llama.gguf", 0}, Case{"llama.gguf", 4},
                                         Case{"llama.q8_0.gguf", 4}, Case{"qwen3.gguf", 4},
                                         Case{"mixtral.gguf", 4}, Case{"qwen3_moe.gguf", 4},
                                         Case{"olmoe.gguf", 4}, Case{"llama.gguf", 4, DType::kI8}),
                         [](const testing::TestParamInfo<Case>& param_info) {
                           std::string name = param_info.param.file;
                           for (char& c : name) {
                             if (c == '.') c = '_';
                           }
                           return name + "_" + std::to_string(param_info.param.threads) + "_" +
                                  std::string(DTypeName(param_info.param.kv_dtype));
                         });

}  // namespace
}  // namespace rml::llm
