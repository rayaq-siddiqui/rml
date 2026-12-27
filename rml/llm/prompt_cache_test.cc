#include "rml/llm/prompt_cache.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/llm/config.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

namespace fs = std::filesystem;

KvCache MakeCache(DType dtype = DType::kF32) {
  ModelConfig config;
  config.num_layers = 2;
  config.num_heads = 4;
  config.num_kv_heads = 2;
  config.head_dim = 4;
  Expected<KvCache> cache = KvCache::Create(config, 64, 8, dtype);
  EXPECT_TRUE(cache.has_value()) << cache.status().message();
  return *std::move(cache);
}

// Entries that say which layer and position they belong to.
KvCache Filled(std::int64_t tokens) {
  KvCache cache = MakeCache();
  EXPECT_TRUE(cache.Extend(tokens).ok());
  for (std::int64_t p = 0; p < tokens; ++p) {
    for (std::int64_t l = 0; l < cache.num_layers(); ++l) {
      const std::vector<float> key(8, static_cast<float>(100 * l + p));
      const std::vector<float> value(8, static_cast<float>(-100 * l - p));
      cache.Store(l, p, key.data(), value.data());
    }
  }
  return cache;
}

class PromptCacheTest : public ::testing::Test {
 protected:
  void SetUp() override { fs::remove_all(directory_); }
  PromptCache Open(std::uint64_t model = 1, std::int64_t max_bytes = 1 << 20) {
    Expected<PromptCache> cache = PromptCache::Open(directory_, model, max_bytes);
    EXPECT_TRUE(cache.has_value()) << cache.status().message();
    return *std::move(cache);
  }
  std::string directory_ = ::testing::TempDir() + "/prompt_cache_" +
                           ::testing::UnitTest::GetInstance()->current_test_info()->name();
};

std::vector<TokenId> Tokens(int n) {
  std::vector<TokenId> tokens;
  for (int i = 0; i < n; ++i) tokens.push_back(3 * i);
  return tokens;
}

TEST_F(PromptCacheTest, LoadsTheLongestSharedPrefix) {
  const PromptCache store = Open();
  ASSERT_TRUE(store.Save(Tokens(10), Filled(10)).ok());
  ASSERT_TRUE(store.Save(Tokens(29), Filled(29)).ok());
  std::vector<TokenId> prompt = Tokens(40);
  prompt[21] = 7;
  ThreadPool pool(3);
  KvCache cache = MakeCache();
  ASSERT_EQ(Open().Load(prompt, 0, cache, &pool), 21);
  ASSERT_EQ(cache.size(), 21);
  for (std::int64_t p = 0; p < 21; ++p) {
    for (std::int64_t l = 0; l < 2; ++l) {
      EXPECT_EQ(cache.Key(l, p)[3], static_cast<float>(100 * l + p));
      EXPECT_EQ(cache.Value(l, p)[7], static_cast<float>(-100 * l - p));
    }
  }
  // Nothing better than what the caller already has.
  EXPECT_EQ(store.Load(prompt, 21, cache, nullptr), 0);
  EXPECT_EQ(cache.size(), 21);
}

TEST_F(PromptCacheTest, IgnoresOtherModelsTypesAndDamage) {
  ASSERT_TRUE(Open().Save(Tokens(20), Filled(20)).ok());
  KvCache cache = MakeCache();
  EXPECT_EQ(Open(/*model=*/2).Load(Tokens(20), 0, cache, nullptr), 0);
  KvCache half = MakeCache(DType::kF16);
  EXPECT_EQ(Open().Load(Tokens(20), 0, half, nullptr), 0);
  for (const auto& entry : fs::directory_iterator(directory_)) {
    fs::resize_file(entry.path(), fs::file_size(entry.path()) - 1);
  }
  std::ofstream(directory_ + "/empty.rmlkv").flush();
  EXPECT_EQ(Open().Load(Tokens(20), 0, cache, nullptr), 0);
}

TEST_F(PromptCacheTest, FilesArePrivateAndBounded) {
  const PromptCache store = Open(1, /*max_bytes=*/30000);
  for (int n = 40; n < 48; ++n) ASSERT_TRUE(store.Save(Tokens(n), Filled(n)).ok());
  std::uintmax_t total = 0;
  int files = 0;
  for (const auto& entry : fs::directory_iterator(directory_)) {
    total += entry.file_size();
    ++files;
    EXPECT_EQ(entry.status().permissions(), fs::perms::owner_read | fs::perms::owner_write);
  }
  EXPECT_LE(total, 30000u);
  EXPECT_GT(files, 0);
}

TEST_F(PromptCacheTest, RejectsAMismatchedCache) {
  EXPECT_FALSE(Open().Save(Tokens(5), Filled(6)).ok());
}

}  // namespace
}  // namespace rml::llm
