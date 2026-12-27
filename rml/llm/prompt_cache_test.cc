#include "rml/llm/prompt_cache.h"

#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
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

constexpr std::int64_t kLayers = 2;
constexpr std::uint64_t kModel = 77;

KvCache NewCache(DType dtype = DType::kF16) {
  ModelConfig config;
  config.num_layers = kLayers;
  config.num_kv_heads = 2;
  config.head_dim = 16;
  Expected<KvCache> cache = KvCache::Create(config, 128, 16, dtype);
  EXPECT_TRUE(cache.has_value());
  return *std::move(cache);
}

// Appends entries that depend on position and token, as a model's would.
void Fill(KvCache& cache, const std::vector<TokenId>& tokens) {
  const std::int64_t start = cache.size();
  const auto end = static_cast<std::int64_t>(tokens.size());
  ASSERT_TRUE(cache.Extend(end - start).ok());
  std::vector<float> key(static_cast<std::size_t>(cache.kv_size()));
  for (std::int64_t p = start; p < end; ++p) {
    for (std::int64_t l = 0; l < kLayers; ++l) {
      std::fill(key.begin(), key.end(),
                static_cast<float>(100 * l + p) + 0.5f * static_cast<float>(tokens[p]));
      const std::vector<float> value(key.size(), -key[0]);
      cache.Store(l, p, key.data(), value.data());
    }
  }
}

void ExpectHolds(const KvCache& cache, const std::vector<TokenId>& tokens, std::int64_t size) {
  ASSERT_EQ(cache.size(), size);
  KvCache expected = NewCache();
  Fill(expected, tokens);
  for (std::int64_t l = 0; l < kLayers; ++l) {
    for (std::int64_t p = 0; p < size; ++p) {
      EXPECT_EQ(cache.KeyF16(l, p)[3].bits, expected.KeyF16(l, p)[3].bits) << l << ", " << p;
      EXPECT_EQ(cache.ValueF16(l, p)[5].bits, expected.ValueF16(l, p)[5].bits) << l << ", " << p;
    }
  }
}

std::vector<TokenId> Range(TokenId first, std::size_t count) {
  std::vector<TokenId> tokens(count);
  std::iota(tokens.begin(), tokens.end(), first);
  return tokens;
}

class PromptCacheTest : public testing::Test {
 protected:
  void SetUp() override {
    std::string pattern = testing::TempDir() + "/prompt_cache_XXXXXX";
    ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
    directory_ = pattern;
  }
  void TearDown() override { fs::remove_all(directory_); }

  PromptCache Open(std::uint64_t model = kModel, std::int64_t max_bytes = 1 << 30) {
    Expected<PromptCache> cache = PromptCache::Open({directory_, max_bytes}, model);
    EXPECT_TRUE(cache.has_value()) << cache.status().ToString();
    return *std::move(cache);
  }
  void Save(const std::vector<TokenId>& tokens, std::uint64_t model = kModel) {
    KvCache cache = NewCache();
    Fill(cache, tokens);
    const Status s = Open(model).Save(tokens, cache, &pool_);
    EXPECT_TRUE(s.ok()) << s.ToString();
  }
  std::vector<fs::path> Files() const {
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(directory_)) files.push_back(entry.path());
    return files;
  }

  std::string directory_;
  ThreadPool pool_{3};
};

TEST_F(PromptCacheTest, RestoresWhatItSaved) {
  const std::vector<TokenId> tokens = Range(5, 40);
  Save(tokens);
  EXPECT_EQ(Files().size(), 3u);  // 16 + 16 + 8 tokens.
  KvCache cache = NewCache();
  EXPECT_EQ(Open().Restore(tokens, cache, &pool_), 40);
  ExpectHolds(cache, tokens, 40);
}

TEST_F(PromptCacheTest, SharesABeginningToTheToken) {
  const std::vector<TokenId> first = Range(5, 40);
  Save(first);
  for (const std::size_t shared : {0u, 1u, 15u, 16u, 21u, 39u}) {
    std::vector<TokenId> second(first.begin(), first.begin() + static_cast<std::ptrdiff_t>(shared));
    second.resize(60, 999);
    KvCache cache = NewCache();
    EXPECT_EQ(Open().Restore(second, cache, nullptr), static_cast<std::int64_t>(shared));
    ExpectHolds(cache, second, static_cast<std::int64_t>(shared));
  }
}

TEST_F(PromptCacheTest, ExtendsWhatTheCacheHolds) {
  const std::vector<TokenId> tokens = Range(5, 40);
  Save(tokens);
  KvCache cache = NewCache();
  Fill(cache, Range(5, 20));
  EXPECT_EQ(Open().Restore(tokens, cache, &pool_), 40);
  ExpectHolds(cache, tokens, 40);
  // A longer cache stays as it is.
  EXPECT_EQ(Open().Restore(tokens, cache, &pool_), 40);
}

TEST_F(PromptCacheTest, StoresSharedBlocksOnceAndReplacesOutgrownOnes) {
  Save(Range(5, 40));
  Save(Range(5, 40));
  EXPECT_EQ(Files().size(), 3u);
  Save(Range(5, 44));  // The last block grew.
  EXPECT_EQ(Files().size(), 3u);
  Save(Range(5, 36));  // Already contained.
  EXPECT_EQ(Files().size(), 3u);
  std::vector<TokenId> branch = Range(5, 32);
  branch.resize(40, 999);
  Save(branch);
  EXPECT_EQ(Files().size(), 4u);
}

TEST_F(PromptCacheTest, NeverCrossesModelsOrLayouts) {
  const std::vector<TokenId> tokens = Range(5, 40);
  Save(tokens);
  KvCache cache = NewCache();
  EXPECT_EQ(Open(kModel + 1).Restore(tokens, cache, &pool_), 0);
  KvCache wide = NewCache(DType::kF32);
  EXPECT_EQ(Open().Restore(tokens, wide, &pool_), 0);
}

TEST_F(PromptCacheTest, DamagedFilesAreMissesAndAreDeleted) {
  const std::vector<TokenId> tokens = Range(5, 40);
  for (const int damage : {0, 1, 2, 3}) {
    Save(tokens);
    ASSERT_EQ(Files().size(), 3u);
    for (const fs::path& file : Files()) {
      const auto size = fs::file_size(file);
      if (damage == 0) fs::resize_file(file, size - 1);
      if (damage == 1) fs::resize_file(file, 0);
      if (damage >= 2) {  // A byte of the header, or of the data.
        std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
        const auto at = static_cast<std::streamoff>(damage == 2 ? 50 : size - 10);
        f.seekg(at);
        const char old = static_cast<char>(f.get());
        f.seekp(at);
        f.put(static_cast<char>(old ^ 4));
      }
    }
    KvCache cache = NewCache();
    EXPECT_EQ(Open().Restore(tokens, cache, &pool_), 0) << damage;
    fs::remove_all(directory_);
    fs::create_directory(directory_);
    fs::permissions(directory_, fs::perms::owner_all);
  }
}

TEST_F(PromptCacheTest, KeepsTheTokensBeforeADamagedBlock) {
  const std::vector<TokenId> tokens = Range(5, 48);
  Save(Range(5, 32));
  const std::vector<fs::path> before = Files();
  Save(tokens);
  for (const fs::path& file : Files()) {
    if (std::find(before.begin(), before.end(), file) == before.end()) {
      fs::resize_file(file, fs::file_size(file) / 2);
    }
  }
  KvCache cache = NewCache();
  EXPECT_EQ(Open().Restore(tokens, cache, &pool_), 32);
  ExpectHolds(cache, tokens, 32);
  EXPECT_EQ(Files().size(), 2u);
}

TEST_F(PromptCacheTest, FilesArePrivate) {
  Save(Range(5, 20));
  for (const fs::path& file : Files()) {
    EXPECT_EQ(fs::status(file).permissions(), fs::perms::owner_read | fs::perms::owner_write);
  }
  Expected<PromptCache> made = PromptCache::Open({directory_ + "/new", 1 << 20}, kModel);
  ASSERT_TRUE(made.has_value());
  EXPECT_EQ(fs::status(directory_ + "/new").permissions(), fs::perms::owner_all);
}

TEST_F(PromptCacheTest, RefusesADirectoryOthersCanWriteTo) {
  fs::permissions(directory_, fs::perms::all);
  Expected<PromptCache> cache = PromptCache::Open({directory_, 1 << 20}, kModel);
  ASSERT_FALSE(cache.has_value());
  EXPECT_EQ(cache.status().code(), StatusCode::kInvalidArgument);
}

TEST_F(PromptCacheTest, EvictsTheOldestFirstAndACurrentPrefixLast) {
  Save(Range(1000, 48));
  std::uintmax_t file_bytes = 0;
  for (const fs::path& file : Files()) {
    file_bytes = fs::file_size(file);
    fs::last_write_time(file, fs::file_time_type::clock::now() - std::chrono::hours(1));
  }
  const auto limit = static_cast<std::int64_t>(4 * file_bytes);
  const std::vector<TokenId> tokens = Range(5, 48);
  KvCache cache = NewCache();
  Fill(cache, tokens);
  ASSERT_TRUE(Open(kModel, limit).Save(tokens, cache, &pool_).ok());
  EXPECT_EQ(Files().size(), 4u);
  KvCache restored = NewCache();
  EXPECT_EQ(Open().Restore(tokens, restored, &pool_), 48);

  // Too small for one conversation: its beginning stays.
  ASSERT_TRUE(
      Open(kModel, static_cast<std::int64_t>(2 * file_bytes)).Save(tokens, cache, &pool_).ok());
  KvCache partial = NewCache();
  EXPECT_EQ(Open().Restore(tokens, partial, &pool_), 32);
}

}  // namespace
}  // namespace rml::llm
