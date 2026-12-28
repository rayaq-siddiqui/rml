#include "rml/llm/prefix_store.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/llm/config.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

namespace fs = std::filesystem;

constexpr std::uint64_t kModel = 42;

KvCache MakeCache(DType dtype = DType::kF16) {
  ModelConfig config;
  config.num_layers = 3;
  config.num_heads = 4;
  config.num_kv_heads = 2;
  config.head_dim = 8;
  Expected<KvCache> cache = KvCache::Create(config, 256, 16, dtype);
  RML_CHECK(cache.has_value());
  return *std::move(cache);
}

std::vector<TokenId> Tokens(std::int64_t n, TokenId first = 0) {
  std::vector<TokenId> tokens;
  for (std::int64_t i = 0; i < n; ++i) tokens.push_back(first + static_cast<TokenId>(i));
  return tokens;
}

// Rows that depend on the token, the layer and the kind, as a model's do.
void Fill(KvCache& cache, std::span<const TokenId> tokens) {
  RML_CHECK(cache.Extend(static_cast<std::int64_t>(tokens.size())).ok());
  std::vector<float> key(static_cast<std::size_t>(cache.kv_size()));
  std::vector<float> value(key.size());
  for (std::int64_t layer = 0; layer < cache.num_layers(); ++layer) {
    for (std::size_t t = 0; t < tokens.size(); ++t) {
      for (std::size_t i = 0; i < key.size(); ++i) {
        key[i] = static_cast<float>(tokens[t] + 100 * layer) + 0.5f * static_cast<float>(i);
        value[i] = -key[i];
      }
      cache.Store(layer, static_cast<std::int64_t>(t), key.data(), value.data());
    }
  }
}

// Whether `cache` holds what Fill gives for `tokens`.
void ExpectHolds(KvCache& cache, std::span<const TokenId> tokens) {
  ASSERT_EQ(cache.size(), static_cast<std::int64_t>(tokens.size()));
  KvCache expected = MakeCache(cache.dtype());
  Fill(expected, tokens);
  for (std::int64_t run = 0; run < 2 * cache.num_layers(); ++run) {
    for (std::int64_t t = 0; t < cache.size(); ++t) {
      const std::int64_t page = t - t % cache.page_size();
      const auto row = [&](KvCache& c) {
        const std::span<std::byte> rows =
            c.PageRows(run / 2, page, static_cast<int>(run % 2))
                .subspan(static_cast<std::size_t>((t - page) * c.row_bytes()),
                         static_cast<std::size_t>(c.row_bytes()));
        return std::vector<std::byte>(rows.begin(), rows.end());
      };
      ASSERT_EQ(row(cache), row(expected)) << "run " << run << " token " << t;
    }
  }
}

class PrefixStoreTest : public testing::Test {
 protected:
  PrefixStoreTest()
      : directory_(testing::TempDir() + "/store_" +
                   testing::UnitTest::GetInstance()->current_test_info()->name()) {
    fs::remove_all(directory_);
  }

  PrefixStore Open(std::uint64_t model = kModel,
                   std::uint64_t max_bytes = PrefixStore::kDefaultMaxBytes) {
    Expected<PrefixStore> store = PrefixStore::Open(directory_, model, max_bytes);
    RML_CHECK(store.has_value());
    return *std::move(store);
  }

  void Save(const PrefixStore& store, const std::vector<TokenId>& tokens,
            DType dtype = DType::kF16) {
    KvCache cache = MakeCache(dtype);
    Fill(cache, tokens);
    const Status saved = store.Save(tokens, cache);
    EXPECT_TRUE(saved.ok()) << saved.ToString();
  }

  std::int64_t LoadedTokens(const PrefixStore& store, const std::vector<TokenId>& tokens,
                            DType dtype = DType::kF16) {
    KvCache cache = MakeCache(dtype);
    return store.Load(tokens, cache).value_or(-1);
  }

  std::vector<fs::path> Files() const {
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(directory_)) files.push_back(entry.path());
    return files;
  }

  std::string directory_;
};

TEST_F(PrefixStoreTest, RoundTripsEveryCacheType) {
  const PrefixStore store = Open();
  ThreadPool pool(3);
  for (DType dtype : {DType::kF32, DType::kF16, DType::kI8}) {
    const std::vector<TokenId> tokens = Tokens(100);
    Save(store, tokens, dtype);
    for (ThreadPool* p : {static_cast<ThreadPool*>(nullptr), &pool}) {
      KvCache cache = MakeCache(dtype);
      EXPECT_EQ(store.Load(tokens, cache, p).value_or(-1), 100);
      ExpectHolds(cache, tokens);
    }
  }
}

TEST_F(PrefixStoreTest, ServesTheSharedStartOfAnotherPrompt) {
  const PrefixStore store = Open();
  Save(store, Tokens(100));
  std::vector<TokenId> prompt = Tokens(120);
  prompt[70] = 999;
  KvCache cache = MakeCache();
  EXPECT_EQ(store.Load(prompt, cache).value_or(-1), 70);
  ExpectHolds(cache, Tokens(70));
}

TEST_F(PrefixStoreTest, LeavesACacheThatHoldsMore) {
  const PrefixStore store = Open();
  Save(store, Tokens(80));
  KvCache cache = MakeCache();
  Fill(cache, Tokens(90));
  EXPECT_EQ(store.Load(Tokens(100), cache).value_or(-1), 90);
  ExpectHolds(cache, Tokens(90));
}

TEST_F(PrefixStoreTest, IgnoresOtherModelsAndCacheTypes) {
  Save(Open(), Tokens(100));
  EXPECT_EQ(LoadedTokens(Open(kModel + 1), Tokens(100)), 0);
  EXPECT_EQ(LoadedTokens(Open(), Tokens(100), DType::kF32), 0);
  EXPECT_EQ(LoadedTokens(Open(), Tokens(100)), 100);
}

TEST_F(PrefixStoreTest, IgnoresDamagedFiles) {
  const PrefixStore store = Open();
  Save(store, Tokens(100));
  ASSERT_EQ(Files().size(), 1u);
  const fs::path file = Files()[0];
  fs::resize_file(file, fs::file_size(file) - 1);
  EXPECT_EQ(LoadedTokens(store, Tokens(100)), 0);
  std::ofstream(file, std::ios::trunc) << "short";
  EXPECT_EQ(LoadedTokens(store, Tokens(100)), 0);
}

TEST_F(PrefixStoreTest, SkipsShortAndCoveredContexts) {
  const PrefixStore store = Open();
  Save(store, Tokens(20));
  EXPECT_TRUE(Files().empty());
  Save(store, Tokens(100));
  Save(store, Tokens(110));
  Save(store, Tokens(90));
  EXPECT_EQ(Files().size(), 1u);
  EXPECT_EQ(LoadedTokens(store, Tokens(110)), 100);
}

TEST_F(PrefixStoreTest, AnExtensionReplacesWhatItExtends) {
  const PrefixStore store = Open();
  Save(store, Tokens(100));
  Save(store, Tokens(200));
  EXPECT_EQ(Files().size(), 1u);
  EXPECT_EQ(LoadedTokens(store, Tokens(200)), 200);
}

TEST_F(PrefixStoreTest, DropsTheLeastRecentlyUsedOverItsLimit) {
  const PrefixStore unlimited = Open();
  Save(unlimited, Tokens(100, 0));
  const fs::path oldest = Files()[0];
  const std::uint64_t bytes = fs::file_size(oldest);
  Save(unlimited, Tokens(100, 1000));
  fs::last_write_time(oldest, fs::file_time_type::clock::now() - std::chrono::hours(1));

  const PrefixStore limited = Open(kModel, 2 * bytes);
  Save(limited, Tokens(100, 2000));
  EXPECT_EQ(LoadedTokens(limited, Tokens(100, 0)), 0);
  EXPECT_EQ(LoadedTokens(limited, Tokens(100, 1000)), 100);
  EXPECT_EQ(LoadedTokens(limited, Tokens(100, 2000)), 100);
}

TEST_F(PrefixStoreTest, FilesAreForTheirOwnerOnly) {
  Save(Open(), Tokens(100));
  const fs::perms others = fs::perms::group_all | fs::perms::others_all;
  EXPECT_EQ(fs::status(directory_).permissions() & others, fs::perms::none);
  EXPECT_EQ(fs::status(Files()[0]).permissions() & others, fs::perms::none);
}

TEST_F(PrefixStoreTest, RejectsAPathThatIsNoDirectory) {
  std::ofstream(directory_) << "a file";
  EXPECT_FALSE(PrefixStore::Open(directory_, kModel).has_value());
}

}  // namespace
}  // namespace rml::llm
