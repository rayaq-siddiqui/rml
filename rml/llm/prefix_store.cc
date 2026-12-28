#include "rml/llm/prefix_store.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

namespace fs = std::filesystem;

constexpr char kExtension[] = ".rmlkv";

// Shorter runs than this are quicker to compute than worth a file.
constexpr std::int64_t kMinTokens = 64;

// The file: this header, the token ids, then for each layer the keys and the
// values of every token in order, in the cache's own row format.
struct Header {
  char magic[8] = {'R', 'M', 'L', 'K', 'V', '0', '0', '1'};
  std::uint64_t model = 0;
  std::int64_t num_layers = 0;
  std::int64_t kv_size = 0;
  std::int64_t row_bytes = 0;
  std::int64_t dtype = 0;
  std::int64_t num_tokens = 0;
};

class File {
 public:
  File(const std::string& path, int flags) : fd_(::open(path.c_str(), flags | O_CLOEXEC, 0600)) {}
  ~File() {
    if (fd_ >= 0) ::close(fd_);
  }
  File(const File&) = delete;
  File& operator=(const File&) = delete;

  bool ok() const { return fd_ >= 0; }

  bool ReadAt(void* to, std::size_t bytes, std::int64_t offset) const {
    auto* p = static_cast<char*>(to);
    while (bytes > 0) {
      const ssize_t got = ::pread(fd_, p, bytes, offset);
      if (got < 0 && errno == EINTR) continue;
      if (got <= 0) return false;
      p += got;
      offset += got;
      bytes -= static_cast<std::size_t>(got);
    }
    return true;
  }

  bool Write(const void* from, std::size_t bytes) const {
    const auto* p = static_cast<const char*>(from);
    while (bytes > 0) {
      const ssize_t put = ::write(fd_, p, bytes);
      if (put < 0 && errno == EINTR) continue;
      if (put <= 0) return false;
      p += put;
      bytes -= static_cast<std::size_t>(put);
    }
    return true;
  }

 private:
  int fd_;
};

Header HeaderFor(std::uint64_t model, const KvCache& cache, std::int64_t num_tokens) {
  Header header;
  header.model = model;
  header.num_layers = cache.num_layers();
  header.kv_size = cache.kv_size();
  header.row_bytes = cache.row_bytes();
  header.dtype = static_cast<std::int64_t>(cache.dtype());
  header.num_tokens = num_tokens;
  return header;
}

std::int64_t DataStart(std::int64_t num_tokens) {
  return static_cast<std::int64_t>(sizeof(Header)) +
         num_tokens * static_cast<std::int64_t>(sizeof(TokenId));
}

// The tokens of an entry made by this model and kind of cache, or nullopt for
// any other file, a damaged one included.
std::optional<std::vector<TokenId>> ReadTokens(const File& file, const std::string& path,
                                               std::uint64_t model, const KvCache& cache) {
  Header header;
  if (!file.ok() || !file.ReadAt(&header, sizeof(header), 0)) return std::nullopt;
  const Header expected = HeaderFor(model, cache, header.num_tokens);
  if (std::memcmp(&header, &expected, sizeof(header)) != 0) return std::nullopt;
  std::error_code error;
  const auto bytes = static_cast<std::int64_t>(fs::file_size(path, error));
  // Bounding the count first keeps a damaged one from overflowing the size.
  if (error || header.num_tokens <= 0 || header.num_tokens > bytes ||
      bytes != DataStart(header.num_tokens) +
                   header.num_tokens * header.num_layers * 2 * header.row_bytes) {
    return std::nullopt;
  }
  std::vector<TokenId> tokens(static_cast<std::size_t>(header.num_tokens));
  if (!file.ReadAt(tokens.data(), tokens.size() * sizeof(TokenId), sizeof(Header))) {
    return std::nullopt;
  }
  return tokens;
}

std::int64_t SharedLength(std::span<const TokenId> a, std::span<const TokenId> b) {
  return std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin();
}

std::string EntryName(std::uint64_t model, std::span<const TokenId> tokens) {
  std::uint64_t hash = 0xcbf29ce484222325ULL ^ model;  // FNV-1a over the ids.
  for (const TokenId token : tokens) {
    hash = (hash ^ static_cast<std::uint32_t>(token)) * 0x100000001b3ULL;
  }
  char name[17];
  std::snprintf(name, sizeof(name), "%016llx", static_cast<unsigned long long>(hash));
  return name;
}

std::vector<std::string> Entries(const std::string& directory) {
  std::vector<std::string> paths;
  std::error_code error;
  for (fs::directory_iterator it(directory, error), end; !error && it != end; it.increment(error)) {
    if (it->path().extension() == kExtension) paths.push_back(it->path().string());
  }
  std::sort(paths.begin(), paths.end());
  return paths;
}

void MarkUsed(const std::string& path) {
  std::error_code ignored;
  fs::last_write_time(path, fs::file_time_type::clock::now(), ignored);
}

// Removes the least recently used entries until the rest fit in `max_bytes`,
// always keeping `newest`.
void Evict(const std::string& directory, const std::string& newest, std::uint64_t max_bytes) {
  struct Entry {
    fs::file_time_type used;
    std::uint64_t bytes;
    std::string path;
  };
  std::vector<Entry> entries;
  std::uint64_t total = 0;
  for (const std::string& path : Entries(directory)) {
    std::error_code error;
    const std::uint64_t bytes = fs::file_size(path, error);
    if (error) continue;
    const fs::file_time_type used = fs::last_write_time(path, error);
    if (error) continue;
    total += bytes;
    if (path != newest) entries.push_back({used, bytes, path});
  }
  std::sort(entries.begin(), entries.end(),
            [](const Entry& a, const Entry& b) { return a.used < b.used; });
  for (const Entry& entry : entries) {
    if (total <= max_bytes) break;
    std::error_code ignored;
    fs::remove(entry.path, ignored);
    total -= entry.bytes;
  }
}

}  // namespace

Expected<PrefixStore> PrefixStore::Open(const std::string& directory, std::uint64_t model,
                                        std::uint64_t max_bytes) {
  std::error_code error;
  if (fs::create_directories(directory, error)) {
    fs::permissions(directory, fs::perms::owner_all, error);
  }
  if (error || !fs::is_directory(directory)) {
    return IoError("cannot use " + directory + " as a cache directory");
  }
  return PrefixStore(directory, model, max_bytes);
}

Expected<std::int64_t> PrefixStore::Load(std::span<const TokenId> tokens, KvCache& cache,
                                         ThreadPool* pool) const {
  std::int64_t best = cache.size();
  std::int64_t best_tokens = 0;
  std::string best_path;
  for (const std::string& path : Entries(directory_)) {
    const File file(path, O_RDONLY);
    const std::optional<std::vector<TokenId>> entry = ReadTokens(file, path, model_, cache);
    if (!entry) continue;
    const std::int64_t shared = std::min(SharedLength(tokens, *entry), cache.capacity());
    if (shared > best) {
      best = shared;
      best_tokens = static_cast<std::int64_t>(entry->size());
      best_path = path;
    }
  }
  if (best_path.empty()) return cache.size();

  const File file(best_path, O_RDONLY);
  if (!file.ok()) return cache.size();
  cache.Clear();
  RML_RETURN_IF_ERROR(cache.Extend(best));
  std::atomic<bool> failed{false};
  const std::int64_t row_bytes = cache.row_bytes();
  const auto read = [&](std::int64_t lo, std::int64_t hi) {
    for (std::int64_t run = lo; run < hi; ++run) {
      const std::int64_t start = DataStart(best_tokens) + run * best_tokens * row_bytes;
      for (std::int64_t t = 0; t < best; t += cache.page_size()) {
        const std::span<std::byte> page = cache.PageRows(run / 2, t, static_cast<int>(run % 2));
        const auto rows = std::min(cache.page_size(), best - t);
        if (!file.ReadAt(page.data(), static_cast<std::size_t>(rows * row_bytes),
                         start + t * row_bytes)) {
          failed = true;
        }
      }
    }
  };
  if (pool != nullptr) {
    pool->ParallelFor(0, 2 * cache.num_layers(), 1, read);
  } else {
    read(0, 2 * cache.num_layers());
  }
  if (failed) {
    cache.Clear();
    return IoError("cannot read " + best_path);
  }
  MarkUsed(best_path);
  return best;
}

Status PrefixStore::Save(std::span<const TokenId> tokens, const KvCache& cache) const {
  const auto size = static_cast<std::int64_t>(tokens.size());
  if (size != cache.size()) return InvalidArgumentError("prefix store: one token per cache entry");
  if (size < kMinTokens) return OkStatus();
  std::vector<std::string> extended;  // Entries the new one makes redundant.
  for (const std::string& path : Entries(directory_)) {
    const File file(path, O_RDONLY);
    const std::optional<std::vector<TokenId>> entry = ReadTokens(file, path, model_, cache);
    if (!entry) continue;
    const std::int64_t shared = SharedLength(tokens, *entry);
    if (size - shared < kMinTokens) {
      MarkUsed(path);
      return OkStatus();
    }
    if (shared == static_cast<std::int64_t>(entry->size())) extended.push_back(path);
  }

  const std::string path = directory_ + "/" + EntryName(model_, tokens) + kExtension;
  // Written aside and renamed, so no reader sees half an entry.
  const std::string partial = path + "." + std::to_string(::getpid()) + ".tmp";
  bool written = false;
  {
    const File file(partial, O_WRONLY | O_CREAT | O_TRUNC);
    const Header header = HeaderFor(model_, cache, size);
    written = file.ok() && file.Write(&header, sizeof(header)) &&
              file.Write(tokens.data(), tokens.size_bytes());
    for (std::int64_t run = 0; written && run < 2 * cache.num_layers(); ++run) {
      for (std::int64_t t = 0; written && t < size; t += cache.page_size()) {
        const std::span<const std::byte> page =
            cache.PageRows(run / 2, t, static_cast<int>(run % 2));
        const auto rows = std::min(cache.page_size(), size - t);
        written = file.Write(page.data(), static_cast<std::size_t>(rows * cache.row_bytes()));
      }
    }
  }
  std::error_code error;
  if (written) fs::rename(partial, path, error);
  if (!written || error) {
    fs::remove(partial, error);
    return IoError("cannot write " + path);
  }
  for (const std::string& old : extended) fs::remove(old, error);
  Evict(directory_, path, max_bytes_);
  return OkStatus();
}

}  // namespace rml::llm
