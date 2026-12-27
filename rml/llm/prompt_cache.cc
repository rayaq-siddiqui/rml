#include "rml/llm/prompt_cache.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/io/mapped_file.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

namespace fs = std::filesystem;

constexpr char kExtension[] = ".rmlkv";
constexpr std::uint64_t kMagic = 0x31564B4C4D52;  // "RMLKV1"
// Where the pages begin, after the header and the token ids.
constexpr std::size_t kPageAlignment = 4096;

struct Header {
  std::uint64_t magic = kMagic;
  std::uint64_t model = 0;
  std::int64_t dtype = 0;
  std::int64_t page_size = 0;
  std::int64_t page_bytes = 0;
  std::int64_t tokens = 0;
};

Header HeaderFor(std::uint64_t model, const KvCache& cache, std::int64_t tokens) {
  Header h;
  h.model = model;
  h.dtype = static_cast<std::int64_t>(cache.dtype());
  h.page_size = cache.page_size();
  h.page_bytes = cache.page_bytes();
  h.tokens = tokens;
  return h;
}

std::size_t DataStart(std::int64_t tokens) {
  const std::size_t end = sizeof(Header) + static_cast<std::size_t>(tokens) * sizeof(TokenId);
  return (end + kPageAlignment - 1) / kPageAlignment * kPageAlignment;
}

std::int64_t Pages(std::int64_t tokens, std::int64_t page_size) {
  return (tokens + page_size - 1) / page_size;
}

struct Entry {
  fs::path path;
  fs::file_time_type time;
  std::int64_t bytes;
};

std::vector<Entry> Entries(const std::string& directory) {
  std::vector<Entry> entries;
  std::error_code error;
  for (fs::directory_iterator it(directory, error), end; !error && it != end; it.increment(error)) {
    if (it->path().extension() != kExtension) continue;
    std::error_code ignored;
    const auto time = it->last_write_time(ignored);
    const auto bytes = it->file_size(ignored);
    if (!ignored) entries.push_back({it->path(), time, static_cast<std::int64_t>(bytes)});
  }
  return entries;
}

// Writes all of `bytes`, false on an error.
bool WriteAll(int fd, std::span<const std::byte> bytes) {
  while (!bytes.empty()) {
    const ssize_t written = ::write(fd, bytes.data(), bytes.size());
    if (written <= 0) return false;
    bytes = bytes.subspan(static_cast<std::size_t>(written));
  }
  return true;
}

}  // namespace

Expected<PromptCache> PromptCache::Open(std::string directory, std::uint64_t model,
                                        std::int64_t max_bytes) {
  std::error_code error;
  fs::create_directories(directory, error);
  if (!fs::is_directory(directory, error)) {
    return IoError("cannot use " + directory + " as a prompt cache");
  }
  return PromptCache(std::move(directory), model, max_bytes);
}

std::int64_t PromptCache::Load(std::span<const TokenId> prompt, std::int64_t have, KvCache& cache,
                               ThreadPool* pool) const {
  std::int64_t best = have;
  std::shared_ptr<const io::MappedFile> source;
  std::size_t data = 0;
  for (const Entry& entry : Entries(directory_)) {
    Expected<std::shared_ptr<const io::MappedFile>> file =
        io::MappedFile::Open(entry.path.string());
    if (!file.has_value()) continue;
    const std::span<const std::byte> bytes = (*file)->bytes();
    Header header;
    if (bytes.size() < sizeof(header)) continue;
    std::memcpy(&header, bytes.data(), sizeof(header));
    const Header wanted = HeaderFor(model_, cache, header.tokens);
    if (std::memcmp(&header, &wanted, sizeof(header)) != 0 || header.tokens <= best) continue;
    // Bounded by the file's size before it is used in any product.
    if (static_cast<std::uint64_t>(header.tokens) > bytes.size() / sizeof(TokenId)) continue;
    const std::size_t start = DataStart(header.tokens);
    const std::size_t pages = static_cast<std::size_t>(Pages(header.tokens, header.page_size)) *
                              static_cast<std::size_t>(header.page_bytes);
    if (bytes.size() != start + pages) continue;
    std::int64_t shared = 0;
    const auto limit = std::min(header.tokens, static_cast<std::int64_t>(prompt.size()));
    for (; shared < limit; ++shared) {
      TokenId token = 0;
      std::memcpy(&token,
                  bytes.data() + sizeof(Header) + static_cast<std::size_t>(shared) * sizeof(token),
                  sizeof(token));
      if (token != prompt[static_cast<std::size_t>(shared)]) break;
    }
    if (shared <= best) continue;
    best = shared;
    source = *std::move(file);
    data = start;
  }
  if (source == nullptr) return 0;
  cache.Clear();
  if (!cache.Extend(best).ok()) return 0;
  const std::byte* from = source->bytes().data() + data;
  const auto page_bytes = static_cast<std::size_t>(cache.page_bytes());
  const auto copy = [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t p = begin; p < end; ++p) {
      std::memcpy(cache.Page(p).data(), from + static_cast<std::size_t>(p) * page_bytes,
                  page_bytes);
    }
  };
  if (pool != nullptr) {
    pool->ParallelFor(0, cache.pages_in_use(), 1, copy);
  } else {
    copy(0, cache.pages_in_use());
  }
  return best;
}

Status PromptCache::Save(std::span<const TokenId> tokens, const KvCache& cache) const {
  const auto count = static_cast<std::int64_t>(tokens.size());
  if (count == 0 || count != cache.size()) {
    return InvalidArgumentError("prompt cache: one token per cached position");
  }
  const Header header = HeaderFor(model_, cache, count);
  const auto header_bytes = std::as_bytes(std::span(&header, 1));
  const auto token_bytes = std::as_bytes(tokens);
  std::vector<std::byte> head(header_bytes.begin(), header_bytes.end());
  head.insert(head.end(), token_bytes.begin(), token_bytes.end());
  head.resize(DataStart(count));
  if (static_cast<std::int64_t>(head.size()) + cache.pages_in_use() * header.page_bytes >
      max_bytes_) {
    return OkStatus();
  }
  std::uint64_t hash = 0xCBF29CE484222325;
  for (std::size_t i = 0; i < head.size(); ++i) {
    hash = (hash ^ static_cast<std::uint64_t>(head[i])) * 0x100000001B3;
  }
  char name[32];
  std::snprintf(name, sizeof(name), "%016llx", static_cast<unsigned long long>(hash));
  const std::string path = (fs::path(directory_) / name).string() + kExtension;
  // Renamed into place when complete, so that no reader sees half a file.
  const std::string partial = path + "." + std::to_string(::getpid());
  const int fd = ::open(partial.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  if (fd < 0) return IoError("cannot write " + partial);
  bool ok = WriteAll(fd, head);
  for (std::int64_t p = 0; ok && p < cache.pages_in_use(); ++p) ok = WriteAll(fd, cache.Page(p));
  ok = ::close(fd) == 0 && ok;
  std::error_code error;
  if (ok) fs::rename(partial, path, error);
  if (!ok || error) {
    fs::remove(partial, error);
    return IoError("cannot write " + path);
  }
  Evict();
  return OkStatus();
}

void PromptCache::Evict() const {
  std::vector<Entry> entries = Entries(directory_);
  std::sort(entries.begin(), entries.end(),
            [](const Entry& a, const Entry& b) { return a.time > b.time; });
  std::int64_t total = 0;
  for (const Entry& entry : entries) {
    total += entry.bytes;
    std::error_code ignored;
    if (total > max_bytes_) fs::remove(entry.path, ignored);
  }
}

}  // namespace rml::llm
