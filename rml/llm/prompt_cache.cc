#include "rml/llm/prompt_cache.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/hash.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"
#include "rml/quant/dot.h"

namespace rml::llm {
namespace {

// Bump when the file format changes, or when a kernel change means that keys
// and values computed before it should not be used after it.
constexpr std::uint64_t kVersion = 1;
constexpr std::uint64_t kMagic = 0x31564B4C4D52;  // "RMLKV1"
constexpr std::size_t kMaxBlockTokens = 256;
constexpr std::string_view kSuffix = ".kv";
constexpr std::string_view kTemporary = ".tmp";
constexpr std::time_t kStaleTemporarySeconds = 3600;

struct Header {
  std::uint64_t magic = kMagic;
  std::uint64_t parent = 0;
  std::uint64_t id = 0;
  std::uint64_t page_bytes = 0;
  std::uint64_t page_hash = 0;
  std::uint64_t num_tokens = 0;
  TokenId tokens[kMaxBlockTokens] = {};
  std::uint64_t header_hash = 0;  // Of everything above.
};
static_assert(std::has_unique_object_representations_v<Header>);

class File {
 public:
  explicit File(int fd) : fd_(fd) {}
  ~File() {
    if (fd_ >= 0) ::close(fd_);
  }
  File(const File&) = delete;
  File& operator=(const File&) = delete;

  int fd() const { return fd_; }
  bool ok() const { return fd_ >= 0; }

  bool Read(std::span<std::byte> out) {
    while (!out.empty()) {
      const ssize_t n = ::read(fd_, out.data(), out.size());
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) return false;
      out = out.subspan(static_cast<std::size_t>(n));
    }
    return true;
  }

  bool Write(std::span<const std::byte> in) {
    while (!in.empty()) {
      const ssize_t n = ::write(fd_, in.data(), in.size());
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) return false;
      in = in.subspan(static_cast<std::size_t>(n));
    }
    return true;
  }

 private:
  int fd_;
};

std::span<std::byte> BytesOf(Header& h) { return std::as_writable_bytes(std::span(&h, 1)); }

std::uint64_t HeaderHash(const Header& h) {
  return Hash64(std::as_bytes(std::span(&h, 1)).first(offsetof(Header, header_hash)));
}

std::uint64_t BlockId(std::uint64_t parent, std::span<const TokenId> tokens) {
  return Hash64(std::as_bytes(tokens), parent);
}

// Whether `h` is an intact header of block `id` under `parent` for this cache.
bool Valid(const Header& h, std::uint64_t parent, std::uint64_t id, const KvCache& cache) {
  return h.magic == kMagic && h.header_hash == HeaderHash(h) && h.parent == parent && h.id == id &&
         h.page_bytes == cache.page_bytes() && h.num_tokens > 0 &&
         h.num_tokens <= static_cast<std::uint64_t>(cache.page_size()) &&
         h.id == BlockId(parent, std::span(h.tokens).first(h.num_tokens));
}

int OpenForReading(const std::string& path) {
  return ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
}

void ParallelBlocks(std::int64_t count, ThreadPool* pool, const auto& fn) {
  const auto run = [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t i = begin; i < end; ++i) fn(i);
  };
  if (pool == nullptr) {
    run(0, count);
  } else {
    pool->ParallelFor(0, count, 1, run);
  }
}

// "<parent>-<id>.kv", both 16 hex digits.
std::optional<std::pair<std::uint64_t, std::uint64_t>> ParseName(std::string_view name) {
  if (name.size() != 33 + kSuffix.size() || name[16] != '-' || !name.ends_with(kSuffix)) {
    return std::nullopt;
  }
  std::uint64_t ids[2] = {};
  for (std::size_t i = 0; i < 2; ++i) {
    const char* begin = name.data() + 17 * i;
    const auto [end, error] = std::from_chars(begin, begin + 16, ids[i], 16);
    if (error != std::errc() || end != begin + 16) return std::nullopt;
  }
  return std::pair(ids[0], ids[1]);
}

template <class Fn>
void ForEachFile(const std::string& directory, const Fn& fn) {
  DIR* dir = ::opendir(directory.c_str());
  if (dir == nullptr) return;
  while (const dirent* entry = ::readdir(dir)) fn(std::string_view(entry->d_name));
  ::closedir(dir);
}

std::string ErrnoText() { return std::strerror(errno); }

}  // namespace

Expected<PromptCache> PromptCache::Open(PromptCacheOptions options, std::uint64_t model_id) {
  if (options.directory.empty() || options.max_bytes <= 0) {
    return InvalidArgumentError("prompt cache: needs a directory and a positive size limit");
  }
  const std::string& directory = options.directory;
  if (::mkdir(directory.c_str(), S_IRWXU) != 0 && errno != EEXIST) {
    return IoError("prompt cache: cannot create " + directory + ": " + ErrnoText());
  }
  struct stat info = {};
  if (::stat(directory.c_str(), &info) != 0) {
    return IoError("prompt cache: cannot read " + directory + ": " + ErrnoText());
  }
  if (!S_ISDIR(info.st_mode)) {
    return InvalidArgumentError("prompt cache: " + directory + " is not a directory");
  }
  if (info.st_uid != ::geteuid() || (info.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
    return InvalidArgumentError("prompt cache: " + directory +
                                " must belong to you and be writable by you alone (chmod 700)");
  }
  return PromptCache(std::move(options), model_id);
}

std::uint64_t PromptCache::RootId(const KvCache& cache) const {
  std::uint64_t id = HashCombine(kVersion, model_id_);
  for (const std::int64_t part :
       {cache.num_layers(), cache.kv_size(), cache.page_size(), cache.row_bytes(),
        cache.quant_group(), static_cast<std::int64_t>(cache.dtype())}) {
    id = HashCombine(id, static_cast<std::uint64_t>(part));
  }
  const std::string_view kernels = quant::DotKernelName();
  return Hash64(std::as_bytes(std::span(kernels)), id);
}

std::string PromptCache::Path(std::uint64_t parent, std::uint64_t id) const {
  char name[40];
  std::snprintf(name, sizeof(name), "/%016llx-%016llx.kv", static_cast<unsigned long long>(parent),
                static_cast<unsigned long long>(id));
  return options_.directory + name;
}

PromptCache::Index PromptCache::ReadIndex() const {
  Index index;
  ForEachFile(options_.directory, [&](std::string_view name) {
    if (const auto ids = ParseName(name)) index.emplace(ids->first, ids->second);
  });
  return index;
}

std::int64_t PromptCache::Restore(std::span<const TokenId> tokens, KvCache& cache,
                                  ThreadPool* pool) {
  const std::int64_t held = cache.size();
  RML_CHECK(held <= static_cast<std::int64_t>(tokens.size()), "the cache holds other tokens");
  const auto page = static_cast<std::size_t>(cache.page_size());
  if (page > kMaxBlockTokens) return held;
  tokens = tokens.first(std::min(tokens.size(), static_cast<std::size_t>(cache.capacity())));

  // Follow the chain: whole blocks, then the block sharing the most tokens.
  struct Block {
    std::string path;
    std::uint64_t parent;
    std::uint64_t id;
    std::size_t used;
  };
  std::vector<Block> chain;
  const Index index = ReadIndex();
  std::uint64_t parent = RootId(cache);
  for (std::span<const TokenId> rest = tokens; !rest.empty();) {
    const auto [begin, end] = index.equal_range(parent);
    Block best = {};
    if (rest.size() >= page) {
      const std::uint64_t id = BlockId(parent, rest.first(page));
      if (std::any_of(begin, end, [id](const auto& child) { return child.second == id; })) {
        best = {Path(parent, id), parent, id, page};
      }
    }
    for (auto child = begin; best.used < page && child != end; ++child) {
      std::string path = Path(parent, child->second);
      File file(OpenForReading(path));
      Header h;
      if (!file.ok() || !file.Read(BytesOf(h)) || !Valid(h, parent, child->second, cache)) continue;
      const auto stored = std::span<const TokenId>(h.tokens).first(h.num_tokens);
      const auto same = static_cast<std::size_t>(
          std::mismatch(stored.begin(), stored.end(), rest.begin(), rest.end()).first -
          stored.begin());
      if (same > best.used) best = {std::move(path), parent, child->second, same};
    }
    if (best.used == 0) break;
    chain.push_back(best);
    if (best.used < page) break;
    parent = best.id;
    rest = rest.subspan(page);
  }

  std::size_t found = 0;
  for (const Block& block : chain) found += block.used;
  if (static_cast<std::int64_t>(found) <= held) return held;

  // Pages the cache holds in full stay; the rest are read in parallel.
  const std::int64_t first = held / cache.page_size();
  RML_CHECK(cache.Extend(static_cast<std::int64_t>(found) - held).ok(), "tokens exceed the cache");
  std::vector<char> good(chain.size(), 1);
  ParallelBlocks(static_cast<std::int64_t>(chain.size()) - first, pool, [&](std::int64_t i) {
    const auto b = static_cast<std::size_t>(first + i);
    const Block& block = chain[b];
    File file(OpenForReading(block.path));
    Header h;
    const std::span<std::byte> data = cache.MutablePage(first + i);
    good[b] = file.ok() && file.Read(BytesOf(h)) && Valid(h, block.parent, block.id, cache) &&
              file.Read(data) && Hash64(data, block.id) == h.page_hash;
    if (good[b]) {
      ::futimens(file.fd(), nullptr);  // Recently used.
    } else {
      ::unlink(block.path.c_str());
    }
  });
  // A bad first page may have overwritten entries the cache held.
  const auto bad = std::find(good.begin(), good.end(), 0) - good.begin();
  cache.Truncate(std::min<std::int64_t>(cache.size(), bad * cache.page_size()));
  return cache.size();
}

Status PromptCache::WriteBlock(std::uint64_t parent, std::span<const TokenId> tokens,
                               std::span<const std::byte> page) const {
  Header h;
  h.parent = parent;
  h.id = BlockId(parent, tokens);
  h.page_bytes = page.size();
  h.page_hash = Hash64(page, h.id);
  h.num_tokens = tokens.size();
  std::copy(tokens.begin(), tokens.end(), h.tokens);
  h.header_hash = HeaderHash(h);
  const std::string path = Path(parent, h.id);
  const std::string temporary = path + "." + std::to_string(::getpid()) + std::string(kTemporary);
  bool written = false;
  {
    File file(::open(temporary.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW,
                     S_IRUSR | S_IWUSR));
    written = file.ok() && file.Write(BytesOf(h)) && file.Write(page);
  }
  if (!written || ::rename(temporary.c_str(), path.c_str()) != 0) {
    const std::string why = ErrnoText();
    ::unlink(temporary.c_str());
    return IoError("prompt cache: cannot write " + path + ": " + why);
  }
  return OkStatus();
}

Status PromptCache::Save(std::span<const TokenId> tokens, const KvCache& cache, ThreadPool* pool) {
  RML_CHECK(static_cast<std::int64_t>(tokens.size()) == cache.size(),
            "tokens must be what the cache holds");
  const auto page = static_cast<std::size_t>(cache.page_size());
  if (page > kMaxBlockTokens || tokens.empty()) return OkStatus();
  const Index index = ReadIndex();
  struct Block {
    std::uint64_t parent;
    std::span<const TokenId> tokens;
    bool stored;
  };
  std::vector<Block> chain;
  std::vector<std::string> keep;
  std::vector<std::string> outgrown;  // Partial blocks that a new block contains.
  std::uint64_t parent = RootId(cache);
  for (std::size_t at = 0; at < tokens.size(); at += page) {
    Block block = {parent, tokens.subspan(at, std::min(page, tokens.size() - at)), false};
    const std::uint64_t id = BlockId(parent, block.tokens);
    const auto [begin, end] = index.equal_range(parent);
    for (auto child = begin; child != end && !block.stored; ++child) {
      block.stored = child->second == id;
    }
    keep.push_back(Path(parent, id));
    for (auto child = begin; child != end && !block.stored; ++child) {
      const std::string path = Path(parent, child->second);
      File file(OpenForReading(path));
      Header h;
      if (!file.ok() || !file.Read(BytesOf(h)) || !Valid(h, parent, child->second, cache)) continue;
      const auto stored = std::span<const TokenId>(h.tokens).first(h.num_tokens);
      const auto shorter = std::min(stored.size(), block.tokens.size());
      if (!std::equal(stored.begin(), stored.begin() + static_cast<std::ptrdiff_t>(shorter),
                      block.tokens.begin())) {
        continue;
      }
      if (stored.size() < block.tokens.size()) {
        outgrown.push_back(path);
      } else {
        block.stored = true;
        keep.back() = path;
      }
    }
    chain.push_back(block);
    parent = id;
  }

  std::vector<Status> results(chain.size());
  ParallelBlocks(static_cast<std::int64_t>(chain.size()), pool, [&](std::int64_t i) {
    const Block& block = chain[static_cast<std::size_t>(i)];
    if (block.stored) return;
    results[static_cast<std::size_t>(i)] = WriteBlock(block.parent, block.tokens, cache.Page(i));
  });
  for (const Status& result : results) RML_RETURN_IF_ERROR(result);
  for (const std::string& path : outgrown) ::unlink(path.c_str());
  Evict(keep);
  return OkStatus();
}

void PromptCache::Evict(std::span<const std::string> keep) const {
  struct Stored {
    std::string path;
    std::int64_t bytes;
    std::time_t used;
  };
  std::vector<Stored> files;
  std::int64_t total = 0;
  const std::time_t now = std::time(nullptr);
  ForEachFile(options_.directory, [&](std::string_view name) {
    const bool temporary = name.ends_with(kTemporary);
    if (!temporary && !ParseName(name)) return;
    std::string path = options_.directory + "/" + std::string(name);
    struct stat info = {};
    if (::lstat(path.c_str(), &info) != 0) return;
    if (temporary) {
      // Left by a process that died while writing.
      if (now - info.st_mtime > kStaleTemporarySeconds) ::unlink(path.c_str());
      return;
    }
    total += info.st_size;
    files.push_back({std::move(path), info.st_size, info.st_mtime});
  });
  if (total <= options_.max_bytes) return;
  // This conversation's blocks go last, its beginning last of all.
  std::unordered_map<std::string_view, std::size_t> position;
  for (std::size_t i = 0; i < keep.size(); ++i) position.emplace(keep[i], i);
  const auto rank = [&](const Stored& file) {
    const auto found = position.find(file.path);
    const bool current = found != position.end();
    return std::tuple(current, current ? 0 : file.used, current ? keep.size() - found->second : 0);
  };
  std::sort(files.begin(), files.end(),
            [&](const Stored& a, const Stored& b) { return rank(a) < rank(b); });
  for (const Stored& file : files) {
    if (total <= options_.max_bytes) break;
    if (::unlink(file.path.c_str()) == 0) total -= file.bytes;
  }
}

}  // namespace rml::llm
