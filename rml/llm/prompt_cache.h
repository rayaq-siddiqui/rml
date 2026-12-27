#ifndef RML_LLM_PROMPT_CACHE_H_
#define RML_LLM_PROMPT_CACHE_H_

// Keys and values kept on disk, so that a later process does not recompute
// them for text it has seen before: a second question about a long document
// runs only the question.
// https://rayaq.ca/ml-models/kv-cache
//
// The unit is a block, one page of a KvCache (16 tokens), in a file of its
// own. A block's keys and values depend on every token before it, so it is
// named by a hash chained over them:
//
//   id(block) = hash(id(parent), its tokens),  id(root) = fingerprint
//
// The fingerprint covers the model's weights and settings, the cache's layout
// and dtype, and the kernels, so nothing computed under other conditions is
// ever found. Conversations with a common beginning share its blocks. A
// lookup follows the chain from the root as far as it goes, and from the last
// block it can use only the tokens that match, so reuse is exact to the token.
//
// Files are written under a temporary name and renamed, and carry checksums
// over header and data: a truncated, torn or altered file is a miss, and is
// deleted. The least recently used blocks are deleted when the directory
// outgrows its limit.
//
// The files contain the token ids of everything the user typed and the model
// answered. They are readable by the user alone, a directory other users can
// write to is refused, and nothing is stored unless a caller asks for it.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>

#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {

struct PromptCacheOptions {
  std::string directory;
  std::int64_t max_bytes = std::int64_t{2} << 30;
};

class PromptCache {
 public:
  // Creates the directory, for this user only, if it is missing. `model_id`
  // identifies the weights and settings (DecoderLM::Fingerprint).
  // InvalidArgument if others may write to the directory or it is another
  // user's; IoError if it cannot be used.
  static Expected<PromptCache> Open(PromptCacheOptions options, std::uint64_t model_id);

  // Makes `cache` hold the longest stored prefix of `tokens`, if that is more
  // than cache.size(). The cache must hold a prefix of `tokens` already
  // (possibly none of them). Returns the new cache.size().
  std::int64_t Restore(std::span<const TokenId> tokens, KvCache& cache, ThreadPool* pool);

  // Stores the blocks of `cache`, which holds `tokens`, that are not stored
  // yet, then enforces the size limit. An error leaves a valid cache behind.
  Status Save(std::span<const TokenId> tokens, const KvCache& cache, ThreadPool* pool);

 private:
  // The ids of the stored blocks by their parent's id.
  using Index = std::unordered_multimap<std::uint64_t, std::uint64_t>;

  PromptCache(PromptCacheOptions options, std::uint64_t model_id)
      : options_(std::move(options)), model_id_(model_id) {}

  std::uint64_t RootId(const KvCache& cache) const;
  std::string Path(std::uint64_t parent, std::uint64_t id) const;
  Index ReadIndex() const;
  Status WriteBlock(std::uint64_t parent, std::span<const TokenId> tokens,
                    std::span<const std::byte> page) const;
  void Evict(std::span<const std::string> keep) const;

  PromptCacheOptions options_;
  std::uint64_t model_id_;
};

}  // namespace rml::llm

#endif  // RML_LLM_PROMPT_CACHE_H_
