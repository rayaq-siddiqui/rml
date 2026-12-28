#ifndef RML_LLM_PREFIX_STORE_H_
#define RML_LLM_PREFIX_STORE_H_

// KV caches kept on disk, so a new process that is asked about a text an
// earlier one has read does not read it again.
// https://rayaq.ca/ml-models/kv-cache
//
// A cache entry is the keys and values of a run of tokens from the start of a
// context. They depend on nothing after them, so an entry serves any prompt
// that begins with some of its tokens: the shared part is copied back and the
// model runs only the rest. Reading 900 tokens back takes well under a tenth
// of a second; Qwen3 8B needs several seconds to compute them.
//
// Each entry is one file, named by a hash of its tokens. An entry that extends
// another replaces it, and the least recently used go once the directory
// holds more than its limit. Entries hold the text itself (as token ids), so
// the files are readable by their owner only.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>

#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {

class PrefixStore {
 public:
  static constexpr std::uint64_t kDefaultMaxBytes = std::uint64_t{4} << 30;

  // Opens or creates `directory`. `model` identifies the weights
  // (DecoderLM::Fingerprint); entries of other models are left alone.
  static Expected<PrefixStore> Open(const std::string& directory, std::uint64_t model,
                                    std::uint64_t max_bytes = kDefaultMaxBytes);

  // If an entry shares more of the start of `tokens` than `cache` already
  // holds, replaces the cache's contents by the shared part. `cache` must hold
  // a prefix of `tokens`. Returns the tokens the cache then holds.
  Expected<std::int64_t> Load(std::span<const TokenId> tokens, KvCache& cache,
                              ThreadPool* pool = nullptr) const;

  // Saves `cache`, which holds `tokens`, unless an entry already covers all
  // but a few of them.
  Status Save(std::span<const TokenId> tokens, const KvCache& cache) const;

 private:
  PrefixStore(std::string directory, std::uint64_t model, std::uint64_t max_bytes)
      : directory_(std::move(directory)), model_(model), max_bytes_(max_bytes) {}

  std::string directory_;
  std::uint64_t model_;
  std::uint64_t max_bytes_;
};

}  // namespace rml::llm

#endif  // RML_LLM_PREFIX_STORE_H_
