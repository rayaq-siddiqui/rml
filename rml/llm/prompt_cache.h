#ifndef RML_LLM_PROMPT_CACHE_H_
#define RML_LLM_PROMPT_CACHE_H_

// Contexts kept on disk with their keys and values, so that a new process
// asking about a document it has read before does not read it again.
// https://rayaq.ca/ml-models/kv-cache
//
// Each entry is one file, readable by its owner only, holding a context's
// token ids and its KV cache pages as they are in memory. A prompt takes the
// longest prefix it shares with any entry of the same model and cache type;
// those keys and values are the bytes the model computed, so the reply does
// not depend on whether they came from disk. The oldest entries are deleted
// once the directory outgrows its limit.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {

class PromptCache {
 public:
  // Entries go in `directory`, made if it does not exist. `model` identifies
  // the weights (DecoderLM::Fingerprint).
  static Expected<PromptCache> Open(std::string directory, std::uint64_t model,
                                    std::int64_t max_bytes = std::int64_t{4} << 30);

  // Replaces the contents of `cache` with the longest stored prefix of
  // `prompt` if that is longer than `have` tokens. Returns its length, or 0 with
  // `cache` untouched. Damaged or foreign files are skipped.
  std::int64_t Load(std::span<const TokenId> prompt, std::int64_t have, KvCache& cache,
                    ThreadPool* pool) const;

  // Stores `tokens`, whose keys and values are the whole of `cache`.
  Status Save(std::span<const TokenId> tokens, const KvCache& cache) const;

 private:
  PromptCache(std::string directory, std::uint64_t model, std::int64_t max_bytes)
      : directory_(std::move(directory)), model_(model), max_bytes_(max_bytes) {}

  void Evict() const;

  std::string directory_;
  std::uint64_t model_;
  std::int64_t max_bytes_;
};

}  // namespace rml::llm

#endif  // RML_LLM_PROMPT_CACHE_H_
