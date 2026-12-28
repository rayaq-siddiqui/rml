#include "rml/llm/gguf_tokenizer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/io/gguf.h"
#include "rml/llm/pretokenizer.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

// The optional integer at `key`: nullopt when missing, an error when mistyped.
Expected<std::optional<std::int64_t>> OptionalInt(const io::GgufReader& gguf,
                                                  const std::string& key) {
  if (!gguf.Contains(key)) {
    return std::optional<std::int64_t>();
  }
  RML_ASSIGN_OR_RETURN(std::int64_t value, gguf.GetInt(key));
  return std::optional<std::int64_t>(value);
}

Status SetPreSplits(const std::string& pre, TokenizerSpec& spec) {
  if (pre == "llama-bpe" || pre == "llama3") {
    spec.pre_splits = {PreSplit::kLlama3};
    spec.ignore_merges = true;
  } else if (pre == "qwen2") {
    spec.pre_splits = {PreSplit::kQwen2};
  } else if (pre == "gpt-2" || pre == "olmo") {
    spec.pre_splits = {PreSplit::kGpt2};
  } else if (pre == "smollm" || pre == "starcoder" || pre == "refact") {
    spec.pre_splits = {PreSplit::kDigits, PreSplit::kGpt2};
  } else {
    return UnsupportedError("GGUF tokenizer pre-split \"" + pre + "\"");
  }
  return OkStatus();
}

}  // namespace

Expected<TokenizerSpec> TokenizerSpecFromGguf(const io::GgufReader& gguf) {
  RML_ASSIGN_OR_RETURN(std::string model, gguf.GetString("tokenizer.ggml.model"));
  TokenizerSpec spec;
  if (model == "llama") {
    spec.kind = TokenizerKind::kSentencePieceBpe;
    spec.add_bos = true;
  } else if (model == "gpt2") {
    spec.kind = TokenizerKind::kByteLevelBpe;
    const std::string pre = gguf.Contains("tokenizer.ggml.pre")
                                ? gguf.GetString("tokenizer.ggml.pre").value_or("")
                                : "gpt-2";
    RML_RETURN_IF_ERROR(SetPreSplits(pre, spec));
  } else {
    return UnsupportedError("GGUF tokenizer model \"" + model + "\"");
  }

  RML_ASSIGN_OR_RETURN(spec.tokens, gguf.GetStrings("tokenizer.ggml.tokens"));
  if (gguf.Contains("tokenizer.ggml.token_type")) {
    RML_ASSIGN_OR_RETURN(std::vector<std::int64_t> types,
                         gguf.GetInts("tokenizer.ggml.token_type"));
    for (std::int64_t type : types) {
      if (type < static_cast<std::int64_t>(TokenType::kNormal) ||
          type > static_cast<std::int64_t>(TokenType::kByte)) {
        return InvalidArgumentError("GGUF token type " + std::to_string(type) +
                                    " is not a known type");
      }
      spec.types.push_back(static_cast<TokenType>(type));
    }
  }
  if (gguf.Contains("tokenizer.ggml.scores")) {
    RML_ASSIGN_OR_RETURN(std::vector<double> scores, gguf.GetFloats("tokenizer.ggml.scores"));
    spec.scores.assign(scores.begin(), scores.end());
  }
  if (gguf.Contains("tokenizer.ggml.merges")) {
    const io::GgufValue& value = gguf.metadata().at("tokenizer.ggml.merges");
    if (value.type != io::GgufType::kArray || value.element_type != io::GgufType::kString) {
      return InvalidArgumentError("tokenizer.ggml.merges is not an array of strings");
    }
    const std::vector<std::string>& merges = value.strings;  // Too many to copy.
    for (const std::string& merge : merges) {
      if (merge.find(' ', 1) == std::string::npos) {
        return InvalidArgumentError("GGUF merge \"" + merge + "\" has no space");
      }
    }
    spec.merges.resize(merges.size());
    ParallelFor(0, static_cast<std::int64_t>(merges.size()), /*grain=*/4096,
                [&](std::int64_t begin, std::int64_t end) {
                  for (auto i = static_cast<std::size_t>(begin); i < static_cast<std::size_t>(end);
                       ++i) {
                    const std::size_t space = merges[i].find(' ', 1);
                    spec.merges[i].first.assign(merges[i], 0, space);
                    spec.merges[i].second.assign(merges[i], space + 1);
                  }
                });
  }

  auto token_id = [&](const char* key) -> Expected<std::optional<TokenId>> {
    RML_ASSIGN_OR_RETURN(std::optional<std::int64_t> id, OptionalInt(gguf, key));
    if (!id) {
      return std::optional<TokenId>();
    }
    if (*id < 0 || *id >= static_cast<std::int64_t>(spec.tokens.size())) {
      return InvalidArgumentError(std::string(key) + " is out of range");
    }
    return std::optional<TokenId>(static_cast<TokenId>(*id));
  };
  RML_ASSIGN_OR_RETURN(spec.unk_id, token_id("tokenizer.ggml.unknown_token_id"));
  RML_ASSIGN_OR_RETURN(spec.bos_id, token_id("tokenizer.ggml.bos_token_id"));
  for (const char* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                          "tokenizer.ggml.eom_token_id"}) {
    RML_ASSIGN_OR_RETURN(std::optional<TokenId> id, token_id(key));
    if (id && std::find(spec.eos_ids.begin(), spec.eos_ids.end(), *id) == spec.eos_ids.end()) {
      spec.eos_ids.push_back(*id);
    }
  }
  RML_ASSIGN_OR_RETURN(std::optional<std::int64_t> add_bos,
                       OptionalInt(gguf, "tokenizer.ggml.add_bos_token"));
  if (add_bos) {
    spec.add_bos = *add_bos != 0;
  }
  spec.add_bos = spec.add_bos && spec.bos_id.has_value();
  RML_ASSIGN_OR_RETURN(std::optional<std::int64_t> add_space_prefix,
                       OptionalInt(gguf, "tokenizer.ggml.add_space_prefix"));
  if (add_space_prefix) {
    spec.add_space_prefix = *add_space_prefix != 0;
  }
  return spec;
}

Expected<Tokenizer> LoadGgufTokenizer(const io::GgufReader& gguf) {
  RML_ASSIGN_OR_RETURN(TokenizerSpec spec, TokenizerSpecFromGguf(gguf));
  return Tokenizer::Create(std::move(spec));
}

}  // namespace rml::llm
