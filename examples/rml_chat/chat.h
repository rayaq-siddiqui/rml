#ifndef EXAMPLES_RML_CHAT_CHAT_H_
#define EXAMPLES_RML_CHAT_CHAT_H_

// The logic behind rml-chat: load a model with its tokenizer and prompt
// format, then hold a conversation one user message at a time, with a small
// draft model to speed replies up and a directory of KV caches to not read
// the same text twice.

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/llm/chat_template.h"
#include "rml/llm/config.h"
#include "rml/llm/decoder.h"
#include "rml/llm/generation.h"
#include "rml/llm/prefix_store.h"
#include "rml/llm/sampler.h"
#include "rml/llm/tokenizer.h"

namespace rml::chat {

struct ChatModel {
  llm::DecoderLM model;
  llm::Tokenizer tokenizer;
  llm::ChatFormat format;
  // End of sequence or end of turn: the tokenizer's and config's EOS ids and
  // the format's turn terminator.
  std::vector<llm::TokenId> stop_ids;
  // A hash of a GGUF file's token table, 0 for other formats.
  std::uint64_t vocabulary = 0;
};

// A .gguf file or a Hugging Face directory (config.json, safetensors,
// tokenizer.json, tokenizer_config.json). `format` (a ChatFormat name)
// overrides the one detected from the model's chat template.
Expected<ChatModel> LoadChatModel(const std::string& path,
                                  const std::optional<std::string>& format = std::nullopt);

// The model's own stop ids plus the turn terminator of `format`, if the
// vocabulary has it.
std::vector<llm::TokenId> StopIds(const llm::ModelConfig& config, const llm::Tokenizer& tokenizer,
                                  llm::ChatFormat format);

// The smallest .gguf file next to `path` that can draft for the model in it:
// at most a quarter of its size, with the same token table. Nullopt if there is
// none, or the model is not a GGUF file.
std::optional<llm::DecoderLM> FindDraftModel(const std::string& path, std::uint64_t vocabulary);

struct ChatOptions {
  llm::SamplerConfig sampler;
  std::int64_t context_size = 4096;
  DType kv_dtype = DType::kF16;
  std::int64_t max_new_tokens = 512;
  std::string system_prompt;
  // The most tokens guessed and checked in one pass; 0 turns guessing off.
  std::int64_t num_draft = 32;
  // Finds a draft model when a reply first wants one, if Create gets none.
  std::function<llm::DecoderLM*()> find_draft = nullptr;
  // Where to keep what was read, for later conversations that begin the same
  // way; empty for nowhere.
  std::string cache_directory;
};

class Chat {
 public:
  // `model` and `draft` must outlive the chat. The draft model changes the
  // speed of replies, not what they say. InvalidArgument if its tokenizer
  // differs from the model's.
  static Expected<Chat> Create(ChatModel& model, const ChatOptions& options,
                               ChatModel* draft = nullptr);

  // Adds a user message and generates the reply, streaming its text through
  // `on_text` as it decodes. Returns the reply. On error the conversation is
  // left as it was.
  Expected<std::string> Send(std::string_view message,
                             const std::function<void(std::string_view)>& on_text);

  const std::vector<llm::ChatMessage>& messages() const { return messages_; }
  // Of the last reply.
  const llm::GenerationStats& stats() const { return session_.stats(); }
  // Whether the last reply's context was read from and saved to the cache
  // directory without trouble. Trouble costs time, not the reply.
  const Status& cache_status() const { return cache_status_; }
  // Back to just the system prompt.
  void Reset();

 private:
  Chat(ChatModel& model, const ChatOptions& options, llm::Session session,
       std::optional<llm::PrefixStore> store);

  ChatModel* model_;
  ChatOptions options_;
  llm::Session session_;
  std::optional<llm::PrefixStore> store_;
  Status cache_status_;
  std::vector<llm::ChatMessage> messages_;
};

}  // namespace rml::chat

#endif  // EXAMPLES_RML_CHAT_CHAT_H_
