#ifndef EXAMPLES_RML_CHAT_CHAT_H_
#define EXAMPLES_RML_CHAT_CHAT_H_

// The logic behind rml-chat: load a model with its tokenizer and prompt
// format, then hold a conversation one user message at a time. Replies are
// guessed ahead from repeated text and, optionally, by a small draft model, and
// what the model has read can be kept on disk for the next process.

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
#include "rml/llm/prompt_cache.h"
#include "rml/llm/sampler.h"
#include "rml/llm/tokenizer.h"

namespace rml::chat {

struct ChatModel {
  std::string path;
  llm::DecoderLM model;
  llm::Tokenizer tokenizer;
  llm::ChatFormat format;
  // End of sequence or end of turn: the tokenizer's and config's EOS ids and
  // the format's turn terminator.
  std::vector<llm::TokenId> stop_ids;
};

// A .gguf file or a Hugging Face directory (config.json, safetensors,
// tokenizer.json, tokenizer_config.json). `format` (a ChatFormat name)
// overrides the one detected from the model's chat template.
Expected<ChatModel> LoadChatModel(const std::string& path,
                                  const std::optional<std::string>& format = std::nullopt);

// Whether `tokens` spell a tokenizer's vocabulary, id by id.
bool SameTokens(const std::vector<std::string_view>& tokens, const llm::Tokenizer& tokenizer);

// A smaller model to guess `target`'s tokens, without its tokenizer.
// InvalidArgument if its vocabulary differs from the target's.
Expected<llm::DecoderLM> LoadDraftModel(const std::string& path, const ChatModel& target);

// Whether guessing with `draft` can pay: its passes must cost much less than
// the model's.
bool DraftIsWorthwhile(const llm::DecoderLM& model, const llm::DecoderLM& draft);

// The model's own stop ids plus the turn terminator of `format`, if the
// vocabulary has it.
std::vector<llm::TokenId> StopIds(const llm::ModelConfig& config, const llm::Tokenizer& tokenizer,
                                  llm::ChatFormat format);

struct ChatOptions {
  llm::SamplerConfig sampler;
  std::int64_t context_size = 4096;
  DType kv_dtype = DType::kF16;
  std::int64_t max_new_tokens = 512;
  std::string system_prompt;
  // Guess repeated text from the conversation.
  bool lookup = true;
  // The most tokens a draft model guesses per pass.
  std::int64_t num_draft = 15;
  // Where to keep what the model has read, for later processes: off when
  // empty, because the files hold the text of every conversation.
  std::string prompt_cache_directory;
  std::int64_t prompt_cache_bytes = llm::PromptCacheOptions{}.max_bytes;
};

class Chat {
 public:
  // `model` and `draft` must outlive the chat. A draft model changes the speed
  // of replies, not their text. InvalidArgument if its vocabulary has another
  // size than the model's; LoadDraftModel checks that the tokens agree.
  static Expected<Chat> Create(ChatModel& model, const ChatOptions& options,
                               llm::DecoderLM* draft = nullptr);

  // Adds a user message and generates the reply, streaming its text through
  // `on_text` as it decodes. Returns the reply. On error the conversation is
  // left as it was.
  Expected<std::string> Send(std::string_view message,
                             const std::function<void(std::string_view)>& on_text);

  const std::vector<llm::ChatMessage>& messages() const { return messages_; }
  // Of the last reply.
  const llm::GenerationStats& stats() const { return session_.stats(); }
  // Why the last reply could not be kept in the prompt cache, if it could not.
  const Status& prompt_cache_status() const { return session_.prompt_cache_status(); }
  // Back to just the system prompt.
  void Reset();

 private:
  Chat(ChatModel& model, const ChatOptions& options, llm::Session session);

  ChatModel* model_;
  ChatOptions options_;
  llm::Session session_;
  std::vector<llm::ChatMessage> messages_;
};

}  // namespace rml::chat

#endif  // EXAMPLES_RML_CHAT_CHAT_H_
