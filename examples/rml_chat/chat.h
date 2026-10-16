#ifndef EXAMPLES_RML_CHAT_CHAT_H_
#define EXAMPLES_RML_CHAT_CHAT_H_

// The logic behind rml-chat: load a model with its tokenizer and prompt
// format, then hold a conversation one user message at a time.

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

struct ChatOptions {
  llm::SamplerConfig sampler;
  std::int64_t context_size = 4096;
  DType kv_dtype = DType::kF16;
  std::int64_t max_new_tokens = 512;
  std::string system_prompt;
};

class Chat {
 public:
  // `model` must outlive the chat.
  static Expected<Chat> Create(ChatModel& model, const ChatOptions& options);

  // Adds a user message and generates the reply, streaming its text through
  // `on_text` as it decodes. Returns the reply. On error the conversation is
  // left as it was.
  Expected<std::string> Send(std::string_view message,
                             const std::function<void(std::string_view)>& on_text);

  const std::vector<llm::ChatMessage>& messages() const { return messages_; }
  const llm::GenerationStats& stats() const { return session_.stats(); }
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
