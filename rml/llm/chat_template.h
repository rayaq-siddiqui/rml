#ifndef RML_LLM_CHAT_TEMPLATE_H_
#define RML_LLM_CHAT_TEMPLATE_H_

// Laying out a conversation the way a chat model was fine-tuned to read it.
// https://rayaq.ca/ml-models/fine-tuning
//
// A model's tokenizer config ships its prompt format as a Jinja template.
// Rather than run Jinja, this recognizes the few formats current open models
// use and writes them directly:
//
//   kChatMl   Qwen, SmolLM:   <|im_start|>user\nHi<|im_end|>\n
//   kLlama3   Llama 3:        <|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>
//   kZephyr   TinyLlama:      <|user|>\nHi</s>\n
//   kTulu     OLMo, OLMoE:    <|user|>\nHi\n<|assistant|>\nreply<|endoftext|>\n
//   kMistral  Mistral:        [INST] Hi [/INST]reply</s>
//   kLlama2   Llama 2:        [INST] <<SYS>>\nsys\n<</SYS>>\n\nHi [/INST] reply </s>
//   kGemma    Gemma:          <start_of_turn>user\nsys\n\nHi<end_of_turn>\n<start_of_turn>model\n
//
// The output leaves out the leading BOS token, which the tokenizer adds, and
// the default system prompts and dates some templates inject.

#include <span>
#include <string>
#include <string_view>

#include "rml/core/status.h"

namespace rml::llm {

enum class ChatFormat { kChatMl, kLlama3, kZephyr, kTulu, kMistral, kLlama2, kGemma };

struct ChatMessage {
  std::string role;  // "system", "user" or "assistant".
  std::string content;
};

// Recognizes a format by name ("chatml", "llama3", "zephyr", "tulu",
// "mistral", "llama2", "gemma") or by the markers in a Jinja chat template; kUnsupported
// otherwise.
Expected<ChatFormat> DetectChatFormat(std::string_view name_or_template);

// The name DetectChatFormat recognizes for `format`.
std::string_view ChatFormatName(ChatFormat format);

// The prompt text for `messages`. With `add_generation_prompt` it ends where
// the assistant's reply begins. kInvalidArgument for an unknown role, or for
// [INST] formats, a system message anywhere but first or turns that do not
// alternate user, assistant.
Expected<std::string> FormatChat(ChatFormat format, std::span<const ChatMessage> messages,
                                 bool add_generation_prompt = true);

}  // namespace rml::llm

#endif  // RML_LLM_CHAT_TEMPLATE_H_
