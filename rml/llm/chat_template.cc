#include "rml/llm/chat_template.h"

#include <cstddef>
#include <span>
#include <string>
#include <string_view>

#include "rml/core/status.h"

namespace rml::llm {
namespace {

bool Contains(std::string_view text, std::string_view marker) {
  return text.find(marker) != std::string_view::npos;
}

std::string_view Trim(std::string_view text) {
  constexpr std::string_view kSpace = " \t\n\r";
  const std::size_t begin = text.find_first_not_of(kSpace);
  if (begin == std::string_view::npos) {
    return {};
  }
  return text.substr(begin, text.find_last_not_of(kSpace) - begin + 1);
}

Status CheckRoles(std::span<const ChatMessage> messages) {
  for (const ChatMessage& message : messages) {
    if (message.role != "system" && message.role != "user" && message.role != "assistant") {
      return InvalidArgumentError("chat: unknown role \"" + message.role + "\"");
    }
  }
  return OkStatus();
}

std::string Tagged(std::span<const ChatMessage> messages, bool add_generation_prompt,
                   std::string_view open, std::string_view after_role, std::string_view close,
                   bool trim) {
  std::string out;
  for (const ChatMessage& message : messages) {
    out.append(open).append(message.role).append(after_role);
    out.append(trim ? Trim(message.content) : std::string_view(message.content));
    out.append(close);
  }
  if (add_generation_prompt) {
    out.append(open).append("assistant").append(after_role);
  }
  return out;
}

// Like Zephyr, but only the assistant's turns end with the end-of-text token.
std::string Tulu(std::span<const ChatMessage> messages, bool add_generation_prompt) {
  // OLMo's tokenizer adds no beginning-of-sequence token, so its template
  // writes one.
  std::string out = "<|endoftext|>";
  for (const ChatMessage& message : messages) {
    out.append("<|").append(message.role).append("|>\n").append(message.content);
    out.append(message.role == "assistant" ? "<|endoftext|>\n" : "\n");
  }
  if (add_generation_prompt) {
    out.append("<|assistant|>\n");
  }
  return out;
}

// [INST] and Gemma formats: an optional system message, then user and
// assistant turns in alternation. Returns the system text and the turns after
// it.
Expected<std::span<const ChatMessage>> AlternatingTurns(std::span<const ChatMessage> messages,
                                                        std::string_view& system) {
  if (!messages.empty() && messages.front().role == "system") {
    system = messages.front().content;
    messages = messages.subspan(1);
  }
  for (std::size_t i = 0; i < messages.size(); ++i) {
    const char* expected = i % 2 == 0 ? "user" : "assistant";
    if (messages[i].role != expected) {
      return InvalidArgumentError(std::string("chat: this format needs alternating user and ") +
                                  "assistant turns after an optional first system message");
    }
  }
  return messages;
}

Expected<std::string> Mistral(std::span<const ChatMessage> messages) {
  std::string_view system;
  RML_ASSIGN_OR_RETURN(std::span<const ChatMessage> turns, AlternatingTurns(messages, system));
  std::string out;
  for (std::size_t i = 0; i < turns.size(); ++i) {
    if (i % 2 == 1) {
      out.append(turns[i].content).append("</s>");
      continue;
    }
    out.append("[INST] ");
    if (i == 0 && !system.empty()) {
      out.append(system).append("\n\n");
    }
    out.append(turns[i].content).append(" [/INST]");
  }
  return out;
}

Expected<std::string> Llama2(std::span<const ChatMessage> messages) {
  std::string_view system;
  RML_ASSIGN_OR_RETURN(std::span<const ChatMessage> turns, AlternatingTurns(messages, system));
  std::string out;
  for (std::size_t i = 0; i < turns.size(); ++i) {
    if (i % 2 == 1) {
      out.append(" ").append(Trim(turns[i].content)).append(" </s>");
      continue;
    }
    if (i > 0) {
      out.append("<s>");
    }
    out.append("[INST] ");
    if (i == 0 && !system.empty()) {
      out.append("<<SYS>>\n").append(Trim(system)).append("\n<</SYS>>\n\n");
    }
    out.append(Trim(turns[i].content)).append(" [/INST]");
  }
  return out;
}

// Gemma has no system role: the system text opens the first user turn.
Expected<std::string> Gemma(std::span<const ChatMessage> messages, bool add_generation_prompt) {
  std::string_view system;
  RML_ASSIGN_OR_RETURN(std::span<const ChatMessage> turns, AlternatingTurns(messages, system));
  std::string out;
  for (std::size_t i = 0; i < turns.size(); ++i) {
    out.append("<start_of_turn>").append(i % 2 == 0 ? "user" : "model").append("\n");
    if (i == 0 && !system.empty()) {
      out.append(system).append("\n\n");
    }
    out.append(Trim(turns[i].content)).append("<end_of_turn>\n");
  }
  if (add_generation_prompt) {
    out.append("<start_of_turn>model\n");
  }
  return out;
}

}  // namespace

std::string_view ChatFormatName(ChatFormat format) {
  switch (format) {
    case ChatFormat::kChatMl:
      return "chatml";
    case ChatFormat::kLlama3:
      return "llama3";
    case ChatFormat::kZephyr:
      return "zephyr";
    case ChatFormat::kTulu:
      return "tulu";
    case ChatFormat::kMistral:
      return "mistral";
    case ChatFormat::kLlama2:
      return "llama2";
    case ChatFormat::kGemma:
      return "gemma";
  }
  return "";
}

Expected<ChatFormat> DetectChatFormat(std::string_view name_or_template) {
  const std::string_view text = name_or_template;
  if (text == "chatml" || Contains(text, "<|im_start|>")) {
    return ChatFormat::kChatMl;
  }
  if (text == "llama3" || Contains(text, "<|start_header_id|>")) {
    return ChatFormat::kLlama3;
  }
  // Zephyr ends every turn with the end-of-sequence token, Tulu only the
  // assistant's.
  if (text == "tulu" || Contains(text, "'<|user|>\n' + message['content'] }}")) {
    return ChatFormat::kTulu;
  }
  if (text == "zephyr" || Contains(text, "<|user|>")) {
    return ChatFormat::kZephyr;
  }
  if (text == "llama2" || Contains(text, "<<SYS>>")) {
    return ChatFormat::kLlama2;
  }
  if (text == "gemma" || Contains(text, "<start_of_turn>")) {
    return ChatFormat::kGemma;
  }
  if (text == "mistral" || Contains(text, "[INST]")) {
    return ChatFormat::kMistral;
  }
  return UnsupportedError("chat: unrecognized chat template");
}

Expected<std::string> FormatChat(ChatFormat format, std::span<const ChatMessage> messages,
                                 bool add_generation_prompt) {
  RML_RETURN_IF_ERROR(CheckRoles(messages));
  switch (format) {
    case ChatFormat::kChatMl:
      return Tagged(messages, add_generation_prompt, "<|im_start|>", "\n", "<|im_end|>\n",
                    /*trim=*/false);
    case ChatFormat::kLlama3:
      return Tagged(messages, add_generation_prompt, "<|start_header_id|>", "<|end_header_id|>\n\n",
                    "<|eot_id|>", /*trim=*/true);
    case ChatFormat::kZephyr:
      return Tagged(messages, add_generation_prompt, "<|", "|>\n", "</s>\n", /*trim=*/false);
    case ChatFormat::kTulu:
      return Tulu(messages, add_generation_prompt);
    case ChatFormat::kMistral:
      return Mistral(messages);
    case ChatFormat::kLlama2:
      return Llama2(messages);
    case ChatFormat::kGemma:
      return Gemma(messages, add_generation_prompt);
  }
  return InvalidArgumentError("chat: unknown format");
}

}  // namespace rml::llm
