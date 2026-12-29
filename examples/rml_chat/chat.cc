#include "examples/rml_chat/chat.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "nlohmann/json.hpp"
#include "rml/core/status.h"
#include "rml/io/gguf.h"
#include "rml/llm/chat_template.h"
#include "rml/llm/config.h"
#include "rml/llm/decoder.h"
#include "rml/llm/generation.h"
#include "rml/llm/gguf_tokenizer.h"
#include "rml/llm/hf_tokenizer.h"
#include "rml/llm/speculative.h"
#include "rml/llm/tokenizer.h"

namespace rml::chat {
namespace {

// tokenizer_config.json's chat_template: a string, or a list of named
// templates of which "default" is the one to use.
std::optional<std::string> HfChatTemplate(const std::string& directory) {
  std::ifstream in(directory + "/tokenizer_config.json");
  if (!in) {
    return std::nullopt;
  }
  const nlohmann::json config = nlohmann::json::parse(in, nullptr, /*allow_exceptions=*/false);
  if (!config.is_object() || !config.contains("chat_template")) {
    return std::nullopt;
  }
  const nlohmann::json& chat_template = config["chat_template"];
  if (chat_template.is_string()) {
    return chat_template.get<std::string>();
  }
  if (chat_template.is_array()) {
    for (const nlohmann::json& entry : chat_template) {
      if (entry.is_object() && entry.contains("name") && entry["name"] == "default" &&
          entry.contains("template") && entry["template"].is_string()) {
        return entry["template"].get<std::string>();
      }
    }
  }
  return std::nullopt;
}

Expected<llm::ChatFormat> ResolveFormat(const std::optional<std::string>& requested,
                                        const std::optional<std::string>& chat_template) {
  if (requested) {
    return llm::DetectChatFormat(*requested);
  }
  if (!chat_template) {
    return UnsupportedError("the model has no chat template; pass a format");
  }
  return llm::DetectChatFormat(*chat_template);
}

bool SameVocabulary(const llm::Tokenizer& a, const llm::Tokenizer& b) {
  if (a.vocab_size() != b.vocab_size()) {
    return false;
  }
  for (llm::TokenId id = 0; id < a.vocab_size(); ++id) {
    if (a.TokenBytes(id) != b.TokenBytes(id)) {
      return false;
    }
  }
  return true;
}

double SecondsBetween(std::chrono::steady_clock::time_point start,
                      std::chrono::steady_clock::time_point end) {
  return std::chrono::duration<double>(end - start).count();
}

}  // namespace

std::vector<llm::TokenId> StopIds(const llm::ModelConfig& config, const llm::Tokenizer& tokenizer,
                                  llm::ChatFormat format) {
  std::vector<llm::TokenId> ids = tokenizer.eos_ids();
  for (std::int64_t id : config.eos_token_ids) {
    ids.push_back(static_cast<llm::TokenId>(id));
  }
  std::string_view terminator;
  switch (format) {
    case llm::ChatFormat::kChatMl:
      terminator = "<|im_end|>";
      break;
    case llm::ChatFormat::kLlama3:
      terminator = "<|eot_id|>";
      break;
    case llm::ChatFormat::kTulu:
      terminator = "<|endoftext|>";
      break;
    case llm::ChatFormat::kZephyr:
    case llm::ChatFormat::kMistral:
    case llm::ChatFormat::kLlama2:
      terminator = "</s>";
      break;
    case llm::ChatFormat::kGemma:
      terminator = "<end_of_turn>";
      break;
  }
  if (std::optional<llm::TokenId> id = tokenizer.FindToken(terminator)) {
    ids.push_back(*id);
  }
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  return ids;
}

Expected<ChatModel> LoadChatModel(const std::string& path,
                                  const std::optional<std::string>& format) {
  if (std::filesystem::is_directory(path)) {
    RML_ASSIGN_OR_RETURN(llm::DecoderLM model, llm::DecoderLM::FromHf(path));
    RML_ASSIGN_OR_RETURN(llm::Tokenizer tokenizer, llm::LoadHfTokenizer(path + "/tokenizer.json"));
    RML_ASSIGN_OR_RETURN(llm::ChatFormat chat_format, ResolveFormat(format, HfChatTemplate(path)));
    std::vector<llm::TokenId> stop_ids = StopIds(model.config(), tokenizer, chat_format);
    return ChatModel{std::move(model), std::move(tokenizer), chat_format, std::move(stop_ids)};
  }
  RML_ASSIGN_OR_RETURN(io::GgufReader gguf, io::GgufReader::Open(path));
  RML_ASSIGN_OR_RETURN(llm::Tokenizer tokenizer, llm::LoadGgufTokenizer(gguf));
  std::optional<std::string> chat_template;
  if (Expected<std::string> found = gguf.GetString("tokenizer.chat_template")) {
    chat_template = *std::move(found);
  }
  RML_ASSIGN_OR_RETURN(llm::ChatFormat chat_format, ResolveFormat(format, chat_template));
  RML_ASSIGN_OR_RETURN(llm::DecoderLM model, llm::DecoderLM::FromGguf(std::move(gguf)));
  std::vector<llm::TokenId> stop_ids = StopIds(model.config(), tokenizer, chat_format);
  return ChatModel{std::move(model), std::move(tokenizer), chat_format, std::move(stop_ids)};
}

Expected<Chat> Chat::Create(ChatModel& model, const ChatOptions& options, ChatModel* draft) {
  if (model.tokenizer.vocab_size() > model.model.config().vocab_size) {
    return InvalidArgumentError("chat: the tokenizer has more tokens than the model");
  }
  if (options.max_new_tokens <= 0) {
    return InvalidArgumentError("chat: max_new_tokens must be positive");
  }
  if (draft == nullptr) {
    RML_ASSIGN_OR_RETURN(llm::Session session,
                         llm::Session::Create(model.model, options.sampler, options.context_size,
                                              model.stop_ids, options.kv_dtype));
    return Chat(model, options, std::move(session));
  }
  if (!SameVocabulary(model.tokenizer, draft->tokenizer)) {
    return InvalidArgumentError("chat: the draft model's tokenizer differs from the model's");
  }
  RML_ASSIGN_OR_RETURN(llm::SpeculativeSession session,
                       llm::SpeculativeSession::Create(model.model, draft->model, options.sampler,
                                                       options.context_size, options.num_draft,
                                                       model.stop_ids, options.kv_dtype));
  return Chat(model, options, std::move(session));
}

Chat::Chat(ChatModel& model, const ChatOptions& options, AnySession session)
    : model_(&model), options_(options), session_(std::move(session)) {
  Reset();
}

std::optional<llm::SpeculativeStats> Chat::speculative_stats() const {
  if (const auto* speculative = std::get_if<llm::SpeculativeSession>(&session_)) {
    return speculative->stats();
  }
  return std::nullopt;
}

void Chat::Reset() {
  std::visit([](auto& session) { session.Reset(); }, session_);
  stats_ = {};
  messages_.clear();
  if (!options_.system_prompt.empty()) {
    messages_.push_back({"system", options_.system_prompt});
  }
}

Expected<std::string> Chat::Send(std::string_view message,
                                 const std::function<void(std::string_view)>& on_text) {
  std::vector<llm::ChatMessage> next = messages_;
  next.push_back({"user", std::string(message)});
  RML_ASSIGN_OR_RETURN(std::string prompt, llm::FormatChat(model_->format, next));
  const std::vector<llm::TokenId> ids = model_->tokenizer.Encode(prompt);

  const llm::Tokenizer& tokenizer = model_->tokenizer;
  std::string text;
  const auto start = std::chrono::steady_clock::now();
  std::chrono::steady_clock::time_point first_token;
  std::int64_t generated = 0;
  const auto on_token = [&](llm::TokenId token) {
    if (generated++ == 0) {
      first_token = std::chrono::steady_clock::now();
    }
    if (token < tokenizer.vocab_size() && tokenizer.TypeOf(token) != llm::TokenType::kControl) {
      const std::string& bytes = tokenizer.TokenBytes(token);
      text += bytes;
      on_text(bytes);
    }
    return true;
  };
  RML_RETURN_IF_ERROR(std::visit(
      [&](auto& session) {
        return session.Generate(ids, options_.max_new_tokens, on_token).status();
      },
      session_));
  if (const auto* plain = std::get_if<llm::Session>(&session_)) {
    stats_ = plain->stats();
  } else {
    const auto end = std::chrono::steady_clock::now();
    stats_ = {};
    stats_.prompt_tokens = static_cast<std::int64_t>(ids.size());
    stats_.generated_tokens = generated;
    if (generated > 0) {
      stats_.prefill_seconds = SecondsBetween(start, first_token);
      stats_.decode_seconds = SecondsBetween(first_token, end);
    }
  }
  next.push_back({"assistant", text});
  messages_ = std::move(next);
  return text;
}

}  // namespace rml::chat
