#include "examples/rml_chat/chat.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "rml/core/hash.h"
#include "rml/core/status.h"
#include "rml/io/gguf.h"
#include "rml/llm/chat_template.h"
#include "rml/llm/config.h"
#include "rml/llm/decoder.h"
#include "rml/llm/generation.h"
#include "rml/llm/gguf_tokenizer.h"
#include "rml/llm/hf_tokenizer.h"
#include "rml/llm/prompt_cache.h"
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
      if (entry.value("name", "") == "default" && entry.contains("template") &&
          entry["template"].is_string()) {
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

// The model file's version, so that a changed file never meets old cache
// entries even if the weights the fingerprint samples are the same.
std::uint64_t FileVersion(const std::string& path) {
  std::uint64_t version = 0;
  const auto add = [&version](const std::filesystem::path& file) {
    std::error_code error;
    const auto size = std::filesystem::file_size(file, error);
    const auto time = std::filesystem::last_write_time(file, error).time_since_epoch().count();
    version = HashCombine(HashCombine(version, size), static_cast<std::uint64_t>(time));
  };
  if (!std::filesystem::is_directory(path)) {
    add(path);
    return version;
  }
  std::vector<std::filesystem::path> files;
  for (const auto& entry : std::filesystem::directory_iterator(path)) files.push_back(entry.path());
  std::sort(files.begin(), files.end());
  for (const auto& file : files) add(file);
  return version;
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
    return ChatModel{path, std::move(model), std::move(tokenizer), chat_format,
                     std::move(stop_ids)};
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
  return ChatModel{path, std::move(model), std::move(tokenizer), chat_format, std::move(stop_ids)};
}

bool SameTokens(const std::vector<std::string_view>& tokens, const llm::Tokenizer& tokenizer) {
  if (tokens.size() != static_cast<std::size_t>(tokenizer.vocab_size())) return false;
  for (std::size_t id = 0; id < tokens.size(); ++id) {
    if (tokens[id] != tokenizer.TokenText(static_cast<llm::TokenId>(id))) return false;
  }
  return true;
}

Expected<llm::DecoderLM> LoadDraftModel(const std::string& path, const ChatModel& target) {
  const Status differs =
      InvalidArgumentError("chat: the draft model's tokenizer differs from the model's");
  const llm::Tokenizer& tokenizer = target.tokenizer;
  if (std::filesystem::is_directory(path)) {
    RML_ASSIGN_OR_RETURN(const llm::Tokenizer other,
                         llm::LoadHfTokenizer(path + "/tokenizer.json"));
    if (other.vocab_size() != tokenizer.vocab_size()) return differs;
    for (llm::TokenId id = 0; id < other.vocab_size(); ++id) {
      if (other.TokenBytes(id) != tokenizer.TokenBytes(id)) return differs;
    }
    return llm::DecoderLM::FromHf(path);
  }
  RML_ASSIGN_OR_RETURN(io::GgufReader gguf, io::GgufReader::Open(path));
  RML_ASSIGN_OR_RETURN(const std::vector<std::string_view> tokens,
                       gguf.GetStringViews("tokenizer.ggml.tokens"));
  if (!SameTokens(tokens, tokenizer)) return differs;
  return llm::DecoderLM::FromGguf(std::move(gguf));
}

bool DraftIsWorthwhile(const llm::DecoderLM& model, const llm::DecoderLM& draft) {
  return 3 * llm::ParameterCount(draft.config()) <= llm::ParameterCount(model.config());
}

Expected<Chat> Chat::Create(ChatModel& model, const ChatOptions& options, llm::DecoderLM* draft) {
  if (model.tokenizer.vocab_size() > model.model.config().vocab_size) {
    return InvalidArgumentError("chat: the tokenizer has more tokens than the model");
  }
  if (options.max_new_tokens <= 0) {
    return InvalidArgumentError("chat: max_new_tokens must be positive");
  }
  RML_ASSIGN_OR_RETURN(llm::Session session,
                       llm::Session::Create(model.model, options.sampler, options.context_size,
                                            model.stop_ids, options.kv_dtype));
  session.set_lookup(options.lookup);
  if (draft != nullptr) {
    RML_RETURN_IF_ERROR(session.SetDraftModel(*draft, options.num_draft, options.kv_dtype));
  }
  if (!options.prompt_cache_directory.empty()) {
    const std::uint64_t id = HashCombine(model.model.Fingerprint(), FileVersion(model.path));
    RML_ASSIGN_OR_RETURN(
        llm::PromptCache cache,
        llm::PromptCache::Open({options.prompt_cache_directory, options.prompt_cache_bytes}, id));
    session.set_prompt_cache(std::move(cache));
  }
  return Chat(model, options, std::move(session));
}

Chat::Chat(ChatModel& model, const ChatOptions& options, llm::Session session)
    : model_(&model), options_(options), session_(std::move(session)) {
  Reset();
}

void Chat::Reset() {
  session_.Reset();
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
  const auto on_token = [&](llm::TokenId token) {
    if (token < tokenizer.vocab_size() && tokenizer.TypeOf(token) != llm::TokenType::kControl) {
      const std::string& bytes = tokenizer.TokenBytes(token);
      text += bytes;
      on_text(bytes);
    }
    return true;
  };
  RML_RETURN_IF_ERROR(session_.Generate(ids, options_.max_new_tokens, on_token).status());
  next.push_back({"assistant", text});
  messages_ = std::move(next);
  return text;
}

}  // namespace rml::chat
