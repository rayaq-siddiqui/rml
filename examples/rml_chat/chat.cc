#include "examples/rml_chat/chat.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "rml/core/status.h"
#include "rml/io/gguf.h"
#include "rml/io/mapped_file.h"
#include "rml/llm/chat_template.h"
#include "rml/llm/config.h"
#include "rml/llm/decoder.h"
#include "rml/llm/generation.h"
#include "rml/llm/gguf_tokenizer.h"
#include "rml/llm/hf_tokenizer.h"
#include "rml/llm/prefix_store.h"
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

// Maps a file's pages while its tokenizer is being built.
class BackgroundPopulate {
 public:
  explicit BackgroundPopulate(std::shared_ptr<const io::MappedFile> file) : file_(std::move(file)) {
    for (std::thread& thread : threads_) {
      thread = std::thread([this] { file_->Populate(next_); });
    }
  }
  ~BackgroundPopulate() {
    next_ = file_->size();
    for (std::thread& thread : threads_) thread.join();
  }
  BackgroundPopulate(const BackgroundPopulate&) = delete;
  BackgroundPopulate& operator=(const BackgroundPopulate&) = delete;

 private:
  std::shared_ptr<const io::MappedFile> file_;
  std::atomic<std::size_t> next_{0};
  std::array<std::thread, 3> threads_;
};

// FNV-1a over the token table, each token ended by a byte no UTF-8 text has.
std::uint64_t VocabularyHash(const io::GgufReader& gguf) {
  const auto found = gguf.metadata().find("tokenizer.ggml.tokens");
  if (found == gguf.metadata().end()) return 0;
  std::uint64_t hash = 0xcbf29ce484222325ULL;
  const auto add = [&hash](unsigned char byte) { hash = (hash ^ byte) * 0x100000001b3ULL; };
  for (const std::string& token : found->second.strings) {
    for (const char c : token) add(static_cast<unsigned char>(c));
    add(0xFF);
  }
  return hash;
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
  const BackgroundPopulate populate(gguf.file());
  RML_ASSIGN_OR_RETURN(llm::Tokenizer tokenizer, llm::LoadGgufTokenizer(gguf));
  const std::uint64_t vocabulary = VocabularyHash(gguf);
  std::optional<std::string> chat_template;
  if (Expected<std::string> found = gguf.GetString("tokenizer.chat_template")) {
    chat_template = *std::move(found);
  }
  RML_ASSIGN_OR_RETURN(llm::ChatFormat chat_format, ResolveFormat(format, chat_template));
  RML_ASSIGN_OR_RETURN(llm::DecoderLM model, llm::DecoderLM::FromGguf(std::move(gguf)));
  std::vector<llm::TokenId> stop_ids = StopIds(model.config(), tokenizer, chat_format);
  return ChatModel{std::move(model), std::move(tokenizer), chat_format, std::move(stop_ids),
                   vocabulary};
}

std::optional<llm::DecoderLM> FindDraftModel(const std::string& path, std::uint64_t vocabulary) {
  namespace fs = std::filesystem;
  constexpr std::uintmax_t kMinSizeRatio = 4;
  std::error_code error;
  if (vocabulary == 0 || !fs::is_regular_file(path, error)) return std::nullopt;
  const std::uintmax_t size = fs::file_size(path, error);
  std::vector<std::pair<std::uintmax_t, std::string>> candidates;
  const fs::path directory = fs::absolute(path, error).parent_path();
  for (fs::directory_iterator it(directory, error), end; !error && it != end; it.increment(error)) {
    std::error_code ignored;
    const std::uintmax_t bytes = fs::file_size(it->path(), ignored);
    if (!ignored && it->path().extension() == ".gguf" && bytes <= size / kMinSizeRatio) {
      candidates.emplace_back(bytes, it->path().string());
    }
  }
  std::sort(candidates.begin(), candidates.end());
  for (const auto& [bytes, candidate] : candidates) {
    Expected<io::GgufReader> gguf = io::GgufReader::Open(candidate);
    if (!gguf.has_value() || VocabularyHash(*gguf) != vocabulary) continue;
    Expected<llm::DecoderLM> draft = llm::DecoderLM::FromGguf(*std::move(gguf));
    if (draft.has_value()) return *std::move(draft);
  }
  return std::nullopt;
}

Expected<Chat> Chat::Create(ChatModel& model, const ChatOptions& options, ChatModel* draft) {
  if (model.tokenizer.vocab_size() > model.model.config().vocab_size) {
    return InvalidArgumentError("chat: the tokenizer has more tokens than the model");
  }
  if (options.max_new_tokens <= 0) {
    return InvalidArgumentError("chat: max_new_tokens must be positive");
  }
  llm::SpeculationConfig speculation{options.num_draft, options.find_draft};
  if (draft != nullptr) {
    if (!SameVocabulary(model.tokenizer, draft->tokenizer)) {
      return InvalidArgumentError("chat: the draft model's tokenizer differs from the model's");
    }
    speculation.draft_model = [draft] { return &draft->model; };
  }
  RML_ASSIGN_OR_RETURN(
      llm::Session session,
      llm::Session::Create(model.model, options.sampler, options.context_size, model.stop_ids,
                           options.kv_dtype, std::move(speculation)));
  std::optional<llm::PrefixStore> store;
  if (!options.cache_directory.empty()) {
    RML_ASSIGN_OR_RETURN(
        store, llm::PrefixStore::Open(options.cache_directory, model.model.Fingerprint()));
  }
  return Chat(model, options, std::move(session), std::move(store));
}

Chat::Chat(ChatModel& model, const ChatOptions& options, llm::Session session,
           std::optional<llm::PrefixStore> store)
    : model_(&model), options_(options), session_(std::move(session)), store_(std::move(store)) {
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
  cache_status_ = store_ ? session_.Restore(ids, *store_) : OkStatus();
  RML_RETURN_IF_ERROR(session_.Generate(ids, options_.max_new_tokens, on_token).status());
  if (store_) {
    const Status saved = session_.Save(*store_);
    if (cache_status_.ok()) cache_status_ = saved;
  }
  next.push_back({"assistant", text});
  messages_ = std::move(next);
  return text;
}

}  // namespace rml::chat
