#include "examples/ask_file/ask_file.h"

#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "examples/rml_chat/chat.h"
#include "rml/core/status.h"
#include "rml/llm/chat_template.h"
#include "rml/llm/generation.h"
#include "rml/llm/sampler.h"
#include "rml/llm/tokenizer.h"

namespace rml::examples {

Expected<std::string> ReadTextFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return NotFoundError("cannot open " + path);
  std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  if (text.empty()) return InvalidArgumentError(path + " is empty");
  return text;
}

FileReader::FileReader(chat::ChatModel& model, std::string_view document, const AskOptions& options,
                       llm::Session session)
    : model_(&model),
      instructions_("Answer from the document below. If it does not say, say so.\n\n" +
                    std::string(document)),
      max_new_tokens_(options.max_new_tokens),
      session_(std::move(session)) {}

Expected<FileReader> FileReader::Create(chat::ChatModel& model, std::string_view document,
                                        const AskOptions& options) {
  llm::SamplerConfig greedy;
  greedy.temperature = 0.0f;
  RML_ASSIGN_OR_RETURN(
      llm::Session session,
      llm::Session::Create(model.model, greedy, options.context_size, model.stop_ids));
  return FileReader(model, document, options, std::move(session));
}

Expected<std::string> FileReader::Ask(std::string_view question,
                                      const std::function<void(std::string_view)>& on_text) {
  const std::vector<llm::ChatMessage> messages = {{"system", instructions_},
                                                  {"user", std::string(question)}};
  RML_ASSIGN_OR_RETURN(const std::string prompt, llm::FormatChat(model_->format, messages));
  const llm::Tokenizer& tokenizer = model_->tokenizer;
  const std::vector<llm::TokenId> ids = tokenizer.Encode(prompt);
  std::string answer;
  const auto on_token = [&](llm::TokenId token) {
    if (token < tokenizer.vocab_size() && tokenizer.TypeOf(token) != llm::TokenType::kControl) {
      const std::string& bytes = tokenizer.TokenBytes(token);
      answer += bytes;
      on_text(bytes);
    }
    return true;
  };
  RML_RETURN_IF_ERROR(session_.Generate(ids, max_new_tokens_, on_token).status());
  return answer;
}

}  // namespace rml::examples
