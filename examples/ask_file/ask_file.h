#ifndef EXAMPLES_ASK_FILE_ASK_FILE_H_
#define EXAMPLES_ASK_FILE_ASK_FILE_H_

// Questions about one document, answered by a local chat model.

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

#include "examples/rml_chat/chat.h"
#include "rml/core/status.h"
#include "rml/llm/generation.h"

namespace rml::examples {

// NotFound if the file cannot be opened, InvalidArgument if it is empty.
Expected<std::string> ReadTextFile(const std::string& path);

struct AskOptions {
  std::int64_t context_size = 8192;
  std::int64_t max_new_tokens = 256;
};

class FileReader {
 public:
  // `model` must outlive the reader.
  static Expected<FileReader> Create(chat::ChatModel& model, std::string_view document,
                                     const AskOptions& options);

  // Answers greedily, so the same question gets the same answer. Each question
  // stands alone: it sees the document but not earlier questions. OutOfRange
  // if the document and question do not fit the context.
  Expected<std::string> Ask(std::string_view question,
                            const std::function<void(std::string_view)>& on_text);

  const llm::GenerationStats& stats() const { return session_.stats(); }

 private:
  FileReader(chat::ChatModel& model, std::string_view document, const AskOptions& options,
             llm::Session session);

  chat::ChatModel* model_;
  std::string instructions_;
  std::int64_t max_new_tokens_;
  llm::Session session_;
};

}  // namespace rml::examples

#endif  // EXAMPLES_ASK_FILE_ASK_FILE_H_
