#include "examples/ask_file/ask_file.h"

#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "examples/rml_chat/chat.h"
#include "gtest/gtest.h"
#include "rml/core/check.h"
#include "rml/core/status.h"
#include "rml/llm/chat_template.h"
#include "rml/llm/decoder.h"
#include "rml/llm/tokenizer.h"

namespace rml::examples {
namespace {

// The 64-token toy model with one token per lower-case letter.
chat::ChatModel ToyModel() {
  llm::TokenizerSpec spec;
  spec.kind = llm::TokenizerKind::kSentencePieceBpe;
  spec.byte_fallback = false;
  spec.add_space_prefix = false;
  spec.unk_id = 0;
  spec.bos_id = 1;
  spec.eos_ids = {2};
  spec.tokens = {"<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "\xe2\x96\x81", "\n"};
  spec.types = {llm::TokenType::kUnknown, llm::TokenType::kControl, llm::TokenType::kControl,
                llm::TokenType::kControl, llm::TokenType::kControl, llm::TokenType::kNormal,
                llm::TokenType::kNormal};
  for (char c = 'a'; c <= 'z'; ++c) {
    spec.tokens.emplace_back(1, c);
    spec.types.push_back(llm::TokenType::kNormal);
  }
  while (spec.tokens.size() < 64) {
    spec.tokens.push_back("<unused" + std::to_string(spec.tokens.size()) + ">");
    spec.types.push_back(llm::TokenType::kUnused);
  }
  spec.scores.assign(spec.tokens.size(), 0.0f);
  Expected<llm::Tokenizer> tokenizer = llm::Tokenizer::Create(std::move(spec));
  RML_CHECK(tokenizer.has_value());
  Expected<llm::DecoderLM> model = llm::DecoderLM::Load("rml/llm/testdata/models/qwen2.gguf");
  RML_CHECK(model.has_value());
  model->set_thread_pool(nullptr);
  return {*std::move(model), *std::move(tokenizer), llm::ChatFormat::kChatMl, {2}};
}

AskOptions ShortAnswers() {
  AskOptions options;
  options.context_size = 256;
  options.max_new_tokens = 6;
  return options;
}

void Ignore(std::string_view) {}

TEST(FileReaderTest, LaterQuestionsReuseTheDocument) {
  chat::ChatModel model = ToyModel();
  Expected<FileReader> reader = FileReader::Create(model, "the cat sat on the mat", ShortAnswers());
  ASSERT_TRUE(reader.has_value());
  ASSERT_TRUE(reader->Ask("who sat", Ignore).has_value());
  EXPECT_EQ(reader->stats().reused_tokens, 0);
  const auto first = reader->stats().prompt_tokens;
  ASSERT_TRUE(reader->Ask("on what", Ignore).has_value());
  EXPECT_GT(reader->stats().reused_tokens, first / 2);
  EXPECT_LT(reader->stats().prompt_tokens, first / 2);
}

TEST(FileReaderTest, AnAnswerDoesNotDependOnEarlierQuestions) {
  chat::ChatModel model = ToyModel();
  Expected<FileReader> busy = FileReader::Create(model, "the cat sat", ShortAnswers());
  Expected<FileReader> fresh = FileReader::Create(model, "the cat sat", ShortAnswers());
  ASSERT_TRUE(busy.has_value() && fresh.has_value());
  ASSERT_TRUE(busy->Ask("who sat", Ignore).has_value());
  std::string streamed;
  const Expected<std::string> a =
      busy->Ask("where", [&](std::string_view text) { streamed += text; });
  const Expected<std::string> b = fresh->Ask("where", Ignore);
  ASSERT_TRUE(a.has_value() && b.has_value());
  EXPECT_EQ(*a, *b);
  EXPECT_EQ(*a, streamed);
}

TEST(FileReaderTest, ReportsADocumentThatDoesNotFit) {
  chat::ChatModel model = ToyModel();
  Expected<FileReader> reader = FileReader::Create(model, std::string(1000, 'a'), ShortAnswers());
  ASSERT_TRUE(reader.has_value());
  EXPECT_EQ(reader->Ask("why", Ignore).status().code(), StatusCode::kOutOfRange);
}

TEST(ReadTextFileTest, ReadsBytesAndReportsMissingAndEmptyFiles) {
  const char* dir = std::getenv("TEST_TMPDIR");
  const std::string path = std::string(dir != nullptr ? dir : "/tmp") + "/note.txt";
  std::ofstream(path) << "one\ntwo";
  EXPECT_EQ(*ReadTextFile(path), "one\ntwo");
  std::ofstream(path, std::ios::trunc).flush();
  EXPECT_EQ(ReadTextFile(path).status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(ReadTextFile(path + ".missing").status().code(), StatusCode::kNotFound);
}

}  // namespace
}  // namespace rml::examples
