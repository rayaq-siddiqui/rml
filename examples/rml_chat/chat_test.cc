#include "examples/rml_chat/chat.h"

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/check.h"
#include "rml/core/status.h"
#include "rml/llm/chat_template.h"
#include "rml/llm/config.h"
#include "rml/llm/decoder.h"
#include "rml/llm/sampler.h"
#include "rml/llm/tokenizer.h"

namespace rml::chat {
namespace {

constexpr char kModel[] = "rml/llm/testdata/models/qwen2.gguf";

// A SentencePiece vocabulary of the toy model's 64 ids: specials, "▁", the
// letters and newline, then unused padding.
llm::Tokenizer ToyTokenizer() {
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
  return *std::move(tokenizer);
}

ChatModel ToyModel(const char* path = kModel) {
  Expected<llm::DecoderLM> model = llm::DecoderLM::Load(path);
  RML_CHECK(model.has_value());
  model->set_thread_pool(nullptr);
  llm::Tokenizer tokenizer = ToyTokenizer();
  std::vector<llm::TokenId> stop_ids =
      StopIds(model->config(), tokenizer, llm::ChatFormat::kChatMl);
  return ChatModel{path, *std::move(model), std::move(tokenizer), llm::ChatFormat::kChatMl,
                   std::move(stop_ids)};
}

ChatOptions GreedyOptions() {
  ChatOptions options;
  options.sampler.temperature = 0.0f;
  options.context_size = 256;
  options.max_new_tokens = 8;
  options.system_prompt = "be brief";
  return options;
}

TEST(StopIdsTest, AddsTheFormatTerminator) {
  const llm::Tokenizer tokenizer = ToyTokenizer();
  const llm::ModelConfig config;
  EXPECT_EQ(StopIds(config, tokenizer, llm::ChatFormat::kChatMl),
            (std::vector<llm::TokenId>{2, 4}));
  EXPECT_EQ(StopIds(config, tokenizer, llm::ChatFormat::kZephyr), (std::vector<llm::TokenId>{2}));
  EXPECT_EQ(StopIds(config, tokenizer, llm::ChatFormat::kLlama3), (std::vector<llm::TokenId>{2}));
  EXPECT_EQ(StopIds(config, tokenizer, llm::ChatFormat::kGemma), (std::vector<llm::TokenId>{2}));
}

TEST(ChatTest, StreamsTheReply) {
  ChatModel model = ToyModel();
  Expected<Chat> chat = Chat::Create(model, GreedyOptions());
  ASSERT_TRUE(chat.has_value()) << chat.status().ToString();

  std::string streamed;
  Expected<std::string> reply =
      chat->Send("hello there", [&](std::string_view text) { streamed += text; });
  ASSERT_TRUE(reply.has_value()) << reply.status().ToString();
  EXPECT_EQ(*reply, streamed);
  ASSERT_EQ(chat->messages().size(), 3u);
  EXPECT_EQ(chat->messages()[0].role, "system");
  EXPECT_EQ(chat->messages()[1].content, "hello there");
  EXPECT_EQ(chat->messages()[2].role, "assistant");
  EXPECT_EQ(chat->messages()[2].content, *reply);
}

TEST(ChatTest, LaterTurnsReuseTheCache) {
  ChatModel model = ToyModel();
  Expected<Chat> chat = Chat::Create(model, GreedyOptions());
  ASSERT_TRUE(chat.has_value());
  const auto ignore = [](std::string_view) {};
  ASSERT_TRUE(chat->Send("hi", ignore).has_value());
  EXPECT_EQ(chat->stats().reused_tokens, 0);
  ASSERT_TRUE(chat->Send("again", ignore).has_value());
  EXPECT_GT(chat->stats().reused_tokens, 0);
  EXPECT_EQ(chat->messages().size(), 5u);
}

TEST(ChatTest, GreedyRepliesAreDeterministic) {
  ChatModel model = ToyModel();
  const auto ignore = [](std::string_view) {};
  Expected<Chat> first = Chat::Create(model, GreedyOptions());
  Expected<Chat> second = Chat::Create(model, GreedyOptions());
  ASSERT_TRUE(first.has_value() && second.has_value());
  Expected<std::string> a = first->Send("abc", ignore);
  Expected<std::string> b = second->Send("abc", ignore);
  ASSERT_TRUE(a.has_value() && b.has_value());
  EXPECT_EQ(*a, *b);
}

TEST(ChatTest, ResetKeepsTheSystemPrompt) {
  ChatModel model = ToyModel();
  Expected<Chat> chat = Chat::Create(model, GreedyOptions());
  ASSERT_TRUE(chat.has_value());
  ASSERT_TRUE(chat->Send("hi", [](std::string_view) {}).has_value());
  chat->Reset();
  ASSERT_EQ(chat->messages().size(), 1u);
  EXPECT_EQ(chat->messages()[0].content, "be brief");
  ASSERT_TRUE(chat->Send("hi", [](std::string_view) {}).has_value());
  EXPECT_EQ(chat->stats().reused_tokens, 0);
}

TEST(ChatTest, FailedTurnLeavesTheConversation) {
  ChatModel model = ToyModel();
  ChatOptions options = GreedyOptions();
  options.context_size = 16;
  Expected<Chat> chat = Chat::Create(model, options);
  ASSERT_TRUE(chat.has_value());
  EXPECT_FALSE(
      chat->Send("a very long message that cannot fit", [](std::string_view) {}).has_value());
  EXPECT_EQ(chat->messages().size(), 1u);
}

TEST(ChatTest, RejectsBadOptions) {
  ChatModel model = ToyModel();
  ChatOptions options = GreedyOptions();
  options.max_new_tokens = 0;
  EXPECT_FALSE(Chat::Create(model, options).has_value());
}

llm::DecoderLM ToyDraft(const std::string& path = "rml/llm/testdata/models/qwen2.gguf") {
  Expected<llm::DecoderLM> draft = llm::DecoderLM::Load(path);
  EXPECT_TRUE(draft.has_value()) << draft.status().ToString();
  return *std::move(draft);
}

TEST(GuessingChatTest, RepliesAreThoseOfTheModelAlone) {
  ChatModel model = ToyModel();
  llm::DecoderLM draft = ToyDraft("rml/llm/testdata/models/llama.gguf");
  const auto ignore = [](std::string_view) {};
  for (const float temperature : {0.0f, 0.8f}) {
    ChatOptions options = GreedyOptions();
    options.sampler.temperature = temperature;
    options.max_new_tokens = 24;
    ChatOptions no_guesses = options;
    no_guesses.lookup = false;
    Expected<Chat> plain = Chat::Create(model, no_guesses);
    Expected<Chat> lookup = Chat::Create(model, options);
    Expected<Chat> drafted = Chat::Create(model, options, &draft);
    ASSERT_TRUE(plain.has_value() && lookup.has_value() && drafted.has_value());
    for (std::string_view message : {"abc", "and again"}) {
      std::string streamed;
      Expected<std::string> expected = plain->Send(message, ignore);
      Expected<std::string> a = lookup->Send(message, ignore);
      Expected<std::string> b =
          drafted->Send(message, [&](std::string_view text) { streamed += text; });
      ASSERT_TRUE(expected.has_value() && a.has_value() && b.has_value());
      EXPECT_EQ(*a, *expected);
      EXPECT_EQ(*b, *expected);
      EXPECT_EQ(*b, streamed);
      EXPECT_EQ(plain->stats().drafted_tokens, 0);
      EXPECT_LE(lookup->stats().passes, plain->stats().passes);
    }
  }
}

TEST(GuessingChatTest, ADraftOfTheSameModelIsRight) {
  ChatModel model = ToyModel();
  llm::DecoderLM draft = ToyDraft();
  ChatOptions options = GreedyOptions();
  options.max_new_tokens = 16;
  options.lookup = false;
  Expected<Chat> chat = Chat::Create(model, options, &draft);
  ASSERT_TRUE(chat.has_value());
  ASSERT_TRUE(chat->Send("hi", [](std::string_view) {}).has_value());
  EXPECT_EQ(chat->stats().accepted_tokens, chat->stats().drafted_tokens);
}

TEST(GuessingChatTest, OnlyASmallerDraftIsWorthwhile) {
  ChatModel model = ToyModel();
  llm::DecoderLM draft = ToyDraft();
  EXPECT_FALSE(DraftIsWorthwhile(model.model, draft));
}

TEST(LoadDraftModelTest, RejectsAFileWithoutATokenizer) {
  const ChatModel model = ToyModel();
  EXPECT_FALSE(LoadDraftModel(kModel, model).has_value());
}

TEST(SameTokensTest, ComparesEverySpelling) {
  const llm::Tokenizer tokenizer = ToyTokenizer();
  std::vector<std::string_view> tokens;
  for (llm::TokenId id = 0; id < tokenizer.vocab_size(); ++id) {
    tokens.push_back(tokenizer.TokenText(id));
  }
  EXPECT_TRUE(SameTokens(tokens, tokenizer));
  tokens[9] = "other";
  EXPECT_FALSE(SameTokens(tokens, tokenizer));
  tokens.pop_back();
  EXPECT_FALSE(SameTokens(tokens, tokenizer));
}

// A second process, here a second Chat, runs only the new question.
TEST(PromptCacheChatTest, AnotherChatReusesTheDocument) {
  std::string directory = testing::TempDir() + "/chat_cache_XXXXXX";
  ASSERT_NE(::mkdtemp(directory.data()), nullptr);
  ChatModel model = ToyModel();
  ChatOptions options = GreedyOptions();
  options.context_size = 256;
  const auto ignore = [](std::string_view) {};
  const std::string document = "a b c d e f g h i j k l m n o p q r s t u v w x y z";
  Expected<Chat> plain = Chat::Create(model, options);
  ASSERT_TRUE(plain.has_value());
  Expected<std::string> expected = plain->Send(document + " two", ignore);
  options.prompt_cache_directory = directory;
  {
    Expected<Chat> first = Chat::Create(model, options);
    ASSERT_TRUE(first.has_value()) << first.status().ToString();
    ASSERT_TRUE(first->Send(document + " one", ignore).has_value());
    EXPECT_EQ(first->stats().reused_tokens, 0);
    EXPECT_TRUE(first->prompt_cache_status().ok());
  }
  Expected<Chat> second = Chat::Create(model, options);
  ASSERT_TRUE(second.has_value());
  Expected<std::string> reply = second->Send(document + " two", ignore);
  ASSERT_TRUE(reply.has_value() && expected.has_value());
  EXPECT_EQ(*reply, *expected);
  EXPECT_GT(second->stats().reused_tokens, 20);
  std::filesystem::remove_all(directory);
}

TEST(LoadChatModelTest, MissingFileFails) {
  EXPECT_FALSE(LoadChatModel("no/such/model.gguf").has_value());
}

}  // namespace
}  // namespace rml::chat
