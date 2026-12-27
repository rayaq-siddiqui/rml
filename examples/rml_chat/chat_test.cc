#include "examples/rml_chat/chat.h"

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
  return ChatModel{*std::move(model), std::move(tokenizer), llm::ChatFormat::kChatMl,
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

TEST(SpeculativeChatTest, GreedyRepliesMatchTheModelAlone) {
  ChatModel model = ToyModel();
  ChatModel draft = ToyModel("rml/llm/testdata/models/llama.gguf");
  const auto ignore = [](std::string_view) {};
  ChatOptions options = GreedyOptions();
  options.max_new_tokens = 24;
  options.num_draft = 3;
  ChatOptions no_guesses = options;
  no_guesses.num_draft = 0;
  Expected<Chat> plain = Chat::Create(model, no_guesses);
  Expected<Chat> speculative = Chat::Create(model, options, &draft);
  ASSERT_TRUE(plain.has_value() && speculative.has_value()) << speculative.status().ToString();
  for (std::string_view message : {"abc", "and again"}) {
    std::string streamed;
    Expected<std::string> a = plain->Send(message, ignore);
    Expected<std::string> b =
        speculative->Send(message, [&](std::string_view text) { streamed += text; });
    ASSERT_TRUE(a.has_value() && b.has_value()) << b.status().ToString();
    EXPECT_EQ(*a, *b);
    EXPECT_EQ(*b, streamed);
  }
  EXPECT_EQ(plain->stats().drafted_tokens, 0);
  EXPECT_GT(speculative->stats().rounds, 0);
  EXPECT_EQ(speculative->stats().generated_tokens, plain->stats().generated_tokens);
}

TEST(SpeculativeChatTest, AModelCanDraftForItself) {
  ChatModel model = ToyModel();
  ChatOptions options = GreedyOptions();
  options.max_new_tokens = 24;
  Expected<Chat> chat = Chat::Create(model, options, &model);
  options.num_draft = 0;
  Expected<Chat> plain = Chat::Create(model, options);
  ASSERT_TRUE(chat.has_value() && plain.has_value());
  const auto ignore = [](std::string_view) {};
  EXPECT_EQ(chat->Send("hi", ignore).value(), plain->Send("hi", ignore).value());
}

TEST(ChatTest, ALaterChatFindsTheStoredPrompt) {
  ChatModel model = ToyModel();
  ChatOptions options = GreedyOptions();
  options.max_new_tokens = 4;
  options.context_size = 512;
  options.prompt_cache_directory = ::testing::TempDir() + "/chat_prompt_cache";
  std::filesystem::remove_all(options.prompt_cache_directory);
  const auto ignore = [](std::string_view) {};
  std::string document;
  for (int i = 0; i < 30; ++i) document += "line " + std::to_string(i) + "\n";
  Expected<Chat> first = Chat::Create(model, options);
  ASSERT_TRUE(first.has_value() && first->Send(document + "one?", ignore).has_value());
  EXPECT_EQ(first->stats().reused_tokens, 0);
  Expected<Chat> second = Chat::Create(model, options);
  ASSERT_TRUE(second.has_value());
  const Expected<std::string> reply = second->Send(document + "two?", ignore);
  EXPECT_GT(second->stats().reused_tokens, 64);
  options.prompt_cache_directory.clear();
  Expected<Chat> plain = Chat::Create(model, options);
  ASSERT_TRUE(plain.has_value());
  EXPECT_EQ(reply.value(), plain->Send(document + "two?", ignore).value());
}

TEST(SpeculativeChatTest, RejectsADraftWithAnotherTokenizer) {
  ChatModel model = ToyModel();
  ChatModel draft = ToyModel();
  llm::TokenizerSpec spec;
  spec.kind = llm::TokenizerKind::kSentencePieceBpe;
  spec.tokens = {"<unk>", "a"};
  spec.types = {llm::TokenType::kUnknown, llm::TokenType::kNormal};
  spec.scores = {0.0f, 0.0f};
  Expected<llm::Tokenizer> other = llm::Tokenizer::Create(std::move(spec));
  ASSERT_TRUE(other.has_value()) << other.status().ToString();
  draft.tokenizer = *std::move(other);
  Expected<Chat> chat = Chat::Create(model, GreedyOptions(), &draft);
  ASSERT_FALSE(chat.has_value());
  EXPECT_EQ(chat.status().code(), StatusCode::kInvalidArgument);
}

TEST(LoadChatModelTest, MissingFileFails) {
  EXPECT_FALSE(LoadChatModel("no/such/model.gguf").has_value());
}

}  // namespace
}  // namespace rml::chat
