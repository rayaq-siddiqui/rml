#include "rml/llm/chat_template.h"

#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/status.h"

namespace rml::llm {
namespace {

const std::vector<ChatMessage> kConversation = {
    {"system", "Be brief."},
    {"user", "Hi"},
    {"assistant", "Hello!"},
    {"user", "Bye"},
};

std::string Format(ChatFormat format, const std::vector<ChatMessage>& messages,
                   bool add_generation_prompt = true) {
  Expected<std::string> text = FormatChat(format, messages, add_generation_prompt);
  EXPECT_TRUE(text.has_value()) << text.status().message();
  return text.has_value() ? *text : "";
}

TEST(ChatTemplateTest, ChatMl) {
  EXPECT_EQ(Format(ChatFormat::kChatMl, kConversation),
            "<|im_start|>system\nBe brief.<|im_end|>\n"
            "<|im_start|>user\nHi<|im_end|>\n"
            "<|im_start|>assistant\nHello!<|im_end|>\n"
            "<|im_start|>user\nBye<|im_end|>\n"
            "<|im_start|>assistant\n");
  EXPECT_EQ(Format(ChatFormat::kChatMl, {{"user", "Hi"}}, false),
            "<|im_start|>user\nHi<|im_end|>\n");
}

TEST(ChatTemplateTest, Llama3TrimsContent) {
  EXPECT_EQ(Format(ChatFormat::kLlama3, {{"system", "Be brief."}, {"user", "  Hi\n"}}),
            "<|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n");
}

TEST(ChatTemplateTest, Zephyr) {
  EXPECT_EQ(Format(ChatFormat::kZephyr, kConversation),
            "<|system|>\nBe brief.</s>\n"
            "<|user|>\nHi</s>\n"
            "<|assistant|>\nHello!</s>\n"
            "<|user|>\nBye</s>\n"
            "<|assistant|>\n");
}

TEST(ChatTemplateTest, TuluEndsOnlyAssistantTurnsWithEndOfText) {
  EXPECT_EQ(Format(ChatFormat::kTulu, kConversation),
            "<|endoftext|><|system|>\nBe brief.\n"
            "<|user|>\nHi\n"
            "<|assistant|>\nHello!<|endoftext|>\n"
            "<|user|>\nBye\n"
            "<|assistant|>\n");
}

TEST(ChatTemplateTest, MistralFoldsTheSystemPromptIntoTheFirstTurn) {
  EXPECT_EQ(Format(ChatFormat::kMistral, kConversation),
            "[INST] Be brief.\n\nHi [/INST]Hello!</s>[INST] Bye [/INST]");
  EXPECT_EQ(Format(ChatFormat::kMistral, {{"user", "Hi"}}), "[INST] Hi [/INST]");
}

TEST(ChatTemplateTest, Llama2) {
  EXPECT_EQ(Format(ChatFormat::kLlama2, kConversation),
            "[INST] <<SYS>>\nBe brief.\n<</SYS>>\n\nHi [/INST] Hello! </s>"
            "<s>[INST] Bye [/INST]");
}

TEST(ChatTemplateTest, GemmaFoldsTheSystemPromptIntoTheFirstTurn) {
  EXPECT_EQ(Format(ChatFormat::kGemma, kConversation),
            "<start_of_turn>user\nBe brief.\n\nHi<end_of_turn>\n"
            "<start_of_turn>model\nHello!<end_of_turn>\n"
            "<start_of_turn>user\nBye<end_of_turn>\n"
            "<start_of_turn>model\n");
  EXPECT_EQ(Format(ChatFormat::kGemma, {{"user", " Hi\n"}}),
            "<start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n");
}

TEST(ChatTemplateTest, AlternatingFormatsNeedAlternatingTurns) {
  for (ChatFormat format : {ChatFormat::kMistral, ChatFormat::kLlama2, ChatFormat::kGemma}) {
    EXPECT_EQ(FormatChat(format, std::vector<ChatMessage>{{"assistant", "Hi"}}).status().code(),
              StatusCode::kInvalidArgument);
    EXPECT_EQ(
        FormatChat(format, std::vector<ChatMessage>{{"user", "a"}, {"user", "b"}}).status().code(),
        StatusCode::kInvalidArgument);
    EXPECT_EQ(FormatChat(format, std::vector<ChatMessage>{{"user", "a"}, {"system", "b"}})
                  .status()
                  .code(),
              StatusCode::kInvalidArgument);
  }
}

TEST(ChatTemplateTest, RejectsUnknownRoles) {
  EXPECT_EQ(
      FormatChat(ChatFormat::kChatMl, std::vector<ChatMessage>{{"tool", "x"}}).status().code(),
      StatusCode::kInvalidArgument);
}

TEST(ChatTemplateTest, FormatNamesRoundTrip) {
  for (ChatFormat format :
       {ChatFormat::kChatMl, ChatFormat::kLlama3, ChatFormat::kZephyr, ChatFormat::kTulu,
        ChatFormat::kMistral, ChatFormat::kLlama2, ChatFormat::kGemma}) {
    EXPECT_EQ(DetectChatFormat(ChatFormatName(format)).value(), format) << ChatFormatName(format);
  }
}

TEST(ChatTemplateTest, DetectsFormatsByNameAndByTemplate) {
  EXPECT_EQ(DetectChatFormat("chatml").value(), ChatFormat::kChatMl);
  EXPECT_EQ(DetectChatFormat("llama3").value(), ChatFormat::kLlama3);
  EXPECT_EQ(DetectChatFormat("zephyr").value(), ChatFormat::kZephyr);
  EXPECT_EQ(DetectChatFormat("tulu").value(), ChatFormat::kTulu);
  EXPECT_EQ(DetectChatFormat("mistral").value(), ChatFormat::kMistral);
  EXPECT_EQ(DetectChatFormat("llama2").value(), ChatFormat::kLlama2);
  EXPECT_EQ(DetectChatFormat("gemma").value(), ChatFormat::kGemma);

  EXPECT_EQ(DetectChatFormat("{{ '<|im_start|>' + message['role'] + '\\n' }}").value(),
            ChatFormat::kChatMl);
  EXPECT_EQ(DetectChatFormat("{{ '<|start_header_id|>' + message['role'] }}").value(),
            ChatFormat::kLlama3);
  EXPECT_EQ(DetectChatFormat("{{ '<|user|>\\n' + message['content'] + eos_token }}").value(),
            ChatFormat::kZephyr);
  EXPECT_EQ(DetectChatFormat("{{ '<|user|>\n' + message['content'] }}\n"
                             "{{ '<|assistant|>\n' + message['content'] + eos_token }}")
                .value(),
            ChatFormat::kTulu);
  EXPECT_EQ(DetectChatFormat("{{ '<start_of_turn>' + role + '\\n' }}").value(), ChatFormat::kGemma);
  EXPECT_EQ(DetectChatFormat("{{ '[INST] ' + content + ' [/INST]' }}").value(),
            ChatFormat::kMistral);
  EXPECT_EQ(DetectChatFormat("{{ '<<SYS>>\\n' + system + '\\n<</SYS>>' }} [INST]").value(),
            ChatFormat::kLlama2);
  EXPECT_EQ(DetectChatFormat("{{ message }}").status().code(), StatusCode::kUnsupported);
}

}  // namespace
}  // namespace rml::llm
