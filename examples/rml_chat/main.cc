// rml-chat: an interactive chat with a local GGUF file or Hugging Face
// directory.
//
//   rml-chat models/qwen2.5-0.5b-instruct-q8_0.gguf --temp 0.7
//   rml-chat models/SmolLM2-135M-Instruct -p "Name three colours."
//   rml-chat models/SmolLM2-360M-Instruct --draft models/SmolLM2-135M-Instruct
//   rml-chat models/Qwen3-8B-Q4_K_M.gguf --cache-dir ~/.cache/rml-chat
//
// Lines typed at the prompt are user turns; "/reset" starts over and an empty
// line or end of input quits.

#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>

#include "examples/rml_chat/chat.h"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/llm/chat_template.h"
#include "rml/llm/decoder.h"
#include "rml/llm/generation.h"
#include "rml/llm/sampler.h"

namespace {

constexpr char kUsage[] = R"(usage: rml-chat MODEL [options]

MODEL is a .gguf file or a Hugging Face directory (config.json,
*.safetensors, tokenizer.json, tokenizer_config.json).

  -p, --prompt TEXT      answer one message and exit
  --system TEXT          system prompt
  --format NAME          chatml, llama3, zephyr, tulu, mistral, llama2 or gemma
                         (default: detected from the chat template)
  --temp X               temperature, 0 is greedy (default 0.7)
  --top-k N              (default 40)
  --top-p X              (default 0.95)
  --min-p X              (default 0.05)
  --repeat-penalty X     (default 1.1)
  --seed N               (default 0)
  --ctx N                context length in tokens (default 4096)
  --kv TYPE              KV cache entries: f32, f16 or i8 (default f16)
  --max-tokens N         reply length limit (default 512)
  --threads N            (default: all cores)
  --draft MODEL          a smaller model with the same tokenizer that guesses
                         the next tokens for MODEL to check, which changes the
                         speed and not the reply; "none", or "auto" (default)
                         for a .gguf next to MODEL with its token table and at
                         most a quarter of its size
  --draft-tokens N       most tokens checked in one pass (default 32); 0 turns
                         guessing off
  --cache-dir DIR        keep what the model has read in DIR, so that a later
                         run whose prompt begins the same way starts from
                         there. Holds the conversations' text and up to 4 GiB
)";

struct Flags {
  std::string model;
  std::optional<std::string> prompt;
  std::optional<std::string> format;
  std::string draft = "auto";
  int threads = 0;
  rml::chat::ChatOptions options;
};

template <typename T>
bool ParseNumber(std::string_view text, T& out) {
  [[maybe_unused]] const char* end = text.data() + text.size();
  if constexpr (std::is_floating_point_v<T>) {
    // Apple's standard library has no floating-point from_chars.
    const std::string copy(text);
    char* parsed = nullptr;
    out = static_cast<T>(std::strtod(copy.c_str(), &parsed));
    return !copy.empty() && parsed == copy.c_str() + copy.size();
  } else {
    auto [ptr, ec] = std::from_chars(text.data(), end, out);
    return ec == std::errc() && ptr == end;
  }
}

bool ParseKvDtype(std::string_view text, rml::DType& out) {
  for (rml::DType dtype : {rml::DType::kF32, rml::DType::kF16, rml::DType::kI8}) {
    if (text == rml::DTypeName(dtype)) {
      out = dtype;
      return true;
    }
  }
  return false;
}

std::optional<Flags> ParseFlags(int argc, char** argv) {
  Flags flags;
  flags.options.sampler.temperature = 0.7f;
  flags.options.sampler.top_k = 40;
  flags.options.sampler.top_p = 0.95f;
  flags.options.sampler.min_p = 0.05f;
  flags.options.sampler.repetition_penalty = 1.1f;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      return std::nullopt;
    }
    if (!arg.starts_with("-")) {
      if (!flags.model.empty()) {
        return std::nullopt;
      }
      flags.model = arg;
      continue;
    }
    if (i + 1 >= argc) {
      std::cerr << "rml-chat: " << arg << " needs a value\n";
      return std::nullopt;
    }
    const std::string_view value = argv[++i];
    rml::llm::SamplerConfig& sampler = flags.options.sampler;
    bool ok = true;
    if (arg == "-p" || arg == "--prompt") {
      flags.prompt = std::string(value);
    } else if (arg == "--system") {
      flags.options.system_prompt = value;
    } else if (arg == "--format") {
      flags.format = std::string(value);
    } else if (arg == "--temp") {
      ok = ParseNumber(value, sampler.temperature);
    } else if (arg == "--top-k") {
      ok = ParseNumber(value, sampler.top_k);
    } else if (arg == "--top-p") {
      ok = ParseNumber(value, sampler.top_p);
    } else if (arg == "--min-p") {
      ok = ParseNumber(value, sampler.min_p);
    } else if (arg == "--repeat-penalty") {
      ok = ParseNumber(value, sampler.repetition_penalty);
    } else if (arg == "--seed") {
      ok = ParseNumber(value, sampler.seed);
    } else if (arg == "--ctx") {
      ok = ParseNumber(value, flags.options.context_size);
    } else if (arg == "--kv") {
      ok = ParseKvDtype(value, flags.options.kv_dtype);
    } else if (arg == "--max-tokens") {
      ok = ParseNumber(value, flags.options.max_new_tokens);
    } else if (arg == "--draft") {
      flags.draft = value;
    } else if (arg == "--cache-dir") {
      flags.options.cache_directory = value;
    } else if (arg == "--draft-tokens") {
      ok = ParseNumber(value, flags.options.num_draft);
    } else if (arg == "--threads") {
      ok = ParseNumber(value, flags.threads) && flags.threads > 0;
    } else {
      std::cerr << "rml-chat: unknown option " << arg << "\n";
      return std::nullopt;
    }
    if (!ok) {
      std::cerr << "rml-chat: bad value for " << arg << ": " << value << "\n";
      return std::nullopt;
    }
  }
  if (flags.model.empty()) {
    return std::nullopt;
  }
  return flags;
}

void PrintStats(const rml::llm::GenerationStats& stats) {
  const double prefill_rate = stats.prefill_seconds > 0
                                  ? static_cast<double>(stats.prompt_tokens) / stats.prefill_seconds
                                  : 0.0;
  const double decode_rate =
      stats.decode_seconds > 0 ? static_cast<double>(stats.generated_tokens) / stats.decode_seconds
                               : 0.0;
  std::fprintf(
      stderr, "[prompt %lld tokens (%lld cached), %.1f tok/s | reply %lld tokens, %.1f tok/s]\n",
      static_cast<long long>(stats.prompt_tokens), static_cast<long long>(stats.reused_tokens),
      prefill_rate, static_cast<long long>(stats.generated_tokens), decode_rate);
  if (stats.drafted_tokens > 0) {
    std::fprintf(stderr, "[%lld of %lld guesses held, %.2f tokens per pass]\n",
                 static_cast<long long>(stats.accepted_tokens),
                 static_cast<long long>(stats.drafted_tokens),
                 static_cast<double>(stats.passes + stats.accepted_tokens) /
                     static_cast<double>(stats.passes));
  }
}

bool Answer(rml::chat::Chat& chat, const std::string& message) {
  rml::Expected<std::string> reply =
      chat.Send(message, [](std::string_view text) { std::cout << text << std::flush; });
  std::cout << "\n";
  if (!reply.has_value()) {
    std::cerr << "rml-chat: " << reply.status().ToString() << "\n";
    return false;
  }
  PrintStats(chat.stats());
  if (!chat.cache_status().ok()) {
    std::cerr << "rml-chat: " << chat.cache_status().ToString() << "\n";
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const std::optional<Flags> flags = ParseFlags(argc, argv);
  if (!flags) {
    std::cerr << kUsage;
    return 2;
  }
  rml::Expected<rml::chat::ChatModel> model = rml::chat::LoadChatModel(flags->model, flags->format);
  if (!model.has_value()) {
    std::cerr << "rml-chat: " << model.status().ToString() << "\n";
    return 1;
  }
  std::optional<rml::chat::ChatModel> draft;
  if (flags->draft != "auto" && flags->draft != "none") {
    rml::Expected<rml::chat::ChatModel> loaded = rml::chat::LoadChatModel(
        flags->draft, std::string(rml::llm::ChatFormatName(model->format)));
    if (!loaded.has_value()) {
      std::cerr << "rml-chat: draft: " << loaded.status().ToString() << "\n";
      return 1;
    }
    draft = *std::move(loaded);
  }
  std::unique_ptr<rml::ThreadPool> pool;
  if (flags->threads > 0) {
    // Tokens are sampled between forward passes; workers that slept meanwhile
    // would cost each token about a tenth of its time.
    pool = std::make_unique<rml::ThreadPool>(flags->threads, std::chrono::milliseconds(2));
    model->model.set_thread_pool(pool.get());
    if (draft) {
      draft->model.set_thread_pool(pool.get());
    }
  }
  std::optional<rml::llm::DecoderLM> found;
  rml::chat::ChatOptions options = flags->options;
  if (flags->draft == "auto") {
    options.find_draft = [&]() -> rml::llm::DecoderLM* {
      found = rml::chat::FindDraftModel(flags->model, model->vocabulary);
      if (!found) return nullptr;
      if (pool) found->set_thread_pool(pool.get());
      return &*found;
    };
  }
  rml::Expected<rml::chat::Chat> chat =
      rml::chat::Chat::Create(*model, options, draft ? &*draft : nullptr);
  if (!chat.has_value()) {
    std::cerr << "rml-chat: " << chat.status().ToString() << "\n";
    return 1;
  }

  if (flags->prompt) {
    return Answer(*chat, *flags->prompt) ? 0 : 1;
  }
  std::string line;
  while (true) {
    std::cout << "> " << std::flush;
    if (!std::getline(std::cin, line) || line.empty()) {
      break;
    }
    if (line == "/reset") {
      chat->Reset();
      continue;
    }
    Answer(*chat, line);
  }
  return 0;
}
