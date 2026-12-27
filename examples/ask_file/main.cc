// ask-file: answers questions about a text file with a local model.
//
//   ask-file MODEL FILE QUESTION...
//
// The file goes into the system prompt, so its keys and values stay in the
// session's cache: the first question pays for reading it, later ones only
// for their own words.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>

#include "examples/ask_file/ask_file.h"
#include "examples/rml_chat/chat.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: ask-file MODEL FILE QUESTION...\n";
    return 2;
  }
  rml::Expected<std::string> document = rml::examples::ReadTextFile(argv[2]);
  if (!document.has_value()) {
    std::cerr << "ask-file: " << document.status().ToString() << "\n";
    return 1;
  }
  rml::Expected<rml::chat::ChatModel> model = rml::chat::LoadChatModel(argv[1]);
  if (!model.has_value()) {
    std::cerr << "ask-file: " << model.status().ToString() << "\n";
    return 1;
  }
  const unsigned cores = std::thread::hardware_concurrency();
  rml::ThreadPool pool(cores > 0 ? static_cast<int>(cores) : 1, std::chrono::milliseconds(2));
  model->model.set_thread_pool(&pool);

  rml::Expected<rml::examples::FileReader> reader =
      rml::examples::FileReader::Create(*model, *document, rml::examples::AskOptions());
  if (!reader.has_value()) {
    std::cerr << "ask-file: " << reader.status().ToString() << "\n";
    return 1;
  }
  for (int i = 3; i < argc; ++i) {
    std::cout << "> " << argv[i] << "\n";
    const rml::Expected<std::string> answer =
        reader->Ask(argv[i], [](std::string_view text) { std::cout << text << std::flush; });
    std::cout << std::endl;
    if (!answer.has_value()) {
      std::cerr << "ask-file: " << answer.status().ToString() << "\n";
      return 1;
    }
    const auto& stats = reader->stats();
    std::fprintf(stderr, "[read %lld tokens (%lld reused) in %.2f s]\n\n",
                 static_cast<long long>(stats.prompt_tokens),
                 static_cast<long long>(stats.reused_tokens), stats.prefill_seconds);
  }
  return 0;
}
