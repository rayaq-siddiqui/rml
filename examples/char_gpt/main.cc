// Trains the character-level GPT on the built-in corpus and samples from it.
//   bazel run --config=opt //examples/char_gpt -- [steps] [seed]

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "examples/char_gpt/char_gpt.h"
#include "rml/random/philox.h"

int main(int argc, char** argv) {
  using rml::examples::CharGpt;
  rml::examples::TrainOptions options;
  if (argc > 1) options.steps = std::strtoll(argv[1], nullptr, 10);
  if (argc > 2) options.seed = std::strtoull(argv[2], nullptr, 10);

  const rml::examples::CharVocab vocab(rml::examples::TinyCorpus());
  rml::random::Generator gen(options.seed);
  CharGpt model({.vocab_size = vocab.size()}, gen);
  std::printf("parameters: %lld\n", static_cast<long long>(model.NumParameters()));

  options.on_step = [](std::int64_t step, float loss) {
    if (step % 10 == 0) {
      std::printf("step %5lld  loss %.4f\n", static_cast<long long>(step), loss);
      std::fflush(stdout);
    }
  };
  const rml::examples::TrainResult result =
      rml::examples::TrainCharGpt(model, vocab.Encode(rml::examples::TinyCorpus()), options);
  std::printf("final loss %.4f\n\n", result.losses.back());

  const std::string sample =
      vocab.Decode(model.Generate(vocab.Encode("A model "), 300, /*temperature=*/0.8f, gen));
  std::printf("%s\n", sample.c_str());
  return 0;
}
