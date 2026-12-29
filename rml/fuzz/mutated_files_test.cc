// Feeds thousands of damaged copies of the committed fixtures to every loader.
// The loaders may accept or reject each one, but must not crash; run it with
// --config=asan and --config=ubsan to see errors that would not.
//
// RML_FUZZ_SEED and RML_FUZZ_MUTANTS change the seed and the number of mutants
// per file, for a longer search. RML_FUZZ_VERBOSE=1 prints each mutant before
// loading it, to find the one that crashes.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"
#include "rml/fuzz/loaders.h"
#include "rml/fuzz/mutate.h"

namespace rml::fuzz {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t kHeaderBytes = 4096;

std::uint64_t EnvOr(const char* name, std::uint64_t fallback) {
  const char* text = std::getenv(name);
  return text != nullptr ? std::strtoull(text, nullptr, 10) : fallback;
}

std::string ReadFile(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  EXPECT_TRUE(in) << path;
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::vector<fs::path> FilesEndingIn(const std::string& directory, const std::string& suffix) {
  std::vector<fs::path> files;
  for (const auto& entry : fs::directory_iterator(directory)) {
    if (entry.path().string().ends_with(suffix)) files.push_back(entry.path());
  }
  std::sort(files.begin(), files.end());
  EXPECT_FALSE(files.empty()) << directory << " has no *" << suffix;
  return files;
}

// Calls `load` once for each of `mutants` damaged files.
template <typename Load>
void ForEachMutant(const fs::path& file, std::uint64_t mutants, Load load) {
  const std::uint64_t seed = EnvOr("RML_FUZZ_SEED", 1);
  mutants = EnvOr("RML_FUZZ_MUTANTS", mutants);
  std::uint64_t accepted = 0;
  for (std::uint64_t i = 0; i < mutants; ++i) {
    Rng rng((seed << 32) + i);
    // After a crash, the last line names the culprit.
    if (std::getenv("RML_FUZZ_VERBOSE") != nullptr) {
      std::fprintf(stderr, "%s seed %llu mutant %llu\n", file.c_str(),
                   static_cast<unsigned long long>(seed), static_cast<unsigned long long>(i));
    }
    if (load(rng)) ++accepted;
  }
  std::printf("%s: %llu of %llu mutants accepted\n", file.filename().c_str(),
              static_cast<unsigned long long>(accepted), static_cast<unsigned long long>(mutants));
}

// Damages the JSON header at times, and then writes its new length.
std::string MutateSafetensors(const std::string& bytes, Rng& rng) {
  std::uint64_t length = 0;
  std::memcpy(&length, bytes.data(), sizeof(length));
  if (rng.Below(2) == 0) return MutateBytes(bytes, sizeof(length) + length, rng);
  const std::string header =
      MutateJson(std::string_view(bytes).substr(sizeof(length), length), rng);
  const std::uint64_t new_length = header.size();
  return std::string(reinterpret_cast<const char*>(&new_length), sizeof(new_length)) + header +
         bytes.substr(sizeof(length) + length);
}

TEST(MutatedFilesTest, Gguf) {
  for (const fs::path& path : FilesEndingIn("rml/llm/testdata/models", ".gguf")) {
    const std::string bytes = ReadFile(path);
    ASSERT_TRUE(LoadGguf(bytes)) << path;
    ForEachMutant(path, 300,
                  [&](Rng& rng) { return LoadGguf(MutateBytes(bytes, kHeaderBytes, rng)); });
  }
}

TEST(MutatedFilesTest, Safetensors) {
  for (const char* name : {"torch_mlp", "jax_cnn", "tf_lstm"}) {
    const fs::path path = std::string("rml/graph/testdata/") + name + ".safetensors";
    const std::string bytes = ReadFile(path);
    ASSERT_TRUE(LoadSafetensors(bytes)) << path;
    ForEachMutant(path, 1000,
                  [&](Rng& rng) { return LoadSafetensors(MutateSafetensors(bytes, rng)); });
  }
}

TEST(MutatedFilesTest, HuggingFaceModels) {
  for (const char* name : {"llama", "qwen3", "mixtral", "olmoe", "gemma3"}) {
    const fs::path directory = std::string("rml/llm/testdata/models/") + name;
    const std::string config = ReadFile(directory / "config.json");
    const std::string weights = ReadFile(directory / "model.safetensors");
    ASSERT_TRUE(LoadHfModel(config, weights)) << directory;
    ForEachMutant(directory, 300, [&](Rng& rng) {
      return rng.Below(2) == 0 ? LoadHfModel(MutateJson(config, rng), weights)
                               : LoadHfModel(config, MutateSafetensors(weights, rng));
    });
  }
}

TEST(MutatedFilesTest, Tokenizers) {
  for (const fs::path& path : FilesEndingIn("rml/llm/testdata", ".tokenizer.json")) {
    const std::string bytes = ReadFile(path);
    ASSERT_TRUE(LoadTokenizer(bytes)) << path;
    ForEachMutant(path, 500, [&](Rng& rng) { return LoadTokenizer(MutateJson(bytes, rng)); });
  }
}

TEST(MutatedFilesTest, Graphs) {
  for (const fs::path& path : FilesEndingIn("rml/graph/testdata", ".json")) {
    const std::string bytes = ReadFile(path);
    fs::path weights = path;
    weights.replace_extension(".safetensors");
    const std::string weights_path = fs::exists(weights) ? weights.string() : "";
    ASSERT_TRUE(LoadGraph(bytes, weights_path)) << path;
    ForEachMutant(path, 60,
                  [&](Rng& rng) { return LoadGraph(MutateJson(bytes, rng), weights_path); });
  }
}

}  // namespace
}  // namespace rml::fuzz
