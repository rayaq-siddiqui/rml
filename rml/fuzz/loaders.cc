#include "rml/fuzz/loaders.h"

#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/executor.h"
#include "rml/graph/graph.h"
#include "rml/io/gguf.h"
#include "rml/io/safetensors.h"
#include "rml/llm/decoder.h"
#include "rml/llm/gguf_tokenizer.h"
#include "rml/llm/hf_tokenizer.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/sampler.h"
#include "rml/llm/tokenizer.h"

namespace rml::fuzz {
namespace {

// A directory of this process's own; the loaders map files, not memory.
const std::string& ScratchDir() {
  static const std::string* dir = [] {
    const char* base = std::getenv("TEST_TMPDIR");
    auto* path = new std::string(std::string(base != nullptr ? base : "/tmp") + "/rml-fuzz-" +
                                 std::to_string(::getpid()));
    std::filesystem::create_directories(*path);
    return path;
  }();
  return *dir;
}

std::string WriteScratch(const std::string& name, std::string_view bytes) {
  const std::string path = ScratchDir() + "/" + name;
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  return path;
}

// Reads every byte, so that a range outside the mapping faults.
void Touch(std::span<const std::byte> bytes) {
  unsigned sum = 0;
  for (std::byte b : bytes) sum += static_cast<unsigned>(b);
  [[maybe_unused]] static volatile unsigned sink = 0;
  sink = sum;
}

void RunTokenizer(const llm::Tokenizer& tokenizer) {
  const std::string text = "Hello, w\xC3\xB6rld! 123 \xFF<|im_start|>\n  it's";
  const std::vector<llm::TokenId> ids = tokenizer.Encode(text);
  static_cast<void>(tokenizer.Decode(ids));
}

void RunModel(llm::DecoderLM& model) {
  const std::int64_t vocab = model.config().vocab_size;
  Expected<llm::KvCache> cache = model.NewCache(/*max_tokens=*/16);
  if (!cache.has_value()) return;
  const auto last = static_cast<llm::TokenId>(vocab - 1);
  const std::vector<llm::TokenId> prompt = {0, last, last / 2};
  std::vector<float> logits(static_cast<std::size_t>(vocab));
  if (!model.Forward(prompt, *cache, logits).ok()) return;
  Expected<llm::Sampler> sampler =
      llm::Sampler::Create({.temperature = 0.7f, .top_k = 40, .top_p = 0.95f}, vocab);
  if (!sampler.has_value()) return;
  const std::vector<llm::TokenId> next = {sampler->Sample(logits, prompt)};
  static_cast<void>(model.Forward(next, *cache, logits));
}

// Whether running the graph needs little memory: a valid graph may ask for
// more than the machine has.
bool IsSmall(const graph::Graph& g) {
  std::int64_t total = 0;
  for (const graph::ValueInfo& value : g.values) {
    std::int64_t extent = 1;
    for (std::int64_t d : value.shape.dims()) {
      if (d > 4096) return false;
      extent *= std::max<std::int64_t>(d, 1);
      if (extent > (1 << 20)) return false;
    }
    total += extent;
  }
  return total <= (1 << 22);
}

}  // namespace

bool LoadGguf(std::string_view bytes) {
  Expected<io::GgufReader> gguf = io::GgufReader::Open(WriteScratch("model.gguf", bytes));
  if (!gguf.has_value()) return false;
  for (const io::GgufTensorInfo& info : gguf->tensors()) {
    if (Expected<std::span<const std::byte>> data = gguf->Bytes(info.name)) Touch(*data);
    static_cast<void>(gguf->Get(info.name));
  }
  const Expected<llm::Tokenizer> tokenizer = llm::LoadGgufTokenizer(*gguf);
  if (tokenizer.has_value()) RunTokenizer(*tokenizer);
  Expected<llm::DecoderLM> model = llm::DecoderLM::FromGguf(*std::move(gguf));
  if (!model.has_value()) return false;
  RunModel(*model);
  return true;
}

bool LoadSafetensors(std::string_view bytes) {
  const Expected<io::SafetensorsReader> reader =
      io::SafetensorsReader::Open(WriteScratch("weights.safetensors", bytes));
  if (!reader.has_value()) return false;
  const Expected<io::NamedTensors> tensors = reader->GetAll();
  if (!tensors.has_value()) return false;
  for (const auto& [name, tensor] : *tensors) {
    Touch({tensor.raw_data(),
           DTypeStorageBytes(tensor.dtype(), static_cast<std::size_t>(tensor.numel()))});
  }
  return true;
}

bool LoadHfModel(std::string_view config, std::string_view weights) {
  WriteScratch("config.json", config);
  WriteScratch("model.safetensors", weights);
  Expected<llm::DecoderLM> model = llm::DecoderLM::FromHf(ScratchDir());
  if (!model.has_value()) return false;
  RunModel(*model);
  return true;
}

bool LoadTokenizer(std::string_view bytes) {
  Expected<llm::TokenizerSpec> spec = llm::ParseHfTokenizer(bytes);
  if (!spec.has_value()) return false;
  const Expected<llm::Tokenizer> tokenizer = llm::Tokenizer::Create(*std::move(spec));
  if (!tokenizer.has_value()) return false;
  RunTokenizer(*tokenizer);
  return true;
}

bool LoadGraph(std::string_view json, const std::string& weights_path) {
  std::optional<io::SafetensorsReader> weights;
  if (!weights_path.empty()) {
    Expected<io::SafetensorsReader> reader = io::SafetensorsReader::Open(weights_path);
    if (reader.has_value()) weights = *std::move(reader);
  }
  Expected<graph::Graph> g = graph::ParseGraph(json, weights ? &*weights : nullptr);
  if (!g.has_value()) return false;
  const bool small = IsSmall(*g);
  std::vector<Tensor> inputs;
  if (small) {
    for (int id : g->inputs) {
      const graph::ValueInfo& info = g->values[static_cast<std::size_t>(id)];
      inputs.push_back(Tensor::Zeros(info.shape, info.dtype));
    }
  }
  const Expected<graph::Executor> executor = graph::Executor::Create(*std::move(g));
  if (!executor.has_value()) return false;
  if (small) static_cast<void>(executor->Run(inputs));
  return true;
}

}  // namespace rml::fuzz
