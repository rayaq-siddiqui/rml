#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "benchmark/benchmark.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/io/gguf.h"
#include "rml/llm/decoder.h"
#include "rml/llm/kv_cache.h"
#include "rml/llm/tokenizer.h"
#include "rml/quant/dequantize.h"
#include "rml/quant/ggml_type.h"
#include "rml/random/philox.h"

namespace rml::llm {
namespace {

using quant::GgmlType;

// A Llama-shaped model with random weights: TinyLlama-1.1B's layer shape
// (2048 wide, 32 query and 4 kv heads, 5632-wide FFN) but two layers and a
// small vocabulary, so the file stays near 100 MB. Decode time per layer is
// what matters; multiply by the real depth for a full model.
constexpr std::int64_t kHidden = 2048;
constexpr std::int64_t kLayers = 2;
constexpr std::int64_t kHeads = 32;
constexpr std::int64_t kKvHeads = 4;
constexpr std::int64_t kHeadDim = kHidden / kHeads;
constexpr std::int64_t kFfn = 5632;
constexpr std::int64_t kVocab = 8192;

std::vector<std::byte> RandomMatrix(GgmlType type, std::int64_t rows, std::int64_t cols,
                                    random::Generator& gen) {
  std::vector<float> values(static_cast<std::size_t>(rows * cols));
  for (float& v : values) v = 0.02f * gen.NextNormal();
  std::vector<std::byte> bytes;
  if (type == GgmlType::kQ8_0) {
    std::vector<BlockQ8_0> blocks(values.size() / 32);
    quant::QuantizeRowQ8_0(values, blocks);
    const auto* p = reinterpret_cast<const std::byte*>(blocks.data());
    bytes.assign(p, p + blocks.size() * sizeof(BlockQ8_0));
  } else if (type == GgmlType::kQ4_0) {
    std::vector<BlockQ4_0> blocks(values.size() / 32);
    quant::QuantizeRowQ4_0(values, blocks);
    const auto* p = reinterpret_cast<const std::byte*>(blocks.data());
    bytes.assign(p, p + blocks.size() * sizeof(BlockQ4_0));
  } else {
    RML_CHECK(type == GgmlType::kF32, "unsupported benchmark weight type");
    const auto* p = reinterpret_cast<const std::byte*>(values.data());
    bytes.assign(p, p + values.size() * sizeof(float));
  }
  return bytes;
}

std::string WriteModel(GgmlType type) {
  const std::string path = (std::filesystem::temp_directory_path() /
                            ("rml_decoder_benchmark_" + std::string(GgmlTypeName(type)) + ".gguf"))
                               .string();
  using io::GgufValue;
  const io::GgufMetadata metadata = {
      {"general.architecture", GgufValue::String("llama")},
      {"llama.embedding_length", GgufValue::U32(kHidden)},
      {"llama.block_count", GgufValue::U32(kLayers)},
      {"llama.context_length", GgufValue::U32(4096)},
      {"llama.feed_forward_length", GgufValue::U32(kFfn)},
      {"llama.attention.head_count", GgufValue::U32(kHeads)},
      {"llama.attention.head_count_kv", GgufValue::U32(kKvHeads)},
      {"llama.attention.layer_norm_rms_epsilon", GgufValue::F32(1e-5f)},
      {"llama.rope.freq_base", GgufValue::F32(10000.0f)},
      {"llama.vocab_size", GgufValue::U32(kVocab)},
      {"tokenizer.ggml.bos_token_id", GgufValue::U32(1)},
      {"tokenizer.ggml.eos_token_id", GgufValue::U32(2)},
  };
  random::Generator gen(1);
  std::vector<std::unique_ptr<std::vector<std::byte>>> storage;
  std::vector<io::GgufTensorData> tensors;
  const auto add = [&](std::string name, GgmlType t, std::int64_t rows, std::int64_t cols) {
    storage.push_back(std::make_unique<std::vector<std::byte>>(RandomMatrix(t, rows, cols, gen)));
    const Shape shape = rows == 1 ? Shape{cols} : Shape{rows, cols};
    tensors.push_back({std::move(name), shape, t, *storage.back()});
  };
  add("token_embd.weight", type, kVocab, kHidden);
  add("output_norm.weight", GgmlType::kF32, 1, kHidden);
  add("output.weight", type, kVocab, kHidden);
  for (std::int64_t l = 0; l < kLayers; ++l) {
    const std::string blk = "blk." + std::to_string(l) + ".";
    add(blk + "attn_norm.weight", GgmlType::kF32, 1, kHidden);
    add(blk + "ffn_norm.weight", GgmlType::kF32, 1, kHidden);
    add(blk + "attn_q.weight", type, kHidden, kHidden);
    add(blk + "attn_k.weight", type, kKvHeads * kHeadDim, kHidden);
    add(blk + "attn_v.weight", type, kKvHeads * kHeadDim, kHidden);
    add(blk + "attn_output.weight", type, kHidden, kHidden);
    add(blk + "ffn_gate.weight", type, kFfn, kHidden);
    add(blk + "ffn_up.weight", type, kFfn, kHidden);
    add(blk + "ffn_down.weight", type, kHidden, kFfn);
  }
  const Status s = io::WriteGguf(path, metadata, tensors);
  RML_CHECK(s.ok(), s.message());
  return path;
}

DecoderLM& Model(GgmlType type) {
  static auto* models = new std::map<GgmlType, DecoderLM>();
  auto it = models->find(type);
  if (it == models->end()) {
    Expected<DecoderLM> model = DecoderLM::Load(WriteModel(type));
    RML_CHECK(model.has_value(), model.status().message());
    it = models->emplace(type, std::move(*model)).first;
  }
  return it->second;
}

// One decode step at `range(0)` tokens of context, on `range(1)` threads.
template <GgmlType kType>
void BM_Decode(benchmark::State& state) {
  const std::int64_t context = state.range(0);
  DecoderLM& model = Model(kType);
  ThreadPool pool(static_cast<int>(state.range(1)));
  model.set_thread_pool(&pool);
  Expected<KvCache> cache = model.NewCache(context + 1);
  RML_CHECK(cache.has_value(), cache.status().message());
  std::vector<TokenId> prompt(static_cast<std::size_t>(context));
  for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<TokenId>(3 + i % 1000);
  std::vector<float> logits(kVocab);
  RML_CHECK(model.Forward(prompt, *cache, logits).ok(), "prefill failed");
  const TokenId token = 7;
  for (auto _ : state) {
    const Status s = model.Forward({&token, 1}, *cache, logits);
    RML_CHECK(s.ok(), s.message());
    state.PauseTiming();
    cache->Truncate(context);
    state.ResumeTiming();
  }
}

BENCHMARK(BM_Decode<GgmlType::kQ8_0>)
    ->Name("Decode/Q8_0")
    ->ArgsProduct({{128, 1024}, {1, 4}})
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Decode<GgmlType::kQ4_0>)
    ->Name("Decode/Q4_0")
    ->ArgsProduct({{128}, {1, 4}})
    ->Unit(benchmark::kMillisecond);

}  // namespace
}  // namespace rml::llm
