// Times Executor::Run on every exported model in a directory: $RML_GRAPH_DIR
// (for example models/graphs from tools/bench_frameworks.py --export-only),
// or the tiny fixtures in rml/graph/testdata when it is unset.

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "benchmark/benchmark.h"
#include "rml/core/tensor.h"
#include "rml/graph/executor.h"
#include "rml/graph/graph.h"

namespace rml::graph {
namespace {

void RunModel(benchmark::State& state, const std::shared_ptr<const Executor>& executor) {
  std::vector<Tensor> inputs;
  for (int id : executor->graph().inputs) {
    const ValueInfo& info = executor->graph().values[static_cast<std::size_t>(id)];
    inputs.push_back(Tensor::Full(info.shape, 0.5f, info.dtype));
  }
  for (auto _ : state) {
    Expected<std::vector<Tensor>> out = executor->Run(inputs);
    if (!out) {
      state.SkipWithError(out.status().ToString());
      return;
    }
    benchmark::DoNotOptimize(out);
  }
}

bool RegisterAll() {
  const char* env = std::getenv("RML_GRAPH_DIR");
  const std::filesystem::path dir = env != nullptr ? env : "rml/graph/testdata";
  std::error_code ec;
  std::vector<std::filesystem::path> stems;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (entry.path().extension() == ".json")
      stems.push_back(entry.path().parent_path() / entry.path().stem());
  }
  std::sort(stems.begin(), stems.end());
  for (const std::filesystem::path& stem : stems) {
    Expected<Graph> g = LoadGraph(stem.string());
    if (!g) continue;
    Expected<Executor> e = Executor::Create(*std::move(g));
    if (!e) continue;
    auto executor = std::make_shared<const Executor>(*std::move(e));
    benchmark::RegisterBenchmark(stem.filename().string(), [executor](benchmark::State& state) {
      RunModel(state, executor);
    })->Unit(benchmark::kMicrosecond);
  }
  return true;
}

const bool registered = RegisterAll();

}  // namespace
}  // namespace rml::graph
