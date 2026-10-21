// rml-graph-run: runs a model exported by tools/rml_export and reports its
// latency as one line of JSON.
//
//   rml-graph-run rml/graph/testdata/torch_mlp --inputs
//   rml/graph/testdata/torch_mlp.golden.safetensors --check rml-graph-run
//   models/graphs/torch_mlp_b8 --bench 200 --threads 1

#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "examples/graph_run/graph_run.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/core/thread_pool.h"
#include "rml/graph/executor.h"
#include "rml/graph/graph.h"

namespace {

constexpr char kUsage[] = R"(usage: rml-graph-run STEM [options]

STEM names STEM.json and STEM.safetensors, as written by tools/rml_export.

  --inputs FILE    safetensors holding input.0, input.1, ... (default: zeros)
  --check          compare outputs with output.0, ... in the --inputs file
  --outputs FILE   write the outputs to FILE as output.0, output.1, ...
  --bench N        time N runs after the warmup (default 0: run once)
  --warmup N       untimed runs before timing (default 10)
  --threads N      worker threads, counting the caller (default: all cores)
  --profile N      time each op type over N runs (adds "profile" to the JSON)
  --no-fusion      run every node on its own instead of fusing elementwise runs
)";

struct Flags {
  std::string stem;
  std::string inputs;
  std::string outputs;
  bool check = false;
  int bench = 0;
  int warmup = 10;
  int threads = 0;
  int profile = 0;
  bool fuse = true;
};

bool ParseInt(std::string_view text, int& out) {
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), out);
  return ec == std::errc() && end == text.data() + text.size();
}

std::optional<Flags> ParseFlags(int argc, char** argv) {
  Flags flags;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "-h" || arg == "--help") return std::nullopt;
    if (arg == "--check") {
      flags.check = true;
      continue;
    }
    if (arg == "--no-fusion") {
      flags.fuse = false;
      continue;
    }
    if (arg.starts_with("--")) {
      if (i + 1 >= argc) return std::nullopt;
      const std::string_view value = argv[++i];
      bool ok = true;
      if (arg == "--inputs") {
        flags.inputs = std::string(value);
      } else if (arg == "--outputs") {
        flags.outputs = std::string(value);
      } else if (arg == "--bench") {
        ok = ParseInt(value, flags.bench) && flags.bench >= 0;
      } else if (arg == "--warmup") {
        ok = ParseInt(value, flags.warmup) && flags.warmup >= 0;
      } else if (arg == "--profile") {
        ok = ParseInt(value, flags.profile) && flags.profile >= 0;
      } else if (arg == "--threads") {
        ok = ParseInt(value, flags.threads) && flags.threads > 0;
      } else {
        ok = false;
      }
      if (!ok) return std::nullopt;
    } else if (flags.stem.empty()) {
      flags.stem = std::string(arg);
    } else {
      return std::nullopt;
    }
  }
  if (flags.stem.empty() || (flags.check && flags.inputs.empty())) return std::nullopt;
  return flags;
}

int Fail(const rml::Status& status) {
  std::fprintf(stderr, "rml-graph-run: %s\n", status.ToString().c_str());
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
  const std::optional<Flags> flags = ParseFlags(argc, argv);
  if (!flags) {
    std::fputs(kUsage, stderr);
    return 2;
  }
  // The kernels use the process-wide pool, which reads RML_NUM_THREADS the
  // first time it is used.
  if (flags->threads > 0) setenv("RML_NUM_THREADS", std::to_string(flags->threads).c_str(), 1);

  const auto start = std::chrono::steady_clock::now();
  rml::Expected<rml::graph::Graph> graph = rml::graph::LoadGraph(flags->stem);
  if (!graph) return Fail(graph.status());
  rml::Expected<rml::graph::Executor> executor =
      rml::graph::Executor::Create(*std::move(graph), {.fuse = flags->fuse});
  if (!executor) return Fail(executor.status());
  const std::chrono::duration<double, std::milli> load = std::chrono::steady_clock::now() - start;

  rml::Expected<std::vector<rml::Tensor>> inputs =
      rml::graph_run::LoadInputs(*executor, flags->inputs);
  if (!inputs) return Fail(inputs.status());
  rml::Expected<std::vector<rml::Tensor>> outputs = executor->Run(*inputs);
  if (!outputs) return Fail(outputs.status());

  if (!flags->outputs.empty()) {
    const rml::Status written = rml::graph_run::WriteOutputs(*outputs, flags->outputs);
    if (!written.ok()) return Fail(written);
  }

  rml::graph_run::Report report;
  report.model = flags->stem;
  report.threads = rml::ThreadPool::Default().num_threads();
  report.load_ms = load.count();
  if (flags->check) {
    rml::Expected<float> error = rml::graph_run::MaxAbsError(*outputs, flags->inputs);
    if (!error) return Fail(error.status());
    report.max_abs_error = *error;
  }
  if (flags->bench > 0) {
    rml::Expected<rml::graph_run::LatencyStats> stats =
        rml::graph_run::Time(*executor, *inputs, flags->warmup, flags->bench);
    if (!stats) return Fail(stats.status());
    report.latency = *stats;
  }
  if (flags->profile > 0) {
    rml::Expected<std::vector<rml::graph_run::OpTime>> profile =
        rml::graph_run::ProfileOps(*executor, *inputs, flags->profile);
    if (!profile) return Fail(profile.status());
    report.profile = *std::move(profile);
  }
  std::printf("%s\n", rml::graph_run::ToJson(report).c_str());
  return 0;
}
