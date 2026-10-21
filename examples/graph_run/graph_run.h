#ifndef EXAMPLES_GRAPH_RUN_GRAPH_RUN_H_
#define EXAMPLES_GRAPH_RUN_GRAPH_RUN_H_

// The logic behind rml-graph-run: load an exported model, feed it inputs,
// time it, and compare its outputs with stored references.

#include <optional>
#include <string>
#include <vector>

#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/executor.h"

namespace rml::graph_run {

// Inputs named input.0, input.1, ... in a safetensors file, or zeros of the
// graph's input types when `path` is empty.
Expected<std::vector<Tensor>> LoadInputs(const graph::Executor& executor, const std::string& path);

// The largest |got - want| over all outputs, against output.0, output.1, ...
// in a safetensors file. Fails if a reference is missing or has a different
// shape.
Expected<float> MaxAbsError(const std::vector<Tensor>& outputs, const std::string& path);

// Writes outputs as output.0, output.1, ... to a safetensors file.
Status WriteOutputs(const std::vector<Tensor>& outputs, const std::string& path);

struct LatencyStats {
  int iterations = 0;
  double mean_ms = 0;
  double min_ms = 0;
  double p10_ms = 0;
  double median_ms = 0;
  double p90_ms = 0;
};

// Quantiles of per-run wall times in milliseconds (nearest rank).
LatencyStats Summarize(std::vector<double> times_ms);

// Runs `warmup` untimed and `iterations` timed calls.
Expected<LatencyStats> Time(const graph::Executor& executor, const std::vector<Tensor>& inputs,
                            int warmup, int iterations);

// Total time per op type over `runs` runs, slowest first: (op, ms per run, nodes).
struct OpTime {
  std::string op;
  double ms_per_run = 0;
  int nodes = 0;
};
Expected<std::vector<OpTime>> ProfileOps(const graph::Executor& executor,
                                         const std::vector<Tensor>& inputs, int runs);

struct Report {
  std::string model;
  int threads = 0;
  double load_ms = 0;
  std::optional<float> max_abs_error;
  std::optional<LatencyStats> latency;
  std::vector<OpTime> profile;
};

// One line of JSON.
std::string ToJson(const Report& report);

}  // namespace rml::graph_run

#endif  // EXAMPLES_GRAPH_RUN_GRAPH_RUN_H_
