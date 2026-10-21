#include "examples/graph_run/graph_run.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "rml/core/dtype.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/executor.h"
#include "rml/io/safetensors.h"

namespace rml::graph_run {

Expected<std::vector<Tensor>> LoadInputs(const graph::Executor& executor, const std::string& path) {
  const graph::Graph& g = executor.graph();
  std::vector<Tensor> inputs;
  if (path.empty()) {
    for (int id : g.inputs) {
      const graph::ValueInfo& info = g.values[static_cast<std::size_t>(id)];
      inputs.push_back(Tensor::Zeros(info.shape, info.dtype));
    }
    return inputs;
  }
  RML_ASSIGN_OR_RETURN(io::SafetensorsReader file, io::SafetensorsReader::Open(path));
  for (std::size_t i = 0; i < g.inputs.size(); ++i) {
    RML_ASSIGN_OR_RETURN(Tensor t, file.Get("input." + std::to_string(i)));
    inputs.push_back(std::move(t));
  }
  return inputs;
}

Expected<float> MaxAbsError(const std::vector<Tensor>& outputs, const std::string& path) {
  RML_ASSIGN_OR_RETURN(io::SafetensorsReader file, io::SafetensorsReader::Open(path));
  float worst = 0;
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    RML_ASSIGN_OR_RETURN(Tensor want, file.Get("output." + std::to_string(i)));
    const Tensor got = outputs[i].Contiguous();
    if (got.shape() != want.shape() || got.dtype() != want.dtype()) {
      return InvalidArgumentError("output." + std::to_string(i) + " is " +
                                  graph::TypeString(got.dtype(), got.shape()) + ", reference is " +
                                  graph::TypeString(want.dtype(), want.shape()));
    }
    const Tensor g32 = got.To(DType::kF32);
    const Tensor w32 = want.To(DType::kF32);
    for (std::int64_t j = 0; j < got.numel(); ++j) {
      worst = std::max(worst, std::abs(g32.data<float>()[j] - w32.data<float>()[j]));
    }
  }
  return worst;
}

Status WriteOutputs(const std::vector<Tensor>& outputs, const std::string& path) {
  io::NamedTensors named;
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    named.emplace_back("output." + std::to_string(i), outputs[i]);
  }
  return io::WriteSafetensors(path, named);
}

LatencyStats Summarize(std::vector<double> times_ms) {
  LatencyStats s;
  if (times_ms.empty()) return s;
  std::sort(times_ms.begin(), times_ms.end());
  const auto rank = [&](double q) {
    const auto i = static_cast<std::size_t>(std::ceil(q * static_cast<double>(times_ms.size())));
    return times_ms[std::min(times_ms.size() - 1, i == 0 ? 0 : i - 1)];
  };
  s.iterations = static_cast<int>(times_ms.size());
  double sum = 0;
  for (double t : times_ms) sum += t;
  s.mean_ms = sum / static_cast<double>(times_ms.size());
  s.min_ms = times_ms.front();
  s.p10_ms = rank(0.1);
  s.median_ms = rank(0.5);
  s.p90_ms = rank(0.9);
  return s;
}

Expected<LatencyStats> Time(const graph::Executor& executor, const std::vector<Tensor>& inputs,
                            int warmup, int iterations) {
  for (int i = 0; i < warmup; ++i) RML_RETURN_IF_ERROR(executor.Run(inputs).status());
  std::vector<double> times;
  times.reserve(static_cast<std::size_t>(iterations));
  for (int i = 0; i < iterations; ++i) {
    const auto start = std::chrono::steady_clock::now();
    RML_RETURN_IF_ERROR(executor.Run(inputs).status());
    const std::chrono::duration<double, std::milli> elapsed =
        std::chrono::steady_clock::now() - start;
    times.push_back(elapsed.count());
  }
  return Summarize(std::move(times));
}

Expected<std::vector<OpTime>> ProfileOps(const graph::Executor& executor,
                                         const std::vector<Tensor>& inputs, int runs) {
  std::vector<double> node_ms;
  for (int i = 0; i < runs; ++i) {
    RML_RETURN_IF_ERROR(executor.RunProfiled(inputs, node_ms).status());
  }
  std::map<std::string, OpTime> by_op;
  const std::vector<graph::Executor::StepInfo> steps = executor.step_info();
  for (std::size_t n = 0; n < steps.size(); ++n) {
    OpTime& t = by_op[steps[n].label];
    t.op = steps[n].label;
    t.ms_per_run += node_ms[n] / std::max(runs, 1);
    t.nodes += steps[n].nodes;
  }
  std::vector<OpTime> out;
  for (auto& [op, t] : by_op) out.push_back(t);
  std::sort(out.begin(), out.end(),
            [](const OpTime& a, const OpTime& b) { return a.ms_per_run > b.ms_per_run; });
  return out;
}

std::string ToJson(const Report& report) {
  nlohmann::json j = {
      {"model", report.model}, {"threads", report.threads}, {"load_ms", report.load_ms}};
  if (report.max_abs_error) j["max_abs_error"] = *report.max_abs_error;
  if (report.latency) {
    const LatencyStats& s = *report.latency;
    j["iterations"] = s.iterations;
    j["mean_ms"] = s.mean_ms;
    j["min_ms"] = s.min_ms;
    j["p10_ms"] = s.p10_ms;
    j["median_ms"] = s.median_ms;
    j["p90_ms"] = s.p90_ms;
  }
  if (!report.profile.empty()) {
    nlohmann::json ops = nlohmann::json::array();
    for (const OpTime& t : report.profile) {
      ops.push_back({{"op", t.op}, {"ms_per_run", t.ms_per_run}, {"nodes", t.nodes}});
    }
    j["profile"] = ops;
  }
  return j.dump();
}

}  // namespace rml::graph_run
