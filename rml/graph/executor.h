#ifndef RML_GRAPH_EXECUTOR_H_
#define RML_GRAPH_EXECUTOR_H_

// Runs a loaded rml-graph: compiles every node once (checking its op,
// attributes and the recorded shapes), then evaluates the nodes in order on
// each call, releasing each value after its last reader. Released buffers go
// to the executor's BufferPool, so repeated runs reuse warm memory.

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rml/core/buffer_pool.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/graph.h"
#include "rml/graph/ops.h"

namespace rml::graph {

struct ExecutorOptions {
  // Fuse runs of elementwise nodes into single tiled programs (fusion.h).
  bool fuse = true;
  // Run a graph whose examples are provably independent (batch_split.h) as
  // parts of the batch, spread over the threads.
  bool split_batch = true;
};

class Executor {
 public:
  static Expected<Executor> Create(Graph graph, ExecutorOptions options = {});

  // `inputs` follow graph().inputs and must match their recorded dtype and
  // shape. Outputs are contiguous.
  Expected<std::vector<Tensor>> Run(std::span<const Tensor> inputs) const;

  // Run, adding each step's wall time in milliseconds to step_ms[i] (sized
  // to the step count), for profiling. The parts of a split batch run one
  // after the other and add up.
  Expected<std::vector<Tensor>> RunProfiled(std::span<const Tensor> inputs,
                                            std::vector<double>& step_ms) const;

  // What each step runs: one node's op, or "fused(...)" for a fused group,
  // and how many graph nodes it covers.
  struct StepInfo {
    std::string label;
    int nodes = 1;
  };
  std::vector<StepInfo> step_info() const;

  const Graph& graph() const { return graph_; }

  // How many parts of the batch run independently; 1 if it is not split.
  std::int64_t batch_parts() const { return parts_; }

 private:
  struct Step {
    StepInfo info;
    Kernel kernel;
    std::vector<int> inputs;
    std::vector<int> outputs;
    std::vector<int> release = {};    // Values whose last reader is this step.
    std::vector<bool> last_use = {};  // Per input: whether it can be moved from.
  };

  Executor() = default;
  static Expected<Executor> Compile(Graph graph, const ExecutorOptions& options);
  Status CheckInputs(std::span<const Tensor> inputs) const;
  // Runs the steps; intermediates come from the current buffer pool.
  Expected<std::vector<Tensor>> RunSteps(std::span<const Tensor> inputs,
                                         std::vector<double>* step_ms) const;
  Expected<std::vector<Tensor>> RunParts(std::span<const Tensor> inputs,
                                         std::vector<double>* step_ms) const;
  Expected<std::vector<Tensor>> RunImpl(std::span<const Tensor> inputs,
                                        std::vector<double>* step_ms) const;

  Graph graph_;
  std::vector<Step> steps_;
  // Intermediates of one run go back here for the next run to reuse.
  std::shared_ptr<BufferPool> pool_ = std::make_shared<BufferPool>();

  // A split batch: graph_ describes the whole, steps_ is empty, and part_ runs
  // one of parts_ equal parts. Each lane is a loop taking parts in turn, with
  // its own pool so its buffers stay in one core's cache.
  std::int64_t parts_ = 1;
  std::shared_ptr<const Executor> part_;
  std::vector<std::shared_ptr<BufferPool>> lane_pools_;
};

}  // namespace rml::graph

#endif  // RML_GRAPH_EXECUTOR_H_
