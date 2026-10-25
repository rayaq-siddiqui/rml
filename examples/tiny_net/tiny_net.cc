#include "examples/tiny_net/tiny_net.h"

#include <algorithm>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/executor.h"
#include "rml/graph/graph.h"

namespace rml::tiny_net {

Weights DummyWeights() {
  Weights w{.w1 = Tensor::Zeros(Shape{kDimIn, kDimHidden}),
            .b1 = Tensor::Zeros(Shape{kDimHidden}),
            .w2 = Tensor::Zeros(Shape{kDimHidden, kDimOut}),
            .b2 = Tensor::Zeros(Shape{kDimOut})};
  for (std::int64_t i = 0; i < kDimIn; ++i) {
    for (std::int64_t j = 0; j < kDimHidden; ++j) {
      w.w1.At<float>({i, j}) = (static_cast<float>((4 * i + j) % 7) - 2.5f) / 4;
    }
  }
  for (std::int64_t j = 0; j < kDimHidden; ++j) {
    w.b1.At<float>({j}) = static_cast<float>(j % 3 + 1) / 8;
  }
  for (std::int64_t i = 0; i < kDimHidden; ++i) {
    for (std::int64_t j = 0; j < kDimOut; ++j) {
      w.w2.At<float>({i, j}) = (static_cast<float>((3 * i + j) % 5) - 1.5f) / 4;
    }
  }
  for (std::int64_t j = 0; j < kDimOut; ++j) {
    w.b2.At<float>({j}) = -static_cast<float>(j + 1) / 8;
  }
  return w;
}

Tensor DummyInput() {
  Tensor x = Tensor::Zeros(Shape{kBatch, kDimIn});
  for (std::int64_t n = 0; n < kBatch; ++n) {
    for (std::int64_t i = 0; i < kDimIn; ++i) {
      x.At<float>({n, i}) = static_cast<float>(kDimIn * n + i - 3) / 2 + 0.25f;
    }
  }
  return x;
}

Tensor ReferenceForward(const Weights& weights, const Tensor& x) {
  Tensor y = Tensor::Zeros(Shape{kBatch, kDimOut});
  for (std::int64_t n = 0; n < kBatch; ++n) {
    std::vector<float> hidden(kDimHidden);
    for (std::int64_t j = 0; j < kDimHidden; ++j) {
      float sum = weights.b1.At<float>({j});
      for (std::int64_t i = 0; i < kDimIn; ++i) {
        sum += x.At<float>({n, i}) * weights.w1.At<float>({i, j});
      }
      hidden[j] = std::max(sum, 0.0f);
    }
    for (std::int64_t k = 0; k < kDimOut; ++k) {
      float sum = weights.b2.At<float>({k});
      for (std::int64_t j = 0; j < kDimHidden; ++j) {
        sum += hidden[j] * weights.w2.At<float>({j, k});
      }
      y.At<float>({n, k}) = sum;
    }
  }
  return y;
}

Expected<graph::Executor> Load(const std::string& stem, graph::ExecutorOptions options) {
  RML_ASSIGN_OR_RETURN(graph::Graph graph, graph::LoadGraph(stem));
  if (graph.inputs.size() != 1 || graph.outputs.size() != 1) {
    return InvalidArgumentError(stem + ": tiny_net takes one input and gives one output");
  }
  return graph::Executor::Create(std::move(graph), options);
}

Expected<Tensor> Infer(const graph::Executor& executor, const Tensor& x) {
  RML_ASSIGN_OR_RETURN(std::vector<Tensor> outputs, executor.Run(std::span<const Tensor>(&x, 1)));
  if (outputs.size() != 1 || outputs[0].shape() != Shape{kBatch, kDimOut}) {
    return InternalError("tiny_net output is not [2, 3]");
  }
  return std::move(outputs[0]);
}

}  // namespace rml::tiny_net
