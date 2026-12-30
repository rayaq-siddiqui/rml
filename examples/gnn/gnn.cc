#include "examples/gnn/gnn.h"

#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/losses/classification.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/optim/adam.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

// Two layers of (optionally) neighbourhood averaging and a linear map. With
// no adjacency it is a plain MLP, the baseline that sees each node alone.
class TwoLayerNet : public nn::Module {
 public:
  TwoLayerNet(std::int64_t in, std::int64_t hidden, std::int64_t out, random::Generator& gen)
      : first_(RegisterModule("first", std::make_shared<nn::Linear>(in, hidden, gen))),
        second_(RegisterModule("second", std::make_shared<nn::Linear>(hidden, out, gen))) {}

  Variable Forward(const Tensor& features, const Tensor* adjacency) {
    Variable h = Propagate(Variable(features), adjacency);
    h = autograd::Relu(first_->Forward(h));
    return second_->Forward(Propagate(h, adjacency));
  }

 private:
  // A_hat (H W) equals (A_hat H) W; propagating before the linear map keeps
  // the averaging visible as its own step.
  static Variable Propagate(const Variable& h, const Tensor* adjacency) {
    return adjacency == nullptr ? h : autograd::MatMul(Variable(*adjacency), h);
  }

  std::shared_ptr<nn::Linear> first_;
  std::shared_ptr<nn::Linear> second_;
};

Tensor IndexTensor(const std::vector<std::int32_t>& indices) {
  return Tensor::FromValues<std::int32_t>(Shape{static_cast<std::int64_t>(indices.size())},
                                          indices);
}

float Accuracy(const Tensor& logits, const Tensor& labels, const std::vector<std::int32_t>& nodes) {
  const Tensor predicted = ArgMax(logits, -1);
  std::int64_t correct = 0;
  for (const std::int32_t node : nodes) {
    correct += predicted.data<std::int64_t>()[node] == labels.data<std::int32_t>()[node];
  }
  return static_cast<float>(correct) / static_cast<float>(nodes.size());
}

// Full-batch training: every epoch runs the whole graph forward but the loss
// sees only the labelled nodes.
std::vector<float> Train(TwoLayerNet& model, const Graph& graph, const Tensor* adjacency,
                         const std::vector<std::int32_t>& labelled, const GnnOptions& options) {
  optim::AdamW optimizer(model.Parameters(),
                         {.lr = options.lr, .weight_decay = options.weight_decay});
  const Tensor index = IndexTensor(labelled);
  std::vector<std::int32_t> labels;
  for (const std::int32_t node : labelled)
    labels.push_back(graph.labels.data<std::int32_t>()[node]);
  const Tensor targets = IndexTensor(labels);
  std::vector<float> losses;
  for (std::int64_t epoch = 0; epoch < options.epochs; ++epoch) {
    optimizer.ZeroGrad();
    const Variable logits =
        autograd::IndexSelect(model.Forward(graph.features, adjacency), 0, index);
    const Variable loss = losses::CrossEntropyWithLogits(logits, targets);
    loss.Backward();
    optimizer.Step();
    losses.push_back(loss.Item());
  }
  return losses;
}

}  // namespace

Graph StochasticBlockGraph(const BlockGraphOptions& options, std::uint64_t seed) {
  RML_CHECK(options.num_classes > 0 && options.nodes_per_class > 0, "graph must have nodes");
  random::Generator gen(seed, /*stream=*/21);
  const std::int64_t n = options.num_classes * options.nodes_per_class;
  const std::int64_t f = options.feature_size;
  Graph graph{.num_nodes = n,
              .edges = {},
              .features = Tensor::Empty(Shape{n, f}),
              .labels = Tensor::Empty(Shape{n}, DType::kI32)};

  // Each class mean is a random unit-variance direction.
  std::vector<float> means(static_cast<std::size_t>(options.num_classes * f));
  for (float& m : means) m = gen.NextNormal();
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int64_t label = i / options.nodes_per_class;
    graph.labels.data<std::int32_t>()[i] = static_cast<std::int32_t>(label);
    for (std::int64_t j = 0; j < f; ++j) {
      graph.features.data<float>()[i * f + j] =
          means[static_cast<std::size_t>(label * f + j)] + options.feature_noise * gen.NextNormal();
    }
  }
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t j = i + 1; j < n; ++j) {
      const bool same = i / options.nodes_per_class == j / options.nodes_per_class;
      if (gen.NextFloat() < (same ? options.p_in : options.p_out)) graph.edges.emplace_back(i, j);
    }
  }
  return graph;
}

Tensor NormalizedAdjacency(std::int64_t num_nodes,
                           const std::vector<std::pair<std::int64_t, std::int64_t>>& edges) {
  Tensor a = Tensor::Zeros(Shape{num_nodes, num_nodes});
  float* data = a.data<float>();
  for (std::int64_t i = 0; i < num_nodes; ++i) data[i * num_nodes + i] = 1;
  for (const auto& [i, j] : edges) {
    RML_CHECK(0 <= i && i < num_nodes && 0 <= j && j < num_nodes && i != j,
              "edges must join two different nodes of the graph");
    data[i * num_nodes + j] = 1;
    data[j * num_nodes + i] = 1;
  }
  std::vector<float> inv_sqrt_degree(static_cast<std::size_t>(num_nodes));
  for (std::int64_t i = 0; i < num_nodes; ++i) {
    float degree = 0;
    for (std::int64_t j = 0; j < num_nodes; ++j) degree += data[i * num_nodes + j];
    inv_sqrt_degree[static_cast<std::size_t>(i)] = 1 / std::sqrt(degree);
  }
  for (std::int64_t i = 0; i < num_nodes; ++i) {
    for (std::int64_t j = 0; j < num_nodes; ++j) {
      data[i * num_nodes + j] *= inv_sqrt_degree[static_cast<std::size_t>(i)] *
                                 inv_sqrt_degree[static_cast<std::size_t>(j)];
    }
  }
  return a;
}

GnnResult TrainGnn(const GnnOptions& options) {
  const Graph graph = StochasticBlockGraph(options.graph, options.seed);
  const Tensor adjacency = NormalizedAdjacency(graph.num_nodes, graph.edges);

  GnnResult result;
  result.num_edges = static_cast<std::int64_t>(graph.edges.size());
  std::int64_t same = 0;
  for (const auto& [i, j] : graph.edges) {
    same += graph.labels.data<std::int32_t>()[i] == graph.labels.data<std::int32_t>()[j];
  }
  result.same_class_edge_fraction =
      result.num_edges > 0 ? static_cast<float>(same) / static_cast<float>(result.num_edges) : 0;

  // The first labelled_per_class nodes of each class are labelled; nodes are
  // generated independently, so these are a random sample of each class.
  std::vector<std::int32_t> labelled;
  std::vector<std::int32_t> unlabelled;
  for (std::int64_t i = 0; i < graph.num_nodes; ++i) {
    const bool is_labelled = i % options.graph.nodes_per_class < options.labelled_per_class;
    (is_labelled ? labelled : unlabelled).push_back(static_cast<std::int32_t>(i));
  }

  random::Generator init(options.seed, /*stream=*/22);
  const std::int64_t f = options.graph.feature_size;
  const std::int64_t classes = options.graph.num_classes;
  TwoLayerNet gcn(f, options.hidden_size, classes, init);
  TwoLayerNet mlp(f, options.hidden_size, classes, init);
  result.gcn_loss = Train(gcn, graph, &adjacency, labelled, options);
  Train(mlp, graph, nullptr, labelled, options);

  autograd::NoGradGuard no_grad;
  result.gcn_test_accuracy =
      Accuracy(gcn.Forward(graph.features, &adjacency).value(), graph.labels, unlabelled);
  result.mlp_test_accuracy =
      Accuracy(mlp.Forward(graph.features, nullptr).value(), graph.labels, unlabelled);
  return result;
}

}  // namespace rml::examples
