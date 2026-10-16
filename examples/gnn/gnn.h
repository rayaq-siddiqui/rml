#ifndef EXAMPLES_GNN_GNN_H_
#define EXAMPLES_GNN_GNN_H_

// A graph convolutional network (Kipf and Welling, 2017) classifying the
// nodes of a graph from a few labelled examples.
// https://rayaq.ca/ml-models/graph-neural-networks
//
// Each GCN layer replaces every node's features with the degree-normalized
// average over itself and its neighbours, then applies a shared linear map:
//   H' = A_hat H W,  A_hat = D^-1/2 (A + I) D^-1/2
// On a graph whose edges mostly join nodes of the same class, the averaging
// cancels the noise in individual node features, so the GCN classifies
// nodes that an MLP on the same features alone cannot.

#include <cstdint>
#include <utility>
#include <vector>

#include "rml/core/tensor.h"

namespace rml::examples {

struct Graph {
  std::int64_t num_nodes = 0;
  std::vector<std::pair<std::int64_t, std::int64_t>> edges;  // Undirected, each once.
  Tensor features;                                           // [num_nodes, feature_size] f32
  Tensor labels;                                             // [num_nodes] i32
};

struct BlockGraphOptions {
  std::int64_t num_classes = 4;
  std::int64_t nodes_per_class = 100;
  float p_in = 0.05f;    // Edge probability within a class.
  float p_out = 0.004f;  // Edge probability across classes.
  std::int64_t feature_size = 16;
  float feature_noise = 2.0f;  // Standard deviation around the class mean.
};

// A stochastic block model: nodes of the same class connect with p_in, others
// with p_out, and each node's features are its class's mean plus noise.
Graph StochasticBlockGraph(const BlockGraphOptions& options, std::uint64_t seed);

// D^-1/2 (A + I) D^-1/2 as a dense [n, n] tensor.
Tensor NormalizedAdjacency(std::int64_t num_nodes,
                           const std::vector<std::pair<std::int64_t, std::int64_t>>& edges);

struct GnnOptions {
  BlockGraphOptions graph;
  std::int64_t labelled_per_class = 10;
  std::int64_t hidden_size = 32;
  std::int64_t epochs = 200;
  float lr = 1e-2f;
  float weight_decay = 5e-4f;
  std::uint64_t seed = 0;
};

struct GnnResult {
  std::vector<float> gcn_loss;  // Training loss per full-batch epoch.
  float gcn_test_accuracy = 0;  // On the nodes without labels.
  float mlp_test_accuracy = 0;
  std::int64_t num_edges = 0;
  float same_class_edge_fraction = 0;
};

// Trains a two-layer GCN and a two-layer MLP of the same width on the
// labelled nodes and evaluates both on the rest.
GnnResult TrainGnn(const GnnOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_GNN_GNN_H_
