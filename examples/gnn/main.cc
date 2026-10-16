#include <cstdio>
#include <cstdlib>

#include "examples/gnn/gnn.h"

int main(int argc, char** argv) {
  rml::examples::GnnOptions options;
  if (argc > 1) options.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.labelled_per_class = std::strtoll(argv[2], nullptr, 10);
  const rml::examples::GnnResult result = rml::examples::TrainGnn(options);
  std::printf("graph: %lld nodes, %lld edges, %.1f%% joining nodes of the same class\n",
              static_cast<long long>(options.graph.num_classes * options.graph.nodes_per_class),
              static_cast<long long>(result.num_edges), 100 * result.same_class_edge_fraction);
  for (std::size_t epoch = 0; epoch < result.gcn_loss.size(); epoch += 25) {
    std::printf("epoch %3zu  gcn loss %.4f\n", epoch + 1, result.gcn_loss[epoch]);
  }
  std::printf("accuracy on unlabelled nodes: gcn %.4f, mlp %.4f\n", result.gcn_test_accuracy,
              result.mlp_test_accuracy);
  return 0;
}
