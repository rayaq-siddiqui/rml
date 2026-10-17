#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include "examples/rag/rag.h"

int main(int argc, char** argv) {
  rml::examples::RagOptions options;
  if (argc > 1) options.seed = std::strtoull(argv[1], nullptr, 10);
  if (argc > 2) options.top_k = std::strtoll(argv[2], nullptr, 10);
  if (argc > 3) options.query_noise = std::strtof(argv[3], nullptr);
  if (argc > 4) options.epochs = std::strtoll(argv[4], nullptr, 10);
  if (argc > 5) options.lr = std::strtof(argv[5], nullptr);
  if (argc > 6) options.train_size = std::strtoll(argv[6], nullptr, 10);
  const rml::examples::RagResult result = rml::examples::CompareRagAndClosedBook(options);
  std::printf("%lld parameters in each model; retriever recall@%lld %.1f%%\n",
              static_cast<long long>(result.parameters), static_cast<long long>(options.top_k),
              100 * result.recall);
  for (std::size_t epoch = 0; epoch < result.rag_loss.size(); ++epoch) {
    std::printf("epoch %zu  loss: retrieval-augmented %.4f  closed-book %.4f\n", epoch + 1,
                result.rag_loss[epoch], result.closed_book_loss[epoch]);
  }
  std::printf("accuracy             seen facts  held-out entities  edited facts\n");
  std::printf("  retrieval-augmented  %5.1f%%        %5.1f%%           %5.1f%%\n",
              100 * result.rag.seen, 100 * result.rag.unseen, 100 * result.rag.updated);
  std::printf("  closed-book          %5.1f%%        %5.1f%%           %5.1f%%\n",
              100 * result.closed_book.seen, 100 * result.closed_book.unseen,
              100 * result.closed_book.updated);
  std::printf(
      "  (chance %.1f%%; the closed-book model gives the pre-edit value %.1f%% of the "
      "time)\n",
      100.0 / rml::examples::kRagValues, 100 * result.closed_book_stale);
  return 0;
}
