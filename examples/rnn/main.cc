// Trains the RNN and the LSTM on the adding problem and prints both losses.
//   bazel run --config=opt //examples/rnn -- [length] [seed]

#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include "examples/rnn/rnn.h"

int main(int argc, char** argv) {
  rml::examples::RnnOptions options;
  if (argc > 1) options.length = std::strtoll(argv[1], nullptr, 10);
  if (argc > 2) options.seed = std::strtoull(argv[2], nullptr, 10);
  if (argc > 3) options.lr = std::strtof(argv[3], nullptr);
  if (argc > 4) options.epochs = std::strtoll(argv[4], nullptr, 10);
  if (argc > 5) options.hidden_size = std::strtoll(argv[5], nullptr, 10);
  const rml::examples::RnnResult result = rml::examples::TrainRnnAndLstm(options);
  for (std::size_t epoch = 0; epoch < result.lstm_epoch_loss.size(); ++epoch) {
    std::printf("epoch %zu  lstm mse %.4f  rnn mse %.4f\n", epoch + 1,
                result.lstm_epoch_loss[epoch], result.rnn_epoch_loss[epoch]);
  }
  std::printf("sequence length %lld, predicting the mean scores %.4f\n",
              static_cast<long long>(options.length), rml::examples::kAddingBaselineMse);
  std::printf("lstm test mse %.4f\n", result.lstm_test_mse);
  std::printf("rnn  test mse %.4f\n", result.rnn_test_mse);
  return 0;
}
