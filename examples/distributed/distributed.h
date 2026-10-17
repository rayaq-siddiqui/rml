#ifndef EXAMPLES_DISTRIBUTED_DISTRIBUTED_H_
#define EXAMPLES_DISTRIBUTED_DISTRIBUTED_H_

// Distributed training: data-parallel SGD over workers that average their
// gradients with a ring all-reduce, simulated on threads in one process.
// https://rayaq.ca/ml-models/distributed-training
//
// Every worker holds a replica of a one-hidden-layer MLP. Each step the
// global batch is split into equal shards, each worker computes the mean
// gradient of its shard, and a ring all-reduce leaves every worker with the
// average, which is the gradient of the whole batch; the replicas then take
// the same SGD step and stay identical. The ring cuts the N gradient values
// into one chunk per worker and passes chunks around the ring twice, first
// summing (reduce-scatter) and then copying the sums back (all-gather), so
// each worker sends 2 (K - 1) / K * N values a step whatever K is, where a
// parameter server would receive K * N.
//
// Three experiments: the same 256-example batch split over 1, 2, 4 and 8
// workers, which must train the same model; 32 examples per worker with
// more workers, so the global batch grows, at a fixed learning rate and at
// a linearly scaled one with warmup; and local SGD, where workers step on
// their own gradients and average parameters only every H steps, sending
// H times less.
//
// RESULTS (seeds 0-3, 32768 training examples, 5 epochs, 1348 parameters):
// splitting the 256-example batch over 1, 2, 4 or 8 workers gives the same
// test loss to three decimals (0.140-0.162), while each worker sends 0,
// 1348, 2022 and 2359 values a step, approaching 2N. With 32 examples per
// worker and the learning rate held at 0.02, more workers mean fewer, larger
// steps per epoch, and test accuracy falls from 93-95% (K = 1) to 90-91%,
// 84-85% and 75-76% at K = 4, 16 and 64. Scaling the rate with K after a
// one-epoch warmup recovers 94-95% at K = 4 and 16 and 92-93% at K = 64,
// in 1/64 of the steps. Local SGD with eight workers matches synchronous
// training at H = 4 (93-94%) on a quarter of the traffic and loses 1-2
// points at H = 16 and 2-3 at H = 64. The model is far too small for
// threads to pay off here; the point is the arithmetic, not the speed.

#include <cstdint>
#include <vector>

namespace rml {
class ThreadPool;
}  // namespace rml

namespace rml::examples {

struct MlpShape {
  int inputs = 16;
  int hidden = 64;
  int classes = 4;
};

// Parameters are one flat vector: W1 [hidden, inputs], b1, W2 [classes,
// hidden], b2.
std::int64_t ParameterCount(const MlpShape& shape);
std::vector<float> InitParameters(const MlpShape& shape, std::uint64_t seed);

struct Dataset {
  std::vector<float> x;  // [n, inputs], row major.
  std::vector<int> y;
  std::int64_t size() const { return static_cast<std::int64_t>(y.size()); }
};

// Gaussian inputs labelled by the argmax of a fixed random teacher MLP.
Dataset MakeDataset(const MlpShape& shape, std::int64_t n, std::uint64_t seed);

// Mean cross-entropy over the rows `rows` of `data`; when `gradient` is not
// null it is overwritten with the gradient of that mean.
double LossAndGradient(const MlpShape& shape, const std::vector<float>& params, const Dataset& data,
                       const std::vector<std::int64_t>& rows, std::vector<float>* gradient);
double Accuracy(const MlpShape& shape, const std::vector<float>& params, const Dataset& data);

// Replaces every buffer with the elementwise mean of all of them, by a ring
// all-reduce over buffers.size() workers run on `pool`. Returns the values
// worker 0 sent.
std::int64_t RingAllReduce(std::vector<std::vector<float>>& buffers, ThreadPool& pool);

struct TrainOptions {
  int workers = 1;
  std::int64_t per_worker_batch = 32;
  int epochs = 5;
  float lr = 0.1f;
  float momentum = 0.9f;
  std::int64_t warmup_steps = 0;  // Linear warmup from lr / steps.
  int sync_every = 1;             // > 1 is local SGD, averaging parameters.
  std::uint64_t seed = 0;
};

struct TrainResult {
  double test_accuracy = 0;
  double test_loss = 0;
  std::int64_t steps = 0;
  std::int64_t values_sent_per_worker = 0;
  float replica_divergence = 0;  // Largest parameter gap between replicas.
  std::vector<float> params;     // Of worker 0.
};

struct Problem {
  MlpShape shape;
  Dataset train;
  Dataset test;
};

Problem MakeProblem(std::int64_t train_size, std::int64_t test_size, std::uint64_t seed);
TrainResult Train(const Problem& problem, const TrainOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_DISTRIBUTED_DISTRIBUTED_H_
