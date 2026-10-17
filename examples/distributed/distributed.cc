#include "examples/distributed/distributed.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/thread_pool.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

struct Layout {
  std::size_t w1, b1, w2, b2, total;
};

Layout LayoutOf(const MlpShape& s) {
  Layout l{};
  l.w1 = 0;
  l.b1 = l.w1 + static_cast<std::size_t>(s.hidden) * static_cast<std::size_t>(s.inputs);
  l.w2 = l.b1 + static_cast<std::size_t>(s.hidden);
  l.b2 = l.w2 + static_cast<std::size_t>(s.classes) * static_cast<std::size_t>(s.hidden);
  l.total = l.b2 + static_cast<std::size_t>(s.classes);
  return l;
}

// Hidden activations (ReLU) and class logits of one row.
void Forward(const MlpShape& s, const Layout& l, const float* p, const float* x, float* hidden,
             float* logits) {
  for (int h = 0; h < s.hidden; ++h) {
    const float* w = p + l.w1 + static_cast<std::size_t>(h) * static_cast<std::size_t>(s.inputs);
    float z = p[l.b1 + static_cast<std::size_t>(h)];
    for (int i = 0; i < s.inputs; ++i) z += w[i] * x[i];
    hidden[h] = std::max(z, 0.0f);
  }
  for (int c = 0; c < s.classes; ++c) {
    const float* w = p + l.w2 + static_cast<std::size_t>(c) * static_cast<std::size_t>(s.hidden);
    float z = p[l.b2 + static_cast<std::size_t>(c)];
    for (int h = 0; h < s.hidden; ++h) z += w[h] * hidden[h];
    logits[c] = z;
  }
}

std::pair<std::size_t, std::size_t> Chunk(std::size_t n, std::size_t k, std::size_t c) {
  return {n * c / k, n * (c + 1) / k};
}

std::int64_t ChunkSize(std::size_t n, std::size_t k, std::size_t c) {
  const auto [begin, end] = Chunk(n, k, c);
  return static_cast<std::int64_t>(end - begin);
}

}  // namespace

std::int64_t ParameterCount(const MlpShape& shape) {
  return static_cast<std::int64_t>(LayoutOf(shape).total);
}

std::vector<float> InitParameters(const MlpShape& shape, std::uint64_t seed) {
  const Layout l = LayoutOf(shape);
  std::vector<float> p(l.total, 0.0f);
  random::Generator gen(seed, /*stream=*/62);
  const float scale1 = std::sqrt(2.0f / static_cast<float>(shape.inputs));
  const float scale2 = std::sqrt(1.0f / static_cast<float>(shape.hidden));
  for (std::size_t i = l.w1; i < l.b1; ++i) p[i] = scale1 * gen.NextNormal();
  for (std::size_t i = l.w2; i < l.b2; ++i) p[i] = scale2 * gen.NextNormal();
  return p;
}

Dataset MakeDataset(const MlpShape& shape, std::int64_t n, std::uint64_t seed) {
  MlpShape teacher_shape = shape;
  teacher_shape.hidden = 16;
  const std::vector<float> teacher = InitParameters(teacher_shape, 1'000'003);
  const Layout l = LayoutOf(teacher_shape);
  random::Generator gen(seed, /*stream=*/63);
  Dataset data;
  data.x.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(shape.inputs));
  data.y.resize(static_cast<std::size_t>(n));
  std::vector<float> hidden(static_cast<std::size_t>(teacher_shape.hidden));
  std::vector<float> logits(static_cast<std::size_t>(shape.classes));
  for (std::size_t i = 0; i < data.y.size(); ++i) {
    float* x = data.x.data() + i * static_cast<std::size_t>(shape.inputs);
    for (int j = 0; j < shape.inputs; ++j) x[j] = gen.NextNormal();
    Forward(teacher_shape, l, teacher.data(), x, hidden.data(), logits.data());
    data.y[i] = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  }
  return data;
}

double LossAndGradient(const MlpShape& shape, const std::vector<float>& params, const Dataset& data,
                       const std::vector<std::int64_t>& rows, std::vector<float>* gradient) {
  const Layout l = LayoutOf(shape);
  RML_CHECK(params.size() == l.total && !rows.empty(), "parameters do not match the shape");
  if (gradient != nullptr) gradient->assign(l.total, 0.0f);
  std::vector<float> hidden(static_cast<std::size_t>(shape.hidden));
  std::vector<float> logits(static_cast<std::size_t>(shape.classes));
  std::vector<float> d_hidden(static_cast<std::size_t>(shape.hidden));
  const float inv_n = 1.0f / static_cast<float>(rows.size());
  double loss = 0;
  for (const std::int64_t row : rows) {
    const float* x =
        data.x.data() + static_cast<std::size_t>(row) * static_cast<std::size_t>(shape.inputs);
    const int label = data.y[static_cast<std::size_t>(row)];
    Forward(shape, l, params.data(), x, hidden.data(), logits.data());
    const float top = *std::max_element(logits.begin(), logits.end());
    float total = 0;
    for (float& z : logits) total += (z = std::exp(z - top));
    loss -= std::log(logits[static_cast<std::size_t>(label)] / total);
    if (gradient == nullptr) continue;
    float* g = gradient->data();
    std::fill(d_hidden.begin(), d_hidden.end(), 0.0f);
    for (int c = 0; c < shape.classes; ++c) {
      const float d = (logits[static_cast<std::size_t>(c)] / total - (c == label)) * inv_n;
      const std::size_t w =
          l.w2 + static_cast<std::size_t>(c) * static_cast<std::size_t>(shape.hidden);
      for (int h = 0; h < shape.hidden; ++h) {
        g[w + static_cast<std::size_t>(h)] += d * hidden[static_cast<std::size_t>(h)];
        d_hidden[static_cast<std::size_t>(h)] += d * params[w + static_cast<std::size_t>(h)];
      }
      g[l.b2 + static_cast<std::size_t>(c)] += d;
    }
    for (int h = 0; h < shape.hidden; ++h) {
      if (hidden[static_cast<std::size_t>(h)] <= 0) continue;
      const float d = d_hidden[static_cast<std::size_t>(h)];
      const std::size_t w =
          l.w1 + static_cast<std::size_t>(h) * static_cast<std::size_t>(shape.inputs);
      for (int i = 0; i < shape.inputs; ++i) g[w + static_cast<std::size_t>(i)] += d * x[i];
      g[l.b1 + static_cast<std::size_t>(h)] += d;
    }
  }
  return loss / static_cast<double>(rows.size());
}

double Accuracy(const MlpShape& shape, const std::vector<float>& params, const Dataset& data) {
  const Layout l = LayoutOf(shape);
  std::vector<float> hidden(static_cast<std::size_t>(shape.hidden));
  std::vector<float> logits(static_cast<std::size_t>(shape.classes));
  std::int64_t correct = 0;
  for (std::size_t i = 0; i < data.y.size(); ++i) {
    Forward(shape, l, params.data(), data.x.data() + i * static_cast<std::size_t>(shape.inputs),
            hidden.data(), logits.data());
    correct += std::max_element(logits.begin(), logits.end()) - logits.begin() == data.y[i];
  }
  return static_cast<double>(correct) / static_cast<double>(data.size());
}

std::int64_t RingAllReduce(std::vector<std::vector<float>>& buffers, ThreadPool& pool) {
  const std::size_t k = buffers.size();
  RML_CHECK(k > 0, "need a worker");
  const std::size_t n = buffers[0].size();
  for (const auto& b : buffers) RML_CHECK(b.size() == n, "buffers differ in size");
  std::int64_t sent = 0;
  // Reduce-scatter: on step s worker r adds chunk (r - s - 1) mod k from
  // its left neighbour, which that neighbour finished summing on step s - 1.
  // Within a step every worker writes a different chunk index from the one
  // its right neighbour reads, so the workers run in parallel.
  for (std::size_t s = 0; s + 1 < k; ++s) {
    pool.ParallelFor(0, static_cast<std::int64_t>(k), 1, [&](std::int64_t lo, std::int64_t hi) {
      for (auto r = static_cast<std::size_t>(lo); r < static_cast<std::size_t>(hi); ++r) {
        const std::size_t left = (r + k - 1) % k;
        const auto [begin, end] = Chunk(n, k, (r + 2 * k - s - 1) % k);
        for (std::size_t i = begin; i < end; ++i) buffers[r][i] += buffers[left][i];
      }
    });
    sent += ChunkSize(n, k, (k - s) % k);  // Worker 0's chunk, to worker 1.
  }
  // Worker r now holds the full sum of chunk (r + 1) mod k. All-gather: on
  // step s worker r copies chunk (r - s) mod k from its left neighbour.
  for (std::size_t s = 0; s + 1 < k; ++s) {
    pool.ParallelFor(0, static_cast<std::int64_t>(k), 1, [&](std::int64_t lo, std::int64_t hi) {
      for (auto r = static_cast<std::size_t>(lo); r < static_cast<std::size_t>(hi); ++r) {
        const std::size_t left = (r + k - 1) % k;
        const auto [begin, end] = Chunk(n, k, (r + k - s) % k);
        std::copy(buffers[left].begin() + static_cast<std::ptrdiff_t>(begin),
                  buffers[left].begin() + static_cast<std::ptrdiff_t>(end),
                  buffers[r].begin() + static_cast<std::ptrdiff_t>(begin));
      }
    });
    sent += ChunkSize(n, k, (k + 1 - s) % k);
  }
  const float inv_k = 1.0f / static_cast<float>(k);
  for (auto& b : buffers) {
    for (float& v : b) v *= inv_k;
  }
  return sent;
}

Problem MakeProblem(std::int64_t train_size, std::int64_t test_size, std::uint64_t seed) {
  Problem problem;
  problem.train = MakeDataset(problem.shape, train_size, seed * 2);
  problem.test = MakeDataset(problem.shape, test_size, seed * 2 + 1);
  return problem;
}

TrainResult Train(const Problem& problem, const TrainOptions& options) {
  RML_CHECK(options.workers >= 1 && options.per_worker_batch >= 1 && options.sync_every >= 1,
            "need workers, a batch and a sync interval");
  const auto k = static_cast<std::size_t>(options.workers);
  const std::int64_t global_batch = options.workers * options.per_worker_batch;
  const std::int64_t steps_per_epoch = problem.train.size() / global_batch;
  RML_CHECK(steps_per_epoch > 0, "global batch larger than the training set");
  ThreadPool pool(options.workers);
  random::Generator gen(options.seed, /*stream=*/64);

  std::vector<std::vector<float>> params(k, InitParameters(problem.shape, options.seed));
  std::vector<std::vector<float>> velocity(k, std::vector<float>(params[0].size(), 0.0f));
  std::vector<std::vector<float>> gradients(k);
  std::vector<std::vector<std::int64_t>> shards(
      k, std::vector<std::int64_t>(static_cast<std::size_t>(options.per_worker_batch)));

  TrainResult result;
  for (int epoch = 0; epoch < options.epochs; ++epoch) {
    const std::vector<std::int64_t> order = random::Permutation(problem.train.size(), gen);
    for (std::int64_t step = 0; step < steps_per_epoch; ++step, ++result.steps) {
      for (std::size_t r = 0; r < k; ++r) {
        const auto first = static_cast<std::size_t>(step * global_batch) +
                           r * static_cast<std::size_t>(options.per_worker_batch);
        std::copy_n(order.begin() + static_cast<std::ptrdiff_t>(first), options.per_worker_batch,
                    shards[r].begin());
      }
      pool.ParallelFor(0, options.workers, 1, [&](std::int64_t lo, std::int64_t hi) {
        for (auto r = static_cast<std::size_t>(lo); r < static_cast<std::size_t>(hi); ++r) {
          LossAndGradient(problem.shape, params[r], problem.train, shards[r], &gradients[r]);
        }
      });
      const bool sync_gradients = options.sync_every == 1;
      if (sync_gradients) result.values_sent_per_worker += RingAllReduce(gradients, pool);
      const float warm = options.warmup_steps > 0
                             ? std::min(1.0f, static_cast<float>(result.steps + 1) /
                                                  static_cast<float>(options.warmup_steps))
                             : 1.0f;
      const float lr = options.lr * warm;
      for (std::size_t r = 0; r < k; ++r) {
        for (std::size_t i = 0; i < params[r].size(); ++i) {
          velocity[r][i] = options.momentum * velocity[r][i] + gradients[r][i];
          params[r][i] -= lr * velocity[r][i];
        }
      }
      if (!sync_gradients && (result.steps + 1) % options.sync_every == 0) {
        result.values_sent_per_worker += RingAllReduce(params, pool);
      }
    }
  }
  if (options.sync_every > 1) result.values_sent_per_worker += RingAllReduce(params, pool);
  for (std::size_t r = 1; r < k; ++r) {
    for (std::size_t i = 0; i < params[r].size(); ++i) {
      result.replica_divergence =
          std::max(result.replica_divergence, std::abs(params[r][i] - params[0][i]));
    }
  }
  std::vector<std::int64_t> all(static_cast<std::size_t>(problem.test.size()));
  for (std::size_t i = 0; i < all.size(); ++i) all[i] = static_cast<std::int64_t>(i);
  result.test_loss = LossAndGradient(problem.shape, params[0], problem.test, all, nullptr);
  result.test_accuracy = Accuracy(problem.shape, params[0], problem.test);
  result.params = params[0];
  return result;
}

}  // namespace rml::examples
