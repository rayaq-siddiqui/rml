#include "rml/random/distributions.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::random {
namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

// x log x, extended by continuity to 0 at x = 0.
double XLogX(double x) { return x > 0 ? x * std::log(x) : 0.0; }

// x log(x / y) with 0 log(0 / y) = 0 and x log(x / 0) = inf for x > 0.
double XLogXOverY(double x, double y) {
  if (x <= 0) return 0.0;
  if (y <= 0) return kInf;
  return x * std::log(x / y);
}

Tensor F32Contiguous(const Tensor& x, const char* what) {
  RML_CHECK(x.dtype() == DType::kF32,
            std::string(what) + " must be f32, got " + std::string(DTypeName(x.dtype())));
  return x.Contiguous();
}

Shape BatchShape(const Tensor& probs) {
  Shape batch = probs.shape();
  batch.Erase(probs.rank() - 1);
  return batch;
}

}  // namespace

Tensor Uniform(const Shape& shape, Generator& gen, float low, float high) {
  RML_CHECK(low <= high, "Uniform needs low <= high");
  Tensor out = Tensor::Empty(shape);
  float* p = out.data<float>();
  for (std::int64_t i = 0; i < out.numel(); ++i) p[i] = low + (high - low) * gen.NextFloat();
  return out;
}

Tensor Normal(const Shape& shape, Generator& gen, float mean, float stddev) {
  RML_CHECK(stddev >= 0, "Normal needs stddev >= 0");
  Tensor out = Tensor::Empty(shape);
  float* p = out.data<float>();
  for (std::int64_t i = 0; i < out.numel(); ++i) p[i] = mean + stddev * gen.NextNormal();
  return out;
}

std::vector<std::int64_t> Permutation(std::int64_t n, Generator& gen) {
  RML_CHECK(n >= 0, "Permutation needs n >= 0");
  std::vector<std::int64_t> order(static_cast<std::size_t>(n));
  for (std::int64_t i = 0; i < n; ++i) order[i] = i;
  for (std::int64_t i = n - 1; i > 0; --i) {
    auto j = static_cast<std::int64_t>(gen.UniformInt(static_cast<std::uint64_t>(i) + 1));
    std::swap(order[i], order[j]);
  }
  return order;
}

// --- NormalDistribution ---

NormalDistribution::NormalDistribution(float mean, float stddev) : mean_(mean), stddev_(stddev) {
  RML_CHECK(stddev > 0, "NormalDistribution needs stddev > 0");
}

Tensor NormalDistribution::Sample(const Shape& shape, Generator& gen) const {
  return Normal(shape, gen, mean_, stddev_);
}

Tensor NormalDistribution::LogProb(const Tensor& x) const {
  Tensor in = F32Contiguous(x, "x");
  Tensor out = Tensor::Empty(in.shape());
  const float* xp = in.data<float>();
  float* p = out.data<float>();
  const double log_norm = std::log(stddev_) + 0.5 * std::log(2 * std::numbers::pi);
  for (std::int64_t i = 0; i < in.numel(); ++i) {
    double z = (xp[i] - mean_) / static_cast<double>(stddev_);
    p[i] = static_cast<float>(-0.5 * z * z - log_norm);
  }
  return out;
}

float NormalDistribution::Entropy() const {
  return static_cast<float>(std::log(stddev_) +
                            0.5 * std::log(2 * std::numbers::pi * std::numbers::e));
}

float KlDivergence(const NormalDistribution& p, const NormalDistribution& q) {
  double var_p = static_cast<double>(p.stddev()) * p.stddev();
  double var_q = static_cast<double>(q.stddev()) * q.stddev();
  double diff = static_cast<double>(p.mean()) - q.mean();
  return static_cast<float>(std::log(q.stddev() / static_cast<double>(p.stddev())) +
                            (var_p + diff * diff) / (2 * var_q) - 0.5);
}

// --- Bernoulli ---

Bernoulli::Bernoulli(Tensor probs) : probs_(F32Contiguous(probs, "probs")) {
  const float* p = probs_.data<float>();
  for (std::int64_t i = 0; i < probs_.numel(); ++i) {
    RML_CHECK(p[i] >= 0 && p[i] <= 1,
              "Bernoulli probability out of [0, 1]: " + std::to_string(p[i]));
  }
}

Bernoulli Bernoulli::FromLogits(const Tensor& logits) { return Bernoulli(Sigmoid(logits)); }

Tensor Bernoulli::Sample(Generator& gen) const {
  Tensor out = Tensor::Empty(probs_.shape());
  const float* p = probs_.data<float>();
  float* o = out.data<float>();
  for (std::int64_t i = 0; i < out.numel(); ++i) o[i] = gen.NextFloat() < p[i] ? 1.0f : 0.0f;
  return out;
}

Tensor Bernoulli::LogProb(const Tensor& x) const {
  RML_CHECK(x.shape() == probs_.shape(), "LogProb shape " + x.shape().ToString() +
                                             " does not match probs " + probs_.shape().ToString());
  Tensor in = F32Contiguous(x, "x");
  Tensor out = Tensor::Empty(in.shape());
  const float* xp = in.data<float>();
  const float* p = probs_.data<float>();
  float* o = out.data<float>();
  for (std::int64_t i = 0; i < in.numel(); ++i) {
    RML_CHECK(xp[i] == 0 || xp[i] == 1,
              "Bernoulli outcome must be 0 or 1, got " + std::to_string(xp[i]));
    o[i] = xp[i] == 1 ? std::log(p[i]) : std::log1p(-p[i]);
  }
  return out;
}

Tensor Bernoulli::Entropy() const {
  Tensor out = Tensor::Empty(probs_.shape());
  const float* p = probs_.data<float>();
  float* o = out.data<float>();
  for (std::int64_t i = 0; i < out.numel(); ++i) {
    o[i] = static_cast<float>(-XLogX(p[i]) - XLogX(1.0 - p[i]));
  }
  return out;
}

Tensor KlDivergence(const Bernoulli& p, const Bernoulli& q) {
  RML_CHECK(p.probs().shape() == q.probs().shape(), "KlDivergence shape mismatch");
  Tensor out = Tensor::Empty(p.probs().shape());
  const float* pp = p.probs().data<float>();
  const float* qp = q.probs().data<float>();
  float* o = out.data<float>();
  for (std::int64_t i = 0; i < out.numel(); ++i) {
    o[i] = static_cast<float>(XLogXOverY(pp[i], qp[i]) + XLogXOverY(1.0 - pp[i], 1.0 - qp[i]));
  }
  return out;
}

// --- Categorical ---

Categorical::Categorical(const Tensor& probs) {
  RML_CHECK(probs.rank() >= 1, "Categorical needs at least one axis");
  RML_CHECK(probs.dim(-1) > 0, "Categorical needs at least one category");
  probs_ = F32Contiguous(probs, "probs").Clone();
  const std::int64_t k = num_categories();
  float* p = probs_.data<float>();
  for (std::int64_t row = 0; row < probs_.numel() / k; ++row) {
    float* r = p + row * k;
    double sum = 0;
    for (std::int64_t i = 0; i < k; ++i) {
      RML_CHECK(r[i] >= 0, "Categorical probability is negative: " + std::to_string(r[i]));
      sum += r[i];
    }
    RML_CHECK(sum > 0, "Categorical probabilities sum to zero");
    for (std::int64_t i = 0; i < k; ++i) r[i] = static_cast<float>(r[i] / sum);
  }
}

Categorical Categorical::FromLogits(const Tensor& logits) {
  return Categorical(Softmax(logits, -1));
}

Tensor Categorical::Sample(Generator& gen) const {
  const std::int64_t k = num_categories();
  Tensor out = Tensor::Empty(BatchShape(probs_), DType::kI32);
  const float* p = probs_.data<float>();
  std::int32_t* o = out.data<std::int32_t>();
  for (std::int64_t row = 0; row < out.numel(); ++row) {
    // Inverse CDF. If rounding leaves u above the last partial sum, take the
    // last category with nonzero probability.
    const float* r = p + row * k;
    double u = gen.NextDouble();
    double cumulative = 0;
    std::int64_t chosen = -1;
    for (std::int64_t i = 0; i < k; ++i) {
      if (r[i] == 0) continue;
      chosen = i;
      cumulative += r[i];
      if (u < cumulative) break;
    }
    o[row] = static_cast<std::int32_t>(chosen);
  }
  return out;
}

Tensor Categorical::LogProb(const Tensor& index) const {
  RML_CHECK(index.dtype() == DType::kI32, "Categorical index must be i32");
  RML_CHECK(index.shape() == BatchShape(probs_), "index shape " + index.shape().ToString() +
                                                     " does not match batch shape " +
                                                     BatchShape(probs_).ToString());
  Tensor idx = index.Contiguous();
  const std::int64_t k = num_categories();
  Tensor out = Tensor::Empty(idx.shape());
  const float* p = probs_.data<float>();
  const std::int32_t* ip = idx.data<std::int32_t>();
  float* o = out.data<float>();
  for (std::int64_t row = 0; row < out.numel(); ++row) {
    RML_CHECK(ip[row] >= 0 && ip[row] < k, "category " + std::to_string(ip[row]) +
                                               " out of range [0, " + std::to_string(k) + ")");
    o[row] = std::log(p[row * k + ip[row]]);
  }
  return out;
}

Tensor Categorical::Entropy() const {
  const std::int64_t k = num_categories();
  Tensor out = Tensor::Empty(BatchShape(probs_));
  const float* p = probs_.data<float>();
  float* o = out.data<float>();
  for (std::int64_t row = 0; row < out.numel(); ++row) {
    double h = 0;
    for (std::int64_t i = 0; i < k; ++i) h -= XLogX(p[row * k + i]);
    o[row] = static_cast<float>(h);
  }
  return out;
}

Tensor KlDivergence(const Categorical& p, const Categorical& q) {
  RML_CHECK(p.probs().shape() == q.probs().shape(), "KlDivergence shape mismatch");
  const std::int64_t k = p.num_categories();
  Tensor out = Tensor::Empty(BatchShape(p.probs()));
  const float* pp = p.probs().data<float>();
  const float* qp = q.probs().data<float>();
  float* o = out.data<float>();
  for (std::int64_t row = 0; row < out.numel(); ++row) {
    double kl = 0;
    for (std::int64_t i = 0; i < k; ++i) kl += XLogXOverY(pp[row * k + i], qp[row * k + i]);
    o[row] = static_cast<float>(kl);
  }
  return out;
}

}  // namespace rml::random
