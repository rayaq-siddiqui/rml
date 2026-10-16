#ifndef RML_RANDOM_DISTRIBUTIONS_H_
#define RML_RANDOM_DISTRIBUTIONS_H_

// Probability distributions: sampling, log-probability, entropy and KL.
// https://rayaq.ca/ml-models/probability-and-distributions
// https://rayaq.ca/ml-models/entropy-and-kl
//
// Entropy and KL divergence are in nats. Sampling draws from a Generator in
// row-major element order, so a fixed seed gives a fixed tensor.

#include <cstdint>
#include <vector>

#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/philox.h"

namespace rml::random {

// f32 tensors of independent draws.
Tensor Uniform(const Shape& shape, Generator& gen, float low = 0, float high = 1);
Tensor Normal(const Shape& shape, Generator& gen, float mean = 0, float stddev = 1);

// A uniformly random permutation of 0..n-1 (Fisher-Yates).
std::vector<std::int64_t> Permutation(std::int64_t n, Generator& gen);

// N(mean, stddev^2) with scalar parameters.
class NormalDistribution {
 public:
  NormalDistribution(float mean, float stddev);

  float mean() const { return mean_; }
  float stddev() const { return stddev_; }

  Tensor Sample(const Shape& shape, Generator& gen) const;
  // log p(x) = -(x - mean)^2 / (2 stddev^2) - log(stddev) - log(2 pi) / 2, elementwise.
  Tensor LogProb(const Tensor& x) const;
  // log(stddev sqrt(2 pi e)).
  float Entropy() const;

 private:
  float mean_;
  float stddev_;
};

// Independent Bernoulli(p) per element of `probs`; outcomes are 0 or 1 as f32.
class Bernoulli {
 public:
  explicit Bernoulli(Tensor probs);
  static Bernoulli FromLogits(const Tensor& logits);

  const Tensor& probs() const { return probs_; }

  Tensor Sample(Generator& gen) const;
  // log p if x = 1, log(1 - p) if x = 0; finite whenever the outcome is possible.
  Tensor LogProb(const Tensor& x) const;
  // -p log p - (1 - p) log(1 - p), with 0 log 0 = 0.
  Tensor Entropy() const;

 private:
  Tensor probs_;
};

// Categorical over the last axis of `probs`; leading axes are a batch.
// Probabilities are normalized to sum to 1 along the last axis.
class Categorical {
 public:
  explicit Categorical(const Tensor& probs);
  static Categorical FromLogits(const Tensor& logits);

  const Tensor& probs() const { return probs_; }
  std::int64_t num_categories() const { return probs_.dim(-1); }

  // An i32 tensor of category indices with the batch shape.
  Tensor Sample(Generator& gen) const;
  // `index` is i32 with the batch shape; returns log p[index] as f32.
  Tensor LogProb(const Tensor& index) const;
  // -sum_k p_k log p_k over the last axis.
  Tensor Entropy() const;

 private:
  Tensor probs_;
};

// KL(p || q) = E_p[log p - log q]; zero exactly when p = q, and not symmetric.
float KlDivergence(const NormalDistribution& p, const NormalDistribution& q);
Tensor KlDivergence(const Bernoulli& p, const Bernoulli& q);
Tensor KlDivergence(const Categorical& p, const Categorical& q);

}  // namespace rml::random

#endif  // RML_RANDOM_DISTRIBUTIONS_H_
