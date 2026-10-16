#ifndef RML_DATA_PREPROCESSING_H_
#define RML_DATA_PREPROCESSING_H_

// Feature preprocessing fitted on training rows and applied everywhere.
// https://rayaq.ca/ml-models/preprocessing
// https://rayaq.ca/ml-models/missing-data
// https://rayaq.ca/ml-models/class-imbalance
//
// Every transformer works on f32 [N, D] matrices column by column. Fit() on the
// training split only, then Transform() train, validation and test alike.

#include <cstdint>

#include "rml/core/tensor.h"

namespace rml::data {

// x -> (x - mean) / std per column. Constant columns get std 1, so they map
// to zero instead of dividing by zero.
class StandardScaler {
 public:
  void Fit(const Tensor& x);
  Tensor Transform(const Tensor& x) const;
  Tensor InverseTransform(const Tensor& z) const;

  const Tensor& mean() const { return mean_; }
  const Tensor& stddev() const { return stddev_; }

 private:
  Tensor mean_;
  Tensor stddev_;
};

// x -> lo + (x - min) / (max - min) * (hi - lo) per column; constant columns
// map to lo.
class MinMaxScaler {
 public:
  explicit MinMaxScaler(float lo = 0, float hi = 1);

  void Fit(const Tensor& x);
  Tensor Transform(const Tensor& x) const;
  Tensor InverseTransform(const Tensor& z) const;

 private:
  float lo_;
  float hi_;
  Tensor min_;
  Tensor range_;
};

// Replaces NaN entries by the column mean of the non-NaN training values (0
// for a column with none).
class MeanImputer {
 public:
  void Fit(const Tensor& x);
  Tensor Transform(const Tensor& x) const;

  const Tensor& fill() const { return fill_; }

 private:
  Tensor fill_;
};

// i32 labels [...] -> f32 [..., num_classes] with a single 1 per row.
Tensor OneHot(const Tensor& labels, std::int64_t num_classes);

// Per-class loss weights n / (num_classes * count_c) for i32 labels [N]: the
// weighted classes contribute equally in total. A class that never appears
// gets weight 0.
Tensor BalancedClassWeights(const Tensor& labels, std::int64_t num_classes);

}  // namespace rml::data

#endif  // RML_DATA_PREPROCESSING_H_
