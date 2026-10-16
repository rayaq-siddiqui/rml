#include "rml/data/preprocessing.h"

#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::data {
namespace {

void CheckMatrix(const Tensor& x, const char* what) {
  RML_CHECK(x.rank() == 2 && x.dtype() == DType::kF32,
            std::string(what) + " needs an f32 [N, D] matrix");
}

void CheckFitted(const Tensor& stat, const Tensor& x, const char* what) {
  RML_CHECK(stat.defined(), std::string(what) + ": call Fit() first");
  CheckMatrix(x, what);
  RML_CHECK(x.dim(1) == stat.dim(0), std::string(what) + ": column count differs from Fit()");
}

// 1 where `v` is 0, `v` elsewhere.
Tensor OneIfZero(const Tensor& v) {
  return Where(Equal(v, Tensor::Scalar(0)), Tensor::Scalar(1), v);
}

}  // namespace

void StandardScaler::Fit(const Tensor& x) {
  CheckMatrix(x, "StandardScaler");
  RML_CHECK(x.dim(0) > 0, "StandardScaler needs at least one row");
  mean_ = Mean(x, 0);
  stddev_ = OneIfZero(Sqrt(Mean(Square(Sub(x, mean_)), 0)));
}

Tensor StandardScaler::Transform(const Tensor& x) const {
  CheckFitted(mean_, x, "StandardScaler");
  return Div(Sub(x, mean_), stddev_);
}

Tensor StandardScaler::InverseTransform(const Tensor& z) const {
  CheckFitted(mean_, z, "StandardScaler");
  return Add(Mul(z, stddev_), mean_);
}

MinMaxScaler::MinMaxScaler(float lo, float hi) : lo_(lo), hi_(hi) {
  RML_CHECK(lo < hi, "MinMaxScaler needs lo < hi");
}

void MinMaxScaler::Fit(const Tensor& x) {
  CheckMatrix(x, "MinMaxScaler");
  RML_CHECK(x.dim(0) > 0, "MinMaxScaler needs at least one row");
  min_ = Min(x, 0);
  range_ = OneIfZero(Sub(Max(x, 0), min_));
}

Tensor MinMaxScaler::Transform(const Tensor& x) const {
  CheckFitted(min_, x, "MinMaxScaler");
  return Add(Mul(Div(Sub(x, min_), range_), hi_ - lo_), lo_);
}

Tensor MinMaxScaler::InverseTransform(const Tensor& z) const {
  CheckFitted(min_, z, "MinMaxScaler");
  return Add(Mul(Div(Add(z, -lo_), Tensor::Scalar(hi_ - lo_)), range_), min_);
}

void MeanImputer::Fit(const Tensor& x) {
  CheckMatrix(x, "MeanImputer");
  const Tensor xc = x.Contiguous();
  const std::int64_t rows = xc.dim(0);
  const std::int64_t cols = xc.dim(1);
  const float* v = xc.data<float>();
  fill_ = Tensor::Zeros({cols});
  float* fill = fill_.data<float>();
  for (std::int64_t c = 0; c < cols; ++c) {
    double sum = 0;
    std::int64_t count = 0;
    for (std::int64_t r = 0; r < rows; ++r) {
      const float value = v[r * cols + c];
      if (!std::isnan(value)) {
        sum += value;
        ++count;
      }
    }
    fill[c] = count == 0 ? 0.0f : static_cast<float>(sum / static_cast<double>(count));
  }
}

Tensor MeanImputer::Transform(const Tensor& x) const {
  CheckFitted(fill_, x, "MeanImputer");
  Tensor out = x.Clone();
  const std::int64_t cols = out.dim(1);
  float* v = out.data<float>();
  const float* fill = fill_.data<float>();
  for (std::int64_t i = 0; i < out.numel(); ++i) {
    if (std::isnan(v[i])) v[i] = fill[i % cols];
  }
  return out;
}

Tensor OneHot(const Tensor& labels, std::int64_t num_classes) {
  RML_CHECK(labels.dtype() == DType::kI32, "OneHot needs i32 labels");
  RML_CHECK(num_classes > 0, "num_classes must be positive");
  const Tensor lc = labels.Contiguous();
  std::vector<std::int64_t> dims;
  for (int i = 0; i < lc.rank(); ++i) dims.push_back(lc.dim(i));
  dims.push_back(num_classes);
  Tensor out = Tensor::Zeros(Shape(std::span<const std::int64_t>(dims)));
  const std::int32_t* y = lc.data<std::int32_t>();
  float* o = out.data<float>();
  for (std::int64_t i = 0; i < lc.numel(); ++i) {
    RML_CHECK(y[i] >= 0 && y[i] < num_classes, "OneHot: label out of range");
    o[i * num_classes + y[i]] = 1;
  }
  return out;
}

Tensor BalancedClassWeights(const Tensor& labels, std::int64_t num_classes) {
  RML_CHECK(labels.rank() == 1 && labels.dtype() == DType::kI32,
            "BalancedClassWeights needs 1-D i32 labels");
  RML_CHECK(num_classes > 0, "num_classes must be positive");
  const Tensor lc = labels.Contiguous();
  const std::int32_t* y = lc.data<std::int32_t>();
  std::vector<std::int64_t> counts(static_cast<std::size_t>(num_classes));
  for (std::int64_t i = 0; i < lc.numel(); ++i) {
    RML_CHECK(y[i] >= 0 && y[i] < num_classes, "BalancedClassWeights: label out of range");
    ++counts[static_cast<std::size_t>(y[i])];
  }
  Tensor weights = Tensor::Zeros({num_classes});
  float* w = weights.data<float>();
  for (std::int64_t c = 0; c < num_classes; ++c) {
    const std::int64_t count = counts[static_cast<std::size_t>(c)];
    if (count > 0) {
      w[c] = static_cast<float>(static_cast<double>(lc.numel()) /
                                static_cast<double>(num_classes * count));
    }
  }
  return weights;
}

}  // namespace rml::data
