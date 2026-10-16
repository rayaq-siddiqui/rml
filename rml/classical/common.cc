#include "rml/classical/common.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::classical::internal {

linalg::Matrix Features(const Tensor& x) {
  RML_CHECK(x.dtype() == DType::kF32 && x.rank() == 2, "features must be an f32 [n, d] matrix");
  RML_CHECK(x.dim(0) > 0, "features need at least one row");
  return linalg::Matrix::FromTensor(x);
}

linalg::Matrix Features(const Tensor& x, std::int64_t num_features) {
  RML_CHECK(x.rank() == 2 && x.dim(1) == num_features,
            "features have a different column count than the fitted data");
  return Features(x);
}

std::vector<double> Targets(const Tensor& y, std::int64_t n) {
  RML_CHECK(y.dtype() == DType::kF32 && y.rank() == 1, "targets must be rank-1 f32");
  RML_CHECK(y.dim(0) == n, "targets and features differ in length");
  const Tensor c = y.Contiguous();
  const float* p = c.data<float>();
  return {p, p + n};
}

std::vector<std::int32_t> ClassLabels(const Tensor& y, std::int64_t n) {
  RML_CHECK(y.dtype() == DType::kI32 && y.rank() == 1, "class labels must be rank-1 i32");
  RML_CHECK(y.dim(0) == n, "labels and features differ in length");
  const Tensor c = y.Contiguous();
  const std::int32_t* p = c.data<std::int32_t>();
  std::vector<std::int32_t> labels(p, p + n);
  for (std::int32_t label : labels) RML_CHECK(label >= 0, "class labels must be non-negative");
  return labels;
}

int NumClasses(const std::vector<std::int32_t>& labels) {
  return labels.empty() ? 0 : *std::max_element(labels.begin(), labels.end()) + 1;
}

Tensor VectorTensor(const std::vector<double>& values) {
  Tensor t = Tensor::Empty(Shape{static_cast<std::int64_t>(values.size())});
  std::transform(values.begin(), values.end(), t.data<float>(),
                 [](double v) { return static_cast<float>(v); });
  return t;
}

Tensor LabelTensor(const std::vector<std::int32_t>& labels) {
  Tensor t = Tensor::Empty(Shape{static_cast<std::int64_t>(labels.size())}, DType::kI32);
  std::copy(labels.begin(), labels.end(), t.data<std::int32_t>());
  return t;
}

Tensor ArgMaxRows(const linalg::Matrix& m) {
  std::vector<std::int32_t> best(static_cast<std::size_t>(m.rows()));
  for (std::int64_t r = 0; r < m.rows(); ++r) {
    std::int64_t arg = 0;
    for (std::int64_t c = 1; c < m.cols(); ++c) {
      if (m(r, c) > m(r, arg)) arg = c;
    }
    best[static_cast<std::size_t>(r)] = static_cast<std::int32_t>(arg);
  }
  return LabelTensor(best);
}

}  // namespace rml::classical::internal
