#include "rml/linalg/matmul.h"

#include <array>
#include <cstdint>
#include <optional>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/strided.h"
#include "rml/core/tensor.h"
#include "rml/linalg/gemm.h"

namespace rml::linalg {
namespace {

using GemmFn = void (*)(MatrixView, MatrixView, float*, std::int64_t, float, float);

void GemmDefaultPool(MatrixView a, MatrixView b, float* c, std::int64_t ldc, float alpha,
                     float beta) {
  Gemm(a, b, c, ldc, alpha, beta);
}

Shape BatchShape(const Shape& s) {
  return Shape(s.dims().first(static_cast<std::size_t>(s.rank() - 2)));
}

Strides BatchStrides(const Tensor& t) {
  return Strides(t.strides().dims().first(static_cast<std::size_t>(t.rank() - 2)));
}

Tensor BatchedMatMul(Tensor a, Tensor b, GemmFn gemm) {
  RML_CHECK(a.dtype() == DType::kF32 && b.dtype() == DType::kF32, "matmul: needs f32 tensors");
  RML_CHECK(a.rank() >= 1 && b.rank() >= 1, "matmul: operands must have rank >= 1");
  const bool a_vector = a.rank() == 1;
  const bool b_vector = b.rank() == 1;
  if (a_vector) a = a.Unsqueeze(0);
  if (b_vector) b = b.Unsqueeze(1);

  const std::int64_t m = a.shape()[a.rank() - 2];
  const std::int64_t k = a.shape()[a.rank() - 1];
  const std::int64_t n = b.shape()[b.rank() - 1];
  RML_CHECK(b.shape()[b.rank() - 2] == k, "matmul: inner dimensions do not match");

  const std::optional<Shape> batch = BroadcastShapes(BatchShape(a.shape()), BatchShape(b.shape()));
  RML_CHECK(batch.has_value(), "matmul: batch dimensions do not broadcast");

  Shape out_shape = *batch;
  out_shape.PushBack(m);
  out_shape.PushBack(n);
  Tensor out = Tensor::Empty(out_shape);

  const std::array<Strides, 3> strides = {
      BroadcastStrides(BatchShape(a.shape()), BatchStrides(a), *batch),
      BroadcastStrides(BatchShape(b.shape()), BatchStrides(b), *batch), BatchStrides(out)};
  const Strides& as = a.strides();
  const Strides& bs = b.strides();
  const float* a_data = a.data<float>();
  const float* b_data = b.data<float>();
  float* out_data = out.data<float>();

  rml::internal::ForEachRow<3>(*batch, strides,
                          [&](const std::array<std::int64_t, 3>& offsets, std::int64_t count,
                              const std::array<std::int64_t, 3>& step) {
                            for (std::int64_t i = 0; i < count; ++i) {
                              const MatrixView av{a_data + offsets[0] + i * step[0], m, k,
                                                  as[a.rank() - 2], as[a.rank() - 1]};
                              const MatrixView bv{b_data + offsets[1] + i * step[1], k, n,
                                                  bs[b.rank() - 2], bs[b.rank() - 1]};
                              gemm(av, bv, out_data + offsets[2] + i * step[2], n, 1.0f, 0.0f);
                            }
                          });

  if (b_vector) out = out.Squeeze(-1);
  if (a_vector) out = out.Squeeze(-2 + (b_vector ? 1 : 0));
  return out;
}

}  // namespace

Tensor Dot(const Tensor& a, const Tensor& b) {
  RML_CHECK(a.rank() == 1 && b.rank() == 1, "dot: operands must be 1-D");
  RML_CHECK(a.shape()[0] == b.shape()[0], "dot: lengths do not match");
  return BatchedMatMul(a, b, GemmRef);
}

Tensor MatMul(const Tensor& a, const Tensor& b) { return BatchedMatMul(a, b, GemmDefaultPool); }

Tensor MatMulRef(const Tensor& a, const Tensor& b) { return BatchedMatMul(a, b, GemmRef); }

}  // namespace rml::linalg
