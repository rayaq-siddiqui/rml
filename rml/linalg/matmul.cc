#include "rml/linalg/matmul.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/strided.h"
#include "rml/core/tensor.h"
#include "rml/core/thread_pool.h"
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
  const std::int64_t batches = batch->NumElements();

  // One shared 2-D B (x @ W with batched x): when A's rows are evenly spaced
  // across the batch, the batch folds into the rows of one product, so B is
  // packed once instead of once per batch.
  if (b.rank() == 2 && batches > 1 && a.rank() > 2) {
    bool rows_evenly_spaced = as[a.rank() - 2] * m == (a.rank() > 2 ? as[a.rank() - 3] : 0);
    for (int d = a.rank() - 4; d >= 0 && rows_evenly_spaced; --d) {
      rows_evenly_spaced = as[d] == as[d + 1] * a.shape()[d + 1];
    }
    if (rows_evenly_spaced && *batch == BatchShape(a.shape())) {
      const MatrixView av{a_data, batches * m, k, as[a.rank() - 2], as[a.rank() - 1]};
      const MatrixView bv{b_data, k, n, bs[0], bs[1]};
      gemm(av, bv, out_data, n, 1.0f, 0.0f);
      if (a_vector) out = out.Squeeze(-2 + (b_vector ? 1 : 0));
      return out;
    }
  }

  std::vector<std::array<std::int64_t, 3>> starts;
  starts.reserve(static_cast<std::size_t>(batches));
  rml::internal::ForEachRow<3>(
      *batch, strides,
      [&](const std::array<std::int64_t, 3>& offsets, std::int64_t count,
          const std::array<std::int64_t, 3>& step) {
        for (std::int64_t i = 0; i < count; ++i) {
          starts.push_back(
              {offsets[0] + i * step[0], offsets[1] + i * step[1], offsets[2] + i * step[2]});
        }
      });
  const auto run = [&](std::int64_t i) {
    const auto& o = starts[static_cast<std::size_t>(i)];
    const MatrixView av{a_data + o[0], m, k, as[a.rank() - 2], as[a.rank() - 1]};
    const MatrixView bv{b_data + o[1], k, n, bs[b.rank() - 2], bs[b.rank() - 1]};
    gemm(av, bv, out_data + o[2], n, 1.0f, 0.0f);
  };
  // Many small products (attention heads), or enough products of any size to
  // keep every thread busy (a graph layer over a batch), are split across
  // threads by batch; each product then runs on one thread, since a parallel
  // loop nested in a running chunk executes inline.
  const std::int64_t threads = ThreadPool::Default().available_threads();
  if (gemm != GemmRef && batches > 1 &&
      (m * n * k < (std::int64_t{1} << 22) || batches >= 4 * threads)) {
    // At least about a million multiply-adds per task, as in gemm.cc.
    const std::int64_t grain =
        std::max<std::int64_t>(1, (std::int64_t{1} << 20) / std::max<std::int64_t>(m * n * k, 1));
    ThreadPool::Default().ParallelFor(0, batches, grain, [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t i = begin; i < end; ++i) run(i);
    });
  } else {
    for (std::int64_t i = 0; i < batches; ++i) run(i);
  }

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

Tensor MatMulPacked(const Tensor& a, const PackedB& b) {
  const PackedProduct term{&a, &b};
  return MatMulPacked({&term, 1}, nullptr, nullptr);
}

Tensor MatMulPacked(std::span<const PackedProduct> terms, const Tensor* row, const Tensor* full) {
  const Tensor& first = *terms[0].a;
  const std::int64_t n = terms[0].b->view().cols;
  std::vector<Tensor> operands;
  std::vector<GemmTerm> products;
  for (const auto& [a, b] : terms) {
    RML_CHECK(a->dtype() == DType::kF32 && a->rank() >= 2, "matmul: a must be f32 of rank >= 2");
    const std::int64_t k = a->dim(a->rank() - 1);
    RML_CHECK(k == b->view().rows, "matmul: inner dimensions differ");
    operands.push_back(a->Contiguous());
    const std::int64_t rows = a->numel() / std::max<std::int64_t>(k, 1);
    products.push_back({RowMajor(operands.back().data<float>(), rows, k, k), b});
  }
  std::vector<std::int64_t> dims(first.shape().dims().begin(), first.shape().dims().end());
  dims.back() = n;
  Tensor out = Tensor::Empty(Shape(std::span<const std::int64_t>(dims)));
  RML_CHECK(row == nullptr || row->numel() == n, "matmul: the row addend does not match");
  RML_CHECK(full == nullptr || full->numel() == out.numel(), "matmul: the addend does not match");
  const Tensor r = row != nullptr ? row->Contiguous() : Tensor();
  const Tensor f = full != nullptr ? full->Contiguous() : Tensor();
  const GemmAddends addends{row != nullptr ? r.data<float>() : nullptr,
                            full != nullptr ? f.data<float>() : nullptr, n};
  GemmPackedB(products, out.data<float>(), n, addends, ThreadPool::Default());
  return out;
}

}  // namespace rml::linalg
