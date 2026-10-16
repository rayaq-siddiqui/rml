#include "rml/llm/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/quant/dequantize.h"
#include "rml/quant/dot.h"
#include "rml/quant/ggml_type.h"

namespace rml::llm {
namespace {

constexpr std::int64_t kSegment = 256;

float Dot(const float* a, const float* b, std::int64_t size) {
  float sum = 0.0f;
  for (std::int64_t i = 0; i < size; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

}  // namespace

std::size_t WeightMatrix::row_bytes() const {
  return static_cast<std::size_t>(cols) / quant::GgmlBlockElems(type) * quant::GgmlBlockBytes(type);
}

std::span<const std::byte> WeightMatrix::Row(std::int64_t r) const {
  RML_DCHECK(r >= 0 && r < rows, "row out of range");
  return data.subspan(static_cast<std::size_t>(r) * row_bytes(), row_bytes());
}

Expected<WeightMatrix> MakeWeightMatrix(quant::GgmlType type, std::int64_t rows, std::int64_t cols,
                                        std::span<const std::byte> data) {
  const std::size_t block = quant::GgmlBlockElems(type);
  if (block == 0) {
    return UnsupportedError("unknown weight type");
  }
  if (rows <= 0 || cols <= 0 || cols % static_cast<std::int64_t>(block) != 0) {
    return InvalidArgumentError("a " + std::to_string(rows) + "x" + std::to_string(cols) + " " +
                                std::string(quant::GgmlTypeName(type)) +
                                " matrix is not whole blocks");
  }
  WeightMatrix w{type, rows, cols, data};
  if (data.size() != static_cast<std::size_t>(rows) * w.row_bytes()) {
    return InvalidArgumentError("weight data is " + std::to_string(data.size()) +
                                " bytes, expected " +
                                std::to_string(static_cast<std::size_t>(rows) * w.row_bytes()));
  }
  // Integer types have block layouts but no meaning as weights here.
  std::vector<float> probe(block);
  RML_RETURN_IF_ERROR(quant::DequantizeRow(type, data.first(quant::GgmlBlockBytes(type)), probe));
  return w;
}

void DequantizeRow(const WeightMatrix& w, std::int64_t r, std::span<float> out) {
  RML_CHECK(static_cast<std::int64_t>(out.size()) == w.cols, "output is not one row");
  const Status s = quant::DequantizeRow(w.type, w.Row(r), out);
  RML_CHECK(s.ok(), s.message());
}

std::size_t QuantizedInputBytes(const WeightMatrix& w, std::int64_t n) {
  const std::optional<quant::GgmlType> act = quant::DotActivationType(w.type);
  if (!act) return 0;
  return static_cast<std::size_t>(n * w.cols) / quant::GgmlBlockElems(*act) *
         quant::GgmlBlockBytes(*act);
}

namespace {

void QuantizedMatMul(const WeightMatrix& w, const float* x, std::int64_t n, float* y,
                     ThreadPool* pool, std::span<std::byte> scratch) {
  const quant::GgmlType act = *quant::DotActivationType(w.type);
  const std::size_t x_row_bytes = QuantizedInputBytes(w, 1);
  const Status s = quant::QuantizeActivations(
      act, std::span<const float>(x, static_cast<std::size_t>(n * w.cols)),
      scratch.first(x_row_bytes * static_cast<std::size_t>(n)));
  RML_DCHECK(s.ok(), s.message());
  const auto rows = [&](std::int64_t lo, std::int64_t hi) {
    for (std::int64_t r = lo; r < hi; ++r) {
      const std::byte* row = w.Row(r).data();
      for (std::int64_t t = 0; t < n; ++t) {
        y[t * w.rows + r] = quant::VecDot(
            w.type, row, scratch.data() + static_cast<std::size_t>(t) * x_row_bytes, w.cols);
      }
    }
  };
  if (pool == nullptr) {
    rows(0, w.rows);
  } else {
    pool->ParallelFor(0, w.rows, 16, rows);
  }
}

}  // namespace

void MatMul(const WeightMatrix& w, const float* x, std::int64_t n, float* y, ThreadPool* pool,
            std::span<std::byte> scratch) {
  const std::size_t quantized_bytes = QuantizedInputBytes(w, n);
  if (quantized_bytes > 0 && scratch.size() >= quantized_bytes) {
    QuantizedMatMul(w, x, n, y, pool, scratch);
    return;
  }
  const std::int64_t block = static_cast<std::int64_t>(quant::GgmlBlockElems(w.type));
  const std::size_t block_bytes = quant::GgmlBlockBytes(w.type);
  const auto rows = [&](std::int64_t lo, std::int64_t hi) {
    float segment[kSegment];
    for (std::int64_t r = lo; r < hi; ++r) {
      const std::span<const std::byte> row = w.Row(r);
      for (std::int64_t t = 0; t < n; ++t) {
        y[t * w.rows + r] = 0.0f;
      }
      for (std::int64_t k = 0; k < w.cols; k += kSegment) {
        const std::int64_t len = std::min(kSegment, w.cols - k);
        const std::size_t offset = static_cast<std::size_t>(k / block) * block_bytes;
        const std::size_t bytes = static_cast<std::size_t>(len / block) * block_bytes;
        const Status s = quant::DequantizeRow(w.type, row.subspan(offset, bytes),
                                              std::span<float>(segment, len));
        RML_DCHECK(s.ok(), s.message());
        for (std::int64_t t = 0; t < n; ++t) {
          float sum = y[t * w.rows + r];
          const float* xt = x + t * w.cols + k;
          for (std::int64_t i = 0; i < len; ++i) {
            sum += segment[i] * xt[i];
          }
          y[t * w.rows + r] = sum;
        }
      }
    }
  };
  if (pool == nullptr) {
    rows(0, w.rows);
  } else {
    pool->ParallelFor(0, w.rows, 16, rows);
  }
}

void MatMulRef(const WeightMatrix& w, const float* x, std::int64_t n, float* y) {
  std::vector<float> row(static_cast<std::size_t>(w.cols));
  for (std::int64_t r = 0; r < w.rows; ++r) {
    DequantizeRow(w, r, row);
    for (std::int64_t t = 0; t < n; ++t) {
      y[t * w.rows + r] = Dot(row.data(), x + t * w.cols, w.cols);
    }
  }
}

void RmsNorm(const float* x, const float* weight, std::int64_t size, float eps, float* out) {
  float sum_squares = 0.0f;
  for (std::int64_t i = 0; i < size; ++i) {
    sum_squares += x[i] * x[i];
  }
  const float scale = 1.0f / std::sqrt(sum_squares / static_cast<float>(size) + eps);
  for (std::int64_t i = 0; i < size; ++i) {
    out[i] = x[i] * scale * weight[i];
  }
}

void SwiGlu(const float* gate, const float* up, std::int64_t size, float* out) {
  for (std::int64_t i = 0; i < size; ++i) {
    out[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
  }
}

void Softmax(float* x, std::int64_t size) {
  const float max = *std::max_element(x, x + size);
  float sum = 0.0f;
  for (std::int64_t i = 0; i < size; ++i) {
    x[i] = std::exp(x[i] - max);
    sum += x[i];
  }
  for (std::int64_t i = 0; i < size; ++i) {
    x[i] /= sum;
  }
}

}  // namespace rml::llm
