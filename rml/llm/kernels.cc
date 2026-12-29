#include "rml/llm/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/fast_exp.h"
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

namespace {

// Tokens handled per weight row at a time: their dot products sit on the
// stack.
constexpr std::int64_t kTokenChunk = quant::kDotBatchInputs;

constexpr std::size_t kBatchAlignment = 64;

std::size_t RowInputBytes(const WeightMatrix& w) {
  const std::optional<quant::GgmlType> act = quant::DotActivationType(w.type);
  if (!act) return 0;
  return static_cast<std::size_t>(w.cols) / quant::GgmlBlockElems(*act) *
         quant::GgmlBlockBytes(*act);
}

// Bytes of `n` inputs as batches of kTokenChunk and a shorter last one.
std::size_t BatchesBytes(std::int64_t cols, std::int64_t n) {
  const std::int64_t rest = n % kTokenChunk;
  return static_cast<std::size_t>(n / kTokenChunk) * quant::BatchBytes(cols, kTokenChunk) +
         (rest > 0 ? quant::BatchBytes(cols, rest) : 0);
}

// Inputs from which a batch beats reading the weights once per input.
constexpr std::int64_t kMinBatch = 1;

bool TakesBatches(const WeightMatrix& w) {
  return quant::HasBatchDots(w.type) && w.rows % quant::kDotPanelRows == 0;
}

}  // namespace

std::size_t QuantizedInputBytes(const WeightMatrix& w, std::int64_t n) {
  const std::size_t rows = static_cast<std::size_t>(n) * RowInputBytes(w);
  if (n < kMinBatch || !TakesBatches(w)) return rows;
  return std::max(rows, BatchesBytes(w.cols, n) + kBatchAlignment);
}

namespace {

// The `n` input rows of a product, with their int8 form when the weights have
// a quantized dot product and the caller gave scratch for it.
struct Input {
  const float* x;
  std::int64_t n;
  const std::byte* quantized = nullptr;
  std::size_t quantized_row_bytes = 0;
  const std::byte* batches = nullptr;  // Instead of `quantized`.
  bool in_place = false;               // See Products in kernels.h.
};

// Inputs from which quantizing them is worth a parallel loop.
constexpr std::int64_t kMinParallelInputs = 4;

// Quantizes `x` once for all of `ws` when they share an activation format and
// `scratch` is large enough; otherwise the products run in f32.
Input PrepareInput(std::span<const WeightMatrix* const> ws, const float* x, std::int64_t n,
                   ThreadPool* pool, std::span<std::byte> scratch) {
  Input in{x, n};
  const std::optional<quant::GgmlType> act = quant::DotActivationType(ws[0]->type);
  const std::size_t bytes = QuantizedInputBytes(*ws[0], n);
  if (!act || bytes == 0 || scratch.size() < bytes) return in;
  for (const WeightMatrix* w : ws) {
    if (quant::DotActivationType(w->type) != act || w->cols != ws[0]->cols) return in;
  }
  const std::int64_t cols = ws[0]->cols;
  const auto for_inputs = [&](const auto& fn) {
    if (pool == nullptr || n < kMinParallelInputs) {
      fn(std::int64_t{0}, n);
    } else {
      pool->ParallelFor(0, n, 1, fn);
    }
  };
  if (n >= kMinBatch &&
      std::all_of(ws.begin(), ws.end(), [](const WeightMatrix* w) { return TakesBatches(*w); })) {
    void* aligned = scratch.data();
    std::size_t space = scratch.size();
    std::align(kBatchAlignment, BatchesBytes(cols, n), aligned, space);
    auto* batches = static_cast<std::byte*>(aligned);
    for_inputs([&](std::int64_t lo, std::int64_t hi) {
      for (std::int64_t i = lo; i < hi; ++i) {
        const std::int64_t first = i / kTokenChunk * kTokenChunk;
        quant::QuantizeBatch(x + i * cols, cols, std::min(kTokenChunk, n - first), i - first,
                             batches + BatchesBytes(cols, first));
      }
    });
    in.batches = batches;
    return in;
  }
  in.quantized = scratch.data();
  in.quantized_row_bytes = RowInputBytes(*ws[0]);
  for_inputs([&](std::int64_t lo, std::int64_t hi) {
    const auto count = static_cast<std::size_t>(hi - lo);
    const Status s = quant::QuantizeActivations(
        *act, std::span<const float>(x + lo * cols, count * static_cast<std::size_t>(cols)),
        scratch.subspan(static_cast<std::size_t>(lo) * in.quantized_row_bytes,
                        count * in.quantized_row_bytes));
    RML_DCHECK(s.ok(), s.message());
  });
  return in;
}

// out[t - t0] = input t · row r of w, for t in [t0, t1). The f32 path expands
// the row 256 elements at a time on the stack and reuses each segment for
// every token, so prefill does not re-read the weights per token.
void RowDots(const WeightMatrix& w, std::int64_t r, const Input& in, std::int64_t t0,
             std::int64_t t1, float* out) {
  const std::span<const std::byte> row = w.Row(r);
  if (in.quantized != nullptr) {
    for (std::int64_t t = t0; t < t1; ++t) {
      out[t - t0] = quant::VecDot(
          w.type, row.data(), in.quantized + static_cast<std::size_t>(t) * in.quantized_row_bytes,
          w.cols);
    }
    return;
  }
  const std::int64_t block = static_cast<std::int64_t>(quant::GgmlBlockElems(w.type));
  const std::size_t block_bytes = quant::GgmlBlockBytes(w.type);
  std::fill(out, out + (t1 - t0), 0.0f);
  float segment[kSegment];
  for (std::int64_t k = 0; k < w.cols; k += kSegment) {
    const std::int64_t len = std::min(kSegment, w.cols - k);
    const std::size_t offset = static_cast<std::size_t>(k / block) * block_bytes;
    const std::size_t bytes = static_cast<std::size_t>(len / block) * block_bytes;
    const Status s = quant::DequantizeRow(w.type, row.subspan(offset, bytes),
                                          std::span<float>(segment, static_cast<std::size_t>(len)));
    RML_DCHECK(s.ok(), s.message());
    for (std::int64_t t = t0; t < t1; ++t) {
      float sum = out[t - t0];
      const float* xt = in.x + t * w.cols + k;
      for (std::int64_t i = 0; i < len; ++i) {
        sum += segment[i] * xt[i];
      }
      out[t - t0] = sum;
    }
  }
}

// Rows handled together: a panel when the weights have a panel kernel.
constexpr std::int64_t kRowBlock = quant::kDotPanelRows;

// out[(t - t0) * kRowBlock + r - r0] = input t · row r of w, for up to
// kRowBlock rows from r0 and t in [t0, t1), at most kTokenChunk of them.
void BlockDots(const WeightMatrix& w, std::int64_t r0, std::int64_t r1, const Input& in,
               std::int64_t t0, std::int64_t t1, float* out) {
  const std::int64_t n = t1 - t0;
  if (in.batches != nullptr) {
    RML_DCHECK(r1 - r0 == kRowBlock, "batches need whole panels");
    quant::BatchDots(w.type, w.Row(r0).data(), w.row_bytes(), w.cols,
                     in.batches + BatchesBytes(w.cols, t0), n, out);
    return;
  }
  if (in.quantized != nullptr && r1 - r0 == kRowBlock && quant::HasPanelDots(w.type)) {
    quant::PanelDots(w.type, w.Row(r0).data(), w.row_bytes(), w.cols,
                     in.quantized + static_cast<std::size_t>(t0) * in.quantized_row_bytes,
                     in.quantized_row_bytes, n, out, in.in_place);
    return;
  }
  float dots[kTokenChunk];
  for (std::int64_t r = r0; r < r1; ++r) {
    RowDots(w, r, in, t0, t1, dots);
    for (std::int64_t t = 0; t < n; ++t) out[t * kRowBlock + r - r0] = dots[t];
  }
}

std::int64_t RowBlocks(const WeightMatrix& w) { return (w.rows + kRowBlock - 1) / kRowBlock; }

// Runs fn(lo, hi) over blocks of rows.
template <class Fn>
void ForBlocks(std::int64_t blocks, ThreadPool* pool, const Fn& fn) {
  if (pool == nullptr) {
    fn(std::int64_t{0}, blocks);
  } else {
    pool->ParallelFor(0, blocks, 1, fn);
  }
}

// 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), PyTorch's
// gelu(approximate="tanh").
float GeluTanh(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

// Batches are read whole for every 16 rows. One that does not fit the L2 cache,
// such as a prompt's at the 12288 columns of a down projection, would come from
// L3 each time, so its products are done a part of the columns at a time, for
// several blocks of rows in a row.
constexpr std::size_t kMaxBatchPart = std::size_t{768} << 10;
constexpr std::int64_t kRowBlocksPerPart = 8;

// The columns of a part, or all of them.
std::int64_t PartCols(const WeightMatrix& w, const Input& in) {
  if (in.batches == nullptr) return w.cols;
  constexpr std::int64_t kStep = 256;
  const std::size_t bytes = quant::BatchBytes(w.cols, std::min(in.n, kTokenChunk));
  const auto parts = static_cast<std::int64_t>((bytes + kMaxBatchPart - 1) / kMaxBatchPart);
  return std::max(kStep, (w.cols / parts + kStep - 1) / kStep * kStep);
}

void StoreDots(const float* dots, std::int64_t rows, std::int64_t n, std::int64_t stride,
               bool accumulate, float* y) {
  for (std::int64_t t = 0; t < n; ++t) {
    const float* from = dots + t * kRowBlock;
    float* to = y + t * stride;
    for (std::int64_t r = 0; r < rows; ++r) to[r] = accumulate ? to[r] + from[r] : from[r];
  }
}

// MatMul in parts of `part` columns.
void MatMulInParts(const WeightMatrix& w, const Input& in, std::int64_t part, float* y,
                   ThreadPool* pool, bool accumulate) {
  ForBlocks(RowBlocks(w), pool, [&](std::int64_t lo, std::int64_t hi) {
    float dots[kRowBlocksPerPart][kTokenChunk * kRowBlock];
    for (std::int64_t from = lo; from < hi; from += kRowBlocksPerPart) {
      const std::int64_t count = std::min(kRowBlocksPerPart, hi - from);
      for (std::int64_t t0 = 0; t0 < in.n; t0 += kTokenChunk) {
        const std::int64_t n = std::min(kTokenChunk, in.n - t0);
        const std::byte* batch = in.batches + BatchesBytes(w.cols, t0);
        for (std::int64_t col = 0; col < w.cols; col += part) {
          for (std::int64_t b = 0; b < count; ++b) {
            quant::BatchDots(w.type, w.Row((from + b) * kRowBlock).data(), w.row_bytes(),
                             std::min(w.cols, col + part), batch, n, dots[b], col);
          }
        }
        for (std::int64_t b = 0; b < count; ++b) {
          StoreDots(dots[b], kRowBlock, n, w.rows, accumulate,
                    y + t0 * w.rows + (from + b) * kRowBlock);
        }
      }
    }
  });
}

}  // namespace

void MatMul(const WeightMatrix& w, const float* x, std::int64_t n, float* y, ThreadPool* pool,
            std::span<std::byte> scratch, bool accumulate, Products products) {
  const WeightMatrix* ws[] = {&w};
  Input in = PrepareInput(ws, x, n, pool, scratch);
  in.in_place = products == Products::kAsSingles;
  if (const std::int64_t part = PartCols(w, in); part < w.cols) {
    MatMulInParts(w, in, part, y, pool, accumulate);
    return;
  }
  ForBlocks(RowBlocks(w), pool, [&](std::int64_t lo, std::int64_t hi) {
    float dots[kTokenChunk * kRowBlock];
    for (std::int64_t r0 = lo * kRowBlock; r0 < std::min(w.rows, hi * kRowBlock); r0 += kRowBlock) {
      const std::int64_t rows = std::min(kRowBlock, w.rows - r0);
      for (std::int64_t t0 = 0; t0 < n; t0 += kTokenChunk) {
        const std::int64_t t1 = std::min(n, t0 + kTokenChunk);
        BlockDots(w, r0, r0 + rows, in, t0, t1, dots);
        StoreDots(dots, rows, t1 - t0, w.rows, accumulate, y + t0 * w.rows + r0);
      }
    }
  });
}

void MatMulMany(std::span<const WeightMatrix* const> ws, const float* x, std::int64_t n,
                std::span<float* const> ys, ThreadPool* pool, std::span<std::byte> scratch,
                Products products) {
  RML_CHECK(!ws.empty() && ws.size() == ys.size(), "one output per weight matrix");
  std::int64_t total = 0;
  for (const WeightMatrix* w : ws) {
    RML_CHECK(w->cols == ws[0]->cols, "weights must share an input width");
    total += RowBlocks(*w);
  }
  Input in = PrepareInput(ws, x, n, pool, scratch);
  in.in_place = products == Products::kAsSingles;
  ForBlocks(total, pool, [&](std::int64_t lo, std::int64_t hi) {
    float dots[kTokenChunk * kRowBlock];
    std::size_t m = 0;
    std::int64_t first_block = 0;
    for (std::int64_t b = lo; b < hi; ++b) {
      while (b - first_block >= RowBlocks(*ws[m])) first_block += RowBlocks(*ws[m++]);
      const WeightMatrix& w = *ws[m];
      const std::int64_t r0 = (b - first_block) * kRowBlock;
      const std::int64_t rows = std::min(kRowBlock, w.rows - r0);
      for (std::int64_t t0 = 0; t0 < n; t0 += kTokenChunk) {
        const std::int64_t t1 = std::min(n, t0 + kTokenChunk);
        BlockDots(w, r0, r0 + rows, in, t0, t1, dots);
        for (std::int64_t t = t0; t < t1; ++t) {
          std::copy_n(dots + (t - t0) * kRowBlock, rows, ys[m] + t * w.rows + r0);
        }
      }
    }
  });
}

void MatMulGlu(const WeightMatrix& gate, const WeightMatrix& up, GluActivation activation,
               const float* x, std::int64_t n, float* y, ThreadPool* pool,
               std::span<std::byte> scratch, Products products) {
  RML_CHECK(gate.rows == up.rows && gate.cols == up.cols, "gate and up must have one shape");
  const WeightMatrix* ws[] = {&gate, &up};
  Input in = PrepareInput(ws, x, n, pool, scratch);
  in.in_place = products == Products::kAsSingles;
  ForBlocks(RowBlocks(gate), pool, [&](std::int64_t lo, std::int64_t hi) {
    float g[kTokenChunk * kRowBlock];
    float u[kTokenChunk * kRowBlock];
    for (std::int64_t r0 = lo * kRowBlock; r0 < std::min(gate.rows, hi * kRowBlock);
         r0 += kRowBlock) {
      const std::int64_t rows = std::min(kRowBlock, gate.rows - r0);
      for (std::int64_t t0 = 0; t0 < n; t0 += kTokenChunk) {
        const std::int64_t t1 = std::min(n, t0 + kTokenChunk);
        BlockDots(gate, r0, r0 + rows, in, t0, t1, g);
        BlockDots(up, r0, r0 + rows, in, t0, t1, u);
        for (std::int64_t t = t0; t < t1; ++t) {
          const std::int64_t at = (t - t0) * kRowBlock;
          Glu(activation, g + at, u + at, rows, y + t * gate.rows + r0);
        }
      }
    }
  });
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
  // Partial sums, because one running sum cannot be vectorized.
  constexpr std::int64_t kLanes = 16;
  float lanes[kLanes] = {};
  std::int64_t whole = 0;
  for (; whole + kLanes <= size; whole += kLanes) {
    for (std::int64_t j = 0; j < kLanes; ++j) lanes[j] += x[whole + j] * x[whole + j];
  }
  float sum_squares = 0.0f;
  for (const float lane : lanes) sum_squares += lane;
  for (; whole < size; ++whole) sum_squares += x[whole] * x[whole];
  const float scale = 1.0f / std::sqrt(sum_squares / static_cast<float>(size) + eps);
  for (std::int64_t i = 0; i < size; ++i) {
    out[i] = x[i] * scale * weight[i];
  }
}

void Glu(GluActivation activation, const float* gate, const float* up, std::int64_t size,
         float* out) {
  if (activation == GluActivation::kGeluTanh) {
    for (std::int64_t i = 0; i < size; ++i) out[i] = GeluTanh(gate[i]) * up[i];
    return;
  }
  constexpr std::int64_t kChunk = 64;
  float exps[kChunk];
  for (std::int64_t from = 0; from < size; from += kChunk) {
    const std::int64_t count = std::min(kChunk, size - from);
    for (std::int64_t i = 0; i < count; ++i) exps[i] = -gate[from + i];
    ExpInPlace({exps, static_cast<std::size_t>(count)});
    for (std::int64_t i = 0; i < count; ++i) {
      out[from + i] = gate[from + i] / (1.0f + exps[i]) * up[from + i];
    }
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
