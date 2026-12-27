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
#include "rml/core/fast_exp.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/quant/dequantize.h"
#include "rml/quant/dot.h"
#include "rml/quant/ggml_type.h"
#include "rml/quant/tile_dot.h"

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
constexpr std::int64_t kTokenChunk = 256;
static_assert(kTokenChunk == quant::kMaxTileInputs);

// Inputs from which AMX tiles beat reading the rows once per input.
constexpr std::int64_t kMinTiledInputs = 2;
constexpr std::size_t kTileAlignment = 64;

bool UsesTiles(const WeightMatrix& w, std::int64_t n) {
  return n >= kMinTiledInputs && w.rows >= quant::kDotPanelRows && quant::HasTileDots(w.type);
}

std::size_t ActivationBytes(const WeightMatrix& w, std::int64_t n) {
  const std::optional<quant::GgmlType> act = quant::DotActivationType(w.type);
  if (!act) return 0;
  return static_cast<std::size_t>(n * w.cols) / quant::GgmlBlockElems(*act) *
         quant::GgmlBlockBytes(*act);
}

// Each chunk of tokens is packed on its own.
std::size_t PackedChunkOffset(const WeightMatrix& w, std::int64_t chunk) {
  return static_cast<std::size_t>(chunk) * quant::TileInputBytes(w.type, w.cols, kTokenChunk);
}

}  // namespace

std::size_t QuantizedInputBytes(const WeightMatrix& w, std::int64_t n) {
  const std::size_t bytes = ActivationBytes(w, n);
  if (!UsesTiles(w, n)) return bytes;
  return bytes + kTileAlignment + PackedChunkOffset(w, n / kTokenChunk) +
         quant::TileInputBytes(w.type, w.cols, n % kTokenChunk);
}

namespace {

// The `n` input rows of a product, with their int8 form when the weights have
// a quantized dot product and the caller gave scratch for it, and that form
// packed for tiles when there are enough of them.
struct Input {
  const float* x;
  std::int64_t n;
  const std::byte* quantized = nullptr;
  std::size_t quantized_row_bytes = 0;
  const std::byte* packed = nullptr;
};

// Quantizes `x` once for all of `ws` when they share an activation format and
// `scratch` is large enough; otherwise the products run in f32.
Input PrepareInput(std::span<const WeightMatrix* const> ws, const float* x, std::int64_t n,
                   ThreadPool* pool, std::span<std::byte> scratch) {
  Input in{x, n};
  const WeightMatrix& first = *ws[0];
  const std::optional<quant::GgmlType> act = quant::DotActivationType(first.type);
  if (!act || scratch.size() < QuantizedInputBytes(first, n)) return in;
  bool tiles = true;
  for (const WeightMatrix* w : ws) {
    if (quant::DotActivationType(w->type) != act || w->cols != first.cols) return in;
    tiles = tiles && UsesTiles(*w, n);
  }
  const std::size_t row_bytes = ActivationBytes(first, 1);
  std::byte* quantized = scratch.data();
  std::byte* packed = quantized + ActivationBytes(first, n);
  packed +=
      (kTileAlignment - reinterpret_cast<std::uintptr_t>(packed) % kTileAlignment) % kTileAlignment;
  const auto prepare = [&](std::int64_t lo, std::int64_t hi) {
    for (std::int64_t g = lo; g < hi; ++g) {
      const std::int64_t t0 = g * quant::kTileInputs;
      const std::int64_t t1 = std::min(n, t0 + quant::kTileInputs);
      const Status s = quant::QuantizeActivations(
          *act,
          std::span<const float>(x + t0 * first.cols,
                                 static_cast<std::size_t>((t1 - t0) * first.cols)),
          {quantized + static_cast<std::size_t>(t0) * row_bytes,
           static_cast<std::size_t>(t1 - t0) * row_bytes});
      RML_DCHECK(s.ok(), s.message());
      if (!tiles) continue;
      const std::int64_t chunk = t0 / kTokenChunk;
      const std::int64_t start = chunk * kTokenChunk;
      quant::PackTileInputs(first.type, quantized + static_cast<std::size_t>(start) * row_bytes,
                            row_bytes, first.cols, t0 - start, t1 - start,
                            std::min(kTokenChunk, n - start),
                            packed + PackedChunkOffset(first, chunk));
    }
  };
  const std::int64_t groups = (n + quant::kTileInputs - 1) / quant::kTileInputs;
  if (pool == nullptr || groups == 1) {
    prepare(0, groups);
  } else {
    pool->ParallelFor(0, groups, 1, prepare);
  }
  in.quantized = quantized;
  in.quantized_row_bytes = row_bytes;
  if (tiles) in.packed = packed;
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
  if (in.packed != nullptr && r1 - r0 == kRowBlock) {
    quant::TileDots(w.type, w.Row(r0).data(), w.row_bytes(), w.cols,
                    in.packed + PackedChunkOffset(w, t0 / kTokenChunk), n, out);
    return;
  }
  if (in.quantized != nullptr && r1 - r0 == kRowBlock && quant::HasPanelDots(w.type)) {
    quant::PanelDots(w.type, w.Row(r0).data(), w.row_bytes(), w.cols,
                     in.quantized + static_cast<std::size_t>(t0) * in.quantized_row_bytes,
                     in.quantized_row_bytes, n, out);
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

// silu(gate) * up, silu(x) = x / (1 + e^-x), with vector exponentials.
void SiluGlu(const float* gate, const float* up, std::int64_t size, float* out) {
  constexpr std::int64_t kBatch = 64;
  float e[kBatch];
  for (std::int64_t begin = 0; begin < size; begin += kBatch) {
    const std::int64_t n = std::min(kBatch, size - begin);
    const float* g = gate + begin;
    for (std::int64_t i = 0; i < n; ++i) e[i] = -g[i];
    ExpInPlace({e, static_cast<std::size_t>(n)});
    for (std::int64_t i = 0; i < n; ++i) out[begin + i] = g[i] / (1.0f + e[i]) * up[begin + i];
  }
}

}  // namespace

void MatMul(const WeightMatrix& w, const float* x, std::int64_t n, float* y, ThreadPool* pool,
            std::span<std::byte> scratch, bool accumulate) {
  const WeightMatrix* ws[] = {&w};
  const Input in = PrepareInput(ws, x, n, pool, scratch);
  ForBlocks(RowBlocks(w), pool, [&](std::int64_t lo, std::int64_t hi) {
    float dots[kTokenChunk * kRowBlock];
    for (std::int64_t r0 = lo * kRowBlock; r0 < std::min(w.rows, hi * kRowBlock); r0 += kRowBlock) {
      const std::int64_t rows = std::min(kRowBlock, w.rows - r0);
      for (std::int64_t t0 = 0; t0 < n; t0 += kTokenChunk) {
        const std::int64_t t1 = std::min(n, t0 + kTokenChunk);
        BlockDots(w, r0, r0 + rows, in, t0, t1, dots);
        for (std::int64_t t = t0; t < t1; ++t) {
          const float* from = dots + (t - t0) * kRowBlock;
          float* to = y + t * w.rows + r0;
          for (std::int64_t r = 0; r < rows; ++r) to[r] = accumulate ? to[r] + from[r] : from[r];
        }
      }
    }
  });
}

void MatMulMany(std::span<const WeightMatrix* const> ws, const float* x, std::int64_t n,
                std::span<float* const> ys, ThreadPool* pool, std::span<std::byte> scratch) {
  RML_CHECK(!ws.empty() && ws.size() == ys.size(), "one output per weight matrix");
  std::int64_t total = 0;
  for (const WeightMatrix* w : ws) {
    RML_CHECK(w->cols == ws[0]->cols, "weights must share an input width");
    total += RowBlocks(*w);
  }
  const Input in = PrepareInput(ws, x, n, pool, scratch);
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
               std::span<std::byte> scratch) {
  RML_CHECK(gate.rows == up.rows && gate.cols == up.cols, "gate and up must have one shape");
  const WeightMatrix* ws[] = {&gate, &up};
  const Input in = PrepareInput(ws, x, n, pool, scratch);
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
  // Sixteen partial sums, which compilers turn into vector lanes.
  constexpr std::int64_t kLanes = 16;
  float sums[kLanes] = {};
  std::int64_t done = 0;
  for (; done + kLanes <= size; done += kLanes) {
    for (std::int64_t j = 0; j < kLanes; ++j) sums[j] += x[done + j] * x[done + j];
  }
  float sum_squares = 0.0f;
  for (const float sum : sums) sum_squares += sum;
  for (; done < size; ++done) sum_squares += x[done] * x[done];
  const float scale = 1.0f / std::sqrt(sum_squares / static_cast<float>(size) + eps);
  for (std::int64_t i = 0; i < size; ++i) {
    out[i] = x[i] * scale * weight[i];
  }
}

void Glu(GluActivation activation, const float* gate, const float* up, std::int64_t size,
         float* out) {
  if (activation == GluActivation::kSilu) {
    SiluGlu(gate, up, size, out);
    return;
  }
  for (std::int64_t i = 0; i < size; ++i) {
    out[i] = GeluTanh(gate[i]) * up[i];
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
