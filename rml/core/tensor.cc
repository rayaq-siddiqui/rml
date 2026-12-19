#include "rml/core/tensor.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>

#include "rml/core/allocator.h"
#include "rml/core/buffer_pool.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/strided.h"
#include "rml/core/thread_pool.h"

namespace rml {
namespace {

template <class T>
constexpr bool kIsHalf = std::is_same_v<T, Float16> || std::is_same_v<T, BFloat16>;

template <class D, class S>
D ConvertValue(S s) {
  if constexpr (std::is_same_v<D, S>) {
    return s;
  } else if constexpr (kIsHalf<S>) {
    return ConvertValue<D>(s.ToFloat());
  } else if constexpr (kIsHalf<D>) {
    return D::FromFloat(static_cast<float>(s));
  } else {
    return static_cast<D>(s);
  }
}

// Calls fn(T{}) with T the C++ type of a non-quantized dtype.
template <class Fn>
void DispatchPlain(DType dtype, Fn&& fn) {
  switch (dtype) {
    case DType::kF32:
      return fn(float{});
    case DType::kF16:
      return fn(Float16{});
    case DType::kBF16:
      return fn(BFloat16{});
    case DType::kI8:
      return fn(std::int8_t{});
    case DType::kI32:
      return fn(std::int32_t{});
    case DType::kQ8_0:
    case DType::kQ4_0:
      break;
  }
  RML_CHECK(false, "operation does not support quantized dtypes");
}

// Copy layout with size-1 axes dropped and adjacent axes merged wherever both
// operands step through them as one, so a broadcast or sliced view copies in
// as few, as long, rows as its strides allow.
struct CopyAxes {
  int rank = 0;
  std::array<std::int64_t, Shape::kMaxRank> size{};
  std::array<std::int64_t, Shape::kMaxRank> dst{};
  std::array<std::int64_t, Shape::kMaxRank> src{};
};

CopyAxes CoalesceAxes(const Tensor& dst, const Tensor& src) {
  CopyAxes a;
  for (int i = 0; i < src.rank(); ++i) {
    const std::int64_t n = src.shape()[i];
    if (n == 1) continue;
    const std::int64_t ds = dst.strides()[i];
    const std::int64_t ss = src.strides()[i];
    if (a.rank > 0) {
      const auto last = static_cast<std::size_t>(a.rank - 1);
      if (a.dst[last] == ds * n && a.src[last] == ss * n) {
        a.size[last] *= n;
        a.dst[last] = ds;
        a.src[last] = ss;
        continue;
      }
    }
    const auto k = static_cast<std::size_t>(a.rank++);
    a.size[k] = n;
    a.dst[k] = ds;
    a.src[k] = ss;
  }
  if (a.rank == 0) a = {1, {1}, {1}, {1}};
  return a;
}

// Copies the innermost two axes of `a` starting at (dst, src).
template <class T>
void CopyBlock(T* dst, const T* src, const CopyAxes& a) {
  const auto inner = static_cast<std::size_t>(a.rank - 1);
  const std::int64_t n = a.size[inner];
  const std::int64_t ds = a.dst[inner];
  const std::int64_t ss = a.src[inner];
  const std::int64_t rows = a.rank >= 2 ? a.size[inner - 1] : 1;
  const std::int64_t row_ds = a.rank >= 2 ? a.dst[inner - 1] : 0;
  const std::int64_t row_ss = a.rank >= 2 ? a.src[inner - 1] : 0;
  for (std::int64_t r = 0; r < rows; ++r) {
    T* out = dst + r * row_ds;
    const T* in = src + r * row_ss;
    if (ds == 1 && ss == 1) {
      std::memcpy(out, in, sizeof(T) * static_cast<std::size_t>(n));
    } else if (ds == 1 && ss == 0) {
      std::fill_n(out, n, *in);
    } else {
      for (std::int64_t i = 0; i < n; ++i) out[i * ds] = in[i * ss];
    }
  }
}

// Copies every block of `a` from the outer index range [begin, end) of the
// axes above the innermost two, flattened in row-major order.
template <class T>
void CopyBlocks(T* dst, const T* src, const CopyAxes& a, std::int64_t begin, std::int64_t end) {
  const int outer = a.rank - 2;
  for (std::int64_t flat = begin; flat < end; ++flat) {
    std::int64_t rest = flat;
    std::int64_t d = 0;
    std::int64_t s = 0;
    for (int axis = outer - 1; axis >= 0; --axis) {
      const auto k = static_cast<std::size_t>(axis);
      const std::int64_t i = rest % a.size[k];
      rest /= a.size[k];
      d += i * a.dst[k];
      s += i * a.src[k];
    }
    CopyBlock(dst + d, src + s, a);
  }
}

template <class T>
void CopyPlain(T* dst, const T* src, const CopyAxes& a) {
  std::int64_t blocks = 1;
  for (int axis = 0; axis < a.rank - 2; ++axis) blocks *= a.size[static_cast<std::size_t>(axis)];
  std::int64_t numel = blocks;
  for (int axis = std::max(a.rank - 2, 0); axis < a.rank; ++axis) {
    numel *= a.size[static_cast<std::size_t>(axis)];
  }
  constexpr std::int64_t kParallelElements = std::int64_t{1} << 16;
  ThreadPool& pool = ThreadPool::Default();
  if (numel < kParallelElements || blocks < 2 || pool.num_threads() == 1) {
    CopyBlocks(dst, src, a, 0, blocks);
    return;
  }
  const std::int64_t grain = std::max<std::int64_t>(1, kParallelElements / (numel / blocks));
  pool.ParallelFor(0, blocks, grain, [&](std::int64_t begin, std::int64_t end) {
    CopyBlocks(dst, src, a, begin, end);
  });
}

void StridedCopy(const Tensor& dst, const Tensor& src) {
  if (dst.IsContiguous() && src.IsContiguous()) {
    std::memcpy(dst.raw_data(), src.raw_data(),
                DTypeStorageBytes(src.dtype(), static_cast<std::size_t>(src.numel())));
    return;
  }
  std::byte* d = dst.raw_data();
  const std::byte* s = src.raw_data();
  if (DTypeIsQuantized(src.dtype())) {
    internal::ForEachRow<2>(
        src.shape(), {dst.strides(), src.strides()}, [&](auto offsets, std::int64_t n, auto inner) {
          RML_CHECK(n == 1 || (inner[0] == 1 && inner[1] == 1),
                    "quantized rows must be contiguous");
          const auto bytes = [&](std::int64_t elems) {
            return DTypeStorageBytes(src.dtype(), static_cast<std::size_t>(elems));
          };
          std::memcpy(d + bytes(offsets[0]), s + bytes(offsets[1]), bytes(n));
        });
    return;
  }
  DispatchPlain(src.dtype(), [&](auto tag) {
    using T = decltype(tag);
    CopyPlain(reinterpret_cast<T*>(d), reinterpret_cast<const T*>(s), CoalesceAxes(dst, src));
  });
}

Shape InferShape(std::initializer_list<std::int64_t> dims, std::int64_t numel) {
  int infer_axis = -1;
  std::int64_t known = 1;
  int axis = 0;
  for (std::int64_t d : dims) {
    if (d == -1) {
      RML_CHECK(infer_axis == -1, "only one dimension can be -1");
      infer_axis = axis;
    } else {
      known *= d;
    }
    ++axis;
  }
  Shape shape;
  for (std::int64_t d : dims) {
    if (d != -1) {
      shape.PushBack(d);
    } else {
      RML_CHECK(known != 0 && numel % known == 0, "cannot infer the -1 dimension");
      shape.PushBack(numel / known);
    }
  }
  return shape;
}

}  // namespace

// --- Storage ---

namespace {

// Owns a pooled block and hands it back to its pool when the storage dies.
class PooledBlock {
 public:
  PooledBlock(std::shared_ptr<BufferPool> pool, void* data, std::size_t bytes)
      : pool_(std::move(pool)), data_(data), bytes_(bytes) {}
  ~PooledBlock() { pool_->Release(data_, bytes_); }
  PooledBlock(const PooledBlock&) = delete;
  PooledBlock& operator=(const PooledBlock&) = delete;

 private:
  std::shared_ptr<BufferPool> pool_;
  void* data_;
  std::size_t bytes_;
};

}  // namespace

std::shared_ptr<Storage> Storage::Allocate(std::size_t bytes) {
  if (std::shared_ptr<BufferPool> pool = CurrentBufferPoolShared()) {
    void* data = pool->Acquire(bytes);
    if (data == nullptr) return nullptr;
    auto block = std::make_shared<PooledBlock>(std::move(pool), data, bytes);
    return Wrap(data, bytes, std::move(block));
  }
  auto* data = static_cast<std::byte*>(AlignedAlloc(bytes));
  if (data == nullptr) return nullptr;
  return std::shared_ptr<Storage>(new Storage(data, bytes, /*owns=*/true, nullptr));
}

std::shared_ptr<Storage> Storage::Wrap(void* data, std::size_t bytes,
                                       std::shared_ptr<const void> owner) {
  return std::shared_ptr<Storage>(
      new Storage(static_cast<std::byte*>(data), bytes, /*owns=*/false, std::move(owner)));
}

Storage::~Storage() {
  if (owns_) AlignedFree(data_);
}

// --- Construction ---

Expected<Tensor> Tensor::TryEmpty(const Shape& shape, DType dtype) {
  const auto numel = static_cast<std::size_t>(shape.NumElements());
  const std::size_t bytes = DTypeStorageBytes(dtype, numel);
  std::shared_ptr<Storage> storage = Storage::Allocate(bytes);
  if (storage == nullptr) {
    return OutOfMemoryError("cannot allocate " + std::to_string(bytes) + " bytes for tensor " +
                            shape.ToString());
  }
  return Tensor(std::move(storage), 0, shape, ContiguousStrides(shape), dtype);
}

Tensor Tensor::Empty(const Shape& shape, DType dtype) {
  Expected<Tensor> t = TryEmpty(shape, dtype);
  RML_CHECK(t.has_value(), t.status().ToString());
  return std::move(t).value();
}

Tensor Tensor::Zeros(const Shape& shape, DType dtype) {
  Tensor t = Empty(shape, dtype);
  std::memset(t.raw_data(), 0, t.storage_->size());
  return t;
}

Tensor Tensor::Full(const Shape& shape, float value, DType dtype) {
  Tensor t = Empty(shape, dtype);
  DispatchPlain(dtype, [&](auto tag) {
    using T = decltype(tag);
    std::fill_n(t.data<T>(), t.numel(), ConvertValue<T>(value));
  });
  return t;
}

Tensor Tensor::Arange(std::int64_t n) {
  Tensor t = Empty(Shape{n});
  float* p = t.data<float>();
  for (std::int64_t i = 0; i < n; ++i) p[i] = static_cast<float>(i);
  return t;
}

Tensor Tensor::FromBuffer(void* data, const Shape& shape, DType dtype,
                          std::shared_ptr<const void> owner) {
  const std::size_t bytes = DTypeStorageBytes(dtype, static_cast<std::size_t>(shape.NumElements()));
  return Tensor(Storage::Wrap(data, bytes, std::move(owner)), 0, shape, ContiguousStrides(shape),
                dtype);
}

// --- Metadata and access ---

bool Tensor::IsContiguous() const {
  std::int64_t expected = 1;
  for (int i = rank() - 1; i >= 0; --i) {
    if (shape_[i] == 0) return true;
    if (shape_[i] != 1 && strides_[i] != expected) return false;
    expected *= shape_[i];
  }
  return true;
}

std::byte* Tensor::raw_data() const {
  RML_CHECK(storage_ != nullptr, "tensor has no storage");
  return storage_->data() + DTypeStorageBytes(dtype_, static_cast<std::size_t>(offset_));
}

std::int64_t Tensor::ElementOffset(std::initializer_list<std::int64_t> index) const {
  RML_DCHECK(static_cast<int>(index.size()) == rank(), "index rank does not match tensor rank");
  std::int64_t offset = 0;
  int axis = 0;
  for (std::int64_t i : index) {
    RML_DCHECK(i >= 0 && i < shape_[axis], "index out of bounds");
    offset += i * strides_[axis++];
  }
  return offset;
}

float Tensor::Item() const {
  RML_CHECK(numel() == 1, "Item() needs a tensor with exactly one element");
  float out = 0;
  DispatchPlain(dtype_, [&](auto tag) {
    using T = decltype(tag);
    out = ConvertValue<float>(*reinterpret_cast<const T*>(raw_data()));
  });
  return out;
}

void Tensor::CheckNotQuantized(const char* op) const {
  RML_CHECK(!DTypeIsQuantized(dtype_), std::string(op) + " does not support quantized dtypes");
}

// --- Views ---

Tensor Tensor::View(const Shape& shape) const {
  RML_CHECK(IsContiguous(), "View() needs a contiguous tensor; use Reshape()");
  RML_CHECK(shape.NumElements() == numel(), "reshape must keep the number of elements");
  const Shape& out = shape;
  if (DTypeIsQuantized(dtype_) && out.rank() > 0) {
    RML_CHECK(out[out.rank() - 1] % static_cast<std::int64_t>(kQuantBlock) == 0,
              "quantized rows must be a whole number of blocks");
  }
  return Tensor(storage_, offset_, out, ContiguousStrides(out), dtype_);
}

Tensor Tensor::View(std::initializer_list<std::int64_t> dims) const {
  return View(InferShape(dims, numel()));
}

std::optional<Tensor> Tensor::TryView(const Shape& shape) const {
  RML_CHECK(shape.NumElements() == numel(), "reshape must keep the number of elements");
  if (IsContiguous()) return View(shape);
  if (DTypeIsQuantized(dtype_)) return std::nullopt;
  std::optional<Strides> strides = ViewStrides(shape_, strides_, shape);
  if (!strides) return std::nullopt;
  return Tensor(storage_, offset_, shape, *strides, dtype_);
}

Tensor Tensor::Reshape(const Shape& shape) const {
  return IsContiguous() ? View(shape) : Contiguous().View(shape);
}

Tensor Tensor::Reshape(std::initializer_list<std::int64_t> dims) const {
  return Reshape(InferShape(dims, numel()));
}

Tensor Tensor::Transpose(int axis0, int axis1) const {
  CheckNotQuantized("Transpose");
  axis0 = NormalizeAxis(axis0, rank());
  axis1 = NormalizeAxis(axis1, rank());
  Tensor t = *this;
  std::swap(t.shape_[axis0], t.shape_[axis1]);
  std::swap(t.strides_[axis0], t.strides_[axis1]);
  return t;
}

Tensor Tensor::Permute(std::initializer_list<int> order) const {
  return Permute(std::span<const int>(order.begin(), order.size()));
}

Tensor Tensor::Permute(std::span<const int> order) const {
  CheckNotQuantized("Permute");
  RML_CHECK(static_cast<int>(order.size()) == rank(), "Permute needs one entry per axis");
  std::array<bool, Shape::kMaxRank> seen{};
  Tensor t = *this;
  for (int i = 0; i < rank(); ++i) {
    const int src = NormalizeAxis(order[static_cast<std::size_t>(i)], rank());
    RML_CHECK(!seen[static_cast<std::size_t>(src)], "Permute order repeats an axis");
    seen[static_cast<std::size_t>(src)] = true;
    t.shape_[i] = shape_[src];
    t.strides_[i] = strides_[src];
  }
  return t;
}

Tensor Tensor::Slice(int axis, std::int64_t start, std::int64_t end, std::int64_t step) const {
  axis = NormalizeAxis(axis, rank());
  RML_CHECK(step > 0, "Slice step must be positive");
  const std::int64_t size = shape_[axis];
  const auto clamp = [size](std::int64_t i) {
    if (i < 0) i += size;
    return i < 0 ? 0 : (i > size ? size : i);
  };
  start = clamp(start);
  end = clamp(end);
  const std::int64_t length = end > start ? (end - start + step - 1) / step : 0;
  if (DTypeIsQuantized(dtype_) && axis == rank() - 1) {
    const auto block = static_cast<std::int64_t>(kQuantBlock);
    RML_CHECK(step == 1 && start % block == 0 && length % block == 0,
              "quantized slices along a row must be whole blocks");
  }
  Tensor t = *this;
  t.offset_ += start * strides_[axis];
  t.shape_[axis] = length;
  t.strides_[axis] *= step;
  return t;
}

Tensor Tensor::Select(int axis, std::int64_t index) const {
  axis = NormalizeAxis(axis, rank());
  if (index < 0) index += shape_[axis];
  RML_CHECK(index >= 0 && index < shape_[axis], "Select index out of range");
  if (DTypeIsQuantized(dtype_)) RML_CHECK(axis != rank() - 1, "cannot select inside a block");
  Tensor t = *this;
  t.offset_ += index * strides_[axis];
  t.shape_.Erase(axis);
  t.strides_.Erase(axis);
  return t;
}

Tensor Tensor::Squeeze(int axis) const {
  axis = NormalizeAxis(axis, rank());
  RML_CHECK(shape_[axis] == 1, "Squeeze needs an axis of size 1");
  Tensor t = *this;
  t.shape_.Erase(axis);
  t.strides_.Erase(axis);
  return t;
}

Tensor Tensor::Unsqueeze(int axis) const {
  axis = NormalizeAxis(axis, rank() + 1);
  Tensor t = *this;
  const std::int64_t stride = axis < rank() ? shape_[axis] * strides_[axis] : 1;
  t.shape_.Insert(axis, 1);
  t.strides_.Insert(axis, stride);
  return t;
}

Tensor Tensor::Expand(const Shape& shape) const {
  CheckNotQuantized("Expand");
  Tensor t = *this;
  t.strides_ = BroadcastStrides(shape_, strides_, shape);
  t.shape_ = shape;
  return t;
}

// --- Copies ---

Tensor Tensor::Contiguous() const { return IsContiguous() ? *this : Clone(); }

Tensor Tensor::Clone() const {
  Tensor t = Empty(shape_, dtype_);
  t.CopyFrom(*this);
  return t;
}

void Tensor::CopyFrom(const Tensor& src) const {
  RML_CHECK(shape_ == src.shape_,
            "CopyFrom shape mismatch: " + shape_.ToString() + " vs " + src.shape_.ToString());
  RML_CHECK(dtype_ == src.dtype_, "CopyFrom dtype mismatch; use To()");
  StridedCopy(*this, src);
}

Tensor Tensor::To(DType dtype) const {
  if (dtype == dtype_) return Clone();
  Tensor out = Empty(shape_, dtype);
  DispatchPlain(dtype_, [&](auto src_tag) {
    using S = decltype(src_tag);
    DispatchPlain(dtype, [&](auto dst_tag) {
      using D = decltype(dst_tag);
      D* dp = out.data<D>();
      const S* sp = data<S>();
      internal::ForEachRow<2>(
          shape_, {out.strides_, strides_}, [&](auto offsets, std::int64_t n, auto inner) {
            for (std::int64_t i = 0; i < n; ++i) {
              dp[offsets[0] + i * inner[0]] = ConvertValue<D>(sp[offsets[1] + i * inner[1]]);
            }
          });
    });
  });
  return out;
}

std::string Tensor::ToString() const {
  std::string out = "Tensor(" + std::string(DTypeName(dtype_)) + ", " + shape_.ToString() + ")";
  if (!defined() || DTypeIsQuantized(dtype_) || numel() > 1000) return out;
  const Tensor f = To(DType::kF32);
  const float* p = f.data<float>();
  std::int64_t flat = 0;
  const auto print = [&](auto&& self, int axis) -> void {
    if (axis == rank()) {
      std::string v = std::to_string(p[flat++]);
      v.erase(v.find_last_not_of('0') + 1);
      if (!v.empty() && v.back() == '.') v.pop_back();
      out += v;
      return;
    }
    out += "[";
    for (std::int64_t i = 0; i < shape_[axis]; ++i) {
      if (i > 0) out += ", ";
      self(self, axis + 1);
    }
    out += "]";
  };
  out += " ";
  print(print, 0);
  return out;
}

}  // namespace rml
