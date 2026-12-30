#ifndef RML_CORE_TENSOR_H_
#define RML_CORE_TENSOR_H_

// Tensor: a typed, strided view of shared storage.
// https://rayaq.ca/ml-models/tensors-and-shapes
//
// Several tensors can share one Storage. Reshape (of a contiguous tensor),
// Transpose, Permute, Slice, Select, Squeeze, Unsqueeze and Expand return
// views: they change only shape, strides and offset, never data. Contiguous()
// and Clone() copy. Writes through a view are visible through every tensor
// that shares its storage.
//
// Block-quantized dtypes (Q8_0, Q4_0) support only views that keep rows
// contiguous and block aligned; kernels unpack them on the fly.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"

namespace rml {

// A reference-counted byte buffer: either 64-byte aligned heap memory owned by
// the storage, or external memory (an mmap'ed weight file) kept alive by
// `owner`.
class Storage {
 public:
  // Returns nullptr if the allocation fails.
  static std::shared_ptr<Storage> Allocate(std::size_t bytes);
  static std::shared_ptr<Storage> Wrap(void* data, std::size_t bytes,
                                       std::shared_ptr<const void> owner);

  ~Storage();
  Storage(const Storage&) = delete;
  Storage& operator=(const Storage&) = delete;

  std::byte* data() const { return data_; }
  std::size_t size() const { return size_; }

 private:
  Storage(std::byte* data, std::size_t size, bool owns, std::shared_ptr<const void> owner)
      : data_(data), size_(size), owns_(owns), owner_(std::move(owner)) {}

  std::byte* data_;
  std::size_t size_;
  bool owns_;
  std::shared_ptr<const void> owner_;
};

class Tensor {
 public:
  // An empty rank-0 f32 tensor with no storage; only useful as a placeholder.
  Tensor() = default;

  // Uninitialized storage. Empty RML_CHECKs that allocation succeeds; TryEmpty
  // reports failure as kOutOfMemory.
  static Tensor Empty(const Shape& shape, DType dtype = DType::kF32);
  static Expected<Tensor> TryEmpty(const Shape& shape, DType dtype = DType::kF32);
  static Tensor Zeros(const Shape& shape, DType dtype = DType::kF32);
  static Tensor Full(const Shape& shape, double value, DType dtype = DType::kF32);
  static Tensor Scalar(double value, DType dtype = DType::kF32) {
    return Full(Shape{}, value, dtype);
  }
  // 0, 1, ..., n - 1 as f32.
  static Tensor Arange(std::int64_t n);

  template <class T>
  static Tensor FromValues(const Shape& shape, std::span<const T> values) {
    RML_CHECK(static_cast<std::int64_t>(values.size()) == shape.NumElements(),
              "value count does not match shape");
    Tensor t = Empty(shape, kDTypeOf<T>);
    std::copy(values.begin(), values.end(), t.data<T>());
    return t;
  }
  static Tensor FromValues(const Shape& shape, std::initializer_list<float> values) {
    return FromValues<float>(shape, std::span<const float>(values.begin(), values.size()));
  }

  // A contiguous tensor over external memory, e.g. a tensor inside an mmap'ed
  // file. `owner` keeps the memory alive for as long as any view exists.
  static Tensor FromBuffer(void* data, const Shape& shape, DType dtype,
                           std::shared_ptr<const void> owner = nullptr);

  // --- Metadata ---
  const Shape& shape() const { return shape_; }
  const Strides& strides() const { return strides_; }
  DType dtype() const { return dtype_; }
  int rank() const { return shape_.rank(); }
  std::int64_t dim(int axis) const { return shape_[NormalizeAxis(axis, rank())]; }
  std::int64_t numel() const { return shape_.NumElements(); }
  std::int64_t offset() const { return offset_; }
  bool defined() const { return storage_ != nullptr; }
  bool IsContiguous() const;
  // True when both tensors view the same storage.
  bool SharesStorageWith(const Tensor& other) const { return storage_ == other.storage_; }
  const std::shared_ptr<Storage>& storage() const { return storage_; }

  // --- Element access ---
  // Pointer to the first element. data<T>() checks that T matches dtype().
  std::byte* raw_data() const;
  template <class T>
  T* data() const {
    RML_CHECK(dtype_ == kDTypeOf<T>, "data<T>() type does not match the tensor dtype");
    return reinterpret_cast<T*>(raw_data());
  }

  // Strided access by index; RML_DCHECKs bounds. For tests and readable
  // reference code, not for kernels.
  template <class T>
  T& At(std::initializer_list<std::int64_t> index) const {
    return data<T>()[ElementOffset(index)];
  }
  // The value of a rank-0 or one-element tensor as float.
  float Item() const;

  // --- Views (no copy) ---
  // Copies when the tensor is not contiguous, like torch.reshape. The
  // initializer-list form may contain one -1, inferred from the element count:
  // t.Reshape({batch, -1}).
  Tensor Reshape(const Shape& shape) const;
  Tensor Reshape(std::initializer_list<std::int64_t> dims) const;
  // Like Reshape but never copies; RML_CHECKs that the tensor is contiguous.
  Tensor View(const Shape& shape) const;
  Tensor View(std::initializer_list<std::int64_t> dims) const;
  // A view with `shape` when the strides allow one (see ViewStrides), even if
  // the tensor is not contiguous; nullopt when only a copy would do.
  std::optional<Tensor> TryView(const Shape& shape) const;
  Tensor Transpose(int axis0, int axis1) const;
  // `order[i]` is the input axis that becomes output axis i.
  Tensor Permute(std::initializer_list<int> order) const;
  Tensor Permute(std::span<const int> order) const;
  // Elements [start, end) of `axis` taking every `step`th. Negative start and
  // end count from the end; out-of-range bounds are clamped (Python slicing).
  Tensor Slice(int axis, std::int64_t start, std::int64_t end, std::int64_t step = 1) const;
  // Index `index` of `axis`, removing that axis.
  Tensor Select(int axis, std::int64_t index) const;
  Tensor Squeeze(int axis) const;
  Tensor Unsqueeze(int axis) const;
  // Broadcast to `shape` with zero strides; the result must not be written.
  Tensor Expand(const Shape& shape) const;

  // --- Copies ---
  // Returns *this when already contiguous, otherwise a contiguous copy.
  Tensor Contiguous() const;
  Tensor Clone() const;
  // Converts between the plain dtypes (float to int truncates, complex to
  // real drops the imaginary part). Returns a copy even when nothing changes.
  // Quantization lives in rml/quant.
  Tensor To(DType dtype) const;
  // Copies `src` into this tensor elementwise; shapes and dtypes must match.
  void CopyFrom(const Tensor& src) const;

  // "Tensor(f32, [2, 3]) [[0, 1, 2], [3, 4, 5]]", eliding large tensors.
  std::string ToString() const;

 private:
  Tensor(std::shared_ptr<Storage> storage, std::int64_t offset, const Shape& shape,
         const Strides& strides, DType dtype)
      : storage_(std::move(storage)),
        offset_(offset),
        shape_(shape),
        strides_(strides),
        dtype_(dtype) {}

  std::int64_t ElementOffset(std::initializer_list<std::int64_t> index) const;
  void CheckNotQuantized(const char* op) const;

  std::shared_ptr<Storage> storage_;
  std::int64_t offset_ = 0;  // In elements.
  Shape shape_;
  Strides strides_;
  DType dtype_ = DType::kF32;
};

}  // namespace rml

#endif  // RML_CORE_TENSOR_H_
