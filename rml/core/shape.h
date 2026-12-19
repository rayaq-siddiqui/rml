#ifndef RML_CORE_SHAPE_H_
#define RML_CORE_SHAPE_H_

// Shapes, strides and broadcasting.
// https://rayaq.ca/ml-models/tensors-and-shapes
//
// A Shape is a fixed-capacity list of dimension sizes, stored inline so that
// building views never allocates. Strides use the same type and count
// elements, not bytes; a stride of 0 repeats one element along a dimension,
// which is how broadcasting is represented without copying.

#include <array>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>

namespace rml {

class Shape {
 public:
  static constexpr int kMaxRank = 8;

  Shape() = default;
  Shape(std::initializer_list<std::int64_t> dims);
  explicit Shape(std::span<const std::int64_t> dims);

  int rank() const { return rank_; }
  bool empty() const { return rank_ == 0; }
  std::int64_t operator[](int axis) const { return dims_[static_cast<std::size_t>(axis)]; }
  std::int64_t& operator[](int axis) { return dims_[static_cast<std::size_t>(axis)]; }
  const std::int64_t* begin() const { return dims_.data(); }
  const std::int64_t* end() const { return dims_.data() + rank_; }
  std::span<const std::int64_t> dims() const {
    return {dims_.data(), static_cast<std::size_t>(rank_)};
  }

  // Product of the dimensions; 1 for a scalar (rank 0).
  std::int64_t NumElements() const;

  void PushBack(std::int64_t dim);
  void Insert(int axis, std::int64_t dim);
  void Erase(int axis);

  std::string ToString() const;  // "[2, 3, 4]"

  friend bool operator==(const Shape& a, const Shape& b);

 private:
  std::array<std::int64_t, kMaxRank> dims_{};
  int rank_ = 0;
};

using Strides = Shape;

// Row-major (C order) strides: the last dimension is contiguous.
Strides ContiguousStrides(const Shape& shape);

// Maps a possibly negative axis (-1 is the last) into [0, rank). RML_CHECKs
// that it is in range.
int NormalizeAxis(int axis, int rank);

// NumPy broadcasting: align shapes on the right; each pair of dimensions must
// be equal or one of them 1. Returns nullopt when the shapes are incompatible.
std::optional<Shape> BroadcastShapes(const Shape& a, const Shape& b);

// Strides that read a tensor of `shape` with `strides` as if it had shape
// `target` (which `shape` must broadcast to): stretched dimensions get stride 0.
Strides BroadcastStrides(const Shape& shape, const Strides& strides, const Shape& target);

// Strides that read the elements of a tensor of `shape` with `strides`, in
// row-major order, as a tensor of shape `target`, or nullopt when no strides
// can. Dimensions can be split or merged only where they are laid out
// together: splitting the last axis of a column slice works, flattening a
// transpose does not.
std::optional<Strides> ViewStrides(const Shape& shape, const Strides& strides, const Shape& target);

}  // namespace rml

#endif  // RML_CORE_SHAPE_H_
