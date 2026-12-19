#include "rml/core/shape.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>

#include "rml/core/check.h"

namespace rml {

Shape::Shape(std::initializer_list<std::int64_t> dims)
    : Shape(std::span<const std::int64_t>(dims.begin(), dims.size())) {}

Shape::Shape(std::span<const std::int64_t> dims) {
  RML_CHECK(dims.size() <= kMaxRank, "rank exceeds Shape::kMaxRank");
  for (std::int64_t dim : dims) PushBack(dim);
}

std::int64_t Shape::NumElements() const {
  std::int64_t n = 1;
  for (std::int64_t dim : *this) n *= dim;
  return n;
}

void Shape::PushBack(std::int64_t dim) {
  RML_CHECK(rank_ < kMaxRank, "rank exceeds Shape::kMaxRank");
  RML_CHECK(dim >= 0, "negative dimension");
  dims_[static_cast<std::size_t>(rank_++)] = dim;
}

void Shape::Insert(int axis, std::int64_t dim) {
  RML_CHECK(axis >= 0 && axis <= rank_, "insert axis out of range");
  RML_CHECK(rank_ < kMaxRank, "rank exceeds Shape::kMaxRank");
  for (int i = rank_; i > axis; --i) (*this)[i] = (*this)[i - 1];
  ++rank_;
  (*this)[axis] = dim;
}

void Shape::Erase(int axis) {
  RML_CHECK(axis >= 0 && axis < rank_, "erase axis out of range");
  for (int i = axis; i + 1 < rank_; ++i) (*this)[i] = (*this)[i + 1];
  --rank_;
}

std::string Shape::ToString() const {
  std::string out = "[";
  for (int i = 0; i < rank_; ++i) {
    if (i > 0) out += ", ";
    out += std::to_string((*this)[i]);
  }
  return out + "]";
}

bool operator==(const Shape& a, const Shape& b) {
  if (a.rank_ != b.rank_) return false;
  for (int i = 0; i < a.rank_; ++i) {
    if (a[i] != b[i]) return false;
  }
  return true;
}

Strides ContiguousStrides(const Shape& shape) {
  Strides strides = shape;
  std::int64_t stride = 1;
  for (int i = shape.rank() - 1; i >= 0; --i) {
    strides[i] = stride;
    stride *= shape[i];
  }
  return strides;
}

int NormalizeAxis(int axis, int rank) {
  RML_CHECK(axis >= -rank && axis < rank, "axis out of range");
  return axis < 0 ? axis + rank : axis;
}

std::optional<Shape> BroadcastShapes(const Shape& a, const Shape& b) {
  const int rank = a.rank() > b.rank() ? a.rank() : b.rank();
  Shape out;
  for (int i = 0; i < rank; ++i) {
    const int ia = a.rank() - rank + i;
    const int ib = b.rank() - rank + i;
    const std::int64_t da = ia >= 0 ? a[ia] : 1;
    const std::int64_t db = ib >= 0 ? b[ib] : 1;
    if (da != db && da != 1 && db != 1) return std::nullopt;
    out.PushBack(da == 1 ? db : da);
  }
  return out;
}

Strides BroadcastStrides(const Shape& shape, const Strides& strides, const Shape& target) {
  RML_CHECK(shape.rank() <= target.rank(), "cannot broadcast to a lower rank");
  Strides out = target;
  const int offset = target.rank() - shape.rank();
  for (int i = 0; i < target.rank(); ++i) {
    const int src = i - offset;
    if (src < 0 || (shape[src] == 1 && target[i] != 1)) {
      out[i] = 0;
    } else {
      RML_CHECK(shape[src] == target[i], "shape does not broadcast to target");
      out[i] = strides[src];
    }
  }
  return out;
}

std::optional<Strides> ViewStrides(const Shape& shape, const Strides& strides,
                                   const Shape& target) {
  if (shape.NumElements() != target.NumElements()) return std::nullopt;
  if (target.NumElements() == 0) return ContiguousStrides(target);
  // Walk runs of source dimensions that sit back to back in memory, innermost
  // first, and give each run the target dimensions whose product it covers.
  Strides out = target;
  int t = target.rank() - 1;
  int s = shape.rank() - 1;
  while (s >= 0) {
    if (shape[s] == 1) {
      --s;
      continue;
    }
    const std::int64_t base = strides[s];
    std::int64_t run = shape[s];
    for (--s; s >= 0 && (shape[s] == 1 || strides[s] == base * run); --s) run *= shape[s];
    std::int64_t covered = 1;
    for (; t >= 0 && covered < run; --t) {
      out[t] = base * covered;
      covered *= target[t];
    }
    if (covered != run) return std::nullopt;
  }
  for (; t >= 0; --t) out[t] = t + 1 < target.rank() ? out[t + 1] * target[t + 1] : 1;
  return out;
}

}  // namespace rml
