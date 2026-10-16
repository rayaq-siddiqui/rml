#include "rml/data/dataset.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::data {
namespace {

Shape WithLeading(std::int64_t n, const Shape& rest) {
  std::vector<std::int64_t> dims = {n};
  for (int i = 0; i < rest.rank(); ++i) dims.push_back(rest[i]);
  return Shape(std::span<const std::int64_t>(dims));
}

Shape DropLeading(const Shape& shape) {
  std::vector<std::int64_t> dims;
  for (int i = 1; i < shape.rank(); ++i) dims.push_back(shape[i]);
  return Shape(std::span<const std::int64_t>(dims));
}

}  // namespace

Tensor GatherRows(const Tensor& x, std::span<const std::int64_t> rows) {
  RML_CHECK(x.rank() >= 1, "GatherRows needs a tensor with at least one axis");
  RML_CHECK(!DTypeIsQuantized(x.dtype()), "GatherRows does not support quantized tensors");
  const Tensor xc = x.Contiguous();
  const std::int64_t n = xc.dim(0);
  const std::size_t row_bytes =
      DTypeStorageBytes(xc.dtype(), static_cast<std::size_t>(n == 0 ? 0 : xc.numel() / n));
  Tensor out = Tensor::Empty(
      WithLeading(static_cast<std::int64_t>(rows.size()), DropLeading(xc.shape())), xc.dtype());
  const std::byte* src = xc.raw_data();
  std::byte* dst = out.raw_data();
  for (std::size_t i = 0; i < rows.size(); ++i) {
    RML_CHECK(rows[i] >= 0 && rows[i] < n, "GatherRows: row index out of range");
    std::memcpy(dst + i * row_bytes, src + static_cast<std::size_t>(rows[i]) * row_bytes,
                row_bytes);
  }
  return out;
}

Tensor Stack(std::span<const Tensor> tensors) {
  RML_CHECK(!tensors.empty(), "Stack needs at least one tensor");
  const Shape& shape = tensors[0].shape();
  const DType dtype = tensors[0].dtype();
  RML_CHECK(!DTypeIsQuantized(dtype), "Stack does not support quantized tensors");
  const std::size_t bytes = DTypeStorageBytes(dtype, static_cast<std::size_t>(shape.NumElements()));
  Tensor out = Tensor::Empty(WithLeading(static_cast<std::int64_t>(tensors.size()), shape), dtype);
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    RML_CHECK(tensors[i].shape() == shape && tensors[i].dtype() == dtype,
              "Stack needs tensors of one shape and dtype");
    std::memcpy(out.raw_data() + i * bytes, tensors[i].Contiguous().raw_data(), bytes);
  }
  return out;
}

std::vector<Tensor> Dataset::GetBatch(std::span<const std::int64_t> indices) const {
  RML_CHECK(!indices.empty(), "GetBatch needs at least one index");
  std::vector<std::vector<Tensor>> examples;
  examples.reserve(indices.size());
  for (std::int64_t i : indices) examples.push_back(Get(i));
  std::vector<Tensor> batch;
  std::vector<Tensor> field(indices.size());
  for (std::size_t f = 0; f < examples[0].size(); ++f) {
    for (std::size_t e = 0; e < examples.size(); ++e) field[e] = examples[e][f];
    batch.push_back(Stack(field));
  }
  return batch;
}

TensorDataset::TensorDataset(std::vector<Tensor> fields) : fields_(std::move(fields)) {
  RML_CHECK(!fields_.empty(), "TensorDataset needs at least one field");
  for (const Tensor& f : fields_) {
    RML_CHECK(f.rank() >= 1 && f.dim(0) == fields_[0].dim(0),
              "TensorDataset fields must share their first dimension");
  }
}

std::int64_t TensorDataset::size() const { return fields_[0].dim(0); }

std::vector<Tensor> TensorDataset::Get(std::int64_t index) const {
  RML_CHECK(index >= 0 && index < size(), "TensorDataset index out of range");
  std::vector<Tensor> example;
  for (const Tensor& f : fields_) example.push_back(f.Select(0, index));
  return example;
}

std::vector<Tensor> TensorDataset::GetBatch(std::span<const std::int64_t> indices) const {
  std::vector<Tensor> batch;
  for (const Tensor& f : fields_) batch.push_back(GatherRows(f, indices));
  return batch;
}

Subset::Subset(const Dataset& base, std::vector<std::int64_t> indices)
    : base_(base), indices_(std::move(indices)) {
  for (std::int64_t i : indices_) {
    RML_CHECK(i >= 0 && i < base_.size(), "Subset index out of range");
  }
}

std::int64_t Subset::size() const { return static_cast<std::int64_t>(indices_.size()); }

std::vector<Tensor> Subset::Get(std::int64_t index) const {
  RML_CHECK(index >= 0 && index < size(), "Subset index out of range");
  return base_.Get(indices_[static_cast<std::size_t>(index)]);
}

std::vector<Tensor> Subset::GetBatch(std::span<const std::int64_t> indices) const {
  std::vector<std::int64_t> mapped;
  mapped.reserve(indices.size());
  for (std::int64_t i : indices) {
    RML_CHECK(i >= 0 && i < size(), "Subset index out of range");
    mapped.push_back(indices_[static_cast<std::size_t>(i)]);
  }
  return base_.GetBatch(mapped);
}

DataLoader::DataLoader(const Dataset& dataset, DataLoaderOptions options)
    : dataset_(dataset), options_(options) {
  RML_CHECK(options.batch_size > 0, "batch_size must be positive");
  StartEpoch(0);
}

std::int64_t DataLoader::num_batches() const {
  const std::int64_t n = dataset_.size();
  return options_.drop_last ? n / options_.batch_size
                            : (n + options_.batch_size - 1) / options_.batch_size;
}

void DataLoader::StartEpoch(std::int64_t epoch) {
  RML_CHECK(epoch >= 0, "epoch must be non-negative");
  if (options_.shuffle) {
    random::Generator gen(options_.seed, static_cast<std::uint64_t>(epoch));
    order_ = random::Permutation(dataset_.size(), gen);
  } else {
    order_.resize(static_cast<std::size_t>(dataset_.size()));
    std::iota(order_.begin(), order_.end(), std::int64_t{0});
  }
  position_ = 0;
}

bool DataLoader::Next(std::vector<Tensor>& batch) {
  const std::int64_t n = static_cast<std::int64_t>(order_.size());
  const std::int64_t end = std::min(position_ + options_.batch_size, n);
  if (end <= position_ || (options_.drop_last && end - position_ < options_.batch_size)) {
    return false;
  }
  batch = dataset_.GetBatch(std::span<const std::int64_t>(order_).subspan(
      static_cast<std::size_t>(position_), static_cast<std::size_t>(end - position_)));
  position_ = end;
  return true;
}

}  // namespace rml::data
