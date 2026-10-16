#ifndef RML_DATA_DATASET_H_
#define RML_DATA_DATASET_H_

// Datasets and the loader that batches them.
// https://rayaq.ca/ml-models/data-loading-and-batching
//
// A Dataset is a list of examples, each a fixed number of tensors (say
// features and a label). A DataLoader walks it in batches, collating examples
// by stacking each tensor along a new leading axis. Shuffling draws the epoch's
// order from Generator(seed, epoch), so epoch e is the same permutation however
// many epochs ran before it: training resumed from a checkpoint replays exactly.

#include <cstdint>
#include <span>
#include <vector>

#include "rml/core/tensor.h"

namespace rml::data {

// Copies rows `rows` (indices along axis 0) of `x` into a new contiguous tensor
// of shape [rows.size(), x.shape[1:]...]. Works for any non-quantized dtype.
Tensor GatherRows(const Tensor& x, std::span<const std::int64_t> rows);

// Stacks equally shaped, same-dtype tensors along a new axis 0.
Tensor Stack(std::span<const Tensor> tensors);

class Dataset {
 public:
  virtual ~Dataset() = default;

  virtual std::int64_t size() const = 0;
  // The tensors of example `index`.
  virtual std::vector<Tensor> Get(std::int64_t index) const = 0;
  // The examples at `indices`, collated: one stacked tensor per field. The
  // default stacks Get() results; in-memory datasets override it.
  virtual std::vector<Tensor> GetBatch(std::span<const std::int64_t> indices) const;
};

// Examples are the rows of a few tensors that share their first dimension,
// e.g. features [N, D] and labels [N].
class TensorDataset : public Dataset {
 public:
  explicit TensorDataset(std::vector<Tensor> fields);

  std::int64_t size() const override;
  std::vector<Tensor> Get(std::int64_t index) const override;
  std::vector<Tensor> GetBatch(std::span<const std::int64_t> indices) const override;

  const std::vector<Tensor>& fields() const { return fields_; }

 private:
  std::vector<Tensor> fields_;
};

// A view of another dataset restricted to some of its indices, e.g. one side
// of a train/test split. The base dataset must outlive it.
class Subset : public Dataset {
 public:
  Subset(const Dataset& base, std::vector<std::int64_t> indices);

  std::int64_t size() const override;
  std::vector<Tensor> Get(std::int64_t index) const override;
  std::vector<Tensor> GetBatch(std::span<const std::int64_t> indices) const override;

 private:
  const Dataset& base_;
  std::vector<std::int64_t> indices_;
};

struct DataLoaderOptions {
  std::int64_t batch_size = 32;
  bool shuffle = true;
  // Drops a final batch smaller than batch_size, keeping batch shapes fixed.
  bool drop_last = false;
  std::uint64_t seed = 0;
};

// Usage:
//   DataLoader loader(dataset, {.batch_size = 64});
//   for (int epoch = 0; epoch < n; ++epoch) {
//     loader.StartEpoch(epoch);
//     std::vector<Tensor> batch;
//     while (loader.Next(batch)) { ... }
//   }
class DataLoader {
 public:
  // The dataset must outlive the loader.
  DataLoader(const Dataset& dataset, DataLoaderOptions options = {});

  // Batches per epoch.
  std::int64_t num_batches() const;
  // Orders the examples for `epoch` and rewinds to the first batch.
  void StartEpoch(std::int64_t epoch);
  // Fills `batch` with the next batch; false once the epoch is exhausted.
  bool Next(std::vector<Tensor>& batch);

 private:
  const Dataset& dataset_;
  DataLoaderOptions options_;
  std::vector<std::int64_t> order_;
  std::int64_t position_ = 0;
};

}  // namespace rml::data

#endif  // RML_DATA_DATASET_H_
