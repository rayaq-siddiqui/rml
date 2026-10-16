#include "rml/data/dataset.h"

#include <cstdint>
#include <set>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/tensor.h"

namespace rml::data {
namespace {

// Ten examples: features [10, 2] with row i = (i, 10 i) and i32 labels i % 3.
TensorDataset Toy() {
  std::vector<float> x;
  std::vector<std::int32_t> y;
  for (int i = 0; i < 10; ++i) {
    x.push_back(static_cast<float>(i));
    x.push_back(static_cast<float>(10 * i));
    y.push_back(i % 3);
  }
  return TensorDataset(
      {Tensor::FromValues<float>({10, 2}, x), Tensor::FromValues<std::int32_t>({10}, y)});
}

TEST(GatherRowsTest, CopiesRowsOfAnyDtype) {
  const Tensor x = Tensor::FromValues({3, 2}, {0, 1, 2, 3, 4, 5});
  const std::vector<std::int64_t> rows = {2, 0, 2};
  const Tensor g = GatherRows(x, rows);
  EXPECT_EQ(g.shape(), Shape({3, 2}));
  EXPECT_EQ(g.data<float>()[0], 4);
  EXPECT_EQ(g.data<float>()[3], 1);
  const Tensor labels = Tensor::FromValues<std::int32_t>({3}, std::vector<std::int32_t>{7, 8, 9});
  EXPECT_EQ(GatherRows(labels, rows).data<std::int32_t>()[1], 7);
}

TEST(GatherRowsTest, ReadsStridedViews) {
  const Tensor x = Tensor::FromValues({2, 3}, {0, 1, 2, 3, 4, 5}).Transpose(0, 1);
  const std::vector<std::int64_t> rows = {1};
  const Tensor g = GatherRows(x, rows);
  EXPECT_EQ(g.data<float>()[0], 1);
  EXPECT_EQ(g.data<float>()[1], 4);
}

TEST(StackTest, AddsALeadingAxis) {
  const std::vector<Tensor> parts = {Tensor::FromValues({2}, {1, 2}),
                                     Tensor::FromValues({2}, {3, 4})};
  const Tensor s = Stack(parts);
  EXPECT_EQ(s.shape(), Shape({2, 2}));
  EXPECT_EQ(s.data<float>()[2], 3);
}

TEST(TensorDatasetTest, GetAndGetBatchAgree) {
  const TensorDataset ds = Toy();
  EXPECT_EQ(ds.size(), 10);
  const std::vector<Tensor> ex = ds.Get(4);
  EXPECT_EQ(ex[0].data<float>()[1], 40);
  const std::vector<std::int64_t> idx = {4, 7};
  const std::vector<Tensor> batch = ds.GetBatch(idx);
  ASSERT_EQ(batch.size(), 2u);
  EXPECT_EQ(batch[0].shape(), Shape({2, 2}));
  EXPECT_EQ(batch[1].dtype(), DType::kI32);
  EXPECT_EQ(batch[1].data<std::int32_t>()[1], 1);
  // The generic stacking path matches the gather path.
  const std::vector<Tensor> generic = ds.Dataset::GetBatch(idx);
  EXPECT_EQ(generic[0].data<float>()[3], batch[0].data<float>()[3]);
}

TEST(SubsetTest, RemapsIndices) {
  const TensorDataset ds = Toy();
  const Subset sub(ds, {9, 3});
  EXPECT_EQ(sub.size(), 2);
  EXPECT_EQ(sub.Get(0)[0].data<float>()[0], 9);
  const std::vector<std::int64_t> idx = {1};
  EXPECT_EQ(sub.GetBatch(idx)[0].data<float>()[0], 3);
}

std::vector<float> FirstColumnOfEpoch(DataLoader& loader, std::int64_t epoch) {
  loader.StartEpoch(epoch);
  std::vector<float> seen;
  std::vector<Tensor> batch;
  while (loader.Next(batch)) {
    for (std::int64_t r = 0; r < batch[0].dim(0); ++r)
      seen.push_back(batch[0].data<float>()[2 * r]);
  }
  return seen;
}

TEST(DataLoaderTest, SequentialBatchesCoverEverything) {
  const TensorDataset ds = Toy();
  DataLoader loader(ds, {.batch_size = 4, .shuffle = false});
  EXPECT_EQ(loader.num_batches(), 3);
  std::vector<Tensor> batch;
  std::vector<std::int64_t> sizes;
  while (loader.Next(batch)) sizes.push_back(batch[0].dim(0));
  EXPECT_EQ(sizes, (std::vector<std::int64_t>{4, 4, 2}));
  EXPECT_EQ(FirstColumnOfEpoch(loader, 0), (std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}));
}

TEST(DataLoaderTest, DropLastKeepsBatchesFull) {
  const TensorDataset ds = Toy();
  DataLoader loader(ds, {.batch_size = 4, .shuffle = false, .drop_last = true});
  EXPECT_EQ(loader.num_batches(), 2);
  EXPECT_EQ(FirstColumnOfEpoch(loader, 0).size(), 8u);
}

TEST(DataLoaderTest, ShuffleIsAPermutationFixedPerEpoch) {
  const TensorDataset ds = Toy();
  DataLoader a(ds, {.batch_size = 3, .seed = 42});
  DataLoader b(ds, {.batch_size = 3, .seed = 42});
  const std::vector<float> a0 = FirstColumnOfEpoch(a, 0);
  const std::vector<float> a1 = FirstColumnOfEpoch(a, 1);
  EXPECT_EQ(std::set<float>(a0.begin(), a0.end()).size(), 10u);
  EXPECT_NE(a0, a1);
  // Epoch 1 is the same order whether or not epoch 0 ran first.
  EXPECT_EQ(FirstColumnOfEpoch(b, 1), a1);
}

}  // namespace
}  // namespace rml::data
