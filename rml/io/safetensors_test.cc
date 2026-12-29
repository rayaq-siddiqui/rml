#include "rml/io/safetensors.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::io {
namespace {

std::string TempPath(const std::string& name) {
  const char* dir = std::getenv("TEST_TMPDIR");
  return std::string(dir ? dir : "/tmp") + "/" + name;
}

// Writes a file with the given raw JSON header and `data_bytes` zero bytes.
std::string WriteRaw(const std::string& name, const std::string& header, std::size_t data_bytes) {
  const std::string path = TempPath(name);
  std::ofstream out(path, std::ios::binary);
  const std::uint64_t len = header.size();
  for (int i = 0; i < 8; ++i) out.put(static_cast<char>((len >> (8 * i)) & 0xff));
  out << header << std::string(data_bytes, '\0');
  return path;
}

bool SameBytes(const Tensor& a, const Tensor& b) {
  if (a.dtype() != b.dtype() || a.shape() != b.shape()) return false;
  const Tensor ca = a.Contiguous();
  const Tensor cb = b.Contiguous();
  const std::size_t n = DTypeStorageBytes(a.dtype(), static_cast<std::size_t>(a.numel()));
  return std::equal(ca.raw_data(), ca.raw_data() + n, cb.raw_data());
}

TEST(SafetensorsTest, RoundTripsEveryDType) {
  const Tensor f32 = Tensor::FromValues(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
  const std::vector<std::int32_t> ints = {7, -8, 9};
  const std::vector<std::int8_t> bytes = {-1, 0, 1, 127};
  const NamedTensors tensors = {
      {"w", f32},
      {"half", f32.To(DType::kF16)},
      {"brain", f32.To(DType::kBF16)},
      {"ids", Tensor::FromValues<std::int32_t>(Shape{3}, ints)},
      {"q", Tensor::FromValues<std::int8_t>(Shape{2, 2}, bytes)},
      {"scalar", Tensor::Scalar(2.5f)},
      {"empty", Tensor::Zeros(Shape{0, 4})},
  };
  const std::string path = TempPath("round_trip.safetensors");
  ASSERT_TRUE(WriteSafetensors(path, tensors, {{"format", "pt"}}).ok());

  Expected<SafetensorsReader> reader = SafetensorsReader::Open(path);
  ASSERT_TRUE(reader.has_value()) << reader.status().ToString();
  EXPECT_EQ(reader->metadata().at("format"), "pt");
  std::vector<std::string> expected_names;
  for (const auto& [name, t] : tensors) expected_names.push_back(name);
  EXPECT_EQ(reader->names(), expected_names);
  for (const auto& [name, t] : tensors) {
    Expected<Tensor> got = reader->Get(name);
    ASSERT_TRUE(got.has_value()) << name;
    EXPECT_TRUE(SameBytes(*got, t)) << name;
  }
}

TEST(SafetensorsTest, WritesStridedViewsInLogicalOrder) {
  const Tensor x = Tensor::FromValues(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
  const std::string path = TempPath("strided.safetensors");
  ASSERT_TRUE(WriteSafetensors(path, {{"t", x.Transpose(0, 1)}}).ok());
  Expected<SafetensorsReader> reader = SafetensorsReader::Open(path);
  ASSERT_TRUE(reader.has_value());
  const Tensor t = reader->Get("t").value();
  EXPECT_EQ(t.shape(), (Shape{3, 2}));
  const std::vector<float> want = {1, 4, 2, 5, 3, 6};
  for (int i = 0; i < 6; ++i) EXPECT_EQ(t.data<float>()[i], want[i]);
}

TEST(SafetensorsTest, TensorsViewTheMappingAndOutliveTheReader) {
  const std::string path = TempPath("view.safetensors");
  ASSERT_TRUE(WriteSafetensors(path, {{"a", Tensor::Full(Shape{16}, 3.0f)}}).ok());
  Tensor a;
  {
    Expected<SafetensorsReader> reader = SafetensorsReader::Open(path);
    ASSERT_TRUE(reader.has_value());
    a = reader->Get("a").value();
  }
  EXPECT_FLOAT_EQ(a.data<float>()[15], 3.0f);
}

TEST(SafetensorsTest, GetAllReturnsFileOrder) {
  const std::string path = TempPath("all.safetensors");
  ASSERT_TRUE(WriteSafetensors(path, {{"z", Tensor::Scalar(1)}, {"a", Tensor::Scalar(2)}}).ok());
  const NamedTensors all = SafetensorsReader::Open(path).value().GetAll().value();
  ASSERT_EQ(all.size(), 2u);
  EXPECT_EQ(all[0].first, "z");
  EXPECT_EQ(all[1].first, "a");
  EXPECT_FLOAT_EQ(all[1].second.Item(), 2.0f);
}

TEST(SafetensorsTest, RejectsDuplicateAndReservedNames) {
  const std::string path = TempPath("dup.safetensors");
  EXPECT_EQ(WriteSafetensors(path, {{"a", Tensor::Scalar(1)}, {"a", Tensor::Scalar(2)}}).code(),
            StatusCode::kInvalidArgument);
  EXPECT_EQ(WriteSafetensors(path, {{"__metadata__", Tensor::Scalar(1)}}).code(),
            StatusCode::kInvalidArgument);
}

TEST(SafetensorsTest, RejectsQuantizedDTypes) {
  const Tensor q = Tensor::Zeros(Shape{32}, DType::kQ8_0);
  EXPECT_EQ(WriteSafetensors(TempPath("q.safetensors"), {{"q", q}}).code(),
            StatusCode::kUnsupported);
}

TEST(SafetensorsTest, MissingTensorIsNotFound) {
  const std::string path = TempPath("missing.safetensors");
  ASSERT_TRUE(WriteSafetensors(path, {{"a", Tensor::Scalar(1)}}).ok());
  EXPECT_EQ(SafetensorsReader::Open(path).value().Get("b").status().code(), StatusCode::kNotFound);
  EXPECT_EQ(SafetensorsReader::Open(TempPath("no_such_file")).status().code(),
            StatusCode::kNotFound);
}

TEST(SafetensorsTest, RejectsMalformedFiles) {
  const auto rejects = [](const std::string& name, const std::string& header,
                          std::size_t data_bytes) {
    const Expected<SafetensorsReader> r =
        SafetensorsReader::Open(WriteRaw(name, header, data_bytes));
    return !r.has_value() && r.status().code() == StatusCode::kInvalidArgument;
  };
  EXPECT_TRUE(rejects("not_json", "{oops", 0));
  EXPECT_TRUE(rejects("array", "[]", 0));
  EXPECT_TRUE(rejects("no_offsets", R"({"a":{"dtype":"F32","shape":[1]}})", 4));
  EXPECT_TRUE(rejects("bad_dtype", R"({"a":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}})", 8));
  EXPECT_TRUE(rejects("past_end", R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})", 4));
  EXPECT_TRUE(
      rejects("size_mismatch", R"({"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}})", 8));
  EXPECT_TRUE(
      rejects("negative_dim", R"({"a":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}})", 4));
  EXPECT_TRUE(rejects(
      "huge_shape",
      R"({"a":{"dtype":"F32","shape":[1099511627776,1099511627776],"data_offsets":[0,4]}})", 4));
  // One dimension more than a Shape holds, and strides that would overflow.
  EXPECT_TRUE(rejects(
      "rank_nine", R"({"a":{"dtype":"F32","shape":[1,1,1,1,1,1,1,1,1],"data_offsets":[0,4]}})", 4));
  EXPECT_TRUE(rejects(
      "huge_empty_shape",
      R"({"a":{"dtype":"F32","shape":[0,1099511627776,1099511627776],"data_offsets":[0,0]}})", 0));
  EXPECT_TRUE(rejects("bad_metadata", R"({"__metadata__":{"k":1}})", 0));

  const std::string short_path = TempPath("short.safetensors");
  std::ofstream(short_path, std::ios::binary) << "abc";
  EXPECT_EQ(SafetensorsReader::Open(short_path).status().code(), StatusCode::kInvalidArgument);

  // A header length larger than the file.
  const std::string long_path = TempPath("long.safetensors");
  {
    std::ofstream out(long_path, std::ios::binary);
    out.put(static_cast<char>(0xff));
    out << std::string(7, '\0') << "{}";
  }
  EXPECT_EQ(SafetensorsReader::Open(long_path).status().code(), StatusCode::kInvalidArgument);
}

TEST(SafetensorsTest, CopiesMisalignedTensors) {
  // An F32 tensor starting at data offset 2 is not 4-byte aligned in the
  // mapping; Get must still return its values.
  const std::string header = R"({"pad":{"dtype":"I8","shape":[2],"data_offsets":[0,2]},)"
                             R"("a":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}})";
  const std::string padded = header + std::string((8 - header.size() % 8) % 8, ' ');
  const std::string path = WriteRaw("misaligned.safetensors", padded, 6);
  Expected<SafetensorsReader> reader = SafetensorsReader::Open(path);
  ASSERT_TRUE(reader.has_value());
  EXPECT_EQ(reader->names(), (std::vector<std::string>{"pad", "a"}));
  const Tensor a = reader->Get("a").value();
  EXPECT_FLOAT_EQ(a.data<float>()[0], 0.0f);
}

}  // namespace
}  // namespace rml::io
