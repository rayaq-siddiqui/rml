#include "rml/io/gguf.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/dtype.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"

namespace rml::io {
namespace {

std::string TempPath(const std::string& name) {
  const char* dir = std::getenv("TEST_TMPDIR");
  return std::string(dir != nullptr ? dir : "/tmp") + "/" + name;
}

void WriteBytes(const std::string& path, const std::string& bytes) {
  std::ofstream out(path, std::ios::binary);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

template <class T>
void Put(std::string& out, T v) {
  out.append(reinterpret_cast<const char*>(&v), sizeof(T));
}

void PutString(std::string& out, const std::string& s) {
  Put<std::uint64_t>(out, s.size());
  out += s;
}

// A file built byte by byte from the spec: one string key and one 2x3 f32
// tensor whose GGUF dims are {3, 2}.
std::string HandBuiltFile(std::uint32_t offset = 0, std::uint32_t type = 0) {
  std::string out = "GGUF";
  Put<std::uint32_t>(out, 3);
  Put<std::uint64_t>(out, 1);
  Put<std::uint64_t>(out, 1);
  PutString(out, "general.architecture");
  Put<std::uint32_t>(out, 8);
  PutString(out, "llama");
  PutString(out, "t");
  Put<std::uint32_t>(out, 2);
  Put<std::uint64_t>(out, 3);
  Put<std::uint64_t>(out, 2);
  Put<std::uint32_t>(out, type);
  Put<std::uint64_t>(out, offset);
  out.resize((out.size() + 31) / 32 * 32, '\0');
  out.resize(out.size() + offset, '\0');
  for (int i = 0; i < 6; ++i) Put<float>(out, static_cast<float>(i));
  return out;
}

TEST(GgufTest, ReadsHandBuiltFile) {
  const std::string path = TempPath("hand.gguf");
  WriteBytes(path, HandBuiltFile());
  Expected<GgufReader> reader = GgufReader::Open(path);
  ASSERT_TRUE(reader.has_value()) << reader.status().message();
  EXPECT_EQ(reader->version(), 3u);
  EXPECT_EQ(*reader->GetString("general.architecture"), "llama");
  ASSERT_EQ(reader->tensors().size(), 1u);
  const GgufTensorInfo& info = reader->tensors()[0];
  EXPECT_EQ(info.shape, Shape({2, 3}));
  EXPECT_EQ(info.bytes, 24u);
  Expected<Tensor> t = reader->Get("t");
  ASSERT_TRUE(t.has_value());
  EXPECT_EQ(t->shape(), Shape({2, 3}));
  EXPECT_FLOAT_EQ(t->At<float>({1, 0}), 3.0f);
  EXPECT_FLOAT_EQ(t->At<float>({1, 2}), 5.0f);
  EXPECT_EQ(reader->GetInt("general.architecture").status().code(), StatusCode::kInvalidArgument);
  EXPECT_EQ(reader->GetInt("missing").status().code(), StatusCode::kNotFound);
  EXPECT_EQ(reader->Get("missing").status().code(), StatusCode::kNotFound);
}

TEST(GgufTest, RoundTripsMetadataAndTensors) {
  GgufMetadata metadata = {
      {"u8", GgufValue::Int(GgufType::kU8, 200)},
      {"i8", GgufValue::Int(GgufType::kI8, -100)},
      {"u16", GgufValue::Int(GgufType::kU16, 60000)},
      {"i16", GgufValue::Int(GgufType::kI16, -30000)},
      {"u32", GgufValue::U32(4000000000u)},
      {"i32", GgufValue::Int(GgufType::kI32, -2000000000)},
      {"u64", GgufValue::Int(GgufType::kU64, std::int64_t{1} << 40)},
      {"i64", GgufValue::Int(GgufType::kI64, -(std::int64_t{1} << 50))},
      {"bool", GgufValue::Bool(true)},
      {"f32", GgufValue::F32(0.25f)},
      {"f64", GgufValue::Float(GgufType::kF64, 1e-300)},
      {"str", GgufValue::String("héllo")},
      {"ints", GgufValue::IntArray(GgufType::kI32, {1, -2, 3})},
      {"floats", GgufValue::FloatArray(GgufType::kF32, {0.5, -1.5})},
      {"strings", GgufValue::StringArray({"a", "", "ccc"})},
      {"empty", GgufValue::StringArray({})},
  };
  std::vector<float> values(64);
  for (std::size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i) * 0.1f - 3.0f;
  const Tensor f32 = Tensor::FromValues<float>(Shape({2, 32}), values);
  // A transposed view checks that the writer stores the logical layout.
  const Tensor view = f32.Transpose(0, 1);
  Tensor q8 = Tensor::Empty(Shape({2, 32}), DType::kQ8_0);
  auto* blocks = reinterpret_cast<BlockQ8_0*>(q8.raw_data());
  for (int b = 0; b < 2; ++b) {
    blocks[b].d = Float16::FromFloat(0.5f + static_cast<float>(b));
    for (int i = 0; i < 32; ++i) blocks[b].qs[i] = static_cast<std::int8_t>(i * 7 - 100 + b);
  }
  std::vector<std::pair<std::string, Tensor>> tensors = {
      {"a.f32", f32},
      {"b.view", view},
      {"c.f16", f32.To(DType::kF16)},
      {"d.q8", q8},
  };
  const std::string path = TempPath("roundtrip.gguf");
  ASSERT_TRUE(WriteGguf(path, metadata, tensors).ok());

  Expected<GgufReader> reader = GgufReader::Open(path);
  ASSERT_TRUE(reader.has_value()) << reader.status().message();
  EXPECT_EQ(reader->metadata().size(), metadata.size());
  EXPECT_EQ(*reader->GetInt("u8"), 200);
  EXPECT_EQ(*reader->GetInt("i8"), -100);
  EXPECT_EQ(*reader->GetInt("u16"), 60000);
  EXPECT_EQ(*reader->GetInt("i16"), -30000);
  EXPECT_EQ(*reader->GetInt("u32"), 4000000000);
  EXPECT_EQ(*reader->GetInt("i32"), -2000000000);
  EXPECT_EQ(*reader->GetInt("u64"), std::int64_t{1} << 40);
  EXPECT_EQ(*reader->GetInt("i64"), -(std::int64_t{1} << 50));
  EXPECT_EQ(*reader->GetInt("bool"), 1);
  EXPECT_FLOAT_EQ(static_cast<float>(*reader->GetFloat("f32")), 0.25f);
  EXPECT_DOUBLE_EQ(*reader->GetFloat("f64"), 1e-300);
  EXPECT_EQ(*reader->GetString("str"), "héllo");
  EXPECT_EQ(*reader->GetInts("ints"), (std::vector<std::int64_t>{1, -2, 3}));
  EXPECT_EQ(*reader->GetFloats("floats"), (std::vector<double>{0.5, -1.5}));
  EXPECT_EQ(*reader->GetStrings("strings"), (std::vector<std::string>{"a", "", "ccc"}));
  EXPECT_TRUE(reader->GetStrings("empty")->empty());
  EXPECT_FALSE(reader->GetInts("strings").has_value());

  ASSERT_EQ(reader->tensors().size(), 4u);
  for (const GgufTensorInfo& info : reader->tensors()) {
    EXPECT_EQ(info.offset % reader->alignment(), 0u) << info.name;
  }
  for (const auto& [name, tensor] : tensors) {
    Expected<Tensor> read = reader->Get(name);
    ASSERT_TRUE(read.has_value()) << name;
    EXPECT_EQ(read->dtype(), tensor.dtype()) << name;
    EXPECT_EQ(read->shape(), tensor.shape()) << name;
    if (tensor.dtype() == DType::kQ8_0) {
      EXPECT_EQ(std::memcmp(read->raw_data(), tensor.raw_data(), 2 * sizeof(BlockQ8_0)), 0);
    } else {
      EXPECT_TRUE(AllClose(read->To(DType::kF32), tensor.To(DType::kF32), 0, 0)) << name;
    }
  }
  EXPECT_EQ(reader->Info("d.q8")->type, GgmlType::kQ8_0);
  EXPECT_EQ(reader->Bytes("d.q8")->size(), 2 * 34u);
}

TEST(GgufTest, RawTensorsAndCustomAlignment) {
  std::vector<std::byte> q4k(2 * 144);
  for (std::size_t i = 0; i < q4k.size(); ++i) q4k[i] = static_cast<std::byte>(i * 7);
  const std::vector<GgufTensorData> tensors = {
      GgufTensorData{"k", Shape({2, 256}), GgmlType::kQ4_K, q4k}};
  const std::string path = TempPath("raw.gguf");
  ASSERT_TRUE(WriteGguf(path, {}, tensors, 64).ok());
  Expected<GgufReader> reader = GgufReader::Open(path);
  ASSERT_TRUE(reader.has_value()) << reader.status().message();
  EXPECT_EQ(reader->alignment(), 64u);
  Expected<std::span<const std::byte>> bytes = reader->Bytes("k");
  ASSERT_TRUE(bytes.has_value());
  ASSERT_EQ(bytes->size(), q4k.size());
  EXPECT_EQ(std::memcmp(bytes->data(), q4k.data(), q4k.size()), 0);
  EXPECT_EQ(reader->Get("k").status().code(), StatusCode::kUnsupported);

  EXPECT_FALSE(WriteGguf(path, {}, tensors, 48).ok());
  const std::vector<GgufTensorData> partial_block = {
      GgufTensorData{"k", Shape({2, 128}), GgmlType::kQ4_K, q4k}};
  EXPECT_FALSE(WriteGguf(path, {}, partial_block).ok());
}

TEST(GgufTest, DropsOuterOnesFromShapesPaddedToFourDimensions) {
  const std::string path = TempPath("padded.gguf");
  const std::vector<std::pair<std::string, Tensor>> tensors = {
      {"matrix", Tensor::Zeros({1, 1, 3, 4})}, {"vector", Tensor::Zeros({1, 1, 1, 4})},
      {"scalar", Tensor::Zeros({1, 1, 1, 1})}, {"inner", Tensor::Zeros({2, 1, 1, 4})},
      {"row", Tensor::Zeros({1, 4})},
  };
  ASSERT_TRUE(WriteGguf(path, {}, tensors).ok());
  Expected<GgufReader> reader = GgufReader::Open(path);
  ASSERT_TRUE(reader.has_value()) << reader.status().message();
  EXPECT_EQ(reader->Info("matrix")->shape, Shape({3, 4}));
  EXPECT_EQ(reader->Info("vector")->shape, Shape({4}));
  EXPECT_EQ(reader->Info("scalar")->shape, Shape({1}));
  EXPECT_EQ(reader->Info("inner")->shape, Shape({2, 1, 1, 4}));
  EXPECT_EQ(reader->Info("row")->shape, Shape({1, 4}));
}

TEST(GgufTest, RejectsAnAlignmentThatMisalignsFloats) {
  std::string out = "GGUF";
  Put<std::uint32_t>(out, 3);
  Put<std::uint64_t>(out, 1);
  Put<std::uint64_t>(out, 1);
  PutString(out, "general.alignment");
  Put<std::uint32_t>(out, 4);
  Put<std::uint32_t>(out, 1);
  PutString(out, "t");
  Put<std::uint32_t>(out, 1);
  Put<std::uint64_t>(out, 1);
  Put<std::uint32_t>(out, 0);
  Put<std::uint64_t>(out, 1);
  out.resize(out.size() + 1, '\0');
  Put<float>(out, 1.0f);
  const std::string path = TempPath("misaligned.gguf");
  WriteBytes(path, out);
  EXPECT_EQ(GgufReader::Open(path).status().code(), StatusCode::kInvalidArgument);
}

TEST(GgufTest, EveryTruncationIsAnError) {
  const std::string full = HandBuiltFile();
  const std::string path = TempPath("truncated.gguf");
  for (std::size_t n = 0; n < full.size(); ++n) {
    WriteBytes(path, full.substr(0, n));
    EXPECT_FALSE(GgufReader::Open(path).has_value()) << "prefix of " << n << " bytes";
  }
}

TEST(GgufTest, RejectsMalformedFiles) {
  const std::string path = TempPath("bad.gguf");
  std::string bad_magic = HandBuiltFile();
  bad_magic[0] = 'X';
  WriteBytes(path, bad_magic);
  EXPECT_FALSE(GgufReader::Open(path).has_value());

  std::string bad_version = HandBuiltFile();
  bad_version[4] = 9;
  WriteBytes(path, bad_version);
  EXPECT_EQ(GgufReader::Open(path).status().code(), StatusCode::kUnsupported);

  WriteBytes(path, HandBuiltFile(4));
  EXPECT_FALSE(GgufReader::Open(path).has_value());

  WriteBytes(path, HandBuiltFile(0, 4));
  EXPECT_EQ(GgufReader::Open(path).status().code(), StatusCode::kUnsupported);

  // A huge string length must fail cleanly rather than allocate.
  std::string huge = HandBuiltFile();
  const std::uint64_t length = ~std::uint64_t{0};
  std::memcpy(huge.data() + 24, &length, sizeof(length));
  WriteBytes(path, huge);
  EXPECT_FALSE(GgufReader::Open(path).has_value());

  // A tensor count that the file cannot possibly hold.
  std::string many = HandBuiltFile();
  const std::uint64_t count = std::uint64_t{1} << 60;
  std::memcpy(many.data() + 8, &count, sizeof(count));
  WriteBytes(path, many);
  EXPECT_FALSE(GgufReader::Open(path).has_value());

  WriteBytes(path, HandBuiltFile());
  EXPECT_TRUE(GgufReader::Open(path).has_value());
}

}  // namespace
}  // namespace rml::io
