#ifndef RML_IO_GGUF_H_
#define RML_IO_GGUF_H_

// The GGUF model file format (llama.cpp's container, versions 2 and 3).
// https://rayaq.ca/ml-models/quantization
//
// Layout, all little-endian:
//   "GGUF", u32 version, u64 tensor count, u64 metadata count
//   metadata: string key, u32 value type, value (arrays hold an element type,
//             a u64 count and the elements; strings are a u64 length + bytes)
//   tensor table: string name, u32 n_dims, u64 dims[n_dims], u32 ggml type,
//                 u64 offset into the data section
//   padding to `general.alignment` (default 32), then the tensor data.
// GGUF lists dims innermost first (ne0 is the row length), so a PyTorch
// weight of shape [out, in] is stored as dims {in, out}; the reader reverses
// them into rml's row-major Shape.
//
// The reader maps the file: metadata is parsed eagerly (it is small) except
// that string arrays, a tokenizer's hundreds of thousands of strings, are only
// checked and left in the file until asked for. Tensor
// data is never touched until used. Every length, count and offset is bounds
// checked, so a truncated or hostile file returns an error instead of
// reading past the mapping.

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/io/mapped_file.h"
#include "rml/quant/ggml_type.h"

namespace rml::io {

enum class GgufType : std::uint32_t {
  kU8 = 0,
  kI8 = 1,
  kU16 = 2,
  kI16 = 3,
  kU32 = 4,
  kI32 = 5,
  kF32 = 6,
  kBool = 7,
  kString = 8,
  kArray = 9,
  kU64 = 10,
  kI64 = 11,
  kF64 = 12,
};

using quant::GgmlType;

// One metadata value. A scalar holds one element and an array any number;
// integers and bools live in `ints`, floats in `floats`, strings in `strings`.
struct GgufValue {
  GgufType type = GgufType::kU32;
  // The element type when `type` is kArray, otherwise equal to `type`.
  GgufType element_type = GgufType::kU32;
  std::vector<std::int64_t> ints;
  std::vector<double> floats;
  std::vector<std::string> strings;

  bool is_array() const { return type == GgufType::kArray; }

  static GgufValue Int(GgufType type, std::int64_t v);
  static GgufValue U32(std::uint32_t v) { return Int(GgufType::kU32, v); }
  static GgufValue Bool(bool v) { return Int(GgufType::kBool, v ? 1 : 0); }
  static GgufValue Float(GgufType type, double v);
  static GgufValue F32(float v) { return Float(GgufType::kF32, v); }
  static GgufValue String(std::string v);
  static GgufValue IntArray(GgufType element_type, std::vector<std::int64_t> v);
  static GgufValue FloatArray(GgufType element_type, std::vector<double> v);
  static GgufValue StringArray(std::vector<std::string> v);
};

using GgufMetadata = std::vector<std::pair<std::string, GgufValue>>;

struct GgufTensorInfo {
  std::string name;
  Shape shape;  // Row-major: dims reversed from the file.
  GgmlType type;
  std::uint64_t offset;  // Into the data section.
  std::uint64_t bytes;
};

// A tensor to write: `bytes` holds the data in `type`'s layout.
struct GgufTensorData {
  std::string name;
  Shape shape;
  GgmlType type;
  std::span<const std::byte> bytes;
};

Status WriteGguf(const std::string& path, const GgufMetadata& metadata,
                 const std::vector<GgufTensorData>& tensors, std::uint32_t alignment = 32);
// Tensors of dtype f32, f16, bf16, i8, i32, Q8_0 or Q4_0, in any layout.
Status WriteGguf(const std::string& path, const GgufMetadata& metadata,
                 const std::vector<std::pair<std::string, Tensor>>& tensors);

class GgufReader {
 public:
  static Expected<GgufReader> Open(const std::string& path);

  std::uint32_t version() const { return version_; }
  std::uint32_t alignment() const { return alignment_; }
  // String arrays have an empty `strings` here; use GetStrings.
  const std::map<std::string, GgufValue>& metadata() const { return metadata_; }
  bool Contains(const std::string& key) const { return metadata_.contains(key); }

  // Typed metadata lookups: NotFound for a missing key, InvalidArgument for
  // the wrong type. GetInt accepts any integer or bool, GetFloat any float.
  Expected<std::int64_t> GetInt(const std::string& key) const;
  Expected<double> GetFloat(const std::string& key) const;
  Expected<std::string> GetString(const std::string& key) const;
  Expected<std::vector<std::int64_t>> GetInts(const std::string& key) const;
  Expected<std::vector<double>> GetFloats(const std::string& key) const;
  Expected<std::vector<std::string>> GetStrings(const std::string& key) const;
  // The same as views into the mapping, valid while the reader exists.
  Expected<std::vector<std::string_view>> GetStringViews(const std::string& key) const;

  // Tensor table in file order.
  const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }
  Expected<GgufTensorInfo> Info(const std::string& name) const;
  // The raw mapped bytes of a tensor, for any known type.
  Expected<std::span<const std::byte>> Bytes(const std::string& name) const;
  // A read-only view for types rml has a DType for (f32, f16, bf16, i8, i32,
  // Q8_0, Q4_0); Unsupported for the rest.
  Expected<Tensor> Get(const std::string& name) const;

 private:
  Expected<const GgufValue*> Find(const std::string& key) const;

  std::shared_ptr<const MappedFile> file_;
  std::uint32_t version_ = 0;
  std::uint32_t alignment_ = 32;
  std::uint64_t data_start_ = 0;
  std::map<std::string, GgufValue> metadata_;
  // Where each string array's first string starts, and how many there are.
  struct StringArray {
    std::size_t position;
    std::size_t count;
  };
  std::map<std::string, StringArray> string_arrays_;
  std::vector<GgufTensorInfo> tensors_;
  std::map<std::string, std::size_t> index_;
};

}  // namespace rml::io

#endif  // RML_IO_GGUF_H_
