#include "rml/io/gguf.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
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

namespace rml::io {
namespace {

static_assert(std::endian::native == std::endian::little, "GGUF is read in place as little-endian");

constexpr std::uint32_t kMagic = 0x46554747;  // "GGUF" read as a little-endian u32.
constexpr std::uint32_t kMaxDims = 4;

struct TypeLayout {
  std::string_view name;
  std::size_t block_elems;
  std::size_t block_bytes;
};

std::optional<TypeLayout> Layout(std::uint32_t type) {
  switch (static_cast<GgmlType>(type)) {
    case GgmlType::kF32:
      return TypeLayout{"F32", 1, 4};
    case GgmlType::kF16:
      return TypeLayout{"F16", 1, 2};
    case GgmlType::kQ4_0:
      return TypeLayout{"Q4_0", 32, 18};
    case GgmlType::kQ4_1:
      return TypeLayout{"Q4_1", 32, 20};
    case GgmlType::kQ5_0:
      return TypeLayout{"Q5_0", 32, 22};
    case GgmlType::kQ5_1:
      return TypeLayout{"Q5_1", 32, 24};
    case GgmlType::kQ8_0:
      return TypeLayout{"Q8_0", 32, 34};
    case GgmlType::kQ8_1:
      return TypeLayout{"Q8_1", 32, 36};
    case GgmlType::kQ2_K:
      return TypeLayout{"Q2_K", 256, 84};
    case GgmlType::kQ3_K:
      return TypeLayout{"Q3_K", 256, 110};
    case GgmlType::kQ4_K:
      return TypeLayout{"Q4_K", 256, 144};
    case GgmlType::kQ5_K:
      return TypeLayout{"Q5_K", 256, 176};
    case GgmlType::kQ6_K:
      return TypeLayout{"Q6_K", 256, 210};
    case GgmlType::kQ8_K:
      return TypeLayout{"Q8_K", 256, 292};
    case GgmlType::kI8:
      return TypeLayout{"I8", 1, 1};
    case GgmlType::kI16:
      return TypeLayout{"I16", 1, 2};
    case GgmlType::kI32:
      return TypeLayout{"I32", 1, 4};
    case GgmlType::kI64:
      return TypeLayout{"I64", 1, 8};
    case GgmlType::kF64:
      return TypeLayout{"F64", 1, 8};
    case GgmlType::kBF16:
      return TypeLayout{"BF16", 1, 2};
  }
  return std::nullopt;
}

std::optional<DType> DTypeOfGgml(GgmlType type) {
  switch (type) {
    case GgmlType::kF32:
      return DType::kF32;
    case GgmlType::kF16:
      return DType::kF16;
    case GgmlType::kBF16:
      return DType::kBF16;
    case GgmlType::kI8:
      return DType::kI8;
    case GgmlType::kI32:
      return DType::kI32;
    case GgmlType::kQ8_0:
      return DType::kQ8_0;
    case GgmlType::kQ4_0:
      return DType::kQ4_0;
    default:
      return std::nullopt;
  }
}

GgmlType GgmlTypeOfDType(DType dtype) {
  switch (dtype) {
    case DType::kF32:
      return GgmlType::kF32;
    case DType::kF16:
      return GgmlType::kF16;
    case DType::kBF16:
      return GgmlType::kBF16;
    case DType::kI8:
      return GgmlType::kI8;
    case DType::kI32:
      return GgmlType::kI32;
    case DType::kQ8_0:
      return GgmlType::kQ8_0;
    case DType::kQ4_0:
      return GgmlType::kQ4_0;
  }
  return GgmlType::kF32;
}

// Bytes of one scalar of `type`, or 0 for strings and arrays.
std::size_t ScalarBytes(GgufType type) {
  switch (type) {
    case GgufType::kU8:
    case GgufType::kI8:
    case GgufType::kBool:
      return 1;
    case GgufType::kU16:
    case GgufType::kI16:
      return 2;
    case GgufType::kU32:
    case GgufType::kI32:
    case GgufType::kF32:
      return 4;
    case GgufType::kU64:
    case GgufType::kI64:
    case GgufType::kF64:
      return 8;
    case GgufType::kString:
    case GgufType::kArray:
      return 0;
  }
  return 0;
}

bool IsFloat(GgufType type) { return type == GgufType::kF32 || type == GgufType::kF64; }
bool IsKnownValueType(std::uint32_t type) { return type <= 12; }

// Reads little-endian fields from the mapping, refusing to run past its end.
class Cursor {
 public:
  explicit Cursor(std::span<const std::byte> bytes) : bytes_(bytes) {}

  std::size_t position() const { return position_; }
  std::size_t remaining() const { return bytes_.size() - position_; }

  template <class T>
  bool Read(T& out) {
    if (remaining() < sizeof(T)) return false;
    std::memcpy(&out, bytes_.data() + position_, sizeof(T));
    position_ += sizeof(T);
    return true;
  }

  bool ReadString(std::string& out) {
    std::uint64_t length = 0;
    if (!Read(length) || length > remaining()) return false;
    out.assign(reinterpret_cast<const char*>(bytes_.data() + position_), length);
    position_ += length;
    return true;
  }

 private:
  std::span<const std::byte> bytes_;
  std::size_t position_ = 0;
};

Status Truncated(std::string_view what) {
  return InvalidArgumentError("GGUF file is truncated in " + std::string(what));
}

// Appends one element of `type` to `value`.
bool ReadElement(Cursor& cursor, GgufType type, GgufValue& value) {
  switch (type) {
#define RML_GGUF_INT_CASE(tag, ctype)                   \
  case GgufType::tag: {                                 \
    ctype v{};                                          \
    if (!cursor.Read(v)) return false;                  \
    value.ints.push_back(static_cast<std::int64_t>(v)); \
    return true;                                        \
  }
    RML_GGUF_INT_CASE(kU8, std::uint8_t)
    RML_GGUF_INT_CASE(kI8, std::int8_t)
    RML_GGUF_INT_CASE(kU16, std::uint16_t)
    RML_GGUF_INT_CASE(kI16, std::int16_t)
    RML_GGUF_INT_CASE(kU32, std::uint32_t)
    RML_GGUF_INT_CASE(kI32, std::int32_t)
    RML_GGUF_INT_CASE(kU64, std::uint64_t)
    RML_GGUF_INT_CASE(kI64, std::int64_t)
#undef RML_GGUF_INT_CASE
    case GgufType::kBool: {
      std::uint8_t v = 0;
      if (!cursor.Read(v)) return false;
      value.ints.push_back(v != 0 ? 1 : 0);
      return true;
    }
    case GgufType::kF32: {
      float v = 0;
      if (!cursor.Read(v)) return false;
      value.floats.push_back(v);
      return true;
    }
    case GgufType::kF64: {
      double v = 0;
      if (!cursor.Read(v)) return false;
      value.floats.push_back(v);
      return true;
    }
    case GgufType::kString: {
      std::string v;
      if (!cursor.ReadString(v)) return false;
      value.strings.push_back(std::move(v));
      return true;
    }
    case GgufType::kArray:
      return false;
  }
  return false;
}

Status ReadValue(Cursor& cursor, const std::string& key, GgufValue& value) {
  std::uint32_t type = 0;
  if (!cursor.Read(type)) return Truncated(key);
  if (!IsKnownValueType(type)) {
    return InvalidArgumentError("unknown GGUF value type " + std::to_string(type) + " for " + key);
  }
  value.type = static_cast<GgufType>(type);
  value.element_type = value.type;
  std::uint64_t count = 1;
  if (value.is_array()) {
    std::uint32_t element = 0;
    if (!cursor.Read(element) || !cursor.Read(count)) return Truncated(key);
    if (!IsKnownValueType(element) || static_cast<GgufType>(element) == GgufType::kArray) {
      return UnsupportedError("unsupported GGUF array element type for " + key);
    }
    value.element_type = static_cast<GgufType>(element);
    // Every element takes at least one byte (a string at least eight), so a
    // count beyond that is a corrupt file, caught before reserving memory.
    const std::size_t min_bytes =
        value.element_type == GgufType::kString ? 8 : ScalarBytes(value.element_type);
    if (count > cursor.remaining() / min_bytes) return Truncated(key);
  }
  for (std::uint64_t i = 0; i < count; ++i) {
    if (!ReadElement(cursor, value.element_type, value)) return Truncated(key);
  }
  return OkStatus();
}

void AppendBytes(std::string& out, const void* data, std::size_t n) {
  out.append(static_cast<const char*>(data), n);
}

template <class T>
void Append(std::string& out, T v) {
  AppendBytes(out, &v, sizeof(T));
}

void AppendString(std::string& out, std::string_view s) {
  Append<std::uint64_t>(out, s.size());
  out.append(s);
}

Status AppendElement(std::string& out, GgufType type, const GgufValue& value, std::size_t i) {
  switch (type) {
    case GgufType::kU8:
      Append(out, static_cast<std::uint8_t>(value.ints.at(i)));
      break;
    case GgufType::kI8:
      Append(out, static_cast<std::int8_t>(value.ints.at(i)));
      break;
    case GgufType::kU16:
      Append(out, static_cast<std::uint16_t>(value.ints.at(i)));
      break;
    case GgufType::kI16:
      Append(out, static_cast<std::int16_t>(value.ints.at(i)));
      break;
    case GgufType::kU32:
      Append(out, static_cast<std::uint32_t>(value.ints.at(i)));
      break;
    case GgufType::kI32:
      Append(out, static_cast<std::int32_t>(value.ints.at(i)));
      break;
    case GgufType::kU64:
      Append(out, static_cast<std::uint64_t>(value.ints.at(i)));
      break;
    case GgufType::kI64:
      Append(out, value.ints.at(i));
      break;
    case GgufType::kBool:
      Append(out, static_cast<std::uint8_t>(value.ints.at(i) != 0 ? 1 : 0));
      break;
    case GgufType::kF32:
      Append(out, static_cast<float>(value.floats.at(i)));
      break;
    case GgufType::kF64:
      Append(out, value.floats.at(i));
      break;
    case GgufType::kString:
      AppendString(out, value.strings.at(i));
      break;
    case GgufType::kArray:
      return UnsupportedError("nested GGUF arrays are not supported");
  }
  return OkStatus();
}

std::size_t ElementCount(const GgufValue& value) {
  if (value.element_type == GgufType::kString) return value.strings.size();
  if (IsFloat(value.element_type)) return value.floats.size();
  return value.ints.size();
}

std::uint64_t AlignUp(std::uint64_t n, std::uint64_t alignment) {
  return (n + alignment - 1) / alignment * alignment;
}

}  // namespace

bool GgmlTypeIsKnown(std::uint32_t type) { return Layout(type).has_value(); }

std::string_view GgmlTypeName(GgmlType type) {
  const auto layout = Layout(static_cast<std::uint32_t>(type));
  return layout ? layout->name : "unknown";
}

std::size_t GgmlBlockElems(GgmlType type) {
  const auto layout = Layout(static_cast<std::uint32_t>(type));
  return layout ? layout->block_elems : 0;
}

std::size_t GgmlBlockBytes(GgmlType type) {
  const auto layout = Layout(static_cast<std::uint32_t>(type));
  return layout ? layout->block_bytes : 0;
}

GgufValue GgufValue::Int(GgufType type, std::int64_t v) {
  GgufValue value;
  value.type = value.element_type = type;
  value.ints = {v};
  return value;
}

GgufValue GgufValue::Float(GgufType type, double v) {
  GgufValue value;
  value.type = value.element_type = type;
  value.floats = {v};
  return value;
}

GgufValue GgufValue::String(std::string v) {
  GgufValue value;
  value.type = value.element_type = GgufType::kString;
  value.strings = {std::move(v)};
  return value;
}

GgufValue GgufValue::IntArray(GgufType element_type, std::vector<std::int64_t> v) {
  GgufValue value;
  value.type = GgufType::kArray;
  value.element_type = element_type;
  value.ints = std::move(v);
  return value;
}

GgufValue GgufValue::FloatArray(GgufType element_type, std::vector<double> v) {
  GgufValue value;
  value.type = GgufType::kArray;
  value.element_type = element_type;
  value.floats = std::move(v);
  return value;
}

GgufValue GgufValue::StringArray(std::vector<std::string> v) {
  GgufValue value;
  value.type = GgufType::kArray;
  value.element_type = GgufType::kString;
  value.strings = std::move(v);
  return value;
}

Status WriteGguf(const std::string& path, const GgufMetadata& metadata,
                 const std::vector<GgufTensorData>& tensors, std::uint32_t alignment) {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
    return InvalidArgumentError("GGUF alignment must be a power of two");
  }
  std::string header;
  Append(header, kMagic);
  Append<std::uint32_t>(header, 3);
  Append<std::uint64_t>(header, tensors.size());
  const bool custom_alignment = alignment != 32;
  Append<std::uint64_t>(header, metadata.size() + (custom_alignment ? 1 : 0));
  if (custom_alignment) {
    AppendString(header, "general.alignment");
    Append(header, GgufType::kU32);
    Append(header, alignment);
  }
  for (const auto& [key, value] : metadata) {
    if (key == "general.alignment") {
      return InvalidArgumentError("pass general.alignment as the alignment argument");
    }
    AppendString(header, key);
    Append(header, value.type);
    if (value.is_array()) {
      Append(header, value.element_type);
      Append<std::uint64_t>(header, ElementCount(value));
    }
    const std::size_t count = value.is_array() ? ElementCount(value) : 1;
    for (std::size_t i = 0; i < count; ++i) {
      RML_RETURN_IF_ERROR(AppendElement(header, value.element_type, value, i));
    }
  }
  std::uint64_t offset = 0;
  std::vector<std::uint64_t> offsets;
  for (const GgufTensorData& tensor : tensors) {
    const std::size_t block = GgmlBlockElems(tensor.type);
    if (block == 0 || tensor.shape.rank() == 0 ||
        static_cast<std::uint32_t>(tensor.shape.rank()) > kMaxDims ||
        tensor.shape.dims().back() % static_cast<std::int64_t>(block) != 0) {
      return InvalidArgumentError("cannot write GGUF tensor " + tensor.name);
    }
    const auto expected = static_cast<std::uint64_t>(tensor.shape.NumElements()) / block *
                          GgmlBlockBytes(tensor.type);
    if (tensor.bytes.size() != expected) {
      return InvalidArgumentError("byte size does not match the shape of " + tensor.name);
    }
    AppendString(header, tensor.name);
    Append<std::uint32_t>(header, static_cast<std::uint32_t>(tensor.shape.rank()));
    for (int i = tensor.shape.rank() - 1; i >= 0; --i) {
      Append<std::uint64_t>(header, static_cast<std::uint64_t>(tensor.shape[i]));
    }
    Append(header, tensor.type);
    Append(header, offset);
    offsets.push_back(offset);
    offset = AlignUp(offset + tensor.bytes.size(), alignment);
  }
  header.resize(AlignUp(header.size(), alignment), '\0');

  std::ofstream out(path, std::ios::binary);
  if (!out) return IoError("cannot open " + path + " for writing");
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  std::uint64_t written = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const std::string padding(offsets[i] - written, '\0');
    out.write(padding.data(), static_cast<std::streamsize>(padding.size()));
    out.write(reinterpret_cast<const char*>(tensors[i].bytes.data()),
              static_cast<std::streamsize>(tensors[i].bytes.size()));
    written = offsets[i] + tensors[i].bytes.size();
  }
  if (!out) return IoError("failed writing " + path);
  return OkStatus();
}

Status WriteGguf(const std::string& path, const GgufMetadata& metadata,
                 const std::vector<std::pair<std::string, Tensor>>& tensors) {
  std::vector<Tensor> contiguous;
  contiguous.reserve(tensors.size());
  std::vector<GgufTensorData> data;
  for (const auto& [name, tensor] : tensors) {
    contiguous.push_back(tensor.Contiguous());
    const Tensor& t = contiguous.back();
    const std::size_t bytes = DTypeStorageBytes(t.dtype(), static_cast<std::size_t>(t.numel()));
    data.push_back(GgufTensorData{name, t.shape(), GgmlTypeOfDType(t.dtype()),
                                  std::span<const std::byte>(t.raw_data(), bytes)});
  }
  return WriteGguf(path, metadata, data);
}

Expected<GgufReader> GgufReader::Open(const std::string& path) {
  RML_ASSIGN_OR_RETURN(std::shared_ptr<const MappedFile> file, MappedFile::Open(path));
  GgufReader reader;
  reader.file_ = file;
  Cursor cursor(file->bytes());
  std::uint32_t magic = 0;
  std::uint64_t tensor_count = 0;
  std::uint64_t metadata_count = 0;
  if (!cursor.Read(magic) || magic != kMagic) return InvalidArgumentError(path + " is not GGUF");
  if (!cursor.Read(reader.version_) || !cursor.Read(tensor_count) || !cursor.Read(metadata_count)) {
    return Truncated("the header");
  }
  if (reader.version_ != 2 && reader.version_ != 3) {
    return UnsupportedError("unsupported GGUF version " + std::to_string(reader.version_));
  }

  // A key takes at least 12 bytes and a tensor entry at least 24, which
  // bounds the counts before anything is allocated for them.
  if (metadata_count > cursor.remaining() / 12) return Truncated("the metadata");
  for (std::uint64_t i = 0; i < metadata_count; ++i) {
    std::string key;
    if (!cursor.ReadString(key)) return Truncated("a metadata key");
    GgufValue value;
    RML_RETURN_IF_ERROR(ReadValue(cursor, key, value));
    if (!reader.metadata_.emplace(key, std::move(value)).second) {
      return InvalidArgumentError("duplicate GGUF key " + key);
    }
  }
  if (reader.Contains("general.alignment")) {
    RML_ASSIGN_OR_RETURN(std::int64_t alignment, reader.GetInt("general.alignment"));
    if (alignment <= 0 || alignment > (1 << 20) || (alignment & (alignment - 1)) != 0) {
      return InvalidArgumentError("general.alignment must be a power of two");
    }
    reader.alignment_ = static_cast<std::uint32_t>(alignment);
  }

  if (tensor_count > cursor.remaining() / 24) return Truncated("the tensor table");
  for (std::uint64_t i = 0; i < tensor_count; ++i) {
    GgufTensorInfo info;
    std::uint32_t rank = 0;
    if (!cursor.ReadString(info.name) || !cursor.Read(rank)) return Truncated("the tensor table");
    if (rank == 0 || rank > kMaxDims) {
      return InvalidArgumentError("tensor " + info.name + " has rank " + std::to_string(rank));
    }
    std::vector<std::int64_t> dims(rank);
    std::uint64_t numel = 1;
    for (std::uint32_t d = 0; d < rank; ++d) {
      std::uint64_t dim = 0;
      if (!cursor.Read(dim)) return Truncated("the tensor table");
      if (dim == 0 || dim > (std::uint64_t{1} << 40) || numel > (std::uint64_t{1} << 48) / dim) {
        return InvalidArgumentError("tensor " + info.name + " has an invalid shape");
      }
      numel *= dim;
      dims[rank - 1 - d] = static_cast<std::int64_t>(dim);
    }
    std::uint32_t type = 0;
    if (!cursor.Read(type) || !cursor.Read(info.offset)) return Truncated("the tensor table");
    if (!GgmlTypeIsKnown(type)) {
      return UnsupportedError("tensor " + info.name + " has unknown ggml type " +
                              std::to_string(type));
    }
    info.type = static_cast<GgmlType>(type);
    const std::size_t block = GgmlBlockElems(info.type);
    if (static_cast<std::uint64_t>(dims.back()) % block != 0) {
      return InvalidArgumentError("tensor " + info.name + " rows are not whole blocks");
    }
    if (info.offset % reader.alignment_ != 0) {
      return InvalidArgumentError("tensor " + info.name + " is misaligned");
    }
    info.shape = Shape(dims);
    info.bytes = numel / block * GgmlBlockBytes(info.type);
    if (!reader.index_.emplace(info.name, reader.tensors_.size()).second) {
      return InvalidArgumentError("duplicate GGUF tensor " + info.name);
    }
    reader.tensors_.push_back(std::move(info));
  }

  reader.data_start_ = AlignUp(cursor.position(), reader.alignment_);
  const std::uint64_t data_bytes =
      file->size() >= reader.data_start_ ? file->size() - reader.data_start_ : 0;
  for (const GgufTensorInfo& info : reader.tensors_) {
    if (info.offset > data_bytes || info.bytes > data_bytes - info.offset) {
      return InvalidArgumentError("tensor " + info.name + " runs past the end of the file");
    }
  }
  return reader;
}

Expected<const GgufValue*> GgufReader::Find(const std::string& key) const {
  const auto it = metadata_.find(key);
  if (it == metadata_.end()) return NotFoundError("no GGUF key " + key);
  return &it->second;
}

Expected<std::int64_t> GgufReader::GetInt(const std::string& key) const {
  RML_ASSIGN_OR_RETURN(const GgufValue* value, Find(key));
  if (value->is_array() || value->ints.size() != 1) {
    return InvalidArgumentError(key + " is not an integer");
  }
  return value->ints[0];
}

Expected<double> GgufReader::GetFloat(const std::string& key) const {
  RML_ASSIGN_OR_RETURN(const GgufValue* value, Find(key));
  if (value->is_array() || value->floats.size() != 1) {
    return InvalidArgumentError(key + " is not a float");
  }
  return value->floats[0];
}

Expected<std::string> GgufReader::GetString(const std::string& key) const {
  RML_ASSIGN_OR_RETURN(const GgufValue* value, Find(key));
  if (value->is_array() || value->type != GgufType::kString) {
    return InvalidArgumentError(key + " is not a string");
  }
  return value->strings[0];
}

Expected<std::vector<std::int64_t>> GgufReader::GetInts(const std::string& key) const {
  RML_ASSIGN_OR_RETURN(const GgufValue* value, Find(key));
  if (!value->is_array() || value->element_type == GgufType::kString ||
      IsFloat(value->element_type)) {
    return InvalidArgumentError(key + " is not an integer array");
  }
  return value->ints;
}

Expected<std::vector<double>> GgufReader::GetFloats(const std::string& key) const {
  RML_ASSIGN_OR_RETURN(const GgufValue* value, Find(key));
  if (!value->is_array() || !IsFloat(value->element_type)) {
    return InvalidArgumentError(key + " is not a float array");
  }
  return value->floats;
}

Expected<std::vector<std::string>> GgufReader::GetStrings(const std::string& key) const {
  RML_ASSIGN_OR_RETURN(const GgufValue* value, Find(key));
  if (!value->is_array() || value->element_type != GgufType::kString) {
    return InvalidArgumentError(key + " is not a string array");
  }
  return value->strings;
}

Expected<GgufTensorInfo> GgufReader::Info(const std::string& name) const {
  const auto it = index_.find(name);
  if (it == index_.end()) return NotFoundError("no GGUF tensor " + name);
  return tensors_[it->second];
}

Expected<std::span<const std::byte>> GgufReader::Bytes(const std::string& name) const {
  const auto it = index_.find(name);
  if (it == index_.end()) return NotFoundError("no GGUF tensor " + name);
  const GgufTensorInfo& info = tensors_[it->second];
  return file_->bytes().subspan(data_start_ + info.offset, info.bytes);
}

Expected<Tensor> GgufReader::Get(const std::string& name) const {
  RML_ASSIGN_OR_RETURN(GgufTensorInfo info, Info(name));
  const std::optional<DType> dtype = DTypeOfGgml(info.type);
  if (!dtype) {
    return UnsupportedError("no rml dtype for ggml type " + std::string(GgmlTypeName(info.type)));
  }
  RML_ASSIGN_OR_RETURN(std::span<const std::byte> bytes, Bytes(name));
  // The mapping is read-only; Tensor's data pointer is not, so callers must
  // not write through it (as with SafetensorsReader).
  return Tensor::FromBuffer(const_cast<std::byte*>(bytes.data()), info.shape, *dtype, file_);
}

}  // namespace rml::io
