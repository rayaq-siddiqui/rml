#include "rml/io/safetensors.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/io/mapped_file.h"

namespace rml::io {
namespace {

using Json = nlohmann::json;

// Bounds a hostile header length before parsing it.
constexpr std::uint64_t kMaxHeaderBytes = 100 << 20;

std::optional<DType> ParseDType(std::string_view name) {
  if (name == "F32") return DType::kF32;
  if (name == "F16") return DType::kF16;
  if (name == "BF16") return DType::kBF16;
  if (name == "I32") return DType::kI32;
  if (name == "I8") return DType::kI8;
  return std::nullopt;
}

std::optional<std::string_view> DTypeTag(DType dtype) {
  switch (dtype) {
    case DType::kF32:
      return "F32";
    case DType::kF16:
      return "F16";
    case DType::kBF16:
      return "BF16";
    case DType::kI32:
      return "I32";
    case DType::kI8:
      return "I8";
    default:
      return std::nullopt;
  }
}

std::uint64_t ReadLe64(const std::byte* p) {
  std::uint64_t v = 0;
  for (int i = 7; i >= 0; --i) v = (v << 8) | static_cast<std::uint8_t>(p[i]);
  return v;
}

void AppendLe64(std::string& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
}

}  // namespace

Status WriteSafetensors(const std::string& path, const NamedTensors& tensors,
                        const Metadata& metadata) {
  Json header = Json::object();
  if (!metadata.empty()) header["__metadata__"] = metadata;
  std::vector<Tensor> contiguous;
  std::uint64_t offset = 0;
  for (const auto& [name, tensor] : tensors) {
    if (name == "__metadata__" || header.contains(name)) {
      return InvalidArgumentError("duplicate or reserved tensor name: " + name);
    }
    const std::optional<std::string_view> tag = DTypeTag(tensor.dtype());
    if (!tag) {
      return UnsupportedError("safetensors cannot store dtype " +
                              std::string(DTypeName(tensor.dtype())) + " (" + name + ")");
    }
    std::vector<std::int64_t> dims;
    for (int i = 0; i < tensor.rank(); ++i) dims.push_back(tensor.dim(i));
    const std::uint64_t bytes =
        DTypeStorageBytes(tensor.dtype(), static_cast<std::size_t>(tensor.numel()));
    header[name] = {{"dtype", *tag}, {"shape", dims}, {"data_offsets", {offset, offset + bytes}}};
    offset += bytes;
    contiguous.push_back(tensor.Contiguous());
  }
  std::string text = header.dump();
  // Pad with spaces so the data starts 8-byte aligned, as the reference
  // implementation does.
  text.append((8 - text.size() % 8) % 8, ' ');

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) return IoError("cannot create " + path);
  std::string prefix;
  AppendLe64(prefix, text.size());
  out.write(prefix.data(), static_cast<std::streamsize>(prefix.size()));
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  for (const Tensor& t : contiguous) {
    out.write(reinterpret_cast<const char*>(t.raw_data()),
              static_cast<std::streamsize>(
                  DTypeStorageBytes(t.dtype(), static_cast<std::size_t>(t.numel()))));
  }
  out.close();
  if (!out) return IoError("failed writing " + path);
  return OkStatus();
}

Expected<SafetensorsReader> SafetensorsReader::Open(const std::string& path) {
  Expected<std::shared_ptr<const MappedFile>> file = MappedFile::Open(path);
  if (!file) return file.status();
  SafetensorsReader reader;
  reader.file_ = *std::move(file);
  const std::span<const std::byte> bytes = reader.file_->bytes();
  if (bytes.size() < 8) return InvalidArgumentError(path + ": too short for safetensors");
  const std::uint64_t header_len = ReadLe64(bytes.data());
  if (header_len > kMaxHeaderBytes || header_len > bytes.size() - 8) {
    return InvalidArgumentError(path + ": bad safetensors header length");
  }
  reader.data_start_ = 8 + header_len;
  const std::uint64_t data_size = bytes.size() - reader.data_start_;

  const Json header = Json::parse(reinterpret_cast<const char*>(bytes.data() + 8),
                                  reinterpret_cast<const char*>(bytes.data() + 8 + header_len),
                                  /*cb=*/nullptr, /*allow_exceptions=*/false);
  if (header.is_discarded() || !header.is_object()) {
    return InvalidArgumentError(path + ": safetensors header is not a JSON object");
  }
  struct Ordered {
    std::uint64_t begin;
    std::string name;
  };
  std::vector<Ordered> order;
  for (const auto& [name, value] : header.items()) {
    if (name == "__metadata__") {
      if (!value.is_object()) return InvalidArgumentError(path + ": bad __metadata__");
      for (const auto& [key, v] : value.items()) {
        if (!v.is_string()) return InvalidArgumentError(path + ": metadata values must be strings");
        reader.metadata_[key] = v.get<std::string>();
      }
      continue;
    }
    const auto bad = [&](const std::string& why) {
      return InvalidArgumentError(path + ": tensor " + name + ": " + why);
    };
    if (!value.is_object() || !value.contains("dtype") || !value["dtype"].is_string() ||
        !value.contains("shape") || !value["shape"].is_array() || !value.contains("data_offsets") ||
        !value["data_offsets"].is_array() || value["data_offsets"].size() != 2) {
      return bad("malformed entry");
    }
    const std::optional<DType> dtype = ParseDType(value["dtype"].get<std::string>());
    if (!dtype) return bad("unsupported dtype " + value["dtype"].get<std::string>());
    std::vector<std::int64_t> dims;
    std::uint64_t numel = 1;
    std::uint64_t extent = 1;  // numel, but counting a zero dimension as one.
    if (value["shape"].size() > static_cast<std::size_t>(Shape::kMaxRank)) {
      return bad("too many dimensions");
    }
    for (const Json& d : value["shape"]) {
      if (!d.is_number_unsigned()) return bad("bad shape");
      const std::uint64_t dim = d.get<std::uint64_t>();
      const std::uint64_t step = std::max<std::uint64_t>(dim, 1);
      if (extent > (std::uint64_t{1} << 40) / step) return bad("shape too large");
      extent *= step;
      numel *= dim;
      dims.push_back(static_cast<std::int64_t>(dim));
    }
    const Json& offsets = value["data_offsets"];
    if (!offsets[0].is_number_unsigned() || !offsets[1].is_number_unsigned()) {
      return bad("bad data_offsets");
    }
    const std::uint64_t begin = offsets[0].get<std::uint64_t>();
    const std::uint64_t end = offsets[1].get<std::uint64_t>();
    if (begin > end || end > data_size) return bad("data_offsets outside the file");
    if (end - begin != DTypeStorageBytes(*dtype, static_cast<std::size_t>(numel))) {
      return bad("byte size does not match dtype and shape");
    }
    reader.entries_[name] = Entry{*dtype, Shape(std::span<const std::int64_t>(dims)), begin, end};
    order.push_back({begin, name});
  }
  std::stable_sort(order.begin(), order.end(),
                   [](const Ordered& a, const Ordered& b) { return a.begin < b.begin; });
  for (Ordered& o : order) reader.names_.push_back(std::move(o.name));
  return reader;
}

Expected<Tensor> SafetensorsReader::Get(const std::string& name) const {
  const auto it = entries_.find(name);
  if (it == entries_.end()) return NotFoundError("no tensor named " + name);
  const Entry& e = it->second;
  // The mapping is read-only; Tensor's API is not const-correct about its
  // storage, so callers must treat these tensors as immutable.
  auto* data = const_cast<std::byte*>(file_->data() + data_start_ + e.begin);
  if (reinterpret_cast<std::uintptr_t>(data) % DTypeStorageBytes(e.dtype, 1) != 0) {
    // Misaligned for the element type (possible in files from other writers):
    // fall back to a copy rather than make unaligned loads.
    Tensor copy = Tensor::Empty(e.shape, e.dtype);
    std::memcpy(copy.raw_data(), data, e.end - e.begin);
    return copy;
  }
  return Tensor::FromBuffer(data, e.shape, e.dtype, file_);
}

Expected<NamedTensors> SafetensorsReader::GetAll() const {
  NamedTensors out;
  for (const std::string& name : names_) {
    Expected<Tensor> t = Get(name);
    if (!t) return t.status();
    out.emplace_back(name, *std::move(t));
  }
  return out;
}

}  // namespace rml::io
