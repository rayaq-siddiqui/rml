#include "rml/quant/ggml_type.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace rml::quant {
namespace {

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

}  // namespace rml::quant
