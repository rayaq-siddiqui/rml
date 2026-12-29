#include "rml/fuzz/mutate.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string>
#include <string_view>

#include "nlohmann/json.hpp"

namespace rml::fuzz {
namespace {

using Json = nlohmann::json;

// Values at which sizes, counts and offsets tend to go wrong.
constexpr std::uint64_t kBoundaries[] = {
    0,
    1,
    2,
    7,
    9,
    0x7f,
    0xff,
    0xffff,
    0x7fffffff,
    0x80000000,
    0xffffffff,
    std::uint64_t{1} << 32,
    std::uint64_t{1} << 40,
    std::uint64_t{1} << 61,
    (std::uint64_t{1} << 62) + 1,
    ~std::uint64_t{0} >> 1,
    std::uint64_t{1} << 63,
    ~std::uint64_t{0},
};

std::uint64_t Boundary(Rng& rng) { return kBoundaries[rng.Below(std::size(kBoundaries))]; }

void EditBytes(std::string& bytes, std::size_t header, Rng& rng) {
  if (bytes.empty()) {
    bytes = "x";
    return;
  }
  const std::size_t range =
      rng.Below(2) == 0 ? std::clamp<std::size_t>(header, 1, bytes.size()) : bytes.size();
  const std::size_t at = rng.Below(range);
  const std::size_t run = 1 + rng.Below(std::min<std::size_t>(64, bytes.size() - at));
  switch (rng.Below(8)) {
    case 0:
    case 1:
      bytes[at] = static_cast<char>(bytes[at] ^ (1 << rng.Below(8)));
      break;
    case 2:
    case 3:
    case 4: {
      const std::uint64_t value = Boundary(rng);
      const std::size_t width = std::size_t{1} << rng.Below(4);
      std::memcpy(bytes.data() + at, &value, std::min(width, bytes.size() - at));
      break;
    }
    case 5:
      bytes.resize(at);
      break;
    case 6:
      bytes.erase(at, run);
      break;
    default:
      bytes.insert(at, bytes.substr(at, run));
      break;
  }
}

Json RandomValue(Rng& rng) {
  switch (rng.Below(10)) {
    case 0:
      return nullptr;
    case 1:
      return rng.Below(2) == 0;
    case 2:
      return "";
    case 3:
      return "x";
    case 4:
      return Json::array();
    case 5:
      return Json::object();
    case 6:
      return Json::array({1, 1, 1, 1, 1, 1, 1, 1, 1});
    case 7:
      return 1e308;
    case 8:
      return -static_cast<std::int64_t>(rng.Below(10)) - 1;
    default:
      return Boundary(rng);
  }
}

// Walks down from the root by random children, stopping early at times.
void EditJson(Json& root, Rng& rng) {
  Json* node = &root;
  while (node->is_structured() && !node->empty()) {
    const auto child =
        std::next(node->begin(), static_cast<std::ptrdiff_t>(rng.Below(node->size())));
    if (rng.Below(4) == 0) {
      if (rng.Below(3) == 0) {
        node->erase(child);
      } else if (node->is_array() && rng.Below(2) == 0) {
        node->push_back(Json(*child));
      } else {
        *child = RandomValue(rng);
      }
      return;
    }
    node = &*child;
  }
  *node = RandomValue(rng);
}

}  // namespace

std::string MutateBytes(std::string bytes, std::size_t header, Rng& rng) {
  for (std::size_t i = 1 + rng.Below(3); i > 0; --i) EditBytes(bytes, header, rng);
  return bytes;
}

std::string MutateJson(std::string_view json, Rng& rng) {
  if (rng.Below(5) == 0) return MutateBytes(std::string(json), json.size(), rng);
  Json root = Json::parse(json);
  for (std::size_t i = 1 + rng.Below(3); i > 0; --i) EditJson(root, rng);
  return root.dump();
}

}  // namespace rml::fuzz
