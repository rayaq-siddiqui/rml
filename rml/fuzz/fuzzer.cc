// libFuzzer's entry point. RML_FUZZ_LOADER names the function of
// rml/fuzz/loaders.h that this binary fuzzes.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "rml/fuzz/loaders.h"

namespace {

[[maybe_unused]] void LoadGraphAlone(std::string_view json) {
  rml::fuzz::LoadGraph(json, /*weights_path=*/"");
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size);
extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  using namespace rml::fuzz;  // NOLINT(google-build-using-namespace): for the macro.
  RML_FUZZ_LOADER(std::string_view(reinterpret_cast<const char*>(data), size));
  return 0;
}
