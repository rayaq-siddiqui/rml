// tiny-models: runs the CNN, LSTM and transformer that
// tools/make_tiny_models.py defined in PyTorch, JAX and TensorFlow, from each
// framework's rml-graph export, and checks every output against the exact
// reference.
//
//   bazel run //examples/tiny_models:tiny-models [-- TESTDATA_DIR]

#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <string_view>

#include "examples/tiny_models/tiny_models.h"
#include "rml/core/tensor.h"

namespace {

void Print(std::string_view label, std::span<const float> y) {
  std::printf("  %-9.*s", static_cast<int>(label.size()), label.data());
  for (float v : y) std::printf(" %g", v);
  std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
  using namespace rml::tiny_models;
  const std::string dir = argc > 1 ? argv[1] : "examples/tiny_models/testdata";
  bool all_exact = true;
  for (Model model : kModels) {
    const std::string name(Name(model));
    std::printf("%s\n", name.c_str());
    const rml::Tensor x = DummyInput(model);
    const std::span<const float> want = ExpectedOutput(model);
    Print("reference", want);
    for (std::string_view framework : kFrameworks) {
      const std::string stem = dir + "/" + std::string(framework) + "_" + name;
      auto executor = Load(stem);
      if (!executor.has_value()) {
        std::fprintf(stderr, "%s: %s\n", stem.c_str(), executor.status().message().c_str());
        return 1;
      }
      auto y = Infer(*executor, x, OutputShape(model));
      if (!y.has_value()) {
        std::fprintf(stderr, "%s: %s\n", stem.c_str(), y.status().message().c_str());
        return 1;
      }
      const std::span<const float> got(y->data<float>(), static_cast<std::size_t>(y->numel()));
      Print(framework, got);
      for (std::size_t i = 0; i < want.size(); ++i) all_exact &= got[i] == want[i];
    }
  }
  std::printf(all_exact ? "all outputs equal the reference exactly\n"
                        : "MISMATCH: an output differs from the reference\n");
  return all_exact ? 0 : 1;
}
