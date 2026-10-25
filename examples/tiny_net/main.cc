// tiny-net: runs the network that tools/make_tiny_net.py defined in PyTorch,
// JAX and TensorFlow, from each framework's rml-graph export, and checks
// every output against the C++ reference exactly.
//
//   bazel run //examples/tiny_net:tiny-net [-- TESTDATA_DIR]

#include <cstdint>
#include <cstdio>
#include <string>

#include "examples/tiny_net/tiny_net.h"
#include "rml/core/tensor.h"

namespace {

void Print(const char* label, const rml::Tensor& y) {
  std::printf("%-10s", label);
  for (std::int64_t i = 0; i < y.numel(); ++i) std::printf(" %10g", y.data<float>()[i]);
  std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
  using namespace rml::tiny_net;
  const std::string dir = argc > 1 ? argv[1] : "examples/tiny_net/testdata";
  const rml::Tensor x = DummyInput();
  const rml::Tensor want = ReferenceForward(DummyWeights(), x);
  Print("reference", want);
  bool all_exact = true;
  for (const char* framework : {"torch", "jax", "tf"}) {
    auto executor = Load(dir + "/" + framework + "_tiny_net");
    if (!executor.has_value()) {
      std::fprintf(stderr, "%s: %s\n", framework, executor.status().message().c_str());
      return 1;
    }
    auto y = Infer(*executor, x);
    if (!y.has_value()) {
      std::fprintf(stderr, "%s: %s\n", framework, y.status().message().c_str());
      return 1;
    }
    Print(framework, *y);
    for (std::int64_t i = 0; i < want.numel(); ++i) {
      all_exact &= y->data<float>()[i] == want.data<float>()[i];
    }
  }
  std::printf(all_exact ? "all outputs equal the reference exactly\n"
                        : "MISMATCH: an output differs from the reference\n");
  return all_exact ? 0 : 1;
}
