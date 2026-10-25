// tiny_models: a CNN, an LSTM and a transformer block, each defined in
// PyTorch, JAX and TensorFlow by tools/make_tiny_models.py, exported to
// rml-graph and run here by rml::graph::Executor.
//
// The dummy weights and inputs are non-zero and chosen so that every op is
// exact in f32: products and sums of multiples of small powers of two, gate
// pre-activations that are exactly 0 or deep in saturation, layer-norm rows
// with variance exactly 1 or 4, and one-hot attention. Each model's output
// therefore has one exact value whatever the summation order, fusion,
// threading or exp/tanh approximation, and the tests compare it bit for bit.

#ifndef EXAMPLES_TINY_MODELS_TINY_MODELS_H_
#define EXAMPLES_TINY_MODELS_TINY_MODELS_H_

#include <span>
#include <string>
#include <string_view>

#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/executor.h"

namespace rml::tiny_models {

enum class Model {
  kCnn,          // x[2, 1, 6, 6] -> conv 3x3 -> ReLU -> max pool 2 -> dense -> y[2, 3]
  kLstm,         // x[2, 12, 3] -> LSTM(hidden 2) -> last h -> dense -> y[2, 3]
  kTransformer,  // x[2, 3, 8] -> pre-norm causal 2-head block -> y[2, 3, 8]
};

inline constexpr Model kModels[] = {Model::kCnn, Model::kLstm, Model::kTransformer};
inline constexpr std::string_view kFrameworks[] = {"torch", "jax", "tf"};

// "cnn", "lstm" or "transformer", as in the testdata file names.
std::string_view Name(Model model);

// The same formulas as tools/make_tiny_models.py.
Tensor DummyInput(Model model);

Shape OutputShape(Model model);

// The exact output for DummyInput(model), row-major, as printed by
// tools/make_tiny_models.py from its float64 NumPy reference.
std::span<const float> ExpectedOutput(Model model);

// Loads STEM.json and STEM.safetensors as written by tools/make_tiny_models.py.
Expected<graph::Executor> Load(const std::string& stem, graph::ExecutorOptions options = {});

// Runs a loaded model on x and checks that its one output has the given shape.
Expected<Tensor> Infer(const graph::Executor& executor, const Tensor& x, const Shape& output_shape);

}  // namespace rml::tiny_models

#endif  // EXAMPLES_TINY_MODELS_TINY_MODELS_H_
