// tiny_net: one small network, x[2, 4] -> Dense(4, 8) -> ReLU -> Dense(8, 3),
// defined in PyTorch, JAX and TensorFlow by tools/make_tiny_net.py, exported
// to rml-graph and run here by rml::graph::Executor.
//
// The dummy weights, biases and input are non-zero multiples of 1/8, so every
// product and partial sum is exact in f32. The network's output therefore has
// one exact value whatever the summation order, fusion or threading, and the
// tests compare it bit for bit.

#ifndef EXAMPLES_TINY_NET_TINY_NET_H_
#define EXAMPLES_TINY_NET_TINY_NET_H_

#include <cstdint>
#include <string>

#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/executor.h"

namespace rml::tiny_net {

inline constexpr std::int64_t kBatch = 2;
inline constexpr std::int64_t kDimIn = 4;
inline constexpr std::int64_t kDimHidden = 8;
inline constexpr std::int64_t kDimOut = 3;

// The dummy parameters; dense weights are stored [in, out].
struct Weights {
  Tensor w1;  // [kDimIn, kDimHidden]
  Tensor b1;  // [kDimHidden]
  Tensor w2;  // [kDimHidden, kDimOut]
  Tensor b2;  // [kDimOut]
};

// The same formulas as tools/make_tiny_net.py.
Weights DummyWeights();
Tensor DummyInput();  // [kBatch, kDimIn]

// relu(x @ w1 + b1) @ w2 + b2 with plain loops, independent of the exported
// graphs.
Tensor ReferenceForward(const Weights& weights, const Tensor& x);

// Loads STEM.json and STEM.safetensors as written by tools/make_tiny_net.py.
Expected<graph::Executor> Load(const std::string& stem, graph::ExecutorOptions options = {});

// Runs the loaded network on x [kBatch, kDimIn] and returns y [kBatch, kDimOut].
Expected<Tensor> Infer(const graph::Executor& executor, const Tensor& x);

}  // namespace rml::tiny_net

#endif  // EXAMPLES_TINY_NET_TINY_NET_H_
