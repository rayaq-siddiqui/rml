#include "examples/tiny_models/tiny_models.h"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/graph/executor.h"
#include "rml/graph/graph.h"

namespace rml::tiny_models {
namespace {

constexpr std::int64_t kCnnBatch = 2;
constexpr std::int64_t kCnnSize = 6;
constexpr std::int64_t kCnnClasses = 3;

constexpr std::int64_t kLstmBatch = 2;
constexpr std::int64_t kLstmSteps = 12;
constexpr std::int64_t kLstmInput = 3;
constexpr std::int64_t kLstmOut = 3;

constexpr std::int64_t kTransformerBatch = 2;
constexpr std::int64_t kTransformerTokens = 3;
constexpr std::int64_t kTransformerDim = 8;

constexpr std::array<float, kCnnBatch * kCnnClasses> kCnnExpected = {
    2.34375f, 8.5f, 5.0859375f, 3.55859375f, 6.25390625f, 2.93359375f};

constexpr std::array<float, kLstmBatch * kLstmOut> kLstmExpected = {-0.125f, -0.25f,  0.875f,
                                                                    0.1875f, 0.3125f, -0.8125f};

constexpr std::array<float, kTransformerBatch * kTransformerTokens * kTransformerDim>
    kTransformerExpected = {
        10.224609375f, 10.185546875f, 9.533203125f,  7.951171875f,  7.337890625f, 8.724609375f,
        9.935546875f,  9.283203125f,  15.140625f,    11.4140625f,   16.4296875f,  16.6953125f,
        10.625f,       15.640625f,    11.1640625f,   12.1796875f,   -3.4375f,     -1.9375f,
        0.2734375f,    -0.9765625f,   0.84375f,      -0.9375f,      -2.1875f,     0.0234375f,
        -6.138671875f, -0.708984375f, -2.306640625f, -5.490234375f, 0.076171875f, -5.638671875f,
        -4.958984375f, -2.556640625f, 6.263671875f,  9.763671875f,  9.400390625f, 8.771484375f,
        10.408203125f, 6.763671875f,  9.513671875f,  9.150390625f,  13.0703125f,  9.515625f,
        10.546875f,    13.421875f,    8.5390625f,    13.5703125f,   13.265625f,   10.296875f};

Tensor CnnInput() {
  Tensor x = Tensor::Zeros(Shape{kCnnBatch, 1, kCnnSize, kCnnSize});
  for (std::int64_t n = 0; n < kCnnBatch; ++n) {
    for (std::int64_t i = 0; i < kCnnSize; ++i) {
      for (std::int64_t j = 0; j < kCnnSize; ++j) {
        x.At<float>({n, 0, i, j}) = static_cast<float>((5 * n + 3 * i + j) % 7 - 3) / 2 + 0.25f;
      }
    }
  }
  return x;
}

// Row 0's last step is halved; the generator solves the input bias so that
// three gate pre-activations are exactly 0 there.
Tensor LstmInput() {
  Tensor x = Tensor::Zeros(Shape{kLstmBatch, kLstmSteps, kLstmInput});
  for (std::int64_t n = 0; n < kLstmBatch; ++n) {
    const std::array<float, kLstmInput> base = n == 0 ? std::array<float, kLstmInput>{60, 12, 16}
                                                      : std::array<float, kLstmInput>{12, 60, 16};
    for (std::int64_t t = 0; t < kLstmSteps; ++t) {
      const float scale = n == 0 && t == kLstmSteps - 1 ? 0.5f : 1.0f;
      for (std::int64_t k = 0; k < kLstmInput; ++k) {
        x.At<float>({n, t, k}) = base[k] * scale + static_cast<float>(t % 4) / 4;
      }
    }
  }
  return x;
}

// Row (n, t) is a mean plus or minus s, with + at the four positions j where
// (3j + 5n + 2t) % 8 < 4, so its variance is exactly s * s.
Tensor TransformerInput() {
  Tensor x = Tensor::Zeros(Shape{kTransformerBatch, kTransformerTokens, kTransformerDim});
  for (std::int64_t n = 0; n < kTransformerBatch; ++n) {
    for (std::int64_t t = 0; t < kTransformerTokens; ++t) {
      const float s = (n + t) % 2 == 0 ? 1.0f : 2.0f;
      const float mean = static_cast<float>((3 * n + t) % 5 - 2) / 4 + 0.125f;
      for (std::int64_t j = 0; j < kTransformerDim; ++j) {
        x.At<float>({n, t, j}) = mean + ((3 * j + 5 * n + 2 * t) % 8 < 4 ? s : -s);
      }
    }
  }
  return x;
}

}  // namespace

std::string_view Name(Model model) {
  switch (model) {
    case Model::kCnn:
      return "cnn";
    case Model::kLstm:
      return "lstm";
    case Model::kTransformer:
      return "transformer";
  }
  return "";
}

Tensor DummyInput(Model model) {
  switch (model) {
    case Model::kCnn:
      return CnnInput();
    case Model::kLstm:
      return LstmInput();
    case Model::kTransformer:
      return TransformerInput();
  }
  return Tensor();
}

Shape OutputShape(Model model) {
  switch (model) {
    case Model::kCnn:
      return Shape{kCnnBatch, kCnnClasses};
    case Model::kLstm:
      return Shape{kLstmBatch, kLstmOut};
    case Model::kTransformer:
      return Shape{kTransformerBatch, kTransformerTokens, kTransformerDim};
  }
  return Shape{};
}

std::span<const float> ExpectedOutput(Model model) {
  switch (model) {
    case Model::kCnn:
      return kCnnExpected;
    case Model::kLstm:
      return kLstmExpected;
    case Model::kTransformer:
      return kTransformerExpected;
  }
  return {};
}

Expected<graph::Executor> Load(const std::string& stem, graph::ExecutorOptions options) {
  RML_ASSIGN_OR_RETURN(graph::Graph graph, graph::LoadGraph(stem));
  if (graph.inputs.size() != 1 || graph.outputs.size() != 1) {
    return InvalidArgumentError(stem + ": the tiny models take one input and give one output");
  }
  return graph::Executor::Create(std::move(graph), options);
}

Expected<Tensor> Infer(const graph::Executor& executor, const Tensor& x,
                       const Shape& output_shape) {
  RML_ASSIGN_OR_RETURN(std::vector<Tensor> outputs, executor.Run(std::span<const Tensor>(&x, 1)));
  if (outputs.size() != 1 || outputs[0].shape() != output_shape) {
    return InternalError("the output does not have the model's output shape");
  }
  return std::move(outputs[0]);
}

}  // namespace rml::tiny_models
