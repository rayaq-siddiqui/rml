#include "rml/nn/recurrent.h"

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::nn {
namespace {

using autograd::MatMul;
using autograd::Sigmoid;
using autograd::Slice;
using autograd::Tanh;
using autograd::Transpose;

Tensor UniformInit(const Shape& shape, std::int64_t hidden_size, random::Generator& gen) {
  RML_CHECK(shape.NumElements() > 0,
            "recurrent layers need positive sizes, got " + shape.ToString());
  const float bound = 1.0f / std::sqrt(static_cast<float>(hidden_size));
  return random::Uniform(shape, gen, -bound, bound);
}

// x W_ih^T + h W_hh^T + b.
Variable Affine(const Variable& x, const Variable& h, const Variable& w_ih, const Variable& w_hh,
                const Variable& b) {
  return MatMul(x, Transpose(w_ih, 0, 1)) + MatMul(h, Transpose(w_hh, 0, 1)) + b;
}

void CheckStep(const Variable& x, const Variable& h, std::int64_t input, std::int64_t hidden) {
  RML_CHECK(x.rank() == 2 && x.dim(1) == input && h.rank() == 2 && h.dim(0) == x.dim(0) &&
                h.dim(1) == hidden,
            "recurrent cell expects x [batch, " + std::to_string(input) + "] and h [batch, " +
                std::to_string(hidden) + "], got " + x.shape().ToString() + " and " +
                h.shape().ToString());
}

void CheckSequence(const Variable& x, std::int64_t input) {
  RML_CHECK(x.rank() == 3 && x.dim(2) == input && x.dim(1) > 0,
            "recurrent layer expects [batch, time, " + std::to_string(input) + "], got " +
                x.shape().ToString());
}

Variable Zeros(std::int64_t batch, std::int64_t hidden) {
  return Variable(Tensor::Zeros(Shape{batch, hidden}));
}

// Steps through time, collecting each step's h into [batch, time, hidden].
template <class Step>
Variable Unroll(const Variable& x, Step step) {
  std::vector<Variable> outputs;
  outputs.reserve(static_cast<std::size_t>(x.dim(1)));
  for (std::int64_t t = 0; t < x.dim(1); ++t) {
    outputs.push_back(autograd::Unsqueeze(step(autograd::Select(x, 1, t)), 1));
  }
  return autograd::Concat(outputs, 1);
}

}  // namespace

RnnCell::RnnCell(std::int64_t input_size, std::int64_t hidden_size, random::Generator& gen) {
  weight_ih_ =
      RegisterParameter("weight_ih", UniformInit(Shape{hidden_size, input_size}, hidden_size, gen));
  weight_hh_ = RegisterParameter("weight_hh",
                                 UniformInit(Shape{hidden_size, hidden_size}, hidden_size, gen));
  bias_ = RegisterParameter("bias", UniformInit(Shape{hidden_size}, hidden_size, gen));
}

Variable RnnCell::Forward(const Variable& x, const Variable& h) {
  CheckStep(x, h, input_size(), hidden_size());
  return Tanh(Affine(x, h, weight_ih_, weight_hh_, bias_));
}

LstmCell::LstmCell(std::int64_t input_size, std::int64_t hidden_size, random::Generator& gen) {
  weight_ih_ = RegisterParameter("weight_ih",
                                 UniformInit(Shape{4 * hidden_size, input_size}, hidden_size, gen));
  weight_hh_ = RegisterParameter(
      "weight_hh", UniformInit(Shape{4 * hidden_size, hidden_size}, hidden_size, gen));
  Tensor bias = UniformInit(Shape{4 * hidden_size}, hidden_size, gen);
  bias.Slice(0, hidden_size, 2 * hidden_size).CopyFrom(Tensor::Full(Shape{hidden_size}, 1.0f));
  bias_ = RegisterParameter("bias", bias);
}

LstmState LstmCell::Forward(const Variable& x, const LstmState& state) {
  const std::int64_t hidden = hidden_size();
  CheckStep(x, state.h, input_size(), hidden);
  RML_CHECK(state.c.shape() == state.h.shape(),
            "LstmCell: c " + state.c.shape().ToString() + " does not match h");
  const Variable gates = Affine(x, state.h, weight_ih_, weight_hh_, bias_);
  const Variable input_gate = Sigmoid(Slice(gates, 1, 0, hidden));
  const Variable forget_gate = Sigmoid(Slice(gates, 1, hidden, 2 * hidden));
  const Variable candidate = Tanh(Slice(gates, 1, 2 * hidden, 3 * hidden));
  const Variable output_gate = Sigmoid(Slice(gates, 1, 3 * hidden, 4 * hidden));
  const Variable c = forget_gate * state.c + input_gate * candidate;
  return {output_gate * Tanh(c), c};
}

Rnn::Rnn(std::int64_t input_size, std::int64_t hidden_size, random::Generator& gen)
    : cell_(RegisterModule("cell", std::make_shared<RnnCell>(input_size, hidden_size, gen))) {}

Variable Rnn::Forward(const Variable& x) {
  Variable h;
  return Forward(x, h);
}

Variable Rnn::Forward(const Variable& x, Variable& h) {
  CheckSequence(x, cell_->input_size());
  if (!h.defined()) h = Zeros(x.dim(0), cell_->hidden_size());
  return Unroll(x, [&](const Variable& x_t) {
    h = cell_->Forward(x_t, h);
    return h;
  });
}

Lstm::Lstm(std::int64_t input_size, std::int64_t hidden_size, random::Generator& gen)
    : cell_(RegisterModule("cell", std::make_shared<LstmCell>(input_size, hidden_size, gen))) {}

Variable Lstm::Forward(const Variable& x) {
  LstmState state;
  return Forward(x, state);
}

Variable Lstm::Forward(const Variable& x, LstmState& state) {
  CheckSequence(x, cell_->input_size());
  if (!state.h.defined()) state.h = Zeros(x.dim(0), cell_->hidden_size());
  if (!state.c.defined()) state.c = Zeros(x.dim(0), cell_->hidden_size());
  return Unroll(x, [&](const Variable& x_t) {
    state = cell_->Forward(x_t, state);
    return state.h;
  });
}

}  // namespace rml::nn
