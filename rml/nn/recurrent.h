#ifndef RML_NN_RECURRENT_H_
#define RML_NN_RECURRENT_H_

// Recurrent layers: a vanilla (Elman) RNN and an LSTM, as cells that take
// one step and as layers that unroll a cell over a [batch, time, features]
// sequence.
// https://rayaq.ca/ml-models/rnns-and-lstms
//
// An RNN carries a hidden state h from step to step:
//   h' = tanh(x W_ih^T + h W_hh^T + b).
// Backpropagating through T steps multiplies T Jacobians of that update, so
// the gradient from a distant step shrinks (or explodes) geometrically. An
// LSTM adds a cell state c that changes additively,
//   i, f, g, o = split(x W_ih^T + h W_hh^T + b)
//   c' = sigmoid(f) c + sigmoid(i) tanh(g)
//   h' = sigmoid(o) tanh(c'),
// so while the forget gate stays near 1 the gradient through c passes back
// almost unchanged.

#include <cstdint>

#include "rml/autograd/variable.h"
#include "rml/nn/module.h"
#include "rml/random/philox.h"

namespace rml::nn {

struct LstmState {
  Variable h;  // [batch, hidden]
  Variable c;  // [batch, hidden]
};

// Every weight and bias of the recurrent layers starts uniform on
// [-1/sqrt(hidden), 1/sqrt(hidden)].
class RnnCell : public Module {
 public:
  RnnCell(std::int64_t input_size, std::int64_t hidden_size, random::Generator& gen);

  // x [batch, input], h [batch, hidden] -> h' [batch, hidden].
  Variable Forward(const Variable& x, const Variable& h);

  std::int64_t input_size() const { return weight_ih_.dim(1); }
  std::int64_t hidden_size() const { return weight_hh_.dim(0); }

 private:
  Variable weight_ih_;  // [hidden, input]
  Variable weight_hh_;  // [hidden, hidden]
  Variable bias_;       // [hidden]
};

class LstmCell : public Module {
 public:
  // The forget-gate bias starts at 1 instead, so the cell begins by keeping
  // its memory and gradients reach far back early in training (Jozefowicz et
  // al. 2015).
  LstmCell(std::int64_t input_size, std::int64_t hidden_size, random::Generator& gen);

  // x [batch, input] -> the next (h, c).
  LstmState Forward(const Variable& x, const LstmState& state);

  std::int64_t input_size() const { return weight_ih_.dim(1); }
  std::int64_t hidden_size() const { return weight_hh_.dim(1); }

  // Rows [0, H), [H, 2H), [2H, 3H), [3H, 4H) hold the input, forget, candidate
  // and output gates.
  const Variable& weight_ih() const { return weight_ih_; }  // [4 hidden, input]
  const Variable& weight_hh() const { return weight_hh_; }  // [4 hidden, hidden]
  const Variable& bias() const { return bias_; }            // [4 hidden]

 private:
  Variable weight_ih_;
  Variable weight_hh_;
  Variable bias_;
};

// Unrolls an RnnCell: [batch, time, input] -> every step's h, [batch, time,
// hidden]. The one-argument Forward starts from h = 0.
class Rnn : public UnaryModule {
 public:
  Rnn(std::int64_t input_size, std::int64_t hidden_size, random::Generator& gen);

  Variable Forward(const Variable& x) override;
  // Starts from `h` (zeros when undefined) and leaves the final h in it, so a
  // long sequence can be fed in pieces.
  Variable Forward(const Variable& x, Variable& h);

  RnnCell& cell() { return *cell_; }

 private:
  std::shared_ptr<RnnCell> cell_;
};

class Lstm : public UnaryModule {
 public:
  Lstm(std::int64_t input_size, std::int64_t hidden_size, random::Generator& gen);

  Variable Forward(const Variable& x) override;
  // As Rnn: starts from `state` (zeros where undefined) and leaves the final
  // state in it.
  Variable Forward(const Variable& x, LstmState& state);

  LstmCell& cell() { return *cell_; }

 private:
  std::shared_ptr<LstmCell> cell_;
};

}  // namespace rml::nn

#endif  // RML_NN_RECURRENT_H_
