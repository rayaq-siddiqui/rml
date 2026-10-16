#ifndef RML_NN_LINEAR_H_
#define RML_NN_LINEAR_H_

// A fully connected layer: y = x W^T + b, applied over the last axis of x.
// https://rayaq.ca/ml-models/neurons-and-layers

#include <cstdint>

#include "rml/autograd/variable.h"
#include "rml/nn/module.h"
#include "rml/random/philox.h"

namespace rml::nn {

struct LinearOptions {
  bool bias = true;
};

class Linear : public UnaryModule {
 public:
  // W is [out_features, in_features]. W and b start uniform on
  // [-1/sqrt(in), 1/sqrt(in)], so each output starts with variance about
  // Var(x) / 3 whatever the width.
  Linear(std::int64_t in_features, std::int64_t out_features, random::Generator& gen,
         LinearOptions options = {});

  Variable Forward(const Variable& x) override;

  const Variable& weight() const { return weight_; }
  const Variable& bias() const { return bias_; }  // Undefined without bias.
  std::int64_t in_features() const { return weight_.dim(1); }
  std::int64_t out_features() const { return weight_.dim(0); }

 private:
  Variable weight_;
  Variable bias_;
};

}  // namespace rml::nn

#endif  // RML_NN_LINEAR_H_
