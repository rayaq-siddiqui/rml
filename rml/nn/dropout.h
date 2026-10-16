#ifndef RML_NN_DROPOUT_H_
#define RML_NN_DROPOUT_H_

// Dropout (Srivastava et al., 2014): during training, zero each element with
// probability p and scale the survivors by 1 / (1 - p), so the expected
// activation is unchanged and evaluation needs no rescaling. It stops units
// from co-adapting, which regularizes like an ensemble of thinned networks.
// https://rayaq.ca/ml-models/regularization

#include <cstdint>

#include "rml/autograd/variable.h"
#include "rml/nn/module.h"
#include "rml/random/philox.h"

namespace rml::nn {

class Dropout : public UnaryModule {
 public:
  // The module draws its masks from its own generator, so a training run is
  // reproducible from `seed` alone.
  explicit Dropout(float p, std::uint64_t seed = 0);

  // Identity in eval mode or when p == 0.
  Variable Forward(const Variable& x) override;

  float p() const { return p_; }

 private:
  float p_;
  random::Generator gen_;
};

}  // namespace rml::nn

#endif  // RML_NN_DROPOUT_H_
