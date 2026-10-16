#ifndef RML_NN_EMBEDDING_H_
#define RML_NN_EMBEDDING_H_

// A lookup table from token ids to learned vectors. Equivalent to a Linear
// layer applied to one-hot inputs, without materializing the one-hots: the
// forward pass gathers rows, and the backward pass scatter-adds into them.
// https://rayaq.ca/ml-models/embeddings

#include <cstdint>

#include "rml/autograd/variable.h"
#include "rml/core/tensor.h"
#include "rml/nn/module.h"
#include "rml/random/philox.h"

namespace rml::nn {

class Embedding : public Module {
 public:
  // The table is [num_embeddings, embedding_dim], initialized N(0, stddev^2).
  Embedding(std::int64_t num_embeddings, std::int64_t embedding_dim, random::Generator& gen,
            float stddev = 1.0f);

  // `ids` is i32 of any shape; the result appends embedding_dim to it.
  Variable Forward(const Tensor& ids);
  Variable operator()(const Tensor& ids) { return Forward(ids); }

  const Variable& weight() const { return weight_; }
  std::int64_t num_embeddings() const { return weight_.dim(0); }
  std::int64_t embedding_dim() const { return weight_.dim(1); }

 private:
  Variable weight_;
};

}  // namespace rml::nn

#endif  // RML_NN_EMBEDDING_H_
