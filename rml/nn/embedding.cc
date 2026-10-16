#include "rml/nn/embedding.h"

#include <cstdint>
#include <string>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::nn {

Embedding::Embedding(std::int64_t num_embeddings, std::int64_t embedding_dim,
                     random::Generator& gen, float stddev) {
  RML_CHECK(num_embeddings > 0 && embedding_dim > 0, "Embedding needs positive sizes, got " +
                                                         std::to_string(num_embeddings) + " x " +
                                                         std::to_string(embedding_dim));
  weight_ = RegisterParameter("weight",
                              random::Normal(Shape{num_embeddings, embedding_dim}, gen, 0, stddev));
}

Variable Embedding::Forward(const Tensor& ids) { return autograd::IndexSelect(weight_, 0, ids); }

}  // namespace rml::nn
