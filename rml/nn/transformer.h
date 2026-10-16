#ifndef RML_NN_TRANSFORMER_H_
#define RML_NN_TRANSFORMER_H_

// The pre-norm Transformer block used by GPT-2 and its successors:
//   x = x + Attention(LayerNorm(x))
//   x = x + MLP(LayerNorm(x)),  MLP = Linear -> GELU -> Linear
// Normalizing before each sublayer and adding its output back leaves an
// unnormalized residual path from input to output, which keeps gradients
// well scaled through deep stacks.
// https://rayaq.ca/ml-models/transformer
// https://rayaq.ca/ml-models/layernorm-and-residuals

#include <cstdint>
#include <memory>

#include "rml/autograd/variable.h"
#include "rml/nn/attention.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/nn/normalization.h"
#include "rml/random/philox.h"

namespace rml::nn {

struct TransformerBlockOptions {
  // Hidden width of the MLP as a multiple of embed_dim.
  std::int64_t mlp_ratio = 4;
  bool causal = true;
};

class TransformerBlock : public UnaryModule {
 public:
  TransformerBlock(std::int64_t embed_dim, std::int64_t num_heads, random::Generator& gen,
                   TransformerBlockOptions options = {});

  // x is [batch, time, embed_dim]; the output has the same shape.
  Variable Forward(const Variable& x) override;

  MultiheadAttention& attention() { return *attn_; }

 private:
  std::shared_ptr<LayerNorm> ln1_;
  std::shared_ptr<MultiheadAttention> attn_;
  std::shared_ptr<LayerNorm> ln2_;
  std::shared_ptr<Linear> fc_;
  std::shared_ptr<Linear> proj_;
};

}  // namespace rml::nn

#endif  // RML_NN_TRANSFORMER_H_
