#include "rml/nn/transformer.h"

#include <cstdint>
#include <memory>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/nn/attention.h"
#include "rml/nn/linear.h"
#include "rml/nn/normalization.h"
#include "rml/random/philox.h"

namespace rml::nn {

TransformerBlock::TransformerBlock(std::int64_t embed_dim, std::int64_t num_heads,
                                   random::Generator& gen, TransformerBlockOptions options) {
  RML_CHECK(options.mlp_ratio > 0, "mlp_ratio must be positive");
  ln1_ = RegisterModule("ln1", std::make_shared<LayerNorm>(embed_dim));
  attn_ = RegisterModule(
      "attn", std::make_shared<MultiheadAttention>(
                  embed_dim, num_heads, gen, MultiheadAttentionOptions{.causal = options.causal}));
  ln2_ = RegisterModule("ln2", std::make_shared<LayerNorm>(embed_dim));
  const std::int64_t hidden = options.mlp_ratio * embed_dim;
  fc_ = RegisterModule("fc", std::make_shared<Linear>(embed_dim, hidden, gen));
  proj_ = RegisterModule("proj", std::make_shared<Linear>(hidden, embed_dim, gen));
}

Variable TransformerBlock::Forward(const Variable& x) {
  const Variable h = x + attn_->Forward(ln1_->Forward(x));
  return h + proj_->Forward(autograd::Gelu(fc_->Forward(ln2_->Forward(h))));
}

}  // namespace rml::nn
