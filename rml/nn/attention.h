#ifndef RML_NN_ATTENTION_H_
#define RML_NN_ATTENTION_H_

// Scaled dot-product attention and multi-head self-attention (Vaswani et al.,
// 2017). Each query position takes a weighted average of the value vectors,
// weighted by how well its query matches each key.
// https://rayaq.ca/ml-models/attention
//
// This is the readable training version, built from autograd ops. The
// inference engine's fused kernel (rml/backend) is tested against it.

#include <cstdint>
#include <memory>

#include "rml/autograd/variable.h"
#include "rml/core/tensor.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/random/philox.h"

namespace rml::nn {

// [tq, tk] additive mask: 0 where query i may see key j, -inf where it may
// not. Queries are aligned to the end of the keys, so with tk > tq (a cached
// prefix) query i sits at position tk - tq + i and sees keys 0..tk - tq + i.
Tensor CausalMask(std::int64_t tq, std::int64_t tk);

// softmax(q k^T / sqrt(d) + mask) v over the last two axes; leading axes
// (batch, heads) broadcast. q is [..., tq, d], k [..., tk, d], v [..., tk, dv].
// Dividing by sqrt(d) keeps the logits' variance near 1 so the softmax does
// not saturate as d grows.
Variable ScaledDotProductAttention(const Variable& q, const Variable& k, const Variable& v,
                                   bool causal);

struct MultiheadAttentionOptions {
  bool causal = true;
  bool bias = true;
};

// Self-attention over x of shape [batch, time, embed_dim]. One Linear makes
// q, k and v for all heads at once; each head attends in its own
// embed_dim / num_heads subspace, and the heads' outputs are concatenated and
// mixed by the output projection.
class MultiheadAttention : public UnaryModule {
 public:
  MultiheadAttention(std::int64_t embed_dim, std::int64_t num_heads, random::Generator& gen,
                     MultiheadAttentionOptions options = {});

  Variable Forward(const Variable& x) override;

  std::int64_t num_heads() const { return num_heads_; }
  Linear& qkv() { return *qkv_; }
  Linear& out() { return *out_; }

 private:
  std::int64_t embed_dim_;
  std::int64_t num_heads_;
  bool causal_;
  std::shared_ptr<Linear> qkv_;
  std::shared_ptr<Linear> out_;
};

}  // namespace rml::nn

#endif  // RML_NN_ATTENTION_H_
