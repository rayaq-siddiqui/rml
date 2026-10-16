#include "rml/nn/attention.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/nn/linear.h"
#include "rml/random/philox.h"

namespace rml::nn {

Tensor CausalMask(std::int64_t tq, std::int64_t tk) {
  RML_CHECK(tk >= tq, "CausalMask needs at least as many keys as queries");
  Tensor mask = Tensor::Zeros(Shape{tq, tk});
  float* m = mask.data<float>();
  const float inf = std::numeric_limits<float>::infinity();
  for (std::int64_t i = 0; i < tq; ++i) {
    for (std::int64_t j = tk - tq + i + 1; j < tk; ++j) m[i * tk + j] = -inf;
  }
  return mask;
}

Variable ScaledDotProductAttention(const Variable& q, const Variable& k, const Variable& v,
                                   bool causal) {
  using namespace autograd;  // NOLINT(build/namespaces)
  RML_CHECK(q.rank() >= 2 && k.rank() >= 2 && v.rank() >= 2 && q.dim(-1) == k.dim(-1) &&
                k.dim(-2) == v.dim(-2),
            "attention shapes do not line up: q " + q.shape().ToString() + ", k " +
                k.shape().ToString() + ", v " + v.shape().ToString());
  const float scale = 1 / std::sqrt(static_cast<float>(q.dim(-1)));
  Variable scores = MatMul(q, Transpose(k, -2, -1)) * scale;
  if (causal) scores = scores + Variable(CausalMask(q.dim(-2), k.dim(-2)));
  return MatMul(Softmax(scores, -1), v);
}

MultiheadAttention::MultiheadAttention(std::int64_t embed_dim, std::int64_t num_heads,
                                       random::Generator& gen, MultiheadAttentionOptions options)
    : embed_dim_(embed_dim), num_heads_(num_heads), causal_(options.causal) {
  RML_CHECK(num_heads > 0 && embed_dim % num_heads == 0, "embed_dim " + std::to_string(embed_dim) +
                                                             " is not divisible by num_heads " +
                                                             std::to_string(num_heads));
  qkv_ = RegisterModule("qkv", std::make_shared<Linear>(embed_dim, 3 * embed_dim, gen,
                                                        LinearOptions{.bias = options.bias}));
  out_ = RegisterModule("out", std::make_shared<Linear>(embed_dim, embed_dim, gen,
                                                        LinearOptions{.bias = options.bias}));
}

Variable MultiheadAttention::Forward(const Variable& x) {
  using namespace autograd;  // NOLINT(build/namespaces)
  RML_CHECK(x.rank() == 3 && x.dim(2) == embed_dim_, "MultiheadAttention expects [batch, time, " +
                                                         std::to_string(embed_dim_) + "], got " +
                                                         x.shape().ToString());
  const std::int64_t batch = x.dim(0);
  const std::int64_t time = x.dim(1);
  const std::int64_t head_dim = embed_dim_ / num_heads_;

  const Variable qkv = qkv_->Forward(x);
  // [batch, time, embed] -> [batch, heads, time, head_dim].
  auto split_heads = [&](int which) {
    const Variable part = Slice(qkv, 2, which * embed_dim_, (which + 1) * embed_dim_);
    return Transpose(Reshape(part, Shape{batch, time, num_heads_, head_dim}), 1, 2);
  };
  const Variable heads =
      ScaledDotProductAttention(split_heads(0), split_heads(1), split_heads(2), causal_);
  const Variable merged = Reshape(Transpose(heads, 1, 2), Shape{batch, time, embed_dim_});
  return out_->Forward(merged);
}

}  // namespace rml::nn
