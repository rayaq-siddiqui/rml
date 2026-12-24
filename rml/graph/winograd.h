#ifndef RML_GRAPH_WINOGRAD_H_
#define RML_GRAPH_WINOGRAD_H_

#include <cstdint>
#include <vector>

#include "rml/core/thread_pool.h"
#include "rml/linalg/gemm.h"

namespace rml::graph::kernels {

// Winograd's minimal filtering F(4x4, 3x3) for 3x3 convolutions at stride 1
// (Lavin and Gray 2015, arXiv 1509.09308). A 4x4 tile of outputs needs 4 * 4 *
// 9 = 144 multiplies per pair of channels directly, but 36 after the filter
// and the 6x6 input tile are each transformed: Y = A^T [(G W G^T) * (B^T X B)] A.
// Across channels each of the 36 points is an ordinary matrix product.
//
// The transforms add and scale by up to 8, so results carry a few times the
// rounding error of the direct sum.
class WinogradFilters {
 public:
  // `w` is [out, in, 3, 3].
  WinogradFilters(const float* w, std::int64_t out, std::int64_t in,
                  linalg::internal::GemmKernel kernel = linalg::internal::GemmKernel::kAuto);

  std::int64_t out_channels() const { return out_; }
  std::int64_t in_channels() const { return in_; }
  // The transformed filters [out, in] of point p = 6 i + j.
  const linalg::PackedA& point(std::int64_t p) const {
    return points_[static_cast<std::size_t>(p)];
  }

  // Whether the smaller matrix products are worth the transforms, for `n`
  // images with outputs of oh x ow: only with enough channels to spread the
  // transforms over, and enough tiles to fill the products' panels.
  static bool Pays(std::int64_t out, std::int64_t in, std::int64_t n, std::int64_t oh,
                   std::int64_t ow);

 private:
  std::int64_t out_;
  std::int64_t in_;
  std::vector<linalg::PackedA> points_;
};

// y [n, out, h + 2 pad - 2, w + 2 pad - 2] = x [n, in, h, w] convolved with the
// filters at stride 1, plus bias[o] on output channel o (none if null).
void WinogradConv2d(const WinogradFilters& filters, const float* x, std::int64_t n, std::int64_t h,
                    std::int64_t w, std::int64_t pad, const float* bias, float* y,
                    ThreadPool& pool);

}  // namespace rml::graph::kernels

#endif  // RML_GRAPH_WINOGRAD_H_
