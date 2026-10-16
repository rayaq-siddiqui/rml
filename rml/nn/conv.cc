#include "rml/nn/conv.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "rml/autograd/function.h"
#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::nn {
namespace {

struct Window {
  std::int64_t batch, channels, height, width;
  std::int64_t kernel, stride, padding;
  std::int64_t out_height, out_width;
};

Window MakeWindow(const Shape& shape, std::int64_t kernel, std::int64_t stride,
                  std::int64_t padding, const char* op) {
  RML_CHECK(shape.rank() == 4, std::string(op) + " expects [N, C, H, W], got " + shape.ToString());
  RML_CHECK(kernel > 0 && stride > 0 && padding >= 0,
            std::string(op) + " needs a positive kernel and stride");
  Window w{shape[0], shape[1], shape[2], shape[3], kernel, stride, padding, 0, 0};
  RML_CHECK(w.height + 2 * padding >= kernel && w.width + 2 * padding >= kernel,
            std::string(op) + ": kernel " + std::to_string(kernel) + " is larger than " +
                shape.ToString());
  w.out_height = (w.height + 2 * padding - kernel) / stride + 1;
  w.out_width = (w.width + 2 * padding - kernel) / stride + 1;
  return w;
}

// Calls visit(column_row, column_index, image_offset) for every column entry
// that reads inside the image; padded entries are skipped.
template <typename Visit>
void ForEachPatchEntry(const Window& w, Visit visit) {
  const std::int64_t positions = w.out_height * w.out_width;
  for (std::int64_t c = 0; c < w.channels; ++c) {
    for (std::int64_t i = 0; i < w.kernel; ++i) {
      for (std::int64_t j = 0; j < w.kernel; ++j) {
        const std::int64_t row = (c * w.kernel + i) * w.kernel + j;
        for (std::int64_t oy = 0; oy < w.out_height; ++oy) {
          const std::int64_t y = oy * w.stride + i - w.padding;
          if (y < 0 || y >= w.height) continue;
          for (std::int64_t ox = 0; ox < w.out_width; ++ox) {
            const std::int64_t x = ox * w.stride + j - w.padding;
            if (x < 0 || x >= w.width) continue;
            visit(row * positions + oy * w.out_width + ox, (c * w.height + y) * w.width + x);
          }
        }
      }
    }
  }
}

class UnfoldFunction : public autograd::Function {
 public:
  UnfoldFunction(std::int64_t kernel, std::int64_t stride, std::int64_t padding)
      : kernel_(kernel), stride_(stride), padding_(padding) {}

  std::string name() const override { return "Unfold"; }

  Tensor Forward(std::span<const Tensor> inputs) override {
    const Tensor x = inputs[0].Contiguous();
    window_ = MakeWindow(x.shape(), kernel_, stride_, padding_, "Unfold");
    const Window& w = window_;
    const std::int64_t rows = w.channels * w.kernel * w.kernel;
    const std::int64_t positions = w.out_height * w.out_width;
    Tensor cols = Tensor::Zeros(Shape{w.batch, rows, positions});
    const std::int64_t image = w.channels * w.height * w.width;
    for (std::int64_t n = 0; n < w.batch; ++n) {
      const float* src = x.data<float>() + n * image;
      float* dst = cols.data<float>() + n * rows * positions;
      ForEachPatchEntry(w, [&](std::int64_t col, std::int64_t pixel) { dst[col] = src[pixel]; });
    }
    return cols;
  }

  std::vector<Tensor> Backward(const Tensor& grad) override {
    const Tensor g = grad.Contiguous();
    const Window& w = window_;
    const std::int64_t rows = w.channels * w.kernel * w.kernel;
    const std::int64_t positions = w.out_height * w.out_width;
    const std::int64_t image = w.channels * w.height * w.width;
    Tensor dx = Tensor::Zeros(Shape{w.batch, w.channels, w.height, w.width});
    for (std::int64_t n = 0; n < w.batch; ++n) {
      const float* src = g.data<float>() + n * rows * positions;
      float* dst = dx.data<float>() + n * image;
      ForEachPatchEntry(w, [&](std::int64_t col, std::int64_t pixel) { dst[pixel] += src[col]; });
    }
    return {dx};
  }

 private:
  std::int64_t kernel_, stride_, padding_;
  Window window_{};
};

// Unfold with the patches as rows: [N, C, H, W] -> [N OH OW, C k k]. This is
// the layout the convolution's matrix product wants, written sequentially,
// so it needs neither Unfold's zero fill nor a transposed copy afterwards.
class PatchRowsFunction : public autograd::Function {
 public:
  PatchRowsFunction(std::int64_t kernel, std::int64_t stride, std::int64_t padding)
      : kernel_(kernel), stride_(stride), padding_(padding) {}

  std::string name() const override { return "PatchRows"; }

  Tensor Forward(std::span<const Tensor> inputs) override {
    const Tensor x = inputs[0].Contiguous();
    window_ = MakeWindow(x.shape(), kernel_, stride_, padding_, "PatchRows");
    const Window& w = window_;
    Tensor rows = Tensor::Empty(
        Shape{w.batch * w.out_height * w.out_width, w.channels * w.kernel * w.kernel});
    const float* src = x.data<float>();
    ForEachPatchRow(
        w, [&](float& out, std::int64_t pixel) { out = pixel >= 0 ? src[pixel] : 0.0f; },
        rows.data<float>());
    return rows;
  }

  std::vector<Tensor> Backward(const Tensor& grad) override {
    const Tensor g = grad.Contiguous();
    const Window& w = window_;
    Tensor dx = Tensor::Zeros(Shape{w.batch, w.channels, w.height, w.width});
    float* out = dx.data<float>();
    ForEachPatchRow(
        w,
        [&](const float& in, std::int64_t pixel) {
          if (pixel >= 0) out[pixel] += in;
        },
        g.data<float>());
    return {dx};
  }

 private:
  // Calls visit(entry, pixel) for every entry of the rows in order, with
  // pixel the input offset it reads, or -1 where it reads padding.
  template <typename T, typename Visit>
  static void ForEachPatchRow(const Window& w, Visit visit, T* entries) {
    for (std::int64_t n = 0; n < w.batch; ++n) {
      for (std::int64_t oy = 0; oy < w.out_height; ++oy) {
        for (std::int64_t ox = 0; ox < w.out_width; ++ox) {
          const std::int64_t x0 = ox * w.stride - w.padding;
          for (std::int64_t c = 0; c < w.channels; ++c) {
            for (std::int64_t i = 0; i < w.kernel; ++i) {
              const std::int64_t y = oy * w.stride + i - w.padding;
              if (y < 0 || y >= w.height) {
                for (std::int64_t j = 0; j < w.kernel; ++j) visit(*entries++, -1);
                continue;
              }
              const std::int64_t line = ((n * w.channels + c) * w.height + y) * w.width;
              for (std::int64_t j = 0; j < w.kernel; ++j) {
                const std::int64_t x = x0 + j;
                visit(*entries++, x >= 0 && x < w.width ? line + x : -1);
              }
            }
          }
        }
      }
    }
  }

  std::int64_t kernel_, stride_, padding_;
  Window window_{};
};

class MaxPoolFunction : public autograd::Function {
 public:
  MaxPoolFunction(std::int64_t kernel, std::int64_t stride) : kernel_(kernel), stride_(stride) {}

  std::string name() const override { return "MaxPool2d"; }

  Tensor Forward(std::span<const Tensor> inputs) override {
    const Tensor x = inputs[0].Contiguous();
    window_ = MakeWindow(x.shape(), kernel_, stride_, 0, "MaxPool2d");
    const Window& w = window_;
    const std::int64_t planes = w.batch * w.channels;
    Tensor y = Tensor::Empty(Shape{w.batch, w.channels, w.out_height, w.out_width});
    argmax_.resize(static_cast<std::size_t>(y.numel()));
    const float* src = x.data<float>();
    float* dst = y.data<float>();
    std::size_t out = 0;
    for (std::int64_t p = 0; p < planes; ++p) {
      const std::int64_t plane = p * w.height * w.width;
      for (std::int64_t oy = 0; oy < w.out_height; ++oy) {
        for (std::int64_t ox = 0; ox < w.out_width; ++ox, ++out) {
          float best = -std::numeric_limits<float>::infinity();
          std::int64_t best_at = plane + oy * w.stride * w.width + ox * w.stride;
          for (std::int64_t i = 0; i < w.kernel; ++i) {
            for (std::int64_t j = 0; j < w.kernel; ++j) {
              const std::int64_t at = plane + (oy * w.stride + i) * w.width + ox * w.stride + j;
              if (src[at] > best) {
                best = src[at];
                best_at = at;
              }
            }
          }
          dst[out] = src[best_at];
          argmax_[out] = best_at;
        }
      }
    }
    return y;
  }

  std::vector<Tensor> Backward(const Tensor& grad) override {
    const Tensor g = grad.Contiguous();
    const Window& w = window_;
    Tensor dx = Tensor::Zeros(Shape{w.batch, w.channels, w.height, w.width});
    for (std::size_t i = 0; i < argmax_.size(); ++i) {
      dx.data<float>()[argmax_[i]] += g.data<float>()[i];
    }
    return {dx};
  }

 private:
  std::int64_t kernel_, stride_;
  Window window_{};
  std::vector<std::int64_t> argmax_;
};

}  // namespace

Variable Unfold(const Variable& x, std::int64_t kernel, std::int64_t stride, std::int64_t padding) {
  return autograd::Apply(std::make_shared<UnfoldFunction>(kernel, stride, padding), {x});
}

Variable Conv2dFunctional(const Variable& x, const Variable& weight, const Variable& bias,
                          std::int64_t stride, std::int64_t padding) {
  RML_CHECK(weight.rank() == 4 && weight.dim(2) == weight.dim(3),
            "Conv2d expects a square [O, C, k, k] weight, got " + weight.shape().ToString());
  RML_CHECK(x.rank() == 4 && x.dim(1) == weight.dim(1), "Conv2d expects [N, " +
                                                            std::to_string(weight.dim(1)) +
                                                            ", H, W], got " + x.shape().ToString());
  const std::int64_t out_channels = weight.dim(0);
  const Window w = MakeWindow(x.shape(), weight.dim(2), stride, padding, "Conv2d");
  // [N positions, C k k] x [C k k, O] -> [N positions, O]: one large product
  // for the whole batch instead of one small one per image.
  const std::int64_t patch = weight.numel() / out_channels;
  const std::int64_t positions = w.out_height * w.out_width;
  const Variable cols =
      autograd::Apply(std::make_shared<PatchRowsFunction>(w.kernel, stride, padding), {x});
  const Variable filters =
      autograd::Transpose(autograd::Reshape(weight, Shape{out_channels, patch}), 0, 1);
  Variable y = autograd::MatMul(cols, filters);
  if (bias.defined()) {
    y = y + bias;
  }
  return autograd::Reshape(
      autograd::Transpose(autograd::Reshape(y, Shape{w.batch, positions, out_channels}), 1, 2),
      Shape{w.batch, out_channels, w.out_height, w.out_width});
}

Variable MaxPool2dFunctional(const Variable& x, std::int64_t kernel, std::int64_t stride) {
  return autograd::Apply(std::make_shared<MaxPoolFunction>(kernel, stride > 0 ? stride : kernel),
                         {x});
}

Conv2d::Conv2d(std::int64_t in_channels, std::int64_t out_channels, std::int64_t kernel,
               random::Generator& gen, Conv2dOptions options)
    : options_(options) {
  RML_CHECK(in_channels > 0 && out_channels > 0 && kernel > 0,
            "Conv2d needs positive channels and kernel");
  const float bound = 1.0f / std::sqrt(static_cast<float>(in_channels * kernel * kernel));
  weight_ = RegisterParameter(
      "weight",
      random::Uniform(Shape{out_channels, in_channels, kernel, kernel}, gen, -bound, bound));
  if (options.bias) {
    bias_ = RegisterParameter("bias", random::Uniform(Shape{out_channels}, gen, -bound, bound));
  }
}

Variable Conv2d::Forward(const Variable& x) {
  return Conv2dFunctional(x, weight_, bias_, options_.stride, options_.padding);
}

Variable Flatten::Forward(const Variable& x) {
  RML_CHECK(x.rank() >= 1, "Flatten needs a batch axis");
  return autograd::Reshape(x, Shape{x.dim(0), x.numel() / x.dim(0)});
}

}  // namespace rml::nn
