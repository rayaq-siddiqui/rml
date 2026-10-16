#ifndef RML_NN_CONV_H_
#define RML_NN_CONV_H_

// 2-D convolution and max pooling over [batch, channels, height, width]
// images, the layers of a convolutional network.
// https://rayaq.ca/ml-models/cnns
//
// A convolution slides a [in, k, k] filter over the image and takes a dot
// product at every position. Unfold (im2col) copies each k x k patch of every
// channel into one column, so the whole layer becomes a single matrix
// product of the [out, in k k] filters with the [in k k, positions] columns;
// its gradient folds the columns back, adding where patches overlap.

#include <cstdint>

#include "rml/autograd/variable.h"
#include "rml/nn/module.h"
#include "rml/random/philox.h"

namespace rml::nn {

struct Conv2dOptions {
  std::int64_t stride = 1;
  std::int64_t padding = 0;  // Zeros on every side.
  bool bias = true;
};

// [N, C, H, W] -> [N, C k k, OH OW] with OH = (H + 2 padding - k) / stride + 1.
// Row c k k + i k + j holds channel c at kernel offset (i, j).
Variable Unfold(const Variable& x, std::int64_t kernel, std::int64_t stride = 1,
                std::int64_t padding = 0);

// x [N, C, H, W], weight [O, C, k, k], bias [O] or undefined -> [N, O, OH, OW].
Variable Conv2dFunctional(const Variable& x, const Variable& weight, const Variable& bias,
                          std::int64_t stride = 1, std::int64_t padding = 0);

// The maximum of each kernel x kernel window; the gradient flows to the
// first maximum in each window. stride defaults to kernel.
Variable MaxPool2dFunctional(const Variable& x, std::int64_t kernel, std::int64_t stride = 0);

class Conv2d : public UnaryModule {
 public:
  // Weights and bias start uniform on [-1/sqrt(fan_in), 1/sqrt(fan_in)] with
  // fan_in = in k k, as Linear.
  Conv2d(std::int64_t in_channels, std::int64_t out_channels, std::int64_t kernel,
         random::Generator& gen, Conv2dOptions options = {});

  Variable Forward(const Variable& x) override;

  const Variable& weight() const { return weight_; }
  const Variable& bias() const { return bias_; }

 private:
  Variable weight_;
  Variable bias_;
  Conv2dOptions options_;
};

class MaxPool2d : public UnaryModule {
 public:
  explicit MaxPool2d(std::int64_t kernel, std::int64_t stride = 0)
      : kernel_(kernel), stride_(stride) {}

  Variable Forward(const Variable& x) override { return MaxPool2dFunctional(x, kernel_, stride_); }

 private:
  std::int64_t kernel_;
  std::int64_t stride_;
};

// [N, ...] -> [N, product of the rest], between the convolutional and the
// fully connected layers.
class Flatten : public UnaryModule {
 public:
  Variable Forward(const Variable& x) override;
};

}  // namespace rml::nn

#endif  // RML_NN_CONV_H_
