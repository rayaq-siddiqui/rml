#include "rml/classical/logistic_regression.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "rml/classical/common.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/cholesky.h"
#include "rml/linalg/matrix.h"

namespace rml::classical {
namespace {

// Parameters are stored one output at a time as [w_0 .. w_{d-1}, b], so the
// augmented input is [x, 1] (or [x, 0] without an intercept).
struct Problem {
  const linalg::Matrix* x;
  const std::vector<std::int32_t>* y;
  std::int64_t outputs;  // 1 for binary, K otherwise
  std::int64_t width;    // d + 1
  double l2;             // 1 / C
  bool intercept;

  double Input(std::int64_t i, std::int64_t j) const {
    if (j + 1 < width) return (*x)(i, j);
    return intercept ? 1.0 : 0.0;
  }
};

// Class probabilities of row i under `theta`; probs has K entries.
void RowProbabilities(const Problem& p, const std::vector<double>& theta, std::int64_t i,
                      std::vector<double>& probs) {
  std::vector<double> z(static_cast<std::size_t>(p.outputs));
  for (std::int64_t o = 0; o < p.outputs; ++o) {
    double s = 0;
    for (std::int64_t j = 0; j < p.width; ++j) {
      s += theta[static_cast<std::size_t>(o * p.width + j)] * p.Input(i, j);
    }
    z[static_cast<std::size_t>(o)] = s;
  }
  if (p.outputs == 1) {
    const double p1 = 1 / (1 + std::exp(-z[0]));
    probs = {1 - p1, p1};
    return;
  }
  const double top = *std::max_element(z.begin(), z.end());
  double total = 0;
  probs.resize(z.size());
  for (std::size_t k = 0; k < z.size(); ++k) total += probs[k] = std::exp(z[k] - top);
  for (double& v : probs) v /= total;
}

double Objective(const Problem& p, const std::vector<double>& theta) {
  double loss = 0;
  const std::int64_t n = p.x->rows();
  std::vector<double> z(static_cast<std::size_t>(p.outputs));
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t o = 0; o < p.outputs; ++o) {
      double s = 0;
      for (std::int64_t j = 0; j < p.width; ++j) {
        s += theta[static_cast<std::size_t>(o * p.width + j)] * p.Input(i, j);
      }
      z[static_cast<std::size_t>(o)] = s;
    }
    const auto label = static_cast<std::size_t>((*p.y)[static_cast<std::size_t>(i)]);
    if (p.outputs == 1) {
      // softplus(z) - y z, written to stay finite for large |z|.
      const double s = z[0];
      loss += std::max(s, 0.0) + std::log1p(std::exp(-std::abs(s))) - (label == 1 ? s : 0);
    } else {
      const double top = *std::max_element(z.begin(), z.end());
      double total = 0;
      for (double v : z) total += std::exp(v - top);
      loss += top + std::log(total) - z[label];
    }
  }
  double penalty = 0;
  for (std::int64_t o = 0; o < p.outputs; ++o) {
    for (std::int64_t j = 0; j + 1 < p.width; ++j) {
      const double w = theta[static_cast<std::size_t>(o * p.width + j)];
      penalty += w * w;
    }
  }
  return loss + 0.5 * p.l2 * penalty;
}

// Fills the gradient and Hessian of the objective at theta.
void GradientAndHessian(const Problem& p, const std::vector<double>& theta,
                        std::vector<double>& grad, linalg::Matrix& hess) {
  const std::int64_t size = p.outputs * p.width;
  std::fill(grad.begin(), grad.end(), 0.0);
  hess = linalg::Matrix(size, size);
  std::vector<double> probs;
  std::vector<double> residual(static_cast<std::size_t>(p.outputs));
  std::vector<double> curvature(static_cast<std::size_t>(p.outputs * p.outputs));
  for (std::int64_t i = 0; i < p.x->rows(); ++i) {
    RowProbabilities(p, theta, i, probs);
    const std::int32_t label = (*p.y)[static_cast<std::size_t>(i)];
    for (std::int64_t o = 0; o < p.outputs; ++o) {
      // Binary uses the class-1 probability; softmax uses class o.
      const std::int64_t k = p.outputs == 1 ? 1 : o;
      const double pk = probs[static_cast<std::size_t>(k)];
      residual[static_cast<std::size_t>(o)] = pk - (label == k ? 1.0 : 0.0);
      for (std::int64_t o2 = 0; o2 < p.outputs; ++o2) {
        const std::int64_t k2 = p.outputs == 1 ? 1 : o2;
        curvature[static_cast<std::size_t>(o * p.outputs + o2)] =
            (k == k2 ? pk : 0.0) - pk * probs[static_cast<std::size_t>(k2)];
      }
    }
    for (std::int64_t o = 0; o < p.outputs; ++o) {
      for (std::int64_t j = 0; j < p.width; ++j) {
        const double xj = p.Input(i, j);
        if (xj == 0) continue;
        grad[static_cast<std::size_t>(o * p.width + j)] +=
            residual[static_cast<std::size_t>(o)] * xj;
        for (std::int64_t o2 = 0; o2 < p.outputs; ++o2) {
          const double a = curvature[static_cast<std::size_t>(o * p.outputs + o2)] * xj;
          for (std::int64_t j2 = 0; j2 < p.width; ++j2) {
            hess(o * p.width + j, o2 * p.width + j2) += a * p.Input(i, j2);
          }
        }
      }
    }
  }
  for (std::int64_t o = 0; o < p.outputs; ++o) {
    for (std::int64_t j = 0; j < p.width; ++j) {
      const std::int64_t at = o * p.width + j;
      if (j + 1 < p.width) {
        grad[static_cast<std::size_t>(at)] += p.l2 * theta[static_cast<std::size_t>(at)];
        hess(at, at) += p.l2;
      }
      // Keeps the system positive definite: the bias of a softmax is only
      // determined up to a constant, and without an intercept its rows are 0.
      hess(at, at) += 1e-8;
    }
  }
}

}  // namespace

Status LogisticRegression::Fit(const Tensor& x, const Tensor& y) {
  RML_CHECK(options_.c > 0, "C must be positive");
  const linalg::Matrix features = internal::Features(x);
  const std::vector<std::int32_t> labels = internal::ClassLabels(y, features.rows());
  const int k = internal::NumClasses(labels);
  if (k < 2) return InvalidArgumentError("logistic regression needs at least two classes");

  const std::int64_t d = features.cols();
  Problem p{&features, &labels, k == 2 ? 1 : k, d + 1, 1 / options_.c, options_.fit_intercept};
  const std::int64_t size = p.outputs * p.width;
  std::vector<double> theta(static_cast<std::size_t>(size));
  std::vector<double> grad(static_cast<std::size_t>(size));
  std::vector<double> trial(theta.size());
  linalg::Matrix hess;
  double objective = Objective(p, theta);
  bool converged = false;
  for (iterations_ = 0; iterations_ < options_.max_iterations; ++iterations_) {
    GradientAndHessian(p, theta, grad, hess);
    double largest = 0;
    for (double g : grad) largest = std::max(largest, std::abs(g));
    if (largest < options_.tolerance) {
      converged = true;
      break;
    }
    Expected<linalg::Matrix> l = linalg::CholeskyFactor(hess);
    if (!l.has_value())
      return InternalError("logistic regression Hessian is not positive definite");
    linalg::Matrix g(size, 1);
    for (std::int64_t i = 0; i < size; ++i) g(i, 0) = grad[static_cast<std::size_t>(i)];
    const linalg::Matrix step = linalg::CholeskySolve(*l, g);
    double decrease = 0;
    for (std::int64_t i = 0; i < size; ++i) decrease += step(i, 0) * g(i, 0);
    // Armijo backtracking: halve until the objective drops by a fraction of
    // what the local quadratic model predicts.
    double t = 1;
    double next = objective;
    for (int halvings = 0; halvings < 50; ++halvings, t *= 0.5) {
      for (std::size_t i = 0; i < theta.size(); ++i) {
        trial[i] = theta[i] - t * step(static_cast<std::int64_t>(i), 0);
      }
      next = Objective(p, trial);
      if (next <= objective - 1e-4 * t * decrease) break;
    }
    if (!(next < objective)) {
      // No further progress is possible in double precision.
      converged = true;
      break;
    }
    theta.swap(trial);
    objective = next;
  }
  if (!converged)
    return InternalError("logistic regression did not converge; raise max_iterations");

  num_classes_ = k;
  coef_ = Tensor::Empty(Shape{p.outputs, d});
  intercept_ = Tensor::Empty(Shape{p.outputs});
  for (std::int64_t o = 0; o < p.outputs; ++o) {
    for (std::int64_t j = 0; j < d; ++j) {
      coef_.data<float>()[o * d + j] =
          static_cast<float>(theta[static_cast<std::size_t>(o * p.width + j)]);
    }
    intercept_.data<float>()[o] =
        static_cast<float>(theta[static_cast<std::size_t>(o * p.width + d)]);
  }
  return OkStatus();
}

Tensor LogisticRegression::PredictProba(const Tensor& x) const {
  RML_CHECK(coef_.defined(), "PredictProba called before Fit");
  const std::int64_t d = coef_.dim(1);
  const linalg::Matrix features = internal::Features(x, d);
  const std::int64_t outputs = coef_.dim(0);
  const std::int64_t n = features.rows();
  const float* w = coef_.data<float>();
  const float* b = intercept_.data<float>();
  Tensor probs = Tensor::Empty(Shape{n, num_classes_});
  float* out = probs.data<float>();
  std::vector<double> z(static_cast<std::size_t>(outputs));
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t o = 0; o < outputs; ++o) {
      double s = b[o];
      for (std::int64_t j = 0; j < d; ++j) s += w[o * d + j] * features(i, j);
      z[static_cast<std::size_t>(o)] = s;
    }
    float* row = out + i * num_classes_;
    if (outputs == 1) {
      const double p1 = 1 / (1 + std::exp(-z[0]));
      row[0] = static_cast<float>(1 - p1);
      row[1] = static_cast<float>(p1);
      continue;
    }
    const double top = *std::max_element(z.begin(), z.end());
    double total = 0;
    for (double& v : z) total += v = std::exp(v - top);
    for (std::int64_t k = 0; k < outputs; ++k) {
      row[k] = static_cast<float>(z[static_cast<std::size_t>(k)] / total);
    }
  }
  return probs;
}

Tensor LogisticRegression::Predict(const Tensor& x) const {
  const Tensor probs = PredictProba(x);
  linalg::Matrix m = linalg::Matrix::FromTensor(probs);
  return internal::ArgMaxRows(m);
}

}  // namespace rml::classical
