#ifndef RML_CLASSICAL_GRADIENT_BOOSTING_H_
#define RML_CLASSICAL_GRADIENT_BOOSTING_H_

// Histogram gradient-boosted trees.
// https://rayaq.ca/ml-models/gradient-boosting
//
// Boosting builds an additive model F(x) = F_0 + sum_t lr * f_t(x), where
// each small tree f_t fits the residual error of the trees before it. With a
// differentiable loss L(y, F) "residual" means the negative gradient: every
// round computes, per sample, g = dL/dF and h = d2L/dF2 at the current F and
// fits a tree to them. A leaf holding samples with gradient sum G and
// hessian sum H takes the Newton step -G / (H + l2), and splitting a leaf
// into L and R lowers the second-order loss estimate by
//   gain = G_L^2 / (H_L + l2) + G_R^2 / (H_R + l2) - G^2 / (H + l2)
// (up to a factor 1/2). Squared error has g = F - y and h = 1; log loss has
// g = p - y and h = p (1 - p), with one tree per class per round under
// softmax.
//
// Two tricks from LightGBM make this fast. Every feature is first bucketed
// into at most 255 quantile bins, so finding a split means sweeping a
// per-bin histogram of (G, H, count) instead of sorting samples; and only
// the smaller child's histogram is built after a split, since the larger
// one is the parent's minus it. Trees grow best-first: the leaf whose best
// split has the largest gain is split next, up to max_leaf_nodes leaves.

#include <cstdint>
#include <vector>

#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/linalg/matrix.h"

namespace rml::classical {

struct GradientBoostingOptions {
  int max_iterations = 100;
  double learning_rate = 0.1;
  int max_leaf_nodes = 31;
  int max_depth = -1;  // -1: unlimited
  int min_samples_leaf = 20;
  double l2 = 0;
  int max_bins = 255;  // at most 256
};

namespace internal {

// Per-feature bin thresholds: a value v of feature j falls in bin b when
// thresholds[j][b - 1] < v <= thresholds[j][b], so feature j has
// thresholds[j].size() + 1 bins.
struct BinMapper {
  std::vector<std::vector<double>> thresholds;

  int NumBins(std::int64_t feature) const;
  std::uint8_t Bin(std::int64_t feature, double value) const;
};

// Midpoints between distinct values when there are at most `max_bins` of
// them, quantiles of the column otherwise.
BinMapper FitBinMapper(const linalg::Matrix& x, int max_bins);

struct BoostedNode {
  std::int32_t feature = -1;  // -1 marks a leaf
  double threshold = 0;       // x <= threshold goes left
  std::int32_t left = -1;
  std::int32_t right = -1;
  double value = 0;  // leaf output, already scaled by the learning rate
};

struct BoostedTree {
  std::vector<BoostedNode> nodes;

  double Predict(const linalg::Matrix& x, std::int64_t row) const;
  int num_leaves() const;
};

enum class BoostingLoss { kSquaredError, kLogLoss };

// The boosting loop shared by the regressor and the classifier. Raw scores
// have one column per tree in a round: 1 for regression and binary
// classification, K for K > 2 classes.
class Booster {
 public:
  Booster(const GradientBoostingOptions& options, BoostingLoss loss)
      : options_(options), loss_(loss) {}

  // `y` holds targets, or class labels 0..num_classes-1 for log loss.
  Status Fit(const linalg::Matrix& x, const std::vector<double>& y, int num_classes);
  // [m, columns] raw scores F(x).
  linalg::Matrix RawPredict(const linalg::Matrix& x) const;

  std::int64_t num_features() const { return static_cast<std::int64_t>(bins_.thresholds.size()); }
  const std::vector<double>& train_loss() const { return train_loss_; }
  const std::vector<std::vector<BoostedTree>>& trees() const { return trees_; }

 private:
  GradientBoostingOptions options_;
  BoostingLoss loss_;
  BinMapper bins_;
  std::vector<double> baseline_;
  std::vector<std::vector<BoostedTree>> trees_;  // [round][column]
  std::vector<double> train_loss_;
};

}  // namespace internal

class GradientBoostingRegressor {
 public:
  using Options = GradientBoostingOptions;

  GradientBoostingRegressor() : GradientBoostingRegressor(Options()) {}
  explicit GradientBoostingRegressor(const Options& options)
      : booster_(options, internal::BoostingLoss::kSquaredError) {}

  // x is f32 [n, d], y f32 [n]. Minimizes half the squared error.
  Status Fit(const Tensor& x, const Tensor& y);
  Tensor Predict(const Tensor& x) const;

  // Mean half squared error on the training set after each round.
  const std::vector<double>& train_loss() const { return booster_.train_loss(); }
  const internal::Booster& booster() const { return booster_; }

 private:
  internal::Booster booster_;
};

class GradientBoostingClassifier {
 public:
  using Options = GradientBoostingOptions;

  GradientBoostingClassifier() : GradientBoostingClassifier(Options()) {}
  explicit GradientBoostingClassifier(const Options& options)
      : booster_(options, internal::BoostingLoss::kLogLoss) {}

  // x is f32 [n, d], y i32 [n] with at least two classes. Minimizes log loss:
  // sigmoid for two classes, softmax otherwise.
  Status Fit(const Tensor& x, const Tensor& y);
  Tensor PredictProba(const Tensor& x) const;
  Tensor Predict(const Tensor& x) const;

  int num_classes() const { return num_classes_; }
  // Mean log loss on the training set after each round.
  const std::vector<double>& train_loss() const { return booster_.train_loss(); }
  const internal::Booster& booster() const { return booster_; }

 private:
  internal::Booster booster_;
  int num_classes_ = 0;
};

}  // namespace rml::classical

#endif  // RML_CLASSICAL_GRADIENT_BOOSTING_H_
