#include "rml/classical/gradient_boosting.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "rml/classical/common.h"
#include "rml/core/check.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/core/thread_pool.h"
#include "rml/linalg/matrix.h"

namespace rml::classical {
namespace internal {

int BinMapper::NumBins(std::int64_t feature) const {
  return static_cast<int>(thresholds[static_cast<std::size_t>(feature)].size()) + 1;
}

std::uint8_t BinMapper::Bin(std::int64_t feature, double value) const {
  const std::vector<double>& t = thresholds[static_cast<std::size_t>(feature)];
  return static_cast<std::uint8_t>(std::lower_bound(t.begin(), t.end(), value) - t.begin());
}

BinMapper FitBinMapper(const linalg::Matrix& x, int max_bins) {
  RML_CHECK(max_bins >= 2 && max_bins <= 256, "max_bins must be in [2, 256]");
  BinMapper mapper;
  mapper.thresholds.resize(static_cast<std::size_t>(x.cols()));
  std::vector<double> column(static_cast<std::size_t>(x.rows()));
  for (std::int64_t j = 0; j < x.cols(); ++j) {
    for (std::int64_t i = 0; i < x.rows(); ++i) column[static_cast<std::size_t>(i)] = x(i, j);
    std::sort(column.begin(), column.end());
    std::vector<double> distinct(column);
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    std::vector<double>& t = mapper.thresholds[static_cast<std::size_t>(j)];
    if (std::ssize(distinct) <= max_bins) {
      for (std::size_t b = 0; b + 1 < distinct.size(); ++b) {
        t.push_back(distinct[b] + (distinct[b + 1] - distinct[b]) / 2);
      }
    } else {
      const auto last = static_cast<double>(column.size() - 1);
      for (int b = 1; b < max_bins; ++b) {
        const double v = column[static_cast<std::size_t>(std::lround(last * b / max_bins))];
        // The largest value must stay above every threshold, or the top bin is empty.
        if ((t.empty() || v > t.back()) && v < distinct.back()) t.push_back(v);
      }
    }
  }
  return mapper;
}

double BoostedTree::Predict(const linalg::Matrix& x, std::int64_t row) const {
  const BoostedNode* node = &nodes[0];
  while (node->feature >= 0) {
    const std::int32_t next = x(row, node->feature) <= node->threshold ? node->left : node->right;
    node = &nodes[static_cast<std::size_t>(next)];
  }
  return node->value;
}

int BoostedTree::num_leaves() const {
  int leaves = 0;
  for (const BoostedNode& node : nodes) leaves += node.feature < 0 ? 1 : 0;
  return leaves;
}

namespace {

constexpr double kMinChildHessian = 1e-3;

struct BinStats {
  double g = 0;
  double h = 0;
  std::int64_t count = 0;
};

struct SplitInfo {
  double gain = 0;  // only splits with positive gain are taken
  std::int32_t feature = -1;
  int bin = 0;  // bins <= bin go left
};

// One leaf of the tree being grown, with what it needs to be split later.
struct GrowingLeaf {
  std::int32_t node = 0;
  std::vector<std::int64_t> rows;
  std::vector<BinStats> histogram;  // all features, back to back
  BinStats total;
  int depth = 0;
  SplitInfo split;
};

// Bins stored feature-major, so building one feature's histogram reads one
// contiguous column.
class BinnedData {
 public:
  BinnedData(const linalg::Matrix& x, const BinMapper& mapper)
      : n_(x.rows()), bins_(static_cast<std::size_t>(x.rows() * x.cols())) {
    std::int64_t offset = 0;
    for (std::int64_t j = 0; j < x.cols(); ++j) {
      offsets_.push_back(offset);
      offset += mapper.NumBins(j);
      for (std::int64_t i = 0; i < n_; ++i) {
        bins_[static_cast<std::size_t>(j * n_ + i)] = mapper.Bin(j, x(i, j));
      }
    }
    offsets_.push_back(offset);
  }

  std::int64_t num_features() const { return static_cast<std::int64_t>(offsets_.size()) - 1; }
  std::uint8_t bin(std::int64_t feature, std::int64_t row) const {
    return bins_[static_cast<std::size_t>(feature * n_ + row)];
  }
  // Where feature j's bins start in a histogram, and the total length.
  std::int64_t offset(std::int64_t feature) const {
    return offsets_[static_cast<std::size_t>(feature)];
  }
  std::int64_t histogram_size() const { return offsets_.back(); }

 private:
  std::int64_t n_;
  std::vector<std::uint8_t> bins_;
  std::vector<std::int64_t> offsets_;
};

class HistogramTreeGrower {
 public:
  HistogramTreeGrower(const BinnedData& data, const BinMapper& mapper,
                      const GradientBoostingOptions& options, const std::vector<double>& g,
                      const std::vector<double>& h)
      : data_(data), mapper_(mapper), options_(options), g_(g), h_(h) {}

  // Grows a tree over every row and adds its output into raw[row * stride + column].
  BoostedTree Grow(std::vector<double>& raw, std::int64_t stride, std::int64_t column) {
    GrowingLeaf root;
    root.rows.resize(g_.size());
    for (std::size_t i = 0; i < root.rows.size(); ++i) root.rows[i] = static_cast<std::int64_t>(i);
    root.histogram = BuildHistogram(root.rows);
    for (std::int64_t b = 0; b < data_.offset(1); ++b) {
      const BinStats& s = root.histogram[static_cast<std::size_t>(b)];
      root.total.g += s.g;
      root.total.h += s.h;
      root.total.count += s.count;
    }
    tree_.nodes.emplace_back();
    FindSplit(root);
    std::vector<GrowingLeaf> leaves;
    leaves.push_back(std::move(root));

    while (std::ssize(leaves) < options_.max_leaf_nodes) {
      auto best = std::max_element(leaves.begin(), leaves.end(), [](const auto& a, const auto& b) {
        return a.split.gain < b.split.gain;
      });
      if (best->split.feature < 0) break;
      GrowingLeaf parent = std::move(*best);
      leaves.erase(best);
      auto [left, right] = SplitLeaf(std::move(parent));
      leaves.push_back(std::move(left));
      leaves.push_back(std::move(right));
    }
    for (const GrowingLeaf& leaf : leaves) {
      const double value = -options_.learning_rate * leaf.total.g / (leaf.total.h + options_.l2);
      tree_.nodes[static_cast<std::size_t>(leaf.node)].value = value;
      for (std::int64_t row : leaf.rows)
        raw[static_cast<std::size_t>(row * stride + column)] += value;
    }
    return std::move(tree_);
  }

 private:
  std::vector<BinStats> BuildHistogram(const std::vector<std::int64_t>& rows) const {
    std::vector<BinStats> hist(static_cast<std::size_t>(data_.histogram_size()));
    ParallelFor(0, data_.num_features(), 1, [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t j = begin; j < end; ++j) {
        BinStats* feature_hist = hist.data() + data_.offset(j);
        for (std::int64_t row : rows) {
          BinStats& s = feature_hist[data_.bin(j, row)];
          s.g += g_[static_cast<std::size_t>(row)];
          s.h += h_[static_cast<std::size_t>(row)];
          ++s.count;
        }
      }
    });
    return hist;
  }

  double Score(const BinStats& s) const { return s.g * s.g / (s.h + options_.l2); }

  void FindSplit(GrowingLeaf& leaf) const {
    leaf.split = SplitInfo();
    const bool too_deep = options_.max_depth >= 0 && leaf.depth >= options_.max_depth;
    if (too_deep || leaf.total.count < 2 * options_.min_samples_leaf) return;
    const double parent_score = Score(leaf.total);
    for (std::int64_t j = 0; j < data_.num_features(); ++j) {
      const BinStats* hist = leaf.histogram.data() + data_.offset(j);
      BinStats left;
      for (int b = 0; b + 1 < mapper_.NumBins(j); ++b) {
        left.g += hist[b].g;
        left.h += hist[b].h;
        left.count += hist[b].count;
        const BinStats right{leaf.total.g - left.g, leaf.total.h - left.h,
                             leaf.total.count - left.count};
        if (left.count < options_.min_samples_leaf || right.count < options_.min_samples_leaf ||
            left.h < kMinChildHessian || right.h < kMinChildHessian) {
          continue;
        }
        const double gain = Score(left) + Score(right) - parent_score;
        if (gain > leaf.split.gain) leaf.split = {gain, static_cast<std::int32_t>(j), b};
      }
    }
  }

  std::pair<GrowingLeaf, GrowingLeaf> SplitLeaf(GrowingLeaf parent) {
    const SplitInfo split = parent.split;
    GrowingLeaf left;
    GrowingLeaf right;
    for (std::int64_t row : parent.rows) {
      (data_.bin(split.feature, row) <= split.bin ? left.rows : right.rows).push_back(row);
    }
    // Build the smaller child's histogram; the larger is the parent's minus it.
    GrowingLeaf& small = left.rows.size() <= right.rows.size() ? left : right;
    GrowingLeaf& large = &small == &left ? right : left;
    small.histogram = BuildHistogram(small.rows);
    large.histogram = std::move(parent.histogram);
    for (std::size_t b = 0; b < large.histogram.size(); ++b) {
      large.histogram[b].g -= small.histogram[b].g;
      large.histogram[b].h -= small.histogram[b].h;
      large.histogram[b].count -= small.histogram[b].count;
    }
    const std::int64_t offset = data_.offset(split.feature);
    for (GrowingLeaf* child : {&left, &right}) {
      child->total = BinStats();
      for (std::int64_t b = offset; b < data_.offset(split.feature + 1); ++b) {
        const BinStats& s = child->histogram[static_cast<std::size_t>(b)];
        child->total.g += s.g;
        child->total.h += s.h;
        child->total.count += s.count;
      }
      child->depth = parent.depth + 1;
      child->node = static_cast<std::int32_t>(tree_.nodes.size());
      tree_.nodes.emplace_back();
      FindSplit(*child);
    }
    BoostedNode& node = tree_.nodes[static_cast<std::size_t>(parent.node)];
    node.feature = split.feature;
    node.threshold = mapper_.thresholds[static_cast<std::size_t>(split.feature)]
                                       [static_cast<std::size_t>(split.bin)];
    node.left = left.node;
    node.right = right.node;
    return {std::move(left), std::move(right)};
  }

  const BinnedData& data_;
  const BinMapper& mapper_;
  const GradientBoostingOptions& options_;
  const std::vector<double>& g_;
  const std::vector<double>& h_;
  BoostedTree tree_;
};

double Sigmoid(double z) { return 1 / (1 + std::exp(-z)); }

// Softmax of row i of `raw` (stride k) into `p`.
void SoftmaxRow(const std::vector<double>& raw, std::int64_t i, std::int64_t k,
                std::vector<double>& p) {
  const double* r = raw.data() + i * k;
  const double top = *std::max_element(r, r + k);
  double total = 0;
  for (std::int64_t c = 0; c < k; ++c) {
    p[static_cast<std::size_t>(c)] = std::exp(r[c] - top);
    total += p[static_cast<std::size_t>(c)];
  }
  for (double& v : p) v /= total;
}

}  // namespace

Status Booster::Fit(const linalg::Matrix& x, const std::vector<double>& y, int num_classes) {
  RML_CHECK(options_.max_iterations >= 0 && options_.learning_rate > 0,
            "max_iterations must be >= 0 and learning_rate > 0");
  RML_CHECK(options_.max_leaf_nodes >= 2 && options_.min_samples_leaf >= 1 && options_.l2 >= 0,
            "max_leaf_nodes must be >= 2, min_samples_leaf >= 1 and l2 >= 0");
  const std::int64_t n = x.rows();
  const std::int64_t k = loss_ == BoostingLoss::kLogLoss && num_classes > 2 ? num_classes : 1;
  bins_ = FitBinMapper(x, options_.max_bins);
  const BinnedData data(x, bins_);

  baseline_.assign(static_cast<std::size_t>(k), 0);
  if (loss_ == BoostingLoss::kSquaredError) {
    for (double v : y) baseline_[0] += v;
    baseline_[0] /= static_cast<double>(n);
  } else {
    std::vector<double> prior(static_cast<std::size_t>(num_classes), 0);
    for (double v : y) prior[static_cast<std::size_t>(v)] += 1.0 / static_cast<double>(n);
    for (double& p : prior) p = std::clamp(p, 1e-15, 1 - 1e-15);
    if (k == 1) {
      baseline_[0] = std::log(prior[1] / prior[0]);
    } else {
      for (std::int64_t c = 0; c < k; ++c) {
        baseline_[static_cast<std::size_t>(c)] = std::log(prior[static_cast<std::size_t>(c)]);
      }
    }
  }
  std::vector<double> raw(static_cast<std::size_t>(n * k));
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t c = 0; c < k; ++c) {
      raw[static_cast<std::size_t>(i * k + c)] = baseline_[static_cast<std::size_t>(c)];
    }
  }

  trees_.clear();
  train_loss_.clear();
  std::vector<double> g(static_cast<std::size_t>(n * k));
  std::vector<double> h(static_cast<std::size_t>(n * k));
  std::vector<double> p(static_cast<std::size_t>(k));
  std::vector<double> column_g(static_cast<std::size_t>(n));
  std::vector<double> column_h(static_cast<std::size_t>(n));
  for (int round = 0; round < options_.max_iterations; ++round) {
    for (std::int64_t i = 0; i < n; ++i) {
      const auto ui = static_cast<std::size_t>(i);
      if (loss_ == BoostingLoss::kSquaredError) {
        g[ui] = raw[ui] - y[ui];
        h[ui] = 1;
      } else if (k == 1) {
        const double prob = Sigmoid(raw[ui]);
        g[ui] = prob - y[ui];
        h[ui] = prob * (1 - prob);
      } else {
        SoftmaxRow(raw, i, k, p);
        for (std::int64_t c = 0; c < k; ++c) {
          const double target = y[ui] == static_cast<double>(c) ? 1 : 0;
          const double pc = p[static_cast<std::size_t>(c)];
          g[static_cast<std::size_t>(i * k + c)] = pc - target;
          h[static_cast<std::size_t>(i * k + c)] = pc * (1 - pc);
        }
      }
    }
    std::vector<BoostedTree>& round_trees = trees_.emplace_back();
    for (std::int64_t c = 0; c < k; ++c) {
      for (std::int64_t i = 0; i < n; ++i) {
        column_g[static_cast<std::size_t>(i)] = g[static_cast<std::size_t>(i * k + c)];
        column_h[static_cast<std::size_t>(i)] = h[static_cast<std::size_t>(i * k + c)];
      }
      round_trees.push_back(
          HistogramTreeGrower(data, bins_, options_, column_g, column_h).Grow(raw, k, c));
    }

    double loss = 0;
    for (std::int64_t i = 0; i < n; ++i) {
      const auto ui = static_cast<std::size_t>(i);
      if (loss_ == BoostingLoss::kSquaredError) {
        loss += 0.5 * (raw[ui] - y[ui]) * (raw[ui] - y[ui]);
      } else if (k == 1) {
        // log(1 + e^z) - y z, written to stay finite for large |z|.
        const double z = raw[ui];
        loss += std::max(z, 0.0) + std::log1p(std::exp(-std::abs(z))) - y[ui] * z;
      } else {
        SoftmaxRow(raw, i, k, p);
        loss -= std::log(std::max(p[static_cast<std::size_t>(y[ui])], 1e-300));
      }
    }
    train_loss_.push_back(loss / static_cast<double>(n));
  }
  return OkStatus();
}

linalg::Matrix Booster::RawPredict(const linalg::Matrix& x) const {
  RML_CHECK(!baseline_.empty(), "Predict called before Fit");
  const auto k = static_cast<std::int64_t>(baseline_.size());
  linalg::Matrix raw(x.rows(), k);
  ParallelFor(0, x.rows(), 64, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t i = begin; i < end; ++i) {
      for (std::int64_t c = 0; c < k; ++c) {
        double score = baseline_[static_cast<std::size_t>(c)];
        for (const std::vector<BoostedTree>& round : trees_) {
          score += round[static_cast<std::size_t>(c)].Predict(x, i);
        }
        raw(i, c) = score;
      }
    }
  });
  return raw;
}

}  // namespace internal

Status GradientBoostingRegressor::Fit(const Tensor& x, const Tensor& y) {
  const linalg::Matrix data = internal::Features(x);
  return booster_.Fit(data, internal::Targets(y, data.rows()), 0);
}

Tensor GradientBoostingRegressor::Predict(const Tensor& x) const {
  const linalg::Matrix raw = booster_.RawPredict(internal::Features(x, booster_.num_features()));
  std::vector<double> out(raw.data(), raw.data() + raw.rows());
  return internal::VectorTensor(out);
}

Status GradientBoostingClassifier::Fit(const Tensor& x, const Tensor& y) {
  const linalg::Matrix data = internal::Features(x);
  const std::vector<std::int32_t> labels = internal::ClassLabels(y, data.rows());
  const int k = internal::NumClasses(labels);
  if (k < 2) return InvalidArgumentError("gradient boosting needs at least two classes");
  num_classes_ = k;
  return booster_.Fit(data, std::vector<double>(labels.begin(), labels.end()), k);
}

Tensor GradientBoostingClassifier::PredictProba(const Tensor& x) const {
  const linalg::Matrix raw = booster_.RawPredict(internal::Features(x, booster_.num_features()));
  const std::int64_t k = num_classes_;
  Tensor out = Tensor::Empty(Shape{raw.rows(), k});
  float* p = out.data<float>();
  for (std::int64_t i = 0; i < raw.rows(); ++i) {
    if (k == 2) {
      const double p1 = 1 / (1 + std::exp(-raw(i, 0)));
      p[i * 2] = static_cast<float>(1 - p1);
      p[i * 2 + 1] = static_cast<float>(p1);
      continue;
    }
    double top = raw(i, 0);
    for (std::int64_t c = 1; c < k; ++c) top = std::max(top, raw(i, c));
    double total = 0;
    for (std::int64_t c = 0; c < k; ++c) total += std::exp(raw(i, c) - top);
    for (std::int64_t c = 0; c < k; ++c) {
      p[i * k + c] = static_cast<float>(std::exp(raw(i, c) - top) / total);
    }
  }
  return out;
}

Tensor GradientBoostingClassifier::Predict(const Tensor& x) const {
  return internal::ArgMaxRows(linalg::Matrix::FromTensor(PredictProba(x)));
}

}  // namespace rml::classical
