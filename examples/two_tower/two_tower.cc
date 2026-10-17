#include "examples/two_tower/two_tower.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <set>
#include <vector>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/status.h"
#include "rml/core/tensor.h"
#include "rml/losses/classification.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/optim/adam.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"
#include "rml/retrieval/ivf.h"
#include "rml/retrieval/similarity.h"

namespace rml::examples {
namespace {

using autograd::Variable;

constexpr std::int64_t kHiddenDim = 8;

// Unit-length tanh(W x) for every row of `features` [n, f], W a fixed random
// [kHiddenDim, f] map.
std::vector<float> HiddenEmbeddings(const Tensor& features, random::Generator& gen) {
  const std::int64_t n = features.shape()[0];
  const std::int64_t f = features.shape()[1];
  std::vector<float> w(static_cast<std::size_t>(kHiddenDim * f));
  const float scale = 2 / std::sqrt(static_cast<float>(f));
  for (float& v : w) v = scale * gen.NextNormal();
  std::vector<float> out(static_cast<std::size_t>(n * kHiddenDim));
  for (std::int64_t r = 0; r < n; ++r) {
    float norm = 0;
    float* row = out.data() + r * kHiddenDim;
    for (std::int64_t d = 0; d < kHiddenDim; ++d) {
      float z = 0;
      for (std::int64_t j = 0; j < f; ++j) {
        z += w[static_cast<std::size_t>(d * f + j)] * features.data<float>()[r * f + j];
      }
      row[d] = std::tanh(z);
      norm += row[d] * row[d];
    }
    for (std::int64_t d = 0; d < kHiddenDim; ++d) row[d] /= std::sqrt(norm) + 1e-6f;
  }
  return out;
}

class Tower : public nn::Module {
 public:
  Tower(std::int64_t in, std::int64_t hidden, std::int64_t out, random::Generator& gen)
      : first_(RegisterModule("first", std::make_shared<nn::Linear>(in, hidden, gen))),
        second_(RegisterModule("second", std::make_shared<nn::Linear>(hidden, out, gen))) {}

  Variable Forward(const Variable& x) {
    return second_->Forward(autograd::Relu(first_->Forward(x)));
  }

 private:
  std::shared_ptr<nn::Linear> first_;
  std::shared_ptr<nn::Linear> second_;
};

Tensor IndexTensor(const std::vector<std::int32_t>& indices) {
  return Tensor::FromValues<std::int32_t>(Shape{static_cast<std::int64_t>(indices.size())},
                                          indices);
}

}  // namespace

ClickData MakeClicks(const ClickDataOptions& options) {
  RML_CHECK(options.users > 1 && options.items > 1 && options.features > 0, "empty catalog");
  random::Generator gen(options.seed, /*stream=*/51);
  const std::int64_t f = options.features;
  ClickData data{.user_features = Tensor::Empty(Shape{options.users, f}),
                 .item_features = Tensor::Empty(Shape{options.items, f}),
                 .true_logits = Tensor::Empty(Shape{options.users, options.items}),
                 .first_cold_item = static_cast<std::int32_t>(
                     std::lround(static_cast<double>(options.items) * (1 - options.cold_fraction))),
                 .train = {},
                 .test = {}};
  for (Tensor* t : {&data.user_features, &data.item_features}) {
    for (std::int64_t i = 0; i < t->numel(); ++i) t->data<float>()[i] = gen.NextNormal();
  }
  const std::vector<float> user_hidden = HiddenEmbeddings(data.user_features, gen);
  const std::vector<float> item_hidden = HiddenEmbeddings(data.item_features, gen);

  const auto first_test_user = static_cast<std::int64_t>(
      std::lround(static_cast<double>(options.users) * (1 - options.test_user_fraction)));
  std::vector<double> cumulative(static_cast<std::size_t>(options.items));
  for (std::int64_t u = 0; u < options.users; ++u) {
    float* logits = data.true_logits.data<float>() + u * options.items;
    for (std::int64_t i = 0; i < options.items; ++i) {
      float affinity = 0;
      for (std::int64_t d = 0; d < kHiddenDim; ++d) {
        affinity += user_hidden[static_cast<std::size_t>(u * kHiddenDim + d)] *
                    item_hidden[static_cast<std::size_t>(i * kHiddenDim + d)];
      }
      logits[i] = options.affinity_scale * affinity +
                  options.popularity_scale * data.item_features.data<float>()[i * f];
    }
    const float top = *std::max_element(logits, logits + options.items);
    double total = 0;
    for (std::int64_t i = 0; i < options.items; ++i) {
      total += std::exp(static_cast<double>(logits[i] - top));
      cumulative[static_cast<std::size_t>(i)] = total;
    }
    for (std::int64_t c = 0; c < options.clicks_per_user; ++c) {
      const double draw = total * static_cast<double>(gen.NextFloat());
      const auto item = static_cast<std::int32_t>(std::min<std::ptrdiff_t>(
          std::upper_bound(cumulative.begin(), cumulative.end(), draw) - cumulative.begin(),
          options.items - 1));
      const Click click{.user = static_cast<std::int32_t>(u), .item = item};
      if (u >= first_test_user) {
        data.test.push_back(click);
      } else if (item < data.first_cold_item) {
        data.train.push_back(click);
      }
    }
  }
  RML_CHECK(!data.train.empty() && !data.test.empty(), "no training or test clicks");
  return data;
}

TwoTowerModel TrainTwoTower(const ClickData& data, const TowerOptions& options) {
  random::Generator gen(options.seed, /*stream=*/52);
  const std::int64_t f = data.user_features.shape()[1];
  Tower user_tower(f, options.hidden, options.embedding, gen);
  Tower item_tower(f, options.hidden, options.embedding, gen);
  std::vector<Variable> parameters = user_tower.Parameters();
  for (const Variable& p : item_tower.Parameters()) parameters.push_back(p);
  optim::AdamW optimizer(parameters, {.lr = options.lr, .weight_decay = 0});

  // Each item's probability of being drawn as an in-batch example.
  std::vector<double> click_share(static_cast<std::size_t>(data.item_features.shape()[0]));
  for (const Click& c : data.train) click_share[static_cast<std::size_t>(c.item)] += 1;
  for (double& share : click_share) share /= static_cast<double>(data.train.size());

  const Variable user_features(data.user_features);
  const Variable item_features(data.item_features);
  const auto num_clicks = static_cast<std::int64_t>(data.train.size());
  TwoTowerModel model;
  for (std::int64_t epoch = 0; epoch < options.epochs; ++epoch) {
    const std::vector<std::int64_t> order = random::Permutation(num_clicks, gen);
    double epoch_loss = 0;
    std::int64_t batches = 0;
    for (std::int64_t start = 0; start + 1 < num_clicks; start += options.batch_size) {
      const std::int64_t end = std::min(num_clicks, start + options.batch_size);
      std::vector<std::int32_t> users, items, targets;
      std::vector<float> log_share;
      for (std::int64_t b = start; b < end; ++b) {
        const Click& c = data.train[static_cast<std::size_t>(order[static_cast<std::size_t>(b)])];
        users.push_back(c.user);
        items.push_back(c.item);
        targets.push_back(static_cast<std::int32_t>(b - start));
        log_share.push_back(
            static_cast<float>(std::log(click_share[static_cast<std::size_t>(c.item)])));
      }
      const auto n = static_cast<std::int64_t>(users.size());
      optimizer.ZeroGrad();
      const Variable u =
          user_tower.Forward(autograd::IndexSelect(user_features, 0, IndexTensor(users)));
      const Variable v =
          item_tower.Forward(autograd::IndexSelect(item_features, 0, IndexTensor(items)));
      Variable logits = autograd::MatMul(u, autograd::Transpose(v, 0, 1));  // [n, n]
      if (options.logq_correction) {
        logits = logits - Variable(Tensor::FromValues<float>(Shape{1, n}, log_share));
      }
      const Variable loss = losses::CrossEntropyWithLogits(logits, IndexTensor(targets));
      loss.Backward();
      optimizer.Step();
      epoch_loss += loss.Item();
      ++batches;
    }
    model.epoch_loss.push_back(static_cast<float>(epoch_loss / static_cast<double>(batches)));
  }
  autograd::NoGradGuard no_grad;
  model.user_embeddings = user_tower.Forward(user_features).value();
  model.item_embeddings = item_tower.Forward(item_features).value();
  return model;
}

Tensor ScoreAll(const TwoTowerModel& model) {
  autograd::NoGradGuard no_grad;
  return autograd::MatMul(Variable(model.user_embeddings),
                          autograd::Transpose(Variable(model.item_embeddings), 0, 1))
      .value();
}

RecallAtK Recall(const ClickData& data, const Tensor& scores, std::int64_t k) {
  const std::int64_t items = scores.shape()[1];
  std::int64_t hits[2] = {0, 0}, clicks[2] = {0, 0};
  for (const Click& c : data.test) {
    const bool cold = c.item >= data.first_cold_item;
    const std::int64_t begin = cold ? data.first_cold_item : 0;
    const std::int64_t end = cold ? items : data.first_cold_item;
    const float* row = scores.data<float>() + static_cast<std::int64_t>(c.user) * items;
    const float target = row[c.item];
    // Ties go to the lower index, so equal scores rank as an arbitrary order.
    std::int64_t rank = 0;
    for (std::int64_t j = begin; j < end; ++j) {
      rank += row[j] > target || (row[j] == target && j < c.item);
    }
    hits[cold] += rank < k;
    ++clicks[cold];
  }
  auto rate = [](std::int64_t h, std::int64_t n) {
    return n > 0 ? static_cast<float>(h) / static_cast<float>(n) : 0.0f;
  };
  return {.warm = rate(hits[0], clicks[0]), .cold = rate(hits[1], clicks[1])};
}

TwoTowerResult CompareRetrievers(const TwoTowerOptions& options) {
  const ClickData data = MakeClicks(options.data);
  const std::int64_t users = options.data.users;
  const std::int64_t items = options.data.items;
  TwoTowerResult result{.train_clicks = static_cast<std::int64_t>(data.train.size()),
                        .top_percent_share = 0,
                        .scores = {},
                        .ivf_recall = 0,
                        .ivf_scanned_fraction = 0};

  std::vector<float> counts(static_cast<std::size_t>(items));
  for (const Click& c : data.train) counts[static_cast<std::size_t>(c.item)] += 1;
  std::vector<float> sorted = counts;
  std::sort(sorted.begin(), sorted.end(), std::greater<>());
  const auto top = static_cast<std::ptrdiff_t>(std::max<std::int64_t>(1, items / 100));
  result.top_percent_share = std::accumulate(sorted.begin(), sorted.begin() + top, 0.0f) /
                             static_cast<float>(data.train.size());
  Tensor popularity = Tensor::Empty(Shape{users, items});
  for (std::int64_t u = 0; u < users; ++u) {
    std::copy(counts.begin(), counts.end(), popularity.data<float>() + u * items);
  }

  result.scores.push_back({"true logits", Recall(data, data.true_logits, options.k)});
  result.scores.push_back({"popularity", Recall(data, popularity, options.k)});
  TowerOptions tower = options.tower;
  tower.logq_correction = false;
  result.scores.push_back(
      {"two-tower, in-batch", Recall(data, ScoreAll(TrainTwoTower(data, tower)), options.k)});
  tower.logq_correction = true;
  const TwoTowerModel model = TrainTwoTower(data, tower);
  const Tensor scores = ScoreAll(model);
  result.scores.push_back({"two-tower, logQ", Recall(data, scores, options.k)});

  // Serving: the test users' top k over the whole catalog from an IVF index,
  // against the exact top k of the same embeddings.
  const std::int64_t dim = options.tower.embedding;
  retrieval::IvfIndex index(dim, retrieval::Metric::kInnerProduct,
                            {.num_lists = options.ivf_lists,
                             .num_probes = options.ivf_probes,
                             .seed = options.data.seed});
  RML_CHECK(index.Train(model.item_embeddings).ok(), "IVF training failed");
  RML_CHECK(index.Add(model.item_embeddings).ok(), "IVF add failed");
  std::set<std::int32_t> test_user_set;
  for (const Click& c : data.test) test_user_set.insert(c.user);
  const std::vector<std::int32_t> test_users(test_user_set.begin(), test_user_set.end());
  const auto num_queries = static_cast<std::int64_t>(test_users.size());
  Tensor queries = Tensor::Empty(Shape{num_queries, dim});
  for (std::int64_t q = 0; q < num_queries; ++q) {
    std::copy_n(model.user_embeddings.data<float>() + test_users[static_cast<std::size_t>(q)] * dim,
                dim, queries.data<float>() + q * dim);
  }
  std::int64_t scanned = 0;
  Expected<retrieval::SearchResults> found = index.Search(queries, options.k, &scanned);
  RML_CHECK(found.has_value(), "IVF search failed");
  std::int64_t overlap = 0;
  std::vector<std::int64_t> exact(static_cast<std::size_t>(items));
  for (std::int64_t q = 0; q < num_queries; ++q) {
    const float* row = scores.data<float>() + test_users[static_cast<std::size_t>(q)] * items;
    std::iota(exact.begin(), exact.end(), 0);
    std::partial_sort(exact.begin(), exact.begin() + options.k, exact.end(),
                      [row](std::int64_t a, std::int64_t b) { return row[a] > row[b]; });
    for (const retrieval::Neighbor& n : (*found)[static_cast<std::size_t>(q)]) {
      overlap +=
          std::find(exact.begin(), exact.begin() + options.k, n.id) != exact.begin() + options.k;
    }
  }
  result.ivf_recall = static_cast<float>(overlap) / static_cast<float>(num_queries * options.k);
  result.ivf_scanned_fraction =
      static_cast<float>(scanned) / static_cast<float>(num_queries * items);
  return result;
}

}  // namespace rml::examples
