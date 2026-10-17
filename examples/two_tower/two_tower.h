#ifndef EXAMPLES_TWO_TOWER_TWO_TOWER_H_
#define EXAMPLES_TWO_TOWER_TWO_TOWER_H_

// Two-tower retrieval: one network embeds the user, another the item, and
// the score is their dot product, so every item embedding can be computed
// ahead of time and served from a nearest-neighbour index.
// https://rayaq.ca/ml-models/two-tower-models
//
// Users and items are described only by feature vectors. Each user clicks
// items drawn from a softmax over the whole catalog of a hidden affinity
// (the dot product of two random nonlinear maps of the features) plus a
// popularity term that is also a function of the item's features, so a few
// items take a large share of the clicks. A fifth of the items never appear
// in training (cold start) and a fifth of the users are held out.
//
// The towers are trained on clicks with an in-batch softmax: for a batch of
// (user, clicked item) pairs, each user's clicked item is the positive and
// the other users' clicks are the negatives. Those negatives are drawn from
// the click distribution, not uniformly over the catalog, so popular items
// are pushed down more often than they should be; the softmax then learns
// affinity minus log popularity, which ranks niche items too high. The logQ
// correction (Yi et al., 2019) subtracts each negative's log sampling
// probability from its logit and recovers the full-catalog softmax.
//
// RESULTS (defaults, seed 0: 2000 users, 1000 items, 20 epochs; 20.7% of the
// training clicks land on the top 1% of items):
//
//   Retriever               Warm R@10   Cold R@10
//   True logits                 29.1%       50.5%
//   Popularity                  20.4%        9.0%
//   Two-tower, in-batch          7.7%       25.7%
//   Two-tower, logQ             27.7%       46.2%
//
// The logQ correction lifts warm recall from 7.7% to 27.7%, close to the
// true logits; without it the towers fall below popularity. The towers
// score cold items from their features alone and recover most of the
// oracle's cold recall. Seeds 1 to 3 agree (logQ 21.8% to 26.6% warm
// against 8.0% to 10.1% in-batch). An IVF index over the logQ item
// embeddings (32 lists, 8 probes) finds 79% to 95% of the exact top 10 over
// seeds 0 to 3 while scoring 10% to 24% of the items.

#include <cstdint>
#include <string>
#include <vector>

#include "rml/core/tensor.h"

namespace rml::examples {

struct ClickDataOptions {
  std::int64_t users = 2000;
  std::int64_t items = 1000;
  std::int64_t features = 8;  // For users and items alike.
  std::int64_t clicks_per_user = 10;
  float affinity_scale = 4;  // On the hidden affinity, a cosine.
  float popularity_scale = 1.5f;
  float cold_fraction = 0.2f;       // Of items: never clicked in training.
  float test_user_fraction = 0.2f;  // Of users.
  std::uint64_t seed = 0;
};

struct Click {
  std::int32_t user = 0;
  std::int32_t item = 0;
};

struct ClickData {
  Tensor user_features;  // f32 [users, features]
  Tensor item_features;  // f32 [items, features]
  // The true logit of user u clicking item i, f32 [users, items].
  Tensor true_logits;
  // Items with index >= first_cold_item are cold.
  std::int32_t first_cold_item = 0;
  std::vector<Click> train;  // Training users on warm items.
  std::vector<Click> test;   // Held-out users on every item.
};

ClickData MakeClicks(const ClickDataOptions& options);

struct TowerOptions {
  std::int64_t hidden = 64;
  std::int64_t embedding = 16;
  std::int64_t batch_size = 256;
  std::int64_t epochs = 20;
  float lr = 3e-3f;
  bool logq_correction = true;
  std::uint64_t seed = 0;
};

struct TwoTowerModel {
  // f32 [users, embedding] and [items, embedding], every row computed by its
  // tower from features alone.
  Tensor user_embeddings;
  Tensor item_embeddings;
  std::vector<float> epoch_loss;
};

TwoTowerModel TrainTwoTower(const ClickData& data, const TowerOptions& options);

// The fraction of held-out clicks whose item is among the k best-scored
// items for that user, ranked among the warm items for a warm click and
// among the cold items for a cold one; scores is f32 [users, items].
struct RecallAtK {
  float warm = 0;
  float cold = 0;
};
RecallAtK Recall(const ClickData& data, const Tensor& scores, std::int64_t k);

// scores = users x items dot products of the two embedding tables.
Tensor ScoreAll(const TwoTowerModel& model);

struct TwoTowerOptions {
  ClickDataOptions data;
  TowerOptions tower;
  std::int64_t k = 10;
  // Serving: an IVF index over all item embeddings.
  std::int64_t ivf_lists = 32;
  std::int64_t ivf_probes = 8;
};

struct RetrieverScore {
  std::string name;
  RecallAtK recall;
};

struct TwoTowerResult {
  std::int64_t train_clicks = 0;
  // Share of training clicks on the most popular 1% of items.
  float top_percent_share = 0;
  // The true logits (the ceiling), click counts, and the towers without
  // and with the logQ correction.
  std::vector<RetrieverScore> scores;
  // For the corrected towers: the overlap of the IVF top k with the exact
  // top k over all items, and the fraction of items it scored.
  float ivf_recall = 0;
  float ivf_scanned_fraction = 0;
};

TwoTowerResult CompareRetrievers(const TwoTowerOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_TWO_TOWER_TWO_TOWER_H_
