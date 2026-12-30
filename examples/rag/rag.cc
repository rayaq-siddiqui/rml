#include "examples/rag/rag.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/ops.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/data/dataset.h"
#include "rml/losses/classification.h"
#include "rml/nn/embedding.h"
#include "rml/nn/linear.h"
#include "rml/nn/normalization.h"
#include "rml/nn/transformer.h"
#include "rml/optim/adam.h"
#include "rml/optim/schedule.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"
#include "rml/retrieval/similarity.h"

namespace rml::examples {

using autograd::Variable;

namespace {

std::int64_t SequenceLength(const RagOptions& options) {
  return options.top_k * kRagPassageLength + 2;
}

}  // namespace

KnowledgeBase::KnowledgeBase(std::vector<std::int32_t> values, const Tensor& embeddings)
    : values_(std::move(values)),
      embeddings_(embeddings),
      index_(embeddings.shape()[1], retrieval::Metric::kCosine) {
  RML_CHECK(static_cast<std::int64_t>(values_.size()) == kRagEntities &&
                embeddings.shape()[0] == kRagEntities,
            "one value and one embedding per entity");
  for (const std::int32_t v : values_) RML_CHECK(v >= 0 && v < kRagValues, "value out of range");
  const Status status = index_.Add(embeddings);
  RML_CHECK(status.ok(), status.message());
}

std::int32_t KnowledgeBase::value(std::int32_t entity) const {
  return values_[static_cast<std::size_t>(entity)];
}

std::vector<std::vector<std::int32_t>> KnowledgeBase::Retrieve(const Tensor& queries,
                                                               std::int64_t k) const {
  // Dereferencing checks that the search succeeded.
  const auto results = index_.Search(queries, k);
  std::vector<std::vector<std::int32_t>> entities;
  for (const auto& neighbors : *results) {
    std::vector<std::int32_t>& row = entities.emplace_back();
    for (const retrieval::Neighbor& n : neighbors) row.push_back(static_cast<std::int32_t>(n.id));
  }
  return entities;
}

RagExamples MakeRagExamples(const KnowledgeBase& knowledge,
                            const std::vector<std::int32_t>& entities, std::int64_t n,
                            const RagOptions& options, RagContext context, std::uint64_t seed) {
  RML_CHECK(!entities.empty() && n > 0, "need entities and questions");
  random::Generator gen(seed, /*stream=*/40);
  const std::int64_t dim = knowledge.embeddings().shape()[1];
  const std::int64_t length = SequenceLength(options);
  RagExamples examples{.tokens = Tensor::Empty(Shape{n, length}, DType::kI32),
                       .targets = Tensor::Full(Shape{n, length}, kRagIgnoreTarget, DType::kI32),
                       .entities = {},
                       .retrieved = {}};

  Tensor queries = random::Normal(Shape{n, dim}, gen, 0, options.query_noise);
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int32_t entity = entities[gen.UniformInt(entities.size())];
    examples.entities.push_back(entity);
    for (std::int64_t j = 0; j < dim; ++j) {
      queries.data<float>()[i * dim + j] += knowledge.embeddings().At<float>({entity, j});
    }
  }
  const std::vector<std::vector<std::int32_t>> retrieved =
      knowledge.Retrieve(queries, options.top_k);

  for (std::int64_t i = 0; i < n; ++i) {
    std::vector<std::int32_t> passages = retrieved[static_cast<std::size_t>(i)];
    const std::int32_t entity = examples.entities[static_cast<std::size_t>(i)];
    examples.retrieved.push_back(std::find(passages.begin(), passages.end(), entity) !=
                                 passages.end());
    // Retrieval order would let the reader copy the first passage, which is
    // right most of the time; shuffled, it has to match the entity.
    for (std::size_t p = passages.size(); p > 1; --p) {
      std::swap(passages[p - 1], passages[gen.UniformInt(p)]);
    }
    std::vector<std::int32_t> values(passages.size());
    std::int32_t answer = knowledge.value(entity);
    for (std::size_t p = 0; p < passages.size(); ++p) {
      values[p] = context == RagContext::kRetrievedFreshValues
                      ? static_cast<std::int32_t>(gen.UniformInt(kRagValues))
                      : knowledge.value(passages[p]);
      if (passages[p] == entity) answer = values[p];
    }
    if (context == RagContext::kRetrievedFreshValues && !examples.retrieved.back()) {
      answer = static_cast<std::int32_t>(gen.UniformInt(kRagValues));
    }
    std::int32_t* row = examples.tokens.data<std::int32_t>() + i * length;
    const bool blank = context == RagContext::kBlank;
    for (std::size_t p = 0; p < passages.size(); ++p) {
      std::int32_t* passage = row + p * kRagPassageLength;
      passage[0] = blank ? kRagBlankToken : passages[p];
      passage[1] = blank ? kRagBlankToken : kRagIsToken;
      passage[2] = blank ? kRagBlankToken : ValueToken(values[p]);
    }
    row[length - 2] = kRagQuestionToken;
    row[length - 1] = entity;
    examples.targets.data<std::int32_t>()[i * length + length - 1] = ValueToken(answer);
  }
  return examples;
}

RagReader::RagReader(const RagOptions& options, random::Generator& gen)
    : length_(SequenceLength(options)) {
  const std::int64_t d = options.embed_dim;
  token_embedding_ =
      RegisterModule("token_embedding", std::make_shared<nn::Embedding>(kRagVocab, d, gen, 0.02f));
  position_embedding_ =
      RegisterParameter("position_embedding", random::Normal(Shape{length_, d}, gen, 0, 0.02f));
  for (std::int64_t i = 0; i < options.num_layers; ++i) {
    blocks_.push_back(RegisterModule(
        "block" + std::to_string(i),
        std::make_shared<nn::TransformerBlock>(d, options.num_heads, gen,
                                               nn::TransformerBlockOptions{.causal = true})));
  }
  final_norm_ = RegisterModule("final_norm", std::make_shared<nn::LayerNorm>(d));
  head_ = RegisterModule("head", std::make_shared<nn::Linear>(d, kRagVocab, gen));
}

Variable RagReader::Forward(const Tensor& tokens) {
  RML_CHECK(tokens.rank() == 2 && tokens.shape()[1] == length_, "tokens must be [n, length]");
  Variable x = autograd::Add(token_embedding_->Forward(tokens), position_embedding_);
  for (const auto& block : blocks_) x = block->Forward(x);
  return head_->Forward(final_norm_->Forward(x));
}

namespace {

std::vector<float> Train(RagReader& model, const RagExamples& train, const RagOptions& options) {
  optim::AdamW optimizer(model.Parameters(), {.lr = options.lr});
  data::TensorDataset dataset({train.tokens, train.targets});
  data::DataLoader loader(dataset, {.batch_size = options.batch_size, .seed = options.seed});
  const std::int64_t total_steps = options.epochs * loader.num_batches();
  std::int64_t step = 0;
  std::vector<float> epoch_loss;
  std::vector<Tensor> batch;
  for (std::int64_t epoch = 0; epoch < options.epochs; ++epoch) {
    loader.StartEpoch(epoch);
    double loss_sum = 0;
    std::int64_t batches = 0;
    while (loader.Next(batch)) {
      optimizer.set_lr(optim::WarmupCosine(step++, options.lr, total_steps / 20, total_steps));
      optimizer.ZeroGrad();
      const Variable loss = losses::CrossEntropyWithLogits(model.Forward(batch[0]), batch[1],
                                                           {.ignore_index = kRagIgnoreTarget});
      loss.Backward();
      optimizer.Step();
      loss_sum += loss.Item();
      ++batches;
    }
    epoch_loss.push_back(static_cast<float>(loss_sum / static_cast<double>(batches)));
  }
  return epoch_loss;
}

// The value token predicted at the last position of each row.
std::vector<std::int32_t> Answers(RagReader& model, const Tensor& tokens) {
  autograd::NoGradGuard no_grad;
  const Tensor predicted = ArgMax(model.Forward(tokens).value(), -1);
  const std::int64_t n = tokens.shape()[0];
  const std::int64_t length = tokens.shape()[1];
  std::vector<std::int32_t> answers;
  for (std::int64_t i = 0; i < n; ++i) {
    answers.push_back(predicted.data<std::int64_t>()[i * length + length - 1]);
  }
  return answers;
}

float Accuracy(const std::vector<std::int32_t>& answers, const RagExamples& examples) {
  const std::int64_t length = examples.tokens.shape()[1];
  std::int64_t correct = 0;
  for (std::size_t i = 0; i < answers.size(); ++i) {
    correct +=
        answers[i] ==
        examples.targets.data<std::int32_t>()[static_cast<std::int64_t>(i) * length + length - 1];
  }
  return static_cast<float>(correct) / static_cast<float>(answers.size());
}

}  // namespace

RagResult CompareRagAndClosedBook(const RagOptions& options) {
  RML_CHECK(options.trained_entities > 0 && options.trained_entities < kRagEntities,
            "some entities must be trained and some held out");
  random::Generator gen(options.seed, /*stream=*/41);
  const Tensor embeddings = random::Normal(Shape{kRagEntities, options.embedding_dim}, gen);
  std::vector<std::int32_t> values(kRagEntities);
  for (std::int32_t& v : values) v = static_cast<std::int32_t>(gen.UniformInt(kRagValues));
  std::vector<std::int32_t> updated_values = values;
  for (std::int32_t e = 0; e < options.trained_entities; ++e) {
    // A different value, so following the edit and remembering the old
    // fact can't both be right.
    const auto shift = static_cast<std::int32_t>(1 + gen.UniformInt(kRagValues - 1));
    updated_values[static_cast<std::size_t>(e)] =
        (values[static_cast<std::size_t>(e)] + shift) % kRagValues;
  }
  const KnowledgeBase knowledge(values, embeddings);
  const KnowledgeBase updated(updated_values, embeddings);

  std::vector<std::int32_t> trained(static_cast<std::size_t>(options.trained_entities));
  std::iota(trained.begin(), trained.end(), 0);
  std::vector<std::int32_t> held_out(
      static_cast<std::size_t>(kRagEntities - options.trained_entities));
  std::iota(held_out.begin(), held_out.end(), options.trained_entities);

  std::vector<std::int32_t> all(kRagEntities);
  std::iota(all.begin(), all.end(), 0);

  const std::uint64_t s = options.seed * 8;
  RagResult result;
  for (const bool closed_book : {false, true}) {
    random::Generator init(options.seed, /*stream=*/42);
    RagReader model(options, init);
    result.parameters = model.NumParameters();
    const RagContext context = closed_book ? RagContext::kBlank : RagContext::kRetrieved;
    // The reader's questions cover every entity, but with fresh values none
    // of the knowledge base's facts is in its training data.
    const RagExamples train = closed_book
                                  ? MakeRagExamples(knowledge, trained, options.train_size, options,
                                                    RagContext::kBlank, s)
                                  : MakeRagExamples(knowledge, all, options.train_size, options,
                                                    RagContext::kRetrievedFreshValues, s);
    const RagExamples seen =
        MakeRagExamples(knowledge, trained, options.test_size, options, context, s + 1);
    const RagExamples unseen =
        MakeRagExamples(knowledge, held_out, options.test_size, options, context, s + 2);
    const RagExamples edited =
        MakeRagExamples(updated, trained, options.test_size, options, context, s + 3);
    (closed_book ? result.closed_book_loss : result.rag_loss) = Train(model, train, options);
    const std::vector<std::int32_t> edited_answers = Answers(model, edited.tokens);
    const RagAccuracy accuracy{.seen = Accuracy(Answers(model, seen.tokens), seen),
                               .unseen = Accuracy(Answers(model, unseen.tokens), unseen),
                               .updated = Accuracy(edited_answers, edited)};
    if (closed_book) {
      result.closed_book = accuracy;
      std::int64_t stale = 0;
      for (std::size_t i = 0; i < edited_answers.size(); ++i) {
        stale += edited_answers[i] == ValueToken(knowledge.value(edited.entities[i]));
      }
      result.closed_book_stale =
          static_cast<float>(stale) / static_cast<float>(edited_answers.size());
    } else {
      result.rag = accuracy;
      const std::int64_t found = std::count(seen.retrieved.begin(), seen.retrieved.end(), true) +
                                 std::count(unseen.retrieved.begin(), unseen.retrieved.end(), true);
      result.recall = static_cast<float>(found) / static_cast<float>(2 * options.test_size);
    }
  }
  return result;
}

}  // namespace rml::examples
