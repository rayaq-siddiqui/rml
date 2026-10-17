#ifndef EXAMPLES_RAG_RAG_H_
#define EXAMPLES_RAG_RAG_H_

// Retrieval-augmented generation: a dense retriever finds passages in a
// knowledge base and a small decoder reads them to answer a question, next to
// the same decoder answering closed-book from its weights alone.
// https://rayaq.ca/ml-models/retrieval-augmented-generation
//
// The knowledge base holds one fact per entity, "<entity> is <value>". Each
// entity has a fixed random embedding; a question about it embeds as that
// vector plus noise (a paraphrase the retriever has to see through), and
// cosine search over the passage embeddings returns the top k. The reader is
// a causal transformer over [passage 1 .. passage k, question, entity] that
// predicts the value at the last position; to answer it has to find the
// retrieved passage whose entity matches the question and copy its value.
// Trained on the fixed facts, though, the reader learns to ignore its context
// and memorise them, which is easier, so it is trained on questions whose
// passages give every entity a fresh random value: reading is then the only
// way to be right. The closed-book model is the same network with the
// passages blanked out, trained on the fixed facts, which it can only
// memorise.
//
// Three test sets separate the two. On facts both saw in training the two
// do about equally well. On entities held out of training, whose facts are
// only in the knowledge base, the closed-book model is at chance and the
// reader answers whenever retrieval found the passage. And after the
// knowledge base is edited to give trained entities new values, the reader
// follows the edit without retraining while the closed-book model keeps
// answering with what it memorised.
//
// With the defaults (65k parameters per model, recall@3 99.7%) the reader
// scores about 99% on all three sets for seeds 0 to 3. The closed-book model
// scores 100% on the seen facts, 0-14% on held-out entities (chance is 6.25%)
// and 0% on edited facts, answering with the pre-edit value every time. The
// reader's loss sits on a plateau near 0.9 (choosing among the k passage
// values without knowing which) until it learns to match the question's
// entity to a passage, the step that needs the most data: with half the
// questions some seeds are still on the plateau after ten epochs.

#include <cstdint>
#include <memory>
#include <vector>

#include "rml/autograd/variable.h"
#include "rml/core/tensor.h"
#include "rml/nn/embedding.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/nn/normalization.h"
#include "rml/nn/transformer.h"
#include "rml/random/philox.h"
#include "rml/retrieval/similarity.h"

namespace rml::examples {

inline constexpr std::int32_t kRagEntities = 64;
inline constexpr std::int32_t kRagValues = 16;
// Entities are tokens 0 .. kRagEntities - 1 and values the next kRagValues.
inline constexpr std::int32_t kRagIsToken = kRagEntities + kRagValues;
inline constexpr std::int32_t kRagQuestionToken = kRagIsToken + 1;
inline constexpr std::int32_t kRagBlankToken = kRagIsToken + 2;
inline constexpr std::int32_t kRagVocab = kRagIsToken + 3;
inline constexpr std::int64_t kRagPassageLength = 3;  // entity, is, value
inline constexpr std::int32_t kRagIgnoreTarget = -100;

inline constexpr std::int32_t ValueToken(std::int32_t value) { return kRagEntities + value; }

// The facts and the index the retriever searches.
class KnowledgeBase {
 public:
  // values[e] in [0, kRagValues) for every entity; `embeddings` f32
  // [kRagEntities, dim] is each entity's (and so its passage's) vector.
  KnowledgeBase(std::vector<std::int32_t> values, const Tensor& embeddings);

  std::int32_t value(std::int32_t entity) const;
  const Tensor& embeddings() const { return embeddings_; }
  // The k entities whose passages score highest for each query row of f32
  // [n, dim], best first.
  std::vector<std::vector<std::int32_t>> Retrieve(const Tensor& queries, std::int64_t k) const;

 private:
  std::vector<std::int32_t> values_;
  Tensor embeddings_;
  retrieval::FlatIndex index_;
};

struct RagOptions {
  std::int64_t embedding_dim = 8;
  float query_noise = 0.35f;  // Standard deviation of the paraphrase noise.
  std::int64_t top_k = 3;
  std::int32_t trained_entities = 48;  // The rest are held out of training.
  std::int64_t embed_dim = 48;
  std::int64_t num_heads = 4;
  std::int64_t num_layers = 2;
  std::int64_t train_size = 16000;
  std::int64_t epochs = 12;
  std::int64_t batch_size = 64;
  float lr = 2e-3f;  // Peak of a warmup-cosine schedule.
  std::int64_t test_size = 1000;
  std::uint64_t seed = 0;
};

struct RagExamples {
  Tensor tokens;   // i32 [n, top_k * kRagPassageLength + 2]
  Tensor targets;  // i32 [n, same]: the value token last, kRagIgnoreTarget elsewhere.
  std::vector<std::int32_t> entities;  // The entity each question asks about.
  std::vector<bool> retrieved;         // Whether its passage is in the context.
};

enum class RagContext {
  kRetrieved,  // The retrieved passages, with the knowledge base's values.
  // The retrieved passages with each entity given a random value for that
  // question alone, so the only way to answer is to read.
  kRetrievedFreshValues,
  kBlank,  // No passages: closed-book.
};

// n questions about entities drawn uniformly from `entities`, each with its
// retrieved passages in a random order.
RagExamples MakeRagExamples(const KnowledgeBase& knowledge,
                            const std::vector<std::int32_t>& entities, std::int64_t n,
                            const RagOptions& options, RagContext context, std::uint64_t seed);

// Token and position embeddings, causal transformer blocks and a head over
// the vocabulary.
class RagReader : public nn::Module {
 public:
  RagReader(const RagOptions& options, random::Generator& gen);

  // i32 [n, length] -> logits [n, length, kRagVocab].
  autograd::Variable Forward(const Tensor& tokens);

 private:
  std::int64_t length_;
  std::shared_ptr<nn::Embedding> token_embedding_;
  autograd::Variable position_embedding_;
  std::vector<std::shared_ptr<nn::TransformerBlock>> blocks_;
  std::shared_ptr<nn::LayerNorm> final_norm_;
  std::shared_ptr<nn::Linear> head_;
};

struct RagAccuracy {
  float seen = 0;     // Trained entities, facts unchanged.
  float unseen = 0;   // Entities held out of training.
  float updated = 0;  // Trained entities after the knowledge base changed their values.
};

struct RagResult {
  std::int64_t parameters = 0;
  // Fraction of test questions whose passage was among the top k.
  float recall = 0;
  std::vector<float> rag_loss;
  std::vector<float> closed_book_loss;
  RagAccuracy rag;
  RagAccuracy closed_book;
  // The fraction of updated questions the closed-book model answers with
  // the old value.
  float closed_book_stale = 0;
};

// Trains the reader and its closed-book twin on the same questions.
RagResult CompareRagAndClosedBook(const RagOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_RAG_RAG_H_
