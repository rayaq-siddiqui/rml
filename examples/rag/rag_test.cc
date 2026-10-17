#include "examples/rag/rag.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

KnowledgeBase MakeKnowledge(std::uint64_t seed) {
  random::Generator gen(seed, /*stream=*/0);
  std::vector<std::int32_t> values(kRagEntities);
  for (std::int32_t e = 0; e < kRagEntities; ++e)
    values[static_cast<std::size_t>(e)] = e % kRagValues;
  return KnowledgeBase(values, random::Normal(Shape{kRagEntities, 8}, gen));
}

TEST(KnowledgeBaseTest, RetrievesTheEntityForAnExactQuery) {
  const KnowledgeBase knowledge = MakeKnowledge(1);
  const auto retrieved = knowledge.Retrieve(knowledge.embeddings(), 3);
  ASSERT_EQ(retrieved.size(), static_cast<std::size_t>(kRagEntities));
  for (std::int32_t e = 0; e < kRagEntities; ++e) {
    ASSERT_EQ(retrieved[static_cast<std::size_t>(e)].size(), 3u);
    EXPECT_EQ(retrieved[static_cast<std::size_t>(e)][0], e);
  }
}

TEST(MakeRagExamplesTest, ContextHoldsRetrievedPassagesAndTheQuestion) {
  const KnowledgeBase knowledge = MakeKnowledge(2);
  const RagOptions options;
  const std::vector<std::int32_t> entities = {3, 5, 7};
  const RagExamples examples =
      MakeRagExamples(knowledge, entities, 300, options, RagContext::kRetrieved, 4);
  const std::int64_t length = options.top_k * kRagPassageLength + 2;
  ASSERT_EQ(examples.tokens.shape(), (Shape{300, length}));
  std::int64_t retrieved = 0;
  for (std::int64_t i = 0; i < 300; ++i) {
    const std::int32_t entity = examples.entities[static_cast<std::size_t>(i)];
    EXPECT_TRUE(std::find(entities.begin(), entities.end(), entity) != entities.end());
    EXPECT_EQ(examples.tokens.At<std::int32_t>({i, length - 2}), kRagQuestionToken);
    EXPECT_EQ(examples.tokens.At<std::int32_t>({i, length - 1}), entity);
    EXPECT_EQ(examples.targets.At<std::int32_t>({i, length - 1}),
              ValueToken(knowledge.value(entity)));
    bool found = false;
    for (std::int64_t p = 0; p < options.top_k; ++p) {
      const std::int32_t passage_entity =
          examples.tokens.At<std::int32_t>({i, p * kRagPassageLength});
      EXPECT_EQ(examples.tokens.At<std::int32_t>({i, p * kRagPassageLength + 1}), kRagIsToken);
      EXPECT_EQ(examples.tokens.At<std::int32_t>({i, p * kRagPassageLength + 2}),
                ValueToken(knowledge.value(passage_entity)));
      found |= passage_entity == entity;
    }
    EXPECT_EQ(found, examples.retrieved[static_cast<std::size_t>(i)]);
    retrieved += found;
    for (std::int64_t t = 0; t < length - 1; ++t) {
      EXPECT_EQ(examples.targets.At<std::int32_t>({i, t}), kRagIgnoreTarget);
    }
  }
  EXPECT_GT(retrieved, 200);
}

TEST(MakeRagExamplesTest, ClosedBookBlanksThePassages) {
  const KnowledgeBase knowledge = MakeKnowledge(3);
  const RagOptions options;
  const RagExamples examples =
      MakeRagExamples(knowledge, {0, 1}, 20, options, RagContext::kBlank, 5);
  for (std::int64_t i = 0; i < 20; ++i) {
    for (std::int64_t t = 0; t < options.top_k * kRagPassageLength; ++t) {
      EXPECT_EQ(examples.tokens.At<std::int32_t>({i, t}), kRagBlankToken);
    }
  }
}

// A budget small enough for sanitizer builds. The reader is still on its
// plateau here, picking among the retrieved passages' values without knowing
// which matches (about 40% on every set, against about 99% with the default
// budget), but the closed-book model cannot do even that for facts it has not
// memorised.
TEST(CompareRagAndClosedBookTest, RetrievalAnswersHeldOutAndEditedFacts) {
  const RagResult result =
      CompareRagAndClosedBook({.train_size = 3000, .epochs = 4, .test_size = 300});
  EXPECT_GT(result.recall, 0.95f);
  EXPECT_GT(result.closed_book.seen, 0.9f);
  EXPECT_GT(result.rag.unseen, result.closed_book.unseen + 0.15f);
  EXPECT_GT(result.rag.updated, 0.2f);
  EXPECT_LT(result.closed_book.updated, 0.05f);
  EXPECT_GT(result.closed_book_stale, 0.9f);
}

}  // namespace
}  // namespace rml::examples
