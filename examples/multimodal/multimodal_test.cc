#include "examples/multimodal/multimodal.h"

#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

#include "gtest/gtest.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"

namespace rml::examples {
namespace {

TEST(MultimodalTest, ConceptIdsRoundTrip) {
  for (int id = 0; id < kConcepts; ++id) EXPECT_EQ(ConceptId(ConceptFromId(id)), id);
}

TEST(MultimodalTest, HeldOutConceptsUseOnlyWordsSeenInTraining) {
  std::set<std::int32_t> training_words;
  int held_out = 0;
  for (int id = 0; id < kConcepts; ++id) {
    const Concept glyph = ConceptFromId(id);
    if (IsHeldOut(glyph)) {
      ++held_out;
      continue;
    }
    for (const std::int32_t t : CaptionTokens(glyph)) training_words.insert(t);
  }
  EXPECT_EQ(held_out, 8);
  EXPECT_EQ(training_words.size(), static_cast<std::size_t>(kVocabulary));
}

TEST(MultimodalTest, CaptionsNameShapeSizeAndPosition) {
  const Concept glyph{.shape = 2, .size = 1, .position = 3};
  EXPECT_EQ(CaptionTokens(glyph), (std::vector<std::int32_t>{2, 5, 9}));
  EXPECT_EQ(CaptionText(glyph), "large cross bottom-right");
}

TEST(MultimodalTest, ImagesDrawTheGlyphInItsQuadrant) {
  const ImageSet set = MakeImages(64, /*held_out=*/true, /*noise=*/0, /*seed=*/3);
  ASSERT_EQ(set.images.shape(), (Shape{64, kImageSide * kImageSide}));
  const float* pixels = set.images.data<float>();
  for (std::size_t i = 0; i < set.concepts.size(); ++i) {
    const Concept glyph = ConceptFromId(set.concepts[i]);
    EXPECT_TRUE(IsHeldOut(glyph));
    float inside = 0, total = 0;
    for (std::int64_t r = 0; r < kImageSide; ++r) {
      for (std::int64_t c = 0; c < kImageSide; ++c) {
        const float v =
            pixels[static_cast<std::int64_t>(i) * kImageSide * kImageSide + r * kImageSide + c];
        total += v;
        if (r / (kImageSide / 2) * 2 + c / (kImageSide / 2) == glyph.position) inside += v;
      }
    }
    EXPECT_GT(total, 0);
    EXPECT_EQ(inside, total);
  }
}

TEST(MultimodalTest, ContrastiveModelLabelsCombinationsItNeverSaw) {
  MultimodalOptions options;
  options.data.train_size = 2048;
  options.data.test_size = 256;
  options.model.epochs = 10;
  const MultimodalResult result = CompareModels(options);
  EXPECT_LT(result.clip_epoch_loss.back(), result.clip_epoch_loss.front());
  EXPECT_GT(result.clip.seen, 0.6);
  EXPECT_GT(result.classifier.seen, 0.6);
  EXPECT_GT(result.clip.held_out, 3.0 / kConcepts);
  EXPECT_EQ(result.classifier.held_out, 0);
  EXPECT_GT(result.held_out_position, 0.8);
}

}  // namespace
}  // namespace rml::examples
