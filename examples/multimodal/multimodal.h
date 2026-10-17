#ifndef EXAMPLES_MULTIMODAL_MULTIMODAL_H_
#define EXAMPLES_MULTIMODAL_MULTIMODAL_H_

// Multimodal models: CLIP-style contrastive training of an image encoder and
// a text encoder into one embedding space, then zero-shot classification of
// images by the captions they sit closest to.
// https://rayaq.ca/ml-models/multimodal-models
//
// Each 12 x 12 image draws one glyph (box, plus, cross or dash) at one size
// (small or large) in one quadrant, at a random offset and with pixel noise,
// and is paired with a three-word caption such as "large cross top-left".
// The image encoder is a small CNN and the text encoder an MLP over the sum
// of the caption's word embeddings; both outputs are normalized to unit
// length. For a batch of pairs the logits are the cosine similarity of
// every image with every caption divided by a temperature, and the loss is
// cross-entropy in both directions (images to captions and captions to
// images), so each image is pulled to its caption and pushed from the
// others. Pairs that share a caption are all positives for each other.
//
// Eight of the 32 shape, size and position combinations never appear in
// training, though each word does. At test time every image is labelled by
// its most similar caption among all 32. A classifier with one output per
// training combination, on the same CNN, is the supervised baseline: it is
// as accurate on combinations it has seen, but it has no output for the
// others. (An MLP image encoder reaches only 9% on the held-out eight: it
// has never seen a box in the quadrant where a held-out box appears.)
//
// RESULTS (seeds 0-3, 4096 training pairs, 30 epochs, temperature 0.05):
// CLIP labels 95-97% of images of seen combinations correctly and 34-36% of
// the held-out eight (chance is 3%); the classifier matches it on seen
// combinations (94-96%) and scores 0% on the rest. On held-out images CLIP
// gets the position word right 98-100% of the time, the shape 56-66% and
// the size 58-70%: words learned together do not fully separate. At
// temperature 0.2 the held-out accuracy falls to chance.

#include <cstdint>
#include <string>
#include <vector>

#include "rml/core/tensor.h"

namespace rml::examples {

inline constexpr int kGlyphShapes = 4;
inline constexpr int kGlyphSizes = 2;
inline constexpr int kGlyphPositions = 4;
inline constexpr int kConcepts = kGlyphShapes * kGlyphSizes * kGlyphPositions;
inline constexpr int kCaptionWords = 3;
inline constexpr int kVocabulary = kGlyphShapes + kGlyphSizes + kGlyphPositions;
inline constexpr std::int64_t kImageSide = 12;

struct Concept {
  int shape = 0;
  int size = 0;
  int position = 0;
};

Concept ConceptFromId(int id);
int ConceptId(const Concept& glyph);
// Held out of training: position == (shape + size) % 4, eight concepts.
bool IsHeldOut(const Concept& glyph);
// Token ids of the caption: shape, then size, then position words.
std::vector<std::int32_t> CaptionTokens(const Concept& glyph);
std::string CaptionText(const Concept& glyph);

struct ImageDataOptions {
  std::int64_t train_size = 4096;
  std::int64_t test_size = 1024;  // For seen and held-out concepts each.
  float noise = 0.3f;
  std::uint64_t seed = 0;
};

struct ImageSet {
  Tensor images;  // [n, 144], f32.
  std::vector<int> concepts;
};

// `held_out` chooses concepts uniformly from the held-out eight, otherwise
// from the 24 seen in training.
ImageSet MakeImages(std::int64_t n, bool held_out, float noise, std::uint64_t seed);

struct ClipOptions {
  std::int64_t hidden = 128;  // Of the text encoder.
  std::int64_t embedding = 32;
  float temperature = 0.05f;
  std::int64_t batch_size = 128;
  std::int64_t epochs = 30;
  float lr = 3e-3f;
  std::uint64_t seed = 0;
};

struct MultimodalOptions {
  ImageDataOptions data;
  ClipOptions model;
};

struct ZeroShotAccuracy {
  double seen = 0;
  double held_out = 0;
};

struct MultimodalResult {
  ZeroShotAccuracy clip;
  ZeroShotAccuracy classifier;
  // Of the CLIP model's held-out images, how often each word is right.
  double held_out_shape = 0;
  double held_out_size = 0;
  double held_out_position = 0;
  std::vector<float> clip_epoch_loss;
};

MultimodalResult CompareModels(const MultimodalOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_MULTIMODAL_MULTIMODAL_H_
