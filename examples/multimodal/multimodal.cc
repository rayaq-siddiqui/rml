#include "examples/multimodal/multimodal.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rml/autograd/ops.h"
#include "rml/autograd/variable.h"
#include "rml/core/check.h"
#include "rml/core/dtype.h"
#include "rml/core/shape.h"
#include "rml/core/tensor.h"
#include "rml/losses/classification.h"
#include "rml/nn/activation.h"
#include "rml/nn/conv.h"
#include "rml/nn/embedding.h"
#include "rml/nn/linear.h"
#include "rml/nn/module.h"
#include "rml/optim/adam.h"
#include "rml/random/distributions.h"
#include "rml/random/philox.h"

namespace rml::examples {
namespace {

using autograd::Variable;

constexpr std::int64_t kPixels = kImageSide * kImageSide;
constexpr std::int64_t kQuadrant = kImageSide / 2;
constexpr int kGlyphSide[kGlyphSizes] = {3, 5};
const char* const kShapeWords[kGlyphShapes] = {"box", "plus", "cross", "dash"};
const char* const kSizeWords[kGlyphSizes] = {"small", "large"};
const char* const kPositionWords[kGlyphPositions] = {"top-left", "top-right", "bottom-left",
                                                     "bottom-right"};

bool GlyphPixel(int shape, int side, int r, int c) {
  const int mid = side / 2;
  switch (shape) {
    case 0:
      return r == 0 || c == 0 || r == side - 1 || c == side - 1;
    case 1:
      return r == mid || c == mid;
    case 2:
      return r == c || r + c == side - 1;
    default:
      return r == mid;
  }
}

std::vector<int> ConceptsWhere(bool held_out) {
  std::vector<int> ids;
  for (int id = 0; id < kConcepts; ++id) {
    if (IsHeldOut(ConceptFromId(id)) == held_out) ids.push_back(id);
  }
  return ids;
}

Tensor IndexTensor(const std::vector<std::int32_t>& values) {
  return Tensor::FromValues<std::int32_t>(Shape{static_cast<std::int64_t>(values.size())}, values);
}

Variable Normalize(const Variable& x) {
  return x / autograd::Sqrt(autograd::Add(autograd::Sum(autograd::Square(x), 1, true), 1e-6f));
}

class Mlp : public nn::Module {
 public:
  Mlp(std::int64_t in, std::int64_t hidden, std::int64_t out, random::Generator& gen)
      : first_(RegisterModule("first", std::make_shared<nn::Linear>(in, hidden, gen))),
        second_(RegisterModule("second", std::make_shared<nn::Linear>(hidden, out, gen))) {}

  Variable Forward(const Variable& x) {
    return second_->Forward(autograd::Relu(first_->Forward(x)));
  }

 private:
  std::shared_ptr<nn::Linear> first_;
  std::shared_ptr<nn::Linear> second_;
};

// 12x12 -> conv 3x3 -> pool -> 6x6 -> conv 3x3 -> pool -> 3x3 -> linear. The
// convolutions share weights across positions, so a shape learned in one
// quadrant is recognized in a quadrant it was never paired with.
class ImageEncoder : public nn::Module {
 public:
  ImageEncoder(std::int64_t out, random::Generator& gen)
      : layers_(RegisterModule(
            "layers",
            std::make_shared<nn::Sequential>(std::vector<std::shared_ptr<nn::UnaryModule>>{
                std::make_shared<nn::Conv2d>(1, 16, 3, gen, nn::Conv2dOptions{.padding = 1}),
                std::make_shared<nn::Relu>(),
                std::make_shared<nn::MaxPool2d>(2),
                std::make_shared<nn::Conv2d>(16, 32, 3, gen, nn::Conv2dOptions{.padding = 1}),
                std::make_shared<nn::Relu>(),
                std::make_shared<nn::MaxPool2d>(2),
                std::make_shared<nn::Flatten>(),
                std::make_shared<nn::Linear>(32 * 3 * 3, out, gen),
            }))) {}

  // `images` is [n, kImageSide * kImageSide].
  Variable Forward(const Variable& images) {
    return layers_->Forward(
        autograd::Reshape(images, Shape{images.value().shape()[0], 1, kImageSide, kImageSide}));
  }

 private:
  std::shared_ptr<nn::Sequential> layers_;
};

class TextEncoder : public nn::Module {
 public:
  TextEncoder(const ClipOptions& options, random::Generator& gen)
      : words_(RegisterModule(
            "words", std::make_shared<nn::Embedding>(kVocabulary, options.embedding, gen, 0.5f))),
        mlp_(RegisterModule("mlp", std::make_shared<Mlp>(options.embedding, options.hidden,
                                                         options.embedding, gen))) {}

  // `tokens` is i32 [n, kCaptionWords].
  Variable Forward(const Tensor& tokens) {
    return mlp_->Forward(autograd::Sum(words_->Forward(tokens), 1));
  }

 private:
  std::shared_ptr<nn::Embedding> words_;
  std::shared_ptr<Mlp> mlp_;
};

Tensor CaptionBatch(const std::vector<int>& concepts) {
  std::vector<std::int32_t> tokens;
  for (const int id : concepts) {
    for (const std::int32_t t : CaptionTokens(ConceptFromId(id))) tokens.push_back(t);
  }
  return Tensor::FromValues<std::int32_t>(
      Shape{static_cast<std::int64_t>(concepts.size()), kCaptionWords}, tokens);
}

std::vector<int> ArgmaxRows(const Tensor& scores) {
  const std::int64_t rows = scores.shape()[0];
  const std::int64_t cols = scores.shape()[1];
  const float* data = scores.data<float>();
  std::vector<int> best(static_cast<std::size_t>(rows));
  for (std::int64_t r = 0; r < rows; ++r) {
    best[static_cast<std::size_t>(r)] = static_cast<int>(
        std::max_element(data + r * cols, data + (r + 1) * cols) - (data + r * cols));
  }
  return best;
}

double Accuracy(const std::vector<int>& predicted, const std::vector<int>& actual) {
  std::int64_t correct = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) correct += predicted[i] == actual[i];
  return static_cast<double>(correct) / static_cast<double>(actual.size());
}

template <typename Step>
void ForEachBatch(const ImageSet& train, const ClipOptions& options, random::Generator& gen,
                  const Step& step) {
  const auto n = static_cast<std::int64_t>(train.concepts.size());
  const std::vector<std::int64_t> order = random::Permutation(n, gen);
  for (std::int64_t start = 0; start < n; start += options.batch_size) {
    const std::int64_t end = std::min(n, start + options.batch_size);
    std::vector<std::int32_t> rows;
    std::vector<int> concepts;
    for (std::int64_t b = start; b < end; ++b) {
      const std::int64_t row = order[static_cast<std::size_t>(b)];
      rows.push_back(static_cast<std::int32_t>(row));
      concepts.push_back(train.concepts[static_cast<std::size_t>(row)]);
    }
    step(autograd::IndexSelect(Variable(train.images), 0, IndexTensor(rows)), concepts);
  }
}

}  // namespace

Concept ConceptFromId(int id) {
  RML_CHECK(id >= 0 && id < kConcepts, "concept id out of range");
  return {.shape = id / (kGlyphSizes * kGlyphPositions),
          .size = (id / kGlyphPositions) % kGlyphSizes,
          .position = id % kGlyphPositions};
}

int ConceptId(const Concept& glyph) {
  return (glyph.shape * kGlyphSizes + glyph.size) * kGlyphPositions + glyph.position;
}

bool IsHeldOut(const Concept& glyph) {
  return glyph.position == (glyph.shape + glyph.size) % kGlyphPositions;
}

std::vector<std::int32_t> CaptionTokens(const Concept& glyph) {
  return {glyph.shape, kGlyphShapes + glyph.size, kGlyphShapes + kGlyphSizes + glyph.position};
}

std::string CaptionText(const Concept& glyph) {
  return std::string(kSizeWords[glyph.size]) + " " + kShapeWords[glyph.shape] + " " +
         kPositionWords[glyph.position];
}

ImageSet MakeImages(std::int64_t n, bool held_out, float noise, std::uint64_t seed) {
  RML_CHECK(n > 0, "need at least one image");
  random::Generator gen(seed, /*stream=*/55);
  const std::vector<int> pool = ConceptsWhere(held_out);
  std::vector<float> pixels(static_cast<std::size_t>(n * kPixels));
  ImageSet set;
  for (std::int64_t i = 0; i < n; ++i) {
    const int id = pool[gen.UniformInt(pool.size())];
    const Concept glyph = ConceptFromId(id);
    set.concepts.push_back(id);
    const int side = kGlyphSide[glyph.size];
    const auto slack = static_cast<std::uint64_t>(kQuadrant - side + 1);
    const std::int64_t top =
        (glyph.position / 2) * kQuadrant + static_cast<std::int64_t>(gen.UniformInt(slack));
    const std::int64_t left =
        (glyph.position % 2) * kQuadrant + static_cast<std::int64_t>(gen.UniformInt(slack));
    float* image = pixels.data() + i * kPixels;
    for (std::int64_t p = 0; p < kPixels; ++p) image[p] = noise * gen.NextNormal();
    for (int r = 0; r < side; ++r) {
      for (int c = 0; c < side; ++c) {
        if (GlyphPixel(glyph.shape, side, r, c)) image[(top + r) * kImageSide + left + c] += 1;
      }
    }
  }
  set.images = Tensor::FromValues<float>(Shape{n, kPixels}, pixels);
  return set;
}

MultimodalResult CompareModels(const MultimodalOptions& options) {
  const ClipOptions& m = options.model;
  const ImageSet train =
      MakeImages(options.data.train_size, false, options.data.noise, options.data.seed);
  const ImageSet seen =
      MakeImages(options.data.test_size, false, options.data.noise, options.data.seed + 1'000'003);
  const ImageSet held_out =
      MakeImages(options.data.test_size, true, options.data.noise, options.data.seed + 2'000'003);
  MultimodalResult result;

  {
    random::Generator gen(m.seed, /*stream=*/56);
    ImageEncoder image_encoder(m.embedding, gen);
    TextEncoder text_encoder(m, gen);
    std::vector<Variable> parameters = image_encoder.Parameters();
    for (const Variable& p : text_encoder.Parameters()) parameters.push_back(p);
    optim::AdamW optimizer(parameters, {.lr = m.lr, .weight_decay = 0});
    for (std::int64_t epoch = 0; epoch < m.epochs; ++epoch) {
      double total = 0;
      std::int64_t batches = 0;
      ForEachBatch(train, m, gen, [&](const Variable& images, const std::vector<int>& concepts) {
        const auto n = static_cast<std::int64_t>(concepts.size());
        // Row i spreads its target evenly over the pairs with i's caption;
        // the matrix is symmetric, so it serves both directions.
        std::vector<float> target(static_cast<std::size_t>(n * n), 0.0f);
        for (std::int64_t i = 0; i < n; ++i) {
          const auto ci = concepts[static_cast<std::size_t>(i)];
          const auto matches = std::count(concepts.begin(), concepts.end(), ci);
          for (std::int64_t j = 0; j < n; ++j) {
            if (concepts[static_cast<std::size_t>(j)] == ci) {
              target[static_cast<std::size_t>(i * n + j)] = 1.0f / static_cast<float>(matches);
            }
          }
        }
        const Variable targets(Tensor::FromValues<float>(Shape{n, n}, target));
        optimizer.ZeroGrad();
        const Variable image_embeddings = Normalize(image_encoder.Forward(images));
        const Variable text_embeddings = Normalize(text_encoder.Forward(CaptionBatch(concepts)));
        const Variable logits = autograd::Mul(
            autograd::MatMul(image_embeddings, autograd::Transpose(text_embeddings, 0, 1)),
            1 / m.temperature);
        const Variable both = autograd::SumAll(targets * autograd::LogSoftmax(logits, 1)) +
                              autograd::SumAll(targets * autograd::LogSoftmax(logits, 0));
        const Variable loss = autograd::Mul(both, -0.5f / static_cast<float>(n));
        loss.Backward();
        optimizer.Step();
        total += loss.Item();
        ++batches;
      });
      result.clip_epoch_loss.push_back(static_cast<float>(total / static_cast<double>(batches)));
    }

    autograd::NoGradGuard no_grad;
    std::vector<int> all(kConcepts);
    for (int id = 0; id < kConcepts; ++id) all[static_cast<std::size_t>(id)] = id;
    const Variable captions = Normalize(text_encoder.Forward(CaptionBatch(all)));
    const auto classify = [&](const ImageSet& set) {
      const Variable images = Normalize(image_encoder.Forward(Variable(set.images)));
      return ArgmaxRows(autograd::MatMul(images, autograd::Transpose(captions, 0, 1)).value());
    };
    result.clip.seen = Accuracy(classify(seen), seen.concepts);
    const std::vector<int> predicted = classify(held_out);
    result.clip.held_out = Accuracy(predicted, held_out.concepts);
    const auto n = static_cast<double>(predicted.size());
    for (std::size_t i = 0; i < predicted.size(); ++i) {
      const Concept p = ConceptFromId(predicted[i]);
      const Concept a = ConceptFromId(held_out.concepts[i]);
      result.held_out_shape += (p.shape == a.shape) / n;
      result.held_out_size += (p.size == a.size) / n;
      result.held_out_position += (p.position == a.position) / n;
    }
  }

  {
    random::Generator gen(m.seed, /*stream=*/57);
    const std::vector<int> classes = ConceptsWhere(false);
    std::vector<std::int32_t> class_of(kConcepts, -1);
    for (std::size_t c = 0; c < classes.size(); ++c) {
      class_of[static_cast<std::size_t>(classes[c])] = static_cast<std::int32_t>(c);
    }
    ImageEncoder image_encoder(m.embedding, gen);
    nn::Linear head(m.embedding, static_cast<std::int64_t>(classes.size()), gen);
    std::vector<Variable> parameters = image_encoder.Parameters();
    for (const Variable& p : head.Parameters()) parameters.push_back(p);
    optim::AdamW optimizer(parameters, {.lr = m.lr, .weight_decay = 0});
    for (std::int64_t epoch = 0; epoch < m.epochs; ++epoch) {
      ForEachBatch(train, m, gen, [&](const Variable& images, const std::vector<int>& concepts) {
        std::vector<std::int32_t> labels;
        for (const int id : concepts) labels.push_back(class_of[static_cast<std::size_t>(id)]);
        optimizer.ZeroGrad();
        const Variable loss = losses::CrossEntropyWithLogits(
            head.Forward(autograd::Relu(image_encoder.Forward(images))), IndexTensor(labels));
        loss.Backward();
        optimizer.Step();
      });
    }
    autograd::NoGradGuard no_grad;
    const auto classify = [&](const ImageSet& set) {
      std::vector<int> predicted = ArgmaxRows(
          head.Forward(autograd::Relu(image_encoder.Forward(Variable(set.images)))).value());
      for (int& p : predicted) p = classes[static_cast<std::size_t>(p)];
      return predicted;
    };
    result.classifier.seen = Accuracy(classify(seen), seen.concepts);
    result.classifier.held_out = Accuracy(classify(held_out), held_out.concepts);
  }
  return result;
}

}  // namespace rml::examples
