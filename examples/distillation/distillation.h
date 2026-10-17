#ifndef EXAMPLES_DISTILLATION_DISTILLATION_H_
#define EXAMPLES_DISTILLATION_DISTILLATION_H_

// Knowledge distillation: a small student network trained to match the
// softened output distribution of a large teacher, next to the same student
// trained on hard labels alone.
// https://rayaq.ca/ml-models/distillation
//
// The task is 10-way classification of 16-dimensional Gaussian inputs, whose
// labels are drawn from the softmax of a fixed random network, so they are
// noisy: the best possible accuracy against them is under 80%. The teacher
// (two hidden layers of 256) learns from 20000 labelled examples. The
// student (one hidden layer of 16, 1/160 of the teacher's parameters) sees
// only a transfer set of 1000 inputs. Trained on their hard labels it
// overfits the noise. Distilled, it minimizes
//
//   alpha T^2 CE(softmax(teacher / T), softmax(student / T))
//     + (1 - alpha) CE(label, softmax(student)),
//
// where the temperature T > 1 exposes how the teacher ranks the wrong
// classes, and T^2 keeps the soft term's gradient on the scale of the hard
// one. A soft target says how likely every class is, where a label names
// one draw from that distribution, so each transfer example carries more
// of what the teacher learned from its 20000.
//
// RESULTS (seeds 0-3, T = 4, alpha = 0.9): the teacher scores 68-75% test
// accuracy, the student on 1000 hard labels 62-70%, and the distilled
// student 67-73%, 3.4 to 4.5 points more, within 2 points of the same
// student trained on all 20000 labels. Its test cross-entropy falls from
// 0.95-1.19 to 0.73-0.92 nats, near the 20000-label student's 0.71-0.88.
// Temperatures 1 to 8 land within a point of each other: the labels are
// noisy enough that the teacher's distribution is soft even at T = 1. The
// small student matches the teacher once it has the data, so here the
// teacher's size buys nothing; distillation passes on what its data taught.

#include <cstdint>
#include <vector>

#include "rml/core/tensor.h"

namespace rml::examples {

struct DistillationDataOptions {
  std::int64_t features = 16;
  std::int64_t classes = 10;
  std::int64_t teacher_train_size = 20000;
  std::int64_t transfer_size = 1000;
  std::int64_t test_size = 5000;
  std::uint64_t seed = 0;
};

struct LabelledSet {
  Tensor inputs;                     // [n, features], f32.
  std::vector<std::int32_t> labels;  // Sampled from the true distribution.
  Tensor true_probabilities;         // [n, classes], f32.
};

// Draws `n` examples from the task fixed by `options.seed`; `draw` selects
// an independent sample of inputs and labels.
LabelledSet MakeLabelledSet(const DistillationDataOptions& options, std::int64_t n,
                            std::uint64_t draw);

struct TrainingOptions {
  std::int64_t teacher_hidden = 256;
  std::int64_t student_hidden = 16;
  std::int64_t teacher_epochs = 5;
  std::int64_t student_epochs = 200;
  std::int64_t batch_size = 128;
  float lr = 3e-3f;
  float temperature = 4;
  float alpha = 0.9f;
  std::uint64_t seed = 0;
};

struct DistillationOptions {
  DistillationDataOptions data;
  TrainingOptions training;
  // Temperatures to distill at besides `training.temperature`.
  std::vector<float> temperature_sweep = {1, 2, 8};
};

struct ModelScore {
  const char* name = "";
  std::int64_t parameters = 0;
  double accuracy = 0;         // Against sampled test labels.
  double bayes_agreement = 0;  // Against the argmax of the true distribution.
  double cross_entropy = 0;    // Against sampled test labels, in nats.
};

struct TemperatureScore {
  float temperature = 0;
  double accuracy = 0;
};

struct DistillationResult {
  ModelScore bayes;                // The true distribution itself.
  std::vector<ModelScore> models;  // Teacher, student variants.
  std::vector<TemperatureScore> sweep;
};

DistillationResult CompareStudents(const DistillationOptions& options);

}  // namespace rml::examples

#endif  // EXAMPLES_DISTILLATION_DISTILLATION_H_
