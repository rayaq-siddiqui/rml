#ifndef RML_OPTIM_CLIP_H_
#define RML_OPTIM_CLIP_H_

// Gradient clipping: bound the step a single bad batch can cause.
// https://rayaq.ca/ml-models/training-loop

#include <span>

#include "rml/autograd/variable.h"

namespace rml::optim {

// Scales every gradient by the same factor so their combined L2 norm is at
// most `max_norm`, preserving the update's direction. Returns the norm before
// clipping, worth logging: spikes in it precede divergence.
float ClipGradNorm(std::span<const autograd::Variable> params, float max_norm);

// Clamps each gradient element to [-clip, clip]; this changes the direction.
void ClipGradValue(std::span<const autograd::Variable> params, float clip);

}  // namespace rml::optim

#endif  // RML_OPTIM_CLIP_H_
