#ifndef RML_IO_CHECKPOINT_H_
#define RML_IO_CHECKPOINT_H_

// Training checkpoints: a model's parameters and buffers, an optimizer's
// state and free-form metadata in one safetensors file, so training can stop
// and resume exactly where it left off.
// https://rayaq.ca/ml-models/checkpointing
//
// Keys are "model.<dotted parameter or buffer path>" and
// "optim.<optimizer state name>". The file is readable by any safetensors
// tool.

#include <string>

#include "rml/core/status.h"
#include "rml/io/safetensors.h"
#include "rml/nn/module.h"
#include "rml/optim/optimizer.h"

namespace rml::io {

// `optimizer` may be null to save only the model.
Status SaveCheckpoint(const std::string& path, const nn::Module& model,
                      const optim::Optimizer* optimizer = nullptr, const Metadata& metadata = {});

// Copies the saved values into `model`'s existing parameters and buffers and,
// if `optimizer` is non-null, restores its state. Loading is strict: every
// model tensor must be present with the same shape and dtype, and no unknown
// model tensor may be. On error the model may be partly loaded. Returns the
// saved metadata.
Expected<Metadata> LoadCheckpoint(const std::string& path, nn::Module& model,
                                  optim::Optimizer* optimizer = nullptr);

}  // namespace rml::io

#endif  // RML_IO_CHECKPOINT_H_
