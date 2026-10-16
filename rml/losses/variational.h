#ifndef RML_LOSSES_VARIATIONAL_H_
#define RML_LOSSES_VARIATIONAL_H_

// The two pieces a variational autoencoder adds to an autoencoder: the KL
// term of the evidence lower bound for a diagonal Gaussian posterior, and the
// reparameterized sample that lets gradients pass through the sampling step.
// https://rayaq.ca/ml-models/variational-autoencoders
//
// The encoder outputs a mean and a log variance per latent dimension, which
// define q(z | x) = N(mean, exp(log_var)). Training maximizes
//   ELBO = E_q[log p(x | z)] - KL(q(z | x) || N(0, I)),
// a reconstruction term that the decoder's loss estimates from one sample z,
// and a KL term that keeps each posterior close to the prior so that decoding
// prior samples gives plausible data.

#include "rml/autograd/variable.h"
#include "rml/losses/reduction.h"
#include "rml/random/philox.h"

namespace rml::losses {

// KL(N(mean, exp(log_var)) || N(0, 1)) per element, in closed form:
//   (exp(log_var) + mean^2 - 1 - log_var) / 2.
// Zero exactly when mean = 0 and log_var = 0. For a [batch, latent] input,
// kSum divided by the batch size is the average per-example KL that the ELBO
// subtracts.
Variable GaussianKlToStandardNormal(const Variable& mean, const Variable& log_var,
                                    Reduction reduction = Reduction::kMean);

// z = mean + exp(log_var / 2) * eps with eps ~ N(0, I) drawn from `gen`. z is
// distributed as N(mean, exp(log_var)), and because the randomness sits in a
// constant eps, dz/dmean = 1 and dz/dlog_var = (z - mean) / 2.
Variable ReparameterizedSample(const Variable& mean, const Variable& log_var,
                               random::Generator& gen);

}  // namespace rml::losses

#endif  // RML_LOSSES_VARIATIONAL_H_
