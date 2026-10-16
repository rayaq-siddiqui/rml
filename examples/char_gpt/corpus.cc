#include <string_view>

#include "examples/char_gpt/char_gpt.h"

namespace rml::examples {

// Original text written for this example, so it carries the project's license.
std::string_view TinyCorpus() {
  return R"(A model is a function with knobs. Training turns the knobs until the function
fits the data, and testing asks whether it fits data it has never seen.

A tensor is a box of numbers with a shape. A vector has one axis, a matrix has
two, and a batch of images has four. Most of the work in a neural network is
multiplying matrices, adding vectors, and squashing the result through a simple
function such as a rectifier or a sigmoid.

The loss says how wrong the model is. The gradient says which way to turn each
knob to make the loss smaller. Backpropagation computes every gradient in one
pass backwards through the graph of operations, reusing what the forward pass
saved. An optimizer takes a small step against the gradient, and then the loop
begins again: forward, loss, backward, step.

Too large a step and the loss explodes. Too small a step and nothing happens.
A schedule warms the learning rate up, holds it, and lets it decay, so the model
moves quickly at first and settles gently at the end.

A language model reads text one token at a time and predicts the next one. It
turns each token into a vector, adds a vector for its position, and passes the
sequence through a stack of blocks. In each block, attention lets every token
look back at the tokens before it and gather what it needs, and a small network
then transforms each token on its own. A final layer turns each vector into a
score for every token in the vocabulary, and the softmax turns the scores into
probabilities.

To write, the model samples a token, appends it, and predicts again. A low
temperature makes it careful and repetitive; a high temperature makes it bold
and strange. The cache keeps the keys and values of past tokens so that each new
token costs one step, not a pass over the whole text.

Small models learn the shape of words first, then common words, then short
phrases. Given enough text and enough steps, they begin to sound like the text
they were trained on, even when they do not yet make sense.

A good experiment fixes its seed, so the same code gives the same numbers. A
good test checks the result against a simple reference that is easy to trust.
A good library is one you can read from top to bottom and understand.
)";
}

}  // namespace rml::examples
