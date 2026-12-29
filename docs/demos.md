# Training demos

Each demo trains one kind of model from scratch, usually on synthetic data it generates itself, and
prints what it learned. They download nothing. The code is meant to be read: start with the header in
`examples/<name>/`, which explains the experiment and links the concept page it belongs to, then
follow it into the library.

Arguments in parentheses are optional and positional. Accuracies are for the default seed.

## Example: does a CNN earn its keep?

You have small images with the object in a different place each time, and want to know whether a
convolution is worth it over a plain MLP. Run the comparison, then read
[`examples/cnn/cnn.cc`](../examples/cnn/cnn.cc) and swap in your own images:

```sh
bazel run --config=opt //examples/cnn
```

The CNN reaches about 94% with a quarter of the parameters; the MLP stays under 40%.

## All demos

Train a small MLP on synthetic digits (about 99% test accuracy in a few seconds):

```sh
bazel run --config=opt //examples/mlp
```

Train a vanilla RNN and an LSTM on the 50-step adding problem (the LSTM learns it; the RNN
stays at the error of predicting the mean):

```sh
bazel run --config=opt //examples/rnn
```

Train a Vision Transformer on the same glyphs, cut into 3x3 patches (`[seed] [epochs]
[train_size]`):

```sh
bazel run --config=opt //examples/vit
```

Train a diagonal state-space model on the adding problem at 200 steps, four times the
length the LSTM handles (`[seed] [length] [epochs] [lr]`):

```sh
bazel run --config=opt //examples/ssm
```

Pretrain a small encoder-only transformer by masked-token prediction on palindromes, next
to the same network under a causal mask, which cannot see the mirror token ahead of it
(`[seed] [epochs]`):

```sh
bazel run --config=opt //examples/encoder
```

Fine-tune the pretrained encoder to tell palindromes from near-misses with 1024 labels, next
to training from scratch and a linear probe on the frozen encoder
(`[seed] [labelled] [epochs] [finetune_lr]`):

```sh
bazel run --config=opt //examples/finetune
```

Align a small language model to a hidden preference (the larger digit sum) with direct
preference optimization at two values of beta, and measure how far each drifts from the
reference model (`[seed] [pairs] [epochs] [lr]`):

```sh
bazel run --config=opt //examples/dpo
```

Forecast a trending, seasonal series with naive, seasonal naive, Holt-Winters and
seasonal autoregression forecasters, scored by a rolling-origin backtest
(`[seed] [lags] [noise_ar]`):

```sh
bazel run --config=opt //examples/time_series
```

Predict held-out ratings with the global mean, ridge biases, item-item kNN and matrix
factorization by alternating least squares (`[seed] [density] [rank] [lambda] [k] [shrinkage]`):

```sh
bazel run --config=opt //examples/collaborative_filtering
```

Rank documents with a linear scorer trained pointwise, pairwise (RankNet) and listwise
(LambdaRank), scored by NDCG (`[seed] [epochs] [learning_rate]`):

```sh
bazel run --config=opt //examples/learning_to_rank
```

Train two-tower retrieval on synthetic clicks with and without the logQ correction for
in-batch sampling bias, score held-out users on warm and cold items, and search the item
embeddings with an IVF index (`[seed] [epochs] [lr]`):

```sh
bazel run --config=opt //examples/two_tower
```

Learn logistic regression online from a stream whose concept changes halfway, with a
frozen batch model, SGD with decaying and constant steps, and sparse FTRL-proximal
(`[seed] [constant_lr] [ftrl_l1]`):

```sh
bazel run --config=opt //examples/online_learning
```

Estimate a treatment effect from confounded observational data by difference in means,
regression adjustment, inverse propensity weighting and doubly robust AIPW, next to a
randomized trial (`[seed] [confounding] [nonlinearity] [replicates]`):

```sh
bazel run --config=opt //examples/causal_inference
```

Train a CLIP-style image encoder and caption encoder contrastively on captioned glyph images,
then label images of shape, size and position combinations never seen in training by their
nearest caption, next to a classifier that has no output for them
(`[seed] [epochs] [temperature] [train_size]`):

```sh
bazel run --config=opt //examples/multimodal
```

Distill a large teacher MLP into a student with 1/160 of its parameters from a 1000-example
transfer set, next to the same student on hard labels (`[seed] [temperature] [alpha]
[transfer_size]`):

```sh
bazel run --config=opt //examples/distillation
```

Monitor a deployed classifier for covariate and concept drift with feature PSI, KS tests,
score PSI and accuracy on week-late labels (`[seed] [covariate_rate] [per_day]`):

```sh
bazel run --config=opt //examples/drift
```

Train data-parallel over simulated workers that average gradients with a ring all-reduce,
then scale the global batch with and without the linear learning-rate rule, and try local
SGD (`[seed] [epochs]`):

```sh
bazel run --config=opt //examples/distributed
```

Simulate a model server: dynamic batching of one-shot requests under Poisson load, then
static against continuous batching for token generation (`[seed]`):

```sh
bazel run --config=opt //examples/serving
```

Classify the nodes of a graph from ten labels per class with a graph convolutional network,
next to an MLP that sees only each node's features (`[seed] [labelled_per_class]`):

```sh
bazel run --config=opt //examples/gnn
```

Train a variational autoencoder with a 2-D latent on 8x8 bars images and print what the
decoder draws across the latent plane:

```sh
bazel run --config=opt //examples/vae
```

Train a denoising diffusion model on eight Gaussians on a ring and plot its samples:

```sh
bazel run --config=opt //examples/diffusion
```

Train a diffusion model whose noise predictor is a time-conditioned U-Net on 12x12 glyph
images, next to the same network without its skip connections, and print samples of each
(`[seed] [epochs] [channels] [batch] [lr] [samples]`; about 13 minutes):

```sh
bazel run --config=opt //examples/diffusion_unet
```

Train flow matching on the same ring and compare how many Euler steps its sampler needs:

```sh
bazel run --config=opt //examples/flow_matching
```

Train a GAN on the same ring and watch its samples sharpen and begin to collapse onto a
few modes (`[seed] [steps] [batch]`):

```sh
bazel run --config=opt //examples/gan
```

Retrieve passages from a small knowledge base and answer from them with a transformer
reader, next to the same network answering closed-book, on held-out and edited facts
(`[seed] [top_k] [query_noise] [epochs] [lr] [train_size]`):

```sh
bazel run --config=opt //examples/rag
```

Compare value iteration, Q-learning and SARSA on cliff walking (`[seed] [episodes]`):

```sh
bazel run --config=opt //examples/rl
```

Train a ~10M-parameter character-level GPT and sample from it (`[steps] [seed]`):

```sh
bazel run --config=opt //examples/char_gpt -- 200 0
```
