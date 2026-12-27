# rml

A machine learning library written from scratch in C++20, with two goals:

1. **Teach by implementing.** Every concept on [rayaq.ca/ml-models](https://rayaq.ca/ml-models)
   gets a clean, readable, tested implementation, and each module links the page it
   implements.
2. **Run modern LLMs fast on a laptop.** Load open-weight decoder-only models (Llama 3.1 8B,
   Qwen3 8B) by `mmap` and decode within ~1.5× of llama.cpp on an ordinary 16 GB
   computer (Linux x86-64 first), under ~11 GB of memory.

There are no ML dependencies: tensors, autograd, kernels, quantization, tokenizers and the
model runtime are all here.

> **Status:** Phases 1–7 are done apart from optional macOS work (the Metal backend); see [docs/progress.md](docs/progress.md).

## Build

rml builds with [Bazel](https://bazel.build). Install
[bazelisk](https://github.com/bazelbuild/bazelisk) (`brew install bazelisk`), which picks
up the version pinned in `.bazelversion`.

```sh
bazel test //...                  # build and run every test
bazel test --config=opt //...     # optimized build
bazel test --config=asan //...    # AddressSanitizer (also: ubsan, tsan)
```

Requires a C++20 compiler: Apple Clang 15+, Clang 16+ or GCC 13+.

## Use it for something real

Each command runs as written from the repository root, on Linux
x86-64 with 16 GB of memory.

**Get a model.** Qwen3 8B at 4 bits, a 5 GB file (Apache-2.0):

```sh
mkdir -p models/gguf
curl -L -o models/gguf/Qwen3-8B-Q4_K_M.gguf \
    https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf
```

**1. Ask questions about a document, privately.** Nothing leaves the machine. The document is read
once; later questions cost only their own words:

```sh
bazel run --config=opt //examples/ask_file:ask-file -- \
    $PWD/models/gguf/Qwen3-8B-Q4_K_M.gguf $PWD/docs/models.md \
    "Which model does not fit in 16 GB, and why? /no_think" \
    "How much memory does Qwen3 8B need at Q4_K_M with an 8K context? /no_think"
```

```text
The **Qwen3-30B-A3B** model does not fit in 16 GB. This is because, even when quantized to Q4_K_M,
the total memory required is approximately **19 GB**, which exceeds the 11 GB budget [...]
[read 2086 tokens (0 reused) in 41.75 s]

Qwen3 8B needs approximately **6.8 GB** of memory at Q4_K_M with an 8K context.
[read 32 tokens (2063 reused) in 0.78 s]
```

**2. Chat, or get one answer in a script.** Leave out `--prompt` for a conversation. `/no_think` is
Qwen3's switch to answer without reasoning first:

```sh
bazel run --config=opt //examples/rml_chat:rml-chat -- \
    $PWD/models/gguf/Qwen3-8B-Q4_K_M.gguf --temp 0 \
    --prompt "Rewrite politely, in two sentences: your invoice is late again, pay by Friday. /no_think"
```

**3. Predict who will cancel, from a CSV.** Any CSV with a yes/no column works. This one is IBM's
sample of 7,043 telecom customers:

```sh
curl -L -o models/churn.csv \
    https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
bazel run --config=opt //examples/tabular -- $PWD/models/churn.csv Churn
```

```text
5634 training rows, 1409 test rows, 45 features; predicting Churn = Yes
model                 accuracy   roc auc
always the majority      0.735     0.500
logistic regression      0.796     0.833
gradient boosting        0.784     0.822
```

**4. Ship a PyTorch model without Python.** Train in PyTorch, export once, and serve it from C++:
[a complete example](docs/graph_ir.md#example-train-in-pytorch-serve-from-c) on the same customers.

To call rml from your own C++ project, see
[using rml as a library](docs/architecture.md#example-rml-in-your-own-project).

## Learn from it

Each demo trains one kind of model from scratch and prints what it learned.

Train a small MLP on synthetic digits (about 99% test accuracy in a few seconds):

```sh
bazel run --config=opt //examples/mlp
```

Train a small CNN and an MLP baseline on glyphs at random positions (the CNN reaches
about 94% with a quarter of the parameters; the MLP stays under 40%):

```sh
bazel run --config=opt //examples/cnn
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

## Models

| Model | Formats | Status |
|---|---|---|
| Llama 3.1 8B Instruct | GGUF Q4_K_M, Q8_0; safetensors bf16 | same code path as Qwen3; not yet run on the real weights (gated download) |
| Qwen3 8B | GGUF Q4_K_M | runs, benchmarked against llama.cpp |
| OLMoE-1B-7B (MoE) | GGUF Q4_K_M, Q8_0; safetensors bf16 | golden-tested on the Instruct checkpoint (worst logit error 1.3e-4) |
| SmolLM2-135M, TinyLlama 1.1B | safetensors, GGUF | test models |

[docs/models.md](docs/models.md) has the memory math for each model on a 16 GB machine.

## Models from PyTorch, JAX and TensorFlow

`rml/graph` runs models defined in a Python framework. `tools/rml_export/` traces them
offline into the rml-graph format ([`docs/graph_ir.md`](docs/graph_ir.md)): a JSON op
list plus mmap'd safetensors weights. After that, rml runs them with no Python. Each
framework has two routes into the format. One reads the framework's own traced graph
(torch.export, jaxprs, frozen TensorFlow GraphDefs). The other goes through StableHLO,
the MLIR dialect all three lower to (torch-mlir, `jax.export`, XLA's StableHLO stage).

```sh
python3.12 -m venv ~/.venvs/rml-export   # numpy 2.5 and the pinned frameworks need Python 3.12+
~/.venvs/rml-export/bin/pip install -r tools/requirements-export.txt
~/.venvs/rml-export/bin/python tools/make_graph_fixtures.py   # re-export rml/graph/testdata
bazel test //rml/graph:golden_test
~/.venvs/rml-export/bin/python tools/cross_framework_test.py  # PyTorch, JAX, TF and rml agree on every zoo model
~/.venvs/rml-export/bin/python tools/rml_infer_example.py     # one model in all three frameworks; asserts every lowered output agrees
bazel run --config=opt //examples/graph_run:rml-graph-run -- \
  $PWD/rml/graph/testdata/torch_cnn --inputs $PWD/rml/graph/testdata/torch_cnn.golden.safetensors \
  --check --bench 100 --threads 1    # one line of JSON: max error, load time, latency quantiles
```

## Benchmarks

Qwen3 8B at 4 bits against llama.cpp, same file, 4 vCPUs of an AVX-512 Xeon: rml writes 7.7
tok/s to llama.cpp's 4.9 and reads a prompt at 53 tok/s to 48, in 4.7 GB of memory to 9.6.
Details and limits: [`docs/bench/llm.md`](docs/bench/llm.md).

Models exported from PyTorch, JAX and TensorFlow, timed in each framework (eager and compiled)
and in rml: [`docs/bench/frameworks.md`](docs/bench/frameworks.md). To regenerate:

```sh
bazel build --config=opt //examples/graph_run:rml-graph-run
~/.venvs/rml-export/bin/python tools/bench_frameworks.py
```

## Layout

```
rml/<module>/   Headers, sources, tests and benchmarks side by side
examples/       Runnable programs
tools/          Python scripts for fixtures and model downloads (not needed to build)
docs/           Progress, architecture, models and kernel notes
```

## Dependencies

| Dependency | Use | License |
|---|---|---|
| [GoogleTest](https://github.com/google/googletest) | Unit tests (test only) | BSD-3-Clause |
| [Google Benchmark](https://github.com/google/benchmark) | Benchmarks (benchmark only) | Apache-2.0 |
| [nlohmann/json](https://github.com/nlohmann/json) | safetensors headers, model configs | MIT |
| [rules_cc](https://github.com/bazelbuild/rules_cc), [platforms](https://github.com/bazelbuild/platforms) | Bazel rules | Apache-2.0 |
| Accelerate, Metal | Optional macOS backends | System frameworks |
| [NumPy](https://numpy.org), [PyTorch](https://pytorch.org), [JAX](https://github.com/jax-ml/jax), [TensorFlow](https://www.tensorflow.org) | Offline model export and framework benchmarks (`tools/` only, never built or linked) | BSD-3-Clause, BSD-3-Clause, Apache-2.0, Apache-2.0 |
| [torch-mlir](https://github.com/llvm/torch-mlir) | PyTorch to StableHLO for the StableHLO export route (`tools/` only) | Apache-2.0 with LLVM Exceptions, or BSD-style |

All are permissive and compatible with this project's license.

## License

[Apache License 2.0](LICENSE).
