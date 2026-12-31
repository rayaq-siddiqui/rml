# rml

An ML library written from scratch that you can read and learn from, and that is also fast.

> **Heavily under construction.** The goal is full feature parity with PyTorch, JAX and TensorFlow on
> Linux by the end of June 2027, as one Python library that can run on backends written in different
> languages: C++ first, then [Blood](https://github.com/anomalyco/blood). rml is far from that today: it
> is C++ only, with missing features, bugs and breaking changes. [docs/backends.md](docs/backends.md)
> explains the plan, and [docs/progress.md](docs/progress.md) shows what works and what comes next.

rml is a C++20 library with two jobs:

- **Read it.** Tensors, autograd, neural network layers, classical models, tokenizers, quantization
  and LLM inference are implemented here, in plain C++, with tests next to the code. Each module
  links the page of [rayaq.ca/ml-models](https://rayaq.ca/ml-models) that explains the idea.
- **Run it.** It loads open-weight LLMs such as Qwen3 8B from a GGUF or safetensors file and chats on
  an ordinary CPU, and it runs models exported from PyTorch, JAX and TensorFlow without Python.

There are no ML dependencies: no libtorch, ggml, ONNX Runtime, Eigen or BLAS. The library links only
the C++ standard library and a JSON parser.

**What it is not.** PyTorch does far more: rml has no GPU support and no Python API, and it covers a
short list of models. llama.cpp supports many more models and machines, and was still faster at
writing replies from 8-bit (Q8_0) files when last measured. This is an early release (0.1): APIs
will change, and it is developed and measured on Linux x86-64. Its file loaders are tested on
damaged files but have had no outside audit, so read [SECURITY](docs/SECURITY.md) before opening a
model you do not trust.

## Quick start

You need Linux x86-64, a C++20 compiler (GCC 13+ or Clang 16+; on Ubuntu 24.04,
`sudo apt install g++ git curl`) and [bazelisk](https://github.com/bazelbuild/bazelisk), which
downloads the right version of the [Bazel](https://bazel.build) build tool:

```sh
mkdir -p ~/.local/bin && export PATH=~/.local/bin:$PATH
curl -L -o ~/.local/bin/bazel \
    https://github.com/bazelbuild/bazelisk/releases/latest/download/bazelisk-linux-amd64
chmod +x ~/.local/bin/bazel
git clone https://github.com/rayaq-siddiqui/rml.git && cd rml
```

Train a small network on synthetic digits, about 99% test accuracy in a few seconds:

```sh
bazel run --config=opt //examples/mlp
```

Chat with a small LLM, a 0.6 GB download (Apache-2.0). Type a message, or an empty line to leave:

```sh
mkdir -p models/gguf
curl -L -o models/gguf/Qwen3-0.6B-Q8_0.gguf \
    https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
bazel run --config=opt //examples/rml_chat:rml-chat -- $PWD/models/gguf/Qwen3-0.6B-Q8_0.gguf
```

macOS on Apple Silicon should build with Apple Clang 15+ (`brew install bazelisk`), but is tested
less often and not tuned.

## Read it

| To learn about | Start at |
|---|---|
| Tensors, strides, views | [`rml/core/tensor.h`](rml/core/tensor.h) |
| Backpropagation | [`rml/autograd/variable.h`](rml/autograd/variable.h), then [`examples/mlp`](examples/mlp) |
| Trees, boosting, SVMs, PCA | [`rml/classical`](rml/classical) |
| A transformer you can train | [`examples/char_gpt`](examples/char_gpt) |
| How an LLM turns a prompt into text | [`rml/llm/decoder.cc`](rml/llm/decoder.cc), then [`rml/llm/generation.cc`](rml/llm/generation.cc) |
| Tokenizers | [`rml/llm/tokenizer.cc`](rml/llm/tokenizer.cc) |
| Making kernels fast | [docs/kernels.md](docs/kernels.md) |

[docs/demos.md](docs/demos.md) lists 28 training demos, from an RNN to diffusion and
reinforcement learning, each one command. [docs/architecture.md](docs/architecture.md) explains how
the modules fit together.

## Use it for something real

These run from the repository root. The first two need 16 GB of memory and Qwen3 8B at 4 bits, a 5 GB
file (Apache-2.0):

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
mkdir -p models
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

## Speed

Measured on shared 4-vCPU cloud machines (AVX-512 Xeon), not on a desktop or laptop:

- **LLMs.** Qwen3 8B at 4 bits, same file: rml wrote 7.7 tokens/s to llama.cpp's 4.9, and read the
  prompt at 53 to 48. With 8-bit weights on a smaller model llama.cpp wrote faster, 74 tokens/s to
  63. Tables, method and limits: [docs/bench/llm.md](docs/bench/llm.md).
- **Exported models.** Nineteen small models against PyTorch, JAX and TensorFlow, including the
  cells rml loses: [docs/bench/frameworks.md](docs/bench/frameworks.md).

Both pages have the commands to repeat the measurement on your machine.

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

## Layout

```
rml/<module>/   Headers, sources, tests and benchmarks side by side
examples/       Runnable programs
tools/          Python scripts for fixtures and model downloads (not needed to build)
docs/           Architecture, models, kernels, benchmarks, progress
```

## Contributing

Bug reports and questions are welcome as [issues](https://github.com/rayaq-siddiqui/rml/issues). Pull
requests from other people are not accepted for now: see [CONTRIBUTING](docs/CONTRIBUTING.md). Run the
tests with `bazel test //...`. Report security problems [privately](docs/SECURITY.md). What is done and what
is next is in [docs/progress.md](docs/progress.md).

## Dependencies

| Dependency | Use | License |
|---|---|---|
| [GoogleTest](https://github.com/google/googletest) | Unit tests (test only) | BSD-3-Clause |
| [Google Benchmark](https://github.com/google/benchmark) | Benchmarks (benchmark only) | Apache-2.0 |
| [nlohmann/json](https://github.com/nlohmann/json) | safetensors headers, model configs (the only one linked into the library) | MIT |
| [rules_cc](https://github.com/bazelbuild/rules_cc), [platforms](https://github.com/bazelbuild/platforms) | Bazel rules | Apache-2.0 |
| [NumPy](https://numpy.org), [PyTorch](https://pytorch.org), [JAX](https://github.com/jax-ml/jax), [TensorFlow](https://www.tensorflow.org) | Offline model export and framework benchmarks (`tools/` only, never built or linked) | BSD-3-Clause, BSD-3-Clause, Apache-2.0, Apache-2.0 |
| [torch-mlir](https://github.com/llvm/torch-mlir) | PyTorch to StableHLO for the StableHLO export route (`tools/` only) | Apache-2.0 with LLVM Exceptions, or BSD-style |
| [GGUF](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py), [tokenizers](https://github.com/huggingface/tokenizers), [SentencePiece](https://github.com/google/sentencepiece), [scikit-learn](https://scikit-learn.org), [regex](https://github.com/mrabarnett/mrab-regex) | Writing test fixtures (`tools/` only) | MIT, Apache-2.0, Apache-2.0, BSD-3-Clause, Apache-2.0 and CNRI-Python |

All are permissive and compatible with this project's license. Notices for data the repository
contains are in [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md). Models and datasets that
the examples download have licenses of their own.

## License

[Apache License 2.0](LICENSE).
