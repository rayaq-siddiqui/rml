# Architecture

`rml` has two jobs that share one codebase: readable reference implementations of the
concepts on https://rayaq.ca/ml-models, and a CPU-first LLM inference engine. They meet
in the tensor type. Training code (autograd, `nn`, `optim`) is written for clarity; the
decode loop calls fused kernels that are tested against the readable
versions.

## Module layering

Each module is a directory under `rml/` with one Bazel `cc_library` per header. A module
may depend only on modules above it in this list:

| Module | Contents | Depends on |
|---|---|---|
| `core` | `Status` / `Expected`, `RML_CHECK`, `DType`, aligned allocator and `Arena`, `Shape`, `Tensor`, elementwise ops and reductions, `ThreadPool` | — |
| `linalg` | `GemmRef`, `Gemm`, `MatMul`, later LU / QR / Cholesky / eigen / SVD | core |
| `random` | Philox RNG, distributions | core |
| `autograd` | Tape, `Variable`, differentiable ops, gradient checker | core, linalg |
| `nn`, `losses`, `optim` | Modules, losses, optimizers | autograd, random |
| `data`, `metrics`, `classical` | Datasets and loaders, metrics, classical models | core, linalg, random |
| `retrieval` | Exact (`FlatIndex`) and inverted-file (`IvfIndex`) nearest-neighbour search over embeddings | core, classical |
| `quant` | Q8_0 / Q4 quantize and dequantize, quantized dot products with their kernel dispatch | core |
| `io` | Checkpoints, safetensors and GGUF over `mmap` | core |
| `llm` | Tokenizers, config-driven `DecoderLM`, KV cache, sampling, chat templates | core, linalg, io, quant |
| `graph` | Loads and runs rml-graph models exported from PyTorch, JAX and TensorFlow ([`graph_ir.md`](graph_ir.md)) | core, linalg, io |
| `fuzz` | Tests only: damaged copies of the fixtures for every file loader ([SECURITY](SECURITY.md)) | graph, io, llm |

`examples/` holds entry points (training demos, `rml-chat`). They parse flags and print;
all logic they call lives in a library so it can be unit-tested.

## Tensors

A `Tensor` is a typed, strided view into shared `Storage`:

- `Storage` owns a 64-byte aligned heap buffer, or wraps external memory (an `mmap`ed
  weight file) and holds a keep-alive handle for it.
- `Tensor` = storage pointer + `DType` + `Shape` + `Strides` (in elements) + element
  offset. Copying a `Tensor` copies the handle, not the data.
- `Reshape` (when strides allow), `View`, `Transpose`, `Permute`, `Slice`, `Select`,
  `Squeeze`, `Unsqueeze` and `Expand` return views; `Contiguous`, `Clone` and `To`
  copy. A broadcast (`Expand`) is a stride of 0.
- Quantized dtypes (`Q8_0`, `Q4_0`) are stored as blocks of 32 elements. Views may not
  split a block, so the last axis can be sliced only on block boundaries and never
  transposed.

Ops in `rml/core/ops.h` and `rml/linalg/matmul.h` accept any strided input and return a
new contiguous tensor. Strided iteration goes through `internal::ForEachRow`, which
visits each innermost row with per-operand offsets, so every op has one inner loop over
a row instead of index arithmetic per element.

## Errors

- Recoverable failures (bad file, unsupported config) return `rml::Status` or `rml::Expected<T>`. Nothing in the library throws.
- Programmer errors (shape mismatch, wrong dtype, out-of-range axis) fail an
  `RML_CHECK`, which prints the condition and message and aborts. `RML_DCHECK` is the
  debug-only form for hot paths. Death tests cover the checks. An allocation that fails
  also aborts.
- Contents of a file are never a programmer error: loaders check every count, offset,
  shape and id before the code that would `RML_CHECK` it.

## Memory

- Tensor buffers come from `AlignedAlloc`, which keeps process-wide counters
  (`GetAllocationStats`). The decode loop's zero-allocation guarantee is a test: run
  N tokens, assert the allocation count did not change.
- Per-step scratch (attention scores, quantized activations) comes from an `Arena`
  that is reset at the start of each step; its high-water mark is sized once at load.
- Weights are never copied into the heap. `io` maps the file and creates tensors that
  wrap the mapped pages, so resident memory is the pages the OS has faulted in. See
  [models.md](models.md) for the budget.

## Threads

`ThreadPool` keeps `n - 1` workers parked on a condition variable; the calling thread is
the n-th. `ParallelFor(begin, end, grain, fn)` cuts the range into at most four chunks
per thread, never smaller than `grain`, and threads claim chunks from an atomic counter.
The chunk boundaries depend only on the range, the grain and the thread count, so
results are bit-for-bit reproducible for a fixed thread count. A dispatch allocates
nothing, and a `ParallelFor` issued from inside a parallel region runs inline, so
kernels can be composed without deadlock or oversubscription. The default pool is sized
by `RML_NUM_THREADS` or the hardware concurrency.

## Kernels and dispatch

Every optimized kernel has a scalar reference in the same module and a test comparing
the two over a sweep of shapes (exact for integer kernels, a stated tolerance for
floating point). On x86-64 the implementation is chosen at run time from what the CPU
supports (AVX2, AVX-512, AMX); on ARM it is chosen by compile-time feature checks such as
`__ARM_NEON`. There is no GPU backend.
[kernels.md](kernels.md) records each kernel's tiling and measured speed.

## Decode loop (Phase 4–5)

1. Load: parse the config, `mmap` the weights, build the tokenizer, size the KV cache
   and the step arena from the config.
2. Prefill: run the prompt through GEMM-shaped kernels, many tokens at a time;
   compute logits only for the last position.
3. Decode: per token, for each layer run RMSNorm + quantize, the QKV GEMV, RoPE in
   place, append to the KV cache, fused attention, the output GEMV and residual add,
   then RMSNorm + quantize and the SwiGLU FFN; then the final norm, the LM head and
   sampling. Every buffer is preallocated; the loop allocates nothing.

## Example: rml in your own project

A program that sorts support tickets with a local model, in a repository of its own. Put these four
files next to a checkout of rml, with a model from [models.md](models.md).

`MODULE.bazel` (`git_override` with a commit works in place of the path):

```python
module(name = "support_bot")

bazel_dep(name = "rules_cc", version = "0.1.1")
bazel_dep(name = "rml")
local_path_override(module_name = "rml", path = "../rml")
```

`.bazelrc`:

```text
build --cxxopt=-std=c++20 --host_cxxopt=-std=c++20 -c opt
```

`BUILD.bazel`:

```python
load("@rules_cc//cc:defs.bzl", "cc_binary")

cc_binary(
    name = "triage",
    srcs = ["triage.cc"],
    deps = [
        "@rml//rml/core:status",
        "@rml//rml/io:gguf",
        "@rml//rml/llm:chat_template",
        "@rml//rml/llm:decoder",
        "@rml//rml/llm:generation",
        "@rml//rml/llm:gguf_tokenizer",
        "@rml//rml/llm:sampler",
        "@rml//rml/llm:tokenizer",
    ],
)
```

`triage.cc`:

```cpp
// Labels support tickets, one per line of standard input.
#include <iostream>
#include <string>
#include <vector>

#include "rml/core/status.h"
#include "rml/io/gguf.h"
#include "rml/llm/chat_template.h"
#include "rml/llm/decoder.h"
#include "rml/llm/generation.h"
#include "rml/llm/gguf_tokenizer.h"
#include "rml/llm/sampler.h"
#include "rml/llm/tokenizer.h"

rml::Status Triage(const std::string& path) {
  RML_ASSIGN_OR_RETURN(rml::io::GgufReader gguf, rml::io::GgufReader::Open(path));
  RML_ASSIGN_OR_RETURN(rml::llm::Tokenizer tokenizer, rml::llm::LoadGgufTokenizer(gguf));
  RML_ASSIGN_OR_RETURN(rml::llm::DecoderLM model,
                       rml::llm::DecoderLM::FromGguf(std::move(gguf)));
  rml::llm::SamplerConfig greedy;
  greedy.temperature = 0;
  RML_ASSIGN_OR_RETURN(rml::llm::Session session,
                       rml::llm::Session::Create(model, greedy, /*context_size=*/2048,
                                                 tokenizer.eos_ids()));
  for (std::string ticket; std::getline(std::cin, ticket);) {
    const std::vector<rml::llm::ChatMessage> messages = {
        {"system",
         "Classify the customer's message as exactly one of: billing, bug, shipping, other. "
         "Reply with that word only. /no_think"},
        {"user", ticket}};
    RML_ASSIGN_OR_RETURN(const std::string prompt,
                         rml::llm::FormatChat(rml::llm::ChatFormat::kChatMl, messages));
    std::string label;
    // The session keeps the instructions cached, so each ticket costs only its own words.
    RML_RETURN_IF_ERROR(session
                            .Generate(tokenizer.Encode(prompt), /*max_new_tokens=*/16,
                                      [&](rml::llm::TokenId id) {
                                        if (tokenizer.TypeOf(id) == rml::llm::TokenType::kNormal) {
                                          label += tokenizer.TokenBytes(id);
                                        }
                                        return true;
                                      })
                            .status());
    std::cout << label.substr(label.find_last_of('\n') + 1) << "\t" << ticket << std::endl;
  }
  return rml::OkStatus();
}

int main(int argc, char** argv) {
  const rml::Status status = Triage(argc > 1 ? argv[1] : "model.gguf");
  if (!status.ok()) std::cerr << status.ToString() << "\n";
  return status.ok() ? 0 : 1;
}
```

```sh
bazel build //:triage
printf 'I was charged twice for my March invoice.\nThe app crashes when I open the camera.\n' |
    bazel-bin/triage ../rml/models/gguf/Qwen3-8B-Q4_K_M.gguf
```

The path through the layers above: `io` maps the file, `llm` builds the tokenizer and decoder over
the mapped weights, and one `Session` holds the KV cache that every ticket shares. Use the 8B
model: Qwen3 0.6B answers "other" to everything here.
