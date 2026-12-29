# Release notes

## v0.1.0 (draft, not released)

The first public version of rml: an ML library written from scratch that you can read and learn from,
and that is also fast.

**To read.** Tensors, reverse-mode autograd, neural network layers and optimizers, classical models
(linear models, trees, boosting, SVMs, clustering, PCA), metrics, retrieval and quantization in C++20,
each with tests and a link to the page that explains it. There are 28
[training demos](demos.md), from a small MLP to diffusion, a character-level GPT and reinforcement
learning.

**To run.**

- LLM inference on the CPU from GGUF and safetensors files, mapped into memory rather than copied. A
  chat program, and an example that answers questions about a document.
- Models exported from PyTorch, JAX and TensorFlow, run without Python.
- x86-64 kernels for AVX2, AVX-512 VNNI and AMX, chosen at run time. Measurements, with the
  machine and the method: [LLMs against llama.cpp](bench/llm.md), [exported models against the
  frameworks](bench/frameworks.md).

**Tested on real weights:** Qwen3 0.6B and 8B, SmolLM2 135M, TinyLlama 1.1B, OLMoE 1B-7B, Gemma 3 1B.
Llama 3.1 8B and Mistral use the same code but have not been run on their real weights.

**Know before you use it**

- PyTorch does far more. rml has no GPU support and no Python API, and trains on the CPU only.
- llama.cpp was still faster at writing replies from Q8_0 files when last measured, and supports many
  more models.
- All timings come from shared cloud machines, not from a desktop or laptop.
- Linux x86-64 is the tested platform. macOS on Apple Silicon should build, but its fast paths are
  less tested. Windows is untested.
- APIs will change without notice before 1.0.
- Files are checked for damage when loaded, but no outside party has audited the loaders: see
  [SECURITY](SECURITY.md).

### Example: use this version in your project

After the release, pin the tag in `MODULE.bazel`, then follow
[rml in your own project](architecture.md#example-rml-in-your-own-project):

```python
bazel_dep(name = "rml")
git_override(
    module_name = "rml",
    remote = "https://github.com/rayaq-siddiqui/rml.git",
    tag = "v0.1.0",
)
```
