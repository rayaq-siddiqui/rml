# rml-graph: the exported model format

Models written in PyTorch, JAX or TensorFlow reach rml as a graph file. The exporters in
`tools/rml_export/` (offline, Python) trace the framework's model into a flat list of
ops. `rml/graph` (C++, no Python) loads that list and runs it on rml's kernels.
Inference only: there is no backward pass in the format.

There are two routes from a framework to the format:

- **Direct.** `from_torch.py` walks `torch.export`'s ATen graph, `from_jax.py` the jaxpr,
  and `from_tf.py` the frozen GraphDef. Each keeps the framework's high-level ops where the
  IR has them (`scaled_dot_product_attention`, `layer_norm`, `gelu`).
- **StableHLO.** `from_stablehlo.py` imports the StableHLO module each framework's own
  compiler path produces: torch-mlir's FX importer, `jax.export`, and
  `tf.function(jit_compile=True).experimental_get_compiler_ir(...)(stage="stablehlo")`.
  It parses the module with the MLIR Python bindings in jaxlib. `func.call` and composites
  are inlined, and `stablehlo.while` is unrolled by constant-folding its counter. A full
  descending `sort` becomes `top_k`, and a constant-index `gather` along adjacent axes becomes
  one flattened `gather`.

Both routes end in the same clean-up passes (`passes.py`). The passes fold shapes, sink
transposes, drop broadcasts that the reader's own broadcasting covers, shrink constants
folded from broadcasts, and fuse `sum / N` into `reduce_mean` and the max-subtract,
exp, sum, divide chain into `softmax`. Every fixture exists for both routes
(`stablehlo_<framework>_<model>`), and the cross-framework tests require them to agree.

A model is two files that share a stem:

- `<stem>.json` holds the graph: values, nodes, inputs, outputs.
- `<stem>.safetensors` holds every weight and large constant. It is loaded by `mmap`.

## JSON layout

```json
{
  "format": "rml-graph",
  "version": 1,
  "producer": "torch 2.9.0",
  "values": [
    {"name": "x", "dtype": "f32", "shape": [1, 784]},
    {"name": "fc1.weight", "dtype": "f32", "shape": [784, 128]},
    {"name": "v2", "dtype": "f32", "shape": [1, 128]}
  ],
  "inputs": [0],
  "outputs": [2],
  "constants": [
    {"value": 1, "tensor": "fc1.weight"},
    {"value": 5, "data": [0.5]}
  ],
  "nodes": [
    {"op": "matmul", "inputs": [0, 1], "outputs": [2], "attrs": {}}
  ]
}
```

- `values` lists every tensor in the graph. A value's id is its index in the list, and
  every value is produced exactly once: as a graph input, a constant, or a node output.
  `shape` is static. Exporters trace at a fixed batch size.
- `constants` binds a value to a tensor in the safetensors file (`tensor`), or to inline
  row-major `data` for small literals.
- `nodes` are in topological order: a node may only read values defined before it.
- `dtype` is `"f32"` or `"i32"`. Exporters turn booleans into f32 masks (0 or 1) and
  64-bit integers into i32.

The loader rejects unknown ops, wrong arity, missing or malformed attributes, values
defined twice or read before definition, and any recorded shape that disagrees with
rml's own shape inference. Each of these fails with a `Status`. Nothing aborts at run
time on a graph that loaded.

## Ops

Binary ops broadcast with NumPy rules. Axes may be negative. Unless stated otherwise,
inputs and outputs are f32, and each op has one output. A node lists exactly as many
outputs as its op produces.

| Op | Inputs | Attributes | Notes |
|---|---|---|---|
| `neg` `abs` `exp` `log` `sqrt` `rsqrt` `tanh` `sigmoid` `relu` `silu` `erf` `sin` `cos` | x | — | elementwise |
| `gelu` | x | `approximate`: `"tanh"` or `"none"` | `"none"` is the erf form |
| `pow` | x | `exponent`: float | scalar exponent only |
| `clamp` | x | `min`, `max`: float | |
| `add` `sub` `mul` `div` `maximum` `minimum` | a, b | — | |
| `greater` `greater_equal` `less` `less_equal` `equal` | a, b | — | f32 mask |
| `where` | cond, a, b | — | a where cond ≠ 0 |
| `reduce_sum` `reduce_mean` `reduce_max` `reduce_min` | x | `axes`: [int], `keep_dims`: bool | |
| `top_k` | x | `k`: int | two outputs: the k largest values along the last axis (descending) and their i32 indices; ties go to the lower index |
| `argmax` | x | `axis`: int, `keep_dims`: bool | i32 out |
| `softmax` `log_softmax` | x | `axis`: int | |
| `layer_norm` | x, [weight, bias] | `num_axes`: int, `eps`: float | normalizes the last `num_axes` axes |
| `rms_norm` | x, [weight] | `eps`: float | x / sqrt(mean(x²) + eps) over the last axis |
| `matmul` | a, b | — | NumPy `matmul` |
| `conv2d` | x, w, [bias] | `stride`, `padding`: int | NCHW, OIHW, square kernel, symmetric zero padding |
| `max_pool2d` | x | `kernel`, `stride`: int | NCHW, no padding |
| `avg_pool2d` | x | `kernel`, `stride`: int | NCHW, no padding |
| `sdpa` | q, k, v, [mask] | `causal`: bool, `scale`: float (default 1/√D) | softmax(q kᵀ scale + mask) v; mask broadcasts to [Tq, Tk] |
| `reshape` | x | `shape`: [int] | also flatten |
| `squeeze` `unsqueeze` | x | `axis`: int | remove or insert a size-1 axis |
| `transpose` | x | `perm`: [int] | output axis i is input axis `perm[i]` |
| `broadcast_to` | x | `shape`: [int] | |
| `slice` | x | `axes`, `starts`, `ends`, `steps`: [int] | Python slicing per axis |
| `concat` | x0, x1, ... | `axis`: int | |
| `gather` | x, index (i32) | `axis`: int | NumPy `take` |
| `iota` | — | `shape`: [int], `axis`: int, `dtype` | 0, 1, ... along `axis` |
| `convert` | x | `dtype`: `"f32"` or `"i32"` | float to int truncates |

The set is kept small on purpose. Exporters lower framework ops onto it. For example,
JAX's `dot_general` becomes `transpose` + `reshape` + `matmul`, and TensorFlow's NHWC
convolutions become `transpose` + `conv2d` + `transpose`, with adjacent inverse
transposes folded away. An op an exporter cannot lower fails the export with the
framework's op name. There is no silent fallback.

## Execution

`rml::graph::Executor` runs the nodes in order. Each op calls the existing readable
kernels (`rml/core/ops.h`, `rml::linalg::MatMul`, the conv and pool from `rml/nn`). A
value is released after its last reader, so peak memory follows the graph's live set,
not its total size. Views (`reshape` of a contiguous tensor, `transpose`, `slice`,
`broadcast_to`) cost no copy. The executor allocates its outputs. It is a general model
runner, not the allocation-free LLM decode loop, which stays in `rml/llm`.

When every example of the batch is computed independently, the executor splits the batch
instead of each op (`rml/graph/batch_split.h`). A pass follows the batch axis through
every node, including reshapes that merge it with the sequence. If each op provably keeps
examples apart, the graph is rewritten for a part of the batch, and the threads take
parts in turn. That replaces a fork and join per op with one per run, and keeps a part's
activations in its own core's cache. A graph with an op that mixes examples, a batch of 1
or little work runs op by op as before. `ExecutorOptions::split_batch` turns it off.

Thread count comes from `RML_NUM_THREADS`, the same as the rest of rml.
