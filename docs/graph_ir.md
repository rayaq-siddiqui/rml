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

## Example: train in PyTorch, serve from C++

Predict which telecom customers cancel. Set up once, from the repository root:

```sh
python3.12 -m venv ~/.venvs/rml-export
~/.venvs/rml-export/bin/pip install -r tools/requirements-export.txt
curl -L -o models/churn.csv \
    https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
```

Save this as `models/train_churn.py`. The scaling is part of the module, so C++ callers pass raw
values. The export fixes the batch size, here 64:

```python
import csv, sys
import numpy as np, torch
sys.path.insert(0, "tools/rml_export")
import from_torch
from common import write_safetensors

rows = list(csv.DictReader(open("models/churn.csv")))
x = np.array([[float(r["tenure"]), float(r["MonthlyCharges"]), r["Contract"] == "Month-to-month",
               r["InternetService"] == "Fiber optic", r["PaymentMethod"] == "Electronic check"]
              for r in rows], np.float32)
y = np.array([r["Churn"] == "Yes" for r in rows], np.float32)
mean, std = x.mean(0), x.std(0)

class Churn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean))
        self.register_buffer("std", torch.tensor(std))
        self.net = torch.nn.Sequential(torch.nn.Linear(5, 32), torch.nn.GELU(), torch.nn.Linear(32, 1))
    def forward(self, x):
        return torch.sigmoid(self.net((x - self.mean) / self.std)).squeeze(-1)

torch.manual_seed(0)
model = Churn()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(200):
    optimizer.zero_grad()
    loss = torch.nn.functional.binary_cross_entropy(model(torch.tensor(x)), torch.tensor(y))
    loss.backward()
    optimizer.step()

batch = torch.tensor(x[:64])
from_torch.export(model, (batch,)).write("models/churn")            # churn.json + churn.safetensors
with torch.no_grad():
    write_safetensors("models/churn.check.safetensors",             # inputs and PyTorch's answers
                      [("input.0", x[:64]), ("output.0", model(batch).numpy())])
print(f"loss {loss.item():.3f}; exported")
```

Train and export, then run it with no Python. `--check` compares rml's answers with PyTorch's:

```sh
~/.venvs/rml-export/bin/python models/train_churn.py
bazel run --config=opt //examples/graph_run:rml-graph-run -- $PWD/models/churn \
    --inputs $PWD/models/churn.check.safetensors --check --bench 1000 --threads 1
```

On a 2.1 GHz Xeon that reports a largest difference of 9e-8 and 7 µs for the batch of 64. The same
from your own program, with `@rml//rml/graph:graph`, `@rml//rml/graph:executor` and
`@rml//rml/core:tensor` as dependencies:

```cpp
rml::Expected<rml::graph::Graph> graph = rml::graph::LoadGraph("models/churn");
if (!graph.has_value()) return graph.status();
rml::Expected<rml::graph::Executor> model = rml::graph::Executor::Create(*std::move(graph));
if (!model.has_value()) return model.status();

rml::Tensor customers = rml::Tensor::Zeros({64, 5});
float* row = customers.data<float>();
row[0] = 2;      // months as a customer
row[1] = 89.5f;  // monthly charge
row[2] = 1;      // pays month to month
row[3] = 1;      // fibre
row[4] = 1;      // pays by electronic check
rml::Expected<std::vector<rml::Tensor>> out = model->Run({{customers}});
if (!out.has_value()) return out.status();
const float risk = (*out)[0].data<float>()[0];  // chance that this customer leaves
```
