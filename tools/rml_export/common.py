"""The rml-graph builder shared by the PyTorch, JAX and TensorFlow exporters.

An exporter walks its framework's traced graph and calls Builder.op() once per
lowered op. The builder carries a concrete example value for every graph
value, computed with the NumPy reference implementations below. That gives
each value its recorded shape and dtype, lets the exporter check its lowering
against the framework node by node, and folds constants: an op whose inputs
are all constants becomes a constant itself. See docs/graph_ir.md.
"""

import json
import math
import pathlib
import struct

import numpy as np

FORMAT_VERSION = 1

# Constants with at most this many elements are written inline in the JSON.
INLINE_LIMIT = 16


class ExportError(Exception):
    """A model the exporter cannot lower, naming the framework op."""


def canonical(array):
    """Maps an array onto the IR dtypes: floats to f32, ints and bools to i32."""
    a = np.asarray(array)
    if a.dtype == np.bool_:
        return a.astype(np.float32)
    if np.issubdtype(a.dtype, np.floating):
        return a.astype(np.float32)
    if np.issubdtype(a.dtype, np.integer):
        if a.size and (a.max() > np.iinfo(np.int32).max or a.min() < np.iinfo(np.int32).min):
            raise ExportError(f"integer constant outside i32 range: {a.min()}..{a.max()}")
        return a.astype(np.int32)
    raise ExportError(f"unsupported dtype {a.dtype}")


def dtype_name(a):
    return "i32" if a.dtype == np.int32 else "f32"


# --- NumPy reference implementations of every IR op ---------------------------


def _f32(x):
    return np.asarray(x, dtype=np.float32)


def _erf(x):
    return _f32(np.vectorize(math.erf, otypes=[np.float64])(x))


def _gelu(x, approximate):
    x64 = x.astype(np.float64)
    if approximate == "tanh":
        y = 0.5 * x64 * (1 + np.tanh(math.sqrt(2 / math.pi) * (x64 + 0.044715 * x64**3)))
    else:
        y = 0.5 * x64 * (1 + np.vectorize(math.erf)(x64 / math.sqrt(2)))
    return _f32(y)


def _softmax(x, axis):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return _f32(e / e.sum(axis=axis, keepdims=True))


def _matmul(a, b):
    return _f32(np.matmul(a.astype(np.float64), b.astype(np.float64)))


def _layer_norm(x, *wb, num_axes=1, eps):
    axes = tuple(range(x.ndim - num_axes, x.ndim))
    x64 = x.astype(np.float64)
    mean = x64.mean(axis=axes, keepdims=True)
    var = ((x64 - mean) ** 2).mean(axis=axes, keepdims=True)
    y = (x64 - mean) / np.sqrt(var + eps)
    if wb:
        y = y * wb[0].reshape(x.shape[x.ndim - num_axes :]) + wb[1].reshape(x.shape[x.ndim - num_axes :])
    return _f32(y)


def _rms_norm(x, *w, eps):
    x64 = x.astype(np.float64)
    y = x64 / np.sqrt((x64**2).mean(axis=-1, keepdims=True) + eps)
    if w:
        y = y * w[0]
    return _f32(y)


def _conv2d(x, w, *b, stride=1, padding=0):
    n, c, h, wd = x.shape
    o, _, k, _ = w.shape
    xp = np.pad(x.astype(np.float64), ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    oh = (h + 2 * padding - k) // stride + 1
    ow = (wd + 2 * padding - k) // stride + 1
    cols = np.empty((n, c, k, k, oh, ow))
    for i in range(k):
        for j in range(k):
            cols[:, :, i, j] = xp[:, :, i : i + stride * oh : stride, j : j + stride * ow : stride]
    y = np.einsum("nckiyx,ocki->noyx", cols, w.astype(np.float64))
    if b:
        y = y + b[0].reshape(1, o, 1, 1)
    return _f32(y)


def _pool(x, kernel, stride, reduce):
    stride = stride or kernel
    n, c, h, w = x.shape
    oh = (h - kernel) // stride + 1
    ow = (w - kernel) // stride + 1
    win = np.empty((n, c, kernel, kernel, oh, ow), dtype=np.float64)
    for i in range(kernel):
        for j in range(kernel):
            win[:, :, i, j] = x[:, :, i : i + stride * oh : stride, j : j + stride * ow : stride]
    return _f32(reduce(win, axis=(2, 3)))


def _slice(x, axes, starts, ends, steps):
    index = [slice(None)] * x.ndim
    for a, s, e, st in zip(axes, starts, ends, steps):
        index[a] = slice(s, e, st)
    return x[tuple(index)]


def _sdpa(q, k, v, *mask, causal=False, scale=None):
    scale = 1 / math.sqrt(q.shape[-1]) if scale is None else scale
    s = np.matmul(q.astype(np.float64), np.swapaxes(k, -1, -2).astype(np.float64)) * scale
    if mask:
        s = s + mask[0]
    if causal:
        tq, tk = q.shape[-2], k.shape[-2]
        hidden = np.arange(tk)[None, :] > np.arange(tq)[:, None] + (tk - tq)
        s = np.where(hidden, -np.inf, s)
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return _f32(np.matmul(e / e.sum(axis=-1, keepdims=True), v.astype(np.float64)))


def _iota(shape, axis=0, dtype="f32"):
    shape = tuple(shape)
    r = np.arange(shape[axis]).reshape([-1 if i == axis else 1 for i in range(len(shape))])
    return np.broadcast_to(r, shape).astype(np.float32 if dtype == "f32" else np.int32)


def _gather(x, index, axis):
    if index.size and (index.min() < 0 or index.max() >= x.shape[axis]):
        raise ExportError("gather index out of range")
    return np.take(x, index, axis=axis)


def _top_k(x, k):
    order = np.argsort(-x, axis=-1, kind="stable")[..., :k]
    return np.take_along_axis(x, order, axis=-1), order.astype(np.int32)


def _mask(x):
    return x.astype(np.float32)


REFERENCE = {
    "neg": lambda x: -x,
    "abs": np.abs,
    "exp": lambda x: _f32(np.exp(x)),
    "log": lambda x: _f32(np.log(x)),
    "sqrt": lambda x: _f32(np.sqrt(x)),
    "rsqrt": lambda x: _f32(1 / np.sqrt(x.astype(np.float64))),
    "tanh": lambda x: _f32(np.tanh(x)),
    "sigmoid": lambda x: _f32(1 / (1 + np.exp(-x.astype(np.float64)))),
    "relu": lambda x: np.maximum(x, np.float32(0)),
    "silu": lambda x: _f32(x / (1 + np.exp(-x.astype(np.float64)))),
    "erf": _erf,
    "sin": lambda x: _f32(np.sin(x.astype(np.float64))),
    "cos": lambda x: _f32(np.cos(x.astype(np.float64))),
    "gelu": lambda x, approximate: _gelu(x, approximate),
    "pow": lambda x, exponent: _f32(np.power(x.astype(np.float64), exponent)),
    "clamp": lambda x, min=-np.inf, max=np.inf: _f32(np.clip(x, min, max)),
    "add": lambda a, b: _f32(a + b),
    "sub": lambda a, b: _f32(a - b),
    "mul": lambda a, b: _f32(a * b),
    "div": lambda a, b: _f32(a / b),
    "maximum": lambda a, b: _f32(np.maximum(a, b)),
    "minimum": lambda a, b: _f32(np.minimum(a, b)),
    "greater": lambda a, b: _mask(a > b),
    "greater_equal": lambda a, b: _mask(a >= b),
    "less": lambda a, b: _mask(a < b),
    "less_equal": lambda a, b: _mask(a <= b),
    "equal": lambda a, b: _mask(a == b),
    "where": lambda c, a, b: _f32(np.where(c != 0, a, b)),
    "reduce_sum": lambda x, axes, keep_dims=False: _f32(
        x.astype(np.float64).sum(axis=tuple(axes), keepdims=keep_dims)
    ),
    "reduce_mean": lambda x, axes, keep_dims=False: _f32(
        x.astype(np.float64).mean(axis=tuple(axes), keepdims=keep_dims)
    ),
    "reduce_max": lambda x, axes, keep_dims=False: _f32(x.max(axis=tuple(axes), keepdims=keep_dims)),
    "reduce_min": lambda x, axes, keep_dims=False: _f32(x.min(axis=tuple(axes), keepdims=keep_dims)),
    "argmax": lambda x, axis, keep_dims=False: np.argmax(x, axis=axis, keepdims=keep_dims).astype(np.int32),
    "softmax": lambda x, axis: _softmax(x.astype(np.float64), axis),
    "log_softmax": lambda x, axis: _f32(
        x - x.max(axis=axis, keepdims=True) - np.log(np.exp(x - x.max(axis=axis, keepdims=True)).sum(axis=axis, keepdims=True))
    ),
    "layer_norm": _layer_norm,
    "rms_norm": _rms_norm,
    "matmul": _matmul,
    "conv2d": _conv2d,
    "max_pool2d": lambda x, kernel, stride=None: _pool(x, kernel, stride, np.max),
    "avg_pool2d": lambda x, kernel, stride=None: _pool(x, kernel, stride, np.mean),
    "sdpa": _sdpa,
    "reshape": lambda x, shape: x.reshape(shape),
    "transpose": lambda x, perm: np.transpose(x, perm),
    "broadcast_to": lambda x, shape: np.broadcast_to(x, shape),
    "slice": _slice,
    "concat": lambda *xs, axis: np.concatenate(xs, axis=axis),
    "squeeze": lambda x, axis: np.squeeze(x, axis=axis),
    "unsqueeze": lambda x, axis: np.expand_dims(x, axis),
    "gather": _gather,
    "iota": _iota,
    "top_k": _top_k,
    "convert": lambda x, dtype: x.astype(np.float32 if dtype == "f32" else np.int32),
}

F32_ONLY = {
    op
    for op in REFERENCE
    if op
    not in {"reshape", "transpose", "broadcast_to", "slice", "concat", "squeeze", "unsqueeze", "gather", "iota", "convert"}
}


# --- The graph builder -------------------------------------------------------


class Builder:
    """Collects values, constants and nodes; each value has an example array."""

    def __init__(self, producer):
        self.producer = producer
        self.values = []  # [{"name", "example"}]
        self.inputs = []
        self.outputs = []
        self.constants = {}  # value id -> (array, stored name or None)
        self.nodes = []

    def _new(self, example, name=None):
        example = np.array(canonical(example), order="C")
        self.values.append({"name": name or f"v{len(self.values)}", "example": example})
        return len(self.values) - 1

    def example(self, v):
        return self.values[v]["example"]

    def shape(self, v):
        return tuple(self.example(v).shape)

    def dtype(self, v):
        return dtype_name(self.example(v))

    def is_const(self, v):
        return v in self.constants

    def input(self, example, name):
        v = self._new(example, name)
        self.inputs.append(v)
        return v

    def const(self, array, name=None):
        """A constant; `name` stores it in the weights file under that name."""
        v = self._new(array, name)
        self.constants[v] = (self.example(v), name)
        return v

    def scalar(self, value, like=None):
        dtype = np.int32 if like is not None and self.dtype(like) == "i32" else np.float32
        return self.const(np.array(value, dtype=dtype))

    def op(self, op, inputs, **attrs):
        if op not in REFERENCE:
            raise ExportError(f"rml-graph has no op {op}")
        example = REFERENCE[op](*[self.example(v) for v in inputs], **attrs)
        if all(self.is_const(v) for v in inputs):
            return self.const(example)
        if op in F32_ONLY:
            for v in inputs:
                if self.dtype(v) != "f32":
                    raise ExportError(f"{op} needs f32 inputs, got {self.dtype(v)}")
        v = self._new(example)
        self.nodes.append({"op": op, "inputs": list(inputs), "outputs": [v], "attrs": attrs})
        return v

    def op_multi(self, op, inputs, count, **attrs):
        """Like op() for an op with `count` outputs; returns their ids."""
        if op not in REFERENCE:
            raise ExportError(f"rml-graph has no op {op}")
        examples = REFERENCE[op](*[self.example(v) for v in inputs], **attrs)
        if len(examples) != count:
            raise ExportError(f"{op} produces {len(examples)} outputs, not {count}")
        if all(self.is_const(v) for v in inputs):
            return [self.const(e) for e in examples]
        outs = [self._new(e) for e in examples]
        self.nodes.append({"op": op, "inputs": list(inputs), "outputs": outs, "attrs": attrs})
        return outs

    def output(self, v):
        if v in self.constants or v in self.inputs:
            # Outputs must be produced by nodes or be inputs; route constants
            # through an identity reshape so they still count as computed.
            v = self._identity(v)
        self.outputs.append(v)

    def _identity(self, v):
        w = self._new(self.example(v))
        self.nodes.append({"op": "reshape", "inputs": [v], "outputs": [w], "attrs": {"shape": list(self.shape(v))}})
        return w

    def evaluate(self, inputs):
        """Runs the graph on new input arrays with the NumPy reference ops."""
        env = {v: canonical(a) for v, a in zip(self.inputs, inputs)}
        for v, (a, _) in self.constants.items():
            env[v] = a
        for n in self.nodes:
            out = REFERENCE[n["op"]](*[env[i] for i in n["inputs"]], **n["attrs"])
            outs = out if len(n["outputs"]) > 1 else (out,)
            for v, a in zip(n["outputs"], outs):
                env[v] = a
        return [env[v] for v in self.outputs]

    def write(self, stem):
        """Writes <stem>.json and, if any constant is stored, <stem>.safetensors."""
        from passes import run_passes  # noqa: PLC0415 (passes imports this module)

        run_passes(self)
        stem = pathlib.Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        # Renumber so ids are dense after passes removed values.
        live = sorted(set(self.inputs) | set(self.constants) | {o for n in self.nodes for o in n["outputs"]})
        ids = {v: i for i, v in enumerate(live)}
        values = []
        for v in live:
            e = self.example(v)
            values.append({"name": self.values[v]["name"], "dtype": dtype_name(e), "shape": list(e.shape)})
        constants = []
        stored = []
        for v in live:
            if v not in self.constants:
                continue
            a, name = self.constants[v]
            # JSON has no infinities, so non-finite constants go in the weights file.
            if a.size <= INLINE_LIMIT and name is None and np.all(np.isfinite(a)):
                data = a.reshape(-1).tolist()
                constants.append({"value": ids[v], "data": data})
            else:
                tensor = name or f"const.{ids[v]}"
                constants.append({"value": ids[v], "tensor": tensor})
                stored.append((tensor, a))
        graph = {
            "format": "rml-graph",
            "version": FORMAT_VERSION,
            "producer": self.producer,
            "values": values,
            "inputs": [ids[v] for v in self.inputs],
            "outputs": [ids[v] for v in self.outputs],
            "constants": constants,
            "nodes": [
                {
                    "op": n["op"],
                    "inputs": [ids[i] for i in n["inputs"]],
                    "outputs": [ids[o] for o in n["outputs"]],
                    "attrs": n["attrs"],
                }
                for n in self.nodes
            ],
        }
        stem.with_suffix(".json").write_text(dump_json(graph) + "\n")
        weights = stem.with_suffix(".safetensors")
        if stored:
            write_safetensors(weights, stored)
        elif weights.exists():
            weights.unlink()


def upsample_nearest(b, x, scale):
    """Nearest-neighbour upsampling of NCHW x by an integer factor, as reshape + broadcast + reshape."""
    n, c, h, w = b.shape(x)
    y = b.op("reshape", [x], shape=[n, c, h, 1, w, 1])
    y = b.op("broadcast_to", [y], shape=[n, c, h, scale, w, scale])
    return b.op("reshape", [y], shape=[n, c, h * scale, w * scale])


def rml_graph_run_binary(root):
    """The --config=opt rml-graph-run, building it if needed.

    .bazel/bin points at whichever configuration built last, which may be a
    debug or sanitizer build, so the path is asked of Bazel for the opt
    configuration. RML_GRAPH_RUN overrides it. Without bazel or bazelisk on
    PATH the .bazel/bin binary is used as is.
    """
    import os  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    if os.environ.get("RML_GRAPH_RUN"):
        return pathlib.Path(os.environ["RML_GRAPH_RUN"])
    target = "//examples/graph_run:rml-graph-run"
    bazel = shutil.which("bazel") or shutil.which("bazelisk")
    if bazel is None:
        return pathlib.Path(root) / ".bazel/bin/examples/graph_run/rml-graph-run"
    subprocess.run([bazel, "build", "--config=opt", target], cwd=root, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    def ask(*cmd):
        return subprocess.run([bazel, *cmd], cwd=root, check=True, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True).stdout.strip().splitlines()[-1]

    # cquery paths are relative to the execution root.
    return pathlib.Path(ask("info", "--config=opt", "execution_root")) / ask(
        "cquery", "--config=opt", "--output=files", target)


def dump_json(graph):
    """One node or value per line: readable diffs, small files."""
    lines = ["{"]
    keys = list(graph)
    for i, key in enumerate(keys):
        sep = "," if i + 1 < len(keys) else ""
        item = graph[key]
        if isinstance(item, list) and item and isinstance(item[0], dict):
            lines.append(f'  "{key}": [')
            for j, x in enumerate(item):
                lines.append("    " + json.dumps(x, separators=(", ", ": "), allow_nan=False) + ("," if j + 1 < len(item) else ""))
            lines.append("  ]" + sep)
        else:
            lines.append(f'  "{key}": ' + json.dumps(item, allow_nan=False) + sep)
    lines.append("}")
    return "\n".join(lines)


def write_safetensors(path, tensors):
    """Writes (name, array) pairs in order, with 64-byte aligned data offsets."""
    header = {}
    offset = 0
    blobs = []
    for name, a in tensors:
        a = np.array(a, order="C")
        dtype = {np.dtype(np.float32): "F32", np.dtype(np.int32): "I32"}[a.dtype]
        pad = (-offset) % 64
        if pad:
            blobs.append(b"\0" * pad)
            offset += pad
        raw = a.astype(a.dtype.newbyteorder("<")).tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * ((-(8 + len(text))) % 64)
    pathlib.Path(path).write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))


def read_safetensors(path):
    data = pathlib.Path(path).read_bytes()
    (n,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + n])
    out = {}
    for name, e in header.items():
        if name == "__metadata__":
            continue
        dtype = {"F32": "<f4", "I32": "<i4"}[e["dtype"]]
        b, end = e["data_offsets"]
        out[name] = np.frombuffer(data[8 + n + b : 8 + n + end], dtype=dtype).reshape(e["shape"])
    return out


def write_golden(stem, inputs, outputs):
    """<stem>.golden.safetensors: the framework's inputs and outputs, for C++ tests."""
    tensors = [(f"input.{i}", canonical(a)) for i, a in enumerate(inputs)]
    tensors += [(f"output.{i}", canonical(a)) for i, a in enumerate(outputs)]
    write_safetensors(pathlib.Path(str(stem) + ".golden.safetensors"), tensors)


def check_close(name, got, want, atol=1e-5, rtol=1e-4):
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    if got.shape != want.shape:
        raise ExportError(f"{name}: shape {got.shape} != framework {want.shape}")
    err = np.abs(got - want)
    bound = atol + rtol * np.abs(want)
    if not np.all(err <= bound):
        raise ExportError(f"{name}: max error {err.max():.3g} exceeds tolerance")
