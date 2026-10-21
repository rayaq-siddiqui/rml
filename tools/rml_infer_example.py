#!/usr/bin/env python3
"""Define a model in PyTorch, JAX and TensorFlow, lower it to rml, and run it in rml.

Each framework's model is written the ordinary way for that framework. The
exporter in tools/rml_export lowers it to an rml-graph (JSON plus safetensors
weights), and the C++ runner rml-graph-run executes the graph with no Python
involved. The script prints the framework's answer next to rml's, the largest
difference, and rml's latency.

Build the runner, then run from the repo root in the export virtualenv:

    bazel build --config=opt //examples/graph_run:rml-graph-run
    ~/.venvs/rml-export/bin/python tools/rml_infer_example.py
"""

import json
import os
import pathlib
import subprocess
import sys
import tempfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools/rml_export"))

import numpy as np  # noqa: E402

from common import read_safetensors, write_safetensors  # noqa: E402

RML_GRAPH_RUN = ROOT / ".bazel/bin/examples/graph_run/rml-graph-run"


def run_in_rml(builder, inputs, workdir, name):
    """Writes the lowered graph, runs it with rml-graph-run, and returns (outputs, latency report)."""
    stem = workdir / name
    builder.write(stem)
    inputs_file = workdir / f"{name}.inputs.safetensors"
    outputs_file = workdir / f"{name}.outputs.safetensors"
    write_safetensors(inputs_file, [(f"input.{i}", x) for i, x in enumerate(inputs)])
    report = subprocess.run(
        [str(RML_GRAPH_RUN), str(stem), "--inputs", str(inputs_file), "--outputs", str(outputs_file),
         "--bench", "200", "--threads", "1"],
        check=True, stdout=subprocess.PIPE, text=True,
    ).stdout
    outputs = read_safetensors(outputs_file)
    return [outputs[f"output.{i}"] for i in range(len(outputs))], json.loads(report)


def pytorch_example(rng):
    """A small CNN classifier written as a torch.nn.Module."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415

    import from_torch  # noqa: PLC0415

    class SmallCnn(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
            self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
            self.fc = nn.Linear(16 * 7 * 7, 10)

        def forward(self, x):
            x = F.max_pool2d(F.relu(self.conv1(x)), 2)
            x = F.max_pool2d(F.relu(self.conv2(x)), 2)
            return F.softmax(self.fc(torch.flatten(x, 1)), dim=-1)

    torch.manual_seed(0)
    model = SmallCnn().eval()
    images = rng.standard_normal((4, 1, 28, 28)).astype(np.float32)
    args = (torch.from_numpy(images),)
    with torch.no_grad():
        want = model(*args).numpy()
    return "PyTorch CNN (class probabilities)", from_torch.export(model, args), [images], want


def jax_example(rng):
    """A two-layer MLP with layer norm, written as a pure JAX function of (params, x)."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    import from_jax  # noqa: PLC0415

    def mlp(params, x):
        h = x @ params["w1"] + params["b1"]
        mean = h.mean(-1, keepdims=True)
        h = (h - mean) / jnp.sqrt(((h - mean) ** 2).mean(-1, keepdims=True) + 1e-5)
        h = jax.nn.gelu(h)
        return h @ params["w2"] + params["b2"]

    params = {
        "w1": jnp.asarray(rng.standard_normal((32, 64)).astype(np.float32) * 0.2),
        "b1": jnp.zeros(64, jnp.float32),
        "w2": jnp.asarray(rng.standard_normal((64, 3)).astype(np.float32) * 0.2),
        "b2": jnp.zeros(3, jnp.float32),
    }
    x = rng.standard_normal((4, 32)).astype(np.float32)
    want = np.asarray(jax.jit(mlp)(params, x))
    return "JAX MLP + layer norm (regression)", from_jax.export(mlp, params, [x]), [x], want


def tensorflow_example(rng):
    """A single self-attention layer written as a tf.Module."""
    import tensorflow as tf  # noqa: PLC0415

    import from_tf  # noqa: PLC0415

    class SelfAttention(tf.Module):
        def __init__(self, dim):
            super().__init__()
            init = lambda *shape: tf.Variable(rng.standard_normal(shape).astype(np.float32) * 0.3)  # noqa: E731
            self.wq, self.wk, self.wv, self.wo = init(dim, dim), init(dim, dim), init(dim, dim), init(dim, dim)

        def __call__(self, x):
            q, k, v = x @ self.wq, x @ self.wk, x @ self.wv
            scores = tf.matmul(q, k, transpose_b=True) / tf.sqrt(float(x.shape[-1]))
            return tf.matmul(tf.nn.softmax(scores, axis=-1), v) @ self.wo

    layer = SelfAttention(16)
    x = rng.standard_normal((2, 6, 16)).astype(np.float32)
    want = layer(tf.constant(x)).numpy()
    return "TensorFlow self-attention layer", from_tf.export(layer, [x]), [x], want


def main():
    if not RML_GRAPH_RUN.exists():
        raise SystemExit(f"{RML_GRAPH_RUN} is missing: bazel build --config=opt //examples/graph_run:rml-graph-run")
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        workdir = pathlib.Path(tmp)
        for i, example in enumerate([pytorch_example, jax_example, tensorflow_example]):
            title, builder, inputs, want = example(rng)
            (got,), report = run_in_rml(builder, inputs, workdir, f"model{i}")
            print(f"== {title}")
            print(f"   lowered to {len(builder.nodes)} rml-graph ops: {sorted({n['op'] for n in builder.nodes})}")
            print(f"   framework output[0]: {np.array2string(want.reshape(len(want), -1)[0][:5], precision=4)}")
            print(f"   rml       output[0]: {np.array2string(got.reshape(len(got), -1)[0][:5], precision=4)}")
            print(f"   max |rml - framework| = {np.abs(got - want).max():.2e}")
            print(f"   rml latency: median {report['median_ms'] * 1e3:.1f} us "
                  f"(p10 {report['p10_ms'] * 1e3:.1f}, p90 {report['p90_ms'] * 1e3:.1f}) on 1 thread\n")


if __name__ == "__main__":
    main()
