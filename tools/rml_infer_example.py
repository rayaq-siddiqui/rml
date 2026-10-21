#!/usr/bin/env python3
"""One model in PyTorch, JAX and TensorFlow, lowered to rml and run there.

The same small classifier (dense, layer norm, tanh-GELU, dense, softmax) is
written the ordinary way in each framework, on the same weights. Each version
is lowered by tools/rml_export to an rml-graph (JSON plus safetensors
weights), and the C++ runner rml-graph-run executes it with no Python
involved. The script prints every framework's output and every rml output
for the same input, the pairwise max differences, and asserts that all six
agree within TOLERANCE.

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

from common import read_safetensors, rml_graph_run_binary, write_safetensors  # noqa: E402

RML_GRAPH_RUN = None  # Resolved by rml_graph_run_binary() at run time: the opt build.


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


# One model, three frameworks: dense -> layer norm -> tanh-GELU -> dense -> softmax, on
# shared weights. Every framework and every rml run must agree within TOLERANCE.
TOLERANCE = 1e-5
DIM_IN, DIM_HIDDEN, DIM_OUT, BATCH = 16, 32, 4, 3


def shared_weights(rng):
    return {
        "w1": (rng.standard_normal((DIM_IN, DIM_HIDDEN)) * 0.3).astype(np.float32),
        "b1": (rng.standard_normal(DIM_HIDDEN) * 0.1).astype(np.float32),
        "gamma": (1 + 0.1 * rng.standard_normal(DIM_HIDDEN)).astype(np.float32),
        "beta": (0.1 * rng.standard_normal(DIM_HIDDEN)).astype(np.float32),
        "w2": (rng.standard_normal((DIM_HIDDEN, DIM_OUT)) * 0.3).astype(np.float32),
        "b2": (rng.standard_normal(DIM_OUT) * 0.1).astype(np.float32),
    }


def pytorch_model(w, x):
    """The model as a torch.nn.Module; returns (lowered graph, PyTorch's own output)."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415

    import from_torch  # noqa: PLC0415

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(DIM_IN, DIM_HIDDEN)
            self.norm = nn.LayerNorm(DIM_HIDDEN, eps=1e-5)
            self.fc2 = nn.Linear(DIM_HIDDEN, DIM_OUT)
            with torch.no_grad():  # nn.Linear stores [out, in]; the shared weights are [in, out].
                self.fc1.weight.copy_(torch.from_numpy(w["w1"].T.copy()))
                self.fc1.bias.copy_(torch.from_numpy(w["b1"]))
                self.norm.weight.copy_(torch.from_numpy(w["gamma"]))
                self.norm.bias.copy_(torch.from_numpy(w["beta"]))
                self.fc2.weight.copy_(torch.from_numpy(w["w2"].T.copy()))
                self.fc2.bias.copy_(torch.from_numpy(w["b2"]))

        def forward(self, x):
            h = F.gelu(self.norm(self.fc1(x)), approximate="tanh")
            return F.softmax(self.fc2(h), dim=-1)

    model = Classifier().eval()
    args = (torch.from_numpy(x),)
    with torch.no_grad():
        want = model(*args).numpy()
    return from_torch.export(model, args), want


def jax_model(w, x):
    """The model as a pure JAX function of (params, x)."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    import from_jax  # noqa: PLC0415

    def classifier(p, x):
        h = x @ p["w1"] + p["b1"]
        mean = h.mean(-1, keepdims=True)
        var = ((h - mean) ** 2).mean(-1, keepdims=True)
        h = (h - mean) * jax.lax.rsqrt(var + 1e-5) * p["gamma"] + p["beta"]
        h = jax.nn.gelu(h, approximate=True)
        return jax.nn.softmax(h @ p["w2"] + p["b2"], axis=-1)

    params = {k: jnp.asarray(v) for k, v in w.items()}
    want = np.asarray(jax.jit(classifier)(params, x))
    return from_jax.export(classifier, params, [x]), want


def tensorflow_model(w, x):
    """The model as a tf.Module."""
    import tensorflow as tf  # noqa: PLC0415

    import from_tf  # noqa: PLC0415

    class Classifier(tf.Module):
        def __init__(self):
            super().__init__()
            self.p = {k: tf.Variable(v, name=k) for k, v in w.items()}

        def __call__(self, x):
            p = self.p
            h = tf.matmul(x, p["w1"]) + p["b1"]
            mean, var = tf.nn.moments(h, axes=[-1], keepdims=True)
            h = (h - mean) * tf.math.rsqrt(var + 1e-5) * p["gamma"] + p["beta"]
            h = tf.nn.gelu(h, approximate=True)
            return tf.nn.softmax(tf.matmul(h, p["w2"]) + p["b2"], axis=-1)

    model = Classifier()
    want = model(tf.constant(x)).numpy()
    return from_tf.export(model, [x]), want


def main():
    global RML_GRAPH_RUN  # noqa: PLW0603
    RML_GRAPH_RUN = rml_graph_run_binary(ROOT)
    if not RML_GRAPH_RUN.exists():
        raise SystemExit(f"{RML_GRAPH_RUN} is missing: bazel build --config=opt //examples/graph_run:rml-graph-run")
    rng = np.random.default_rng(0)
    w = shared_weights(rng)
    x = rng.standard_normal((BATCH, DIM_IN)).astype(np.float32)
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        workdir = pathlib.Path(tmp)
        for name, build in [("PyTorch", pytorch_model), ("JAX", jax_model), ("TensorFlow", tensorflow_model)]:
            builder, want = build(w, x)
            (got,), report = run_in_rml(builder, [x], workdir, name.lower())
            results[name] = want
            results[f"rml <- {name}"] = got
            print(f"== {name}: lowered to {len(builder.nodes)} rml-graph ops; "
                  f"rml median {report['median_ms'] * 1e3:.1f} us on 1 thread")
            print(f"   {name:<10} output[0]: {np.array2string(want[0], precision=6)}")
            print(f"   {'rml':<10} output[0]: {np.array2string(got[0], precision=6)}")

    names = list(results)
    print(f"\nmax |a - b| over all {BATCH} x {DIM_OUT} outputs:")
    print(" " * 20 + "".join(f"{n:>20}" for n in names))
    worst = 0.0
    for a in names:
        row = [float(np.abs(results[a] - results[b]).max()) for b in names]
        worst = max(worst, *row)
        print(f"{a:<20}" + "".join(f"{d:>20.2e}" for d in row))
    assert worst <= TOLERANCE, f"outputs disagree by {worst:.2e}, more than {TOLERANCE:.0e}"
    print(f"\nOK: all {len(names)} results agree within {TOLERANCE:.0e} (worst {worst:.2e})")


if __name__ == "__main__":
    main()
