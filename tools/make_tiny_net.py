#!/usr/bin/env python3
"""Exports examples/tiny_net: one small network in PyTorch, JAX and TensorFlow.

The network is x[2, 4] -> Dense(4, 8) -> ReLU -> Dense(8, 3). Its dummy
weights, biases and input are non-zero multiples of 1/8, so every product and
partial sum is exact in f32: any summation order gives the same bits, and
every framework and rml must reproduce the NumPy reference exactly. The script
writes examples/tiny_net/testdata/{torch,jax,tf}_tiny_net.{json,safetensors},
checks each framework and each written graph (NumPy reference ops) against the
reference with np.array_equal, and prints the reference as C++ literals for
examples/tiny_net/tiny_net_test.cc. The same formulas are in tiny_net.cc.

Run from the repo root in the export virtualenv (tools/requirements-export.txt):

    ~/.venvs/rml-export/bin/python tools/make_tiny_net.py
"""

import os
import pathlib
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools/rml_export"))

import numpy as np  # noqa: E402

OUT = ROOT / "examples/tiny_net/testdata"
BATCH, DIM_IN, DIM_HIDDEN, DIM_OUT = 2, 4, 8, 3


def dummy_weights():
    """Non-zero multiples of 1/8; dense weights are stored [in, out]."""
    w1 = np.array([[((4 * i + j) % 7 - 2.5) / 4 for j in range(DIM_HIDDEN)] for i in range(DIM_IN)])
    b1 = np.array([(j % 3 + 1) / 8 for j in range(DIM_HIDDEN)])
    w2 = np.array([[((3 * i + j) % 5 - 1.5) / 4 for j in range(DIM_OUT)] for i in range(DIM_HIDDEN)])
    b2 = np.array([-(j + 1) / 8 for j in range(DIM_OUT)])
    return {k: v.astype(np.float32) for k, v in {"w1": w1, "b1": b1, "w2": w2, "b2": b2}.items()}


def dummy_input():
    x = np.array([[(DIM_IN * n + i - 3) / 2 + 0.25 for i in range(DIM_IN)] for n in range(BATCH)])
    return x.astype(np.float32)


def reference(w, x):
    h = np.maximum(x @ w["w1"] + w["b1"], 0)
    return (h @ w["w2"] + w["b2"]).astype(np.float32)


def torch_net(w, x):
    import torch  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415

    import from_torch  # noqa: PLC0415

    net = nn.Sequential(nn.Linear(DIM_IN, DIM_HIDDEN), nn.ReLU(), nn.Linear(DIM_HIDDEN, DIM_OUT)).eval()
    with torch.no_grad():  # nn.Linear stores [out, in].
        net[0].weight.copy_(torch.from_numpy(w["w1"].T.copy()))
        net[0].bias.copy_(torch.from_numpy(w["b1"]))
        net[2].weight.copy_(torch.from_numpy(w["w2"].T.copy()))
        net[2].bias.copy_(torch.from_numpy(w["b2"]))
    args = (torch.from_numpy(x),)
    return from_torch.export(net, args, producer="torch"), from_torch.run(net, args)[0]


def jax_net(w, x):
    import jax  # noqa: PLC0415

    import from_jax  # noqa: PLC0415

    def net(p, x):
        h = jax.nn.relu(x @ p["w1"] + p["b1"])
        return h @ p["w2"] + p["b2"]

    return from_jax.export(net, w, [x], producer="jax"), from_jax.run(net, w, [x])[0]


def tf_net(w, x):
    import tensorflow as tf  # noqa: PLC0415

    import from_tf  # noqa: PLC0415

    class Net(tf.Module):
        def __init__(self):
            super().__init__()
            self.dense1 = tf.keras.layers.Dense(DIM_HIDDEN, activation="relu")
            self.dense2 = tf.keras.layers.Dense(DIM_OUT)
            self.dense1.build((None, DIM_IN))
            self.dense2.build((None, DIM_HIDDEN))
            self.dense1.set_weights([w["w1"], w["b1"]])
            self.dense2.set_weights([w["w2"], w["b2"]])

        def __call__(self, x):
            return self.dense2(self.dense1(x))

    net = Net()
    return from_tf.export(net, [x], producer="tensorflow"), from_tf.run(net, [x])[0]


def main():
    w = dummy_weights()
    x = dummy_input()
    assert all(np.all(v != 0) for v in w.values()) and np.all(x != 0), "dummy values must be non-zero"
    want = reference(w, x)
    # PyTorch first: torch.export loads triton, which crashes if TensorFlow's or
    # jaxlib's LLVM was loaded before it.
    for name, build in [("torch", torch_net), ("jax", jax_net), ("tf", tf_net)]:
        builder, got = build(w, x)
        assert np.array_equal(got, want), f"{name} differs from the reference: {got} vs {want}"
        stem = OUT / f"{name}_tiny_net"
        builder.write(stem)
        (lowered,) = builder.evaluate([x])
        assert np.array_equal(lowered, want), f"{name}'s graph differs from the reference: {lowered}"
        print(f"wrote {stem.relative_to(ROOT)}: {len(builder.nodes)} ops, output equals the reference exactly")
    print("reference output, row-major:")
    print("{" + ", ".join(f"{float(v)!r}f" for v in want.ravel()) + "}")


if __name__ == "__main__":
    main()
