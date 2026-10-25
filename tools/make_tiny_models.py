#!/usr/bin/env python3
"""Exports examples/tiny_models: a CNN, an LSTM and a transformer block in PyTorch, JAX and TensorFlow.

Each model is defined once per framework with the same non-zero dummy weights
and run on the same dummy input. The values are chosen so that every op is
exact in f32, which makes the output independent of summation order and of
how a library approximates exp, tanh or rsqrt:

- cnn: conv 3x3 (padding 1) -> ReLU -> 2x2 max pool -> dense. Weights and
  inputs are multiples of 1/8, so every product and sum is exact.
- lstm: one LSTM layer (gates i, f, g, o) over 12 steps, then a dense head.
  Every gate pre-activation is either exactly 0 (sigmoid 0.5, tanh 0) or far
  enough from it (20 for sigmoid, 10 for tanh) that f32 sigmoid rounds to
  exactly 1 and tanh to exactly +-1.
  The cell state counts whole steps, so it reaches +-11 by step 11 and its tanh
  is +-1 too. The input-to-hidden bias of three gates is solved so that their
  pre-activation on the last step of batch row 0 is exactly 0.
- transformer: a pre-norm block with causal two-head attention (head dim 4,
  so the 1/sqrt(4) scale is exact) and a ReLU MLP. Input rows are a mean plus
  +-1 or +-2 at each position, so their variance is exactly 1 or 4, and the
  tiny layer-norm epsilon rounds away. Every attention row has one score at
  least 40 above the rest, so softmax is exactly one-hot. The output
  projection has constant rows, so the residual shifts each row by a constant
  and the second layer norm sees the same variance.

The script checks the margins above, checks each framework's output and each
written graph (NumPy reference ops) against a float64 NumPy reference with
np.array_equal, writes examples/tiny_models/testdata/<framework>_<model>,
and prints the reference outputs as C++ literals for
examples/tiny_models/tiny_models_test.cc. The input formulas are repeated in
tiny_models.cc.

Run from the repo root in the export virtualenv (tools/requirements-export.txt):

    ~/.venvs/rml-export/bin/python tools/make_tiny_models.py
"""

import os
import pathlib
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools/rml_export"))

import numpy as np  # noqa: E402

OUT = ROOT / "examples/tiny_models/testdata"

CNN_BATCH, CNN_SIZE, CNN_CHANNELS, CNN_CLASSES = 2, 6, 2, 3
LSTM_BATCH, LSTM_STEPS, LSTM_INPUT, LSTM_HIDDEN, LSTM_OUT = 2, 12, 3, 2, 3
TF_BATCH, TF_TOKENS, TF_DIM, TF_HEADS, TF_HIDDEN = 2, 3, 8, 2, 16
LN_EPS = 1e-12
SIGMOID_SATURATED = 20.0  # 1 - sigmoid(20) is below half an f32 ulp of 1.
TANH_SATURATED = 10.0  # So is 1 - tanh(10).
SOFTMAX_GAP = 40.0  # exp(-40) is far below half an ulp of any attention output.


def f32(d):
    return {k: np.asarray(v, dtype=np.float32) for k, v in d.items()}


# ---------------------------------------------------------------- CNN


def cnn_weights():
    c, k = CNN_CHANNELS, 3
    flat = c * (CNN_SIZE // 2) ** 2
    return f32({
        "conv.w": [[[[((3 * o + 2 * i + j) % 5 - 2) / 4 + 0.125 for j in range(k)] for i in range(k)]] for o in range(c)],
        "conv.b": [0.25, -0.125],
        "fc.w": [[((i + 2 * j) % 5 - 2) / 4 + 0.125 for j in range(CNN_CLASSES)] for i in range(flat)],
        "fc.b": [(j - 1) / 8 + 0.0625 for j in range(CNN_CLASSES)],
    })


def cnn_input():
    s = CNN_SIZE
    x = [[[[((5 * n + 3 * i + j) % 7 - 3) / 2 + 0.25 for j in range(s)] for i in range(s)]] for n in range(CNN_BATCH)]
    return np.asarray(x, dtype=np.float32)


def cnn_reference(w, x):
    w, x = {k: v.astype(np.float64) for k, v in w.items()}, x.astype(np.float64)
    n, s = x.shape[0], CNN_SIZE
    padded = np.pad(x[:, 0], ((0, 0), (1, 1), (1, 1)))
    y = np.zeros((n, CNN_CHANNELS, s, s))
    for o in range(CNN_CHANNELS):
        for i in range(3):
            for j in range(3):
                y[:, o] += w["conv.w"][o, 0, i, j] * padded[:, i : i + s, j : j + s]
        y[:, o] += w["conv.b"][o]
    y = np.maximum(y, 0).reshape(n, CNN_CHANNELS, s // 2, 2, s // 2, 2).max(axis=(3, 5))
    return y.reshape(n, -1) @ w["fc.w"] + w["fc.b"]


def torch_cnn(w, x):
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415

    class Cnn(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, CNN_CHANNELS, 3, padding=1)
            self.fc = nn.Linear(w["fc.w"].shape[0], CNN_CLASSES)
            with torch.no_grad():
                self.conv.weight.copy_(torch.from_numpy(w["conv.w"]))
                self.conv.bias.copy_(torch.from_numpy(w["conv.b"]))
                self.fc.weight.copy_(torch.from_numpy(w["fc.w"].T.copy()))
                self.fc.bias.copy_(torch.from_numpy(w["fc.b"]))

        def forward(self, x):
            return self.fc(torch.flatten(F.max_pool2d(F.relu(self.conv(x)), 2), 1))

    return Cnn().eval()


def jax_cnn(p, x):
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    y = jax.lax.conv_general_dilated(x, p["conv.w"], (1, 1), ((1, 1), (1, 1)), dimension_numbers=("NCHW", "OIHW", "NCHW"))
    y = jax.nn.relu(y + p["conv.b"][None, :, None, None])
    y = jax.lax.reduce_window(y, -jnp.inf, jax.lax.max, (1, 1, 2, 2), (1, 1, 2, 2), "VALID")
    return y.reshape(y.shape[0], -1) @ p["fc.w"] + p["fc.b"]


def tf_cnn(tf, p, x):
    # TensorFlow's CPU convolutions only take NHWC; the exporter lowers back to NCHW.
    y = tf.transpose(x, [0, 2, 3, 1])
    y = tf.nn.conv2d(y, tf.transpose(p["conv.w"], [2, 3, 1, 0]), strides=1, padding="SAME")
    y = tf.nn.max_pool2d(tf.nn.relu(tf.nn.bias_add(y, p["conv.b"])), 2, 2, "VALID")
    y = tf.reshape(tf.transpose(y, [0, 3, 1, 2]), [y.shape[0], -1])
    return tf.matmul(y, p["fc.w"]) + p["fc.b"]


# ---------------------------------------------------------------- LSTM
# Gate columns are ordered i, f, g, o (PyTorch's order), LSTM_HIDDEN each.


def _gate(j):
    return "ifgo"[j // LSTM_HIDDEN], j % LSTM_HIDDEN


def lstm_input():
    x = np.zeros((LSTM_BATCH, LSTM_STEPS, LSTM_INPUT))
    for n in range(LSTM_BATCH):
        for t in range(LSTM_STEPS):
            base = [60, 12, 16] if n == 0 else [12, 60, 16]
            scale = 0.5 if n == 0 and t == LSTM_STEPS - 1 else 1
            x[n, t] = [b * scale + (t % 4) / 4 for b in base]
    return x.astype(np.float32)


# The gates whose pre-activation is exactly 0 on the last step of batch row 0.
LSTM_ZERO_GATES = [("i", 0), ("o", 0), ("g", 1)]


def lstm_weights():
    four = 4 * LSTM_HIDDEN
    w_ih = np.zeros((LSTM_INPUT, four))
    for k in range(LSTM_INPUT):
        for j in range(four):
            gate, unit = _gate(j)
            if gate == "g":  # Unit 0 follows input 0, unit 1 input 1: rows 0 and 1 push the cells opposite ways.
                w_ih[k, j] = 0.5 if k == 2 else (1.0 if k == unit else -1.0)
            else:
                w_ih[k, j] = ((k + j) % 3 + 2) / 4
    w_hh = np.array([[((u + 2 * j) % 5 - 2) / 8 + 0.0625 for j in range(four)] for u in range(LSTM_HIDDEN)])
    b_hh = np.array([(j % 3 - 1) / 8 + 0.0625 for j in range(four)])
    b_ih = np.array([(j % 4 - 1.5) / 4 for j in range(four)])
    # Row 0 reaches its last step with h = tanh(+-11) = (1, -1); solve the zero gates' bias from there.
    x_last = lstm_input()[0, -1].astype(np.float64)
    h_last = np.array([1.0, -1.0])
    for gate, unit in LSTM_ZERO_GATES:
        j = "ifgo".index(gate) * LSTM_HIDDEN + unit
        b_ih[j] = -(x_last @ w_ih[:, j] + h_last @ w_hh[:, j] + b_hh[j])
    head_w = np.array([[((i + 2 * j) % 5 - 2) / 4 + 0.125 for j in range(LSTM_OUT)] for i in range(LSTM_HIDDEN)])
    head_b = np.array([(j - 1) / 8 + 0.0625 for j in range(LSTM_OUT)])
    return f32({"w_ih": w_ih, "w_hh": w_hh, "b_ih": b_ih, "b_hh": b_hh, "head.w": head_w, "head.b": head_b})


def lstm_reference(w, x):
    """Float64 LSTM that also checks every gate is exactly 0 or saturated."""
    w, x = {k: v.astype(np.float64) for k, v in w.items()}, x.astype(np.float64)
    n = x.shape[0]
    h = np.zeros((n, LSTM_HIDDEN))
    c = np.zeros((n, LSTM_HIDDEN))
    for t in range(LSTM_STEPS):
        z = x[:, t] @ w["w_ih"] + w["b_ih"] + h @ w["w_hh"] + w["b_hh"]
        for r in range(n):
            for j in range(z.shape[1]):
                gate, unit = _gate(j)
                exact_zero = r == 0 and t == LSTM_STEPS - 1 and (gate, unit) in LSTM_ZERO_GATES
                if exact_zero:
                    assert z[r, j] == 0, (r, t, gate, unit, z[r, j])
                elif gate == "g":
                    assert abs(z[r, j]) >= TANH_SATURATED, (r, t, gate, unit, z[r, j])
                else:
                    assert z[r, j] >= SIGMOID_SATURATED, (r, t, gate, unit, z[r, j])
        i, f, g, o = np.split(z, 4, axis=-1)
        sigmoid = lambda v: np.where(v == 0, 0.5, 1.0)  # noqa: E731
        c = sigmoid(f) * c + sigmoid(i) * np.where(g == 0, 0.0, np.sign(g))
        if t >= LSTM_STEPS - 2:
            assert np.all(np.abs(c) >= TANH_SATURATED), (t, c)
        tanh_c = np.where(np.abs(c) >= TANH_SATURATED, np.sign(c), np.tanh(c))
        h = sigmoid(o) * tanh_c
    return h @ w["head.w"] + w["head.b"]


def torch_lstm(w, x):
    import torch  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415

    class Lstm(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(LSTM_INPUT, LSTM_HIDDEN, batch_first=True)
            self.head = nn.Linear(LSTM_HIDDEN, LSTM_OUT)
            with torch.no_grad():  # PyTorch stores weights [out, in].
                self.lstm.weight_ih_l0.copy_(torch.from_numpy(w["w_ih"].T.copy()))
                self.lstm.weight_hh_l0.copy_(torch.from_numpy(w["w_hh"].T.copy()))
                self.lstm.bias_ih_l0.copy_(torch.from_numpy(w["b_ih"]))
                self.lstm.bias_hh_l0.copy_(torch.from_numpy(w["b_hh"]))
                self.head.weight.copy_(torch.from_numpy(w["head.w"].T.copy()))
                self.head.bias.copy_(torch.from_numpy(w["head.b"]))

        def forward(self, x):
            y, _ = self.lstm(x)
            return self.head(y[:, -1])

    return Lstm().eval()


def jax_lstm(p, x):
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    def step(carry, xt):
        h, c = carry
        i, f, g, o = jnp.split(xt @ p["w_ih"] + p["b_ih"] + h @ p["w_hh"] + p["b_hh"], 4, axis=-1)
        c = jax.nn.sigmoid(f) * c + jax.nn.sigmoid(i) * jnp.tanh(g)
        return (jax.nn.sigmoid(o) * jnp.tanh(c), c), None

    h0 = jnp.zeros((x.shape[0], LSTM_HIDDEN), x.dtype)
    (h, _), _ = jax.lax.scan(step, (h0, h0), x.transpose(1, 0, 2))
    return h @ p["head.w"] + p["head.b"]


def tf_lstm(tf, p, x):
    h = tf.zeros([x.shape[0], LSTM_HIDDEN])
    c = h
    for t in range(x.shape[1]):
        z = tf.matmul(x[:, t], p["w_ih"]) + p["b_ih"] + tf.matmul(h, p["w_hh"]) + p["b_hh"]
        i, f, g, o = tf.split(z, 4, axis=-1)
        c = tf.sigmoid(f) * c + tf.sigmoid(i) * tf.tanh(g)
        h = tf.sigmoid(o) * tf.tanh(c)
    return tf.matmul(h, p["head.w"]) + p["head.b"]


# ---------------------------------------------------------------- Transformer


def transformer_input():
    """Row (n, t) is a mean plus +-s, with + at the four positions j where (3j + 5n + 2t) % 8 < 4."""
    x = np.zeros((TF_BATCH, TF_TOKENS, TF_DIM))
    for n in range(TF_BATCH):
        for t in range(TF_TOKENS):
            s = 1 if (n + t) % 2 == 0 else 2
            mean = ((3 * n + t) % 5 - 2) / 4 + 0.125
            x[n, t] = [mean + (s if (3 * j + 5 * n + 2 * t) % 8 < 4 else -s) for j in range(TF_DIM)]
    return x.astype(np.float32)


def transformer_weights():
    d, f = TF_DIM, TF_HIDDEN
    qkv_w = [[2 * ((2 * i + 7 * j) % 7 - 3) + (1 if (i + j) % 2 else -1) for j in range(3 * d)] for i in range(d)]
    return f32({
        "ln1.g": [(j % 3 + 1) / 2 for j in range(d)],
        "ln1.b": [(j % 4 - 1.5) / 4 for j in range(d)],
        "qkv.w": qkv_w,
        "qkv.b": [(j % 5 - 2) / 8 + 0.0625 for j in range(3 * d)],
        "proj.w": [[(i % 3 - 1) / 4 + 0.125] * d for i in range(d)],  # Constant rows: see the module doc.
        "proj.b": [0.125] * d,
        "ln2.g": [((j + 1) % 3 + 1) / 4 for j in range(d)],
        "ln2.b": [(j % 3 - 1) / 8 + 0.0625 for j in range(d)],
        "fc1.w": [[((i + 3 * j) % 5 - 2) / 4 + 0.125 for j in range(f)] for i in range(d)],
        "fc1.b": [(j % 4 - 2) / 8 + 0.0625 for j in range(f)],
        "fc2.w": [[((2 * i + j) % 5 - 2) / 4 + 0.125 for j in range(d)] for i in range(f)],
        "fc2.b": [(j % 3 - 1) / 4 + 0.125 for j in range(d)],
    })


def _ln_reference(x, g, b):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    assert np.all(np.isin(var, [0.25, 1.0, 4.0])), var
    return (x - mean) / np.sqrt(var) * g + b


def transformer_reference(w, x):
    """Float64 block that also checks the attention rows are one-hot."""
    w, x = {k: v.astype(np.float64) for k, v in w.items()}, x.astype(np.float64)
    b, t, d = x.shape
    hd = d // TF_HEADS
    q, k, v = np.split(_ln_reference(x, w["ln1.g"], w["ln1.b"]) @ w["qkv.w"] + w["qkv.b"], 3, axis=-1)
    heads = lambda y: y.reshape(b, t, TF_HEADS, hd).transpose(0, 2, 1, 3)  # noqa: E731
    q, k, v = heads(q), heads(k), heads(v)
    assert np.all(v != 0), "a zero value entry would expose softmax's tiny off-max terms"
    scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd)
    probs = np.zeros_like(scores)
    for idx in np.ndindex(b, TF_HEADS, t):
        row = scores[idx][: idx[2] + 1]
        top = row.argmax()
        assert np.all(np.delete(row, top) <= row[top] - SOFTMAX_GAP), (idx, row)
        probs[idx][top] = 1
    a = (probs @ v).transpose(0, 2, 1, 3).reshape(b, t, d)
    x = x + a @ w["proj.w"] + w["proj.b"]
    hidden = np.maximum(_ln_reference(x, w["ln2.g"], w["ln2.b"]) @ w["fc1.w"] + w["fc1.b"], 0)
    return x + hidden @ w["fc2.w"] + w["fc2.b"]


def torch_transformer(w, x):
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415

    def linear(name):
        layer = nn.Linear(*w[name + ".w"].shape)
        with torch.no_grad():
            layer.weight.copy_(torch.from_numpy(w[name + ".w"].T.copy()))
            layer.bias.copy_(torch.from_numpy(w[name + ".b"]))
        return layer

    class LayerNorm(nn.Module):
        """Two-pass layer norm, as in JAX and TF. nn.LayerNorm's single-pass
        kernel rounds the variance of rows whose mean is not tiny, so it is
        not exact on these inputs."""

        def __init__(self, name):
            super().__init__()
            self.g = nn.Parameter(torch.from_numpy(w[name + ".g"]))
            self.b = nn.Parameter(torch.from_numpy(w[name + ".b"]))

        def forward(self, x):
            mean = x.mean(-1, keepdim=True)
            var = ((x - mean) ** 2).mean(-1, keepdim=True)
            return (x - mean) * torch.rsqrt(var + LN_EPS) * self.g + self.b

    layer_norm = LayerNorm

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = layer_norm("ln1"), layer_norm("ln2")
            self.qkv, self.proj = linear("qkv"), linear("proj")
            self.fc1, self.fc2 = linear("fc1"), linear("fc2")

        def forward(self, x):
            b, t, d = x.shape
            q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
            heads = lambda y: y.view(b, t, TF_HEADS, d // TF_HEADS).transpose(1, 2)  # noqa: E731
            a = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), is_causal=True)
            x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
            return x + self.fc2(F.relu(self.fc1(self.ln2(x))))

    return Block().eval()


def jax_transformer(p, x):
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    def layer_norm(x, g, b):
        mean = x.mean(-1, keepdims=True)
        var = ((x - mean) ** 2).mean(-1, keepdims=True)
        return (x - mean) * jax.lax.rsqrt(var + LN_EPS) * g + b

    b, t, d = x.shape
    q, k, v = jnp.split(layer_norm(x, p["ln1.g"], p["ln1.b"]) @ p["qkv.w"] + p["qkv.b"], 3, axis=-1)
    heads = lambda y: y.reshape(b, t, TF_HEADS, d // TF_HEADS).transpose(0, 2, 1, 3)  # noqa: E731
    q, k, v = heads(q), heads(k), heads(v)
    scores = q @ k.transpose(0, 1, 3, 2) / jnp.sqrt(jnp.float32(d // TF_HEADS))
    scores = jnp.where(jnp.tril(jnp.ones((t, t), dtype=bool)), scores, -jnp.inf)
    a = (jax.nn.softmax(scores, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(b, t, d)
    x = x + a @ p["proj.w"] + p["proj.b"]
    hidden = jax.nn.relu(layer_norm(x, p["ln2.g"], p["ln2.b"]) @ p["fc1.w"] + p["fc1.b"])
    return x + hidden @ p["fc2.w"] + p["fc2.b"]


def tf_transformer(tf, p, x):
    def layer_norm(x, g, b):
        mean, var = tf.nn.moments(x, axes=[-1], keepdims=True)
        return (x - mean) * tf.math.rsqrt(var + LN_EPS) * g + b

    b, t, d = x.shape
    qkv = tf.matmul(layer_norm(x, p["ln1.g"], p["ln1.b"]), p["qkv.w"]) + p["qkv.b"]
    heads = lambda y: tf.transpose(tf.reshape(y, [b, t, TF_HEADS, d // TF_HEADS]), [0, 2, 1, 3])  # noqa: E731
    q, k, v = (heads(y) for y in tf.split(qkv, 3, axis=-1))
    scores = tf.matmul(q, k, transpose_b=True) / np.sqrt(d // TF_HEADS).astype(np.float32)
    mask = tf.constant(np.tril(np.ones((t, t), dtype=bool)))
    scores = tf.where(mask, scores, tf.fill(scores.shape, float("-inf")))
    a = tf.reshape(tf.transpose(tf.matmul(tf.nn.softmax(scores, axis=-1), v), [0, 2, 1, 3]), [b, t, d])
    x = x + tf.matmul(a, p["proj.w"]) + p["proj.b"]
    hidden = tf.nn.relu(tf.matmul(layer_norm(x, p["ln2.g"], p["ln2.b"]), p["fc1.w"]) + p["fc1.b"])
    return x + tf.matmul(hidden, p["fc2.w"]) + p["fc2.b"]


# ---------------------------------------------------------------- Export

MODELS = {
    "cnn": (cnn_weights, cnn_input, cnn_reference, torch_cnn, jax_cnn, tf_cnn),
    "lstm": (lstm_weights, lstm_input, lstm_reference, torch_lstm, jax_lstm, tf_lstm),
    "transformer": (transformer_weights, transformer_input, transformer_reference, torch_transformer, jax_transformer, tf_transformer),
}


def export_torch(model, w, x):
    import torch  # noqa: PLC0415

    import from_torch  # noqa: PLC0415

    module = MODELS[model][3](w, x)
    args = (torch.from_numpy(x),)
    return from_torch.export(module, args, producer="torch"), from_torch.run(module, args)[0]


def export_jax(model, w, x):
    import from_jax  # noqa: PLC0415

    fn = MODELS[model][4]
    return from_jax.export(fn, w, [x], producer="jax"), from_jax.run(fn, w, [x])[0]


def export_tf(model, w, x):
    import tensorflow as tf  # noqa: PLC0415

    import from_tf  # noqa: PLC0415

    class Module(tf.Module):
        def __init__(self):
            super().__init__(name=model)
            self.p = {k: tf.Variable(v, name=k.replace(".", "_")) for k, v in w.items()}

        def __call__(self, x):
            return MODELS[model][5](tf, self.p, x)

    module = Module()
    return from_tf.export(module, [x], producer="tensorflow"), from_tf.run(module, [x])[0]


def main():
    wanted = {}
    for model, (weights, inputs, reference, *_) in MODELS.items():
        w, x = weights(), inputs()
        assert all(np.all(v != 0) for v in w.values()) and np.all(x != 0), f"{model}: dummy values must be non-zero"
        want = reference(w, x)
        assert np.array_equal(want.astype(np.float32).astype(np.float64), want), f"{model}: reference is not exact in f32"
        wanted[model] = (w, x, want.astype(np.float32))
    # PyTorch first: torch.export loads triton, which crashes if TensorFlow's or
    # jaxlib's LLVM was loaded before it.
    for name, export in [("torch", export_torch), ("jax", export_jax), ("tf", export_tf)]:
        for model, (w, x, want) in wanted.items():
            builder, got = export(model, w, x)
            assert np.array_equal(got, want), f"{name} {model} differs from the reference:\n{got}\nvs\n{want}"
            stem = OUT / f"{name}_{model}"
            builder.write(stem)
            (lowered,) = builder.evaluate([x])
            assert np.array_equal(lowered, want), f"{name} {model}'s graph differs from the reference:\n{lowered}"
            print(f"wrote {stem.relative_to(ROOT)}: {len(builder.nodes)} ops, output equals the reference exactly")
    for model, (_, _, want) in wanted.items():
        print(f"{model} reference output {list(want.shape)}, row-major:")
        print("{" + ", ".join(f"{float(v)!r}f" for v in want.ravel()) + "}")


if __name__ == "__main__":
    main()
