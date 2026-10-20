"""The zoo models as TensorFlow tf.Modules, from zoo/weights.py.

Inputs use the same layout as the other frameworks ([B, 1, H, W] for the
CNN). TensorFlow's CPU convolutions only take NHWC, so the CNN transposes to
NHWC for its convolutions and back before flattening, as a TF port of an NCHW
model would. The exporter lowers those convolutions back to NCHW, and the
transposes cancel.
"""

import math

import numpy as np
import tensorflow as tf

from weights import CONFIGS, weights


def _layer_norm(x, g, b, eps=1e-5):
    mean, var = tf.nn.moments(x, axes=[-1], keepdims=True)
    return (x - mean) * tf.math.rsqrt(var + eps) * g + b


class Model(tf.Module):
    def __init__(self, model, size):
        super().__init__(name=model)
        self.model = model
        self.cfg = CONFIGS[model][size]
        self.p = {k.replace(".", "_"): tf.Variable(v, name=k.replace(".", "_")) for k, v in weights(model, size).items()}

    def w(self, name):
        return self.p[name.replace(".", "_")]

    def __call__(self, x):
        return getattr(self, "_" + self.model)(x)

    def _mlp(self, x):
        n = len(self.cfg["sizes"]) - 1
        for i in range(n):
            x = tf.matmul(x, self.w(f"fc{i}.w")) + self.w(f"fc{i}.b")
            if i + 1 < n:
                x = tf.nn.relu(x)
        return x

    def _cnn(self, x):
        x = tf.transpose(x, [0, 2, 3, 1])
        for i in range(len(self.cfg["channels"]) - 1):
            kernel = tf.transpose(self.w(f"conv{i}.w"), [2, 3, 1, 0])  # OIHW -> HWIO
            x = tf.nn.conv2d(x, kernel, strides=1, padding="SAME")
            x = tf.nn.relu(tf.nn.bias_add(x, self.w(f"conv{i}.b")))
            x = tf.nn.max_pool2d(x, 2, 2, "VALID")
        x = tf.transpose(x, [0, 3, 1, 2])
        x = tf.reshape(x, [x.shape[0], -1])
        return tf.nn.log_softmax(tf.matmul(x, self.w("fc.w")) + self.w("fc.b"), axis=-1)

    def _transformer_block(self, x):
        b, t, d = x.shape
        h = self.cfg["heads"]
        qkv = tf.matmul(_layer_norm(x, self.w("ln1.g"), self.w("ln1.b")), self.w("qkv.w")) + self.w("qkv.b")
        q, k, v = tf.split(qkv, 3, axis=-1)

        def heads(y):
            return tf.transpose(tf.reshape(y, [b, t, h, d // h]), [0, 2, 1, 3])

        q, k, v = heads(q), heads(k), heads(v)
        scores = tf.matmul(q, k, transpose_b=True) / math.sqrt(d // h)
        causal = tf.constant(np.tril(np.ones((t, t), dtype=bool)))
        scores = tf.where(causal, scores, tf.fill(scores.shape, float("-inf")))
        a = tf.matmul(tf.nn.softmax(scores, axis=-1), v)
        a = tf.reshape(tf.transpose(a, [0, 2, 1, 3]), [b, t, d])
        x = x + tf.matmul(a, self.w("proj.w")) + self.w("proj.b")
        hidden = tf.nn.gelu(
            tf.matmul(_layer_norm(x, self.w("ln2.g"), self.w("ln2.b")), self.w("fc1.w")) + self.w("fc1.b"),
            approximate=True,
        )
        return x + tf.matmul(hidden, self.w("fc2.w")) + self.w("fc2.b")

    def _layernorm_gelu(self, x):
        y = tf.matmul(_layer_norm(x, self.w("ln.g"), self.w("ln.b")), self.w("fc.w")) + self.w("fc.b")
        return tf.nn.gelu(y, approximate=True)


def build(model, size):
    return Model(model, size)
