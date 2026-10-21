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

from weights import CONFIGS, time_frequencies, weights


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

    def __call__(self, *xs):
        return getattr(self, "_" + self.model)(*xs)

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

    def _transformer_block(self, x, prefix="", causal=True):
        b, t, d = x.shape
        h = self.cfg["heads"]
        w = lambda name: self.w(prefix + name)  # noqa: E731
        qkv = tf.matmul(_layer_norm(x, w("ln1.g"), w("ln1.b")), w("qkv.w")) + w("qkv.b")
        q, k, v = tf.split(qkv, 3, axis=-1)

        def heads(y):
            return tf.transpose(tf.reshape(y, [b, t, h, d // h]), [0, 2, 1, 3])

        q, k, v = heads(q), heads(k), heads(v)
        scores = tf.matmul(q, k, transpose_b=True) / math.sqrt(d // h)
        if causal:
            mask = tf.constant(np.tril(np.ones((t, t), dtype=bool)))
            scores = tf.where(mask, scores, tf.fill(scores.shape, float("-inf")))
        a = tf.matmul(tf.nn.softmax(scores, axis=-1), v)
        a = tf.reshape(tf.transpose(a, [0, 2, 1, 3]), [b, t, d])
        x = x + tf.matmul(a, w("proj.w")) + w("proj.b")
        hidden = tf.nn.gelu(
            tf.matmul(_layer_norm(x, w("ln2.g"), w("ln2.b")), w("fc1.w")) + w("fc1.b"),
            approximate=True,
        )
        return x + tf.matmul(hidden, w("fc2.w")) + w("fc2.b")

    def _stack(self, x, causal):
        for i in range(self.cfg["layers"]):
            x = self._transformer_block(x, f"blocks.{i}.", causal)
        return _layer_norm(x, self.w("ln_f.g"), self.w("ln_f.b"))

    def _vit(self, x):
        b, c, h, wd = x.shape
        s = self.cfg["patch"]
        d = self.cfg["dim"]
        patches = tf.reshape(tf.transpose(tf.reshape(x, [b, c, h // s, s, wd // s, s]), [0, 2, 4, 1, 3, 5]), [b, -1, c * s * s])
        x = tf.concat([tf.broadcast_to(self.w("cls"), [b, 1, d]), tf.matmul(patches, self.w("patch.w")) + self.w("patch.b")], axis=1)
        x = self._stack(x + self.w("pos"), causal=False)
        return tf.matmul(x[:, 0], self.w("head.w")) + self.w("head.b")

    def _tokens(self, tokens, causal):
        x = tf.gather(self.w("tok"), tokens) + self.w("pos")
        return tf.matmul(self._stack(x, causal), self.w("head.w")) + self.w("head.b")

    def _encoder(self, tokens):
        return self._tokens(tokens, causal=False)

    def _tiny_gpt(self, tokens):
        return self._tokens(tokens, causal=True)

    def _recurrent(self, x, lstm):
        h = tf.zeros([x.shape[0], self.cfg["hidden"]])
        c = h
        for t in range(x.shape[1]):
            z = tf.matmul(x[:, t], self.w("w_ih")) + self.w("b_ih") + tf.matmul(h, self.w("w_hh")) + self.w("b_hh")
            if lstm:
                i, f, g, o = tf.split(z, 4, axis=-1)
                c = tf.sigmoid(f) * c + tf.sigmoid(i) * tf.tanh(g)
                h = tf.sigmoid(o) * tf.tanh(c)
            else:
                h = tf.tanh(z)
        return tf.matmul(h, self.w("head.w")) + self.w("head.b")

    def _rnn(self, x):
        return self._recurrent(x, lstm=False)

    def _lstm(self, x):
        return self._recurrent(x, lstm=True)

    def _ssm(self, x):
        u = tf.matmul(x, self.w("w_in"))
        h = tf.zeros_like(u[:, 0])
        ys = []
        for t in range(u.shape[1]):
            h = self.w("a") * h + u[:, t]
            ys.append(h)
        return tf.matmul(tf.stack(ys, axis=1), self.w("w_out")) + self.w("b_out")

    def _dense(self, name, x):
        return tf.matmul(x, self.w(name + ".w")) + self.w(name + ".b")

    def _decode(self, z, gan):
        y = self._dense("dec3", tf.nn.relu(self._dense("dec2", tf.nn.relu(self._dense("dec1", z)))))
        return tf.tanh(y) if gan else tf.sigmoid(y)

    def _autoencoder(self, x):
        return self._decode(self._dense("mu", tf.nn.relu(self._dense("enc", x))), gan=False)

    def _vae(self, x, eps):
        h = tf.nn.relu(self._dense("enc", x))
        z = self._dense("mu", h) + tf.exp(0.5 * self._dense("logvar", h)) * eps
        return self._decode(z, gan=False)

    def _gan_generator(self, z):
        return self._decode(z, gan=True)

    def _time_features(self, t):
        angles = t[:, None] * time_frequencies(self.cfg["freqs"])
        return tf.concat([tf.sin(angles), tf.cos(angles)], axis=-1)

    def _diffusion_mlp(self, x, t):
        h = tf.concat([x, self._time_features(t)], axis=-1)
        return self._dense("fc3", tf.nn.relu(self._dense("fc2", tf.nn.relu(self._dense("fc1", h)))))

    def _conv(self, name, x, stride=1):
        kernel = tf.transpose(self.w(name + ".w"), [2, 3, 1, 0])
        # Explicit symmetric padding: SAME pads a stride-2 conv asymmetrically, unlike the other frameworks.
        pad = kernel.shape[0] // 2
        padding = [[0, 0], [pad, pad], [pad, pad], [0, 0]]
        return tf.nn.bias_add(tf.nn.conv2d(x, kernel, strides=stride, padding=padding), self.w(name + ".b"))

    def _unet(self, x, t):
        temb = self._dense("time", self._time_features(t))
        x = tf.transpose(x, [0, 2, 3, 1])  # NHWC for TensorFlow's CPU convolutions.
        e1 = tf.nn.relu(self._conv("in", x)) + temb[:, None, None, :]
        m = tf.nn.relu(self._conv("mid", tf.nn.relu(self._conv("down", e1, stride=2))))
        u = tf.image.resize(m, [m.shape[1] * 2, m.shape[2] * 2], method="nearest")
        y = self._conv("out", tf.nn.relu(self._conv("up", tf.concat([u, e1], axis=-1))))
        return tf.transpose(y, [0, 3, 1, 2])

    def _gcn(self, x, a_hat):
        h = tf.nn.relu(self._dense("gc1", tf.matmul(a_hat, x)))
        return self._dense("gc2", tf.matmul(a_hat, h))

    def _two_tower(self, user, item):
        u = self._dense("user2", tf.nn.relu(self._dense("user1", user)))
        v = self._dense("item2", tf.nn.relu(self._dense("item1", item)))
        return tf.reduce_sum(u * v, axis=-1)

    def _clip(self, image, tokens):
        x = tf.transpose(image, [0, 2, 3, 1])
        x = tf.nn.max_pool2d(tf.nn.relu(self._conv("conv", x)), 2, 2, "VALID")
        x = tf.reshape(tf.transpose(x, [0, 3, 1, 2]), [x.shape[0], -1])
        i = self._dense("img", x)
        t = self._dense("txt", tf.reduce_sum(tf.gather(self.w("tok"), tokens), axis=1))
        i = i / tf.sqrt(tf.reduce_sum(i * i, axis=-1, keepdims=True))
        t = t / tf.sqrt(tf.reduce_sum(t * t, axis=-1, keepdims=True))
        return 10.0 * tf.matmul(i, t, transpose_b=True)

    def _moe(self, x):
        probs = tf.nn.softmax(tf.matmul(x, self.w("router.w")), axis=-1)
        top, index = tf.math.top_k(probs, self.cfg["k"])
        gates = top / tf.reduce_sum(top, axis=-1, keepdims=True)
        experts = tf.range(self.cfg["experts"], dtype=index.dtype)
        combine = tf.reduce_sum(gates[..., None] * tf.cast(index[..., None] == experts, x.dtype), axis=-2)
        out = tf.zeros_like(x)
        for e in range(self.cfg["experts"]):
            h = tf.matmul(tf.nn.relu(tf.matmul(x, self.w(f"expert{e}.w1")) + self.w(f"expert{e}.b1")), self.w(f"expert{e}.w2"))
            out = out + combine[..., e : e + 1] * (h + self.w(f"expert{e}.b2"))
        return out

    def _layernorm_gelu(self, x):
        y = tf.matmul(_layer_norm(x, self.w("ln.g"), self.w("ln.b")), self.w("fc.w")) + self.w("fc.b")
        return tf.nn.gelu(y, approximate=True)


def build(model, size):
    return Model(model, size)
