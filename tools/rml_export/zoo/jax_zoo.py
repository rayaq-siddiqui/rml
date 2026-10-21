"""The zoo models as pure JAX functions of (params, x), from zoo/weights.py."""

import jax
import jax.numpy as jnp

from weights import CONFIGS, time_frequencies, weights


def _layer_norm(x, g, b, eps=1e-5):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(var + eps) * g + b


def mlp(cfg, p, x):
    n = len(cfg["sizes"]) - 1
    for i in range(n):
        x = x @ p[f"fc{i}.w"] + p[f"fc{i}.b"]
        if i + 1 < n:
            x = jax.nn.relu(x)
    return x


def cnn(cfg, p, x):
    for i in range(len(cfg["channels"]) - 1):
        x = jax.lax.conv_general_dilated(
            x, p[f"conv{i}.w"], (1, 1), ((1, 1), (1, 1)), dimension_numbers=("NCHW", "OIHW", "NCHW")
        )
        x = jax.nn.relu(x + p[f"conv{i}.b"][None, :, None, None])
        x = jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (1, 1, 2, 2), (1, 1, 2, 2), "VALID")
    x = x.reshape(x.shape[0], -1) @ p["fc.w"] + p["fc.b"]
    return jax.nn.log_softmax(x, axis=-1)


def transformer_block(cfg, p, x, prefix="", causal=True):
    b, t, d = x.shape
    h = cfg["heads"]
    p = {k[len(prefix):]: v for k, v in p.items() if k.startswith(prefix)}
    qkv = _layer_norm(x, p["ln1.g"], p["ln1.b"]) @ p["qkv.w"] + p["qkv.b"]
    q, k, v = jnp.split(qkv, 3, axis=-1)
    heads = lambda y: y.reshape(b, t, h, d // h).transpose(0, 2, 1, 3)  # noqa: E731
    q, k, v = heads(q), heads(k), heads(v)
    scores = q @ k.transpose(0, 1, 3, 2) / jnp.sqrt(jnp.float32(d // h))
    if causal:
        scores = jnp.where(jnp.tril(jnp.ones((t, t), dtype=bool)), scores, -jnp.inf)
    a = jax.nn.softmax(scores, axis=-1) @ v
    x = x + a.transpose(0, 2, 1, 3).reshape(b, t, d) @ p["proj.w"] + p["proj.b"]
    hidden = jax.nn.gelu(_layer_norm(x, p["ln2.g"], p["ln2.b"]) @ p["fc1.w"] + p["fc1.b"], approximate=True)
    return x + hidden @ p["fc2.w"] + p["fc2.b"]


def layernorm_gelu(cfg, p, x):
    return jax.nn.gelu(_layer_norm(x, p["ln.g"], p["ln.b"]) @ p["fc.w"] + p["fc.b"], approximate=True)


def _stack(cfg, p, x, causal):
    for i in range(cfg["layers"]):
        x = transformer_block(cfg, p, x, f"blocks.{i}.", causal)
    return _layer_norm(x, p["ln_f.g"], p["ln_f.b"])


def vit(cfg, p, x):
    b, c, h, w = x.shape
    s = cfg["patch"]
    patches = x.reshape(b, c, h // s, s, w // s, s).transpose(0, 2, 4, 1, 3, 5).reshape(b, -1, c * s * s)
    d = cfg["dim"]
    x = jnp.concatenate([jnp.broadcast_to(p["cls"], (b, 1, d)), patches @ p["patch.w"] + p["patch.b"]], axis=1)
    x = _stack(cfg, p, x + p["pos"], causal=False)
    return x[:, 0] @ p["head.w"] + p["head.b"]


def _tokens(cfg, p, tokens, causal):
    x = p["tok"][tokens] + p["pos"]
    return _stack(cfg, p, x, causal) @ p["head.w"] + p["head.b"]


def _recurrent(cfg, p, x, lstm):
    h0 = jnp.zeros((x.shape[0], cfg["hidden"]), x.dtype)

    def rnn_step(h, xt):
        h = jnp.tanh(xt @ p["w_ih"] + p["b_ih"] + h @ p["w_hh"] + p["b_hh"])
        return h, None

    def lstm_step(carry, xt):
        h, c = carry
        i, f, g, o = jnp.split(xt @ p["w_ih"] + p["b_ih"] + h @ p["w_hh"] + p["b_hh"], 4, axis=-1)
        c = jax.nn.sigmoid(f) * c + jax.nn.sigmoid(i) * jnp.tanh(g)
        return (jax.nn.sigmoid(o) * jnp.tanh(c), c), None

    xs = x.transpose(1, 0, 2)
    if lstm:
        (h, _), _ = jax.lax.scan(lstm_step, (h0, h0), xs)
    else:
        h, _ = jax.lax.scan(rnn_step, h0, xs)
    return h @ p["head.w"] + p["head.b"]


def ssm(cfg, p, x):
    u = (x @ p["w_in"]).transpose(1, 0, 2)

    def step(h, ut):
        h = p["a"] * h + ut
        return h, h

    _, hs = jax.lax.scan(step, jnp.zeros_like(u[0]), u)
    return hs.transpose(1, 0, 2) @ p["w_out"] + p["b_out"]


def _decode(p, z, gan):
    h = jax.nn.relu(jax.nn.relu(z @ p["dec1.w"] + p["dec1.b"]) @ p["dec2.w"] + p["dec2.b"])
    y = h @ p["dec3.w"] + p["dec3.b"]
    return jnp.tanh(y) if gan else jax.nn.sigmoid(y)


def _encode(p, x):
    h = jax.nn.relu(x @ p["enc.w"] + p["enc.b"])
    return h, h @ p["mu.w"] + p["mu.b"]


def vae(cfg, p, x, eps):
    h, mu = _encode(p, x)
    return _decode(p, mu + jnp.exp(0.5 * (h @ p["logvar.w"] + p["logvar.b"])) * eps, gan=False)


def _time_features(cfg, t):
    angles = t[:, None] * time_frequencies(cfg["freqs"])
    return jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], axis=-1)


def diffusion_mlp(cfg, p, x, t):
    h = jnp.concatenate([x, _time_features(cfg, t)], axis=-1)
    h = jax.nn.relu(jax.nn.relu(h @ p["fc1.w"] + p["fc1.b"]) @ p["fc2.w"] + p["fc2.b"])
    return h @ p["fc3.w"] + p["fc3.b"]


def _conv(p, name, x, stride=1, padding=1):
    y = jax.lax.conv_general_dilated(
        x, p[name + ".w"], (stride, stride), ((padding, padding), (padding, padding)),
        dimension_numbers=("NCHW", "OIHW", "NCHW"),
    )
    return y + p[name + ".b"][None, :, None, None]


def unet(cfg, p, x, t):
    temb = _time_features(cfg, t) @ p["time.w"] + p["time.b"]
    e1 = jax.nn.relu(_conv(p, "in", x)) + temb[:, :, None, None]
    m = jax.nn.relu(_conv(p, "mid", jax.nn.relu(_conv(p, "down", e1, stride=2))))
    u = jnp.repeat(jnp.repeat(m, 2, axis=2), 2, axis=3)
    return _conv(p, "out", jax.nn.relu(_conv(p, "up", jnp.concatenate([u, e1], axis=1))), padding=0)


def gcn(cfg, p, x, a_hat):
    h = jax.nn.relu(a_hat @ x @ p["gc1.w"] + p["gc1.b"])
    return a_hat @ h @ p["gc2.w"] + p["gc2.b"]


def two_tower(cfg, p, user, item):
    u = jax.nn.relu(user @ p["user1.w"] + p["user1.b"]) @ p["user2.w"] + p["user2.b"]
    v = jax.nn.relu(item @ p["item1.w"] + p["item1.b"]) @ p["item2.w"] + p["item2.b"]
    return (u * v).sum(-1)


def clip(cfg, p, image, tokens):
    x = jax.nn.relu(_conv(p, "conv", image))
    x = jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (1, 1, 2, 2), (1, 1, 2, 2), "VALID")
    i = x.reshape(x.shape[0], -1) @ p["img.w"] + p["img.b"]
    t = p["tok"][tokens].sum(1) @ p["txt.w"] + p["txt.b"]
    i = i / jnp.sqrt((i * i).sum(-1, keepdims=True))
    t = t / jnp.sqrt((t * t).sum(-1, keepdims=True))
    return 10.0 * i @ t.T


def moe(cfg, p, x):
    probs = jax.nn.softmax(x @ p["router.w"], axis=-1)
    top, index = jax.lax.top_k(probs, cfg["k"])
    gates = top / top.sum(-1, keepdims=True)
    combine = (gates[..., None] * (index[..., None] == jnp.arange(cfg["experts"])).astype(x.dtype)).sum(-2)
    out = jnp.zeros_like(x)
    for e in range(cfg["experts"]):
        h = jax.nn.relu(x @ p[f"expert{e}.w1"] + p[f"expert{e}.b1"]) @ p[f"expert{e}.w2"] + p[f"expert{e}.b2"]
        out = out + combine[..., e : e + 1] * h
    return out


_FUNCTIONS = {
    "mlp": mlp,
    "cnn": cnn,
    "transformer_block": transformer_block,
    "layernorm_gelu": layernorm_gelu,
    "vit": vit,
    "encoder": lambda cfg, p, x: _tokens(cfg, p, x, causal=False),
    "tiny_gpt": lambda cfg, p, x: _tokens(cfg, p, x, causal=True),
    "rnn": lambda cfg, p, x: _recurrent(cfg, p, x, lstm=False),
    "lstm": lambda cfg, p, x: _recurrent(cfg, p, x, lstm=True),
    "ssm": ssm,
    "autoencoder": lambda cfg, p, x: _decode(p, _encode(p, x)[1], gan=False),
    "vae": vae,
    "gan_generator": lambda cfg, p, z: _decode(p, z, gan=True),
    "diffusion_mlp": diffusion_mlp,
    "unet": unet,
    "gcn": gcn,
    "two_tower": two_tower,
    "clip": clip,
    "moe": moe,
}


def build(model, size):
    """(fn, params): fn(params, x) computes the model."""
    cfg = CONFIGS[model][size]
    params = {k: jnp.asarray(v) for k, v in weights(model, size).items()}
    f = _FUNCTIONS[model]
    return (lambda p, *xs: f(cfg, p, *xs)), params
