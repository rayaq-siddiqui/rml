"""The zoo models as pure JAX functions of (params, x), from zoo/weights.py."""

import jax
import jax.numpy as jnp

from weights import CONFIGS, weights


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


_FUNCTIONS = {
    "mlp": mlp,
    "cnn": cnn,
    "transformer_block": transformer_block,
    "layernorm_gelu": layernorm_gelu,
    "vit": vit,
    "encoder": lambda cfg, p, x: _tokens(cfg, p, x, causal=False),
    "tiny_gpt": lambda cfg, p, x: _tokens(cfg, p, x, causal=True),
}


def build(model, size):
    """(fn, params): fn(params, x) computes the model."""
    cfg = CONFIGS[model][size]
    params = {k: jnp.asarray(v) for k, v in weights(model, size).items()}
    f = _FUNCTIONS[model]
    return (lambda p, *xs: f(cfg, p, *xs)), params
