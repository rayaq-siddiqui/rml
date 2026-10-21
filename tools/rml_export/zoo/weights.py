"""The model zoo's shapes and seeded weights, shared by every framework.

Each model is defined once per framework (torch_zoo.py, jax_zoo.py,
tf_zoo.py), and every definition loads its parameters from weights(), so all
three compute the same function. Layouts here are framework-neutral: dense
weights are [in, out] (y = x W + b) and conv weights [out, in, k, k].
"""

import numpy as np

MODELS = ["mlp", "cnn", "transformer_block", "layernorm_gelu", "vit", "encoder", "tiny_gpt", "rnn", "lstm", "ssm",
          "autoencoder", "vae", "gan_generator", "diffusion_mlp", "unet",
          "gcn", "two_tower", "clip", "moe"]

# Models whose input is int32 token ids rather than float features.
TOKEN_MODELS = {"encoder", "tiny_gpt"}

# "tiny" sizes are committed as test fixtures; "bench" sizes are benchmarked.
CONFIGS = {
    "mlp": {
        "tiny": {"sizes": [12, 16, 16, 4]},
        "bench": {"sizes": [784, 512, 256, 10]},
    },
    "cnn": {
        "tiny": {"image": 8, "channels": [1, 3, 4], "classes": 5},
        "bench": {"image": 28, "channels": [1, 16, 32], "classes": 10},
    },
    "transformer_block": {
        "tiny": {"seq": 5, "dim": 8, "heads": 2, "hidden": 16},
        "bench": {"seq": 64, "dim": 256, "heads": 4, "hidden": 1024},
    },
    "layernorm_gelu": {
        "tiny": {"seq": 3, "dim": 8, "hidden": 12},
        "bench": {"seq": 64, "dim": 512, "hidden": 2048},
    },
    "vit": {
        "tiny": {"image": 8, "channels": 1, "patch": 4, "dim": 8, "heads": 2, "hidden": 16, "layers": 2, "classes": 5},
        "bench": {"image": 32, "channels": 3, "patch": 4, "dim": 192, "heads": 3, "hidden": 768, "layers": 4, "classes": 10},
    },
    "encoder": {
        "tiny": {"vocab": 11, "seq": 5, "dim": 8, "heads": 2, "hidden": 16, "layers": 2},
        "bench": {"vocab": 1024, "seq": 64, "dim": 256, "heads": 4, "hidden": 1024, "layers": 4},
    },
    "tiny_gpt": {
        "tiny": {"vocab": 11, "seq": 5, "dim": 8, "heads": 2, "hidden": 16, "layers": 2},
        "bench": {"vocab": 1024, "seq": 64, "dim": 256, "heads": 4, "hidden": 1024, "layers": 4},
    },
    "rnn": {
        "tiny": {"seq": 5, "input": 3, "hidden": 4, "out": 2},
        "bench": {"seq": 64, "input": 64, "hidden": 256, "out": 10},
    },
    "lstm": {
        "tiny": {"seq": 5, "input": 3, "hidden": 4, "out": 2},
        "bench": {"seq": 64, "input": 64, "hidden": 256, "out": 10},
    },
    "autoencoder": {"tiny": {"data": 12, "hidden": 8, "latent": 2}, "bench": {"data": 784, "hidden": 512, "latent": 32}},
    "vae": {"tiny": {"data": 12, "hidden": 8, "latent": 2}, "bench": {"data": 784, "hidden": 512, "latent": 32}},
    "gan_generator": {"tiny": {"data": 12, "hidden": 8, "latent": 3}, "bench": {"data": 784, "hidden": 512, "latent": 64}},
    "diffusion_mlp": {"tiny": {"data": 2, "freqs": 4, "hidden": 8}, "bench": {"data": 64, "freqs": 64, "hidden": 512}},
    "unet": {
        "tiny": {"image": 8, "channels": 1, "c1": 2, "c2": 4, "freqs": 4},
        "bench": {"image": 32, "channels": 3, "c1": 32, "c2": 64, "freqs": 64},
    },
    "gcn": {"tiny": {"nodes": 6, "features": 3, "hidden": 4, "classes": 2},
            "bench": {"nodes": 256, "features": 64, "hidden": 128, "classes": 8}},
    "two_tower": {"tiny": {"user": 5, "item": 4, "hidden": 8, "embed": 3},
                  "bench": {"user": 128, "item": 128, "hidden": 256, "embed": 64}},
    "clip": {"tiny": {"image": 8, "channels": 2, "vocab": 11, "seq": 4, "embed": 3},
             "bench": {"image": 28, "channels": 16, "vocab": 1024, "seq": 16, "embed": 64}},
    "moe": {"tiny": {"seq": 3, "dim": 4, "experts": 4, "hidden": 6, "k": 2},
            "bench": {"seq": 64, "dim": 256, "experts": 8, "hidden": 512, "k": 2}},
    "ssm": {
        "tiny": {"seq": 5, "input": 3, "hidden": 4, "out": 2},
        "bench": {"seq": 256, "input": 64, "hidden": 256, "out": 64},
    },
}


def _dense(rng, n_in, n_out):
    bound = 1 / np.sqrt(n_in)
    return (
        rng.uniform(-bound, bound, (n_in, n_out)).astype(np.float32),
        rng.uniform(-bound, bound, n_out).astype(np.float32),
    )


def _block(rng, w, prefix, d, h):
    """One pre-norm transformer block: ln1, qkv, proj, ln2, fc1, fc2."""
    for name in ("ln1", "ln2"):
        w[f"{prefix}{name}.g"] = (1 + 0.1 * rng.standard_normal(d)).astype(np.float32)
        w[f"{prefix}{name}.b"] = (0.1 * rng.standard_normal(d)).astype(np.float32)
    w[f"{prefix}qkv.w"], w[f"{prefix}qkv.b"] = _dense(rng, d, 3 * d)
    w[f"{prefix}proj.w"], w[f"{prefix}proj.b"] = _dense(rng, d, d)
    w[f"{prefix}fc1.w"], w[f"{prefix}fc1.b"] = _dense(rng, d, h)
    w[f"{prefix}fc2.w"], w[f"{prefix}fc2.b"] = _dense(rng, h, d)


def weights(model, size):
    """Named float32 arrays for `model` at config `size`, from a fixed seed."""
    cfg = CONFIGS[model][size]
    rng = np.random.default_rng(1234 + MODELS.index(model))
    w = {}
    if model == "mlp":
        sizes = cfg["sizes"]
        for i in range(len(sizes) - 1):
            w[f"fc{i}.w"], w[f"fc{i}.b"] = _dense(rng, sizes[i], sizes[i + 1])
    elif model == "cnn":
        chans = cfg["channels"]
        for i in range(len(chans) - 1):
            bound = 1 / np.sqrt(chans[i] * 9)
            w[f"conv{i}.w"] = rng.uniform(-bound, bound, (chans[i + 1], chans[i], 3, 3)).astype(np.float32)
            w[f"conv{i}.b"] = rng.uniform(-bound, bound, chans[i + 1]).astype(np.float32)
        side = cfg["image"] // 2 ** (len(chans) - 1)
        w["fc.w"], w["fc.b"] = _dense(rng, chans[-1] * side * side, cfg["classes"])
    elif model == "transformer_block":
        d, h = cfg["dim"], cfg["hidden"]
        for name in ("ln1", "ln2"):
            w[f"{name}.g"] = (1 + 0.1 * rng.standard_normal(d)).astype(np.float32)
            w[f"{name}.b"] = (0.1 * rng.standard_normal(d)).astype(np.float32)
        w["qkv.w"], w["qkv.b"] = _dense(rng, d, 3 * d)
        w["proj.w"], w["proj.b"] = _dense(rng, d, d)
        w["fc1.w"], w["fc1.b"] = _dense(rng, d, h)
        w["fc2.w"], w["fc2.b"] = _dense(rng, h, d)
    elif model == "layernorm_gelu":
        d = cfg["dim"]
        w["ln.g"] = (1 + 0.1 * rng.standard_normal(d)).astype(np.float32)
        w["ln.b"] = (0.1 * rng.standard_normal(d)).astype(np.float32)
        w["fc.w"], w["fc.b"] = _dense(rng, d, cfg["hidden"])
    elif model in ("vit", "encoder", "tiny_gpt"):
        d = cfg["dim"]
        if model == "vit":
            patch_in = cfg["channels"] * cfg["patch"] ** 2
            n = (cfg["image"] // cfg["patch"]) ** 2 + 1
            w["patch.w"], w["patch.b"] = _dense(rng, patch_in, d)
            w["cls"] = (0.1 * rng.standard_normal((1, 1, d))).astype(np.float32)
            w["pos"] = (0.1 * rng.standard_normal((n, d))).astype(np.float32)
        else:
            w["tok"] = (0.5 * rng.standard_normal((cfg["vocab"], d))).astype(np.float32)
            w["pos"] = (0.1 * rng.standard_normal((cfg["seq"], d))).astype(np.float32)
        for layer in range(cfg["layers"]):
            _block(rng, w, f"blocks.{layer}.", d, cfg["hidden"])
        w["ln_f.g"] = (1 + 0.1 * rng.standard_normal(d)).astype(np.float32)
        w["ln_f.b"] = (0.1 * rng.standard_normal(d)).astype(np.float32)
        out = cfg["classes"] if model == "vit" else cfg["vocab"]
        w["head.w"], w["head.b"] = _dense(rng, d, out)
    elif model in ("rnn", "lstm"):
        gates = 4 if model == "lstm" else 1
        h = cfg["hidden"]
        w["w_ih"], w["b_ih"] = _dense(rng, cfg["input"], gates * h)
        w["w_hh"], w["b_hh"] = _dense(rng, h, gates * h)
        w["head.w"], w["head.b"] = _dense(rng, h, cfg["out"])
    elif model in ("autoencoder", "vae", "gan_generator"):
        d, h, z = cfg["data"], cfg["hidden"], cfg["latent"]
        if model != "gan_generator":
            w["enc.w"], w["enc.b"] = _dense(rng, d, h)
            w["mu.w"], w["mu.b"] = _dense(rng, h, z)
        if model == "vae":
            w["logvar.w"], w["logvar.b"] = _dense(rng, h, z)
        w["dec1.w"], w["dec1.b"] = _dense(rng, z, h)
        w["dec2.w"], w["dec2.b"] = _dense(rng, h, h)
        w["dec3.w"], w["dec3.b"] = _dense(rng, h, d)
    elif model == "diffusion_mlp":
        d, h = cfg["data"], cfg["hidden"]
        w["fc1.w"], w["fc1.b"] = _dense(rng, d + cfg["freqs"], h)
        w["fc2.w"], w["fc2.b"] = _dense(rng, h, h)
        w["fc3.w"], w["fc3.b"] = _dense(rng, h, d)
    elif model == "unet":
        c, c1, c2 = cfg["channels"], cfg["c1"], cfg["c2"]
        for name, cin, cout, k in [("in", c, c1, 3), ("down", c1, c2, 3), ("mid", c2, c2, 3),
                                   ("up", c2 + c1, c1, 3), ("out", c1, c, 1)]:
            bound = 1 / np.sqrt(cin * k * k)
            w[name + ".w"] = rng.uniform(-bound, bound, (cout, cin, k, k)).astype(np.float32)
            w[name + ".b"] = rng.uniform(-bound, bound, cout).astype(np.float32)
        w["time.w"], w["time.b"] = _dense(rng, cfg["freqs"], c1)
    elif model == "gcn":
        w["gc1.w"], w["gc1.b"] = _dense(rng, cfg["features"], cfg["hidden"])
        w["gc2.w"], w["gc2.b"] = _dense(rng, cfg["hidden"], cfg["classes"])
    elif model == "two_tower":
        for tower in ("user", "item"):
            w[f"{tower}1.w"], w[f"{tower}1.b"] = _dense(rng, cfg[tower], cfg["hidden"])
            w[f"{tower}2.w"], w[f"{tower}2.b"] = _dense(rng, cfg["hidden"], cfg["embed"])
    elif model == "clip":
        c, side = cfg["channels"], cfg["image"] // 2
        bound = 1 / np.sqrt(9)
        w["conv.w"] = rng.uniform(-bound, bound, (c, 1, 3, 3)).astype(np.float32)
        w["conv.b"] = rng.uniform(-bound, bound, c).astype(np.float32)
        w["img.w"], w["img.b"] = _dense(rng, c * side * side, cfg["embed"])
        w["tok"] = (0.5 * rng.standard_normal((cfg["vocab"], cfg["embed"]))).astype(np.float32)
        w["txt.w"], w["txt.b"] = _dense(rng, cfg["embed"], cfg["embed"])
    elif model == "moe":
        d, h = cfg["dim"], cfg["hidden"]
        w["router.w"], _ = _dense(rng, d, cfg["experts"])
        for e in range(cfg["experts"]):
            w[f"expert{e}.w1"], w[f"expert{e}.b1"] = _dense(rng, d, h)
            w[f"expert{e}.w2"], w[f"expert{e}.b2"] = _dense(rng, h, d)
    elif model == "ssm":
        h = cfg["hidden"]
        # Decays spread over timescales of 2 to 100 steps.
        w["a"] = np.exp(-1 / np.geomspace(2, 100, h)).astype(np.float32)
        w["w_in"], _ = _dense(rng, cfg["input"], h)
        w["w_out"], w["b_out"] = _dense(rng, h, cfg["out"])
    return w


def normalized_adjacency(rng, batch, n):
    """D^-1/2 (A + I) D^-1/2 for random undirected graphs, one per batch entry (the GCN page's A_hat)."""
    a = (rng.uniform(size=(batch, n, n)) < 0.3).astype(np.float32)
    a = np.maximum(a, a.transpose(0, 2, 1)) * (1 - np.eye(n, dtype=np.float32)) + np.eye(n, dtype=np.float32)
    d = 1 / np.sqrt(a.sum(-1))
    return (a * d[:, :, None] * d[:, None, :]).astype(np.float32)


def time_frequencies(n):
    """The n / 2 frequencies of the sinusoidal timestep features, 1 down to 1e-4."""
    return np.exp(-np.log(10000.0) * np.arange(n // 2) / (n // 2)).astype(np.float32)


def example_inputs(model, size, batch, seed=0):
    """The model's input arrays for one batch: float32 features, or int32 token ids."""
    cfg = CONFIGS[model][size]
    rng = np.random.default_rng(seed)
    if model in TOKEN_MODELS:
        return [rng.integers(0, cfg["vocab"], (batch, cfg["seq"]), dtype=np.int32)]
    if model == "mlp":
        shapes = [(batch, cfg["sizes"][0])]
    elif model == "cnn":
        shapes = [(batch, cfg["channels"][0], cfg["image"], cfg["image"])]
    elif model == "vit":
        shapes = [(batch, cfg["channels"], cfg["image"], cfg["image"])]
    elif model in ("rnn", "lstm", "ssm"):
        shapes = [(batch, cfg["seq"], cfg["input"])]
    elif model == "autoencoder":
        shapes = [(batch, cfg["data"])]
    elif model == "vae":
        shapes = [(batch, cfg["data"]), (batch, cfg["latent"])]
    elif model == "gan_generator":
        shapes = [(batch, cfg["latent"])]
    elif model == "gcn":
        return [rng.standard_normal((batch, cfg["nodes"], cfg["features"])).astype(np.float32),
                normalized_adjacency(rng, batch, cfg["nodes"])]
    elif model == "two_tower":
        shapes = [(batch, cfg["user"]), (batch, cfg["item"])]
    elif model == "clip":
        return [rng.standard_normal((batch, 1, cfg["image"], cfg["image"])).astype(np.float32),
                rng.integers(0, cfg["vocab"], (batch, cfg["seq"]), dtype=np.int32)]
    elif model == "moe":
        shapes = [(batch, cfg["seq"], cfg["dim"])]
    elif model in ("diffusion_mlp", "unet"):
        x_shape = (batch, cfg["data"]) if model == "diffusion_mlp" else (batch, cfg["channels"], cfg["image"], cfg["image"])
        t = rng.uniform(0, 100, batch).astype(np.float32)
        return [rng.standard_normal(x_shape).astype(np.float32), t]
    else:
        shapes = [(batch, cfg["seq"], cfg["dim"])]
    return [rng.standard_normal(shape).astype(np.float32) for shape in shapes]
