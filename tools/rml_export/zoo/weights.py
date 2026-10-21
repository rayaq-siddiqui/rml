"""The model zoo's shapes and seeded weights, shared by every framework.

Each model is defined once per framework (torch_zoo.py, jax_zoo.py,
tf_zoo.py), and every definition loads its parameters from weights(), so all
three compute the same function. Layouts here are framework-neutral: dense
weights are [in, out] (y = x W + b) and conv weights [out, in, k, k].
"""

import numpy as np

MODELS = ["mlp", "cnn", "transformer_block", "layernorm_gelu"]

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
}


def _dense(rng, n_in, n_out):
    bound = 1 / np.sqrt(n_in)
    return (
        rng.uniform(-bound, bound, (n_in, n_out)).astype(np.float32),
        rng.uniform(-bound, bound, n_out).astype(np.float32),
    )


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
    return w


def example_inputs(model, size, batch, seed=0):
    """The model's input arrays for one batch: float32 features, or int32 token ids."""
    cfg = CONFIGS[model][size]
    rng = np.random.default_rng(seed)
    if model == "mlp":
        shapes = [(batch, cfg["sizes"][0])]
    elif model == "cnn":
        shapes = [(batch, cfg["channels"][0], cfg["image"], cfg["image"])]
    else:
        shapes = [(batch, cfg["seq"], cfg["dim"])]
    return [rng.standard_normal(shape).astype(np.float32) for shape in shapes]
