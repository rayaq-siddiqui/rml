"""A float64 numpy forward pass for decoder-only LLMs.

It follows the Hugging Face transformers modeling code for the families rml
loads (Llama, Qwen2/3, Qwen3-MoE, Mixtral, Gemma 3, OLMoE), taking weights named as in
a Hugging Face checkpoint. make_llm_fixtures.py and make_real_model_goldens.py
use it as the reference rml's decoder is tested against.
"""

import math

import numpy as np


def is_gemma(cfg):
    return cfg["model_type"] == "gemma3_text"


def layer_type(cfg, layer, gemma):
    # Older Gemma 3 configs give a period instead of a list: every
    # sliding_window_pattern-th layer is global.
    if "layer_types" in cfg:
        return cfg["layer_types"][layer]
    if gemma and (layer + 1) % cfg.get("sliding_window_pattern", 6) == 0:
        return "full_attention"
    return "sliding_attention"


def inv_freq_and_scale(cfg, head_dim, local=False):
    base = cfg["rope_local_base_freq"] if local else cfg["rope_theta"]
    inv_freq = 1.0 / base ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    scaling = None if local else cfg.get("rope_scaling")
    if scaling is None:
        return inv_freq, 1.0
    factor = scaling["factor"]
    if scaling["rope_type"] == "linear":
        return inv_freq / factor, 1.0
    old = scaling["original_max_position_embeddings"]
    if scaling["rope_type"] == "llama3":
        low_wavelen = old / scaling["low_freq_factor"]
        high_wavelen = old / scaling["high_freq_factor"]
        wavelen = 2 * math.pi / inv_freq
        scaled = np.where(wavelen > low_wavelen, inv_freq / factor, inv_freq)
        smooth = (old / wavelen - scaling["low_freq_factor"]) / (
            scaling["high_freq_factor"] - scaling["low_freq_factor"]
        )
        smoothed = (1 - smooth) * scaled / factor + smooth * scaled
        medium = ~(wavelen < high_wavelen) & ~(wavelen > low_wavelen)
        return np.where(medium, smoothed, scaled), 1.0
    if scaling["rope_type"] == "yarn":

        def correction_dim(rotations):
            return head_dim * math.log(old / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(correction_dim(32)), 0)
        high = min(math.ceil(correction_dim(1)), head_dim - 1)
        if low == high:
            high += 0.001
        ramp = np.clip((np.arange(head_dim // 2) - low) / (high - low), 0, 1)
        extrapolation = 1 - ramp
        inv_freq = inv_freq / factor * (1 - extrapolation) + inv_freq * extrapolation
        return inv_freq, 0.1 * math.log(factor) + 1.0
    raise ValueError(scaling["rope_type"])


def rms_norm(x, weight, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def silu(x):
    return x / (1 + np.exp(-x))


def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


class CastWeights:
    """Casts each weight to dtype when it is read, so a checkpoint larger than
    memory in float32 (OLMoE-1B-7B) never sits in memory whole."""

    def __init__(self, weights, dtype, gemma):
        self.weights, self.dtype, self.gemma = weights, dtype, gemma

    def __contains__(self, name):
        return name in self.weights

    def __getitem__(self, name):
        value = np.asarray(self.weights[name]).astype(self.dtype)
        # Gemma stores its norm weights as offsets from one.
        if self.gemma and name.endswith("norm.weight"):
            value = value + 1.0
        return value

    def get(self, name, default):
        return self[name] if name in self else default


def forward(cfg, w, tokens, dtype=np.float64):
    arch = cfg["model_type"]
    eps = cfg.get("rms_norm_eps", 1e-5 if arch in ("mixtral", "olmoe") else 1e-6)
    heads, kv_heads = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    head_dim = cfg.get("head_dim", cfg["hidden_size"] // heads)
    n = len(tokens)
    gemma = is_gemma(cfg)
    w = CastWeights(w, dtype, gemma)
    act = gelu_tanh if gemma else silu

    def rope_tables(local):
        inv_freq, attention_factor = inv_freq_and_scale(cfg, head_dim, local)
        angles = np.outer(np.arange(n), inv_freq)
        angles = np.concatenate([angles, angles], axis=-1)
        return np.cos(angles) * attention_factor, np.sin(angles) * attention_factor

    causal = np.tril(np.ones((n, n), dtype=bool))
    i, j = np.indices((n, n))
    sliding_mask = causal & (j > i - cfg["sliding_window"]) if cfg.get("sliding_window") else causal
    scale = cfg.get("query_pre_attn_scalar", head_dim) ** -0.5

    x = w["model.embed_tokens.weight"][tokens]
    if gemma:
        x = x * math.sqrt(cfg["hidden_size"])
    for layer in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{layer}."
        sliding = layer_type(cfg, layer, gemma) == "sliding_attention"
        mask = sliding_mask if sliding else causal
        cos, sin = rope_tables(local=gemma and sliding)
        h = rms_norm(x, w[p + "input_layernorm.weight"], eps)

        def proj(name, h=h, p=p):
            out = h @ w[p + f"self_attn.{name}_proj.weight"].T
            return out + w.get(p + f"self_attn.{name}_proj.bias", 0.0)

        q, k, v = proj("q"), proj("k"), proj("v")
        if arch == "olmoe":
            # OLMoE normalizes each projection across all heads at once.
            q = rms_norm(q, w[p + "self_attn.q_norm.weight"], eps)
            k = rms_norm(k, w[p + "self_attn.k_norm.weight"], eps)
        q = q.reshape(n, heads, head_dim).transpose(1, 0, 2)
        k = k.reshape(n, kv_heads, head_dim).transpose(1, 0, 2)
        v = v.reshape(n, kv_heads, head_dim).transpose(1, 0, 2)
        if arch != "olmoe" and p + "self_attn.q_norm.weight" in w:
            q = rms_norm(q, w[p + "self_attn.q_norm.weight"], eps)
            k = rms_norm(k, w[p + "self_attn.k_norm.weight"], eps)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        k = np.repeat(k, heads // kv_heads, axis=0)
        v = np.repeat(v, heads // kv_heads, axis=0)
        scores = q @ k.transpose(0, 2, 1) * scale
        scores = np.where(mask, scores, -np.inf)
        attn = (softmax(scores) @ v).transpose(1, 0, 2).reshape(n, heads * head_dim)
        attn = attn @ w[p + "self_attn.o_proj.weight"].T
        if gemma:
            x = x + rms_norm(attn, w[p + "post_attention_layernorm.weight"], eps)
            h = rms_norm(x, w[p + "pre_feedforward_layernorm.weight"], eps)
        else:
            x = x + attn
            h = rms_norm(x, w[p + "post_attention_layernorm.weight"], eps)
        if arch in ("mixtral", "qwen3_moe", "olmoe"):
            if arch == "mixtral":
                router = w[p + "block_sparse_moe.gate.weight"]
                names = [
                    (p + f"block_sparse_moe.experts.{e}.w1.weight",
                     p + f"block_sparse_moe.experts.{e}.w3.weight",
                     p + f"block_sparse_moe.experts.{e}.w2.weight")
                    for e in range(router.shape[0])
                ]
                normalize = True
            else:
                router = w[p + "mlp.gate.weight"]
                names = [
                    (p + f"mlp.experts.{e}.gate_proj.weight",
                     p + f"mlp.experts.{e}.up_proj.weight",
                     p + f"mlp.experts.{e}.down_proj.weight")
                    for e in range(router.shape[0])
                ]
                normalize = cfg.get("norm_topk_prob", False)
            probs = softmax(h @ router.T)
            out = np.zeros_like(h)
            experts = {}
            for t in range(n):
                top = np.argsort(-probs[t], kind="stable")[: cfg["num_experts_per_tok"]]
                weights = probs[t, top]
                if normalize:
                    weights = weights / weights.sum()
                for e, weight in zip(top, weights):
                    if e not in experts:
                        experts[e] = [w[name] for name in names[e]]
                    gate, up, down = experts[e]
                    out[t] += weight * (down @ (silu(gate @ h[t]) * (up @ h[t])))
            x = x + out
        else:
            gate = h @ w[p + "mlp.gate_proj.weight"].T
            up = h @ w[p + "mlp.up_proj.weight"].T
            out = (act(gate) * up) @ w[p + "mlp.down_proj.weight"].T
            if gemma:
                out = rms_norm(out, w[p + "post_feedforward_layernorm.weight"], eps)
            x = x + out

    x = rms_norm(x, w["model.norm.weight"], eps)
    tied = cfg.get("tie_word_embeddings", gemma)
    head = w["model.embed_tokens.weight" if tied else "lm_head.weight"]
    return x @ head.T
