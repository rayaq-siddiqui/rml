#!/usr/bin/env python3
"""Writes rml/llm/testdata/models/: toy decoder models and their logits.

Each variant is a two-layer model a few thousand parameters in size, saved
twice: as a Hugging Face directory (config.json, bf16 model.safetensors) and
as a GGUF file laid out the way llama.cpp's converter lays it out (f16
matrices, f32 vectors, q/k rows permuted for Llama-family models, experts
stacked, Gemma's norms stored as 1 + w). The weights are exactly representable in both bf16 and f16, so
both files hold the same model. logits.json holds every prompt position's
logits from a float64 numpy forward pass that follows the Hugging Face
modeling code. The "llama" variant also gets a Q8_0 GGUF, whose reference
uses the dequantized weights. Run from the repo root:

    pip install gguf numpy
    python3 tools/make_llm_fixtures.py
"""

import json
import math
import pathlib
import struct

import gguf
import numpy as np
from gguf.quants import GGMLQuantizationType as T
from gguf.quants import dequantize, quantize
from llm_reference import forward, is_gemma

OUT = pathlib.Path(__file__).resolve().parent.parent / "rml/llm/testdata/models"

BASE = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=512,
    rms_norm_eps=1e-5,
    rope_theta=10000.0,
    hidden_act="silu",
    tie_word_embeddings=False,
    bos_token_id=1,
    eos_token_id=2,
)

VARIANTS = {
    "llama": dict(
        model_type="llama",
        tie_word_embeddings=True,
        rope_scaling=dict(
            rope_type="llama3",
            factor=8.0,
            low_freq_factor=1.0,
            high_freq_factor=4.0,
            original_max_position_embeddings=64,
        ),
    ),
    "qwen2": dict(model_type="qwen2", rope_theta=1000000.0, use_sliding_window=False),
    "qwen3": dict(
        model_type="qwen3",
        head_dim=16,
        rope_scaling=dict(rope_type="yarn", factor=4.0, original_max_position_embeddings=32),
    ),
    "mistral": dict(model_type="mistral", sliding_window=4),
    "mixtral": dict(model_type="mixtral", num_local_experts=4, num_experts_per_tok=2),
    "qwen3_moe": dict(
        model_type="qwen3_moe",
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        norm_topk_prob=True,
    ),
    # Layer 0 slides over four positions with its own RoPE base; layer 1 is
    # global with linear RoPE scaling.
    "gemma3": dict(
        model_type="gemma3_text",
        hidden_act="gelu_pytorch_tanh",
        hidden_activation="gelu_pytorch_tanh",
        head_dim=16,
        query_pre_attn_scalar=24,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention"],
        rope_theta=1000000.0,
        rope_local_base_freq=10000.0,
        rope_scaling=dict(rope_type="linear", factor=2.0),
        tie_word_embeddings=True,
        final_logit_softcapping=None,
        attn_logit_softcapping=None,
    ),
    "olmoe": dict(
        model_type="olmoe",
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=False,
        clip_qkv=None,
    ),
}

PROMPT_LENGTH = 10


def exact(values):
    """Rounds to bf16, flushing values too small for f16 to zero."""
    bits = values.astype(np.float32).view(np.uint32)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    out = bits.view(np.float32)
    out[np.abs(out) < 2.0**-14] = 0.0
    assert np.array_equal(out.astype(np.float16).astype(np.float32), out)
    return out


# --- Weights, named as in the Hugging Face checkpoint ----------------------


def make_weights(cfg, rng):
    hidden = cfg["hidden_size"]
    head_dim = cfg.get("head_dim", hidden // cfg["num_attention_heads"])
    q_size = cfg["num_attention_heads"] * head_dim
    kv_size = cfg["num_key_value_heads"] * head_dim
    arch = cfg["model_type"]

    def mat(rows, cols):
        return exact(rng.normal(0.0, 1.0 / math.sqrt(cols), (rows, cols)))

    # Gemma's RMSNorm scales by 1 + w.
    norm_offset = 0.0 if is_gemma(cfg) else 1.0

    def norm(size):
        return exact(norm_offset + rng.normal(0.0, 0.1, size))

    w = {"model.embed_tokens.weight": mat(cfg["vocab_size"], hidden)}
    for layer in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{layer}."
        w[p + "input_layernorm.weight"] = norm(hidden)
        w[p + "post_attention_layernorm.weight"] = norm(hidden)
        if is_gemma(cfg):
            w[p + "pre_feedforward_layernorm.weight"] = norm(hidden)
            w[p + "post_feedforward_layernorm.weight"] = norm(hidden)
        w[p + "self_attn.q_proj.weight"] = mat(q_size, hidden)
        w[p + "self_attn.k_proj.weight"] = mat(kv_size, hidden)
        w[p + "self_attn.v_proj.weight"] = mat(kv_size, hidden)
        w[p + "self_attn.o_proj.weight"] = mat(hidden, q_size)
        if arch == "qwen2":
            for name, size in (("q", q_size), ("k", kv_size), ("v", kv_size)):
                w[p + f"self_attn.{name}_proj.bias"] = exact(rng.normal(0.0, 0.1, size))
        if arch in ("qwen3", "qwen3_moe", "gemma3_text"):
            w[p + "self_attn.q_norm.weight"] = norm(head_dim)
            w[p + "self_attn.k_norm.weight"] = norm(head_dim)
        if arch == "olmoe":
            w[p + "self_attn.q_norm.weight"] = norm(q_size)
            w[p + "self_attn.k_norm.weight"] = norm(kv_size)
        if arch == "mixtral":
            inter = cfg["intermediate_size"]
            w[p + "block_sparse_moe.gate.weight"] = mat(cfg["num_local_experts"], hidden)
            for e in range(cfg["num_local_experts"]):
                q = p + f"block_sparse_moe.experts.{e}."
                w[q + "w1.weight"] = mat(inter, hidden)
                w[q + "w3.weight"] = mat(inter, hidden)
                w[q + "w2.weight"] = mat(hidden, inter)
        elif arch in ("qwen3_moe", "olmoe"):
            inter = cfg["moe_intermediate_size" if arch == "qwen3_moe" else "intermediate_size"]
            w[p + "mlp.gate.weight"] = mat(cfg["num_experts"], hidden)
            for e in range(cfg["num_experts"]):
                q = p + f"mlp.experts.{e}."
                w[q + "gate_proj.weight"] = mat(inter, hidden)
                w[q + "up_proj.weight"] = mat(inter, hidden)
                w[q + "down_proj.weight"] = mat(hidden, inter)
        else:
            inter = cfg["intermediate_size"]
            w[p + "mlp.gate_proj.weight"] = mat(inter, hidden)
            w[p + "mlp.up_proj.weight"] = mat(inter, hidden)
            w[p + "mlp.down_proj.weight"] = mat(hidden, inter)
    w["model.norm.weight"] = norm(hidden)
    if not cfg["tie_word_embeddings"]:
        w["lm_head.weight"] = mat(cfg["vocab_size"], hidden)
    return w


# --- Writers ---------------------------------------------------------------


def write_safetensors(path, weights):
    header, blobs, offset = {}, [], 0
    for name, value in weights.items():
        data = (value.astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
        header[name] = dict(dtype="BF16", shape=list(value.shape), data_offsets=[offset, offset + len(data)])
        blobs.append(data)
        offset += len(data)
    header["__metadata__"] = {"format": "pt"}
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))


GGUF_ARCH = {"llama": "llama", "mistral": "llama", "mixtral": "llama",
             "qwen2": "qwen2", "qwen3": "qwen3", "qwen3_moe": "qwen3moe", "gemma3_text": "gemma3", "olmoe": "olmoe"}

GGUF_BLOCK_NAMES = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_proj.bias": "attn_q.bias",
    "self_attn.k_proj.bias": "attn_k.bias",
    "self_attn.v_proj.bias": "attn_v.bias",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "mlp.gate.weight": "ffn_gate_inp.weight",
    "block_sparse_moe.gate.weight": "ffn_gate_inp.weight",
}

GEMMA_BLOCK_NAMES = {
    **GGUF_BLOCK_NAMES,
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "pre_feedforward_layernorm.weight": "ffn_norm.weight",
    "post_feedforward_layernorm.weight": "post_ffw_norm.weight",
}


def permute(w, n_head):
    """llama.cpp's convert_hf_to_gguf.py LlamaModel.permute."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def llama3_rope_factors(cfg, head_dim):
    s = cfg["rope_scaling"]
    inv_freq = 1.0 / cfg["rope_theta"] ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    old = s["original_max_position_embeddings"]
    low_wavelen, high_wavelen = old / s["low_freq_factor"], old / s["high_freq_factor"]
    factors = []
    for freq in inv_freq:
        wavelen = 2 * math.pi / freq
        if wavelen < high_wavelen:
            factors.append(1.0)
        elif wavelen > low_wavelen:
            factors.append(s["factor"])
        else:
            smooth = (old / wavelen - s["low_freq_factor"]) / (s["high_freq_factor"] - s["low_freq_factor"])
            factors.append(1 / ((1 - smooth) / s["factor"] + smooth))
    return np.array(factors, dtype=np.float32)


def gguf_tensors(cfg, weights):
    """GGUF name -> f32 array, permuted and stacked as the converter does."""
    arch = GGUF_ARCH[cfg["model_type"]]
    heads, kv_heads = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    out = {
        "token_embd.weight": weights["model.embed_tokens.weight"],
        "output_norm.weight": weights["model.norm.weight"],
    }
    if "lm_head.weight" in weights:
        out["output.weight"] = weights["lm_head.weight"]
    for layer in range(cfg["num_hidden_layers"]):
        p, g = f"model.layers.{layer}.", f"blk.{layer}."
        for hf, name in (GEMMA_BLOCK_NAMES if is_gemma(cfg) else GGUF_BLOCK_NAMES).items():
            if p + hf not in weights:
                continue
            value = weights[p + hf]
            if arch == "llama" and hf == "self_attn.q_proj.weight":
                value = permute(value, heads)
            if arch == "llama" and hf == "self_attn.k_proj.weight":
                value = permute(value, kv_heads)
            out[g + name] = value
        num_experts = cfg.get("num_local_experts", cfg.get("num_experts", 0))
        if num_experts:
            if cfg["model_type"] == "mixtral":
                parts = {"gate": "block_sparse_moe.experts.{}.w1", "up": "block_sparse_moe.experts.{}.w3",
                         "down": "block_sparse_moe.experts.{}.w2"}
            else:
                parts = {part: f"mlp.experts.{{}}.{part}_proj" for part in ("gate", "up", "down")}
            for part, pattern in parts.items():
                out[g + f"ffn_{part}_exps.weight"] = np.stack(
                    [weights[p + pattern.format(e) + ".weight"] for e in range(num_experts)])
    if is_gemma(cfg):
        out = {k: v + 1.0 if k.endswith("norm.weight") else v for k, v in out.items()}
    return out


def write_gguf(path, cfg, tensors, quant):
    arch = GGUF_ARCH[cfg["model_type"]]
    writer = gguf.GGUFWriter(str(path), arch)
    head_dim = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    writer.add_context_length(cfg["max_position_embeddings"])
    writer.add_embedding_length(cfg["hidden_size"])
    writer.add_block_count(cfg["num_hidden_layers"])
    writer.add_head_count(cfg["num_attention_heads"])
    writer.add_head_count_kv(cfg["num_key_value_heads"])
    writer.add_key_length(head_dim)
    writer.add_value_length(head_dim)
    writer.add_rope_dimension_count(head_dim)
    writer.add_layer_norm_rms_eps(cfg["rms_norm_eps"])
    writer.add_rope_freq_base(cfg["rope_theta"])
    writer.add_bos_token_id(cfg["bos_token_id"])
    writer.add_eos_token_id(cfg["eos_token_id"])
    if cfg["model_type"] == "qwen3_moe":
        writer.add_feed_forward_length(cfg["intermediate_size"])
        writer.add_expert_feed_forward_length(cfg["moe_intermediate_size"])
    else:
        writer.add_feed_forward_length(cfg["intermediate_size"])
    num_experts = cfg.get("num_local_experts", cfg.get("num_experts", 0))
    if num_experts:
        writer.add_expert_count(num_experts)
        writer.add_expert_used_count(cfg["num_experts_per_tok"])
    if cfg.get("sliding_window"):
        writer.add_sliding_window(cfg["sliding_window"])
    scaling = cfg.get("rope_scaling")
    if is_gemma(cfg):
        writer.add_array(f"{arch}.attention.sliding_window_pattern",
                         [t == "sliding_attention" for t in cfg["layer_types"]])
        writer.add_float32(f"{arch}.attention.scale", cfg["query_pre_attn_scalar"] ** -0.5)
        writer.add_float32(f"{arch}.rope.freq_base_swa", cfg["rope_local_base_freq"])
    if scaling and scaling["rope_type"] == "linear":
        writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
        writer.add_rope_scaling_factor(scaling["factor"])
    if scaling and scaling["rope_type"] == "yarn":
        writer.add_rope_scaling_type(gguf.RopeScalingType.YARN)
        writer.add_rope_scaling_factor(scaling["factor"])
        writer.add_rope_scaling_orig_ctx_len(scaling["original_max_position_embeddings"])
    if scaling and scaling["rope_type"] == "llama3":
        writer.add_tensor("rope_freqs.weight", llama3_rope_factors(cfg, head_dim))
    for name, value in tensors.items():
        if value.ndim == 1:
            writer.add_tensor(name, value.astype(np.float32))
        elif quant:
            writer.add_tensor(name, quantize(value, T.Q8_0), raw_dtype=T.Q8_0)
        else:
            writer.add_tensor(name, value.astype(np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def round_trip_q8_0(weights):
    """The weights a Q8_0 file holds: matrices quantized row by row."""
    return {name: value if value.ndim == 1 else dequantize(quantize(value, T.Q8_0), T.Q8_0)
            for name, value in weights.items()}


def logits_json(tokens, logits):
    return {"tokens": tokens, "logits": [[float(f"{v:.6g}") for v in row] for row in logits]}


def main():
    rng = np.random.default_rng(20261016)
    for name, overrides in VARIANTS.items():
        cfg = {**BASE, **overrides}
        weights = make_weights(cfg, rng)
        tokens = [int(t) for t in rng.integers(0, cfg["vocab_size"], PROMPT_LENGTH)]
        directory = OUT / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        write_safetensors(directory / "model.safetensors", weights)
        write_gguf(OUT / f"{name}.gguf", cfg, gguf_tensors(cfg, weights), quant=False)
        expected = {"f16": logits_json(tokens, forward(cfg, weights, tokens))}
        if name == "llama":
            write_gguf(OUT / f"{name}.q8_0.gguf", cfg, gguf_tensors(cfg, weights), quant=True)
            expected["q8_0"] = logits_json(tokens, forward(cfg, round_trip_q8_0(weights), tokens))
        (directory / "logits.json").write_text(json.dumps(expected) + "\n")


if __name__ == "__main__":
    main()
