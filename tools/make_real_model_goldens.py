#!/usr/bin/env python3
"""Writes rml/llm/testdata/goldens/<model>.json from a downloaded checkpoint.

real_model_test checks rml against these goldens when the checkpoint is on
disk. For a Hugging Face directory under models/, a golden holds:

  tokenizer  token ids that Hugging Face's tokenizers library gives for
             assorted texts (no special tokens added)
  chat       a short conversation, its prompt text in the model's chat format,
             and the prompt's token ids
  logits     the top logits at every prompt position, from the numpy
             reference forward pass in llm_reference.py (float32)
  greedy     the reference's greedy continuation of the prompt

Run from the repo root:

    pip install numpy tokenizers
    python3 tools/make_real_model_goldens.py SmolLM2-135M-Instruct chatml
"""

import json
import pathlib
import sys

import numpy as np
from tokenizers import Tokenizer

from llm_reference import forward

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOP_K = 8
GREEDY_TOKENS = 8

TEXTS = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "In 2024, 1234567 people paid $3.50 each.",
    "naïve café — 日本語のテキスト 🙂👍🏽",
    "def square(x):\n    return x ** 2\n",
    "  leading spaces,   runs of spaces\n\n\ttabs and\r\nnewlines  ",
    "I'm sure they'll say we've done what you'd've done.",
    "control \x04 bytes \x07 here",
    "<|im_start|>user\nhi<|im_end|>",
    "<|begin_of_text|><|start_header_id|>user<|end_header_id|>",
]

MESSAGES = [
    {"role": "system", "content": "You are a concise assistant."},
    {"role": "user", "content": "Name three colours."},
]


def chat_prompt(fmt, messages):
    if fmt == "chatml":
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + "<|im_start|>assistant\n"
    if fmt == "zephyr":
        text = "".join(f"<|{m['role']}|>\n{m['content']}</s>\n" for m in messages)
        return text + "<|assistant|>\n"
    if fmt == "tulu":
        text = "<|endoftext|>"
        for m in messages:
            end = "<|endoftext|>\n" if m["role"] == "assistant" else "\n"
            text += f"<|{m['role']}|>\n{m['content']}{end}"
        return text + "<|assistant|>\n"
    if fmt == "llama3":
        text = "".join(
            f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content'].strip()}<|eot_id|>"
            for m in messages
        )
        return text + "<|start_header_id|>assistant<|end_header_id|>\n\n"
    if fmt == "gemma":
        prefix = ""
        if messages and messages[0]["role"] == "system":
            prefix = messages[0]["content"] + "\n\n"
            messages = messages[1:]
        text = ""
        for i, m in enumerate(messages):
            role = "model" if m["role"] == "assistant" else m["role"]
            first = prefix if i == 0 else ""
            text += f"<start_of_turn>{role}\n{first}{m['content'].strip()}<end_of_turn>\n"
        return text + "<start_of_turn>model\n"
    raise ValueError(f"unknown chat format {fmt}")


def read_safetensors(path):
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + size)
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        begin, end = info["data_offsets"]
        if info["dtype"] not in ("BF16", "F16", "F32"):
            raise ValueError(f"{name}: unsupported dtype {info['dtype']}")
        out[name] = MappedTensor(data[begin:end], info["dtype"], info["shape"])
    return out


class MappedTensor:
    """A tensor left in the mapped file until the reference reads it, so
    checkpoints too large to hold in float32 still fit."""

    def __init__(self, raw, dtype, shape):
        self.raw, self.dtype, self.shape = raw, dtype, shape

    def __array__(self, dtype=None, copy=None):
        if self.dtype == "BF16":
            values = (self.raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif self.dtype == "F16":
            values = self.raw.view(np.float16).astype(np.float32)
        else:
            values = np.array(self.raw.view(np.float32))
        values = values.reshape(self.shape)
        return values if dtype is None else values.astype(dtype)


def read_weights(directory):
    index = directory / "model.safetensors.index.json"
    if not index.exists():
        return read_safetensors(directory / "model.safetensors")
    weights = {}
    for shard in sorted(set(json.loads(index.read_text())["weight_map"].values())):
        weights.update(read_safetensors(directory / shard))
    return weights


def main():
    name, fmt = sys.argv[1], sys.argv[2]
    directory = ROOT / "models" / name
    cfg = json.loads((directory / "config.json").read_text())
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    weights = read_weights(directory)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prompt = chat_prompt(fmt, MESSAGES)
    # The prompt as a chat runs it: with the BOS the tokenizer's post-processor
    # adds (Llama 2 and Gemma models need it).
    prompt_ids = tokenizer.encode(prompt).ids
    logits = forward(cfg, weights, prompt_ids, dtype=np.float32)
    top = []
    for row in logits:
        ids = np.argsort(-row, kind="stable")[:TOP_K]
        top.append([[int(i), round(float(row[i]), 4)] for i in ids])

    tokens = list(prompt_ids)
    greedy = []
    next_id = int(np.argmax(logits[-1]))
    for _ in range(GREEDY_TOKENS):
        greedy.append(next_id)
        tokens.append(next_id)
        next_id = int(np.argmax(forward(cfg, weights, tokens, dtype=np.float32)[-1]))

    golden = {
        "model": name,
        "tokenizer": [{"text": t, "ids": encode(t)} for t in TEXTS],
        "chat": {"format": fmt, "messages": MESSAGES, "prompt": prompt, "ids": prompt_ids},
        "logits": top,
        "greedy": greedy,
    }
    out = ROOT / "rml/llm/testdata/goldens" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {out}: greedy {tokenizer.decode(greedy)!r}")


if __name__ == "__main__":
    main()
