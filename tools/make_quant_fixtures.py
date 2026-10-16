#!/usr/bin/env python3
"""Writes rml/quant/testdata/gguf_quants.json: reference (de)quantization.

For each ggml block type, random block bytes (with finite f16 scales) and the
f32 values gguf-py's reference dequantizes them to; for Q8_0 and Q4_0, also
random f32 rows and the block bytes gguf-py quantizes them to. gguf-py
(MIT, from llama.cpp) is an implementation independent of rml's. Run from the
repo root:

    pip install gguf
    python3 tools/make_quant_fixtures.py
"""

import json
import pathlib

import numpy as np
from gguf.quants import GGMLQuantizationType as T
from gguf.quants import dequantize, quantize

OUT = pathlib.Path(__file__).resolve().parent.parent / "rml/quant/testdata/gguf_quants.json"

# Block size in bytes, and the byte offsets of its f16 scale fields.
BLOCKS = {
    "Q4_0": (T.Q4_0, 18, [0]),
    "Q4_1": (T.Q4_1, 20, [0, 2]),
    "Q5_0": (T.Q5_0, 22, [0]),
    "Q5_1": (T.Q5_1, 24, [0, 2]),
    "Q8_0": (T.Q8_0, 34, [0]),
    "Q2_K": (T.Q2_K, 84, [80, 82]),
    "Q3_K": (T.Q3_K, 110, [108]),
    "Q4_K": (T.Q4_K, 144, [0, 2]),
    "Q5_K": (T.Q5_K, 176, [0, 2]),
    "Q6_K": (T.Q6_K, 210, [208]),
}


def main():
    rng = np.random.default_rng(0)
    out = {"dequantize": {}, "quantize": {}}
    for name, (qtype, size, scales) in BLOCKS.items():
        blocks = 2
        data = rng.integers(0, 256, size=blocks * size, dtype=np.uint8)
        for b in range(blocks):
            for offset in scales:
                scale = np.float16(rng.uniform(-0.05, 0.05))
                data[b * size + offset : b * size + offset + 2] = np.frombuffer(
                    scale.tobytes(), dtype=np.uint8
                )
        values = dequantize(data, qtype).astype(np.float32)
        out["dequantize"][name] = {
            "bytes": data.tobytes().hex(),
            "values": [float(v) for v in values],
        }
    for name, qtype in (("Q8_0", T.Q8_0), ("Q4_0", T.Q4_0)):
        x = (rng.standard_normal(96) * 2).astype(np.float32)
        x[5] = 0.0
        x[40:72] = 0.0  # An all-zero block has d = 0.
        out["quantize"][name] = {
            "values": [float(v) for v in x],
            "bytes": quantize(x, qtype).tobytes().hex(),
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
