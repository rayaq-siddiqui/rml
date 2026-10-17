#!/usr/bin/env python3
"""Downloads a Hugging Face checkpoint into models/ for rml to load.

Fetches the files rml reads: the configs, tokenizer.json and the safetensors
weights, sharded or not. A file already on disk with the expected size is
skipped, and a transfer that ends short of it is retried. Gated models
(Llama, Gemma) need a token with access in $HF_TOKEN.
Run from the repo root:

    python3 tools/download_model.py HuggingFaceTB/SmolLM2-135M-Instruct
    python3 tools/download_model.py TinyLlama/TinyLlama-1.1B-Chat-v1.0 --revision <sha>
"""

import argparse
import json
import os
import pathlib
import shutil
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
HUB = "https://huggingface.co"
ATTEMPTS = 3


def request(url):
    headers = {"User-Agent": "rml-download"}
    if token := os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers))


CONFIGS = {
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
}


def wanted(name):
    return name in CONFIGS or ("/" not in name and name.endswith(".safetensors"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("repo", help="owner/name on the Hugging Face hub")
    parser.add_argument("--revision", default="main", help="branch, tag or commit")
    parser.add_argument("--dest", help="defaults to models/<name>")
    args = parser.parse_args()

    dest = pathlib.Path(args.dest) if args.dest else ROOT / "models" / args.repo.split("/")[-1]
    dest.mkdir(parents=True, exist_ok=True)
    with request(f"{HUB}/api/models/{args.repo}/revision/{args.revision}?blobs=true") as r:
        info = json.load(r)
    for sibling in info["siblings"]:
        name, size = sibling["rfilename"], sibling.get("size")
        if not wanted(name):
            continue
        path = dest / name
        if size is not None and path.exists() and path.stat().st_size == size:
            continue
        print(f"{name} ({(size or 0) / 2**20:.1f} MiB)", flush=True)
        partial = path.with_suffix(path.suffix + ".partial")
        url = f"{HUB}/{args.repo}/resolve/{info['sha']}/{name}"
        for attempt in range(1, ATTEMPTS + 1):
            with request(url) as r, open(partial, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            got = partial.stat().st_size
            if size is None or got == size:
                break
            print(f"  got {got} of {size} bytes (attempt {attempt} of {ATTEMPTS})", flush=True)
        else:
            sys.exit(f"{name}: download ended short {ATTEMPTS} times")
        partial.rename(path)
    print(f"{args.repo}@{info['sha'][:12]} in {dest}")


if __name__ == "__main__":
    main()
