#!/usr/bin/env python3
"""Writes rml/llm/testdata/pretokenizer.json: reference pre-tokenizer splits.

Splits a set of tricky strings with Python's `regex` module on each model
family's original pattern, so the C++ hand-written matchers are checked
against a real regex engine. Run from the repo root:

    pip install regex
    python3 tools/make_pretokenizer_fixtures.py
"""

import json
import pathlib

import regex

PATTERNS = {
    "gpt2": r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
    "llama3": r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""",
    "qwen2": r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""",
}

TEXTS = [
    "",
    "Hello world",
    "Hello, world! How's it going?",
    "  leading spaces",
    "trailing spaces   ",
    "a\n\nb",
    "x \n y",
    "line one\r\nline two\r\n\r\n",
    "I'M sure you'RE right, it's what we'd've done; I'll go",
    "can't won't 'tis ''s",
    "1234567 and 89, 3.14159",
    "٣٤٥ ½ Ⅷ",
    "tab\there\t\tthere",
    "emoji \U0001F600\U0001F600 ok \U0001F44D\U0001F3FD",
    "über café naıve жизнь",
    "éx combining",
    "中文字符 日本語。こんにちは",
    "foo!!!\n\nbar...\n",
    "  \n  ",
    "$1,000.50 (net) [ok] {x}",
    " nbsp　ideographic em",
    "def f(x):\n    return x**2  # square\n",
    "   ",
    "\n",
    "a'b 'S 'T",
]


def main():
    out = {"texts": TEXTS, "splits": {}}
    for name, pattern in PATTERNS.items():
        out["splits"][name] = [regex.findall(pattern, t) for t in TEXTS]
    path = pathlib.Path("rml/llm/testdata/pretokenizer.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
