# Third-party notices

rml's own code is under the [Apache License 2.0](../LICENSE). This page covers data in the repository
that comes from elsewhere. Libraries that Bazel downloads are listed in the
[README](../README.md#dependencies) and carry their own licenses.

| Files | Origin |
|---|---|
| `rml/llm/unicode_tables.cc` | Character categories of the Unicode Character Database 15.1.0, written by `tools/make_unicode_tables.py` from Python's `unicodedata`. Unicode License V3, below |
| `rml/llm/pretokenizer.cc`, `tools/make_*tokenizer_fixtures.py` | The text-splitting patterns that the GPT-2, Llama 3 and Qwen2 tokenizers publish. The matcher is rml's own |
| `rml/llm/testdata/*.config.json` | The architecture sizes of Llama 3.1 8B and SmolLM2 135M, in the form of their `config.json` |
| `rml/llm/testdata/goldens/*.json` | Token ids and top logits from running SmolLM2, TinyLlama, Qwen3, OLMoE and Gemma 3 on short test prompts. No weights |
| Every other `testdata/` file | Written by the scripts in `tools/`: random or hand-chosen weights, and tokenizers trained on text in those scripts |

## Example: shipping a program built with rml

A binary that links `//rml/llm` contains the Unicode tables and nlohmann/json, so its documentation
needs three texts: rml's `LICENSE`, the notice below, and
[nlohmann/json's MIT license](https://github.com/nlohmann/json/blob/develop/LICENSE.MIT). Models you
ship with it add theirs. To print the notice from a checkout:

```sh
sed -n '/^UNICODE LICENSE V3/,/^authorization of the copyright holder/p' docs/THIRD_PARTY_NOTICES.md
```

## Unicode License V3

```text
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2026 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```
