#!/usr/bin/env python3
"""Writes small tokenizers and their reference encodings to rml/llm/testdata/.

Trains tiny tokenizers in each family rml supports with Hugging Face
`tokenizers` (byte-level BPE with the GPT-2 + digits, Llama 3 and Qwen2
pre-splits, and SentencePiece-style BPE with byte fallback) and with
`sentencepiece` itself (score-based BPE, as GGUF stores it). Each is saved in
the format rml loads, next to the ids the reference library produces for a
set of test strings. Run from the repo root:

    pip install tokenizers sentencepiece
    python3 tools/make_tokenizer_fixtures.py
"""

import io
import json
import pathlib

import sentencepiece as spm
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors
from tokenizers.trainers import BpeTrainer

OUT = pathlib.Path("rml/llm/testdata")

LLAMA3 = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
QWEN2 = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""

CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "Attention is all you need: queries, keys and values.",
    "A transformer stacks attention and feed-forward layers with residual connections.",
    "Tokenization splits text into pieces; byte-level BPE never fails on unseen text.",
    "In 2024, models with 8 billion parameters run on a 16 GB laptop.",
    "def softmax(x):\n    e = exp(x - max(x))\n    return e / e.sum()\n",
    "for (int i = 0; i < n; ++i) { sum += a[i] * b[i]; }",
    "It's what they'd've wanted, isn't it? We'll see, you're right.",
    "Les modèles de langue prédisent le prochain mot. Über alles, naïve café.",
    "Языковые модели предсказывают следующее слово.",
    "语言模型预测下一个词。日本語のテキストも少し。",
    "Numbers: 3.14159, 2.71828, 1,000,000 and 42.",
    "Emoji are bytes too 😀 👍🏽 🚀",
] * 20

TEXTS = [
    "Hello world",
    "The quick brown fox jumps over the lazy dog.",
    "It's 2024 and they're running 8B models locally!",
    "def f(x):\n    return x * 2\n\n",
    "  leading and trailing   ",
    "Ünïcödé café, 语言模型, Языковые",
    "rare emoji 🦀 and symbols ∑∫√",
    "unseen words: xylophone quizzaciously",
    "<|begin_of_text|>Hi<|eot_id|> literal specials",
    "",
]


def train_byte_level(splits, special, vocab_size=600):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = splits
    tok.decoder = decoders.ByteLevel()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(CORPUS, trainer)
    return tok


def with_bos(tok, bos):
    tok.post_processor = processors.TemplateProcessing(
        single=f"{bos} $A", pair=f"{bos} $A {bos} $B", special_tokens=[(bos, tok.token_to_id(bos))]
    )
    return tok


def llama3():
    tok = train_byte_level(
        pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(LLAMA3), behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        ),
        ["<|begin_of_text|>", "<|eot_id|>"],
    )
    tok = with_bos(tok, "<|begin_of_text|>")
    data = json.loads(tok.to_str())
    data["model"]["ignore_merges"] = True
    return Tokenizer.from_str(json.dumps(data))


def qwen2():
    return train_byte_level(
        pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(QWEN2), behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        ),
        ["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
    )


def gpt2_digits():
    return train_byte_level(
        pre_tokenizers.Sequence(
            [
                pre_tokenizers.Digits(individual_digits=True),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
            ]
        ),
        ["<|endoftext|>"],
    )


def spm_bpe():
    """Llama 2 style: SentencePiece BPE with byte fallback, as tokenizer.json."""
    byte_tokens = [f"<0x{b:02X}>" for b in range(256)]
    tok = Tokenizer(models.BPE(byte_fallback=True, unk_token="<unk>"))
    tok.normalizer = normalizers.Sequence(
        [normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")]
    )
    tok.decoder = decoders.Sequence(
        [
            decoders.Replace("▁", " "),
            decoders.ByteFallback(),
            decoders.Fuse(),
            decoders.Strip(" ", 1, 0),
        ]
    )
    trainer = BpeTrainer(
        vocab_size=700,
        special_tokens=["<unk>", "<s>", "</s>"] + byte_tokens,
        show_progress=False,
    )
    tok.train_from_iterator(CORPUS, trainer)
    tok = with_bos(tok, "<s>")
    # Llama 2 keeps the byte tokens in the vocabulary only, not as added tokens.
    data = json.loads(tok.to_str())
    data["added_tokens"] = [t for t in data["added_tokens"] if t["content"] not in byte_tokens]
    return Tokenizer.from_str(json.dumps(data))


def write_hf(name, tok):
    (OUT / f"{name}.tokenizer.json").write_text(tok.to_str() + "\n")
    cases = []
    for text in TEXTS:
        ids = tok.encode(text, add_special_tokens=False).ids
        with_special = tok.encode(text, add_special_tokens=True).ids
        cases.append(
            {
                "text": text,
                "ids": ids,
                "ids_with_bos": with_special,
                "decoded": tok.decode(ids, skip_special_tokens=False),
            }
        )
    return cases


def write_spm():
    """Score-based SentencePiece BPE, stored the way GGUF stores it."""
    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(CORPUS),
        model_writer=model,
        model_type="bpe",
        vocab_size=500,
        byte_fallback=True,
        character_coverage=0.9995,
        # Llama 2's settings: no normalization, spaces kept as written.
        normalization_rule_name="identity",
        remove_extra_whitespaces=False,
        minloglevel=2,
    )
    sp = spm.SentencePieceProcessor(model_proto=model.getvalue())
    vocab = []
    for i in range(sp.get_piece_size()):
        if sp.is_unknown(i):
            kind = 2
        elif sp.is_control(i):
            kind = 3
        elif sp.is_byte(i):
            kind = 6
        else:
            kind = 1
        vocab.append({"piece": sp.id_to_piece(i), "score": sp.get_score(i), "type": kind})
    (OUT / "spm.vocab.json").write_text(json.dumps(vocab, ensure_ascii=False) + "\n")
    cases = []
    for text in TEXTS:
        ids = sp.encode(text)
        cases.append({"text": text, "ids": ids, "decoded": sp.decode(ids)})
    return cases


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = {
        "llama3": write_hf("llama3", llama3()),
        "qwen2": write_hf("qwen2", qwen2()),
        "gpt2_digits": write_hf("gpt2_digits", gpt2_digits()),
        "spm_bpe": write_hf("spm_bpe", spm_bpe()),
        "spm": write_spm(),
    }
    (OUT / "tokenizer_cases.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
