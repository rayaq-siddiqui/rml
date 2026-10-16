#ifndef RML_LLM_GGUF_TOKENIZER_H_
#define RML_LLM_GGUF_TOKENIZER_H_

// Builds a tokenizer from a GGUF file's tokenizer.ggml.* metadata.
// https://rayaq.ca/ml-models/tokenization
//
// tokenizer.ggml.model "llama" is SentencePiece BPE (scored pieces, byte
// fallback) and "gpt2" is byte-level BPE, whose pre-split comes from
// tokenizer.ggml.pre:
//
//   "llama-bpe", "llama3"            Llama 3 split, word tokens skip merges
//   "qwen2"                          Qwen2 split (single digits)
//   "gpt-2", "olmo"                  GPT-2 split
//   "smollm", "starcoder", "refact"  single digits, then the GPT-2 split
//
// Other models and pre-splits return kUnsupported. End-of-sequence ids are
// the union of eos, eot and eom, so generation stops at any of them.

#include "rml/core/status.h"
#include "rml/io/gguf.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {

Expected<TokenizerSpec> TokenizerSpecFromGguf(const io::GgufReader& gguf);
Expected<Tokenizer> LoadGgufTokenizer(const io::GgufReader& gguf);

}  // namespace rml::llm

#endif  // RML_LLM_GGUF_TOKENIZER_H_
