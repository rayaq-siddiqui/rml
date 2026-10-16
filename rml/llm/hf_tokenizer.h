#ifndef RML_LLM_HF_TOKENIZER_H_
#define RML_LLM_HF_TOKENIZER_H_

// Loads a Hugging Face tokenizer.json into a TokenizerSpec.
// https://rayaq.ca/ml-models/tokenization
//
// Supported: a BPE model with byte-level pre-tokenization (GPT-2, Llama 3,
// Qwen2, SmolLM) or with SentencePiece-style "▁" spaces and byte fallback
// (Llama 2, TinyLlama, Mistral, Gemma). Other models, normalizers and
// pre-tokenizers return kUnsupported. A Qwen-style NFC normalizer is accepted
// and skipped: it changes only text that is not already NFC.

#include <string>
#include <string_view>

#include "rml/core/status.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {

Expected<TokenizerSpec> ParseHfTokenizer(std::string_view json);

// Reads and parses `path`, then builds the tokenizer.
Expected<Tokenizer> LoadHfTokenizer(const std::string& path);

}  // namespace rml::llm

#endif  // RML_LLM_HF_TOKENIZER_H_
