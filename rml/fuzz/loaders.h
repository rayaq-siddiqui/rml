#ifndef RML_FUZZ_LOADERS_H_
#define RML_FUZZ_LOADERS_H_

// Loads untrusted bytes with each of rml's loaders and uses whatever loads:
// every weight is read, text is tokenized, models and graphs run a step. Each
// function returns whether the bytes were accepted. Anything but a return,
// such as an abort, an exception or a sanitizer report, is a bug.

#include <string>
#include <string_view>

namespace rml::fuzz {

// A model with its tokenizer and config, as rml-chat loads it.
bool LoadGguf(std::string_view bytes);

bool LoadSafetensors(std::string_view bytes);

// A Hugging Face directory's config.json and model.safetensors.
bool LoadHfModel(std::string_view config, std::string_view weights);

// tokenizer.json.
bool LoadTokenizer(std::string_view bytes);

// An rml-graph. `weights_path` is its safetensors file, or empty for none.
bool LoadGraph(std::string_view json, const std::string& weights_path);

}  // namespace rml::fuzz

#endif  // RML_FUZZ_LOADERS_H_
