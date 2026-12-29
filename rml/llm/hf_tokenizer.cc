#include "rml/llm/hf_tokenizer.h"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "rml/core/status.h"
#include "rml/io/json_depth.h"
#include "rml/io/mapped_file.h"
#include "rml/llm/pretokenizer.h"
#include "rml/llm/tokenizer.h"

namespace rml::llm {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kSpaceMarker = "\xE2\x96\x81";  // "▁"

// Ids index a table of strings, so one huge id would allocate gigabytes. The
// largest vocabularies in use have about 260,000 tokens.
constexpr std::int64_t kMaxTokenId = (1 << 22) - 1;

bool IsTokenId(const Json& id) {
  return id.is_number_integer() && id.get<std::int64_t>() >= 0 &&
         id.get<std::int64_t>() <= kMaxTokenId;
}

Status Malformed(std::string_view what) {
  return InvalidArgumentError("tokenizer.json: " + std::string(what));
}

Status Unsupported(std::string_view what) {
  return UnsupportedError("tokenizer.json: unsupported " + std::string(what));
}

std::string StringOr(const Json& object, const char* key, std::string fallback = "") {
  const auto it = object.find(key);
  return it != object.end() && it->is_string() ? it->get<std::string>() : fallback;
}

bool BoolOr(const Json& object, const char* key, bool fallback) {
  const auto it = object.find(key);
  return it != object.end() && it->is_boolean() ? it->get<bool>() : fallback;
}

// A component, or the members of a "Sequence" of them.
std::vector<const Json*> Flatten(const Json& component, const char* members) {
  if (component.is_null()) {
    return {};
  }
  if (StringOr(component, "type") == "Sequence" && component.contains(members) &&
      component[members].is_array()) {
    std::vector<const Json*> out;
    for (const Json& member : component[members]) {
      out.push_back(&member);
    }
    return out;
  }
  return {&component};
}

// The literal string a Replace/Split pattern holds.
std::optional<std::string> PatternString(const Json& component, const char* kind) {
  const auto it = component.find("pattern");
  if (it == component.end() || !it->is_object() || !it->contains(kind) ||
      !(*it)[kind].is_string()) {
    return std::nullopt;
  }
  return (*it)[kind].get<std::string>();
}

struct Style {
  bool byte_level = false;
  bool sentencepiece = false;
  bool spaces_replaced = false;  // The normalizer turns every " " into "▁".
};

Status ParseNormalizer(const Json& normalizer, TokenizerSpec& spec, Style& style) {
  for (const Json* n : Flatten(normalizer, "normalizers")) {
    const std::string type = StringOr(*n, "type");
    if (type == "Prepend" && StringOr(*n, "prepend") == kSpaceMarker) {
      style.sentencepiece = true;
      spec.add_space_prefix = true;
    } else if (type == "Replace" && PatternString(*n, "String") == " " &&
               StringOr(*n, "content") == kSpaceMarker) {
      style.sentencepiece = true;
      style.spaces_replaced = true;
    } else if (type == "NFC") {
      continue;
    } else {
      return Unsupported("normalizer " + type);
    }
  }
  return OkStatus();
}

Status ParsePreTokenizer(const Json& pre_tokenizer, TokenizerSpec& spec, Style& style) {
  for (const Json* p : Flatten(pre_tokenizer, "pretokenizers")) {
    const std::string type = StringOr(*p, "type");
    if (type == "ByteLevel") {
      if (BoolOr(*p, "add_prefix_space", false)) {
        return Unsupported("ByteLevel add_prefix_space");
      }
      style.byte_level = true;
      if (BoolOr(*p, "use_regex", true)) {
        spec.pre_splits.push_back(PreSplit::kGpt2);
      }
    } else if (type == "Split" && style.spaces_replaced && PatternString(*p, "String") == " ") {
      // Gemma splits on spaces the normalizer has already replaced, so the
      // split never applies.
      continue;
    } else if (type == "Split") {
      const std::optional<std::string> regex = PatternString(*p, "Regex");
      const std::optional<PreSplit> split = regex ? PreSplitFromPattern(*regex) : std::nullopt;
      if (!split || StringOr(*p, "behavior") != "Isolated" || BoolOr(*p, "invert", false)) {
        return Unsupported("Split pre-tokenizer");
      }
      spec.pre_splits.push_back(*split);
    } else if (type == "Digits") {
      if (!BoolOr(*p, "individual_digits", false)) {
        return Unsupported("Digits pre-tokenizer without individual_digits");
      }
      spec.pre_splits.push_back(PreSplit::kDigits);
    } else if (type == "Metaspace") {
      if (StringOr(*p, "replacement", std::string(kSpaceMarker)) != kSpaceMarker ||
          BoolOr(*p, "split", false)) {
        return Unsupported("Metaspace pre-tokenizer");
      }
      style.sentencepiece = true;
      spec.add_space_prefix = StringOr(*p, "prepend_scheme", "always") != "never" &&
                              BoolOr(*p, "add_prefix_space", true);
    } else {
      return Unsupported("pre-tokenizer " + type);
    }
  }
  return OkStatus();
}

// A TemplateProcessing whose single-sequence template starts with a special
// token prepends it as BOS.
void ParsePostProcessor(const Json& post_processor, TokenizerSpec& spec) {
  for (const Json* p : Flatten(post_processor, "processors")) {
    if (StringOr(*p, "type") != "TemplateProcessing" || !p->contains("single") ||
        !(*p)["single"].is_array() || (*p)["single"].empty()) {
      continue;
    }
    const Json& first = (*p)["single"][0];
    if (!first.contains("SpecialToken")) {
      continue;
    }
    const std::string name = StringOr(first["SpecialToken"], "id");
    const auto specials = p->find("special_tokens");
    if (specials == p->end() || !specials->contains(name)) {
      continue;
    }
    const Json& token = (*specials)[name];
    const auto ids = token.find("ids");
    if (ids != token.end() && ids->is_array() && ids->size() == 1 && IsTokenId((*ids)[0])) {
      spec.bos_id = (*ids)[0].get<TokenId>();
      spec.add_bos = true;
    }
  }
}

Status ParseVocabulary(const Json& model, const Json& added, TokenizerSpec& spec) {
  const auto vocab = model.find("vocab");
  if (vocab == model.end() || !vocab->is_object()) {
    return Malformed("model has no vocab");
  }
  std::vector<std::pair<std::string, TokenId>> entries;
  TokenId max_id = -1;
  for (const auto& [text, id] : vocab->items()) {
    if (!IsTokenId(id)) {
      return Malformed("bad id for token \"" + text + "\"");
    }
    entries.emplace_back(text, id.get<TokenId>());
    max_id = std::max(max_id, entries.back().second);
  }
  struct Added {
    std::string text;
    TokenId id;
    bool special;
  };
  std::vector<Added> added_tokens;
  if (added.is_array()) {
    for (const Json& token : added) {
      if (!token.is_object() || !token.contains("id") || !IsTokenId(token["id"]) ||
          !token.contains("content") || !token["content"].is_string()) {
        return Malformed("bad added token");
      }
      added_tokens.push_back(Added{token["content"].get<std::string>(), token["id"].get<TokenId>(),
                                   BoolOr(token, "special", false)});
      max_id = std::max(max_id, added_tokens.back().id);
    }
  }
  const auto n = static_cast<std::size_t>(max_id + 1);
  spec.tokens.assign(n, "");
  spec.types.assign(n, TokenType::kUnused);
  for (auto& [text, id] : entries) {
    spec.tokens[static_cast<std::size_t>(id)] = std::move(text);
    spec.types[static_cast<std::size_t>(id)] = TokenType::kNormal;
  }
  for (Added& token : added_tokens) {
    spec.tokens[static_cast<std::size_t>(token.id)] = std::move(token.text);
    spec.types[static_cast<std::size_t>(token.id)] =
        token.special ? TokenType::kControl : TokenType::kUserDefined;
  }
  return OkStatus();
}

Status ParseMerges(const Json& model, TokenizerSpec& spec) {
  const auto merges = model.find("merges");
  if (merges == model.end() || !merges->is_array()) {
    return Malformed("model has no merges");
  }
  spec.merges.reserve(merges->size());
  for (const Json& merge : *merges) {
    if (merge.is_string()) {
      const std::string text = merge.get<std::string>();
      const std::size_t space = text.find(' ', 1);
      if (space == std::string::npos) {
        return Malformed("merge \"" + text + "\" has no space");
      }
      spec.merges.emplace_back(text.substr(0, space), text.substr(space + 1));
    } else if (merge.is_array() && merge.size() == 2 && merge[0].is_string() &&
               merge[1].is_string()) {
      spec.merges.emplace_back(merge[0].get<std::string>(), merge[1].get<std::string>());
    } else {
      return Malformed("bad merge");
    }
  }
  return OkStatus();
}

}  // namespace

Expected<TokenizerSpec> ParseHfTokenizer(std::string_view json) {
  if (!io::JsonDepthWithin(json)) {
    return Malformed("nested too deeply");
  }
  const Json root = Json::parse(json, nullptr, /*allow_exceptions=*/false);
  if (root.is_discarded() || !root.is_object()) {
    return Malformed("not a JSON object");
  }
  const auto model = root.find("model");
  if (model == root.end() || !model->is_object()) {
    return Malformed("no model");
  }
  if (StringOr(*model, "type", "BPE") != "BPE") {
    return Unsupported("model " + StringOr(*model, "type"));
  }
  if (!StringOr(*model, "continuing_subword_prefix").empty() ||
      !StringOr(*model, "end_of_word_suffix").empty()) {
    return Unsupported("BPE subword prefix or suffix");
  }

  TokenizerSpec spec;
  spec.add_space_prefix = false;
  const Json null;
  RML_RETURN_IF_ERROR(ParseVocabulary(*model, root.value("added_tokens", null), spec));
  RML_RETURN_IF_ERROR(ParseMerges(*model, spec));
  Style style;
  RML_RETURN_IF_ERROR(ParseNormalizer(root.value("normalizer", null), spec, style));
  RML_RETURN_IF_ERROR(ParsePreTokenizer(root.value("pre_tokenizer", null), spec, style));
  if (style.byte_level == style.sentencepiece) {
    return Unsupported(style.byte_level ? "mix of byte-level and SentencePiece spaces"
                                        : "BPE without byte-level or SentencePiece spaces");
  }
  spec.kind = style.byte_level ? TokenizerKind::kByteLevelBpe : TokenizerKind::kSentencePieceBpe;
  spec.ignore_merges = BoolOr(*model, "ignore_merges", false);
  spec.byte_fallback = BoolOr(*model, "byte_fallback", false);
  if (spec.kind == TokenizerKind::kSentencePieceBpe && spec.byte_fallback) {
    for (std::size_t i = 0; i < spec.tokens.size(); ++i) {
      const std::string& t = spec.tokens[i];
      if (spec.types[i] == TokenType::kNormal && t.size() == 6 && t.starts_with("<0x") &&
          t.back() == '>') {
        spec.types[i] = TokenType::kByte;
      }
    }
  }

  const std::string unk = StringOr(*model, "unk_token");
  if (!unk.empty()) {
    for (std::size_t i = 0; i < spec.tokens.size(); ++i) {
      if (spec.tokens[i] == unk) {
        spec.unk_id = static_cast<TokenId>(i);
        break;
      }
    }
    if (!spec.unk_id) {
      return Malformed("unk_token \"" + unk + "\" is not in the vocabulary");
    }
  }
  ParsePostProcessor(root.value("post_processor", null), spec);
  return spec;
}

Expected<Tokenizer> LoadHfTokenizer(const std::string& path) {
  RML_ASSIGN_OR_RETURN(std::shared_ptr<const io::MappedFile> file, io::MappedFile::Open(path));
  const std::string_view json(reinterpret_cast<const char*>(file->data()), file->size());
  Expected<TokenizerSpec> spec = ParseHfTokenizer(json);
  if (!spec.has_value()) {
    return Status(spec.status().code(), path + ": " + spec.status().message());
  }
  return Tokenizer::Create(*std::move(spec));
}

}  // namespace rml::llm
