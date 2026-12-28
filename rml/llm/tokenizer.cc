#include "rml/llm/tokenizer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <optional>
#include <queue>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rml/core/check.h"
#include "rml/core/status.h"
#include "rml/core/thread_pool.h"
#include "rml/llm/pretokenizer.h"
#include "rml/llm/unicode.h"

namespace rml::llm {
namespace {

constexpr std::string_view kSpaceMarker = "\xE2\x96\x81";  // U+2581 "▁"

bool PrintsAsItself(int byte) {
  return (byte >= '!' && byte <= '~') || (byte >= 0xA1 && byte <= 0xAC) ||
         (byte >= 0xAE && byte <= 0xFF);
}

struct ByteAlphabet {
  std::array<char32_t, 256> to_unicode{};
  // Indexed by code point; the alphabet stays below U+0144.
  std::array<std::int16_t, 0x144> to_byte{};
};

const ByteAlphabet& Alphabet() {
  static const ByteAlphabet alphabet = [] {
    ByteAlphabet a;
    a.to_byte.fill(-1);
    char32_t next = 256;
    for (int b = 0; b < 256; ++b) {
      const char32_t cp = PrintsAsItself(b) ? static_cast<char32_t>(b) : next++;
      a.to_unicode[static_cast<std::size_t>(b)] = cp;
      a.to_byte[cp] = static_cast<std::int16_t>(b);
    }
    return a;
  }();
  return alphabet;
}

// "<0x41>" -> 0x41.
std::optional<std::uint8_t> ParseByteToken(std::string_view text) {
  if (text.size() != 6 || !text.starts_with("<0x") || text.back() != '>') {
    return std::nullopt;
  }
  int value = 0;
  for (char c : text.substr(3, 2)) {
    value *= 16;
    if (c >= '0' && c <= '9') {
      value += c - '0';
    } else if (c >= 'A' && c <= 'F') {
      value += c - 'A' + 10;
    } else if (c >= 'a' && c <= 'f') {
      value += c - 'a' + 10;
    } else {
      return std::nullopt;
    }
  }
  return static_cast<std::uint8_t>(value);
}

std::string ReplaceAll(std::string_view text, std::string_view from, std::string_view to) {
  std::string out;
  for (std::size_t i = 0; i < text.size();) {
    if (text.substr(i).starts_with(from)) {
      out += to;
      i += from.size();
    } else {
      out += text[i++];
    }
  }
  return out;
}

std::uint64_t PairKey(TokenId a, TokenId b) {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) |
         static_cast<std::uint32_t>(b);
}

// Slots for `n` keys, at most half of them taken.
std::size_t TableSize(std::size_t n) { return std::bit_ceil(2 * n + 1); }

std::uint32_t HashText(std::string_view text) {
  const std::uint64_t hash = std::hash<std::string_view>{}(text);
  return static_cast<std::uint32_t>(hash ^ (hash >> 32));
}

std::size_t HashPair(std::uint64_t pair) {
  pair *= 0x9E3779B97F4A7C15;  // 2^64 / golden ratio
  return static_cast<std::size_t>(pair ^ (pair >> 32));
}

// The bytes that a byte-level token's printable characters stand for.
// Characters outside the alphabet stand for themselves.
void AppendSpelledBytes(std::string_view text, std::string& bytes) {
  bool simple = true;
  for (const char c : text) simple &= c > ' ' && c <= '~';
  if (simple) {
    bytes += text;
    return;
  }
  for (const CodePoint& cp : DecodeUtf8(text)) {
    if (const std::optional<std::uint8_t> byte = UnicodeToByte(cp.value)) {
      bytes += static_cast<char>(*byte);
    } else {
      bytes += text.substr(cp.offset, cp.length);
    }
  }
}

}  // namespace

char32_t ByteToUnicode(std::uint8_t byte) { return Alphabet().to_unicode[byte]; }

std::optional<std::uint8_t> UnicodeToByte(char32_t cp) {
  if (cp >= Alphabet().to_byte.size() || Alphabet().to_byte[cp] < 0) {
    return std::nullopt;
  }
  return static_cast<std::uint8_t>(Alphabet().to_byte[cp]);
}

Expected<Tokenizer> Tokenizer::Create(TokenizerSpec spec) {
  const std::size_t n = spec.tokens.size();
  if (n == 0) {
    return InvalidArgumentError("tokenizer has an empty vocabulary");
  }
  if (spec.types.empty()) {
    spec.types.assign(n, TokenType::kNormal);
  }
  if (spec.types.size() != n) {
    return InvalidArgumentError("tokenizer has " + std::to_string(spec.types.size()) +
                                " token types for " + std::to_string(n) + " tokens");
  }
  const bool by_score = spec.kind == TokenizerKind::kSentencePieceBpe && spec.merges.empty();
  if (by_score && spec.scores.size() != n) {
    return InvalidArgumentError("SentencePiece tokenizer without merges needs a score per token");
  }
  auto valid_id = [n](std::optional<TokenId> id) {
    return !id || (*id >= 0 && static_cast<std::size_t>(*id) < n);
  };
  if (!valid_id(spec.unk_id) || !valid_id(spec.bos_id)) {
    return InvalidArgumentError("tokenizer special token id out of range");
  }
  for (TokenId id : spec.eos_ids) {
    if (!valid_id(id)) {
      return InvalidArgumentError("tokenizer end-of-sequence id out of range");
    }
  }
  if (spec.add_bos && !spec.bos_id) {
    return InvalidArgumentError("tokenizer adds a BOS token but has none");
  }

  Tokenizer t(std::move(spec));
  const TokenizerSpec& s = t.spec_;
  t.token_slots_.resize(TableSize(n));
  for (std::size_t i = 0; i < n; ++i) t.InsertToken(static_cast<TokenId>(i));

  if (!s.merges.empty()) t.merge_slots_.resize(TableSize(s.merges.size()));
  // Most of the time goes to looking up both parts and the whole of each rule.
  struct Rule {
    TokenId left = -1;
    TokenId right = -1;
    TokenId merged = -1;
  };
  constexpr std::int64_t kGrain = 4096;
  std::vector<Rule> rules(s.merges.size());
  ParallelFor(0, static_cast<std::int64_t>(rules.size()), kGrain,
              [&](std::int64_t begin, std::int64_t end) {
                std::string joined;
                for (auto i = static_cast<std::size_t>(begin); i < static_cast<std::size_t>(end);
                     ++i) {
                  const auto& [left, right] = s.merges[i];
                  joined.assign(left).append(right);
                  rules[i] = {t.FindToken(left).value_or(-1), t.FindToken(right).value_or(-1),
                              t.FindToken(joined).value_or(-1)};
                }
              });
  for (std::size_t i = 0; i < rules.size(); ++i) {
    const Rule& rule = rules[i];
    if (rule.left < 0 || rule.right < 0 || rule.merged < 0) {
      return InvalidArgumentError("tokenizer merge \"" + s.merges[i].first + " " +
                                  s.merges[i].second + "\" uses a token outside the vocabulary");
    }
    t.InsertMerge(rule.left, rule.right, Merge{static_cast<float>(i), rule.merged});
  }

  // A byte-level vocabulary may leave out byte symbols its training data never
  // used (SmolLM2 has no control bytes); like Hugging Face, those bytes encode
  // to the unknown token if there is one and are dropped otherwise.
  t.byte_tokens_.assign(256, -1);

  t.token_bytes_.resize(n);
  if (s.kind == TokenizerKind::kByteLevelBpe) {
    ParallelFor(0, static_cast<std::int64_t>(n), kGrain, [&](std::int64_t begin, std::int64_t end) {
      for (auto i = static_cast<std::size_t>(begin); i < static_cast<std::size_t>(end); ++i) {
        if (s.types[i] != TokenType::kControl && s.types[i] != TokenType::kUserDefined) {
          AppendSpelledBytes(s.tokens[i], t.token_bytes_[i]);
        }
      }
    });
  }
  for (std::size_t i = 0; i < n; ++i) {
    const std::string& text = s.tokens[i];
    const TokenType type = s.types[i];
    std::string& bytes = t.token_bytes_[i];
    if (type == TokenType::kControl || type == TokenType::kUserDefined) {
      bytes = text;
      if (!text.empty()) {
        t.specials_.push_back(static_cast<TokenId>(i));
      }
    } else if (s.kind == TokenizerKind::kSentencePieceBpe) {
      const std::optional<std::uint8_t> byte = ParseByteToken(text);
      if (byte && (type == TokenType::kByte || type == TokenType::kNormal)) {
        bytes = std::string(1, static_cast<char>(*byte));
        if (t.byte_tokens_[*byte] < 0) {
          t.byte_tokens_[*byte] = static_cast<TokenId>(i);
        }
      } else {
        bytes = ReplaceAll(text, kSpaceMarker, " ");
      }
    }
  }
  std::stable_sort(t.specials_.begin(), t.specials_.end(), [&s](TokenId a, TokenId b) {
    return s.tokens[static_cast<std::size_t>(a)].size() >
           s.tokens[static_cast<std::size_t>(b)].size();
  });
  return t;
}

std::optional<TokenId> Tokenizer::FindToken(std::string_view text) const {
  const std::uint32_t hash = HashText(text);
  const std::size_t mask = token_slots_.size() - 1;
  for (std::size_t i = hash & mask; token_slots_[i].id >= 0; i = (i + 1) & mask) {
    const TokenSlot& slot = token_slots_[i];
    if (slot.hash == hash && spec_.tokens[static_cast<std::size_t>(slot.id)] == text) {
      return slot.id;
    }
  }
  return std::nullopt;
}

void Tokenizer::InsertToken(TokenId id) {
  const std::string& text = spec_.tokens[static_cast<std::size_t>(id)];
  const std::uint32_t hash = HashText(text);
  const std::size_t mask = token_slots_.size() - 1;
  std::size_t i = hash & mask;
  for (; token_slots_[i].id >= 0; i = (i + 1) & mask) {
    const TokenSlot& slot = token_slots_[i];
    if (slot.hash == hash && spec_.tokens[static_cast<std::size_t>(slot.id)] == text) return;
  }
  token_slots_[i] = {hash, id};
}

void Tokenizer::InsertMerge(TokenId left, TokenId right, Merge merge) {
  const std::uint64_t pair = PairKey(left, right);
  const std::size_t mask = merge_slots_.size() - 1;
  std::size_t i = HashPair(pair) & mask;
  for (; merge_slots_[i].pair != kNoPair; i = (i + 1) & mask) {
    if (merge_slots_[i].pair == pair) return;
  }
  merge_slots_[i] = {pair, merge};
}

const std::string& Tokenizer::TokenBytes(TokenId id) const {
  RML_CHECK(id >= 0 && id < vocab_size(), "token id out of range");
  return token_bytes_[static_cast<std::size_t>(id)];
}

const std::string& Tokenizer::TokenText(TokenId id) const {
  RML_CHECK(id >= 0 && id < vocab_size(), "token id out of range");
  return spec_.tokens[static_cast<std::size_t>(id)];
}

TokenType Tokenizer::TypeOf(TokenId id) const {
  RML_CHECK(id >= 0 && id < vocab_size(), "token id out of range");
  return spec_.types[static_cast<std::size_t>(id)];
}

bool Tokenizer::IsEos(TokenId id) const {
  return std::find(spec_.eos_ids.begin(), spec_.eos_ids.end(), id) != spec_.eos_ids.end();
}

std::vector<TokenId> Tokenizer::Encode(std::string_view text) const {
  EncodeOptions options;
  options.add_bos = spec_.add_bos;
  return Encode(text, options);
}

std::vector<TokenId> Tokenizer::Encode(std::string_view text, const EncodeOptions& options) const {
  std::vector<TokenId> out;
  if (options.add_bos) {
    RML_CHECK(spec_.bos_id.has_value(), "tokenizer has no BOS token");
    out.push_back(*spec_.bos_id);
  }
  std::size_t segment = 0;
  for (std::size_t pos = 0; pos < text.size();) {
    std::optional<TokenId> match;
    for (TokenId id : specials_) {
      if (!options.parse_special && TypeOf(id) == TokenType::kControl) {
        continue;
      }
      if (text.substr(pos).starts_with(TokenText(id))) {
        match = id;
        break;
      }
    }
    if (!match) {
      ++pos;
      continue;
    }
    EncodeSegment(text.substr(segment, pos - segment), out);
    out.push_back(*match);
    pos += TokenText(*match).size();
    segment = pos;
  }
  EncodeSegment(text.substr(segment), out);
  return out;
}

void Tokenizer::EncodeSegment(std::string_view text, std::vector<TokenId>& out) const {
  if (text.empty()) {
    return;
  }
  std::string spelled;
  std::vector<std::uint32_t> units;
  if (spec_.kind == TokenizerKind::kSentencePieceBpe) {
    if (spec_.add_space_prefix) {
      spelled = kSpaceMarker;
    }
    spelled += ReplaceAll(text, " ", kSpaceMarker);
    for (const CodePoint& cp : DecodeUtf8(spelled)) {
      units.push_back(cp.length);
    }
    EncodeWord(spelled, units, out);
    return;
  }
  std::vector<std::string_view> words = PreSplitText(text, spec_.pre_splits);
  if (spec_.pre_splits.empty()) {
    words = {text};
  }
  for (std::string_view word : words) {
    spelled.clear();
    units.clear();
    for (char c : word) {
      const std::size_t before = spelled.size();
      AppendUtf8(ByteToUnicode(static_cast<std::uint8_t>(c)), spelled);
      units.push_back(static_cast<std::uint32_t>(spelled.size() - before));
    }
    if (spec_.ignore_merges) {
      if (const std::optional<TokenId> id = FindToken(spelled)) {
        out.push_back(*id);
        continue;
      }
    }
    EncodeWord(spelled, units, out);
  }
}

std::optional<Tokenizer::Merge> Tokenizer::FindMerge(TokenId left_id, TokenId right_id,
                                                     std::string_view merged) const {
  if (!merge_slots_.empty()) {
    if (left_id < 0 || right_id < 0) {
      return std::nullopt;
    }
    const std::uint64_t pair = PairKey(left_id, right_id);
    const std::size_t mask = merge_slots_.size() - 1;
    for (std::size_t i = HashPair(pair) & mask; merge_slots_[i].pair != kNoPair;
         i = (i + 1) & mask) {
      if (merge_slots_[i].pair == pair) return merge_slots_[i].merge;
    }
    return std::nullopt;
  }
  if (spec_.kind != TokenizerKind::kSentencePieceBpe) {
    return std::nullopt;
  }
  const std::optional<TokenId> id = FindToken(merged);
  if (!id) {
    return std::nullopt;
  }
  const TokenType type = TypeOf(*id);
  if (type != TokenType::kNormal && type != TokenType::kUserDefined) {
    return std::nullopt;
  }
  return Merge{-spec_.scores[static_cast<std::size_t>(*id)], *id};
}

void Tokenizer::EncodeWord(std::string_view spelled, std::span<const std::uint32_t> units,
                           std::vector<TokenId>& out) const {
  // Symbols form a linked list over byte ranges of `spelled`; merging a pair
  // grows the left symbol and empties the right one.
  struct Symbol {
    std::uint32_t begin;
    std::uint32_t length;
    std::int32_t prev;
    std::int32_t next;
    TokenId id;
  };
  std::vector<Symbol> symbols;
  symbols.reserve(units.size());
  std::uint32_t begin = 0;
  for (std::uint32_t length : units) {
    const auto index = static_cast<std::int32_t>(symbols.size());
    const std::optional<TokenId> id = FindToken(spelled.substr(begin, length));
    symbols.push_back(Symbol{begin, length, index - 1,
                             index + 1 < static_cast<std::int32_t>(units.size()) ? index + 1 : -1,
                             id.value_or(-1)});
    begin += length;
  }

  // A candidate merge of symbols `left` and its successor, valid only while
  // both still have the lengths recorded here.
  struct Candidate {
    float priority;
    std::int32_t left;
    std::int32_t right;
    std::uint32_t left_length;
    std::uint32_t right_length;
    TokenId merged;
    bool operator>(const Candidate& o) const {
      return priority != o.priority ? priority > o.priority : left > o.left;
    }
  };
  std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
  auto consider = [&](std::int32_t left, std::int32_t right) {
    if (left < 0 || right < 0) {
      return;
    }
    const Symbol& l = symbols[static_cast<std::size_t>(left)];
    const Symbol& r = symbols[static_cast<std::size_t>(right)];
    const std::optional<Merge> merge =
        FindMerge(l.id, r.id, spelled.substr(l.begin, l.length + r.length));
    if (merge) {
      queue.push(Candidate{merge->priority, left, right, l.length, r.length, merge->merged});
    }
  };
  for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
    consider(static_cast<std::int32_t>(i), static_cast<std::int32_t>(i + 1));
  }

  while (!queue.empty()) {
    const Candidate c = queue.top();
    queue.pop();
    Symbol& l = symbols[static_cast<std::size_t>(c.left)];
    Symbol& r = symbols[static_cast<std::size_t>(c.right)];
    if (l.next != c.right || l.length != c.left_length || r.length != c.right_length) {
      continue;
    }
    l.length += r.length;
    l.id = c.merged;
    l.next = r.next;
    r.length = 0;
    if (l.next >= 0) {
      symbols[static_cast<std::size_t>(l.next)].prev = c.left;
    }
    consider(l.prev, c.left);
    consider(c.left, l.next);
  }

  for (std::int32_t i = symbols.empty() ? -1 : 0; i >= 0;
       i = symbols[static_cast<std::size_t>(i)].next) {
    const Symbol& s = symbols[static_cast<std::size_t>(i)];
    if (s.id >= 0) {
      out.push_back(s.id);
    } else {
      AppendPiece(spelled.substr(s.begin, s.length), out);
    }
  }
}

void Tokenizer::AppendPiece(std::string_view piece, std::vector<TokenId>& out) const {
  if (spec_.kind == TokenizerKind::kSentencePieceBpe && spec_.byte_fallback) {
    for (char c : piece) {
      const TokenId id = byte_tokens_[static_cast<std::uint8_t>(c)];
      if (id >= 0) {
        out.push_back(id);
      } else if (spec_.unk_id) {
        out.push_back(*spec_.unk_id);
      }
    }
  } else if (spec_.unk_id) {
    out.push_back(*spec_.unk_id);
  }
}

std::string Tokenizer::Decode(std::span<const TokenId> ids, bool skip_special) const {
  std::string out;
  // SentencePiece's own prefix space, on the first text token, is not part of
  // the text.
  bool strip_space = spec_.kind == TokenizerKind::kSentencePieceBpe && spec_.add_space_prefix;
  for (TokenId id : ids) {
    const TokenType type = TypeOf(id);
    if (skip_special && type == TokenType::kControl) {
      continue;
    }
    std::string_view bytes = TokenBytes(id);
    if (strip_space && type != TokenType::kControl) {
      if (bytes.starts_with(' ')) {
        bytes.remove_prefix(1);
      }
      strip_space = false;
    }
    out += bytes;
  }
  return out;
}

}  // namespace rml::llm
