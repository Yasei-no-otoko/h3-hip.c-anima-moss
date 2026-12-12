#include "native_pipeline.h"
#include <simdjson.h>
#include <sentencepiece_model.pb.h>
#include <sentencepiece_processor.h>
#ifdef _WIN32
#include <icu.h>
#else
#include <unicode/ubrk.h>
#include <unicode/unorm2.h>
#include <unicode/uregex.h>
#include <unicode/ustring.h>
#include <unicode/utf8.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace native {
namespace {
using path = std::filesystem::path;

void check(UErrorCode status) {
    if (U_FAILURE(status)) throw std::runtime_error(u_errorName(status));
}

std::string nfc(std::string_view input) {
    UErrorCode status = U_ZERO_ERROR;
    std::vector<UChar> src(input.size() + 1);
    int32_t n;
    u_strFromUTF8(src.data(), int32_t(src.size()), &n, input.data(), int32_t(input.size()), &status);
    check(status);
    const auto* normalizer = unorm2_getNFCInstance(&status);
    std::vector<UChar> dst(n + 8);
    int32_t m = unorm2_normalize(normalizer, src.data(), n, dst.data(), int32_t(dst.size()), &status);
    if (status == U_BUFFER_OVERFLOW_ERROR) {
        status = U_ZERO_ERROR;
        dst.resize(m);
        unorm2_normalize(normalizer, src.data(), n, dst.data(), m, &status);
    }
    check(status);
    std::string out(m * size_t(3), '\0');
    u_strToUTF8(out.data(), int32_t(out.size()), &n, dst.data(), m, &status);
    check(status);
    out.resize(n);
    return out;
}

using AddedTokens = std::unordered_map<std::string, int>;

template<class Encode>
void encode_special(std::string_view text, const AddedTokens& added, std::vector<int>& ids, Encode plain) {
    size_t max_length = 0;
    for (const auto& entry : added) max_length = std::max(max_length, entry.first.size());
    size_t start = 0;
    for (size_t i = text.find('<'); i != text.npos; i = text.find('<', i + 1)) {
        const auto candidate = text.substr(i, max_length);
        const auto end = candidate.find('>');
        if (end == text.npos) continue;
        const auto it = added.find(std::string(candidate.substr(0, end + 1)));
        if (it == added.end()) continue;
        if (i > start) plain(text.substr(start, i - start));
        ids.push_back(it->second);
        i += end;
        start = i + 1;
    }
    if (start < text.size()) plain(text.substr(start));
}

static uint64_t fnv1a(std::string_view s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

static path tok_cache_file(const char* prefix, const path& dir) {
#ifdef _WIN32
    const char* tmp = std::getenv("TEMP");
    if (!tmp || !*tmp) tmp = std::getenv("LOCALAPPDATA");
    if (!tmp || !*tmp) return {};
#else
    const char* tmp = "/tmp";
#endif
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s_%016llx.bin", prefix, (unsigned long long)fnv1a(dir.u8string()));
    return path(tmp) / buf;
}

static uint64_t file_sig(const path& p) {
    std::error_code ec;
    auto sz = std::filesystem::file_size(p, ec);
    auto mt = std::filesystem::last_write_time(p, ec).time_since_epoch().count();
    return ec ? 0 : (uint64_t(sz) ^ (uint64_t(mt) * 0x9e3779b97f4a7c15ULL));
}

struct MergeEntry {
    uint64_t key;
    int rank;
    int merged;
};

struct Qwen {
    std::array<int, 256> bytes;
    AddedTokens added;
    // Sorted by key: (BPE rank, merged vocabulary ID), keyed by the two input IDs.
    std::vector<MergeEntry> merges;
    std::unique_ptr<URegularExpression, decltype(&uregex_close)> regex{nullptr, uregex_close};

    static uint64_t key(int a, int b) { return uint64_t(a) << 32 | uint32_t(b); }

    const MergeEntry* find_merge(uint64_t k) const {
        auto it = std::lower_bound(merges.begin(), merges.end(), k,
                                   [](const MergeEntry& e, uint64_t v) { return e.key < v; });
        return (it != merges.end() && it->key == k) ? &(*it) : nullptr;
    }

    explicit Qwen(const path& dir) {
        const uint64_t sig = file_sig(dir / "tokenizer_config.json") ^
                             (file_sig(dir / "vocab.json") * 0xbf58476d1ce4e5b9ULL) ^
                             (file_sig(dir / "merges.txt") * 0x94d049bb133111ebULL);
        const path cpath = tok_cache_file("anima_moss_qwen_v1", dir);
        bool loaded = false;
        if (sig && !cpath.empty()) {
            std::ifstream in(cpath, std::ios::binary);
            uint32_t magic = 0, ver = 0, n_added = 0, n_merges = 0;
            uint64_t csig = 0;
            if (in.read((char*)&magic, 4) && in.read((char*)&ver, 4) && in.read((char*)&csig, 8) &&
                magic == 0x5157544Bu && ver == 1u && csig == sig &&
                in.read((char*)bytes.data(), sizeof(bytes)) &&
                in.read((char*)&n_added, 4) && in.read((char*)&n_merges, 4)) {
                added.reserve(n_added);
                bool ok = true;
                for (uint32_t i = 0; i < n_added; ++i) {
                    uint32_t slen = 0; int id = 0;
                    if (!in.read((char*)&slen, 4) || !in.read((char*)&id, 4) || slen > 4096) { ok = false; break; }
                    std::string s(slen, '\0');
                    if (!in.read(s.data(), slen)) { ok = false; break; }
                    added.emplace(std::move(s), id);
                }
                if (ok && n_merges < 10000000u) {
                    merges.resize(n_merges);
                    if (n_merges == 0 || in.read((char*)merges.data(), n_merges * sizeof(MergeEntry)))
                        loaded = true;
                }
            }
        }
        if (!loaded) {
            added.clear();
            merges.clear();
            simdjson::dom::parser parser;
            auto config = parser.load((dir / "tokenizer_config.json").u8string()).value();
            for (auto entry : config["added_tokens_decoder"].get_object())
                added.emplace(entry.value["content"].get_string().value(), std::stoi(std::string(entry.key)));

            auto file = parser.load((dir / "vocab.json").u8string()).value();
            std::unordered_map<std::string_view, int> vocab;
            vocab.reserve(262144);
            for (auto item : file.get_object()) vocab.emplace(item.key, int(item.value.get_int64().value()));
            int extra = 256;
            for (int i = 0; i < 256; ++i) {
                const int cp = ((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174) ? i : extra++;
                char utf8[4];
                int n = 0;
                U8_APPEND_UNSAFE(utf8, n, cp);
                bytes[i] = vocab.at({utf8, size_t(n)});
            }
            std::ifstream in(dir / "merges.txt", std::ios::binary | std::ios::ate);
            if (!in) throw std::runtime_error("Cannot load BPE merges: " + dir.u8string());
            std::string raw(size_t(in.tellg()), '\0');
            in.seekg(0);
            if (!raw.empty() && !in.read(raw.data(), std::streamsize(raw.size())))
                throw std::runtime_error("Cannot read BPE merges: " + dir.u8string());
            merges.reserve(262144);
            int rank = 0;
            std::string joined;
            joined.reserve(64);
            size_t pos = 0, total = raw.size();
            while (pos < total) {
                size_t nl = raw.find('\n', pos);
                size_t end = nl == raw.npos ? total : nl;
                size_t len = end - pos;
                if (len > 0 && raw[pos + len - 1] == '\r') --len;
                std::string_view line(raw.data() + pos, len);
                pos = nl == raw.npos ? total : nl + 1;
                if (line.empty() || line.compare(0, 9, "#version:") == 0) continue;
                const auto sep = line.find(' ');
                if (sep == line.npos) throw std::runtime_error("Invalid BPE merge: " + std::string(line));
                std::string_view a = line.substr(0, sep), b = line.substr(sep + 1);
                uint64_t k = key(vocab.at(a), vocab.at(b));
                joined.assign(a.data(), a.size());
                joined.append(b.data(), b.size());
                merges.push_back({k, rank++, vocab.at(joined)});
            }
            std::sort(merges.begin(), merges.end(), [](const MergeEntry& x, const MergeEntry& y) {
                return x.key != y.key ? x.key < y.key : x.rank < y.rank;
            });
            merges.erase(std::unique(merges.begin(), merges.end(),
                                     [](const MergeEntry& x, const MergeEntry& y) { return x.key == y.key; }),
                         merges.end());
            if (sig && !cpath.empty()) {
                std::ofstream out(cpath, std::ios::binary | std::ios::trunc);
                if (out) {
                    uint32_t magic = 0x5157544Bu, ver = 1u;
                    uint32_t n_added = uint32_t(added.size()), n_merges = uint32_t(merges.size());
                    out.write((const char*)&magic, 4);
                    out.write((const char*)&ver, 4);
                    out.write((const char*)&sig, 8);
                    out.write((const char*)bytes.data(), sizeof(bytes));
                    out.write((const char*)&n_added, 4);
                    out.write((const char*)&n_merges, 4);
                    for (const auto& kv : added) {
                        uint32_t slen = uint32_t(kv.first.size());
                        out.write((const char*)&slen, 4);
                        out.write((const char*)&kv.second, 4);
                        out.write(kv.first.data(), slen);
                    }
                    if (n_merges) out.write((const char*)merges.data(), n_merges * sizeof(MergeEntry));
                }
            }
        }
        // Stock instantiates Qwen2Tokenizer for both vocabularies, using its own regex.
        constexpr auto pattern = R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
        UErrorCode status = U_ZERO_ERROR;
        regex.reset(uregex_openC(pattern, 0, nullptr, &status));
        check(status);
    }

    void bpe(std::string_view word, std::vector<int>& ids) const {
        struct Symbol { int id, prev, next; };
        std::vector<Symbol> symbols(word.size());
        using Pair = std::tuple<int, int, int, int>; // rank, position, right position, result
        std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> candidates;
        auto offer = [&](int i) {
            if (i < 0 || symbols[i].next < 0) return;
            const int j = symbols[i].next;
            if (const auto* m = find_merge(key(symbols[i].id, symbols[j].id)))
                candidates.emplace(m->rank, i, j, m->merged);
        };
        const int n = int(word.size());
        for (int i = n - 1; i >= 0; --i) {
            symbols[i] = {bytes[static_cast<unsigned char>(word[i])], i - 1, i + 1 < n ? i + 1 : -1};
            offer(i);
        }
        while (!candidates.empty()) {
            auto [rank, i, j, merged] = candidates.top();
            candidates.pop();
            if (symbols[i].next != j) continue;
            const auto* m = find_merge(key(symbols[i].id, symbols[j].id));
            if (!m || m->rank != rank) continue;
            symbols[i].id = merged;
            symbols[i].next = symbols[j].next;
            symbols[j].next = -1;
            if (symbols[i].next >= 0) symbols[symbols[i].next].prev = i;
            offer(symbols[i].prev);
            offer(i);
        }
        for (int i = 0; i >= 0; i = symbols[i].next) ids.push_back(symbols[i].id);
    }

    void encode(std::string_view text, std::vector<int>& ids) const {
        encode_special(text, added, ids, [&](std::string_view plain) {
            const auto normalized = nfc(plain);
            UErrorCode status = U_ZERO_ERROR;
            std::unique_ptr<UText, decltype(&utext_close)> input(
                utext_openUTF8(nullptr, normalized.data(), normalized.size(), &status), utext_close);
            uregex_setUText(regex.get(), input.get(), &status);
            while (uregex_findNext(regex.get(), &status)) {
                int begin = uregex_start(regex.get(), 0, &status), end = uregex_end(regex.get(), 0, &status);
                bpe(std::string_view(normalized).substr(begin, end - begin), ids);
            }
            check(status);
        });
    }
};

std::string unbase64(std::string_view encoded) {
    constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    uint32_t buffer = 0;
    int bits = 0;
    for (auto c : encoded) {
        if (c == '=') break;
        auto value = alphabet.find(c);
        if (value == alphabet.npos) throw std::runtime_error("Invalid T5 charsmap encoding");
        buffer = (buffer << 6) | uint32_t(value);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(char(buffer >> bits));
        }
    }
    return out;
}

// The JSON's SentencePiece charsmap contains a little-endian Darts double
// array followed by NUL-terminated UTF-8 replacements. HF applies the first
// matching prefix to short graphemes, rather than SentencePiece's longest
// matching prefix of the entire remaining sentence.
struct CharsMap {
    std::vector<uint32_t> units;
    std::string replacements;
    CharsMap() = default;
    explicit CharsMap(std::string_view encoded) {
        std::string blob = unbase64(encoded);
        auto read32 = [&](size_t i) {
            uint32_t v = 0;
            for (int j = 0; j < 4; ++j) v |= uint32_t(uint8_t(blob.at(i + j))) << (8 * j);
            return v;
        };
        const size_t size = read32(0);
        if (!size || size % 4 || size > blob.size() - 4) throw std::runtime_error("Invalid T5 charsmap size");
        for (size_t i = 4; i <= size; i += 4) units.push_back(read32(i));
        replacements = blob.substr(size + 4);
    }

    bool replace(std::string_view input, std::string& out) const {
        auto offset = [](uint32_t unit) { return (unit >> 10) << ((unit & 512) >> 6); };
        uint32_t node = offset(units[0]);
        for (unsigned char c : input) {
            if (!c) break;
            node ^= c;
            const uint32_t unit = units.at(node);
            if ((unit & 0x800000ffu) != c) break;
            node ^= offset(unit);
            if (unit & 256) {
                const size_t pos = units.at(node) & 0x7fffffffu;
                auto end = replacements.find('\0', pos);
                if (end == replacements.npos) throw std::runtime_error("Invalid T5 charsmap replacement");
                out.append(replacements, pos, end - pos);
                return true;
            }
        }
        return false;
    }

    std::string normalize(std::string_view text) const {
        UErrorCode status = U_ZERO_ERROR;
        std::unique_ptr<UText, decltype(&utext_close)> input(
            utext_openUTF8(nullptr, text.data(), text.size(), &status), utext_close);
        std::unique_ptr<UBreakIterator, decltype(&ubrk_close)> iter(
            ubrk_open(UBRK_CHARACTER, "root", nullptr, 0, &status), ubrk_close);
        ubrk_setUText(iter.get(), input.get(), &status);
        check(status);
        std::string out;
        for (int a = ubrk_first(iter.get()), b; (b = ubrk_next(iter.get())) != UBRK_DONE; a = b) {
            if (b - a < 6 && replace(text.substr(a, b - a), out)) continue;
            for (int i = a; i < b;) {
                int begin = i;
                U8_FWD_1(text.data(), i, b);
                auto cp = text.substr(begin, i - begin);
                if (!replace(cp, out)) out += cp;
            }
        }
        return out;
    }
};

void check(const sentencepiece::util::Status& status) {
    if (!status.ok()) throw std::runtime_error(status.ToString());
}

struct T5 {
    sentencepiece::SentencePieceProcessor sp;
    AddedTokens added;
    std::unique_ptr<CharsMap> charsmap;
    explicit T5(const path& dir) {
        const uint64_t sig = file_sig(dir / "tokenizer.json");
        const path cpath = tok_cache_file("anima_moss_t5_v1", dir);
        bool loaded = false;
        if (sig && !cpath.empty()) {
            std::ifstream in(cpath, std::ios::binary);
            uint32_t magic = 0, ver = 0, n_units = 0, repl_len = 0, n_added = 0, proto_len = 0;
            uint64_t csig = 0;
            if (in.read((char*)&magic, 4) && in.read((char*)&ver, 4) && in.read((char*)&csig, 8) &&
                magic == 0x5435544Bu && ver == 1u && csig == sig &&
                in.read((char*)&n_units, 4) && in.read((char*)&repl_len, 4) &&
                in.read((char*)&n_added, 4) && in.read((char*)&proto_len, 4) &&
                n_units < 10000000u && repl_len < 10000000u && proto_len < 100000000u) {
                auto cm = std::make_unique<CharsMap>();
                cm->units.resize(n_units);
                cm->replacements.resize(repl_len);
                bool ok = (!n_units || in.read((char*)cm->units.data(), n_units * sizeof(uint32_t))) &&
                          (!repl_len || in.read(cm->replacements.data(), repl_len));
                added.reserve(n_added);
                for (uint32_t i = 0; ok && i < n_added; ++i) {
                    uint32_t slen = 0; int id = 0;
                    if (!in.read((char*)&slen, 4) || !in.read((char*)&id, 4) || slen > 4096) { ok = false; break; }
                    std::string s(slen, '\0');
                    if (!in.read(s.data(), slen)) { ok = false; break; }
                    added.emplace(std::move(s), id);
                }
                std::string proto_bytes(proto_len, '\0');
                if (ok && (!proto_len || in.read(proto_bytes.data(), proto_len)) &&
                    sp.LoadFromSerializedProto(proto_bytes).ok()) {
                    charsmap = std::move(cm);
                    loaded = true;
                }
            }
        }
        if (!loaded) {
            added.clear();
            simdjson::dom::parser parser;
            auto file = parser.load((dir / "tokenizer.json").u8string()).value();
            auto proto = std::make_unique<sentencepiece::ModelProto>();
            auto chars = file["normalizer"]["normalizers"].at(0)["precompiled_charsmap"].get_string().value();
            charsmap = std::make_unique<CharsMap>(chars);
            auto norm = proto->mutable_normalizer_spec();
            norm->set_add_dummy_prefix(false);
            norm->set_escape_whitespaces(false);
            norm->set_remove_extra_whitespaces(false);
            const auto unknown = file["model"]["unk_id"].get_int64().value();
            for (auto item : file["model"]["vocab"].get_array()) {
                auto piece = proto->add_pieces();
                piece->set_piece(std::string(item.at(0).get_string().value()));
                piece->set_score(float(item.at(1).get_double().value()));
                if (proto->pieces_size() - 1 == unknown) piece->set_type(sentencepiece::ModelProto::SentencePiece::UNKNOWN);
            }
            for (auto entry : file["added_tokens"].get_array())
                added.emplace(entry["content"].get_string().value(), int(entry["id"].get_int64().value()));
            std::string proto_bytes;
            if (sig && !cpath.empty()) proto->SerializeToString(&proto_bytes);
            check(sp.Load(std::move(proto)));
            if (!proto_bytes.empty()) {
                std::ofstream out(cpath, std::ios::binary | std::ios::trunc);
                if (out) {
                    uint32_t magic = 0x5435544Bu, ver = 1u;
                    uint32_t n_units = uint32_t(charsmap->units.size());
                    uint32_t repl_len = uint32_t(charsmap->replacements.size());
                    uint32_t n_added = uint32_t(added.size());
                    uint32_t proto_len = uint32_t(proto_bytes.size());
                    out.write((const char*)&magic, 4);
                    out.write((const char*)&ver, 4);
                    out.write((const char*)&sig, 8);
                    out.write((const char*)&n_units, 4);
                    out.write((const char*)&repl_len, 4);
                    out.write((const char*)&n_added, 4);
                    out.write((const char*)&proto_len, 4);
                    if (n_units) out.write((const char*)charsmap->units.data(), n_units * sizeof(uint32_t));
                    if (repl_len) out.write(charsmap->replacements.data(), repl_len);
                    for (const auto& kv : added) {
                        uint32_t slen = uint32_t(kv.first.size());
                        out.write((const char*)&slen, 4);
                        out.write((const char*)&kv.second, 4);
                        out.write(kv.first.data(), slen);
                    }
                    out.write(proto_bytes.data(), proto_len);
                }
            }
        }
    }
    void encode(std::string_view text, std::vector<int>& ids) const {
        encode_special(text, added, ids, [&](std::string_view plain) {
            auto normalized = charsmap->normalize(plain);
            // T5TokenizerFast uses WhitespaceSplit followed by Metaspace.
            constexpr auto meta = "\xe2\x96\x81";
            std::string word;
            std::vector<int> pieces;
            auto emit = [&] {
                if (word.empty()) return;
                check(sp.Encode(word, &pieces));
                ids.insert(ids.end(), pieces.begin(), pieces.end());
                word.clear();
            };
            for (int i = 0, n = int(normalized.size()); i < n;) {
                int begin = i;
                UChar32 c;
                U8_NEXT(normalized.data(), i, n, c);
                if (u_isUWhiteSpace(c)) {
                    emit();
                } else {
                    if (c == 0x2581) emit();
                    else if (word.empty()) word += meta;
                    word.append(normalized, begin, i - begin);
                }
            }
            emit();
        });
    }
};

bool python_space(UChar32 c) { return u_isUWhiteSpace(c) || (c >= 0x1c && c <= 0x1f); }

std::string trim_user_turn(std::string_view text) {
    int start = 0, end = int(text.size());
    UChar32 c;
    for (int i = start; i < end; start = i) {
        U8_NEXT(text.data(), i, end, c);
        if (!python_space(c)) break;
    }
    for (int i = end; i > start; end = i) {
        U8_PREV(text.data(), start, i, c);
        if (!python_space(c)) break;
    }
    return std::string(text.substr(start, end - start));
}

std::string unescape_parens(std::string_view text) {
    std::string out;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\\' && i + 1 < text.size() && (text[i + 1] == '(' || text[i + 1] == ')')) ++i;
        if (text[i] == '\0' && i + 1 < text.size() && (text[i + 1] == '\1' || text[i + 1] == '\2')) {
            out += text[++i] == '\1' ? ')' : '(';
            continue;
        }
        out += text[i];
    }

    return out;
}

template<class Encode>
void plain_segments(std::string_view text, Encode encode) {
    size_t start = 0;
    for (size_t pos = text.find("embedding:"); pos != text.npos; pos = text.find("embedding:", pos + 10)) {
        if (!pos) continue;
        int i = int(pos);
        UChar32 c;
        U8_PREV(text.data(), 0, i, c);
        if (!python_space(c)) continue;
        encode(text.substr(start, pos - start));
        start = pos;
    }
    encode(text.substr(start));
}

// SDTokenizer encodes each parenthesized segment independently. Its scalar
// weights are not outputs of this ID-only interface.
void anima_segments(std::string_view text, std::vector<std::string>& parts) {
    size_t start = 0;
    int depth = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\\' && i + 1 < text.size() && (text[i + 1] == '(' || text[i + 1] == ')')) {
            ++i;
        } else if (text[i] == '(' && depth++ == 0) {
            if (start < i) parts.push_back(unescape_parens(text.substr(start, i - start)));
            start = i;
        } else if (text[i] == ')' && --depth == 0) {
            auto inner = text.substr(start + 1, i - start - 1);
            const auto colon = inner.rfind(':');
            if (colon != inner.npos && colon > 0) {
                std::string weight = trim_user_turn(inner.substr(colon + 1));
                char* end;
                std::strtod(weight.c_str(), &end);
                if (!weight.empty() && end == weight.data() + weight.size()) inner = inner.substr(0, colon);
            }
            anima_segments(inner, parts);
            start = i + 1;
        }
    }
    if (start < text.size()) parts.push_back(unescape_parens(text.substr(start)));
}
}  // namespace

void tokenize_pair(const std::string& kind, const std::string& assets,
                   const std::string& pos_prompt, const std::string& neg_prompt,
                   std::vector<int> (&qwen_ids)[2], std::vector<int> (&t5_ids)[2]) {
    const auto root = std::filesystem::u8path(assets);
    const std::string* prompts[2] = {&pos_prompt, &neg_prompt};
    for (int j = 0; j < 2; ++j) { qwen_ids[j].clear(); t5_ids[j].clear(); }
    if (kind == "moss") {
        Qwen qwen(root / "qwen35_tokenizer");
        for (int j = 0; j < 2; ++j) {
            std::string text = *prompts[j];
            if (text.compare(0, 12, "<|im_start|>") != 0) text = trim_user_turn(text);
            if (text.compare(0, 12, "<|im_start|>") != 0)
                text = "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n";
            plain_segments(unescape_parens(text), [&](std::string_view part) { qwen.encode(part, qwen_ids[j]); });
        }
        return;
    }
    if (kind != "anima") throw std::invalid_argument("Unknown tokenizer: " + kind);
    Qwen qwen(root / "qwen25_tokenizer");
    T5 t5(root / "t5_tokenizer");
    for (int j = 0; j < 2; ++j) {
        std::vector<std::string> parts;
        anima_segments(*prompts[j], parts);
        for (const auto& text : parts) {
            plain_segments(text, [&](std::string_view part) {
                qwen.encode(part, qwen_ids[j]);
                t5.encode(part, t5_ids[j]);
            });
        }
        if (qwen_ids[j].empty()) qwen_ids[j].push_back(qwen.added.at("<|endoftext|>"));
        t5_ids[j].push_back(t5.added.at("</s>"));
    }
}

void tokenize(const std::string& kind, const std::string& assets, const std::string& prompt,
              std::vector<int>& qwen_ids, std::vector<int>& t5_ids) {
    const auto root = std::filesystem::u8path(assets);
    qwen_ids.clear();
    t5_ids.clear();
    if (kind == "moss") {
        Qwen qwen(root / "qwen35_tokenizer");
        std::string text = prompt;
        if (text.compare(0, 12, "<|im_start|>") != 0) text = trim_user_turn(text);
        if (text.compare(0, 12, "<|im_start|>") != 0)
            text = "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n";
        plain_segments(unescape_parens(text), [&](std::string_view part) { qwen.encode(part, qwen_ids); });
        return;
    }
    if (kind != "anima") throw std::invalid_argument("Unknown tokenizer: " + kind);
    Qwen qwen(root / "qwen25_tokenizer");
    T5 t5(root / "t5_tokenizer");
    std::vector<std::string> parts;
    anima_segments(prompt, parts);
    for (const auto& text : parts) {
        plain_segments(text, [&](std::string_view part) {
            qwen.encode(part, qwen_ids);
            t5.encode(part, t5_ids);
        });
    }
    if (qwen_ids.empty()) qwen_ids.push_back(qwen.added.at("<|endoftext|>"));
    t5_ids.push_back(t5.added.at("</s>"));
}
}  // namespace native
