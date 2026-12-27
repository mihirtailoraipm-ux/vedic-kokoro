#include "mtmd-vedic-tts.h"
#include "vedic-audio.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <unordered_map>

//
// Phase 1.5 / 1.6: Zero-Dependency C++17 Vedic-Kokoro Intelligence Layer
//

namespace {

static const char * VEDIC_COMPILED_MAGIC = "VEDIC_KOKORO_V1";

static std::string to_lower_ascii(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    }
    return out;
}

static std::string trim_ws(const std::string & s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace((unsigned char) s[b])) ++b;
    while (e > b && std::isspace((unsigned char) s[e - 1])) --e;
    return s.substr(b, e - b);
}

static std::string collapse_spaces(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    bool prev_sp = true;
    for (unsigned char c : s) {
        if (std::isspace(c)) {
            if (!prev_sp) {
                out.push_back(' ');
                prev_sp = true;
            }
        } else {
            out.push_back((char) c);
            prev_sp = false;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

static std::string xml_unescape(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        if (s[i] == '&') {
            if (s.compare(i, 5, "&amp;") == 0)  { out.push_back('&');  i += 5; continue; }
            if (s.compare(i, 4, "&lt;") == 0)   { out.push_back('<');  i += 4; continue; }
            if (s.compare(i, 4, "&gt;") == 0)   { out.push_back('>');  i += 4; continue; }
            if (s.compare(i, 6, "&quot;") == 0) { out.push_back('"');  i += 6; continue; }
            if (s.compare(i, 6, "&apos;") == 0) { out.push_back('\''); i += 6; continue; }
        }
        out.push_back(s[i++]);
    }
    return out;
}

static bool has_devanagari(const std::string & s) {
    for (size_t i = 0; i + 2 < s.size(); ++i) {
        const unsigned char b0 = (unsigned char) s[i];
        const unsigned char b1 = (unsigned char) s[i + 1];
        // U+0900..U+097F in UTF-8: E0 A4 80 .. E0 A5 BF
        if (b0 == 0xE0 && (b1 == 0xA4 || b1 == 0xA5)) return true;
    }
    return false;
}

static std::string infer_lang_from_voice(const std::string & voice, const std::string & fallback_lang) {
    if (!fallback_lang.empty()) return to_lower_ascii(fallback_lang);
    const std::string v = to_lower_ascii(trim_ws(voice));
    if (v.size() >= 2 && v[1] == '_') {
        // single-letter prefix fallback
    }
    if (v.size() >= 3 && v[2] == '_') {
        switch (v[0]) {
            case 'a': return "en-us";
            case 'b': return "en-gb";
            case 'e': return "es";
            case 'f': return "fr";
            case 'h': return "hi";
            case 'i': return "it";
            case 'p': return "pt";
            case 'j': return "ja";
            case 'z': return "zh";
            default:  break;
        }
    }
    return "en-us";
}

// ---------------------------------------------------------------------------
// Number & Text Normalization Helpers (Pure C++)
// ---------------------------------------------------------------------------

static std::string int_under_1000_en(int n) {
    static const char * ones[] = {
        "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen"
    };
    static const char * tens[] = {
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
    };
    std::string res;
    if (n >= 100) {
        res += ones[n / 100];
        res += " hundred";
        n %= 100;
        if (n > 0) res += " ";
    }
    if (n >= 20) {
        res += tens[n / 10];
        if (n % 10 > 0) {
            res += " ";
            res += ones[n % 10];
        }
    } else if (n > 0) {
        res += ones[n];
    }
    return res;
}

static std::string cardinal_en(int64_t n) {
    if (n == 0) return "zero";
    std::string res;
    if (n < 0) {
        res = "minus ";
        n = (n == INT64_MIN) ? INT64_MAX : -n;
    }
    struct scale_t { int64_t val; const char * name; };
    static const scale_t scales[] = {
        { INT64_C(1000000000000), "trillion" },
        { INT64_C(1000000000),    "billion"  },
        { INT64_C(1000000),       "million"  },
        { INT64_C(1000),          "thousand" },
    };
    for (const auto & sc : scales) {
        if (n >= sc.val) {
            const int chunk = (int) ((n / sc.val) % 1000);
            if (chunk > 0) {
                if (!res.empty() && res.back() != ' ') res += " ";
                res += int_under_1000_en(chunk) + " " + sc.name;
            }
            n %= sc.val;
        }
    }
    if (n > 0) {
        if (!res.empty() && res.back() != ' ') res += " ";
        res += int_under_1000_en((int) n);
    }
    return res;
}

static std::string ordinal_en(int64_t n) {
    std::string c = cardinal_en(n);
    static const std::pair<const char *, const char *> irreg[] = {
        { "one", "first" }, { "two", "second" }, { "three", "third" },
        { "five", "fifth" }, { "eight", "eighth" }, { "nine", "ninth" }, { "twelve", "twelfth" }
    };
    for (const auto & p : irreg) {
        const size_t L = std::strlen(p.first);
        if (c.size() >= L && c.compare(c.size() - L, L, p.first) == 0 &&
            (c.size() == L || c[c.size() - L - 1] == ' ')) {
            return c.substr(0, c.size() - L) + p.second;
        }
    }
    if (!c.empty() && c.back() == 'y') {
        c.pop_back();
        return c + "ieth";
    }
    return c + "th";
}

static std::string spell_digits_en(const std::string & digits) {
    static const char * dname[10] = {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"
    };
    std::string out;
    for (char c : digits) {
        if (c >= '0' && c <= '9') {
            if (!out.empty()) out += " ";
            out += dname[c - '0'];
        } else if (c == '-' || c == ' ') {
            if (!out.empty()) out += ", ";
        }
    }
    return out;
}

static std::string spell_characters_en(const std::string & s) {
    std::string out;
    for (unsigned char c : s) {
        if (std::isalnum(c)) {
            if (!out.empty()) out += " ";
            if (c >= '0' && c <= '9') {
                out += cardinal_en(c - '0');
            } else {
                out.push_back((char) std::toupper(c));
            }
        }
    }
    return out.empty() ? s : out;
}

static std::string expand_say_as(const std::string & text, const std::string & interpret_as) {
    const std::string mode = to_lower_ascii(trim_ws(interpret_as));
    const std::string t    = trim_ws(text);
    if (mode == "characters" || mode == "spell-out" || mode == "verbatim") {
        return spell_characters_en(t);
    }
    if (mode == "telephone") {
        return spell_digits_en(t);
    }
    if (mode == "ordinal") {
        char * endp = nullptr;
        long long v = std::strtoll(t.c_str(), &endp, 10);
        if (endp && endp != t.c_str()) return ordinal_en(v);
    }
    if (mode == "cardinal" || mode == "number") {
        std::string clean;
        for (char c : t) if (c != ',') clean.push_back(c);
        char * endp = nullptr;
        long long v = std::strtoll(clean.c_str(), &endp, 10);
        if (endp && *endp == '\0' && endp != clean.c_str()) return cardinal_en(v);
    }
    if (mode == "fraction") {
        const auto sl = t.find('/');
        if (sl != std::string::npos) {
            long long num = std::atoll(t.substr(0, sl).c_str());
            long long den = std::atoll(t.substr(sl + 1).c_str());
            if (den == 2) return cardinal_en(num) + (num == 1 ? " half" : " halves");
            if (den == 4) return cardinal_en(num) + (num == 1 ? " quarter" : " quarters");
            if (den > 0)  return cardinal_en(num) + " " + ordinal_en(den) + (num == 1 ? "" : "s");
        }
    }
    return mtmd_vedic_tts_normalize_text(t, "en-us");
}

// ---------------------------------------------------------------------------
// Emotional Style Preset Table (<google:style> + Expressive Extensions)
// ---------------------------------------------------------------------------

struct emotion_preset_t {
    float rate_mul;
    float pitch_shift_st;
    float expr_gain;
    float phrase_tilt_st;
    float energy_offset_db;
    float uv_scale;
    float noise_scale;
};

static bool lookup_emotion_preset(const std::string & raw_name, emotion_preset_t & out) {
    const std::string n = to_lower_ascii(trim_ws(raw_name));
    if (n == "neutral" || n == "default" || n.empty()) {
        out = { 1.00f,  0.0f, 1.00f,  0.0f,  0.0f, 1.00f, 1.00f };
        return true;
    }
    if (n == "lively" || n == "cheerful") {
        out = { 1.08f, +1.2f, 1.30f, +0.6f, +1.2f, 1.00f, 1.00f };
        return true;
    }
    if (n == "excited" || n == "happy") {
        out = { 1.14f, +2.0f, 1.45f, +1.0f, +2.0f, 1.00f, 1.00f };
        return true;
    }
    if (n == "calm" || n == "gentle" || n == "relaxed") {
        out = { 0.90f, -0.8f, 0.75f, -0.3f, -1.5f, 0.95f, 1.05f };
        return true;
    }
    if (n == "empathetic" || n == "warm" || n == "caring") {
        out = { 0.92f, -0.3f, 0.90f, +0.4f, -1.0f, 0.92f, 1.08f };
        return true;
    }
    if (n == "firm" || n == "authoritative" || n == "serious") {
        out = { 1.02f, -1.0f, 1.10f, -1.2f, +1.8f, 1.00f, 0.95f };
        return true;
    }
    if (n == "apologetic" || n == "hesitant") {
        out = { 0.88f, -0.6f, 0.70f, -0.5f, -2.0f, 0.90f, 1.10f };
        return true;
    }
    if (n == "sad" || n == "sorrowful") {
        out = { 0.84f, -1.5f, 0.60f, -1.4f, -2.5f, 0.88f, 1.12f };
        return true;
    }
    if (n == "angry" || n == "intense") {
        out = { 1.10f, +1.0f, 1.38f, -1.0f, +2.6f, 1.00f, 1.05f };
        return true;
    }
    if (n == "whisper" || n == "whispering" || n == "soft") {
        out = { 0.91f,  0.0f, 0.50f,  0.0f, -2.8f, 0.14f, 1.38f };
        return true;
    }
    return false;
}

// Parse XML attributes key="value" or key='value' from a tag interior string
static std::map<std::string, std::string> parse_xml_attrs(const std::string & attr_src) {
    std::map<std::string, std::string> attrs;
    size_t i = 0;
    const size_t n = attr_src.size();
    while (i < n) {
        while (i < n && std::isspace((unsigned char) attr_src[i])) ++i;
        if (i >= n || attr_src[i] == '/') break;
        const size_t kb = i;
        while (i < n && !std::isspace((unsigned char) attr_src[i]) && attr_src[i] != '=' && attr_src[i] != '/') ++i;
        const std::string key = to_lower_ascii(attr_src.substr(kb, i - kb));
        while (i < n && std::isspace((unsigned char) attr_src[i])) ++i;
        if (i < n && attr_src[i] == '=') {
            ++i;
            while (i < n && std::isspace((unsigned char) attr_src[i])) ++i;
            if (i < n && (attr_src[i] == '"' || attr_src[i] == '\'')) {
                const char q = attr_src[i++];
                const size_t vb = i;
                while (i < n && attr_src[i] != q) ++i;
                attrs[key] = xml_unescape(attr_src.substr(vb, i - vb));
                if (i < n && attr_src[i] == q) ++i;
            } else {
                const size_t vb = i;
                while (i < n && !std::isspace((unsigned char) attr_src[i]) && attr_src[i] != '/') ++i;
                attrs[key] = xml_unescape(attr_src.substr(vb, i - vb));
            }
        }
    }
    return attrs;
}

static int32_t parse_time_ms(const std::string & raw, int32_t def_ms) {
    const std::string s = to_lower_ascii(trim_ws(raw));
    if (s.empty()) return def_ms;
    char * endp = nullptr;
    const double val = std::strtod(s.c_str(), &endp);
    if (!endp || endp == s.c_str() || !std::isfinite(val) || val < 0.0) return def_ms;
    const std::string unit = trim_ws(std::string(endp));
    if (unit == "ms") return (int32_t) std::min(10000.0, std::round(val));
    if (unit == "s" || unit.empty()) return (int32_t) std::min(10000.0, std::round(val * 1000.0));
    return def_ms;
}

static int32_t parse_break_strength_ms(const std::string & strength) {
    const std::string s = to_lower_ascii(trim_ws(strength));
    if (s == "none")     return 0;
    if (s == "x-weak")   return 60;
    if (s == "weak")     return 130;
    if (s == "medium")   return 260;
    if (s == "strong")   return 460;
    if (s == "x-strong") return 720;
    return 250;
}

static float parse_prosody_rate(const std::string & raw) {
    const std::string s = to_lower_ascii(trim_ws(raw));
    if (s.empty() || s == "medium" || s == "default") return 1.0f;
    if (s == "x-slow") return 0.65f;
    if (s == "slow")   return 0.82f;
    if (s == "fast")   return 1.20f;
    if (s == "x-fast") return 1.42f;
    char * endp = nullptr;
    const float v = std::strtof(s.c_str(), &endp);
    if (endp && endp != s.c_str() && std::isfinite(v)) {
        const std::string suf = trim_ws(std::string(endp));
        float r = 1.0f;
        if (suf == "%") {
            r = (s[0] == '+' || s[0] == '-') ? (1.0f + v * 0.01f) : (v * 0.01f);
        } else {
            r = v;
        }
        return std::max(0.35f, std::min(2.8f, r));
    }
    return 1.0f;
}

static float parse_prosody_pitch_st(const std::string & raw) {
    const std::string s = to_lower_ascii(trim_ws(raw));
    if (s.empty() || s == "medium" || s == "default") return 0.0f;
    if (s == "x-low")  return -4.0f;
    if (s == "low")    return -2.0f;
    if (s == "high")   return +2.0f;
    if (s == "x-high") return +4.0f;
    char * endp = nullptr;
    const float v = std::strtof(s.c_str(), &endp);
    if (endp && endp != s.c_str() && std::isfinite(v)) {
        const std::string suf = trim_ws(std::string(endp));
        float st = 0.0f;
        if (suf == "st" || suf == "semitones") {
            st = v;
        } else if (suf == "%") {
            const float ratio = (s[0] == '+' || s[0] == '-') ? (1.0f + v * 0.01f) : (v * 0.01f);
            if (ratio > 0.2f) st = 12.0f * std::log2(ratio);
        } else {
            st = v;
        }
        return std::max(-12.0f, std::min(12.0f, st));
    }
    return 0.0f;
}

static float parse_prosody_volume_db(const std::string & raw) {
    const std::string s = to_lower_ascii(trim_ws(raw));
    if (s.empty() || s == "medium" || s == "default") return 0.0f;
    if (s == "silent") return -40.0f;
    if (s == "x-soft") return -6.0f;
    if (s == "soft")   return -3.0f;
    if (s == "loud")   return +3.0f;
    if (s == "x-loud") return +6.0f;
    char * endp = nullptr;
    const float v = std::strtof(s.c_str(), &endp);
    if (endp && endp != s.c_str() && std::isfinite(v)) {
        return std::max(-30.0f, std::min(12.0f, v));
    }
    return 0.0f;
}

// Decode one UTF-8 codepoint starting at s[i], advancing i
static uint32_t next_utf8_cp(const std::string & s, size_t & i) {
    if (i >= s.size()) return 0;
    const unsigned char b0 = (unsigned char) s[i++];
    if (b0 < 0x80) return b0;
    if ((b0 & 0xE0) == 0xC0 && i < s.size()) {
        const uint32_t b1 = (unsigned char) s[i++] & 0x3F;
        return ((uint32_t) (b0 & 0x1F) << 6) | b1;
    }
    if ((b0 & 0xF0) == 0xE0 && i + 1 < s.size()) {
        const uint32_t b1 = (unsigned char) s[i++] & 0x3F;
        const uint32_t b2 = (unsigned char) s[i++] & 0x3F;
        return ((uint32_t) (b0 & 0x0F) << 12) | (b1 << 6) | b2;
    }
    if ((b0 & 0xF8) == 0xF0 && i + 2 < s.size()) {
        const uint32_t b1 = (unsigned char) s[i++] & 0x3F;
        const uint32_t b2 = (unsigned char) s[i++] & 0x3F;
        const uint32_t b3 = (unsigned char) s[i++] & 0x3F;
        return ((uint32_t) (b0 & 0x07) << 18) | (b1 << 12) | (b2 << 6) | b3;
    }
    return b0;
}

// Panini / Shiksha Articulatory Devanagari -> Kokoro IPA G2P
static std::string phonemize_hindi_devanagari(const std::string & text) {
    auto cons_ipa = [](uint32_t cp) -> const char * {
        switch (cp) {
            case 0x0915: return "k";          // क
            case 0x0916: return "k\xca\xb0";  // ख kʰ (U+02B0 = CA B0)
            case 0x0917: return "\xc9\xa1";   // ग ɡ (U+0261 = C9 A1)
            case 0x0918: return "\xc9\xa1\xca\xb0"; // घ ɡʰ
            case 0x0919: return "\xc5\x8b";   // ङ ŋ
            case 0x091A: return "\xca\xa7";   // च ʧ
            case 0x091B: return "\xca\xa7\xca\xb0"; // छ ʧʰ
            case 0x091C: return "\xca\xa4";   // ज ʤ
            case 0x091D: return "\xca\xa4\xca\xb0"; // झ ʤʰ
            case 0x091E: return "\xc9\xb2";   // ञ ɲ
            case 0x091F: return "\xca\x88";   // ट ʈ
            case 0x0920: return "\xca\x88\xca\xb0"; // ठ ʈʰ
            case 0x0921: return "\xc9\x96";   // ड ɖ
            case 0x0922: return "\xc9\x96\xca\xb0"; // ढ ɖʰ
            case 0x0923: return "\xc9\xb3";   // ण ɳ
            case 0x0924: return "t";          // त
            case 0x0925: return "t\xca\xb0";  // थ tʰ
            case 0x0926: return "d";          // द
            case 0x0927: return "d\xca\xb0";  // ध dʰ
            case 0x0928: return "n";          // न
            case 0x092A: return "p";          // प
            case 0x092B: return "p\xca\xb0";  // फ pʰ
            case 0x092C: return "b";          // ब
            case 0x092D: return "b\xca\xb0";  // भ bʰ
            case 0x092E: return "m";          // म
            case 0x092F: return "j";          // य
            case 0x0930: return "\xc9\xbe";   // र ɾ
            case 0x0932: return "l";          // ल
            case 0x0935: return "\xca\x8b";   // व ʋ
            case 0x0936: return "\xca\x83";   // श ʃ
            case 0x0937: return "\xca\x82";   // ष ʂ
            case 0x0938: return "s";          // स
            case 0x0939: return "h";          // ह
            case 0x0958: return "q";          // क़
            case 0x0959: return "x";          // ख़
            case 0x095A: return "\xc9\xa3";   // ग़ ɣ
            case 0x095B: return "z";          // ज़
            case 0x095C: return "\xc9\xbd";   // ड़ ɽ
            case 0x095D: return "\xc9\xbd\xca\xb0"; // ढ़ ɽʰ
            case 0x095E: return "f";          // फ़
            default:     return nullptr;
        }
    };
    auto indep_vowel = [](uint32_t cp) -> const char * {
        switch (cp) {
            case 0x0905: return "\xc9\x99";         // अ ə
            case 0x0906: return "\xc9\x91\xcb\x90"; // आ ɑː
            case 0x0907: return "\xc9\xaa";         // इ ɪ
            case 0x0908: return "i\xcb\x90";        // ई iː
            case 0x0909: return "\xca\x8a";         // उ ʊ
            case 0x090A: return "u\xcb\x90";        // ऊ uː
            case 0x090B: return "\xc9\xbe\xc9\xaa"; // ऋ ɾɪ
            case 0x090F: return "e\xcb\x90";        // ए eː
            case 0x0910: return "\xc9\x9b\xcb\x90"; // ऐ ɛː
            case 0x0913: return "o\xcb\x90";        // ओ oː
            case 0x0914: return "\xc9\x94\xcb\x90"; // औ ɔː
            default:     return nullptr;
        }
    };
    auto matra_vowel = [](uint32_t cp) -> const char * {
        switch (cp) {
            case 0x093E: return "\xc9\x91\xcb\x90"; // ा ɑː
            case 0x093F: return "\xc9\xaa";         // ि ɪ
            case 0x0940: return "i\xcb\x90";        // ी iː
            case 0x0941: return "\xca\x8a";         // ु ʊ
            case 0x0942: return "u\xcb\x90";        // ू uː
            case 0x0943: return "\xc9\xbe\xc9\xaa"; // ृ ɾɪ
            case 0x0947: return "e\xcb\x90";        // े eː
            case 0x0948: return "\xc9\x9b\xcb\x90"; // ै ɛː
            case 0x094B: return "o\xcb\x90";        // ो oː
            case 0x094C: return "\xc9\x94\xcb\x90"; // ौ ɔː
            default:     return nullptr;
        }
    };

    std::vector<uint32_t> cps;
    for (size_t i = 0; i < text.size();) cps.push_back(next_utf8_cp(text, i));

    std::string out;
    for (size_t idx = 0; idx < cps.size(); ++idx) {
        uint32_t cp = cps[idx];
        // Combine base consonant + nuqta U+093C
        if (idx + 1 < cps.size() && cps[idx + 1] == 0x093C) {
            if (cp == 0x0915) cp = 0x0958;
            else if (cp == 0x0916) cp = 0x0959;
            else if (cp == 0x0917) cp = 0x095A;
            else if (cp == 0x091C) cp = 0x095B;
            else if (cp == 0x0921) cp = 0x095C;
            else if (cp == 0x0922) cp = 0x095D;
            else if (cp == 0x092B) cp = 0x095E;
            ++idx;
        }

        if (const char * v = indep_vowel(cp)) {
            out += v;
            continue;
        }
        if (const char * c = cons_ipa(cp)) {
            out += c;
            const uint32_t nxt = (idx + 1 < cps.size()) ? cps[idx + 1] : 0;
            if (nxt == 0x094D) { // Virama / Halant suppresses inherent schwa
                ++idx;
            } else if (const char * mv = matra_vowel(nxt)) {
                out += mv;
                ++idx;
            } else {
                // Word-final schwa deletion in modern spoken Hindi (except single-consonant words)
                const bool word_end = (nxt == 0 || nxt == ' ' || nxt == ',' || nxt == '.' ||
                                       nxt == '!' || nxt == '?' || nxt == 0x0964 || nxt == 0x0965);
                if (!word_end) {
                    out += "\xc9\x99"; // ə
                }
            }
            continue;
        }
        if (cp == 0x0901) { out += "\xcc\x83"; continue; } // Chandrabindu ̃
        if (cp == 0x0902) { out += "n";        continue; } // Anusvara
        if (cp == 0x0903) { out += "h";        continue; } // Visarga
        if (cp == 0x0964 || cp == 0x0965) { out += "."; continue; } // Danda -> period pause
        if (cp < 0x80) out.push_back((char) cp);
    }
    return collapse_spaces(out);
}

// Romance & French phonetic G2P -> Kokoro IPA symbols (preserves punctuation pauses!)
static std::string phonemize_romance(const std::string & text, const std::string & lang_code) {
    const std::string l = to_lower_ascii(lang_code);
    const bool is_es = (l.rfind("es", 0) == 0);
    const bool is_it = (l.rfind("it", 0) == 0);
    const bool is_pt = (l.rfind("pt", 0) == 0);
    const bool is_fr = (l.rfind("fr", 0) == 0);

    const std::string s = to_lower_ascii(text);
    std::string out;
    out.reserve(s.size() * 2);

    for (size_t i = 0; i < s.size();) {
        const unsigned char b0 = (unsigned char) s[i];
        // Common UTF-8 accented Latin letters (C3 xx)
        if (b0 == 0xC3 && i + 1 < s.size()) {
            const unsigned char b1 = (unsigned char) s[i + 1];
            i += 2;
            switch (b1) {
                case 0xA1: case 0x81: out += "\xcb\x88" "a"; break; // á -> ˈa
                case 0xA9: case 0x89: out += is_fr ? "e" : "\xcb\x88" "e"; break; // é
                case 0xAD: case 0x8D: out += "\xcb\x88" "i"; break; // í
                case 0xB3: case 0x93: out += "\xcb\x88" "o"; break; // ó
                case 0xBA: case 0x9A: out += "\xcb\x88" "u"; break; // ú
                case 0xB1: case 0x91: out += "\xc9\xb2"; break;     // ñ -> ɲ
                case 0xA7: case 0x87: out += "s"; break;            // ç -> s
                case 0xA3: case 0x83: out += "a\xcc\x83"; break;    // ã -> ã
                case 0xB5: case 0x95: out += "o\xcc\x83"; break;    // õ -> õ
                case 0xA8: case 0xAA: out += "\xc9\x9b"; break;     // è, ê -> ɛ
                case 0xA0: case 0xA2: out += "a"; break;            // à, â
                case 0xB4:            out += "o"; break;            // ô
                case 0xB9: case 0xBB: out += is_fr ? "y" : "u"; break; // ù, û
                default: break;
            }
            continue;
        }
        // Keep pause punctuation intact!
        if (std::strchr(";:,.!?\"() ", (char) b0) != nullptr) {
            out.push_back((char) b0);
            ++i;
            continue;
        }
        const char c  = (char) b0;
        const char nx = (i + 1 < s.size()) ? s[i + 1] : '\0';
        const bool front_v = (nx == 'e' || nx == 'i' || nx == 'y');

        if (c == 'c' && nx == 'h') {
            out += is_it ? "k" : ((is_fr || is_pt) ? "\xca\x83" : "\xca\xa7"); // k / ʃ / ʧ
            i += 2; continue;
        }
        if (c == 'l' && nx == 'l' && is_es) { out += "\xc9\x9f"; i += 2; continue; } // ll -> ɟ/ʝ
        if (c == 'l' && nx == 'h' && is_pt) { out += "\xca\x8e"; i += 2; continue; } // lh -> ʎ
        if (c == 'n' && nx == 'h' && is_pt) { out += "\xc9\xb2"; i += 2; continue; } // nh -> ɲ
        if (c == 'g' && nx == 'n' && (is_it || is_fr)) { out += "\xc9\xb2"; i += 2; continue; } // gn -> ɲ
        if (c == 'g' && nx == 'l' && is_it) { out += "\xca\x8e"; i += 2; continue; } // gl -> ʎ
        if (c == 'q' && nx == 'u') { out += "k"; i += 2; continue; }
        if (c == 'o' && nx == 'u' && is_fr) { out += "u"; i += 2; continue; }
        if (c == 'a' && nx == 'u' && is_fr) { out += "o"; i += 2; continue; }
        if (c == 'r' && nx == 'r') { out += is_fr ? "\xca\x81" : "r"; i += 2; continue; }

        switch (c) {
            case 'c': out += front_v ? (is_it ? "\xca\xa7" : "s") : "k"; break;
            case 'g': out += front_v ? (is_es ? "x" : (is_it ? "\xca\xa4" : "\xca\x92")) : "\xc9\xa1"; break;
            case 'j': out += is_es ? "x" : ((is_fr || is_pt) ? "\xca\x92" : "j"); break;
            case 'h': break; // silent in Romance
            case 'r': out += is_fr ? "\xca\x81" : "\xc9\xbe"; break;
            case 'u': out += is_fr ? "y" : "u"; break;
            case 'v': out += is_es ? "\xce\xb2" : "v"; break;
            case 'z': out += is_es ? "s" : (is_it ? "\xca\xa6" : "z"); break;
            default:
                if ((c >= 'a' && c <= 'z')) out.push_back(c);
                break;
        }
        ++i;
    }
    return collapse_spaces(out);
}

// Built-in fallback English G2P (uses mmproj dictionary/LTS when available, else compact phonetic rules)
static std::string phonemize_english_fallback(const mtmd_context * mctx, const std::string & text) {
    static const std::unordered_map<std::string, const char *> core_lex = {
        { "the",   "\xc3\xb0\xc9\x99" },
        { "a",     "\xc9\x99" },
        { "an",    "\xc3\xa6" "n" },
        { "and",   "\xc3\xa6" "nd" },
        { "to",    "t\xca\x8a" },
        { "of",    "\xca\x8c" "v" },
        { "in",    "\xc9\xaa" "n" },
        { "is",    "\xc9\xaa" "z" },
        { "it",    "\xc9\xaa" "t" },
        { "you",   "ju\xcb\x90" },
        { "we",    "wi\xcb\x90" },
        { "are",   "\xc9\x91\xcb\x90\xc9\xb9" },
        { "hello", "h\xc9\x99" "l\xcb\x88" "O" },
        { "world", "w\xcb\x88\xc9\x9c\xcb\x90" "ld" },
        { "vedic", "v\xcb\x88" "Ad\xc9\xaa" "k" },
        { "kokoro","k\xcb\x88" "Ok\xc9\x99\xc9\xb9" "O" },
        { "one",   "w\xcb\x88\xca\x8c" "n" },
        { "two",   "t\xcb\x88" "u\xcb\x90" },
        { "three", "\xce\xb8\xc9\xb9\xcb\x88" "i\xcb\x90" },
        { "four",  "f\xcb\x88\xc9\x94\xcb\x90\xc9\xb9" },
        { "five",  "f\xcb\x88" "Iv" },
    };

    std::string out;
    size_t i = 0;
    while (i < text.size()) {
        const unsigned char c = (unsigned char) text[i];
        if (std::isalpha(c) || c == '\'') {
            const size_t wb = i;
            while (i < text.size() && (std::isalpha((unsigned char) text[i]) || text[i] == '\'')) ++i;
            const std::string word = to_lower_ascii(text.substr(wb, i - wb));
            if (mctx) {
                char buf[512];
                if (mtmd_gen_audio_g2p(mctx, word.c_str(), buf, sizeof(buf)) > 0) {
                    out += mtmd_vedic_tts_normalize_ipa_for_kokoro(buf);
                    continue;
                }
            }
            auto it = core_lex.find(word);
            if (it != core_lex.end()) {
                out += it->second;
                continue;
            }
            // Lightweight digraph-aware English rule fallback
            for (size_t k = 0; k < word.size(); ++k) {
                const char ch = word[k];
                const char nx = (k + 1 < word.size()) ? word[k + 1] : '\0';
                if (ch == 't' && nx == 'h') { out += "\xce\xb8"; ++k; continue; }
                if (ch == 's' && nx == 'h') { out += "\xca\x83"; ++k; continue; }
                if (ch == 'c' && nx == 'h') { out += "\xca\xa7"; ++k; continue; }
                if (ch == 'p' && nx == 'h') { out += "f"; ++k; continue; }
                if (ch == 'n' && nx == 'g') { out += "\xc5\x8b"; ++k; continue; }
                if (ch == 'e' && nx == 'e') { out += "i\xcb\x90"; ++k; continue; }
                if (ch == 'o' && nx == 'o') { out += "u\xcb\x90"; ++k; continue; }
                switch (ch) {
                    case 'a': out += "\xc3\xa6"; break;
                    case 'e': if (k + 1 < word.size() || word.size() <= 2) out += "\xc9\x9b"; break;
                    case 'i': out += "\xc9\xaa"; break;
                    case 'o': out += "\xc9\x91"; break;
                    case 'u': out += "\xca\x8c"; break;
                    case 'g': out += "\xc9\xa1"; break;
                    case 'c': out += (nx == 'e' || nx == 'i' || nx == 'y') ? "s" : "k"; break;
                    case 'r': out += "\xc9\xb9"; break;
                    case 'j': out += "\xca\xa4"; break;
                    case 'y': out += (k == 0) ? "j" : "i"; break;
                    case 'x': out += "ks"; break;
                    default: if (ch >= 'a' && ch <= 'z') out.push_back(ch); break;
                }
            }
        } else {
            if (std::strchr(";:,.!?\"() ", (char) c) != nullptr) {
                out.push_back((char) c);
            }
            ++i;
        }
    }
    return collapse_spaces(out);
}

// Per-thread timeline storage
static std::mutex g_timeline_mtx;
static std::vector<mtmd_vedic_mark_event> g_last_marks;
static std::vector<mtmd_vedic_word_span>  g_last_words;

// Hex encode/decode for lossless transport inside VEDIC_KOKORO_V1 lines
static std::string hex_encode(const std::string & s) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        out.push_back(hex[c >> 4]);
        out.push_back(hex[c & 0x0F]);
    }
    return out;
}

static std::string hex_decode(const std::string & h) {
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return 0;
    };
    std::string out;
    out.reserve(h.size() / 2);
    for (size_t i = 0; i + 1 < h.size(); i += 2) {
        out.push_back((char) ((nib(h[i]) << 4) | nib(h[i + 1])));
    }
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// Public API Implementations
// ---------------------------------------------------------------------------

bool mtmd_vedic_tts_needs_compile(const std::string & text, const std::string & lang, const std::string & voice) {
    if (text.empty()) return false;
    if (text.find('<') != std::string::npos && text.find('>') != std::string::npos) return true;
    if (text.find('[') != std::string::npos && text.find(']') != std::string::npos) return true;
    for (char c : text) {
        if ((c >= '0' && c <= '9') || c == '$' || c == '%' || c == '*' || c == '`') return true;
    }
    if (has_devanagari(text)) return true;
    const std::string eff_lang = infer_lang_from_voice(voice, lang);
    if (eff_lang.rfind("en", 0) != 0) return true;
    return false;
}

std::string mtmd_vedic_tts_normalize_text(const std::string & text, const std::string & lang) {
    (void) lang;
    // Strip simple markdown bold/italic/code wrappers while preserving inner content
    std::string cleaned;
    cleaned.reserve(text.size() + 32);
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (c == '*' || c == '`') continue;
        cleaned.push_back(c);
    }

    static const std::pair<const char *, const char *> abbrevs[] = {
        { "Dr.",   "Doctor"    }, { "Mr.",   "Mister"    }, { "Mrs.",  "Missus"   },
        { "Ms.",   "Miss"      }, { "Prof.", "Professor" }, { "vs.",   "versus"   },
        { "etc.",  "et cetera" }, { "e.g.",  "for example" }, { "i.e.", "that is" },
        { "tok/s", "tokens per second" }, { "GiB", "gigabytes" }, { "MiB", "megabytes" },
        { "kHz",   "kilohertz" }, { "C++",   "C plus plus" },
    };

    std::string out;
    out.reserve(cleaned.size() * 2);
    size_t i = 0;
    const size_t n = cleaned.size();

    while (i < n) {
        // Check abbreviations at word boundary
        bool matched_abbr = false;
        if (i == 0 || !std::isalnum((unsigned char) cleaned[i - 1])) {
            for (const auto & ab : abbrevs) {
                const size_t L = std::strlen(ab.first);
                if (i + L <= n && cleaned.compare(i, L, ab.first) == 0 &&
                    (i + L == n || !std::isalnum((unsigned char) cleaned[i + L]))) {
                    out += ab.second;
                    i += L;
                    matched_abbr = true;
                    break;
                }
            }
        }
        if (matched_abbr) continue;

        // Currency: $42.50, €100, £9.99, ₹500
        int curr_type = 0; // 1=USD, 2=EUR, 3=GBP, 4=INR
        size_t sym_len = 0;
        if (cleaned[i] == '$') { curr_type = 1; sym_len = 1; }
        else if (i + 1 < n && (unsigned char) cleaned[i] == 0xC2 && (unsigned char) cleaned[i + 1] == 0xA3) { curr_type = 3; sym_len = 2; }
        else if (i + 2 < n && (unsigned char) cleaned[i] == 0xE2 && (unsigned char) cleaned[i + 1] == 0x82 && (unsigned char) cleaned[i + 2] == 0xAC) { curr_type = 2; sym_len = 3; }
        else if (i + 2 < n && (unsigned char) cleaned[i] == 0xE2 && (unsigned char) cleaned[i + 1] == 0x82 && (unsigned char) cleaned[i + 2] == 0xB9) { curr_type = 4; sym_len = 3; }

        if (curr_type != 0 && i + sym_len < n && std::isdigit((unsigned char) cleaned[i + sym_len])) {
            i += sym_len;
            std::string whole_s, cent_s;
            while (i < n && (std::isdigit((unsigned char) cleaned[i]) || cleaned[i] == ',')) {
                if (cleaned[i] != ',') whole_s.push_back(cleaned[i]);
                ++i;
            }
            if (i + 1 < n && cleaned[i] == '.' && std::isdigit((unsigned char) cleaned[i + 1])) {
                ++i;
                while (i < n && std::isdigit((unsigned char) cleaned[i])) cent_s.push_back(cleaned[i++]);
            }
            const int64_t whole = std::atoll(whole_s.c_str());
            const char * major_s = curr_type == 1 ? (whole == 1 ? "dollar" : "dollars")
                                 : curr_type == 2 ? (whole == 1 ? "euro"   : "euros")
                                 : curr_type == 3 ? (whole == 1 ? "pound"  : "pounds")
                                                  : (whole == 1 ? "rupee"  : "rupees");
            out += cardinal_en(whole) + " " + major_s;
            if (!cent_s.empty()) {
                if (cent_s.size() == 1) cent_s.push_back('0');
                const int64_t cents = std::atoll(cent_s.substr(0, 2).c_str());
                if (cents > 0) {
                    const char * minor_s = curr_type == 3 ? (cents == 1 ? "penny" : "pence")
                                         : curr_type == 4 ? (cents == 1 ? "paisa" : "paise")
                                                          : (cents == 1 ? "cent"  : "cents");
                    out += " and " + cardinal_en(cents) + " " + minor_s;
                }
            }
            continue;
        }

        // ISO Date YYYY-MM-DD
        if (i + 10 <= n &&
            std::isdigit((unsigned char) cleaned[i]) && std::isdigit((unsigned char) cleaned[i + 1]) &&
            std::isdigit((unsigned char) cleaned[i + 2]) && std::isdigit((unsigned char) cleaned[i + 3]) &&
            cleaned[i + 4] == '-' &&
            std::isdigit((unsigned char) cleaned[i + 5]) && std::isdigit((unsigned char) cleaned[i + 6]) &&
            cleaned[i + 7] == '-' &&
            std::isdigit((unsigned char) cleaned[i + 8]) && std::isdigit((unsigned char) cleaned[i + 9])) {
            static const char * months[13] = {
                "", "January", "February", "March", "April", "May", "June",
                "July", "August", "September", "October", "November", "December"
            };
            const int yr = std::atoi(cleaned.substr(i, 4).c_str());
            const int mo = std::atoi(cleaned.substr(i + 5, 2).c_str());
            const int dy = std::atoi(cleaned.substr(i + 8, 2).c_str());
            if (mo >= 1 && mo <= 12 && dy >= 1 && dy <= 31) {
                std::string yr_words = (yr >= 2000 && yr <= 2009)
                    ? cardinal_en(yr)
                    : (cardinal_en(yr / 100) + " " + (yr % 100 == 0 ? std::string("hundred") : cardinal_en(yr % 100)));
                out += std::string(months[mo]) + " " + ordinal_en(dy) + ", " + yr_words;
                i += 10;
                continue;
            }
        }

        // Numbers: clock time (3:30pm), fractions (3/4), ordinals (1st, 2nd), decimals (3.14), percents (99%), integers
        if (std::isdigit((unsigned char) cleaned[i])) {
            std::string num_s;
            const size_t nb = i;
            while (i < n && (std::isdigit((unsigned char) cleaned[i]) ||
                             (cleaned[i] == ',' && i + 1 < n && std::isdigit((unsigned char) cleaned[i + 1])))) {
                if (cleaned[i] != ',') num_s.push_back(cleaned[i]);
                ++i;
            }
            const int64_t val = std::atoll(num_s.c_str());

            // Clock time HH:MM[am|pm]
            if (i + 2 < n && cleaned[i] == ':' && std::isdigit((unsigned char) cleaned[i + 1]) && std::isdigit((unsigned char) cleaned[i + 2]) && val <= 24) {
                const int mins = (cleaned[i + 1] - '0') * 10 + (cleaned[i + 2] - '0');
                i += 3;
                std::string ampm;
                size_t k = i;
                while (k < n && cleaned[k] == ' ') ++k;
                if (k + 2 <= n) {
                    const std::string ap = to_lower_ascii(cleaned.substr(k, 2));
                    if ((ap == "am" || ap == "pm") && (k + 2 == n || !std::isalpha((unsigned char) cleaned[k + 2]))) {
                        ampm = (ap == "am") ? " A M" : " P M";
                        i = k + 2;
                    }
                }
                out += cardinal_en(val);
                if (mins == 0) {
                    out += ampm.empty() ? " hundred" : "";
                } else if (mins < 10) {
                    out += " oh " + cardinal_en(mins);
                } else {
                    out += " " + cardinal_en(mins);
                }
                out += ampm;
                continue;
            }

            // Simple fraction N/D
            if (i + 1 < n && cleaned[i] == '/' && std::isdigit((unsigned char) cleaned[i + 1]) && num_s.size() <= 2) {
                ++i;
                std::string den_s;
                while (i < n && std::isdigit((unsigned char) cleaned[i])) den_s.push_back(cleaned[i++]);
                out += expand_say_as(num_s + "/" + den_s, "fraction");
                continue;
            }

            // Ordinal suffix 1st, 2nd, 3rd, 4th
            if (i + 2 <= n) {
                const std::string suf = to_lower_ascii(cleaned.substr(i, 2));
                if ((suf == "st" || suf == "nd" || suf == "rd" || suf == "th") &&
                    (i + 2 == n || !std::isalnum((unsigned char) cleaned[i + 2]))) {
                    out += ordinal_en(val);
                    i += 2;
                    continue;
                }
            }

            // Decimal 3.14
            if (i + 1 < n && cleaned[i] == '.' && std::isdigit((unsigned char) cleaned[i + 1])) {
                ++i;
                std::string frac;
                while (i < n && std::isdigit((unsigned char) cleaned[i])) frac.push_back(cleaned[i++]);
                out += cardinal_en(val) + " point " + spell_digits_en(frac);
                if (i < n && cleaned[i] == '%') { out += " percent"; ++i; }
                continue;
            }

            // Percent 99%
            if (i < n && cleaned[i] == '%') {
                out += cardinal_en(val) + " percent";
                ++i;
                continue;
            }

            (void) nb;
            out += cardinal_en(val);
            continue;
        }

        out.push_back(cleaned[i++]);
    }

    return collapse_spaces(out);
}

std::string mtmd_vedic_tts_normalize_ipa_for_kokoro(const std::string & ipa) {
    // Replace textbook multi-char ligatures & ASCII 'g' with Kokoro's exact 114-token vocab symbols
    std::string out;
    out.reserve(ipa.size() + 8);
    for (size_t i = 0; i < ipa.size();) {
        // tʃ -> ʧ (\xca\xa7)
        if (i + 2 < ipa.size() && ipa[i] == 't' && (unsigned char) ipa[i + 1] == 0xCA && (unsigned char) ipa[i + 2] == 0x83) {
            out += "\xca\xa7"; i += 3; continue;
        }
        // dʒ -> ʤ (\xca\xa4)
        if (i + 2 < ipa.size() && ipa[i] == 'd' && (unsigned char) ipa[i + 1] == 0xCA && (unsigned char) ipa[i + 2] == 0x92) {
            out += "\xca\xa4"; i += 3; continue;
        }
        // ts -> ʦ (\xca\xa6)
        if (i + 1 < ipa.size() && ipa[i] == 't' && ipa[i + 1] == 's') {
            out += "\xca\xa6"; i += 2; continue;
        }
        // ASCII 'g' (missing from Kokoro vocab!) -> IPA script 'ɡ' (U+0261, \xc9\xa1)
        if (ipa[i] == 'g') {
            out += "\xc9\xa1"; ++i; continue;
        }
        out.push_back(ipa[i++]);
    }
    return out;
}

std::string mtmd_vedic_tts_xsampa_to_kokoro_ipa(const std::string & xs) {
    std::string out;
    for (size_t i = 0; i < xs.size(); ++i) {
        const char c  = xs[i];
        const char nx = (i + 1 < xs.size()) ? xs[i + 1] : '\0';
        if (c == 't' && nx == 'S') { out += "\xca\xa7"; ++i; continue; } // ʧ
        if (c == 'd' && nx == 'Z') { out += "\xca\xa4"; ++i; continue; } // ʤ
        if (c == 'r' && nx == '\\'){ out += "\xc9\xb9"; ++i; continue; } // ɹ
        if (c == '_' && nx == 'h') { out += "\xca\xb0"; ++i; continue; } // ʰ (U+02B0 = CA B0)
        switch (c) {
            case '"': out += "\xcb\x88"; break; // ˈ
            case '%': out += "\xcb\x8c"; break; // ˌ
            case ':': out += "\xcb\x90"; break; // ː
            case '@': out += "\xc9\x99"; break; // ə
            case '{': out += "\xc3\xa6"; break; // æ
            case 'A': out += "\xc9\x91"; break; // ɑ
            case 'O': out += "\xc9\x94"; break; // ɔ
            case 'E': out += "\xc9\x9b"; break; // ɛ
            case 'I': out += "\xc9\xaa"; break; // ɪ
            case 'U': out += "\xca\x8a"; break; // ʊ
            case 'V': out += "\xca\x8c"; break; // ʌ
            case '3': out += "\xc9\x9c"; break; // ɜ
            case 'S': out += "\xca\x83"; break; // ʃ
            case 'Z': out += "\xca\x92"; break; // ʒ
            case 'T': out += "\xce\xb8"; break; // θ
            case 'D': out += "\xc3\xb0"; break; // ð
            case 'N': out += "\xc5\x8b"; break; // ŋ
            case 'g': out += "\xc9\xa1"; break; // ɡ
            default:  out.push_back(c);  break;
        }
    }
    return out;
}

std::string mtmd_vedic_tts_phonemize_multilingual(const mtmd_context * mctx,
                                                  const std::string  & clean_text,
                                                  const std::string  & lang) {
    if (has_devanagari(clean_text) || to_lower_ascii(lang).rfind("hi", 0) == 0) {
        return phonemize_hindi_devanagari(clean_text);
    }
    const std::string l = to_lower_ascii(lang);
    if (l.rfind("es", 0) == 0 || l.rfind("it", 0) == 0 || l.rfind("pt", 0) == 0 || l.rfind("fr", 0) == 0) {
        return phonemize_romance(clean_text, l);
    }
    return phonemize_english_fallback(mctx, clean_text);
}

// ---------------------------------------------------------------------------
// Dual-Syntax Google Cloud SSML + Inline Acting Tag Parser
// ---------------------------------------------------------------------------

std::vector<mtmd_vedic_tts_clause> mtmd_vedic_tts_parse_script(
        const std::string & input,
        const std::string & default_voice,
        const std::string & default_lang) {
    struct scope_state {
        std::string voice;
        std::string lang;
        std::string style;
        float rate_mul       = 1.0f;
        float pitch_shift_st = 0.0f;
        float expr_gain      = 1.0f;
        float phrase_tilt_st = 0.0f;
        float energy_db      = 0.0f;
        float uv_scale       = 1.0f;
        float noise_scale    = 1.0f;
        int   emphasis       = 0;
    };

    scope_state base;
    base.voice = default_voice.empty() ? "af_heart" : default_voice;
    base.lang  = infer_lang_from_voice(base.voice, default_lang);

    std::vector<scope_state> stack = { base };
    std::vector<mtmd_vedic_tts_clause> clauses;
    std::vector<std::string> pending_marks;
    std::string cur_text;

    auto flush_speech = [&](int32_t trailing_pause_ms = 0) {
        const std::string trimmed = collapse_spaces(xml_unescape(cur_text));
        cur_text.clear();
        if (trimmed.empty()) {
            if (trailing_pause_ms > 0) {
                if (!clauses.empty() && clauses.back().kind == MTMD_VEDIC_CLAUSE_SPEECH) {
                    clauses.back().pause_after_ms += trailing_pause_ms;
                } else {
                    mtmd_vedic_tts_clause sc;
                    sc.kind        = MTMD_VEDIC_CLAUSE_SILENCE;
                    sc.duration_ms = trailing_pause_ms;
                    sc.pre_marks   = std::move(pending_marks);
                    pending_marks.clear();
                    clauses.push_back(std::move(sc));
                }
            }
            return;
        }
        const auto & st = stack.back();
        mtmd_vedic_tts_clause c;
        c.kind             = MTMD_VEDIC_CLAUSE_SPEECH;
        c.raw_text         = trimmed;
        c.voice_spec       = st.voice;
        c.lang             = st.lang;
        c.style_name       = st.style;
        c.rate_mul         = st.rate_mul;
        c.pitch_shift_st   = st.pitch_shift_st;
        c.expr_gain        = st.expr_gain;
        c.phrase_tilt_st   = st.phrase_tilt_st;
        c.energy_offset_db = st.energy_db;
        c.uv_scale         = st.uv_scale;
        c.noise_scale      = st.noise_scale;
        c.emphasis_level   = st.emphasis;
        c.pause_after_ms   = trailing_pause_ms;
        c.pre_marks        = std::move(pending_marks);
        pending_marks.clear();
        clauses.push_back(std::move(c));
    };

    auto emit_special = [&](mtmd_vedic_clause_kind kind, int32_t dur_ms) {
        flush_speech(0);
        const auto & st = stack.back();
        mtmd_vedic_tts_clause c;
        c.kind       = kind;
        c.voice_spec = st.voice;
        c.lang       = st.lang;
        c.duration_ms= dur_ms;
        c.pre_marks  = std::move(pending_marks);
        pending_marks.clear();
        clauses.push_back(std::move(c));
    };

    auto apply_style_to_top = [&](const std::string & style_name) {
        emotion_preset_t ep{};
        if (lookup_emotion_preset(style_name, ep)) {
            auto & st = stack.back();
            st.style          = to_lower_ascii(trim_ws(style_name));
            st.rate_mul       = ep.rate_mul;
            st.pitch_shift_st = ep.pitch_shift_st;
            st.expr_gain      = ep.expr_gain;
            st.phrase_tilt_st = ep.phrase_tilt_st;
            st.energy_db      = ep.energy_offset_db;
            st.uv_scale       = ep.uv_scale;
            st.noise_scale    = ep.noise_scale;
            return true;
        }
        return false;
    };

    // Speaker palette for <|speaker:0|> .. <|speaker:7|>
    static const char * spk_palette[8] = {
        "af_heart", "am_michael", "bf_emma", "bm_george",
        "af_bella", "am_adam",    "af_sarah","am_fenrir"
    };

    size_t i = 0;
    const size_t n = input.size();
    while (i < n) {
        // 1. Multi-speaker tag <|speaker:N|> or XML/SSML tag <...>
        if (input[i] == '<') {
            const size_t gt = input.find('>', i + 1);
            if (gt != std::string::npos && gt - i <= 512) {
                const std::string inside = trim_ws(input.substr(i + 1, gt - i - 1));
                if (inside.rfind("|speaker:", 0) == 0 && inside.back() == '|') {
                    flush_speech(120);
                    const int sid = std::max(0, std::atoi(inside.substr(9).c_str())) % 8;
                    stack.back().voice = spk_palette[sid];
                    stack.back().lang  = infer_lang_from_voice(stack.back().voice, "");
                    i = gt + 1;
                    continue;
                }

                // XML comment <!-- ... -->
                if (inside.rfind("!--", 0) == 0) {
                    const size_t ce = input.find("-->", i + 4);
                    i = (ce != std::string::npos) ? (ce + 3) : (gt + 1);
                    continue;
                }

                const bool is_close = (!inside.empty() && inside[0] == '/');
                const bool is_self  = (!inside.empty() && inside.back() == '/');
                const std::string body = is_close ? trim_ws(inside.substr(1))
                                       : is_self  ? trim_ws(inside.substr(0, inside.size() - 1))
                                                  : inside;
                size_t sp = 0;
                while (sp < body.size() && !std::isspace((unsigned char) body[sp])) ++sp;
                const std::string tag = to_lower_ascii(body.substr(0, sp));
                const auto attrs = parse_xml_attrs(sp < body.size() ? body.substr(sp) : std::string());

                const bool known_ssml = (tag == "speak" || tag == "p" || tag == "s" || tag == "break" ||
                                         tag == "prosody" || tag == "emphasis" || tag == "phoneme" ||
                                         tag == "sub" || tag == "say-as" || tag == "voice" || tag == "lang" ||
                                         tag == "mark" || tag == "google:style" || tag == "audio" ||
                                         tag == "par" || tag == "seq" || tag == "media");
                if (known_ssml) {
                    i = gt + 1;
                    if (tag == "speak" || tag == "par" || tag == "seq" || tag == "media") {
                        flush_speech(0);
                        continue;
                    }
                    if (tag == "p" || tag == "s") {
                        flush_speech(is_close ? (tag == "p" ? 520 : 240) : 0);
                        continue;
                    }
                    if (tag == "break") {
                        int32_t ms = 250;
                        if (attrs.count("time")) ms = parse_time_ms(attrs.at("time"), 250);
                        else if (attrs.count("strength")) ms = parse_break_strength_ms(attrs.at("strength"));
                        flush_speech(ms);
                        continue;
                    }
                    if (tag == "mark") {
                        flush_speech(0);
                        if (attrs.count("name") && !attrs.at("name").empty()) {
                            pending_marks.push_back(attrs.at("name"));
                        }
                        continue;
                    }
                    if (tag == "audio") {
                        emit_special(MTMD_VEDIC_CLAUSE_SILENCE, 220);
                        continue;
                    }
                    if (is_close) {
                        const int32_t trail = (tag == "p") ? 520 : 0;
                        flush_speech(trail);
                        if (stack.size() > 1) stack.pop_back();
                        continue;
                    }

                    // Span tags returning immediate text: <sub alias="...">...</sub>, <phoneme ph="...">...</phoneme>, <say-as>...</say-as>
                    if (tag == "sub" || tag == "phoneme" || tag == "say-as") {
                        std::string inner;
                        if (!is_self) {
                            const std::string close_pat = "</" + tag + ">";
                            size_t ce = i;
                            while (ce < n) {
                                const size_t lt = input.find('<', ce);
                                if (lt == std::string::npos) { ce = n; break; }
                                if (to_lower_ascii(input.substr(lt, close_pat.size())) == close_pat) {
                                    inner = input.substr(i, lt - i);
                                    i = lt + close_pat.size();
                                    break;
                                }
                                ce = lt + 1;
                            }
                        }
                        if (tag == "sub") {
                            cur_text += " " + (attrs.count("alias") ? attrs.at("alias") : inner) + " ";
                        } else if (tag == "say-as") {
                            const std::string mode = attrs.count("interpret-as") ? attrs.at("interpret-as") : "";
                            if (to_lower_ascii(mode) == "expletive" || to_lower_ascii(mode) == "bleep") {
                                emit_special(MTMD_VEDIC_CLAUSE_BLEEP, 320);
                            } else {
                                cur_text += " " + expand_say_as(inner, mode) + " ";
                            }
                        } else if (tag == "phoneme") {
                            flush_speech(0);
                            const std::string alph = attrs.count("alphabet") ? to_lower_ascii(attrs.at("alphabet")) : "ipa";
                            const std::string ph   = attrs.count("ph") ? attrs.at("ph") : inner;
                            mtmd_vedic_tts_clause pc;
                            pc.kind             = MTMD_VEDIC_CLAUSE_SPEECH;
                            pc.raw_text         = inner.empty() ? ph : inner;
                            pc.normalized_text  = pc.raw_text;
                            pc.is_raw_ipa       = true;
                            pc.phonemes         = (alph == "x-sampa" || alph == "xsampa")
                                ? mtmd_vedic_tts_xsampa_to_kokoro_ipa(ph)
                                : mtmd_vedic_tts_normalize_ipa_for_kokoro(ph);
                            const auto & st     = stack.back();
                            pc.voice_spec       = st.voice;
                            pc.lang             = st.lang;
                            pc.style_name       = st.style;
                            pc.rate_mul         = st.rate_mul;
                            pc.pitch_shift_st   = st.pitch_shift_st;
                            pc.expr_gain        = st.expr_gain;
                            pc.phrase_tilt_st   = st.phrase_tilt_st;
                            pc.energy_offset_db = st.energy_db;
                            pc.uv_scale         = st.uv_scale;
                            pc.noise_scale      = st.noise_scale;
                            pc.pre_marks        = std::move(pending_marks);
                            pending_marks.clear();
                            clauses.push_back(std::move(pc));
                        }
                        continue;
                    }

                    // Scoped container tags: <prosody>, <emphasis>, <voice>, <lang>, <google:style>
                    flush_speech(0);
                    scope_state nxt = stack.back();
                    if (tag == "prosody") {
                        if (attrs.count("rate"))   nxt.rate_mul       *= parse_prosody_rate(attrs.at("rate"));
                        if (attrs.count("pitch"))  nxt.pitch_shift_st += parse_prosody_pitch_st(attrs.at("pitch"));
                        if (attrs.count("volume")) nxt.energy_db      += parse_prosody_volume_db(attrs.at("volume"));
                    } else if (tag == "emphasis") {
                        const std::string lvl = attrs.count("level") ? to_lower_ascii(attrs.at("level")) : "moderate";
                        if (lvl == "strong") {
                            nxt.emphasis = 2; nxt.rate_mul *= 0.84f; nxt.pitch_shift_st += 2.0f; nxt.expr_gain *= 1.28f; nxt.energy_db += 2.2f;
                        } else if (lvl == "reduced") {
                            nxt.emphasis = -1; nxt.rate_mul *= 1.06f; nxt.pitch_shift_st -= 0.8f; nxt.energy_db -= 1.5f;
                        } else if (lvl == "none") {
                            nxt.emphasis = 0;
                        } else {
                            nxt.emphasis = 1; nxt.rate_mul *= 0.90f; nxt.pitch_shift_st += 1.1f; nxt.expr_gain *= 1.15f; nxt.energy_db += 1.2f;
                        }
                    } else if (tag == "voice") {
                        if (attrs.count("name") && !attrs.at("name").empty()) {
                            nxt.voice = attrs.at("name");
                            nxt.lang  = infer_lang_from_voice(nxt.voice, attrs.count("language") ? attrs.at("language") : "");
                        } else if (attrs.count("gender")) {
                            const std::string g = to_lower_ascii(attrs.at("gender"));
                            nxt.voice = (g == "male") ? "am_michael" : "af_heart";
                        }
                        if (attrs.count("language")) nxt.lang = to_lower_ascii(attrs.at("language"));
                    } else if (tag == "lang") {
                        if (attrs.count("xml:lang")) nxt.lang = to_lower_ascii(attrs.at("xml:lang"));
                        else if (attrs.count("lang")) nxt.lang = to_lower_ascii(attrs.at("lang"));
                    } else if (tag == "google:style") {
                        emotion_preset_t ep{};
                        if (attrs.count("name") && lookup_emotion_preset(attrs.at("name"), ep)) {
                            nxt.style          = to_lower_ascii(attrs.at("name"));
                            nxt.rate_mul      *= ep.rate_mul;
                            nxt.pitch_shift_st+= ep.pitch_shift_st;
                            nxt.expr_gain     *= ep.expr_gain;
                            nxt.phrase_tilt_st+= ep.phrase_tilt_st;
                            nxt.energy_db     += ep.energy_offset_db;
                            nxt.uv_scale      *= ep.uv_scale;
                            nxt.noise_scale   *= ep.noise_scale;
                        }
                    }
                    if (!is_self) stack.push_back(std::move(nxt));
                    continue;
                }
            }
        }

        // 2. Inline human acting & speaker tags: [excited], [whisper], [pause:300ms], [breath], [sigh], [chuckle], [voice:...]
        if (input[i] == '[') {
            const size_t rb = input.find(']', i + 1);
            if (rb != std::string::npos && rb - i <= 80) {
                const std::string tag_raw = trim_ws(input.substr(i + 1, rb - i - 1));
                const std::string tag_low = to_lower_ascii(tag_raw);
                bool handled = true;

                if (tag_low == "pause" || tag_low.rfind("pause:", 0) == 0 || tag_low.rfind("break:", 0) == 0) {
                    const auto col = tag_low.find(':');
                    const int32_t ms = (col != std::string::npos) ? parse_time_ms(tag_low.substr(col + 1), 300) : 300;
                    flush_speech(ms);
                } else if (tag_low == "breath" || tag_low == "inhale" || tag_low == "gasp") {
                    emit_special(MTMD_VEDIC_CLAUSE_BREATH, tag_low == "gasp" ? 260 : 320);
                } else if (tag_low == "sigh" || tag_low == "exhale") {
                    emit_special(MTMD_VEDIC_CLAUSE_SIGH, 480);
                } else if (tag_low == "chuckle" || tag_low == "laugh" || tag_low == "laughing" || tag_low == "giggle") {
                    emit_special(MTMD_VEDIC_CLAUSE_CHUCKLE, (tag_low == "laugh" || tag_low == "laughing") ? 520 : 360);
                } else if (tag_low == "bleep" || tag_low == "censor") {
                    emit_special(MTMD_VEDIC_CLAUSE_BLEEP, 320);
                } else if (tag_low.rfind("voice:", 0) == 0 || tag_low.rfind("speaker:", 0) == 0) {
                    flush_speech(100);
                    const auto col = tag_raw.find(':');
                    stack.back().voice = trim_ws(tag_raw.substr(col + 1));
                    stack.back().lang  = infer_lang_from_voice(stack.back().voice, "");
                } else if (tag_low.rfind("lang:", 0) == 0) {
                    flush_speech(0);
                    stack.back().lang = to_lower_ascii(trim_ws(tag_raw.substr(5)));
                } else if (tag_low.rfind("mark:", 0) == 0) {
                    flush_speech(0);
                    pending_marks.push_back(trim_ws(tag_raw.substr(5)));
                } else {
                    emotion_preset_t ep{};
                    if (lookup_emotion_preset(tag_low, ep)) {
                        flush_speech(0);
                        apply_style_to_top(tag_low);
                    } else {
                        handled = false;
                    }
                }

                if (handled) {
                    i = rb + 1;
                    continue;
                }
            }
        }

        cur_text.push_back(input[i++]);
    }

    flush_speech(0);
    if (!pending_marks.empty()) {
        if (!clauses.empty()) {
            clauses.back().post_marks.insert(clauses.back().post_marks.end(), pending_marks.begin(), pending_marks.end());
        } else {
            mtmd_vedic_tts_clause mc;
            mc.kind      = MTMD_VEDIC_CLAUSE_SILENCE;
            mc.pre_marks = std::move(pending_marks);
            clauses.push_back(std::move(mc));
        }
    }
    return clauses;
}

std::string mtmd_vedic_tts_compile_kokoro_prompt(
        const mtmd_context               * mctx,
        const std::string                & raw_input,
        const std::string                & default_lang,
        const std::string                & default_voice,
        const mtmd_vedic_en_phonemize_fn & en_template_fn) {
    auto clauses = mtmd_vedic_tts_parse_script(raw_input, default_voice, default_lang);

    std::ostringstream oss;
    oss << VEDIC_COMPILED_MAGIC << "\n";

    for (auto & c : clauses) {
        if (c.kind == MTMD_VEDIC_CLAUSE_SPEECH) {
            if (!c.is_raw_ipa) {
                c.normalized_text = mtmd_vedic_tts_normalize_text(c.raw_text, c.lang);
                const std::string eff_lang = infer_lang_from_voice(c.voice_spec, c.lang);
                if (has_devanagari(c.normalized_text) || eff_lang.rfind("en", 0) != 0) {
                    c.phonemes = mtmd_vedic_tts_phonemize_multilingual(mctx, c.normalized_text, eff_lang);
                } else {
                    std::string ph;
                    if (en_template_fn) {
                        const std::string mapped_v = mtmd_vedic_tts_map_voice_alias(mctx, c.voice_spec);
                        try {
                            ph = en_template_fn(c.normalized_text, eff_lang, mapped_v);
                        } catch (...) {
                            ph.clear();
                        }
                    }
                    if (ph.empty()) {
                        ph = mtmd_vedic_tts_phonemize_multilingual(mctx, c.normalized_text, eff_lang);
                    }
                    c.phonemes = ph;
                }
                // Inject IPA primary stress marker on strong emphasis if missing
                if (c.emphasis_level >= 2 && c.phonemes.find("\xcb\x88") == std::string::npos && !c.phonemes.empty()) {
                    c.phonemes = std::string("\xcb\x88") + c.phonemes;
                }
            }
        }

        auto join_marks = [](const std::vector<std::string> & ms) {
            std::string j;
            for (size_t k = 0; k < ms.size(); ++k) {
                if (k > 0) j.push_back(',');
                j += hex_encode(ms[k]);
            }
            return j.empty() ? std::string("-") : j;
        };

        char num_buf[256];
        std::snprintf(num_buf, sizeof(num_buf),
                      "%d\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%d\t%d\t%d",
                      (int) c.kind, c.rate_mul, c.pitch_shift_st, c.expr_gain, c.phrase_tilt_st,
                      c.energy_offset_db, c.uv_scale, c.noise_scale, c.emphasis_level,
                      (int) c.duration_ms, (int) c.pause_after_ms);

        oss << num_buf << "\t"
            << hex_encode(c.voice_spec) << "\t"
            << hex_encode(c.lang) << "\t"
            << hex_encode(c.style_name) << "\t"
            << hex_encode(c.raw_text) << "\t"
            << hex_encode(c.phonemes) << "\t"
            << join_marks(c.pre_marks) << "\t"
            << join_marks(c.post_marks) << "\n";
    }
    return oss.str();
}

bool mtmd_vedic_tts_is_compiled_prompt(const char * prompt, size_t len) {
    const size_t mlen = std::strlen(VEDIC_COMPILED_MAGIC);
    return prompt && len > mlen && std::memcmp(prompt, VEDIC_COMPILED_MAGIC, mlen) == 0 && prompt[mlen] == '\n';
}

bool mtmd_vedic_tts_decode_compiled_prompt(const std::string & compiled,
                                           std::vector<mtmd_vedic_tts_clause> & out_clauses) {
    out_clauses.clear();
    if (!mtmd_vedic_tts_is_compiled_prompt(compiled.data(), compiled.size())) {
        return false;
    }
    std::istringstream iss(compiled);
    std::string line;
    std::getline(iss, line); // header

    auto split_marks = [](const std::string & field) {
        std::vector<std::string> res;
        if (field == "-" || field.empty()) return res;
        size_t p = 0;
        while (p < field.size()) {
            const size_t cm = field.find(',', p);
            const std::string tok = (cm == std::string::npos) ? field.substr(p) : field.substr(p, cm - p);
            if (!tok.empty()) res.push_back(hex_decode(tok));
            if (cm == std::string::npos) break;
            p = cm + 1;
        }
        return res;
    };

    while (std::getline(iss, line)) {
        if (line.empty()) continue;
        std::vector<std::string> cols;
        size_t p = 0;
        while (p <= line.size()) {
            const size_t tb = line.find('\t', p);
            if (tb == std::string::npos) {
                cols.push_back(line.substr(p));
                break;
            }
            cols.push_back(line.substr(p, tb - p));
            p = tb + 1;
        }
        if (cols.size() < 18) continue;

        mtmd_vedic_tts_clause c;
        c.kind             = (mtmd_vedic_clause_kind) std::atoi(cols[0].c_str());
        c.rate_mul         = std::strtof(cols[1].c_str(), nullptr);
        c.pitch_shift_st   = std::strtof(cols[2].c_str(), nullptr);
        c.expr_gain        = std::strtof(cols[3].c_str(), nullptr);
        c.phrase_tilt_st   = std::strtof(cols[4].c_str(), nullptr);
        c.energy_offset_db = std::strtof(cols[5].c_str(), nullptr);
        c.uv_scale         = std::strtof(cols[6].c_str(), nullptr);
        c.noise_scale      = std::strtof(cols[7].c_str(), nullptr);
        c.emphasis_level   = std::atoi(cols[8].c_str());
        c.duration_ms      = std::atoi(cols[9].c_str());
        c.pause_after_ms   = std::atoi(cols[10].c_str());
        c.voice_spec       = hex_decode(cols[11]);
        c.lang             = hex_decode(cols[12]);
        c.style_name       = hex_decode(cols[13]);
        c.raw_text         = hex_decode(cols[14]);
        c.phonemes         = hex_decode(cols[15]);
        c.pre_marks        = split_marks(cols[16]);
        c.post_marks       = split_marks(cols[17]);
        out_clauses.push_back(std::move(c));
    }
    return true;
}

// ---------------------------------------------------------------------------
// OpenAI Voice Aliases, Multi-Voice Blending & 54-Voice Acoustic Manifold Cloner
// ---------------------------------------------------------------------------

static std::string find_loaded_voice_ci(const mtmd_context * mctx, const std::string & cand) {
    if (!mctx) return std::string();
    const std::string lc = to_lower_ascii(cand);
    for (int32_t i = 0; const char * vn = mtmd_gen_audio_voice_name(mctx, i); ++i) {
        if (to_lower_ascii(vn) == lc) return vn;
    }
    return std::string();
}

std::string mtmd_vedic_tts_map_voice_alias(const mtmd_context * mctx, const std::string & voice_spec) {
    const std::string v = trim_ws(voice_spec);
    if (v.empty()) {
        const char * first = mctx ? mtmd_gen_audio_voice_name(mctx, 0) : nullptr;
        return first ? std::string(first) : std::string("af_heart");
    }
    const std::string exact = find_loaded_voice_ci(mctx, v);
    if (!exact.empty()) return exact;

    const std::string lv = to_lower_ascii(v);
    struct voice_alias_entry {
        const char * alias;
        const char * cands[3];
    };
    static const voice_alias_entry alias_map[] = {
        { "alloy",               { "af_heart",   "af_bella",   "af_sarah"   } },
        { "nova",                { "af_bella",   "af_heart",   "af_nicole"  } },
        { "shimmer",             { "af_nicole",  "af_sky",     "af_heart"   } },
        { "coral",               { "af_sarah",   "af_nova",    "af_heart"   } },
        { "sage",                { "bf_emma",    "bf_isabella","af_heart"   } },
        { "echo",                { "am_michael", "am_adam",    "bm_george"  } },
        { "onyx",                { "am_adam",    "am_onyx",    "am_michael" } },
        { "fable",               { "bm_george",  "bm_fable",   "am_michael" } },
        { "ash",                 { "am_fenrir",  "am_eric",    "am_michael" } },
        { "ballad",              { "bm_lewis",   "bm_george",  "am_michael" } },
        { "verse",               { "am_puck",    "am_liam",    "am_michael" } },
        { "warm_narrator",       { "af_heart",   "bf_emma",    "af_bella"   } },
        { "british_storyteller", { "bm_george",  "bm_lewis",   "bf_emma"    } },
        { "calm_assistant",      { "bf_emma",    "af_nicole",  "af_heart"   } },
        { "energetic_host",      { "af_bella",   "am_puck",    "af_heart"   } },
    };

    for (const auto & entry : alias_map) {
        if (lv == entry.alias) {
            for (int k = 0; k < 3; ++k) {
                if (!mctx) return entry.cands[0];
                const std::string hit = find_loaded_voice_ci(mctx, entry.cands[k]);
                if (!hit.empty()) return hit;
            }
            const char * first = mctx ? mtmd_gen_audio_voice_name(mctx, 0) : nullptr;
            if (first) return first;
        }
    }
    return v;
}

static bool parse_blend_components(const mtmd_context * mctx,
                                   const std::string  & spec,
                                   std::vector<std::pair<std::string, float>> & out_parts) {
    out_parts.clear();
    size_t p = 0;
    float w_sum = 0.0f;
    while (p < spec.size()) {
        const size_t plus = spec.find('+', p);
        const std::string item = trim_ws(plus == std::string::npos ? spec.substr(p) : spec.substr(p, plus - p));
        if (!item.empty()) {
            const size_t col = item.find(':');
            std::string vname = trim_ws(col == std::string::npos ? item : item.substr(0, col));
            float w = 1.0f;
            if (col != std::string::npos) {
                w = std::max(0.0f, std::strtof(item.substr(col + 1).c_str(), nullptr));
            }
            const std::string resolved = mtmd_vedic_tts_map_voice_alias(mctx, vname);
            if (mctx && find_loaded_voice_ci(mctx, resolved).empty()) {
                return false;
            }
            if (w > 0.0f) {
                out_parts.emplace_back(resolved, w);
                w_sum += w;
            }
        }
        if (plus == std::string::npos) break;
        p = plus + 1;
    }
    if (out_parts.empty() || w_sum <= 0.0f) return false;
    for (auto & kv : out_parts) kv.second /= w_sum;
    return true;
}

bool mtmd_vedic_tts_validate_kokoro_voice_spec(const mtmd_context * mctx, const char * voice_spec) {
    if (!mctx || !voice_spec || voice_spec[0] == '\0') return false;
    std::vector<std::pair<std::string, float>> parts;
    return parse_blend_components(mctx, voice_spec, parts);
}

bool mtmd_vedic_tts_load_kokoro_voice_table(mtmd_context       * mctx,
                                            const std::string  & voice_spec,
                                            const std::string  & style_name,
                                            std::vector<float> & out_table) {
    if (!mctx) return false;
    std::vector<std::pair<std::string, float>> parts;
    if (!parse_blend_components(mctx, voice_spec, parts)) {
        const char * def_v = mtmd_gen_audio_voice_name(mctx, 0);
        if (!def_v || !parse_blend_components(mctx, def_v, parts)) return false;
    }

    constexpr size_t n_row = 256;
    out_table.clear();
    for (const auto & kv : parts) {
        const std::string tname = "voice." + kv.first;
        const size_t n_elem = mtmd_gen_audio_read_tensor(mctx, tname.c_str(), nullptr, 0);
        if (n_elem < n_row || n_elem % n_row != 0) return false;
        std::vector<float> cur(n_elem);
        if (mtmd_gen_audio_read_tensor(mctx, tname.c_str(), cur.data(), cur.size()) != n_elem) return false;
        if (out_table.empty()) {
            out_table.assign(n_elem, 0.0f);
        }
        const size_t n_min = std::min(out_table.size(), cur.size());
        for (size_t i = 0; i < n_min; ++i) {
            out_table[i] += kv.second * cur[i];
        }
    }

    // Split Style-Vector Steering: keep style_dec[0..127] (speaker vocal tract timbre) 100% locked,
    // while nudging ONLY style_pred[128..255] toward expressive or calm prosodic variance!
    const std::string st = to_lower_ascii(trim_ws(style_name));
    if (!st.empty() && st != "neutral" && st != "default") {
        float pred_gain = 1.0f;
        if (st == "lively" || st == "excited" || st == "angry") pred_gain = 1.14f;
        else if (st == "calm" || st == "sad" || st == "apologetic" || st == "whisper") pred_gain = 0.88f;
        else if (st == "firm") pred_gain = 1.06f;

        if (std::fabs(pred_gain - 1.0f) > 1e-3f) {
            const size_t n_rows = out_table.size() / n_row;
            for (size_t r = 0; r < n_rows; ++r) {
                float * pred = out_table.data() + r * n_row + 128;
                float mean = 0.0f;
                for (int j = 0; j < 128; ++j) mean += pred[j];
                mean /= 128.0f;
                for (int j = 0; j < 128; ++j) {
                    pred[j] = mean + pred_gain * (pred[j] - mean);
                }
            }
        }
    }
    return !out_table.empty();
}

bool mtmd_vedic_tts_clone_kokoro_voice(
        mtmd_context       * mctx,
        const float        * ref_pcm,
        size_t               n_samples,
        int32_t              sample_rate,
        std::vector<float> & out_voice_table,
        float              * out_target_f0_hz,
        std::string        * out_matched_summary) {
    if (!mctx || !ref_pcm || n_samples < 1600 || sample_rate <= 0) return false;

    // Extract reference speaker acoustic signature using Vedic Duplex Reflex / F0 & spectral tilt sensor
    vedic_duplex_reflex_state rst;
    vedic_duplex_reflex_init(&rst, sample_rate);
    const int32_t step = std::max(160, sample_rate / 50); // 20 ms frames

    std::vector<float> voiced_f0;
    double zcr_sum = 0.0, tilt_sum = 0.0;
    int voiced_cnt = 0;

    for (size_t off = 0; off + (size_t) step <= n_samples; off += (size_t) step) {
        vedic_user_affect aff{};
        vedic_duplex_reflex_step_f32(&rst, ref_pcm + off, step, false, &aff);
        if (aff.f0_hz >= 70.0f && aff.f0_hz <= 420.0f && aff.snr_db >= 6.0f) {
            voiced_f0.push_back(aff.f0_hz);
            int zc = 0;
            double e0 = 0.0, ed = 0.0;
            for (int i = 1; i < step; ++i) {
                const float a = ref_pcm[off + i], b = ref_pcm[off + i - 1];
                if ((a >= 0.0f) != (b >= 0.0f)) zc++;
                e0 += (double) a * (double) a;
                ed += (double) (a - b) * (double) (a - b);
            }
            zcr_sum  += (double) zc / (double) step;
            tilt_sum += std::sqrt((ed + 1e-12) / (e0 + 1e-12));
            voiced_cnt++;
        }
    }

    float median_f0 = 175.0f;
    if (!voiced_f0.empty()) {
        std::sort(voiced_f0.begin(), voiced_f0.end());
        median_f0 = voiced_f0[voiced_f0.size() / 2];
    }
    if (out_target_f0_hz) *out_target_f0_hz = median_f0;

    const float brightness = voiced_cnt > 0
        ? (float) (0.70 * (tilt_sum / voiced_cnt) + 0.30 * (zcr_sum / voiced_cnt))
        : 0.35f;
    const bool  prefer_male = (median_f0 < 162.0f);

    // Score every loaded Kokoro voice tensor in mmproj against the reference acoustic vector
    struct cand_t { std::string name; float score; std::vector<float> table; };
    std::vector<cand_t> cands;
    constexpr size_t n_row = 256;

    for (int32_t idx = 0; const char * vn = mtmd_gen_audio_voice_name(mctx, idx); ++idx) {
        const std::string vname(vn);
        const std::string tname = "voice." + vname;
        const size_t n_elem = mtmd_gen_audio_read_tensor(mctx, tname.c_str(), nullptr, 0);
        if (n_elem < n_row || n_elem % n_row != 0) continue;
        std::vector<float> tab(n_elem);
        if (mtmd_gen_audio_read_tensor(mctx, tname.c_str(), tab.data(), tab.size()) != n_elem) continue;

        // Gender match from Kokoro naming convention (*m_* = male, *f_* = female)
        const bool is_male_v = (vname.size() >= 3 && vname[2] == '_' && (vname[1] == 'm' || vname[1] == 'M'));
        const bool is_en_v   = (vname.size() >= 3 && vname[2] == '_' && (vname[0] == 'a' || vname[0] == 'b'));

        // Measure L2 energy & high-index spectral spread of middle row style_dec[0..127]
        const size_t mid_r = (n_elem / n_row) / 2;
        const float * sdec = tab.data() + mid_r * n_row;
        float e_lo = 0.0f, e_hi = 0.0f;
        for (int j = 0; j < 64; ++j)  e_lo += sdec[j] * sdec[j];
        for (int j = 64; j < 128; ++j) e_hi += sdec[j] * sdec[j];
        const float v_bright = e_hi / (e_lo + e_hi + 1e-6f);

        float dist = std::fabs(v_bright - std::min(0.8f, brightness)) * 2.0f;
        if (is_male_v != prefer_male) dist += 1.25f;
        if (!is_en_v)                 dist += 0.25f;

        cands.push_back({ vname, dist, std::move(tab) });
    }

    if (cands.empty()) return false;
    std::sort(cands.begin(), cands.end(), [](const cand_t & a, const cand_t & b) { return a.score < b.score; });

    // Softmax-weighted barycentric projection over Top-3 closest manifold basis voices!
    const size_t k_top = std::min<size_t>(3, cands.size());
    float w[3] = { 0.0f, 0.0f, 0.0f }, w_sum = 0.0f;
    for (size_t k = 0; k < k_top; ++k) {
        w[k] = std::exp(-2.5f * (cands[k].score - cands[0].score));
        w_sum += w[k];
    }
    out_voice_table.assign(cands[0].table.size(), 0.0f);
    std::ostringstream sum_ss;
    for (size_t k = 0; k < k_top; ++k) {
        w[k] /= w_sum;
        const size_t n_min = std::min(out_voice_table.size(), cands[k].table.size());
        for (size_t i = 0; i < n_min; ++i) {
            out_voice_table[i] += w[k] * cands[k].table[i];
        }
        if (k > 0) sum_ss << "+";
        char wb[32];
        std::snprintf(wb, sizeof(wb), "%s:%.2f", cands[k].name.c_str(), w[k]);
        sum_ss << wb;
    }
    if (out_matched_summary) {
        char fb[64];
        std::snprintf(fb, sizeof(fb), " (F0_lock=%.1fHz)", median_f0);
        *out_matched_summary = sum_ss.str() + fb;
    }
    return true;
}

// ---------------------------------------------------------------------------
// <mark> Timepoints & Syllable-Exact Word-Clock Ledger
// ---------------------------------------------------------------------------

void mtmd_vedic_tts_record_timeline(const std::vector<mtmd_vedic_mark_event> & marks,
                                    const std::vector<mtmd_vedic_word_span>  & words) {
    std::lock_guard<std::mutex> lk(g_timeline_mtx);
    g_last_marks = marks;
    g_last_words = words;
}

std::vector<mtmd_vedic_mark_event> mtmd_vedic_tts_get_last_marks() {
    std::lock_guard<std::mutex> lk(g_timeline_mtx);
    return g_last_marks;
}

std::vector<mtmd_vedic_word_span> mtmd_vedic_tts_get_last_words() {
    std::lock_guard<std::mutex> lk(g_timeline_mtx);
    return g_last_words;
}

size_t mtmd_vedic_tts_spoken_char_offset_at_ms(const std::vector<mtmd_vedic_word_span> & words,
                                               double                                    heard_ms) {
    if (words.empty() || heard_ms <= 0.0) return 0;
    size_t best_end = 0;
    for (const auto & w : words) {
        // Count a word as heard once at least 45% of its acoustic duration has played
        const double mid_ms = w.start_ms + 0.45 * std::max(0.0, w.end_ms - w.start_ms);
        if (heard_ms >= mid_ms) {
            best_end = std::max(best_end, w.char_end);
        } else {
            break;
        }
    }
    return best_end;
}
