//
// test-vedic-tts-ssml.cpp -- Exhaustive Verification of Google Cloud SSML, Inline Acting Tags,
// Pure-C++ Text Normalizer, Panini/Shiksha Multilingual G2P, Voice Aliases, and Word-Clock Rollback
//

#include "mtmd-vedic-tts.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static bool test_text_normalizer() {
    const std::string norm = mtmd_vedic_tts_normalize_text(
        "Dr. Patel paid $42.50 on 2026-12-27 at 3:30pm for 3/4 GiB running 99.5% faster in C++ (1st place)!");
    std::printf("[test-vedic-tts-ssml] Normalized: \"%s\"\n", norm.c_str());

    return norm.find("Doctor Patel") != std::string::npos &&
           norm.find("forty two dollars and fifty cents") != std::string::npos &&
           norm.find("December twenty seventh, twenty twenty six") != std::string::npos &&
           norm.find("three thirty P M") != std::string::npos &&
           norm.find("three quarters") != std::string::npos &&
           norm.find("gigabytes") != std::string::npos &&
           norm.find("ninety nine point five percent") != std::string::npos &&
           norm.find("C plus plus") != std::string::npos &&
           norm.find("first place") != std::string::npos;
}

static bool test_panini_hindi_and_romance_g2p_and_xsampa() {
    // "नमस्ते भारत" -> n ə m ə s t eː   bʰ ɑː ɾ ə t (word-final schwa deleted, script ɡ U+0261 used, no ASCII 'g')
    const std::string hi_ipa = mtmd_vedic_tts_phonemize_multilingual(nullptr, "\xe0\xa4\xa8\xe0\xa4\xae\xe0\xa4\xb8\xe0\xa5\x8d\xe0\xa4\xa4\xe0\xa5\x87 \xe0\xa4\xad\xe0\xa4\xbe\xe0\xa4\xb0\xe0\xa4\xa4।", "hi");
    std::printf("[test-vedic-tts-ssml] Hindi IPA: \"%s\"\n", hi_ipa.c_str());
    if (hi_ipa.find("n\xc9\x99m\xc9\x99ste\xcb\x90") == std::string::npos) return false;
    if (hi_ipa.find("b\xca\xb0\xc9\x91\xcb\x90\xc9\xbe\xc9\x99t.") == std::string::npos) return false;

    // Spanish "Hola niño, ¿cómo estás?" -> preserves punctuation, ñ -> ɲ, silent h
    const std::string es_ipa = mtmd_vedic_tts_phonemize_multilingual(nullptr, "Hola ni\xc3\xb1o!", "es");
    std::printf("[test-vedic-tts-ssml] Spanish IPA: \"%s\"\n", es_ipa.c_str());
    if (es_ipa.find("ola") == std::string::npos || es_ipa.find("\xc9\xb2") == std::string::npos) return false;

    // X-SAMPA -> Kokoro 114-token IPA (must map ASCII 'g' -> U+0261 '\xc9\xa1' and 'tS' -> '\xca\xa7'!)
    const std::string xs_ipa = mtmd_vedic_tts_xsampa_to_kokoro_ipa("\"gUd tS@Uk");
    if (xs_ipa.find('g') != std::string::npos) return false; // ASCII 'g' forbidden!
    if (xs_ipa.find("\xc9\xa1") == std::string::npos || xs_ipa.find("\xca\xa7") == std::string::npos) return false;
    return true;
}

static bool test_google_ssml_and_inline_acting_compile_roundtrip() {
    const std::string script =
        "<speak>"
        "<mark name=\"intro\"/>"
        "<google:style name=\"lively\">Welcome to <sub alias=\"Vedic Llama\">v-llama</sub>!</google:style>"
        "<break time=\"350ms\"/>"
        "<voice name=\"echo\"><prosody rate=\"slow\" pitch=\"-2st\" volume=\"+3dB\">"
        "Cost is <say-as interpret-as=\"ordinal\">1</say-as> item at $5."
        "</prosody></voice>"
        "[breath] [whisper] Secret whisper mode. [sigh] [chuckle] <mark name=\"done\"/>"
        "</speak>";

    const std::string compiled = mtmd_vedic_tts_compile_kokoro_prompt(nullptr, script, "en-us", "alloy", nullptr);
    if (!mtmd_vedic_tts_is_compiled_prompt(compiled.data(), compiled.size())) return false;

    std::vector<mtmd_vedic_tts_clause> clauses;
    if (!mtmd_vedic_tts_decode_compiled_prompt(compiled, clauses)) return false;

    std::printf("[test-vedic-tts-ssml] Decoded %zu prosodic clauses from SSML + inline tags\n", clauses.size());
    if (clauses.size() < 6) return false;

    // Clause 0: lively style + <mark name="intro"/> + 350ms break
    if (clauses[0].pre_marks.empty() || clauses[0].pre_marks[0] != "intro") return false;
    if (clauses[0].style_name != "lively" || clauses[0].expr_gain < 1.2f || clauses[0].pause_after_ms != 350) return false;

    // Clause 1: <voice name="echo">, rate="slow" (0.82), pitch="-2st", volume="+3dB"
    if (clauses[1].voice_spec != "echo" || std::fabs(clauses[1].pitch_shift_st - (-2.0f)) > 0.05f ||
        std::fabs(clauses[1].energy_offset_db - 3.0f) > 0.05f) return false;

    // Verify [breath], [whisper] (uv_scale ~= 0.14), [sigh], [chuckle], and final <mark name="done"/>
    bool saw_breath = false, saw_whisper = false, saw_sigh = false, saw_chuckle = false, saw_done = false;
    for (const auto & c : clauses) {
        if (c.kind == MTMD_VEDIC_CLAUSE_BREATH)  saw_breath  = true;
        if (c.kind == MTMD_VEDIC_CLAUSE_SIGH)    saw_sigh    = true;
        if (c.kind == MTMD_VEDIC_CLAUSE_CHUCKLE) saw_chuckle = true;
        if (c.kind == MTMD_VEDIC_CLAUSE_SPEECH && c.uv_scale < 0.25f) saw_whisper = true;
        for (const auto & m : c.post_marks) if (m == "done") saw_done = true;
        for (const auto & m : c.pre_marks)  if (m == "done") saw_done = true;
    }
    if (!saw_breath || !saw_whisper || !saw_sigh || !saw_chuckle || !saw_done) return false;

    // OpenAI alias mapping check
    if (mtmd_vedic_tts_map_voice_alias(nullptr, "nova") != "af_bella") return false;
    if (mtmd_vedic_tts_map_voice_alias(nullptr, "echo") != "am_michael") return false;

    // Syllable-exact barge-in word-clock rollback check
    std::vector<mtmd_vedic_word_span> words = {
        { "Hello", 0,  5,   0.0,  250.0 },
        { "there", 6,  11,  250.0, 500.0 },
        { "my",    12, 14,  500.0, 650.0 },
        { "friend",15, 21,  650.0, 980.0 },
    };
    // Barge-in at 410 ms -> user heard "Hello there", NOT "my friend"!
    const size_t cut_off = mtmd_vedic_tts_spoken_char_offset_at_ms(words, 410.0);
    if (cut_off != 11) return false;

    return true;
}

int main() {
    if (!test_text_normalizer())                                return 1;
    if (!test_panini_hindi_and_romance_g2p_and_xsampa())        return 1;
    if (!test_google_ssml_and_inline_acting_compile_roundtrip())return 1;
    std::printf("[test-vedic-tts-ssml] ALL SSML, ACTING, G2P, ALIAS & WORD-CLOCK TESTS PASSED!\n");
    return 0;
}
