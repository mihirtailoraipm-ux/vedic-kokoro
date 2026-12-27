#ifndef MTMD_VEDIC_TTS_H
#define MTMD_VEDIC_TTS_H

#include "mtmd.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

//
// Phase 1.5 / 1.6: Zero-Dependency C++17 Vedic-Kokoro Intelligence Layer
//   1. Google Cloud SSML + Inline Acting Tag Parser (<speak>, <prosody>, <emphasis>, <break>,
//      <phoneme>, <sub>, <say-as>, <voice>, <lang>, <mark>, <google:style>, [excited], [whisper],
//      [calm], [empathetic], [firm], [sad], [breath], [sigh], [chuckle], [pause], [speaker:...])
//   2. Pure-C++ Deterministic Text Normalizer ($42.50, 99.5%, 3:30pm, 2026-12-27, Dr., ordinals, URLs)
//   3. Zero-Python Multilingual Phonetic G2P (Hindi Devanagari Panini/Shiksha, Spanish, Italian,
//      Portuguese, French, X-SAMPA, textbook IPA -> Kokoro 114-symbol IPA vocab, + English fallback)
//   4. OpenAI /v1/audio/speech Voice Aliases (alloy, nova, echo, onyx, fable, shimmer, coral, sage, ash),
//      Perceptual Voice Presets, Multi-Voice Blending (af_heart:0.7+bf_emma:0.3), & Zero-Weight
//      54-Voice Acoustic Manifold Speaker Cloning (--tts-speaker-file ref.wav + Nikhilam F0 lock)
//   5. Exact 25ms-Frame <mark> Timepoints & Word-Clock Ledger for Syllable-Exact Duplex Barge-In Rollback
//

enum mtmd_vedic_clause_kind {
    MTMD_VEDIC_CLAUSE_SPEECH  = 0,
    MTMD_VEDIC_CLAUSE_SILENCE = 1,
    MTMD_VEDIC_CLAUSE_BREATH  = 2,
    MTMD_VEDIC_CLAUSE_SIGH    = 3,
    MTMD_VEDIC_CLAUSE_CHUCKLE = 4,
    MTMD_VEDIC_CLAUSE_BLEEP   = 5,
};

struct mtmd_vedic_mark_event {
    std::string name;
    double      time_ms = 0.0;
};

struct mtmd_vedic_word_span {
    std::string word;
    size_t      char_begin = 0;
    size_t      char_end   = 0;
    double      start_ms   = 0.0;
    double      end_ms     = 0.0;
};

struct mtmd_vedic_tts_clause {
    mtmd_vedic_clause_kind kind = MTMD_VEDIC_CLAUSE_SPEECH;

    std::string raw_text;          // original/unnormalized text of this clause
    std::string normalized_text;   // clean spoken-form words
    std::string phonemes;          // compiled Kokoro IPA string
    bool        is_raw_ipa = false;

    std::string voice_spec;        // e.g. "af_heart", "nova", "af_heart:0.7+bf_emma:0.3"
    std::string lang;              // e.g. "en-us", "en-gb", "es", "hi", "it", "pt", "fr"
    std::string style_name;        // e.g. "lively", "calm", "empathetic", "firm", "apologetic", "whisper"

    // 4-knob neural-latent prosody controls
    float rate_mul          = 1.0f;
    float pitch_shift_st    = 0.0f;
    float expr_gain         = 1.0f;
    float phrase_tilt_st    = 0.0f;
    float energy_offset_db  = 0.0f;
    float uv_scale          = 1.0f;
    float noise_scale       = 1.0f;
    int   emphasis_level    = 0;   // 0=none, 1=moderate, 2=strong, -1=reduced

    int32_t duration_ms     = 0;   // used for SILENCE, BREATH, SIGH, CHUCKLE, BLEEP
    int32_t pause_after_ms  = 0;   // trailing break after speech clause

    std::vector<std::string> pre_marks;  // <mark> tags firing before this clause
    std::vector<std::string> post_marks; // <mark> tags firing after this clause
};

// Callback used for English text-to-phoneme rendering via the model's embedded dictionary/template
using mtmd_vedic_en_phonemize_fn = std::function<std::string(const std::string & clean_en_text,
                                                             const std::string & lang,
                                                             const std::string & voice)>;

// Returns true if input contains SSML (<speak> or known SSML tags), inline acting tags ([excited], [whisper], ...),
// multi-speaker tags (<|speaker:0|>), or unnormalized tokens ($42, numbers, dates, Devanagari) that benefit from Vedic compilation.
MTMD_API bool mtmd_vedic_tts_needs_compile(const std::string & text, const std::string & lang, const std::string & voice);

// Deterministic pure-C++ text normalizer (currencies, numbers, dates, times, ordinals, fractions, abbreviations, markdown, URLs)
MTMD_API std::string mtmd_vedic_tts_normalize_text(const std::string & text, const std::string & lang = "en-us");

// Convert textbook IPA / X-SAMPA / multilingual raw text into Kokoro's exact 114-token IPA symbols
MTMD_API std::string mtmd_vedic_tts_normalize_ipa_for_kokoro(const std::string & ipa);
MTMD_API std::string mtmd_vedic_tts_xsampa_to_kokoro_ipa(const std::string & xsampa);
MTMD_API std::string mtmd_vedic_tts_phonemize_multilingual(const mtmd_context * mctx,
                                                           const std::string  & clean_text,
                                                           const std::string  & lang);

// Parse raw text / Google Cloud SSML / inline [acting] tags into structured prosodic clauses
MTMD_API std::vector<mtmd_vedic_tts_clause> mtmd_vedic_tts_parse_script(
        const std::string & input,
        const std::string & default_voice = "af_heart",
        const std::string & default_lang  = "en-us");

// Compile raw text / SSML / inline tags into a VEDIC_KOKORO_V1 envelope consumed by kokoro_gen_audio_pipeline
MTMD_API std::string mtmd_vedic_tts_compile_kokoro_prompt(
        const mtmd_context               * mctx,
        const std::string                & raw_input,
        const std::string                & default_lang,
        const std::string                & default_voice,
        const mtmd_vedic_en_phonemize_fn & en_template_fn = nullptr);

// Decode a VEDIC_KOKORO_V1 envelope back into clauses (returns false if prompt is plain phonemes)
MTMD_API bool mtmd_vedic_tts_is_compiled_prompt(const char * prompt, size_t len);
MTMD_API bool mtmd_vedic_tts_decode_compiled_prompt(const std::string & compiled,
                                                    std::vector<mtmd_vedic_tts_clause> & out_clauses);

// Validate and resolve Kokoro voice names, OpenAI aliases (alloy, nova, echo, onyx, ...), presets, and A:w1+B:w2 blends
MTMD_API std::string mtmd_vedic_tts_map_voice_alias(const mtmd_context * mctx, const std::string & voice_spec);
MTMD_API bool        mtmd_vedic_tts_validate_kokoro_voice_spec(const mtmd_context * mctx, const char * voice_spec);
MTMD_API bool        mtmd_vedic_tts_load_kokoro_voice_table(mtmd_context       * mctx,
                                                            const std::string  & voice_spec,
                                                            const std::string  & style_name,
                                                            std::vector<float> & out_table);

// Zero-weight 54-voice acoustic manifold speaker cloning from raw mono F32 PCM + Nikhilam F0 base lock!
MTMD_API bool mtmd_vedic_tts_clone_kokoro_voice(
        mtmd_context       * mctx,
        const float        * ref_pcm,
        size_t               n_samples,
        int32_t              sample_rate,
        std::vector<float> & out_voice_table,
        float              * out_target_f0_hz,
        std::string        * out_matched_summary = nullptr);

// Thread-local / per-utterance <mark> timepoints & spoken word-clock ledger (for /tts JSON & duplex KV rollback)
MTMD_API void mtmd_vedic_tts_record_timeline(const std::vector<mtmd_vedic_mark_event> & marks,
                                             const std::vector<mtmd_vedic_word_span>  & words);
MTMD_API std::vector<mtmd_vedic_mark_event> mtmd_vedic_tts_get_last_marks();
MTMD_API std::vector<mtmd_vedic_word_span>  mtmd_vedic_tts_get_last_words();

// Given playback elapsed milliseconds on barge-in, return byte prefix of spoken assistant text actually heard!
MTMD_API size_t mtmd_vedic_tts_spoken_char_offset_at_ms(const std::vector<mtmd_vedic_word_span> & words,
                                                        double                                    heard_ms);

#endif // MTMD_VEDIC_TTS_H
