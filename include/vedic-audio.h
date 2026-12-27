#pragma once

//
// vedic-audio.h -- Vedic-Kokoro TTS & Vedic-Duplex Realtime Voice Primitives
//
// Hard Execution Dependency: Requires vedic-llama.cpp (https://github.com/mihirtailoraipm-ux/vedic-llama.cpp)
// compiled with -DGGML_VEDIC=ON for GGML_TYPE_VQ3_H, GGML_TYPE_VQ2_H, GGML_TYPE_KV_NQ4_H, and ggml-vedic runtime.
//

#include "ggml.h"
#include "ggml-vedic.h"

#ifndef GGML_USE_VEDIC
#error "Vedic-Kokoro requires vedic-llama.cpp built with -DGGML_VEDIC=ON (https://github.com/mihirtailoraipm-ux/vedic-llama.cpp)."
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Runtime execution gate: verifies the linked libggml comes from vedic-llama.cpp
// with native VQ3_H, VQ2_H, and KV_NQ4_H support registered.
GGML_API int vedic_kokoro_verify_vedic_llama_runtime(void);

// Fast minimax / Pade-(3,3) audio elementary functions (< 2e-6 error, IEEE-safe)
GGML_API void  vedic_sincos_fast_f32 (float theta, float * cos_out, float * sin_out);
GGML_API float vedic_exp_fast_f32    (float x);
GGML_API float vedic_tanh_fast_f32   (float x);
GGML_API float vedic_sigmoid_fast_f32(float x);

// Baudhayana Angle-Addition 9-Harmonic SineGen for Kokoro-82M (24 kHz, UPS=300, H=9)
GGML_API void vedic_kokoro_sinegen_f32(
        const float * GGML_RESTRICT f0,
        int32_t                     n_f0,
        int32_t                     ups,
        int32_t                     n_harm,
        float                       sample_rate,
        const float * GGML_RESTRICT lin_w,
        float                       lin_b,
        const float * GGML_RESTRICT uv_scale_opt,
        const float * GGML_RESTRICT noise_scale_opt,
        const float * GGML_RESTRICT noise_unit,
        uint64_t                    rng_seed,
        float       * GGML_RESTRICT dst_wav);

// Sankalana-Vyavakalanabhyam Good-Thomas CRT 4x5 Prime-Factor 20-Point Real STFT & iSTFT
GGML_API int32_t vedic_kokoro_stft20_f32(
        const float * GGML_RESTRICT wav,
        int64_t                     n_wav,
        float       * GGML_RESTRICT dst_har);

GGML_API int64_t vedic_kokoro_istft20_f32(
        const float * GGML_RESTRICT spec,
        int32_t                     n_frames,
        float       * GGML_RESTRICT dst_audio);

// Fused Dvandvayoga Snake Activation: y[c, t] = x[c, t] + sin^2(alpha[c] * x[c, t]) / alpha[c]
GGML_API void vedic_snake_rows_f32(
        const float * GGML_RESTRICT x,
        const float * GGML_RESTRICT alpha,
        float       * GGML_RESTRICT dst,
        int64_t                     n_t,
        int64_t                     ch_begin,
        int64_t                     ch_end);

// 4-Row Simultaneous SIMD GEMV & BiLSTM Layer
GGML_API void vedic_gemv_rows_f32(
        const float * GGML_RESTRICT W,
        const float * GGML_RESTRICT x,
        const float * GGML_RESTRICT bias_opt,
        int32_t                     n_out,
        int32_t                     n_in,
        float       * GGML_RESTRICT y);

GGML_API void vedic_bilstm_layer_f32(
        const float * GGML_RESTRICT x,
        int32_t                     n_t,
        int32_t                     n_in,
        int32_t                     n_hidden_half,
        const float * GGML_RESTRICT w_ih_fwd,
        const float * GGML_RESTRICT w_hh_fwd,
        const float * GGML_RESTRICT bias_fwd,
        const float * GGML_RESTRICT w_ih_rev,
        const float * GGML_RESTRICT w_hh_rev,
        const float * GGML_RESTRICT bias_rev,
        float       * GGML_RESTRICT y_out);

// Nikhilam Base-Offset Formant-Preserving F0 Contour Shaper
GGML_API void vedic_nikhilam_f0_shape_f32(
        float * GGML_RESTRICT f0,
        int32_t               n_f0,
        float                 shift_st,
        float                 expr_gain,
        float                 phrase_tilt_st,
        float                 target_f0_base_hz);

// Studio Audio Mastering: 24kHz -> 48kHz 16-tap polyphase upsampler + sibilant air, LUFS, crossfade, gain ramp
GGML_API int64_t vedic_audio_upsample_24k_to_48k_air_f32(
        const float * GGML_RESTRICT src_24k,
        int64_t                     n_in,
        float                       air_amount,
        float       * GGML_RESTRICT dst_48k);

GGML_API float vedic_audio_lufs_measure_f32(
        const float * GGML_RESTRICT pcm,
        int64_t                     n_samples,
        int32_t                     sample_rate);

GGML_API void vedic_audio_lufs_normalize_f32(
        float * GGML_RESTRICT pcm,
        int64_t               n_samples,
        int32_t               sample_rate,
        float                 target_lufs);

GGML_API int64_t vedic_audio_crossfade_append_f32(
        float       * GGML_RESTRICT dst,
        int64_t                     n_dst,
        const float * GGML_RESTRICT next_seg,
        int64_t                     n_next,
        int32_t                     xfade_samples);

GGML_API void vedic_audio_apply_gain_ramp_f32(
        float * GGML_RESTRICT pcm,
        int64_t               n_samples,
        float                 gain_start,
        float                 gain_end);

// 0 MB Sub-20ms Vedic Duplex Spinal Reflex Sensor (VAD + 2-Stage Barge-In + Backchannel + User Affect)
enum vedic_duplex_action {
    VEDIC_DUPLEX_ACTION_NONE            = 0,
    VEDIC_DUPLEX_ACTION_SOFT_DUCK       = 1,
    VEDIC_DUPLEX_ACTION_RESTORE_GAIN    = 2,
    VEDIC_DUPLEX_ACTION_BARGE_IN_CUT    = 3,
    VEDIC_DUPLEX_ACTION_BACKCHANNEL_CUE = 4,
    VEDIC_DUPLEX_ACTION_USER_TURN_END   = 5,
};

enum vedic_user_affect_tone {
    VEDIC_AFFECT_NEUTRAL    = 0,
    VEDIC_AFFECT_LIVELY     = 1,
    VEDIC_AFFECT_CALM       = 2,
    VEDIC_AFFECT_EMPATHETIC = 3,
    VEDIC_AFFECT_FIRM       = 4,
};

typedef struct {
    float                       f0_hz;
    float                       pitch_slope_st_per_s;
    float                       energy_db;
    float                       snr_db;
    float                       syllable_rate_hz;
    enum vedic_user_affect_tone recommended_reply_tone;
} vedic_user_affect;

typedef struct {
    int32_t sample_rate;
    float   noise_floor_db;
    float   prev_f0_hz;
    float   ema_f0_hz;
    float   ema_energy_db;
    float   ema_pitch_slope;
    int32_t active_voice_ms;
    int32_t silence_ms;
    int32_t turn_voice_ms;
    int32_t onset_count;
    int32_t prev_voiced;
    int32_t soft_duck_active;
    int32_t backchannel_cooldown_ms;
} vedic_duplex_reflex_state;

GGML_API void vedic_duplex_reflex_init(
        vedic_duplex_reflex_state * st,
        int32_t                     sample_rate);

GGML_API enum vedic_duplex_action vedic_duplex_reflex_step_f32(
        vedic_duplex_reflex_state * GGML_RESTRICT st,
        const float               * GGML_RESTRICT mic_pcm,
        int32_t                                   n_samples,
        bool                                      assistant_speaking,
        vedic_user_affect         * GGML_RESTRICT affect_out);

// Select recommended GGML type for --vedic-preset tts-edge (returns GGML_TYPE_COUNT when tensor must stay F16/F32)
GGML_API enum ggml_type vedic_kokoro_tts_edge_select_type(
        const char * tensor_name,
        int64_t      ne0,
        int64_t      ne1);

#ifdef __cplusplus
}
#endif
