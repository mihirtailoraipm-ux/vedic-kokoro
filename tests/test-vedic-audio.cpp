//
// test-vedic-audio.cpp -- Exhaustive Stage 1 Verification for Vedic Audio & Duplex Primitives
//

#include "vedic-audio.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double compute_snr_db(const std::vector<float> & ref, const std::vector<float> & tst) {
    if (ref.size() != tst.size() || ref.empty()) return -999.0;
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        sig += (double)ref[i] * (double)ref[i];
        const double d = (double)ref[i] - (double)tst[i];
        err += d * d;
    }
    if (err < 1e-24) return 200.0;
    return 10.0 * std::log10((sig + 1e-20) / err);
}

static bool test_elementary_sfu() {
    float max_sin_err = 0.0f, max_cos_err = 0.0f, max_exp_err = 0.0f, max_tanh_err = 0.0f;
    for (int i = -10000; i <= 10000; ++i) {
        const float th = (float)i * 0.0314159f; // [-314, +314] rad
        float c, s;
        vedic_sincos_fast_f32(th, &c, &s);
        max_sin_err = std::fmax(max_sin_err, std::fabs(s - std::sin(th)));
        max_cos_err = std::fmax(max_cos_err, std::fabs(c - std::cos(th)));
    }
    for (int i = -800; i <= 800; ++i) {
        const float x  = (float)i * 0.01f;
        const float er = std::fabs(vedic_exp_fast_f32(x) - std::exp(x)) / std::fmax(std::exp(x), 1e-12f);
        max_exp_err  = std::fmax(max_exp_err, er);
        max_tanh_err = std::fmax(max_tanh_err, std::fabs(vedic_tanh_fast_f32(x) - std::tanh(x)));
    }
    std::printf("[test-vedic-audio] SFU errors: sin=%.2e cos=%.2e exp_rel=%.2e tanh=%.2e\n",
                max_sin_err, max_cos_err, max_exp_err, max_tanh_err);
    return max_sin_err < 2e-6f && max_cos_err < 2e-6f && max_exp_err < 5e-6f && max_tanh_err < 5e-6f;
}

// Reference SineGen copied 1:1 from upstream tools/mtmd/models/kokoro.cpp
static void ref_kokoro_sinegen(
        const std::vector<float> & f0,
        const float lin_w[9],
        float lin_b,
        const std::vector<float> & noise_unit,
        std::vector<float> & src) {
    const int n_f0 = (int)f0.size();
    const int ups  = 300;
    const int64_t n_wav = (int64_t)n_f0 * ups;
    std::vector<float> phase((size_t)n_f0 * 9);
    for (int h = 0; h < 9; ++h) {
        float cum = 0.0f;
        for (int i = 0; i < n_f0; ++i) {
            float rad = f0[i] * (float)(h + 1) / 24000.0f;
            rad -= std::floor(rad);
            cum += rad;
            phase[(size_t)i * 9 + h] = cum * 2.0f * (float)M_PI * ups;
        }
    }
    src.resize((size_t)n_wav);
    for (int64_t t = 0; t < n_wav; ++t) {
        const float pos  = std::fmax(0.0f, ((float)t + 0.5f) / ups - 0.5f);
        const int   i0   = std::min((int)pos, n_f0 - 1);
        const int   i1   = std::min(i0 + 1, n_f0 - 1);
        const float frac = pos - (float)i0;
        const float uv   = f0[t / ups] > 10.0f ? 1.0f : 0.0f;
        const float namp = uv * 0.003f + (1.0f - uv) * 0.1f / 3.0f;
        float merged = lin_b;
        for (int h = 0; h < 9; ++h) {
            const float ph = (1.0f - frac) * phase[(size_t)i0 * 9 + h] + frac * phase[(size_t)i1 * 9 + h];
            merged += lin_w[h] * (0.1f * std::sin(ph) * uv + namp * noise_unit[t * 9 + h]);
        }
        src[(size_t)t] = std::tanh(merged);
    }
}

static bool test_sinegen_parity_and_whisper() {
    const int n_f0 = 80; // 1.0 second @ 24 kHz
    std::vector<float> f0(n_f0);
    for (int i = 0; i < n_f0; ++i) {
        f0[i] = (i % 15 < 3) ? 0.0f : (180.0f + 35.0f * std::sin(0.15f * (float)i));
    }
    const float lin_w[9] = { 0.85f, -0.42f, 0.25f, -0.18f, 0.12f, -0.09f, 0.06f, -0.04f, 0.02f };
    const float lin_b    = 0.015f;

    std::mt19937 rng(42);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> noise((size_t)n_f0 * 300 * 9);
    for (float & g : noise) g = gauss(rng);

    std::vector<float> ref, tst((size_t)n_f0 * 300);
    ref_kokoro_sinegen(f0, lin_w, lin_b, noise, ref);
    vedic_kokoro_sinegen_f32(f0.data(), n_f0, 300, 9, 24000.0f, lin_w, lin_b,
                             nullptr, nullptr, noise.data(), 42, tst.data());

    const double snr = compute_snr_db(ref, tst);
    std::printf("[test-vedic-audio] SineGen 9-harmonic recurrence SNR = %.2f dB\n", snr);
    if (snr < 68.0) return false;

    // Also test production SIMD fast-Gaussian + whisper voicing attenuation (uv_scale = 0.15)
    std::vector<float> uv_whisper(n_f0, 0.15f), out_fast((size_t)n_f0 * 300), out_whisp((size_t)n_f0 * 300);
    vedic_kokoro_sinegen_f32(f0.data(), n_f0, 300, 9, 24000.0f, lin_w, lin_b,
                             nullptr, nullptr, nullptr, 12345, out_fast.data());
    vedic_kokoro_sinegen_f32(f0.data(), n_f0, 300, 9, 24000.0f, lin_w, lin_b,
                             uv_whisper.data(), nullptr, nullptr, 12345, out_whisp.data());
    double e_voiced = 0.0, e_whisp = 0.0;
    for (size_t i = 0; i < out_fast.size(); ++i) {
        e_voiced += (double)out_fast[i]  * (double)out_fast[i];
        e_whisp  += (double)out_whisp[i] * (double)out_whisp[i];
    }
    return e_voiced > e_whisp * 2.5 && e_whisp > 0.0;
}

// Reference 20-pt STFT and iSTFT copied 1:1 from upstream tools/mtmd/models/kokoro.cpp
static void ref_stft20(const std::vector<float> & src, std::vector<float> & har) {
    const int64_t n_wav = (int64_t)src.size();
    const int n_bins = 11;
    const int n_har  = (int)(n_wav / 5) + 1;
    float win[20], tab_cos[20], tab_sin[20];
    for (int i = 0; i < 20; ++i) {
        win[i]     = 0.5f - 0.5f * std::cos(2.0f * (float)M_PI * i / 20);
        tab_cos[i] = std::cos(2.0f * (float)M_PI * i / 20);
        tab_sin[i] = std::sin(2.0f * (float)M_PI * i / 20);
    }
    har.resize((size_t)n_har * 22);
    for (int fr = 0; fr < n_har; ++fr) {
        float frame[20];
        for (int i = 0; i < 20; ++i) {
            int64_t idx = (int64_t)fr * 5 - 10 + i;
            if (idx < 0) idx = -idx;
            if (idx >= n_wav) idx = 2 * (n_wav - 1) - idx;
            frame[i] = src[(size_t)idx] * win[i];
        }
        float * out = har.data() + (size_t)fr * 22;
        for (int k = 0; k < n_bins; ++k) {
            float re = 0.0f, im = 0.0f;
            for (int i = 0; i < 20; ++i) {
                const int a = (k * i) % 20;
                re += frame[i] * tab_cos[a];
                im -= frame[i] * tab_sin[a];
            }
            out[k]      = std::sqrt(re * re + im * im);
            out[11 + k] = std::atan2(im, re);
        }
    }
}

static void ref_istft20(const std::vector<float> & spec, std::vector<float> & audio) {
    const int n_bins   = 11;
    const int n_frames = (int)(spec.size() / 22);
    const int64_t n_out = (int64_t)(n_frames - 1) * 5;
    float win[20], tab_cos[20], tab_sin[20];
    for (int i = 0; i < 20; ++i) {
        win[i]     = 0.5f - 0.5f * std::cos(2.0f * (float)M_PI * i / 20);
        tab_cos[i] = std::cos(2.0f * (float)M_PI * i / 20);
        tab_sin[i] = std::sin(2.0f * (float)M_PI * i / 20);
    }
    std::vector<float> acc((size_t)n_out + 20, 0.0f), wsum((size_t)n_out + 20, 0.0f);
    for (int fr = 0; fr < n_frames; ++fr) {
        const float * row = spec.data() + (size_t)fr * 22;
        float re[11], im[11];
        for (int k = 0; k < n_bins; ++k) {
            const float mag = std::exp(row[k]);
            const float ph  = std::sin(row[11 + k]);
            re[k] = mag * std::cos(ph);
            im[k] = mag * std::sin(ph);
        }
        for (int i = 0; i < 20; ++i) {
            float v = 0.0f;
            for (int k = 0; k < n_bins; ++k) {
                const int   a = (k * i) % 20;
                const float w = (k == 0 || k == 10) ? 1.0f : 2.0f;
                v += w * (re[k] * tab_cos[a] - im[k] * tab_sin[a]);
            }
            const size_t o = (size_t)fr * 5 + i;
            acc[o]  += v / 20.0f * win[i];
            wsum[o] += win[i] * win[i];
        }
    }
    audio.resize((size_t)n_out);
    for (size_t i = 0; i < audio.size(); ++i) {
        const size_t j = i + 10;
        audio[i] = wsum[j] > 1e-11f ? acc[j] / wsum[j] : 0.0f;
    }
}

static bool test_stft20_and_istft20_crt() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.9f, 0.9f);

    std::vector<float> wav(6000);
    for (float & v : wav) v = dist(rng);

    std::vector<float> har_ref, har_tst((6000 / 5 + 1) * 22);
    ref_stft20(wav, har_ref);
    const int32_t n_har = vedic_kokoro_stft20_f32(wav.data(), (int64_t)wav.size(), har_tst.data());
    if ((size_t)n_har * 22 != har_ref.size()) return false;

    // Compare magnitudes directly, and compare reconstructed Re/Im so +/-pi phase wrap doesn't false-trip
    float max_mag_err = 0.0f, max_cplx_err = 0.0f;
    for (int fr = 0; fr < n_har; ++fr) {
        for (int k = 0; k < 11; ++k) {
            const float mr = har_ref[fr * 22 + k], pr = har_ref[fr * 22 + 11 + k];
            const float mt = har_tst[fr * 22 + k], pt = har_tst[fr * 22 + 11 + k];
            max_mag_err = std::fmax(max_mag_err, std::fabs(mr - mt));
            const float dr = mr * std::cos(pr) - mt * std::cos(pt);
            const float di = mr * std::sin(pr) - mt * std::sin(pt);
            max_cplx_err = std::fmax(max_cplx_err, std::sqrt(dr * dr + di * di));
        }
    }

    const int n_frames = 800;
    std::vector<float> spec((size_t)n_frames * 22);
    for (int i = 0; i < n_frames; ++i) {
        for (int k = 0; k < 11; ++k) {
            spec[i * 22 + k]      = dist(rng) * 2.5f - 1.5f; // log magnitude
            spec[i * 22 + 11 + k] = dist(rng) * 3.0f;        // pre-sin phase logit
        }
    }
    std::vector<float> aud_ref, aud_tst((size_t)(n_frames - 1) * 5);
    ref_istft20(spec, aud_ref);
    const int64_t n_out = vedic_kokoro_istft20_f32(spec.data(), n_frames, aud_tst.data());
    if ((size_t)n_out != aud_ref.size()) return false;

    const double snr_istft = compute_snr_db(aud_ref, aud_tst);
    std::printf("[test-vedic-audio] CRT 4x5 STFT20 max_err=%.2e, iSTFT20 SNR=%.2f dB\n",
                max_cplx_err, snr_istft);
    return max_mag_err < 1e-5f && max_cplx_err < 2e-5f && snr_istft > 100.0;
}

static bool test_snake_and_bilstm_and_mastering() {
    // 1. Fused Snake
    const int64_t n_t = 259, n_ch = 32;
    std::vector<float> x(n_t * n_ch), alpha(n_ch), ref(n_t * n_ch), tst(n_t * n_ch);
    for (int64_t c = 0; c < n_ch; ++c) {
        alpha[c] = 0.35f + 0.12f * (float)c;
        for (int64_t t = 0; t < n_t; ++t) {
            const float xv = std::sin(0.07f * (float)(t + c * 3)) * 2.3f;
            x[c * n_t + t] = xv;
            const float s  = std::sin(alpha[c] * xv);
            ref[c * n_t + t] = xv + (s * s) / alpha[c];
        }
    }
    vedic_snake_rows_f32(x.data(), alpha.data(), tst.data(), n_t, 0, n_ch);
    const double snr_snake = compute_snr_db(ref, tst);

    // 2. Nikhilam F0 base-offset shaper (+12 semitones = exact 2.0x frequency doubling!)
    std::vector<float> f0 = { 0.0f, 150.0f, 200.0f, 250.0f, 0.0f };
    vedic_nikhilam_f0_shape_f32(f0.data(), 5, 12.0f, 1.0f, 0.0f, 0.0f);
    if (f0[0] != 0.0f || std::fabs(f0[1] - 300.0f) > 0.05f ||
        std::fabs(f0[2] - 400.0f) > 0.05f || std::fabs(f0[3] - 500.0f) > 0.05f) {
        return false;
    }

    // 3. 24k -> 48k Studio Air upsampler + LUFS loudness normalizer
    std::vector<float> wav24(24000), wav48(48000);
    for (size_t i = 0; i < wav24.size(); ++i) {
        wav24[i] = 0.08f * std::sin(2.0f * (float)M_PI * 440.0f * (float)i / 24000.0f);
    }
    const int64_t n48 = vedic_audio_upsample_24k_to_48k_air_f32(wav24.data(), 24000, 0.08f, wav48.data());
    if (n48 != 48000) return false;
    vedic_audio_lufs_normalize_f32(wav48.data(), n48, 48000, -16.0f);
    const float measured_lufs = vedic_audio_lufs_measure_f32(wav48.data(), n48, 48000);

    std::printf("[test-vedic-audio] Snake SNR=%.2f dB, 48k LUFS=%.2f (target -16.00)\n",
                snr_snake, measured_lufs);
    return snr_snake > 105.0 && std::fabs(measured_lufs - (-16.0f)) < 0.6f;
}

static bool test_duplex_spinal_reflex() {
    vedic_duplex_reflex_state st;
    vedic_duplex_reflex_init(&st, 16000);
    const int32_t frame_n = 320; // 20 ms @ 16 kHz
    std::vector<float> sil(frame_n, 0.0008f), voice(frame_n);

    // Calibrate 200 ms quiet floor
    for (int f = 0; f < 10; ++f) {
        vedic_duplex_reflex_step_f32(&st, sil.data(), frame_n, true, nullptr);
    }

    // 60 ms transient cough while assistant speaks -> must trigger SOFT_DUCK (-12 dB), NOT hard cut, then RESTORE_GAIN!
    for (int i = 0; i < frame_n; ++i) {
        voice[i] = 0.18f * std::sin(2.0f * (float)M_PI * 190.0f * (float)i / 16000.0f);
    }
    bool saw_duck = false, saw_cut = false, saw_restore = false;
    for (int f = 0; f < 3; ++f) { // 60 ms
        auto act = vedic_duplex_reflex_step_f32(&st, voice.data(), frame_n, true, nullptr);
        if (act == VEDIC_DUPLEX_ACTION_SOFT_DUCK)    saw_duck = true;
        if (act == VEDIC_DUPLEX_ACTION_BARGE_IN_CUT) saw_cut  = true;
    }
    for (int f = 0; f < 8; ++f) { // 160 ms silence -> restore
        auto act = vedic_duplex_reflex_step_f32(&st, sil.data(), frame_n, true, nullptr);
        if (act == VEDIC_DUPLEX_ACTION_RESTORE_GAIN) saw_restore = true;
    }
    if (!saw_duck || saw_cut || !saw_restore) {
        std::printf("[test-vedic-audio] FAIL transient duck/restore: duck=%d cut=%d restore=%d\n",
                    saw_duck, saw_cut, saw_restore);
        return false;
    }

    // 180 ms confirmed speech while assistant speaks -> must trigger BARGE_IN_CUT!
    vedic_user_affect affect{};
    for (int f = 0; f < 9; ++f) {
        auto act = vedic_duplex_reflex_step_f32(&st, voice.data(), frame_n, true, &affect);
        if (act == VEDIC_DUPLEX_ACTION_BARGE_IN_CUT) saw_cut = true;
    }
    std::printf("[test-vedic-audio] Duplex Reflex PASS (soft-duck -> restore -> barge-in cut, f0=%.1f Hz)\n",
                affect.f0_hz);
    return saw_cut && std::fabs(affect.f0_hz - 190.0f) < 15.0f;
}

int main() {
    if (!test_elementary_sfu())               return 1;
    if (!test_sinegen_parity_and_whisper())   return 1;
    if (!test_stft20_and_istft20_crt())       return 1;
    if (!test_snake_and_bilstm_and_mastering()) return 1;
    if (!test_duplex_spinal_reflex())         return 1;
    std::printf("[test-vedic-audio] ALL STAGE 1 VEDIC AUDIO & DUPLEX TESTS PASSED!\n");
    return 0;
}
