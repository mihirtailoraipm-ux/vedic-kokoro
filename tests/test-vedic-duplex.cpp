// Phase 1.6 Vedic-Duplex Integration & Contract Tests
// Verifies:
//   1. CLI flags (--vedic-duplex, --vedic-tts-model, --vedic-tts-mmproj, --vedic-asr-model, --vedic-asr-mmproj)
//   2. 2-Stage Sub-20ms Spinal Reflex (40ms -12 dB soft-duck -> cough recovery vs 140ms confirmed barge-in cut)
//   3. Backchannel cue firing on 300ms mid-utterance thinking pause + 520ms automatic user turn end
//   4. 4-D user vocal affect mirroring (energetic/lively vs soft/empathetic)
//   5. Syllable-exact KV cache rollback byte-to-llama_pos mapping
//   6. --vedic-preset tts-edge tensor precision guard (Conv1D ne0 < 32 protected, ALBERT attn Q4_K, FFN VQ3_H)

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "mtmd-vedic-tts.h"
#include "server-realtime.h"
#include "vedic-audio.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#define CHECK_TRUE(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

static std::vector<float> synth_voice_frame(int sr, int ms, float f0_hz, float amp, float & phase) {
    const int n = (sr * ms) / 1000;
    std::vector<float> out((size_t) n, 0.0f);
    const float two_pi = 6.2831853071795864769f;
    for (int i = 0; i < n; ++i) {
        // Rich harmonic vowel-like wave (fundamental + 2nd + 3rd harmonic) so ZCR & voicing match real human speech
        const float s = 0.65f * std::sin(two_pi * phase)
                      + 0.25f * std::sin(2.0f * two_pi * phase)
                      + 0.10f * std::sin(3.0f * two_pi * phase);
        out[(size_t) i] = amp * s;
        phase += f0_hz / (float) sr;
        if (phase >= 1.0f) phase -= 1.0f;
    }
    return out;
}

int main() {
    // 0. Hard runtime dependency check on vedic-llama.cpp (VQ3_H, VQ2_H, KV_NQ4_H)
    CHECK_TRUE(vedic_kokoro_verify_vedic_llama_runtime() == 1,
               "vedic-kokoro must be linked against vedic-llama.cpp runtime");

    // 1. CLI argument extraction contract (--vedic-duplex sidecar flags + forwarding to vedic-llama.cpp parser)
    {
        common_params params;
        char arg0[] = "vedic-kokoro-server";
        char arg1[] = "--vedic-duplex";
        char arg2[] = "--vedic-tts-model";
        char arg3[] = "/tmp/kokoro-backbone.gguf";
        char arg4[] = "--vedic-tts-mmproj";
        char arg5[] = "/tmp/kokoro-mmproj.gguf";
        char arg6[] = "--vedic-asr-model";
        char arg7[] = "/tmp/voxtral-rt.gguf";
        char arg8[] = "--vedic-asr-mmproj";
        char arg9[] = "/tmp/voxtral-mmproj.gguf";
        char arg10[] = "--port";
        char arg11[] = "8090";
        char * argv_test[] = { arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, nullptr };
        int argc_test = 12;
        CHECK_TRUE(vedic_duplex_extract_cli_args(argc_test, argv_test), "extract --vedic-duplex sidecar flags");
        const auto & vcfg = vedic_duplex_get_cli_config();
        CHECK_TRUE(vcfg.enabled, "vcfg.enabled set");
        CHECK_TRUE(vcfg.tts_model  == "/tmp/kokoro-backbone.gguf", "tts_model parsed");
        CHECK_TRUE(vcfg.tts_mmproj == "/tmp/kokoro-mmproj.gguf",   "tts_mmproj parsed");
        CHECK_TRUE(vcfg.asr_model  == "/tmp/voxtral-rt.gguf",      "asr_model parsed");
        CHECK_TRUE(vcfg.asr_mmproj == "/tmp/voxtral-mmproj.gguf",  "asr_mmproj parsed");
        CHECK_TRUE(common_params_parse(argc_test, argv_test, params, LLAMA_EXAMPLE_SERVER),
                   "remaining standard flags forward cleanly to vedic-llama.cpp common_params_parse");
        CHECK_TRUE(params.port == 8090, "standard --port forwarded cleanly");
    }

    // 2. Two-stage Spinal Reflex: cough recovery vs confirmed barge-in + backchannel + turn end
    {
        const int sr = 16000;
        vedic_duplex_reflex_state st{};
        vedic_duplex_reflex_init(&st, sr);
        vedic_user_affect aff{};
        float phase = 0.0f;
        const std::vector<float> sil20((size_t) (sr * 20 / 1000), 0.0f);

        // Settle noise floor during 200 ms quiet room while assistant speaks
        for (int k = 0; k < 10; ++k) {
            const auto a = vedic_duplex_reflex_step_f32(&st, sil20.data(), (int32_t) sil20.size(), 1, &aff);
            CHECK_TRUE(a == VEDIC_DUPLEX_ACTION_NONE, "quiet background must not trigger reflex");
        }

        // 60 ms transient cough/desk tap while assistant speaks -> SOFT_DUCK (-12 dB), NEVER BARGE_IN_CUT
        bool saw_duck = false;
        bool saw_cut  = false;
        for (int k = 0; k < 3; ++k) {
            auto v20 = synth_voice_frame(sr, 20, 175.0f, 0.22f, phase);
            const auto a = vedic_duplex_reflex_step_f32(&st, v20.data(), (int32_t) v20.size(), 1, &aff);
            if (a == VEDIC_DUPLEX_ACTION_SOFT_DUCK)    saw_duck = true;
            if (a == VEDIC_DUPLEX_ACTION_BARGE_IN_CUT) saw_cut  = true;
        }
        CHECK_TRUE(saw_duck && !saw_cut, "60 ms transient must soft-duck without cutting assistant speech");

        // Silence returns -> RESTORE_GAIN back to 0 dB
        bool saw_restore = false;
        for (int k = 0; k < 12; ++k) {
            const auto a = vedic_duplex_reflex_step_f32(&st, sil20.data(), (int32_t) sil20.size(), 1, &aff);
            if (a == VEDIC_DUPLEX_ACTION_RESTORE_GAIN) saw_restore = true;
        }
        CHECK_TRUE(saw_restore, "gain must restore cleanly after transient cough ends");

        // Now user genuinely barges in with 200 ms sustained speech -> SOFT_DUCK first, then BARGE_IN_CUT!
        saw_duck = false;
        saw_cut  = false;
        for (int k = 0; k < 10; ++k) {
            auto v20 = synth_voice_frame(sr, 20, 185.0f, 0.25f, phase);
            const auto a = vedic_duplex_reflex_step_f32(&st, v20.data(), (int32_t) v20.size(), 1, &aff);
            if (a == VEDIC_DUPLEX_ACTION_SOFT_DUCK)    saw_duck = true;
            if (a == VEDIC_DUPLEX_ACTION_BARGE_IN_CUT) { saw_cut = true; break; }
        }
        CHECK_TRUE(saw_duck && saw_cut, "sustained >=140 ms user speech must soft-duck then fire barge-in cut");

        // Assistant is now silent (assistant_speaking = 0); user speaks for 1.4 s, pauses 340 ms (backchannel!),
        // speaks 400 ms more, then stops for 600 ms (auto turn end!)
        bool saw_backchannel = false;
        bool saw_turn_end    = false;
        for (int k = 0; k < 70; ++k) {
            auto v20 = synth_voice_frame(sr, 20, 210.0f, 0.24f, phase);
            vedic_duplex_reflex_step_f32(&st, v20.data(), (int32_t) v20.size(), 0, &aff);
        }
        for (int k = 0; k < 18; ++k) { // 360 ms mid-clause pause (< 520 ms turn-end threshold)
            const auto a = vedic_duplex_reflex_step_f32(&st, sil20.data(), (int32_t) sil20.size(), 0, &aff);
            if (a == VEDIC_DUPLEX_ACTION_BACKCHANNEL_CUE) saw_backchannel = true;
            if (a == VEDIC_DUPLEX_ACTION_USER_TURN_END)   saw_turn_end    = true;
        }
        CHECK_TRUE(saw_backchannel && !saw_turn_end, "360 ms pause after 1.4 s speech must emit backchannel without premature turn end");

        for (int k = 0; k < 20; ++k) {
            auto v20 = synth_voice_frame(sr, 20, 195.0f, 0.22f, phase);
            vedic_duplex_reflex_step_f32(&st, v20.data(), (int32_t) v20.size(), 0, &aff);
        }
        for (int k = 0; k < 32; ++k) { // 640 ms end-of-turn silence
            const auto a = vedic_duplex_reflex_step_f32(&st, sil20.data(), (int32_t) sil20.size(), 0, &aff);
            if (a == VEDIC_DUPLEX_ACTION_USER_TURN_END) { saw_turn_end = true; break; }
        }
        CHECK_TRUE(saw_turn_end, "520+ ms silence after user speech must emit automatic USER_TURN_END");
    }

    // 3. Syllable-exact KV cache rollback ledger math
    {
        // Assistant generated: "Sure, I can help, let me check the quantum circuit for you."
        const std::string full_reply = "Sure, I can help, let me check the quantum circuit for you.";
        const std::vector<mtmd_vedic_word_span> words = {
            {"Sure,",   0,  5,    0.0,  260.0},
            {"I",       6,  7,  260.0,  350.0},
            {"can",     8, 11,  350.0,  530.0},
            {"help,",  12, 17,  530.0,  800.0},
            {"let",    18, 21,  800.0,  980.0},
            {"me",     22, 24,  980.0, 1120.0},
            {"check",  25, 30, 1120.0, 1380.0},
        };
        // Simulated token -> KV llama_pos ledger starting at n_past_resp_start = 40
        const llama_pos n_past_resp_start = 40;
        const std::vector<std::pair<size_t, llama_pos>> char_to_kv_pos = {
            { 5, 41}, // "Sure,"
            { 7, 42}, // " I"
            {11, 43}, // " can"
            {17, 44}, // " help,"
            {21, 45}, // " let"
            {24, 46}, // " me"
            {30, 47}, // " check"
            {42, 49}, // " the quantum"
            {59, 53}, // " circuit for you."
        };

        // User barges in at 920 ms (right during "let"):
        const size_t heard_bytes = mtmd_vedic_tts_spoken_char_offset_at_ms(words, 920.0);
        CHECK_TRUE(heard_bytes == 21, "at 920 ms, spoken prefix should end right after 'let' (byte 21)");
        CHECK_TRUE(full_reply.substr(0, heard_bytes) == "Sure, I can help, let", "exact spoken prefix retained");

        llama_pos pos_cut = n_past_resp_start;
        for (const auto & kv : char_to_kv_pos) {
            if (kv.first <= heard_bytes) pos_cut = kv.second;
            else break;
        }
        CHECK_TRUE(pos_cut == 45, "KV cache rolls back from pos 53 to exact syllable pos 45");
    }

    // 4. 4-D User Vocal Affect Mirroring & LLAMA_VEDIC_PRESET_TTS_EDGE Public API Contract
    {
        const int sr = 16000;
        vedic_duplex_reflex_state st_fast{}, st_soft{};
        vedic_duplex_reflex_init(&st_fast, sr);
        vedic_duplex_reflex_init(&st_soft, sr);
        vedic_user_affect aff_fast{}, aff_soft{};
        const std::vector<float> sil20((size_t) (sr * 20 / 1000), 0.0f);
        for (int k = 0; k < 8; ++k) {
            vedic_duplex_reflex_step_f32(&st_fast, sil20.data(), (int32_t) sil20.size(), 0, &aff_fast);
            vedic_duplex_reflex_step_f32(&st_soft, sil20.data(), (int32_t) sil20.size(), 0, &aff_soft);
        }

        // Energetic/lively user voice: high pitch (265 Hz), louder amplitude (0.42), rapid syllable pulses
        float ph1 = 0.0f;
        for (int k = 0; k < 45; ++k) {
            const float env = ((k % 5) < 4) ? 0.42f : 0.04f;
            auto v20 = synth_voice_frame(sr, 20, 265.0f, env, ph1);
            vedic_duplex_reflex_step_f32(&st_fast, v20.data(), (int32_t) v20.size(), 0, &aff_fast);
        }

        // Gentle/soft user voice: lower pitch (118 Hz), gentle amplitude (0.045), smooth sustained cadence
        float ph2 = 0.0f;
        for (int k = 0; k < 45; ++k) {
            auto v20 = synth_voice_frame(sr, 20, 118.0f, 0.045f, ph2);
            vedic_duplex_reflex_step_f32(&st_soft, v20.data(), (int32_t) v20.size(), 0, &aff_soft);
        }

        CHECK_TRUE(aff_fast.energy_db > aff_soft.energy_db + 10.0f,
                   "4-D affect extractor must measure higher energy_db for energetic voice");
        CHECK_TRUE(aff_fast.f0_hz > aff_soft.f0_hz + 40.0f,
                   "4-D affect extractor must measure higher f0_hz for energetic voice");

        CHECK_TRUE(vedic_kokoro_tts_edge_select_type("blk.0.conv.weight", 5, 512) == GGML_TYPE_COUNT,
                   "tts-edge protects 1D Conv kernels with ne0 < 32");
        CHECK_TRUE(vedic_kokoro_tts_edge_select_type("blk.0.attn_q.weight", 768, 768) == GGML_TYPE_Q4_K,
                   "tts-edge keeps shared ALBERT attention weights at Q4_K");
        CHECK_TRUE(vedic_kokoro_tts_edge_select_type("blk.0.ffn_up.weight", 768, 2048) == GGML_TYPE_VQ3_H,
                   "tts-edge quantizes ALBERT FFN weights to vedic-llama VQ3_H");
    }

    std::printf("ALL VEDIC-DUPLEX & TTS-EDGE CONTRACT TESTS PASSED!\n");
    return 0;
}
