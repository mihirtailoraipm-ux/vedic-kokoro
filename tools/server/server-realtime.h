#pragma once

#include "server-http.h"
#include "server-queue.h"
#include "server-task.h"

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "sampling.h"

#include <atomic>
#include <deque>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

struct server_context_meta;
struct common_params;
struct mtmd_context;
struct mtmd_helper_cap;
struct llama_vocab;
struct mtmd_vedic_word_span;

// CLI configuration extracted by vedic-kokoro-server before delegating standard flags to vedic-llama.cpp
struct vedic_duplex_cli_config {
    bool        enabled    = false;
    std::string tts_model  = "";
    std::string tts_mmproj = "";
    std::string asr_model  = "";
    std::string asr_mmproj = "";
};

const vedic_duplex_cli_config & vedic_duplex_get_cli_config();
bool                            vedic_duplex_extract_cli_args(int & argc, char ** argv);

// Sidecar Vedic-Kokoro TTS + Optional Streaming ASR Engine for Asymmetric Full-Duplex /v1/realtime
// Decouples any smart Vedic Brain LLM (8B/14B/32B + kv_nq4_h) from the 68 MB Kokoro Vocal Tract & Spinal Reflex!
struct server_vedic_duplex_engine {
    server_vedic_duplex_engine();
    ~server_vedic_duplex_engine();

    bool init(const common_params & params);
    bool enabled() const;
    bool has_tts() const;
    bool has_asr() const;
    int  tts_sample_rate() const;
    int  asr_sample_rate() const;

    // Stream 200ms-300ms tiles of a micro-clause with live soft-duck gain & instant barge-in cosine cut
    bool synthesize_clause_streaming(
            const std::string & clause_text,
            const std::string & voice,
            const std::string & lang,
            const std::string & style_tag,
            std::atomic<float> & live_gain,
            std::atomic<bool>  & abort_flag,
            double             & io_timeline_ms,
            size_t             & io_char_cursor,
            std::vector<mtmd_vedic_word_span> & io_words,
            const std::function<void(const std::vector<float> & pcm_tile)> & on_tile);

    // Pre-warmed -6 dB backchannel ("Mm-hmm." / "Right.") in active voice
    std::vector<float> get_backchannel_pcm(const std::string & voice, int variant_idx);

    // Transcribe accumulated user turn PCM via sidecar ASR model (Voxtral-RT / LFM3 / Parakeet / Whisper)
    std::string transcribe_turn_pcm(const std::vector<float> & pcm, int input_rate, const std::string & lang);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct server_realtime_deps {
    server_queue &                 queue_tasks;
    server_response &              queue_results;
    const server_context_meta &    meta;
    const common_params &          params;
    mtmd_context *                 mctx;
    const mtmd_helper_cap &        cap;
    const llama_vocab *            vocab;
    server_vedic_duplex_engine *   vedic_duplex = nullptr;
};

// a realtime conversation over websocket, for models that answer after the audio (e.g. LFM3-Audio):
// the audio is prefilled as it arrives, responses follow output_modalities or the model's own switching
// full duplex models (e.g. Hibiki) answer while they listen: the first audio opens a response that runs until it is cancelled
void server_realtime_conversation(const server_realtime_deps & deps, server_http_context::ws_conn & conn);

// Leave an incomplete UTF-8 character in pending until its remaining bytes arrive.
common_chat_input server_realtime_take_text(common_chat_input & pending);

// one control of a realtime conversation
struct server_realtime_op {
    server_control_action   action;
    std::string             text;
    std::vector<float>      audio;
    server_control_response response;
};

// the conversation of a slot that holds a realtime session (SERVER_TASK_TYPE_REALTIME), it runs on the server thread
// the controls run in order; the sequence is decoded by its own calls, not in the shared batch
struct server_realtime_slot {
    server_realtime_slot(llama_context * ctx, mtmd_context * mctx, llama_seq_id seq_id, int32_t n_ctx,
                         const common_params_sampling & sampling, server_response & queue_results, int id_task, int index);

    void push(server_realtime_op && op);
    void cancel(); // stops the response being generated

    // runs the queued controls, or one step of the response; false on error, see error and error_type
    bool update();

    // nothing to run until the next control
    bool is_idle() const;

    std::string error;
    enum error_type error_type = ERROR_TYPE_SERVER;

private:
    llama_context *        ctx;
    const llama_model *    model;
    const llama_vocab *    vocab;
    mtmd_context *         mctx;
    llama_seq_id           seq_id;
    int32_t                n_ctx;
    common_params_sampling sampling;
    server_response &      queue_results;
    int                    id_task;
    int                    index;

    std::deque<server_realtime_op> ops;
    llama_pos   n_past     = 0;     // positions of the conversation in the sequence
    bool        responding = false;
    bool        cancelled  = false;
    int32_t     n_predict  = 0;
    int32_t     n_decoded  = 0;
    llama_token sampled    = LLAMA_TOKEN_NULL; // next text token of the response, sampled right after the slot's own decode
    common_chat_input pending; // text of the response not sent yet: an incomplete UTF-8 character at the end

    mtmd::audio_stream_ptr stream;   // the audio of the open turn, or of the whole response of a full duplex model
    mtmd_helper::gen_audio gen;      // set if the model generates audio
    std::vector<float>     h_state;  // hidden state that the gen-audio pipeline steps from
    common_sampler_ptr     smpl;
    std::set<llama_token>  preserved; // special tokens of the response that go out as text (tool calls)

    // full duplex: one frame per update(), h_state holds the embedding of the generated audio for the next row
    bool duplex         = false;
    bool duplex_pending = false; // the stream may have a row ready

    // Vedic-Duplex syllable-exact KV cache rollback ledger (maps assistant UTF-8 byte offset -> KV llama_pos)
    llama_pos n_past_resp_start = 0;
    size_t    resp_char_bytes   = 0;
    std::vector<std::pair<size_t, llama_pos>> char_to_kv_pos;
    // past the attention window: the first rows of the stream stay, 1/duplex_discard_div of the window goes at once
    static constexpr int32_t duplex_n_keep      = 3;
    static constexpr int32_t duplex_discard_div = 6;

    bool fail(const std::string & msg, enum error_type type = ERROR_TYPE_SERVER);
    void send_result(std::vector<float> audio, bool response_done = false);
    bool decode(const llama_token * tokens, const float * rows, int32_t n, bool logits_last);
    bool audio_rows();
    void sample_next();
    std::string piece(llama_token tok) const;
    bool response_start(const server_realtime_op & op);
    bool response_step();
    void response_end();

    bool duplex_update();
    bool duplex_start();
    bool duplex_frame();
};
