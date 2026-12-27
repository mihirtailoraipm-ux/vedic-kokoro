#include "server-realtime.h"
#include "server-chat.h"
#include "server-common.h"
#include "server-context.h"
#include "server-task.h"

#include "base64.hpp"
#include "chat.h"
#include "common.h"
#include "json-schema-to-grammar.h"
#include "log.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "mtmd-vedic-tts.h"
#include "vedic-audio.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>

//
// a realtime conversation, modeled after the OpenAI realtime API (GA)
//
// one slot holds the conversation for the whole session: text and audio go into it as they arrive, so a response
// starts right after the last audio. session.type "realtime" holds a conversation, "transcription" transcribes each
// committed audio buffer on its own.
//

namespace {

// output_modalities of a response, unset: the model switches between text and audio itself
bool parse_output_modalities(const json & j, mtmd_helper_gen_audio_out_mode & mode, std::string & err) {
    if (j.is_null()) {
        mode = MTMD_HELPER_GEN_AUDIO_OUT_AUTO;
        return true;
    }
    if (!j.is_array() || j.empty()) {
        err = "output_modalities must be a non-empty array";
        return false;
    }
    bool text  = false;
    bool audio = false;
    for (const auto & m : j) {
        if (m == "text") {
            text = true;
        } else if (m == "audio") {
            audio = true;
        } else {
            err = "output_modalities: unknown modality " + m.dump();
            return false;
        }
    }
    if (text && audio) {
        mode = MTMD_HELPER_GEN_AUDIO_OUT_MIXED;
    } else {
        mode = audio ? MTMD_HELPER_GEN_AUDIO_OUT_AUDIO : MTMD_HELPER_GEN_AUDIO_OUT_TEXT;
    }
    return true;
}

bool parse_max_output_tokens(const json & j, int32_t & n) {
    if (j == "inf") {
        n = -1;
        return true;
    }
    if (!j.is_number_integer() || j.get<int64_t>() < 1) {
        return false;
    }
    n = (int32_t) std::min<int64_t>(j.get<int64_t>(), INT32_MAX);
    return true;
}

// realtime tools have the format of the Responses API
bool parse_tools(const json & j, std::vector<common_chat_tool> & tools, std::string & err) {
    try {
        auto parsed = common_chat_tools_parse_oaicompat(server_chat_convert_responses_tools(j));
        // reject the schemas that would fail later, when the chat template builds the tool call grammar
        for (const auto & tool : parsed) {
            json_schema_to_grammar(json::parse(tool.parameters));
        }
        tools = std::move(parsed);
    } catch (const std::exception & e) {
        err = std::string("tools: ") + e.what();
        return false;
    }
    return true;
}

bool parse_tool_choice(const json & j, common_chat_tool_choice & choice, std::string & err) {
    if (!j.is_string()) {
        err = "tool_choice must be \"auto\", \"none\" or \"required\"";
        return false;
    }
    try {
        choice = common_chat_tool_choice_parse_oaicompat(j, {});
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }
    return true;
}

const char * tool_choice_str(common_chat_tool_choice choice) {
    switch (choice.mode) {
        case COMMON_CHAT_TOOL_CHOICE_NONE:     return "none";
        case COMMON_CHAT_TOOL_CHOICE_REQUIRED: return "required";
        default:                               return "auto";
    }
}

json output_modalities_json(mtmd_helper_gen_audio_out_mode mode) {
    switch (mode) {
        case MTMD_HELPER_GEN_AUDIO_OUT_TEXT:  return json::array({"text"});
        case MTMD_HELPER_GEN_AUDIO_OUT_AUDIO: return json::array({"audio"});
        case MTMD_HELPER_GEN_AUDIO_OUT_MIXED: return json::array({"text", "audio"});
        default:                 return nullptr;
    }
}

struct realtime_conversation {
    const server_realtime_deps &  deps;
    server_http_context::ws_conn & conn;

    std::string id = "sess_" + random_string();

    // session config
    std::string                    type = "realtime";
    std::string                    instructions;
    std::string                    language; // transcription
    std::string                    prompt;   // transcription
    std::string                    out_language;
    std::string                    out_voice;
    mtmd_helper_gen_audio_out_mode out_mode          = MTMD_HELPER_GEN_AUDIO_OUT_AUTO;
    int32_t                        max_output_tokens = -1; // "inf"
    int                            input_rate        = 16000;
    int                            output_rate       = 24000;

    // tools, in the system turn
    json                          tools_json  = json::array(); // as the client sent them
    std::vector<common_chat_tool> tools;
    common_chat_tool_choice       tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;

    // the text around a turn, from the chat template
    std::string first_header; // system prompt + first user header
    std::string user_header;
    std::string user_footer;
    std::string assistant_header;
    std::string assistant_footer;
    std::string tool_header;  // around a tool result
    std::string tool_footer;

    // conversation state, owned by the reader thread
    bool        started   = false; // something went into the slot, the session config is fixed
    bool        turn_open = false; // a user turn is being filled
    bool        has_audio = false; // the open turn has audio not committed yet
    int64_t     n_turn_samples = 0; // audio of the open turn, at the model rate
    bool        tool_results = false; // tool results went in after the last response, the next one answers them
    int         n_turns   = 0;
    std::string next_header;       // text that goes in before the next user turn
    mtmd_helper::resampler_ptr resampler; // input_rate -> model rate

    // the item or response the results belong to, shared with the result loop
    std::mutex  mutex;
    std::string last_item_id;
    std::string transcribe_item_id; // transcription: the item being transcribed
    std::string transcript;
    std::string response_id;
    std::string response_item_id;
    std::string response_text;
    int         idx_text  = -1;
    int         idx_audio = -1;
    json        parts     = json::array();
    json        output    = json::array(); // items of the response
    int         idx_message = -1;          // output index of the message, added with its first delta
    std::map<size_t, int> call_items;      // tool call -> output index
    std::optional<task_result_state> parse; // the tool call parser, with tools

    std::atomic<bool> closed{false};

    // full duplex: no turns, the first audio opens a response that runs until response.cancel
    const bool              duplex;
    bool                    duplex_open = false; // guarded by mutex
    std::condition_variable duplex_done;         // the cancelled response is done

    // Vedic-Duplex asymmetric full-duplex controller state (Spinal Reflex + Sidecar Kokoro + KV Rollback)
    const bool              vedic_sidecar_active;
    bool                    auto_turn_detection  = true;
    bool                    backchannels_enabled = true;
    bool                    affect_mirroring     = true;
    std::atomic<bool>       assistant_speaking{false};
    std::atomic<bool>       barge_in_abort{false};
    std::atomic<float>      live_playback_gain{1.0f};
    std::chrono::steady_clock::time_point first_audio_tp;
    bool                    first_audio_recorded = false;
    int                     backchannel_variant  = 0;
    std::vector<float>      user_turn_pcm;
    std::string             clause_buf;
    bool                    first_clause_sent    = false;
    double                  tts_timeline_ms      = 0.0;
    size_t                  tts_char_cursor      = 0;
    std::vector<mtmd_vedic_word_span> turn_words;
    std::string             active_reply_style;
#ifdef GGML_USE_VEDIC
    vedic_duplex_reflex_state reflex_st{};
    vedic_user_affect         last_user_affect{};
#endif

    realtime_conversation(const server_realtime_deps & deps, server_http_context::ws_conn & conn)
        : deps(deps), conn(conn), out_language(deps.params.tts_lang), out_voice(deps.params.tts_voice),
          duplex(deps.cap.audio_duplex),
          vedic_sidecar_active(deps.vedic_duplex != nullptr && deps.vedic_duplex->enabled()) {
#ifdef GGML_USE_VEDIC
        vedic_duplex_reflex_init(&reflex_st, input_rate);
#endif
    }

    //
    // events
    //

    void send_event(json ev) {
        ev["event_id"] = "event_" + random_string();
        conn.send(safe_json_to_str(ev));
    }

    void send_error(const std::string & message, const std::string & type_err = "invalid_request_error") {
        send_event({
            {"type",  "error"},
            {"error", {{"type", type_err}, {"code", nullptr}, {"message", message}, {"param", nullptr}}},
        });
    }

    json session_json() const {
        json td_json = nullptr;
        if (vedic_sidecar_active && auto_turn_detection) {
            td_json = {
                {"type",             "vedic_duplex"},
                {"soft_duck_db",     -12.0},
                {"barge_in_ms",      140},
                {"backchannel",      backchannels_enabled},
                {"affect_mirroring", affect_mirroring},
            };
        }
        json audio_in = {{"format", {{"type", "audio/pcm"}, {"rate", input_rate}}}, {"turn_detection", td_json}};
        if (type == "transcription") {
            audio_in["transcription"] = {
                {"model",    deps.meta.model_name},
                {"language", language.empty() ? json(nullptr) : json(language)},
                {"prompt",   prompt},
            };
            return {
                {"id",     id},
                {"object", "realtime.transcription_session"},
                {"type",   "transcription"},
                {"audio",  {{"input", audio_in}}},
            };
        }
        json audio = {{"input", audio_in}};
        if (deps.cap.audio_gen || (vedic_sidecar_active && deps.vedic_duplex->has_tts())) {
            audio["output"] = {
                {"format",   {{"type", "audio/pcm"}, {"rate", output_rate}}},
                {"voice",    out_voice.empty()    ? json(nullptr) : json(out_voice)},
                {"language", out_language.empty() ? json(nullptr) : json(out_language)},
            };
        }
        return {
            {"id",                id},
            {"object",            "realtime.session"},
            {"type",              "realtime"},
            {"model",             deps.meta.model_name},
            {"instructions",      instructions},
            {"output_modalities", output_modalities_json(out_mode)},
            {"max_output_tokens", max_output_tokens < 0 ? json("inf") : json(max_output_tokens)},
            {"tools",             tools_json},
            {"tool_choice",       tool_choice_str(tool_choice)},
            {"audio",             audio},
        };
    }

    //
    // slot controls, run on the slot in the order they are posted
    //

    bool control(server_control_action action, std::string text = {}, std::vector<float> audio = {},
                 server_control_response response = {}) {
        server_response_reader ctl(deps.queue_tasks, deps.queue_results, 1);
        server_task task(SERVER_TASK_TYPE_CONTROL);
        task.id                       = ctl.get_new_id();
        task.params.control_action    = action;
        task.params.control_cmpl_id   = id;
        task.params.control_text      = std::move(text);
        task.params.control_audio     = std::move(audio);
        task.params.control_response  = response;
        ctl.post_task(std::move(task));
        auto result = ctl.next([this]() { return closed.load() || !conn.is_open(); });
        auto * res = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
        return res && res->success;
    }

    // sampling of a response: the server defaults, with the tool call grammar of chat
    common_params_sampling response_sampling(const common_chat_session * chat) const {
        common_params_sampling sampling = deps.params.sampling;
        if (chat) {
            chat->apply_sampling(sampling);
        }
        return sampling;
    }

    //
    // chat template
    //

    common_chat_templates_inputs chat_inputs(const std::vector<common_chat_msg> & messages, bool add_generation_prompt) const {
        const auto & chat = deps.meta.chat_params;
        common_chat_templates_inputs inputs;
        inputs.messages              = messages;
        inputs.add_generation_prompt = add_generation_prompt;
        inputs.use_jinja             = chat.use_jinja;
        inputs.prompt_hints          = chat.prompt_hints;
        inputs.enable_thinking       = false;
        inputs.reasoning_format      = chat.reasoning_format;
        inputs.chat_template_kwargs  = chat.chat_template_kwargs;
        inputs.tools                 = tools;
        return inputs;
    }

    std::string render(const std::vector<common_chat_msg> & messages, bool add_generation_prompt = false) const {
        return common_chat_templates_apply(deps.meta.chat_params.tmpls.get(), chat_inputs(messages, add_generation_prompt)).prompt.str();
    }

    // the text around a user and an assistant turn, from placeholder messages
    bool derive_turn_text() {
        const std::string user  = "@@USER@@";
        const std::string reply = "@@REPLY@@";
        auto msg = [](const char * role, const std::string & content) {
            common_chat_msg m;
            m.role    = role;
            m.content = content;
            return m;
        };
        std::vector<common_chat_msg> sys;
        if (!instructions.empty()) {
            sys.push_back(msg("system", instructions));
        }
        auto with = [&](std::vector<common_chat_msg> rest, bool add_generation_prompt = false) {
            std::vector<common_chat_msg> all = sys;
            all.insert(all.end(), rest.begin(), rest.end());
            return render(all, add_generation_prompt);
        };
        const std::string a = with({msg("user", user)});
        const std::string g = with({msg("user", user)}, true);
        const std::string c = with({msg("user", user), msg("assistant", reply)});
        const std::string d = with({msg("user", user), msg("assistant", reply), msg("user", user)});

        const size_t pa = a.find(user);
        const size_t pc = c.find(reply);
        if (pa == std::string::npos || pc == std::string::npos ||
            c.compare(0, a.size(), a) != 0 || d.compare(0, a.size(), a) != 0 || g.compare(0, a.size(), a) != 0 || pc < a.size()) {
            return false;
        }
        // the response opens with the generation prompt, a past turn may render differently (e.g. its think block),
        // so the next user turn is taken after the reply in d
        first_header     = a.substr(0, pa);
        user_footer      = a.substr(pa + user.size());
        assistant_header = g.substr(a.size());
        assistant_footer = c.substr(pc + reply.size());
        const size_t pr = d.find(reply, a.size());
        if (pr == std::string::npos || d.compare(pr + reply.size(), assistant_footer.size(), assistant_footer) != 0) {
            return false;
        }
        const size_t ph = pr + reply.size() + assistant_footer.size();
        const size_t pd = d.find(user, ph);
        if (pd == std::string::npos) {
            return false;
        }
        user_header = d.substr(ph, pd - ph);

        // a tool result follows the assistant turn that called the tool
        if (!tools.empty()) {
            const std::string result = "@@RESULT@@";
            common_chat_msg call = msg("assistant", "");
            call.tool_calls.push_back({tools[0].name, "{}", "call_0"});
            common_chat_msg res = msg("tool", result);
            res.tool_call_id = "call_0";
            const std::string e  = with({msg("user", user), call});
            const std::string f  = with({msg("user", user), call, res});
            const size_t      pf = f.find(result, e.size());
            if (pf == std::string::npos || f.compare(0, e.size(), e) != 0) {
                return false;
            }
            tool_header = f.substr(e.size(), pf - e.size());
            tool_footer = f.substr(pf + result.size());
        }
        return true;
    }

    //
    // conversation
    //

    // the transcription instruction, built the same way as /v1/audio/transcriptions
    std::string asr_user_text(const common_chat_prompt_preset & preset) const {
        std::string text = prompt.empty() || preset.has_context ? preset.user : prompt;
        if (!language.empty() && !preset.has_language) {
            text += string_format(" (language: %s)", language.c_str());
        }
        return text;
    }

    // the header of a user turn goes in before its first audio or text
    bool ensure_turn() {
        if (turn_open) {
            return true;
        }
        std::string header = n_turns == 0 ? first_header : next_header + user_header;
        if (type == "transcription") {
            // most models take the instruction before the audio, the others get it in on_commit
            const auto preset = common_chat_get_asr_prompt(deps.meta.chat_params.tmpls.get(), language, 0.0, prompt);
            if (!preset.media_first) {
                header += asr_user_text(preset);
            }
        }
        if (!control(SERVER_CONTROL_ACTION_TEXT_APPEND, header)) {
            return false;
        }
        next_header.clear();
        started   = true;
        turn_open = true;
        return true;
    }

    static const char * affect_to_style_tag(int tone) {
#ifdef GGML_USE_VEDIC
        switch (tone) {
            case VEDIC_AFFECT_LIVELY:     return "lively";
            case VEDIC_AFFECT_CALM:       return "calm";
            case VEDIC_AFFECT_EMPATHETIC: return "empathetic";
            case VEDIC_AFFECT_FIRM:       return "firm";
            default:                      return "";
        }
#else
        (void) tone;
        return "";
#endif
    }

    void flush_sidecar_tts_clause(bool force_all) {
        if (!vedic_sidecar_active || !deps.vedic_duplex->has_tts() || clause_buf.empty() || barge_in_abort.load()) {
            if (barge_in_abort.load()) clause_buf.clear();
            return;
        }
        if (out_mode == MTMD_HELPER_GEN_AUDIO_OUT_TEXT) {
            clause_buf.clear();
            return;
        }

        // Count words and locate clean prosodic split boundary
        int n_words = 0;
        bool in_w   = false;
        size_t last_punct = std::string::npos;
        size_t last_space = std::string::npos;
        for (size_t k = 0; k < clause_buf.size(); ++k) {
            const unsigned char ch = (unsigned char) clause_buf[k];
            if (std::isspace(ch)) {
                in_w = false;
                last_space = k;
            } else {
                if (!in_w) { n_words++; in_w = true; }
                if (std::strchr(".!?;:,\n", (char) ch) != nullptr) {
                    last_punct = k;
                }
            }
        }

        std::string to_speak;
        if (force_all) {
            to_speak = std::move(clause_buf);
            clause_buf.clear();
        } else {
            const int min_w = first_clause_sent ? 9 : 4;
            if (last_punct != std::string::npos && n_words >= 2) {
                to_speak   = clause_buf.substr(0, last_punct + 1);
                clause_buf = clause_buf.substr(last_punct + 1);
            } else if (n_words >= min_w && last_space != std::string::npos && last_space > 4) {
                to_speak   = clause_buf.substr(0, last_space);
                clause_buf = clause_buf.substr(last_space + 1);
            } else {
                return;
            }
        }

        bool has_alnum = false;
        for (unsigned char ch : to_speak) if (std::isalnum(ch) || ch >= 0x80) { has_alnum = true; break; }
        if (!has_alnum) return;

        first_clause_sent = true;
        deps.vedic_duplex->synthesize_clause_streaming(
            to_speak,
            out_voice.empty() ? "af_heart" : out_voice,
            out_language.empty() ? "en-us" : out_language,
            affect_mirroring ? active_reply_style : std::string(),
            live_playback_gain,
            barge_in_abort,
            tts_timeline_ms,
            tts_char_cursor,
            turn_words,
            [this](const std::vector<float> & tile_pcm) {
                if (tile_pcm.empty()) return;
                if (!first_audio_recorded) {
                    first_audio_tp       = std::chrono::steady_clock::now();
                    first_audio_recorded = true;
                }
                if (idx_audio < 0) {
                    idx_audio = open_part("output_audio");
                }
                send_event({
                    {"type",          "response.output_audio.delta"},
                    {"response_id",   response_id},
                    {"item_id",       response_item_id},
                    {"output_index",  idx_message},
                    {"content_index", idx_audio},
                    {"delta",         encode_pcm16(tile_pcm)},
                });
            });
    }

    void on_append(const json & ev) {
        std::string pcm;
        try {
            pcm = base64::decode(json_value(ev, "audio", std::string()));
        } catch (const std::exception &) {
            send_error("invalid base64 audio");
            return;
        }
        std::vector<float> samples(pcm.size() / 2);
        for (size_t i = 0; i < samples.size(); i++) {
            int16_t v;
            memcpy(&v, pcm.data() + 2 * i, sizeof(v));
            samples[i] = v / 32768.0f;
        }
        if (samples.empty()) {
            return;
        }
        if (duplex) {
            if (!resample(samples) || samples.empty()) {
                return;
            }
            bool open = false;
            {
                std::lock_guard<std::mutex> lock(mutex);
                open = !duplex_open;
                duplex_open = true;
            }
            if (open) {
                started = true;
                open_response(MTMD_HELPER_GEN_AUDIO_OUT_MIXED);
            }
            control(SERVER_CONTROL_ACTION_AUDIO_APPEND, {}, std::move(samples));
            return;
        }

        // Vedic-Duplex 0 MB Sub-20ms Spinal Reflex Loop (runs concurrently even while assistant is speaking!)
#ifdef GGML_USE_VEDIC
        if (vedic_sidecar_active) {
            if (reflex_st.sample_rate != input_rate) {
                vedic_duplex_reflex_init(&reflex_st, input_rate);
            }
            const int32_t step_n = std::max(160, input_rate / 50); // 20 ms slices
            for (size_t off = 0; off < samples.size(); off += (size_t) step_n) {
                const int32_t cur_n = (int32_t) std::min<size_t>(step_n, samples.size() - off);
                const auto act = vedic_duplex_reflex_step_f32(
                    &reflex_st, samples.data() + off, cur_n, assistant_speaking.load(), &last_user_affect);

                if (act == VEDIC_DUPLEX_ACTION_SOFT_DUCK) {
                    live_playback_gain.store(0.25f); // -12 dB polite human soft-duck!
                    send_event({{"type", "vedic.duplex.soft_duck"}, {"gain_db", -12.0}});
                } else if (act == VEDIC_DUPLEX_ACTION_RESTORE_GAIN) {
                    live_playback_gain.store(1.0f);
                    send_event({{"type", "vedic.duplex.gain_restored"}, {"gain_db", 0.0}});
                } else if (act == VEDIC_DUPLEX_ACTION_BARGE_IN_CUT) {
                    // Confirmed user barge-in (>= 140 ms speech): 5 ms cosine cut + syllable-exact KV cache rollback!
                    barge_in_abort.store(true);
                    assistant_speaking.store(false);
                    live_playback_gain.store(1.0f);
                    control(SERVER_CONTROL_ACTION_RESPONSE_CANCEL);

                    size_t heard_bytes = 0;
                    double heard_ms    = 0.0;
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        if (first_audio_recorded) {
                            heard_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - first_audio_tp).count();
                            heard_bytes = mtmd_vedic_tts_spoken_char_offset_at_ms(turn_words, heard_ms);
                        }
                    }
                    control(SERVER_CONTROL_ACTION_VEDIC_ROLLBACK, std::to_string(heard_bytes) + "\n" + assistant_footer);
                    next_header.clear();
                    send_event({
                        {"type",                  "input_audio_buffer.speech_started"},
                        {"vedic_barge_in",        true},
                        {"heard_ms",              heard_ms},
                        {"spoken_bytes_retained", heard_bytes},
                    });
                    user_turn_pcm.clear();
                } else if (act == VEDIC_DUPLEX_ACTION_BACKCHANNEL_CUE && backchannels_enabled &&
                           deps.vedic_duplex->has_tts() && !assistant_speaking.load()) {
                    const auto bc_pcm = deps.vedic_duplex->get_backchannel_pcm(
                        out_voice.empty() ? "af_heart" : out_voice, backchannel_variant++);
                    if (!bc_pcm.empty()) {
                        send_event({
                            {"type",  "vedic.duplex.backchannel"},
                            {"delta", encode_pcm16(bc_pcm)},
                        });
                    }
                } else if (act == VEDIC_DUPLEX_ACTION_USER_TURN_END && auto_turn_detection && !assistant_speaking.load()) {
                    user_turn_pcm.insert(user_turn_pcm.end(), samples.begin() + off, samples.end());
                    if (deps.vedic_duplex->has_asr() && !user_turn_pcm.empty()) {
                        const std::string text_heard = deps.vedic_duplex->transcribe_turn_pcm(
                            user_turn_pcm, input_rate, language);
                        user_turn_pcm.clear();
                        if (!text_heard.empty()) {
                            std::string affect_prefix;
                            const char * rtone = affect_to_style_tag((int) last_user_affect.recommended_reply_tone);
                            active_reply_style = rtone ? rtone : "";
                            if (ensure_turn() && control(SERVER_CONTROL_ACTION_TEXT_APPEND, text_heard)) {
                                std::string item_id;
                                {
                                    std::lock_guard<std::mutex> lock(mutex);
                                    item_id      = "item_" + random_string();
                                    last_item_id = item_id;
                                }
                                send_event({
                                    {"type",       "conversation.item.input_audio_transcription.completed"},
                                    {"item_id",    item_id},
                                    {"transcript", text_heard},
                                    {"user_tone",  active_reply_style.empty() ? "neutral" : active_reply_style},
                                });
                                on_response_create(json::object());
                            }
                        }
                        return;
                    } else if (deps.cap.audio_stream && has_audio) {
                        const char * rtone = affect_to_style_tag((int) last_user_affect.recommended_reply_tone);
                        active_reply_style = rtone ? rtone : "";
                        on_response_create(json::object());
                        return;
                    } else {
                        const char * rtone = affect_to_style_tag((int) last_user_affect.recommended_reply_tone);
                        active_reply_style = rtone ? rtone : "";
                        send_event({
                            {"type",      "input_audio_buffer.speech_stopped"},
                            {"user_tone", active_reply_style.empty() ? "neutral" : active_reply_style},
                        });
                    }
                }
            }

            if (!assistant_speaking.load() && deps.vedic_duplex->has_asr()) {
                user_turn_pcm.insert(user_turn_pcm.end(), samples.begin(), samples.end());
                has_audio = true;
                n_turn_samples += (int64_t) samples.size();
                return;
            }
        }
#endif

        if (!deps.cap.audio_stream) {
            return;
        }
        if (!resample(samples) || samples.empty() || !ensure_turn()) {
            return;
        }
        const int64_t n = (int64_t) samples.size();
        if (control(SERVER_CONTROL_ACTION_AUDIO_APPEND, {}, std::move(samples))) {
            has_audio = true;
            n_turn_samples += n;
        }
    }

    bool resample(std::vector<float> & samples) {
        if (!resampler) {
            resampler.reset(mtmd_helper_resampler_init(input_rate, mtmd_get_audio_sample_rate(deps.mctx)));
            if (!resampler) {
                send_error("failed to initialize the audio resampler", "server_error");
                return false;
            }
        }
        const float * out = nullptr;
        const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
        if (n < 0) {
            send_error("failed to resample the audio", "server_error");
            return false;
        }
        if (out != samples.data()) {
            samples.assign(out, out + n);
        }
        return true;
    }

    // ends the audio of the open turn, it becomes a user item
    bool commit() {
        if (!has_audio) {
            send_error("input_audio_buffer.commit: the buffer is empty", "input_audio_buffer_commit_empty");
            return false;
        }
        if (!control(SERVER_CONTROL_ACTION_AUDIO_END)) {
            return false;
        }
        has_audio      = false;
        n_turn_samples = 0;

        std::lock_guard<std::mutex> lock(mutex);
        const json prev = last_item_id.empty() ? json(nullptr) : json(last_item_id);
        last_item_id = "item_" + random_string();
        send_event({{"type", "input_audio_buffer.committed"}, {"previous_item_id", prev}, {"item_id", last_item_id}});
        const json item = {{"id", last_item_id}, {"object", "realtime.item"}, {"type", "message"}, {"role", "user"},
                           {"status", "completed"}, {"content", json::array({{{"type", "input_audio"}}})}};
        send_event({{"type", "conversation.item.added"}, {"previous_item_id", prev}, {"item", item}});
        send_event({{"type", "conversation.item.done"},  {"previous_item_id", prev}, {"item", item}});
        return true;
    }

    void on_commit() {
        if (duplex) {
            send_error("input_audio_buffer.commit: the model answers while it listens, there is no turn to commit");
            return;
        }
        const int64_t n_audio = n_turn_samples;
        if (!commit() || type != "transcription") {
            return;
        }
        // transcription: the committed audio is transcribed on its own, then the slot is cleared for the next one
        {
            std::lock_guard<std::mutex> lock(mutex);
            transcribe_item_id = last_item_id;
            transcript.clear();
        }
        // some models (VibeVoice-ASR) take an instruction after the audio, with its length
        const auto * tmpls = deps.meta.chat_params.tmpls.get();
        common_chat_prompt_preset preset = common_chat_get_asr_prompt(tmpls, language, 0.0, prompt);
        if (preset.needs_audio_length) {
            preset = common_chat_get_asr_prompt(tmpls, language, (double) n_audio / mtmd_get_audio_sample_rate(deps.mctx), prompt);
        }
        const std::string after_audio = preset.media_first ? asr_user_text(preset) : "";

        server_control_response response;
        response.n_predict = max_output_tokens;
        response.out_mode  = MTMD_HELPER_GEN_AUDIO_OUT_TEXT;
        response.sampling  = response_sampling(nullptr);
        if (!control(SERVER_CONTROL_ACTION_RESPONSE_CREATE, after_audio + user_footer + assistant_header, {}, response)) {
            return;
        }
        control(SERVER_CONTROL_ACTION_CLEAR);
        turn_open = false;
        n_turns   = 0;
    }

    void on_item_create(const json & ev) {
        if (duplex) {
            send_error("conversation.item.create: the model only takes audio");
            return;
        }
        if (type == "transcription") {
            send_error("conversation.item.create: not supported in a transcription session");
            return;
        }
        const json item = ev.value("item", json::object());
        if (json_value(item, "type", std::string()) == "function_call_output") {
            on_tool_output(item);
            return;
        }
        if (json_value(item, "type", std::string()) != "message" || json_value(item, "role", std::string()) != "user") {
            send_error("conversation.item.create: only user messages and function call outputs are supported");
            return;
        }
        std::string text;
        for (const auto & part : item.value("content", json::array())) {
            const std::string t = json_value(part, "type", std::string());
            if (t != "input_text") {
                send_error("conversation.item.create: unsupported content type: " + t);
                return;
            }
            text += json_value(part, "text", std::string());
        }
        if (!ensure_turn() || !control(SERVER_CONTROL_ACTION_TEXT_APPEND, text)) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex);
        const json prev = last_item_id.empty() ? json(nullptr) : json(last_item_id);
        last_item_id = item.contains("id") && item["id"].is_string() ? item["id"].get<std::string>() : "item_" + random_string();
        const json out = {{"id", last_item_id}, {"object", "realtime.item"}, {"type", "message"}, {"role", "user"},
                          {"status", "completed"}, {"content", json::array({{{"type", "input_text"}, {"text", text}}})}};
        send_event({{"type", "conversation.item.added"}, {"previous_item_id", prev}, {"item", out}});
        send_event({{"type", "conversation.item.done"},  {"previous_item_id", prev}, {"item", out}});
    }

    // the result of a tool call of the last response, the next response answers it
    void on_tool_output(const json & item) {
        if (tools.empty() || n_turns == 0 || turn_open) {
            send_error("conversation.item.create: a function call output must follow the response that called it");
            return;
        }
        const std::string output = json_value(item, "output", std::string());
        if (!control(SERVER_CONTROL_ACTION_TEXT_APPEND, next_header + tool_header + output + tool_footer)) {
            return;
        }
        next_header.clear();
        tool_results = true;

        std::lock_guard<std::mutex> lock(mutex);
        const json prev = last_item_id.empty() ? json(nullptr) : json(last_item_id);
        last_item_id = item.contains("id") && item["id"].is_string() ? item["id"].get<std::string>() : "item_" + random_string();
        const json out = {{"id", last_item_id}, {"object", "realtime.item"}, {"type", "function_call_output"},
                          {"call_id", json_value(item, "call_id", std::string())}, {"output", output}, {"status", "completed"}};
        send_event({{"type", "conversation.item.added"}, {"previous_item_id", prev}, {"item", out}});
        send_event({{"type", "conversation.item.done"},  {"previous_item_id", prev}, {"item", out}});
    }

    void on_response_create(const json & ev) {
        if (duplex) {
            send_error("response.create: the model answers while it listens, its response opens with the first audio");
            return;
        }
        if (type == "transcription") {
            send_error("response.create: not supported in a transcription session");
            return;
        }
        if (!turn_open && !tool_results) {
            send_error("response.create: commit audio or create a message first", "conversation_empty");
            return;
        }
        mtmd_helper_gen_audio_out_mode mode = out_mode;
        const json resp = ev.value("response", json::object());
        if (resp.contains("output_modalities")) {
            std::string err;
            if (!parse_output_modalities(resp["output_modalities"], mode, err)) {
                send_error("response.create: " + err);
                return;
            }
        }
        if (!deps.cap.audio_gen && !(vedic_sidecar_active && deps.vedic_duplex->has_tts()) &&
            mode != MTMD_HELPER_GEN_AUDIO_OUT_TEXT && mode != MTMD_HELPER_GEN_AUDIO_OUT_AUTO) {
            send_error("response.create: the model cannot generate audio");
            return;
        }
        if (!deps.cap.text_gen && mode != MTMD_HELPER_GEN_AUDIO_OUT_AUDIO && mode != MTMD_HELPER_GEN_AUDIO_OUT_AUTO) {
            send_error("response.create: the model cannot generate text");
            return;
        }
        // If sidecar ASR buffered audio without an auto-commit yet, transcribe it now before generating
        if (vedic_sidecar_active && deps.vedic_duplex->has_asr() && !user_turn_pcm.empty()) {
            const std::string text_heard = deps.vedic_duplex->transcribe_turn_pcm(user_turn_pcm, input_rate, language);
            user_turn_pcm.clear();
            has_audio      = false;
            n_turn_samples = 0;
            if (!text_heard.empty()) {
                if (!ensure_turn() || !control(SERVER_CONTROL_ACTION_TEXT_APPEND, text_heard)) {
                    return;
                }
            }
        }
        // audio not committed yet belongs to this turn
        if (has_audio && deps.cap.audio_stream && !commit()) {
            return;
        }

        common_chat_tool_choice choice = tool_choice;
        if (resp.contains("tool_choice")) {
            std::string err;
            if (!parse_tool_choice(resp["tool_choice"], choice, err)) {
                send_error("response.create: " + err);
                return;
            }
        }

        // the gen-audio pipeline opens the response in the asked mode, after tool results the assistant turn opens right away
        const std::string prompt = (turn_open ? user_footer : "") + assistant_header;
        server_control_response response;
        response.n_predict = max_output_tokens;
        if (resp.contains("max_output_tokens") && !parse_max_output_tokens(resp["max_output_tokens"], response.n_predict)) {
            send_error("response.create: max_output_tokens must be an integer or \"inf\"");
            return;
        }
        response.out_mode = mode;
        response.lang     = out_language;
        response.voice    = out_voice;

        // with tools, the output goes through the tool call parser of the chat template and its grammar
        std::optional<common_chat_session> chat;
        if (!tools.empty()) {
            common_chat_msg user;
            user.role    = "user";
            user.content = "@@USER@@";
            common_chat_templates_inputs inputs = chat_inputs({user}, true);
            inputs.tool_choice         = choice;
            inputs.parallel_tool_calls = true;
            try {
                chat.emplace(deps.meta.chat_params.tmpls.get(), deps.vocab, inputs);
            } catch (const std::exception & e) {
                send_error(std::string("response.create: ") + e.what(), "server_error");
                return;
            }
        }
        response.sampling = response_sampling(chat ? &*chat : nullptr);

        open_response(mode, chat ? &*chat : nullptr);
        barge_in_abort.store(false);
        live_playback_gain.store(1.0f);
        assistant_speaking.store(true);
        {
            std::lock_guard<std::mutex> lock(mutex);
            clause_buf.clear();
            turn_words.clear();
            first_clause_sent    = false;
            first_audio_recorded = false;
            tts_timeline_ms      = 0.0;
            tts_char_cursor      = 0;
        }
        // When sidecar Vedic-Kokoro drives speech, the Brain LLM itself generates text tokens
        server_control_response slot_resp = response;
        if (vedic_sidecar_active && !deps.cap.audio_gen) {
            slot_resp.out_mode = MTMD_HELPER_GEN_AUDIO_OUT_TEXT;
        }
        if (!control(SERVER_CONTROL_ACTION_RESPONSE_CREATE, prompt, {}, slot_resp)) {
            assistant_speaking.store(false);
            return;
        }
        // the response ends the turn, its tokens are in the slot; the footer goes in before the next turn
        next_header  = assistant_footer;
        turn_open    = false;
        tool_results = false;
        n_turns++;
    }

    // the results that follow belong to a new response
    void open_response(mtmd_helper_gen_audio_out_mode mode, common_chat_session * chat = nullptr) {
        std::lock_guard<std::mutex> lock(mutex);
        response_id      = "resp_" + random_string();
        response_item_id = "item_" + random_string();
        response_text.clear();
        parts       = json::array();
        idx_text    = -1;
        idx_audio   = -1;
        output      = json::array();
        idx_message = -1;
        call_items.clear();
        parse.reset();
        if (chat) {
            parse.emplace(std::move(*chat));
        }
        send_event({{"type", "response.created"}, {"response", {{"id", response_id}, {"object", "realtime.response"},
                    {"status", "in_progress"}, {"output_modalities", output_modalities_json(mode)}, {"output", json::array()}}}});
    }

    void on_session_update(const json & ev) {
        const json session = ev.value("session", json::object());
        if (!session.is_object()) {
            send_error("session.update: session must be an object");
            return;
        }
        if (session.contains("type") && session["type"].is_string() && session["type"] != type) {
            const std::string t = session["type"];
            if (t != "realtime" && t != "transcription") {
                send_error("session.update: unknown session type " + t);
                return;
            }
            if (duplex) {
                send_error("session.update: the model only holds \"realtime\" sessions");
                return;
            }
            if (started) {
                send_error("session.update: the session type cannot change after the first audio or message");
                return;
            }
            type = t;
        }
        if (session.contains("instructions") && session["instructions"].is_string()) {
            if (started) {
                send_error("session.update: instructions cannot change after the first audio or message");
            } else {
                instructions = session["instructions"];
            }
        }
        if (session.contains("output_modalities")) {
            std::string err;
            if (!parse_output_modalities(session["output_modalities"], out_mode, err)) {
                send_error("session.update: " + err);
                return;
            }
        }
        if (session.contains("tools")) {
            std::string err;
            if (started) {
                send_error("session.update: tools cannot change after the first audio or message");
            } else if (!parse_tools(session["tools"], tools, err)) {
                send_error("session.update: " + err);
                return;
            } else {
                tools_json = session["tools"];
            }
        }
        if (session.contains("tool_choice")) {
            std::string err;
            if (!parse_tool_choice(session["tool_choice"], tool_choice, err)) {
                send_error("session.update: " + err);
                return;
            }
        }
        if (session.contains("max_output_tokens") && !parse_max_output_tokens(session["max_output_tokens"], max_output_tokens)) {
            send_error("session.update: max_output_tokens must be an integer or \"inf\"");
            return;
        }
        const json audio = session.value("audio", json::object());
        const json in    = audio.value("input", json::object());
        if (in.contains("format") && in["format"].is_object()) {
            const int rate = json_value(in["format"], "rate", input_rate);
            if (rate < 8000 || rate > 192000) {
                send_error("session.update: the input audio rate must be between 8000 and 192000 Hz");
                return;
            }
            if (rate != input_rate) {
                input_rate = rate;
                resampler.reset();
            }
        }
        if (in.contains("transcription") && in["transcription"].is_object()) {
            language = json_value(in["transcription"], "language", language);
            prompt   = json_value(in["transcription"], "prompt",   prompt);
        }
        const json td_obj = in.contains("turn_detection") ? in["turn_detection"]
                          : (session.contains("turn_detection") ? session["turn_detection"] : json());
        if (in.contains("turn_detection") || session.contains("turn_detection")) {
            if (td_obj.is_null()) {
                auto_turn_detection = false;
            } else if (td_obj.is_object()) {
                auto_turn_detection  = true;
                backchannels_enabled = json_value(td_obj, "backchannel",      backchannels_enabled);
                affect_mirroring     = json_value(td_obj, "affect_mirroring", affect_mirroring);
            }
        }
        const json out = audio.value("output", json::object());
        if (out.contains("voice") || out.contains("language") || session.contains("voice")) {
            std::string voice = out_voice;
            if (out.contains("voice") || session.contains("voice")) {
                // string or {"id": name}
                const json & v = out.contains("voice") ? out["voice"] : session["voice"];
                voice = v.is_object() ? json_value(v, "id", std::string()) : v.is_string() ? v.get<std::string>() : std::string();
            }
            const std::string lang = json_value(out, "language", out_language);
            const auto & voices = deps.meta.tts_voices;
            if (!voice.empty() && !vedic_sidecar_active && !voices.empty() &&
                std::find(voices.begin(), voices.end(), voice) == voices.end()) {
                send_error("session.update: unknown voice \"" + voice + "\", see \"voices\" in GET /props");
                return;
            }
            if (started && (voice != out_voice || lang != out_language)) {
                send_error("session.update: the output voice and language cannot change after the first audio or message");
                return;
            }
            out_voice    = voice;
            out_language = lang;
        }
        if (!duplex && !started && !configure()) {
            send_error("the chat template does not fit the realtime turn format", "server_error");
            return;
        }
        send_event({{"type", "session.updated"}, {"session", session_json()}});
    }

    // turn text of the session type, before anything went into the slot
    bool configure() {
        const std::string saved = instructions;
        if (type == "transcription") {
            const auto preset = common_chat_get_asr_prompt(deps.meta.chat_params.tmpls.get(), language);
            instructions = preset.system;
        } else if (deps.cap.audio_gen) {
            const std::string speech = common_chat_get_speech_system_prompt(deps.meta.chat_params.tmpls.get(), out_language, out_voice);
            if (!speech.empty()) {
                instructions = instructions.empty() ? speech : speech + "\n" + instructions;
            }
        }
        const bool ok = derive_turn_text();
        instructions = saved;
        return ok;
    }

    void handle(const std::string & msg) {
        json ev;
        try {
            ev = json::parse(msg);
        } catch (const std::exception &) {
            send_error("invalid JSON");
            return;
        }
        const std::string t = json_value(ev, "type", std::string());
        if (t == "session.update" || t == "transcription_session.update") {
            on_session_update(ev);
        } else if (t == "input_audio_buffer.append") {
            on_append(ev);
        } else if (t == "input_audio_buffer.commit") {
            on_commit();
        } else if (t == "input_audio_buffer.clear") {
            // the audio already went into the conversation
            send_event({{"type", "input_audio_buffer.cleared"}});
        } else if (t == "conversation.item.create") {
            on_item_create(ev);
        } else if (t == "response.create") {
            on_response_create(ev);
        } else if (t == "response.cancel") {
            control(SERVER_CONTROL_ACTION_RESPONSE_CANCEL);
            if (duplex) {
                // the next audio opens another response, once the results of this one are out
                std::unique_lock<std::mutex> lock(mutex);
                duplex_done.wait_for(lock, std::chrono::seconds(10), [this]() { return !duplex_open || closed.load(); });
            }
        } else {
            send_error("unknown event type: " + t);
        }
    }

    //
    // results of the slot
    //

    static std::string encode_pcm16(const std::vector<float> & samples) {
        return base64::encode(pcm_f32_to_s16(samples.data(), samples.size()));
    }

    // the message item of the response is added with its first delta
    void open_message() {
        if (idx_message >= 0) {
            return;
        }
        idx_message = (int) output.size();
        output.push_back({{"id", response_item_id}, {"object", "realtime.item"}, {"type", "message"}, {"role", "assistant"},
                          {"status", "in_progress"}, {"content", json::array()}});
        send_event({{"type", "response.output_item.added"}, {"response_id", response_id}, {"output_index", idx_message},
                    {"item", output[idx_message]}});
    }

    // a part of the message is opened on its first delta, in order of appearance
    int open_part(const char * part_type) {
        open_message();
        json part = std::string(part_type) == "output_text" ? json{{"type", part_type}, {"text", ""}} : json{{"type", part_type}, {"transcript", ""}};
        parts.push_back(part);
        send_event({{"type", "response.content_part.added"}, {"response_id", response_id}, {"item_id", response_item_id},
                    {"output_index", idx_message}, {"content_index", parts.size() - 1}, {"part", part}});
        return (int) parts.size() - 1;
    }

    void on_text(const std::string & text) {
        if (idx_text < 0) {
            idx_text = open_part("output_text");
        }
        response_text += text;
        send_event({{"type", "response.output_text.delta"}, {"response_id", response_id}, {"item_id", response_item_id},
                    {"output_index", idx_message}, {"content_index", idx_text}, {"delta", text}});
        if (vedic_sidecar_active && deps.vedic_duplex->has_tts() && !barge_in_abort.load()) {
            clause_buf += text;
            flush_sidecar_tts_clause(false);
        }
    }

    // a tool call is an output item of its own: its name comes first, then its arguments
    void on_tool_call(const common_chat_msg_diff & diff) {
        auto it = call_items.find(diff.tool_call_index);
        if (it == call_items.end()) {
            const int idx = (int) output.size();
            it = call_items.emplace(diff.tool_call_index, idx).first;
            output.push_back({{"id", "item_" + random_string()}, {"object", "realtime.item"}, {"type", "function_call"},
                              {"status", "in_progress"}, {"name", diff.tool_call_delta.name},
                              {"call_id", diff.tool_call_delta.id}, {"arguments", ""}});
            send_event({{"type", "response.output_item.added"}, {"response_id", response_id}, {"output_index", idx},
                        {"item", output[idx]}});
        }
        if (diff.tool_call_delta.arguments.empty()) {
            return;
        }
        json & item = output[it->second];
        item["arguments"] = item["arguments"].get<std::string>() + diff.tool_call_delta.arguments;
        send_event({{"type", "response.function_call_arguments.delta"}, {"response_id", response_id}, {"item_id", item["id"]},
                    {"output_index", it->second}, {"call_id", item["call_id"]}, {"delta", diff.tool_call_delta.arguments}});
    }

    void on_result(const server_task_result_realtime & res) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!transcribe_item_id.empty()) {
            if (!res.content.empty()) {
                transcript += res.content.text;
                send_event({{"type", "conversation.item.input_audio_transcription.delta"}, {"item_id", transcribe_item_id},
                            {"content_index", 0}, {"delta", res.content.text}});
            }
            if (res.response_done) {
                send_event({{"type", "conversation.item.input_audio_transcription.completed"}, {"item_id", transcribe_item_id},
                            {"content_index", 0}, {"transcript", transcript}});
                transcribe_item_id.clear();
            }
            return;
        }

        // with tools, the text goes through the parser: content and tool calls
        std::vector<common_chat_msg_diff> diffs;
        if (parse) {
            if (!res.content.empty() || res.response_done) {
                parse->update_chat_msg(res.content, !res.response_done, diffs, true);
            }
        } else if (!res.content.empty()) {
            diffs.emplace_back();
            diffs.back().content_delta = res.content.text;
        }
        for (const auto & diff : diffs) {
            if (!diff.content_delta.empty()) {
                on_text(diff.content_delta);
            }
            if (diff.tool_call_index != std::string::npos) {
                on_tool_call(diff);
            }
        }
        if (!res.audio.empty()) {
            if (idx_audio < 0) {
                idx_audio = open_part("output_audio");
            }
            send_event({{"type", "response.output_audio.delta"}, {"response_id", response_id}, {"item_id", response_item_id},
                        {"output_index", idx_message}, {"content_index", idx_audio}, {"delta", encode_pcm16(res.audio)}});
        }
        if (!res.response_done) {
            return;
        }
        if (vedic_sidecar_active && deps.vedic_duplex->has_tts() && !res.cancelled && !barge_in_abort.load()) {
            flush_sidecar_tts_clause(true);
        }
        assistant_speaking.store(false);

        const std::string status = res.cancelled ? "cancelled" : "completed";
        if (idx_message >= 0) {
            const json base = {{"response_id", response_id}, {"item_id", response_item_id}, {"output_index", idx_message}};
            for (size_t i = 0; i < parts.size(); i++) {
                json ev = base;
                ev["content_index"] = i;
                if ((int) i == idx_text) {
                    parts[i]["text"] = response_text;
                    ev["type"]       = "response.output_text.done";
                    ev["text"]       = response_text;
                } else {
                    ev["type"] = "response.output_audio.done";
                }
                send_event(ev);
                ev.erase("text");
                ev["type"] = "response.content_part.done";
                ev["part"] = parts[i];
                send_event(ev);
            }
            output[idx_message]["content"] = parts;
        }
        for (const auto & [index, idx] : call_items) {
            json & item = output[idx];
            send_event({{"type", "response.function_call_arguments.done"}, {"response_id", response_id}, {"item_id", item["id"]},
                        {"output_index", idx}, {"call_id", item["call_id"]}, {"name", item["name"]}, {"arguments", item["arguments"]}});
        }
        for (size_t i = 0; i < output.size(); i++) {
            output[i]["status"] = status;
            send_event({{"type", "response.output_item.done"}, {"response_id", response_id}, {"output_index", i}, {"item", output[i]}});
            last_item_id = output[i]["id"];
        }
        send_event({{"type", "response.done"}, {"response", {{"id", response_id}, {"object", "realtime.response"}, {"status", status},
                    {"output", output}, {"usage", {{"output_tokens", res.n_decoded}}}}}});
        parse.reset();
        duplex_open = false;
        duplex_done.notify_all();
    }

    //
    // session
    //

    void run() {
        const int mrate = deps.mctx ? mtmd_get_audio_sample_rate(deps.mctx) : -1;
        if (mrate > 0) {
            input_rate = mrate;
        } else if (vedic_sidecar_active && deps.vedic_duplex->has_asr()) {
            input_rate = deps.vedic_duplex->asr_sample_rate();
        } else {
            input_rate = 16000;
        }
        if (deps.cap.audio_gen) {
            output_rate = mtmd_gen_audio_get_info(deps.mctx).sample_rate;
        } else if (vedic_sidecar_active && deps.vedic_duplex->has_tts()) {
            output_rate = deps.vedic_duplex->tts_sample_rate();
        }
        if (!duplex && !configure()) {
            send_error("the chat template does not fit the realtime turn format", "server_error");
            conn.close();
            return;
        }

        server_response_reader rd(deps.queue_tasks, deps.queue_results, 1);
        {
            server_task task(SERVER_TASK_TYPE_REALTIME);
            task.id                       = rd.get_new_id();
            task.params.sampling          = deps.params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = id;
            task.params.oaicompat_model   = deps.meta.model_name;
            rd.post_task(std::move(task));
        }
        // the slot answers once it holds the session
        {
            auto result = rd.next([this]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event({{"type", "session.created"}, {"session", session_json()}});

        // client events are handled on this thread, results are sent from the loop below
        std::thread reader([this]() {
            std::string msg;
            while (conn.read(msg) != 0) {
                try {
                    handle(msg);
                } catch (const std::exception & e) {
                    send_error(e.what(), "server_error");
                }
            }
            closed = true;
            conn.close();
        });

        while (true) {
            auto result = rd.next([this]() { return !conn.is_open(); });
            if (!result) {
                break;
            }
            if (result->is_error()) {
                send_error(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * res = dynamic_cast<server_task_result_realtime *>(result.get())) {
                try {
                    on_result(*res);
                } catch (const std::exception & e) {
                    send_error(e.what(), "server_error");
                    break;
                }
            }
        }

        closed = true;
        conn.close();
        reader.join();
    }
};

} // namespace

void server_realtime_conversation(const server_realtime_deps & deps, server_http_context::ws_conn & conn) {
    realtime_conversation session(deps, conn);
    session.run();
}

//
// server_realtime_slot
//

server_realtime_slot::server_realtime_slot(llama_context * ctx, mtmd_context * mctx, llama_seq_id seq_id, int32_t n_ctx,
                                           const common_params_sampling & sampling, server_response & queue_results, int id_task, int index)
    : ctx(ctx), model(llama_get_model(ctx)), vocab(llama_model_get_vocab(llama_get_model(ctx))), mctx(mctx), seq_id(seq_id),
      n_ctx(n_ctx), sampling(sampling), queue_results(queue_results), id_task(id_task), index(index) {
    if (mctx && mtmd_gen_audio_get_info(mctx).type != MTMD_GEN_AUDIO_TYPE_NONE) {
        gen.init(ctx, mctx);
    }
    duplex = mtmd_helper_get_capabilities(model, mctx).audio_duplex;
}

void server_realtime_slot::push(server_realtime_op && op) {
    ops.push_back(std::move(op));
}

void server_realtime_slot::cancel() {
    if (duplex) {
        // in order with the audio: the response of a full duplex model may still be opening
        ops.push_back({SERVER_CONTROL_ACTION_RESPONSE_CANCEL, {}, {}, {}});
        return;
    }
    cancelled = responding;
}

bool server_realtime_slot::is_idle() const {
    if (duplex) {
        // a full duplex response waits for the next audio
        return ops.empty() && !(responding && duplex_pending);
    }
    return ops.empty() && !responding;
}

bool server_realtime_slot::fail(const std::string & msg, enum error_type type) {
    error      = msg;
    error_type = type;
    return false;
}

common_chat_input server_realtime_take_text(common_chat_input & pending) {
    const size_t n_ready = validate_utf8(pending.text);
    if (n_ready == pending.size()) {
        return std::exchange(pending, {});
    }
    common_chat_input content = pending.substr(0, n_ready);
    pending = pending.substr(n_ready);
    return content;
}

void server_realtime_slot::send_result(std::vector<float> audio, bool response_done) {
    common_chat_input content = server_realtime_take_text(pending);
    if (content.empty() && audio.empty() && !response_done) {
        return;
    }
    auto res = std::make_unique<server_task_result_realtime>();
    res->id            = id_task;
    res->index         = index;
    res->content       = std::move(content);
    res->audio         = std::move(audio);
    res->response_done = response_done;
    res->cancelled     = response_done && cancelled;
    res->n_decoded     = n_decoded;
    queue_results.send(std::move(res));
}

// appends tokens or embedding rows to the conversation, logits of the last one if asked
bool server_realtime_slot::decode(const llama_token * tokens, const float * rows, int32_t n, bool logits_last) {
    const int32_t n_embd  = llama_model_n_embd_inp(model);
    const int32_t n_batch = llama_n_batch(ctx);
    // a full duplex model attends to a sliding window, its stream has no end
    if (!duplex && n_past + n >= n_ctx) {
        return fail("the conversation does not fit in the context", ERROR_TYPE_EXCEED_CONTEXT_SIZE);
    }
    common_batch batch(ctx);
    for (int32_t i = 0; i < n; i++) {
        const llama_pos pos    = n_past + i;
        const bool      output = logits_last && i == n - 1;
        if (rows) {
            // M-RoPE: one position per section, all equal for audio rows
            llama_pos pos_embd[GGML_MROPE_SECTIONS];
            std::fill(pos_embd, pos_embd + GGML_MROPE_SECTIONS, pos);
            const llama_embd e = { rows + (size_t) i * n_embd, 1, (size_t) n_embd };
            batch.add_embd(e, pos_embd, seq_id, output);
        } else {
            batch.add(tokens[i], pos, seq_id, output);
        }
    }
    for (int32_t i = 0; i < n; i += n_batch) {
        const int32_t n_cur = std::min(n_batch, n - i);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get_sub_batch(i, n_cur)) != 0) {
            return fail("failed to decode the conversation");
        }
    }
    n_past += n;
    return true;
}

// decodes the rows the audio stream has ready
bool server_realtime_slot::audio_rows() {
    while (true) {
        const int32_t n = mtmd_audio_stream_step(stream.get(), LLAMA_TOKEN_NULL);
        if (n == -2) {
            return fail("audio stream error");
        }
        if (n <= 0) {
            return true;
        }
        if (!decode(nullptr, mtmd_audio_stream_get_output_embd(stream.get()), n, false)) {
            return false;
        }
    }
}

// samples the next text token of a response from the logits of the slot's own last decode; several slots
// respond in turns on the same context, so this runs before any other slot decodes
void server_realtime_slot::sample_next() {
    sampled = LLAMA_TOKEN_NULL;
    if (gen.valid() && !gen.next_is_text()) {
        return;
    }
    sampled = common_sampler_sample(smpl.get(), ctx, -1);
    common_sampler_accept(smpl.get(), sampled, true);
}

bool server_realtime_slot::response_start(const server_realtime_op & op) {
    auto sparams = op.response.sampling;
    n_predict = op.response.n_predict;
    n_decoded = 0;
    cancelled = false;
    pending   = {};

    if (gen.valid()) {
        // the gen-audio pipeline continues the conversation and follows the model's text/audio switching
        mtmd_helper::gen_audio::inp inp;
        inp.set_prompt(op.text);
        inp.data.seq_id   = seq_id;
        inp.data.n_past   = n_past;
        inp.data.seed     = sampling.seed;
        inp.data.stream   = true;
        inp.data.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
        inp.data.out_mode = op.response.out_mode;
        inp.set_lang(op.response.lang);
        // predefined voice -> speaker ref, LFM3 uses the system prompt instead
        if (!op.response.voice.empty() && mtmd_gen_audio_get_info(mctx).n_voices > 0) {
            mtmd::bitmap_ptr voice(mtmd_gen_audio_get_voice(mctx, op.response.voice.c_str()));
            if (!voice) {
                return fail("unknown voice \"" + op.response.voice + "\"", ERROR_TYPE_INVALID_REQUEST);
            }
            inp.set_speaker_ref(std::move(voice));
        }
        if (gen.set_input(inp.get()) != 0) {
            return fail("failed to start the response");
        }
        // the pipeline may bias some text tokens, e.g. the switch to audio of a text-only response
        for (const auto & b : gen.logit_bias()) {
            sparams.logit_bias.push_back(b);
        }
        int32_t ret;
        while ((ret = gen.step_prompt(llama_n_batch(ctx))) > 0) {
        }
        if (ret < 0) {
            return fail("failed to start the response");
        }
        const float * h = llama_get_embeddings_ith(ctx, -1);
        h_state.assign(h, h + llama_model_n_embd(model));
    } else {
        const llama_tokens toks = common_tokenize(vocab, op.text, false, true);
        if (toks.empty()) {
            return fail("failed to start the response");
        }
        if (!decode(toks.data(), nullptr, (int32_t) toks.size(), true)) {
            return false;
        }
    }
    n_past_resp_start = n_past;
    resp_char_bytes   = 0;
    char_to_kv_pos.clear();
    smpl.reset(common_sampler_init(model, sparams));
    preserved = sparams.preserved_tokens;
    // the logits of the last decode are this slot's only until another slot decodes
    sample_next();
    responding = true;
    return true;
}

// control tokens stay out of the text, except the preserved ones the client parses (tool calls)
std::string server_realtime_slot::piece(llama_token tok) const {
    const bool p = preserved.count(tok) > 0;
    return p || !llama_vocab_is_control(vocab, tok) ? common_token_to_piece(vocab, tok, p) : "";
}

// one text token or audio frame of the response being generated
bool server_realtime_slot::response_step() {
    bool stop = false;
    std::vector<float> audio;

    if (gen.valid()) {
        const float * h_next = nullptr;
        if (gen.step_gen(sampled, h_state.data(), &h_next, &stop) != 0) {
            return fail("response generation failed");
        }
        if (sampled != LLAMA_TOKEN_NULL && !stop) {
            pending.append(piece(sampled), sampled);
        }
        if (h_next) {
            h_state.assign(h_next, h_next + llama_model_n_embd(model));
        }
    } else {
        stop = llama_vocab_is_eog(vocab, sampled);
        if (!stop) {
            const std::string p_str = piece(sampled);
            pending.append(p_str, sampled);
            if (!decode(&sampled, nullptr, 1, true)) {
                return false;
            }
            resp_char_bytes += p_str.size();
            char_to_kv_pos.emplace_back(resp_char_bytes, n_past);
        }
    }
    n_decoded++;

    // the pipeline decodes on its own, the response ends before the context is full
    const bool ctx_full = gen.valid() ?
        llama_memory_seq_pos_max(llama_get_memory(ctx), seq_id) + 2 >= n_ctx :
        n_past + 1 >= n_ctx;
    const bool done = stop || cancelled || ctx_full || (n_predict > 0 && n_decoded >= n_predict);
    if (!done) {
        sample_next();
    }
    if (gen.valid()) {
        if (done) {
            gen.flush();
        }
        int32_t sample_rate = 0;
        const char * data   = nullptr;
        size_t data_len     = 0;
        if (gen.get_output(&sample_rate, &data, &data_len) == 0 && data_len > 0) {
            audio.assign((const float *) data, (const float *) data + data_len / sizeof(float));
        }
    }
    send_result(std::move(audio));
    if (done) {
        if (gen.valid()) {
            // the pipeline decoded the response, the sequence ends where it stopped
            n_past = llama_memory_seq_pos_max(llama_get_memory(ctx), seq_id) + 1;
        }
        response_end();
    }
    return true;
}

void server_realtime_slot::response_end() {
    pending = {};
    send_result({}, true);
    responding = false;
    cancelled  = false;
}

//
// full duplex (e.g. Hibiki): one row per frame of input audio, the model speaks while it listens
// row = the stream row (input audio + previous text token) + the embedding of the audio generated at the previous frame
//

bool server_realtime_slot::duplex_start() {
    // the cells past the window are reused, the window itself must fit
    const int32_t n_swa = llama_model_n_swa(model);
    if (n_ctx < n_swa) {
        return fail("the context of a slot (" + std::to_string(n_ctx) + ") must hold the attention window of the model (" +
                    std::to_string(n_swa) + "), see -c and -np");
    }
    stream.reset(mtmd_audio_stream_init(mctx, mtmd_audio_stream_params_default()));
    if (!stream) {
        return fail("failed to initialize the audio stream");
    }
    mtmd_helper::gen_audio::inp inp;
    inp.data.seq_id   = seq_id;
    inp.data.seed     = sampling.seed;
    inp.data.stream   = true;
    inp.data.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
    if (gen.set_input(inp.get()) != 0 || gen.step_prompt(llama_n_batch(ctx)) != 0) {
        return fail("failed to start the response");
    }
    llama_memory_seq_rm(llama_get_memory(ctx), seq_id, -1, -1);
    n_past    = 0;
    n_decoded = 0;
    sampled   = LLAMA_TOKEN_NULL;
    pending   = {};
    h_state.assign(llama_model_n_embd_inp(model), 0.0f);
    smpl.reset(common_sampler_init(model, sampling));
    responding = true;
    cancelled  = false;
    return true;
}

bool server_realtime_slot::duplex_frame() {
    const int32_t n = mtmd_audio_stream_step(stream.get(), sampled);
    if (n == -2) {
        return fail("audio stream error");
    }
    if (n <= 0) {
        duplex_pending = false;
        return true;
    }
    GGML_ASSERT(n == 1);

    // the model was trained on streams no longer than its window, so it always saw their start (it acts as an attention sink)
    // once the window is full: the first rows stay, the oldest rows after them go and the rest shifts back, like StreamingLLM
    llama_memory_t mem   = llama_get_memory(ctx);
    const int32_t  n_swa = llama_model_n_swa(model);
    if (n_swa > 0 && n_past >= n_swa && llama_memory_can_shift(mem)) {
        const int32_t n_discard = n_swa / duplex_discard_div;
        llama_memory_seq_rm (mem, seq_id, duplex_n_keep, duplex_n_keep + n_discard);
        llama_memory_seq_add(mem, seq_id, duplex_n_keep + n_discard, -1, -n_discard);
        n_past -= n_discard;
    }

    const float * row = mtmd_audio_stream_get_output_embd(stream.get());
    std::vector<float> inp(row, row + h_state.size());
    for (size_t i = 0; i < inp.size(); i++) {
        inp[i] += h_state[i];
    }
    if (!decode(nullptr, inp.data(), 1, true)) {
        return false;
    }
    sampled = common_sampler_sample(smpl.get(), ctx, -1);
    common_sampler_accept(smpl.get(), sampled, true);

    // copy the hidden state before any other slot decodes
    const float * h = llama_get_embeddings_ith(ctx, -1);
    std::vector<float> h_cur(h, h + llama_model_n_embd(model));
    const float * fb = nullptr;
    if (gen.step_gen(sampled, h_cur.data(), &fb) != 0 || fb == nullptr) {
        return fail("response generation failed");
    }
    h_state.assign(fb, fb + h_state.size());
    n_decoded++;

    pending.append(piece(sampled), sampled);
    std::vector<float> audio;
    int32_t sample_rate = 0;
    const char * data   = nullptr;
    size_t data_len     = 0;
    if (gen.get_output(&sample_rate, &data, &data_len) == 0 && data_len > 0) {
        audio.assign((const float *) data, (const float *) data + data_len / sizeof(float));
    }
    send_result(std::move(audio));
    return true;
}

bool server_realtime_slot::duplex_update() {
    while (!ops.empty()) {
        server_realtime_op op = std::move(ops.front());
        ops.pop_front();
        switch (op.action) {
            case SERVER_CONTROL_ACTION_AUDIO_APPEND:
                {
                    // the first audio opens the response
                    if (!responding && !duplex_start()) {
                        return false;
                    }
                    mtmd_audio_stream_push(stream.get(), op.audio.data(), op.audio.size());
                    duplex_pending = true;
                } break;
            case SERVER_CONTROL_ACTION_RESPONSE_CANCEL:
                {
                    // the audio after it opens another response
                    if (responding) {
                        stream.reset();
                        gen.reset();
                        duplex_pending = false;
                        cancelled      = true;
                        response_end();
                    }
                } break;
            default:
                break;
        }
    }
    return !responding || !duplex_pending || duplex_frame();
}

bool server_realtime_slot::update() {
    llama_set_embeddings(ctx, gen.valid());

    if (duplex) {
        return duplex_update();
    }

    if (responding) {
        return response_step();
    }

    while (!ops.empty() && !responding) {
        server_realtime_op op = std::move(ops.front());
        ops.pop_front();
        switch (op.action) {
            case SERVER_CONTROL_ACTION_TEXT_APPEND:
                {
                    const llama_tokens toks = common_tokenize(vocab, op.text, false, true);
                    if (!toks.empty() && !decode(toks.data(), nullptr, (int32_t) toks.size(), false)) {
                        return false;
                    }
                } break;
            case SERVER_CONTROL_ACTION_AUDIO_APPEND:
                {
                    if (!stream) {
                        stream.reset(mtmd_audio_stream_init(mctx, mtmd_audio_stream_params_default()));
                        if (!stream) {
                            return fail("failed to initialize the audio stream");
                        }
                    }
                    mtmd_audio_stream_push(stream.get(), op.audio.data(), op.audio.size());
                    if (!audio_rows()) {
                        return false;
                    }
                } break;
            case SERVER_CONTROL_ACTION_AUDIO_COMMIT:
            case SERVER_CONTROL_ACTION_AUDIO_END:
                {
                    // the end of the audio of a turn
                    if (stream) {
                        mtmd_audio_stream_flush(stream.get(), true);
                        if (!audio_rows()) {
                            return false;
                        }
                        stream.reset();
                    }
                } break;
            case SERVER_CONTROL_ACTION_RESPONSE_CREATE:
                {
                    if (!response_start(op)) {
                        return false;
                    }
                } break;
            case SERVER_CONTROL_ACTION_VEDIC_ROLLBACK:
                {
                    // Syllable-exact KV cache rollback after user barge-in:
                    // op.text format: "<heard_char_bytes>\n<assistant_footer>"
                    const size_t nl = op.text.find('\n');
                    const size_t heard_bytes = (size_t) std::strtoull(op.text.substr(0, nl).c_str(), nullptr, 10);
                    const std::string footer = (nl != std::string::npos) ? op.text.substr(nl + 1) : std::string();

                    llama_pos pos_cut = n_past_resp_start;
                    for (const auto & kv : char_to_kv_pos) {
                        if (kv.first <= heard_bytes) {
                            pos_cut = kv.second;
                        } else {
                            break;
                        }
                    }
                    if (pos_cut < n_past) {
                        llama_memory_seq_rm(llama_get_memory(ctx), seq_id, pos_cut, -1);
                        n_past = pos_cut;
                    }
                    if (!footer.empty() && n_past_resp_start > 0) {
                        const llama_tokens ftoks = common_tokenize(vocab, footer, false, true);
                        if (!ftoks.empty() && !decode(ftoks.data(), nullptr, (int32_t) ftoks.size(), false)) {
                            return false;
                        }
                    }
                } break;
            case SERVER_CONTROL_ACTION_CLEAR:
                {
                    llama_memory_seq_rm(llama_get_memory(ctx), seq_id, -1, -1);
                    stream.reset();
                    n_past = 0;
                    n_past_resp_start = 0;
                    resp_char_bytes   = 0;
                    char_to_kv_pos.clear();
                } break;
            default:
                break;
        }
    }
    return true;
}

//
// server_vedic_duplex_engine: Sidecar Vedic-Kokoro TTS + Optional Streaming ASR
//

struct server_vedic_duplex_engine::impl {
    bool is_enabled = false;

    // Sidecar TTS (Vedic-Kokoro or any mtmd TTS)
    std::mutex                    tts_mtx;
    common_init_result_ptr        tts_init;
    llama_model *                 tts_model = nullptr;
    llama_context *               tts_lctx  = nullptr;
    mtmd::context_ptr             tts_mctx;
    common_chat_templates_ptr     tts_tmpls;
    mtmd_helper::gen_audio        tts_gen;
    mtmd_gen_audio_info           tts_info{};
    float                         last_applied_gain = 1.0f;

    std::mutex                                           bc_mtx;
    std::unordered_map<std::string, std::vector<float>>  bc_cache;

    // Optional Sidecar ASR (Voxtral-Realtime / LFM2-Audio / Ultravox / Whisper via mtmd)
    std::mutex                    asr_mtx;
    common_init_result_ptr        asr_init;
    llama_model *                 asr_model = nullptr;
    llama_context *               asr_lctx  = nullptr;
    const llama_vocab *           asr_vocab = nullptr;
    mtmd::context_ptr             asr_mctx;
    common_chat_templates_ptr     asr_tmpls;
    mtmd_helper_cap               asr_cap{};
    llama_tokens                  asr_rt_prompt;
    int                           asr_rate = 16000;
};

server_vedic_duplex_engine::server_vedic_duplex_engine() : pimpl(std::make_unique<impl>()) {}
server_vedic_duplex_engine::~server_vedic_duplex_engine() = default;

bool server_vedic_duplex_engine::enabled() const {
    return pimpl && pimpl->is_enabled;
}

bool server_vedic_duplex_engine::has_tts() const {
    return pimpl && pimpl->tts_mctx != nullptr && pimpl->tts_gen.valid();
}

bool server_vedic_duplex_engine::has_asr() const {
    return pimpl && pimpl->asr_mctx != nullptr && pimpl->asr_lctx != nullptr;
}

int server_vedic_duplex_engine::tts_sample_rate() const {
    if (!has_tts()) {
        return 24000;
    }
    const bool studio_48k = (std::getenv("VEDIC_KOKORO_48K") != nullptr &&
                             std::strcmp(std::getenv("VEDIC_KOKORO_48K"), "1") == 0);
    if (studio_48k && pimpl->tts_info.type == MTMD_GEN_AUDIO_TYPE_KOKORO) {
        return 48000;
    }
    return pimpl->tts_info.sample_rate > 0 ? pimpl->tts_info.sample_rate : 24000;
}

int server_vedic_duplex_engine::asr_sample_rate() const {
    return has_asr() ? pimpl->asr_rate : 16000;
}

namespace {
static vedic_duplex_cli_config g_vedic_duplex_cli;
} // namespace

const vedic_duplex_cli_config & vedic_duplex_get_cli_config() {
    return g_vedic_duplex_cli;
}

bool vedic_duplex_extract_cli_args(int & argc, char ** argv) {
    g_vedic_duplex_cli = {};
    int out_c = 1;
    for (int i = 1; i < argc; ++i) {
        const char * a = argv[i];
        if (std::strcmp(a, "--vedic-duplex") == 0) {
            g_vedic_duplex_cli.enabled = true;
        } else if (std::strcmp(a, "--vedic-tts-model") == 0) {
            if (i + 1 >= argc) {
                LOG_ERR("error: --vedic-tts-model requires a GGUF file path\n");
                return false;
            }
            g_vedic_duplex_cli.tts_model = argv[++i];
            g_vedic_duplex_cli.enabled   = true;
        } else if (std::strcmp(a, "--vedic-tts-mmproj") == 0) {
            if (i + 1 >= argc) {
                LOG_ERR("error: --vedic-tts-mmproj requires a GGUF file path\n");
                return false;
            }
            g_vedic_duplex_cli.tts_mmproj = argv[++i];
            g_vedic_duplex_cli.enabled    = true;
        } else if (std::strcmp(a, "--vedic-asr-model") == 0) {
            if (i + 1 >= argc) {
                LOG_ERR("error: --vedic-asr-model requires a GGUF file path\n");
                return false;
            }
            g_vedic_duplex_cli.asr_model = argv[++i];
            g_vedic_duplex_cli.enabled   = true;
        } else if (std::strcmp(a, "--vedic-asr-mmproj") == 0) {
            if (i + 1 >= argc) {
                LOG_ERR("error: --vedic-asr-mmproj requires a GGUF file path\n");
                return false;
            }
            g_vedic_duplex_cli.asr_mmproj = argv[++i];
            g_vedic_duplex_cli.enabled    = true;
        } else {
            argv[out_c++] = argv[i];
        }
    }
    argv[out_c] = nullptr;
    argc = out_c;
    return true;
}

bool server_vedic_duplex_engine::init(const common_params & params) {
    const auto & vcfg = vedic_duplex_get_cli_config();
    pimpl->is_enabled = vcfg.enabled || !vcfg.tts_model.empty() || !vcfg.asr_model.empty();
    if (!pimpl->is_enabled) {
        return true;
    }

    const int n_sidecar_threads = std::max(2, params.cpuparams.n_threads > 0 ? params.cpuparams.n_threads / 2 : 4);

    // 1. Load optional Sidecar TTS (Vedic-Kokoro)
    if (!vcfg.tts_model.empty()) {
        if (vcfg.tts_mmproj.empty()) {
            LOG_ERR("vedic-duplex: --vedic-tts-model requires --vedic-tts-mmproj\n");
            return false;
        }
        common_params tp;
        tp.model.path            = vcfg.tts_model;
        tp.n_ctx                 = 1024;
        tp.n_batch               = 512;
        tp.n_ubatch              = 512;
        tp.n_parallel            = 1;
        tp.n_gpu_layers          = params.n_gpu_layers;
        tp.embedding             = true;
        tp.warmup                = false;
        tp.cpuparams.n_threads   = n_sidecar_threads;
        tp.cpuparams_batch.n_threads = n_sidecar_threads;

        pimpl->tts_init  = common_init_from_params(tp);
        pimpl->tts_model = pimpl->tts_init ? pimpl->tts_init->model()   : nullptr;
        pimpl->tts_lctx  = pimpl->tts_init ? pimpl->tts_init->context() : nullptr;
        if (!pimpl->tts_model || !pimpl->tts_lctx) {
            LOG_ERR("vedic-duplex: failed to load sidecar TTS backbone %s\n", vcfg.tts_model.c_str());
            return false;
        }

        mtmd_context_params mp = mtmd_context_params_default();
        mp.use_gpu   = params.mmproj_use_gpu;
        mp.device    = params.mmproj_device;
        mp.n_threads = n_sidecar_threads;
        pimpl->tts_mctx.reset(mtmd_init_from_file(vcfg.tts_mmproj.c_str(), pimpl->tts_model, mp));
        if (!pimpl->tts_mctx) {
            LOG_ERR("vedic-duplex: failed to load sidecar TTS mmproj %s\n", vcfg.tts_mmproj.c_str());
            return false;
        }
        pimpl->tts_info = mtmd_gen_audio_get_info(pimpl->tts_mctx.get());
        if (pimpl->tts_info.type == MTMD_GEN_AUDIO_TYPE_NONE) {
            LOG_ERR("vedic-duplex: sidecar TTS mmproj does not support audio generation\n");
            return false;
        }
        pimpl->tts_tmpls = common_chat_templates_init(pimpl->tts_model, "");
        pimpl->tts_gen.init(pimpl->tts_lctx, pimpl->tts_mctx.get());
        if (!pimpl->tts_gen.valid()) {
            LOG_ERR("vedic-duplex: failed to initialize sidecar TTS generation pipeline\n");
            return false;
        }
        LOG_INF("vedic-duplex: sidecar TTS ready (%s, %d Hz, %d voices)\n",
                vcfg.tts_model.c_str(), tts_sample_rate(), pimpl->tts_info.n_voices);
    }

    // 2. Load optional Sidecar ASR (Voxtral-Realtime or any mtmd audio model)
    if (!vcfg.asr_model.empty()) {
        if (vcfg.asr_mmproj.empty()) {
            LOG_ERR("vedic-duplex: --vedic-asr-model requires --vedic-asr-mmproj\n");
            return false;
        }
        common_params ap;
        ap.model.path            = vcfg.asr_model;
        ap.n_ctx                 = 4096;
        ap.n_batch               = 512;
        ap.n_ubatch              = 512;
        ap.n_parallel            = 1;
        ap.n_gpu_layers          = params.n_gpu_layers;
        ap.warmup                = false;
        ap.cpuparams.n_threads   = n_sidecar_threads;
        ap.cpuparams_batch.n_threads = n_sidecar_threads;

        pimpl->asr_init  = common_init_from_params(ap);
        pimpl->asr_model = pimpl->asr_init ? pimpl->asr_init->model()   : nullptr;
        pimpl->asr_lctx  = pimpl->asr_init ? pimpl->asr_init->context() : nullptr;
        if (!pimpl->asr_model || !pimpl->asr_lctx) {
            LOG_ERR("vedic-duplex: failed to load sidecar ASR backbone %s\n", vcfg.asr_model.c_str());
            return false;
        }
        pimpl->asr_vocab = llama_model_get_vocab(pimpl->asr_model);

        mtmd_context_params mp = mtmd_context_params_default();
        mp.use_gpu   = params.mmproj_use_gpu;
        mp.device    = params.mmproj_device;
        mp.n_threads = n_sidecar_threads;
        pimpl->asr_mctx.reset(mtmd_init_from_file(vcfg.asr_mmproj.c_str(), pimpl->asr_model, mp));
        if (!pimpl->asr_mctx || (!mtmd_support_audio(pimpl->asr_mctx.get()) &&
                                 mtmd_get_audio_sample_rate(pimpl->asr_mctx.get()) <= 0)) {
            LOG_ERR("vedic-duplex: sidecar ASR mmproj %s has no audio encoder\n", vcfg.asr_mmproj.c_str());
            return false;
        }
        pimpl->asr_cap       = mtmd_helper_get_capabilities(pimpl->asr_model, pimpl->asr_mctx.get());
        pimpl->asr_tmpls     = common_chat_templates_init(pimpl->asr_model, "");
        pimpl->asr_rt_prompt = server_chat_get_asr_prompt(pimpl->asr_model);
        const int r          = mtmd_get_audio_sample_rate(pimpl->asr_mctx.get());
        pimpl->asr_rate      = r > 0 ? r : 16000;
        LOG_INF("vedic-duplex: sidecar ASR ready (%s, %d Hz, stream=%d)\n",
                vcfg.asr_model.c_str(), pimpl->asr_rate, (int) pimpl->asr_cap.audio_stream);
    }

    return true;
}

bool server_vedic_duplex_engine::synthesize_clause_streaming(
        const std::string & clause_text,
        const std::string & voice,
        const std::string & lang,
        const std::string & style_tag,
        std::atomic<float> & live_gain,
        std::atomic<bool>  & abort_flag,
        double             & io_timeline_ms,
        size_t             & io_char_cursor,
        std::vector<mtmd_vedic_word_span> & io_words,
        const std::function<void(const std::vector<float> & pcm_tile)> & on_tile) {
    if (!has_tts() || clause_text.empty() || abort_flag.load()) {
        return false;
    }

    std::lock_guard<std::mutex> lock(pimpl->tts_mtx);
    if (abort_flag.load()) {
        return false;
    }
    if (io_timeline_ms <= 0.0) {
        pimpl->last_applied_gain = live_gain.load();
    }

    const std::string eff_voice = voice.empty() ? "af_heart" : voice;
    const std::string eff_lang  = lang.empty()  ? "en-us"    : lang;

    std::string script = clause_text;
    if (!style_tag.empty() && script.find("<speak") == std::string::npos && script.find('[') == std::string::npos) {
        script = "[" + style_tag + "] " + script;
    }

    const auto g2p_cb = [&](const std::string & word) {
        char buf[512];
        return mtmd_gen_audio_g2p(pimpl->tts_mctx.get(), word.c_str(), buf, sizeof(buf)) > 0
            ? std::string(buf) : std::string();
    };

    std::string compiled_prompt;
    if (pimpl->tts_info.type == MTMD_GEN_AUDIO_TYPE_KOKORO) {
        compiled_prompt = mtmd_vedic_tts_compile_kokoro_prompt(
            pimpl->tts_mctx.get(), script, eff_lang, eff_voice,
            [&](const std::string & clean_en, const std::string & l, const std::string & v) {
                return common_chat_get_tts_prompt(pimpl->tts_tmpls.get(), clean_en, l, v, g2p_cb);
            });
    } else {
        compiled_prompt = common_chat_get_tts_prompt(pimpl->tts_tmpls.get(), clause_text, eff_lang, eff_voice, g2p_cb);
        if (compiled_prompt.empty()) {
            compiled_prompt = clause_text;
        }
    }
    if (compiled_prompt.empty()) {
        io_char_cursor += clause_text.size();
        return true;
    }

    mtmd::bitmap_ptr spk_bmp;
    if (pimpl->tts_info.n_voices > 0) {
        spk_bmp.reset(mtmd_gen_audio_get_voice(pimpl->tts_mctx.get(), eff_voice.c_str()));
        if (!spk_bmp) {
            spk_bmp.reset(mtmd_gen_audio_get_voice(pimpl->tts_mctx.get(), mtmd_gen_audio_voice_name(pimpl->tts_mctx.get(), 0)));
        }
    }

    llama_memory_seq_rm(llama_get_memory(pimpl->tts_lctx), 0, -1, -1);
    pimpl->tts_gen.reset();

    mtmd_helper_gen_audio_inp inp = mtmd_helper_gen_audio_inp_default();
    inp.stream      = true;
    inp.seq_id      = 0;
    inp.prompt      = compiled_prompt.c_str();
    inp.prompt_len  = compiled_prompt.size();
    inp.speaker_ref = spk_bmp.get();
    inp.lang        = eff_lang.c_str();
    inp.out_type    = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;

    if (pimpl->tts_gen.set_input(&inp) != 0) {
        io_char_cursor += clause_text.size();
        return false;
    }

    while (true) {
        const int32_t rem = pimpl->tts_gen.step_prompt(llama_n_batch(pimpl->tts_lctx));
        if (rem < 0) {
            io_char_cursor += clause_text.size();
            return false;
        }
        if (rem == 0) {
            break;
        }
    }

    const int out_sr = tts_sample_rate();
    const int64_t ramp_samples = std::max<int64_t>(32, out_sr / 200); // 5 ms cosine gain ramp
    const double clause_start_ms = io_timeline_ms;
    double emitted_ms = 0.0;
    bool aborted_mid  = false;

    common_params_sampling sp;
    common_sampler_ptr smpl(pimpl->tts_info.type == MTMD_GEN_AUDIO_TYPE_KOKORO ? nullptr : common_sampler_init(pimpl->tts_model, sp));

    bool stop = false;
    const float * h_state = llama_get_embeddings_ith(pimpl->tts_lctx, -1);
    int safety_steps = 0;
    while (!stop && safety_steps++ < 2048) {
        if (abort_flag.load()) {
            aborted_mid = true;
            break;
        }
        llama_token tok = LLAMA_TOKEN_NULL;
        if (smpl) {
            tok = common_sampler_sample(smpl.get(), pimpl->tts_lctx, -1);
            common_sampler_accept(smpl.get(), tok, true);
        }
        const float * h_next = nullptr;
        if (pimpl->tts_gen.step_gen(tok, h_state, &h_next, &stop) != 0) {
            break;
        }
        h_state = h_next;

        int32_t sr_out     = 0;
        const char * bytes = nullptr;
        size_t byte_len    = 0;
        if (pimpl->tts_gen.get_output(&sr_out, &bytes, &byte_len) == 0 && byte_len >= sizeof(float)) {
            const size_t n_samp = byte_len / sizeof(float);
            std::vector<float> tile((const float *) bytes, (const float *) bytes + n_samp);
            const int eff_sr = sr_out > 0 ? sr_out : out_sr;

            const float g0 = pimpl->last_applied_gain;
            const float g1 = live_gain.load();
#ifdef GGML_USE_VEDIC
            if (abort_flag.load()) {
                // Confirmed barge-in mid-tile: 5 ms click-free cosine fade-out to silence
                const int64_t fn = std::min<int64_t>((int64_t) tile.size(), ramp_samples);
                tile.resize((size_t) fn);
                vedic_audio_apply_gain_ramp_f32(tile.data(), fn, g0, 0.0f);
                pimpl->last_applied_gain = 0.0f;
                emitted_ms += (double) tile.size() * 1000.0 / (double) eff_sr;
                if (on_tile) {
                    on_tile(tile);
                }
                aborted_mid = true;
                break;
            }
            if (std::fabs(g0 - 1.0f) > 1e-4f || std::fabs(g1 - 1.0f) > 1e-4f) {
                const int64_t rn = std::min<int64_t>((int64_t) tile.size(), ramp_samples);
                vedic_audio_apply_gain_ramp_f32(tile.data(), rn, g0, g1);
                if ((int64_t) tile.size() > rn && std::fabs(g1 - 1.0f) > 1e-4f) {
                    vedic_audio_apply_gain_ramp_f32(tile.data() + rn, (int64_t) tile.size() - rn, g1, g1);
                }
            }
#endif
            pimpl->last_applied_gain = g1;
            emitted_ms += (double) tile.size() * 1000.0 / (double) eff_sr;
            if (on_tile) {
                on_tile(tile);
            }
        }
        if (!h_next && stop) {
            break;
        }
    }

    // Record exact byte-to-millisecond word spans inside response_text for syllable-exact KV rollback
    struct local_w { size_t b; size_t e; std::string w; };
    std::vector<local_w> cwords;
    size_t nonspace_chars = 0;
    for (size_t i = 0; i < clause_text.size();) {
        while (i < clause_text.size() && std::isspace((unsigned char) clause_text[i])) {
            ++i;
        }
        if (i >= clause_text.size()) {
            break;
        }
        const size_t wb = i;
        while (i < clause_text.size() && !std::isspace((unsigned char) clause_text[i])) {
            ++i;
        }
        cwords.push_back({wb, i, clause_text.substr(wb, i - wb)});
        nonspace_chars += (i - wb);
    }

    if (!cwords.empty() && emitted_ms > 0.0) {
        const double full_span_ms = aborted_mid
            ? std::max(emitted_ms, (double) nonspace_chars * 65.0)
            : emitted_ms;
        double acc_ms = clause_start_ms;
        for (const auto & cw : cwords) {
            const double w_dur = full_span_ms * ((double) (cw.e - cw.b) / (double) std::max<size_t>(1, nonspace_chars));
            if (aborted_mid && acc_ms >= clause_start_ms + emitted_ms) {
                break;
            }
            mtmd_vedic_word_span sp_w;
            sp_w.word       = cw.w;
            sp_w.char_begin = io_char_cursor + cw.b;
            sp_w.char_end   = io_char_cursor + cw.e;
            sp_w.start_ms   = acc_ms;
            sp_w.end_ms     = std::min(clause_start_ms + emitted_ms, acc_ms + w_dur);
            io_words.push_back(std::move(sp_w));
            acc_ms += w_dur;
        }
    }

    io_timeline_ms += emitted_ms;
    io_char_cursor += clause_text.size();
    return true;
}

std::vector<float> server_vedic_duplex_engine::get_backchannel_pcm(const std::string & voice, int variant_idx) {
    if (!has_tts()) {
        return {};
    }
    static const char * k_cues[3] = { "Mm-hmm.", "Right.", "Got it." };
    const int v_idx = ((variant_idx % 3) + 3) % 3;
    const std::string eff_voice = voice.empty() ? "af_heart" : voice;
    const std::string key = eff_voice + "#" + std::to_string(v_idx);

    {
        std::lock_guard<std::mutex> lock(pimpl->bc_mtx);
        const auto it = pimpl->bc_cache.find(key);
        if (it != pimpl->bc_cache.end()) {
            return it->second;
        }
    }

    std::vector<float> full_pcm;
    std::atomic<float> gain_m6db{0.50f}; // -6 dB natural conversational backchannel
    std::atomic<bool>  no_abort{false};
    double             dummy_ms  = 0.0;
    size_t             dummy_cur = 0;
    std::vector<mtmd_vedic_word_span> dummy_words;

    synthesize_clause_streaming(
        k_cues[v_idx], eff_voice, "en-us", "calm",
        gain_m6db, no_abort, dummy_ms, dummy_cur, dummy_words,
        [&](const std::vector<float> & tile) {
            full_pcm.insert(full_pcm.end(), tile.begin(), tile.end());
        });

    if (!full_pcm.empty()) {
        std::lock_guard<std::mutex> lock(pimpl->bc_mtx);
        pimpl->bc_cache[key] = full_pcm;
    }
    return full_pcm;
}

std::string server_vedic_duplex_engine::transcribe_turn_pcm(
        const std::vector<float> & pcm,
        int input_rate,
        const std::string & lang) {
    if (!has_asr() || pcm.empty()) {
        return {};
    }
    std::lock_guard<std::mutex> lock(pimpl->asr_mtx);

    std::vector<float> samples = pcm;
    if (input_rate > 0 && input_rate != pimpl->asr_rate) {
        mtmd_helper::resampler_ptr rs(mtmd_helper_resampler_init(input_rate, pimpl->asr_rate));
        if (!rs) {
            return {};
        }
        const float * out = nullptr;
        const int64_t n = mtmd_helper_resampler_process(rs.get(), samples.data(), samples.size(), &out);
        if (n <= 0 || !out) {
            return {};
        }
        samples.assign(out, out + n);
    }

    llama_memory_seq_rm(llama_get_memory(pimpl->asr_lctx), 0, -1, -1);
    const int32_t n_embd  = llama_model_n_embd_inp(pimpl->asr_model);
    const int32_t n_batch = llama_n_batch(pimpl->asr_lctx);

    common_params_sampling sparams;
    sparams.temp = 0.0f;

    // Path A: Streaming audio ASR (e.g. Voxtral-Realtime)
    if (pimpl->asr_cap.audio_stream && !pimpl->asr_cap.chat) {
        auto st_p = mtmd_audio_stream_params_default();
        st_p.prompt   = pimpl->asr_rt_prompt.data();
        st_p.n_prompt = pimpl->asr_rt_prompt.size();
        mtmd::audio_stream_ptr stream(mtmd_audio_stream_init(pimpl->asr_mctx.get(), st_p));
        if (!stream) {
            return {};
        }
        if (!pimpl->asr_rt_prompt.empty()) {
            for (const auto & b : mtmd_helper::audio_stream_logit_bias(pimpl->asr_mctx.get(), pimpl->asr_model)) {
                sparams.logit_bias.push_back(b);
            }
        }
        common_sampler_ptr smpl(common_sampler_init(pimpl->asr_model, sparams));

        mtmd_audio_stream_push(stream.get(), samples.data(), samples.size());
        mtmd_audio_stream_flush(stream.get(), true);

        llama_pos n_past = 0;
        llama_token last_tok = LLAMA_TOKEN_NULL;
        std::string out_text;
        for (int step = 0; step < 2048; ++step) {
            const int32_t n = mtmd_audio_stream_step(stream.get(), last_tok);
            if (n <= 0) {
                break;
            }
            const float * rows = mtmd_audio_stream_get_output_embd(stream.get());
            common_batch batch(pimpl->asr_lctx);
            for (int32_t i = 0; i < n; ++i) {
                llama_pos pos_embd[GGML_MROPE_SECTIONS];
                std::fill(pos_embd, pos_embd + GGML_MROPE_SECTIONS, n_past + i);
                const llama_embd e = { rows + (size_t) i * n_embd, 1, (size_t) n_embd };
                batch.add_embd(e, pos_embd, 0, i == n - 1);
            }
            for (int32_t i = 0; i < n; i += n_batch) {
                if (llama_process(pimpl->asr_lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get_sub_batch(i, std::min(n_batch, n - i))) != 0) {
                    return out_text;
                }
            }
            n_past += n;
            last_tok = common_sampler_sample(smpl.get(), pimpl->asr_lctx, -1);
            common_sampler_accept(smpl.get(), last_tok, true);
            if (!llama_vocab_is_eog(pimpl->asr_vocab, last_tok) && !llama_vocab_is_control(pimpl->asr_vocab, last_tok)) {
                out_text += common_token_to_piece(pimpl->asr_vocab, last_tok, false);
            }
        }
        return string_strip(out_text);
    }

    // Path B: Chunk/chat multimodal ASR (e.g. LFM2-Audio, Qwen2-Audio, Ultravox, Whisper-mtmd)
    mtmd::bitmap_ptr bmp(mtmd_bitmap_init_from_audio(samples.size(), samples.data()));
    if (!bmp) {
        return {};
    }
    const double dur_s = (double) samples.size() / (double) pimpl->asr_rate;
    const auto preset = common_chat_get_asr_prompt(pimpl->asr_tmpls.get(), lang, dur_s);
    const std::string marker = mtmd_get_marker(pimpl->asr_mctx.get());

    std::vector<common_chat_msg> msgs;
    if (!preset.system.empty()) {
        common_chat_msg sm;
        sm.role    = "system";
        sm.content = preset.system;
        msgs.push_back(std::move(sm));
    }
    {
        common_chat_msg um;
        um.role = "user";
        std::string u_txt = preset.user.empty() ? "Transcribe the audio accurately." : preset.user;
        if (!lang.empty() && !preset.has_language) {
            u_txt += " (language: " + lang + ")";
        }
        um.content = preset.media_first ? (marker + u_txt) : (u_txt + "\n" + marker);
        msgs.push_back(std::move(um));
    }
    common_chat_templates_inputs c_in;
    c_in.messages              = msgs;
    c_in.add_generation_prompt = true;
    c_in.enable_thinking       = false;
    std::string full_prompt    = common_chat_templates_apply(pimpl->asr_tmpls.get(), c_in).prompt.str() + preset.assistant_prefix;

    mtmd_input_text itxt{ full_prompt.c_str(), full_prompt.size(), true, true };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bptr = bmp.get();
    if (mtmd_tokenize(pimpl->asr_mctx.get(), chunks, &itxt, &bptr, 1) != 0) {
        mtmd_input_chunks_free(chunks);
        return {};
    }
    llama_pos new_past = 0;
    const int32_t eret = mtmd_helper_eval_chunks(
        pimpl->asr_mctx.get(), pimpl->asr_lctx, chunks, 0, 0, n_batch, true, &new_past);
    mtmd_input_chunks_free(chunks);
    if (eret != 0) {
        return {};
    }

    common_sampler_ptr smpl(common_sampler_init(pimpl->asr_model, sparams));
    std::string out_text;
    for (int step = 0; step < 256; ++step) {
        const llama_token tok = common_sampler_sample(smpl.get(), pimpl->asr_lctx, -1);
        common_sampler_accept(smpl.get(), tok, true);
        if (llama_vocab_is_eog(pimpl->asr_vocab, tok)) {
            break;
        }
        if (!llama_vocab_is_control(pimpl->asr_vocab, tok)) {
            out_text += common_token_to_piece(pimpl->asr_vocab, tok, false);
        }
        common_batch b(pimpl->asr_lctx);
        b.add(tok, new_past++, 0, true);
        if (llama_process(pimpl->asr_lctx, LLAMA_PROCESS_TYPE_DECODE, b.get_sub_batch(0, 1)) != 0) {
            break;
        }
    }
    return string_strip(out_text);
}
