#include "models.h"
#include "vedic-audio.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <vector>

// Kokoro: StyleTTS2 prosody predictor + iSTFTNet decoder (Vedic-accelerated Phase 1.5).
//   - Fused Dvandvayoga Snake activation on CPU (multi-threaded SIMD) & sqr-optimized Snake on GPU
//   - Cached per-model BiLSTM & linear weights + 4-row SIMD GEMV + Pade-(3,3) gates
//   - Baudhayana 9-harmonic angle-addition SineGen (9x fewer trig calls) + whisper/breath voicing
//   - Sankalana-Vyavakalanabhyam Good-Thomas CRT 4x5 Prime-Factor 20-pt STFT & iSTFT (13.75x fewer muls)

static const int   KOKORO_N_HIDDEN = 512;
static const int   KOKORO_N_HARM   = 9;     // fundamental + 8 overtones
static const int   KOKORO_UPS      = 300;   // samples per F0 step: upsample rates 10 * 6, times the ISTFT hop
static const int   KOKORO_N_FFT    = 20;
static const int   KOKORO_HOP      = 5;
static const float KOKORO_SR       = 24000.0f;

ggml_tensor * mtmd_graph_kokoro::tensor(const std::string & name) const {
    const auto it = model.cbx_tensors.find(name);
    if (it == model.cbx_tensors.end() || !it->second) {
        throw std::runtime_error("kokoro: missing tensor " + name);
    }
    return it->second;
}

bool mtmd_graph_kokoro::has_tensor(const std::string & name) const {
    return model.cbx_tensors.find(name) != model.cbx_tensors.end();
}

// x [T, IC] -> [T_out, OC], with the bias if the module has one
// Eliminates the redundant 3D permute + full-tensor ggml_cont copy of generic batch-N ggml_conv_1d when N == 1!
ggml_tensor * mtmd_graph_kokoro::conv(const std::string & name, ggml_tensor * x, int stride, int pad, int dil) const {
    ggml_tensor * w = tensor(name + ".weight");
    ggml_tensor * y = nullptr;
    if (x->ne[2] == 1 && x->ne[3] == 1) {
        ggml_tensor * im2col = ggml_im2col(ctx0, w, x, stride, 0, pad, 0, dil, 0, false,
                                           w->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16);
        y = ggml_mul_mat(ctx0,
                         ggml_reshape_2d(ctx0, im2col, im2col->ne[0], im2col->ne[1]),
                         ggml_reshape_2d(ctx0, w, w->ne[0] * w->ne[1], w->ne[2]));
    } else {
        y = ggml_conv_1d(ctx0, w, x, stride, pad, dil);
    }
    if (has_tensor(name + ".bias")) {
        ggml_tensor * b = tensor(name + ".bias");
        y = ggml_add(ctx0, y, ggml_reshape_2d(ctx0, b, 1, b->ne[0]));
    }
    return y;
}

// AdaIN1d: instance norm over time, then scale and shift from the style
ggml_tensor * mtmd_graph_kokoro::adain(const std::string & name, ggml_tensor * x, ggml_tensor * style) const {
    const int64_t n_ch = x->ne[1];
    ggml_tensor * h = ggml_add(ctx0, ggml_mul_mat(ctx0, tensor(name + ".fc.weight"), style), tensor(name + ".fc.bias"));
    ggml_tensor * gamma = ggml_reshape_2d(ctx0, ggml_view_1d(ctx0, h, n_ch, 0), 1, n_ch);
    ggml_tensor * beta  = ggml_reshape_2d(ctx0, ggml_view_1d(ctx0, h, n_ch, n_ch * ggml_element_size(h)), 1, n_ch);
    ggml_tensor * xn = ggml_norm(ctx0, x, 1e-5f);
    return ggml_add(ctx0, ggml_add(ctx0, xn, ggml_mul(ctx0, xn, gamma)), beta);
}

#ifdef GGML_USE_VEDIC
static void kokoro_vedic_snake_cpu_cb(struct ggml_tensor * dst, const struct ggml_tensor * a, const struct ggml_tensor * b, int ith, int nth, void * userdata) {
    GGML_UNUSED(userdata);
    GGML_ASSERT(a->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(a) && ggml_is_contiguous(dst));

    const int64_t n_t  = a->ne[0];
    const int64_t n_ch = a->ne[1];
    const int64_t dr   = (n_ch + nth - 1) / nth;
    const int64_t ch0  = dr * ith;
    const int64_t ch1  = std::min(ch0 + dr, n_ch);
    if (ch0 >= ch1) {
        return;
    }

    if (b->type == GGML_TYPE_F32) {
        vedic_snake_rows_f32((const float *) a->data, (const float *) b->data, (float *) dst->data, n_t, ch0, ch1);
    } else if (b->type == GGML_TYPE_F16) {
        std::vector<float> alpha_f32((size_t) n_ch);
        const auto * a16 = (const ggml_fp16_t *) b->data;
        for (int64_t c = ch0; c < ch1; ++c) {
            alpha_f32[(size_t) c] = ggml_fp16_to_fp32(a16[c]);
        }
        vedic_snake_rows_f32((const float *) a->data, alpha_f32.data(), (float *) dst->data, n_t, ch0, ch1);
    } else {
        GGML_ABORT("kokoro snake: unsupported alpha type");
    }
}
#endif

// x + sin^2(alpha x) / alpha, alpha per channel
ggml_tensor * mtmd_graph_kokoro::snake(const std::string & name, ggml_tensor * x) const {
    ggml_tensor * alpha_raw = tensor(name);
#ifdef GGML_USE_VEDIC
    if (is_cpu_backend && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x)) {
        return ggml_map_custom2(ctx0, x, alpha_raw, kokoro_vedic_snake_cpu_cb, GGML_N_TASKS_MAX, nullptr);
    }
#endif
    ggml_tensor * a_src = alpha_raw->type == GGML_TYPE_F32 ? alpha_raw : ggml_cast(ctx0, alpha_raw, GGML_TYPE_F32);
    ggml_tensor * a     = ggml_reshape_2d(ctx0, a_src, 1, a_src->ne[0]);
    ggml_tensor * inv_a = ggml_div(ctx0, ggml_clamp(ctx0, a, 1.0f, 1.0f), a);
    // Expand reshape/reciprocal before the mul -> sin -> sqr -> mul -> add chain so GPU backends fuse into kernel_snake!
    ggml_build_forward_expand(gf, a);
    ggml_build_forward_expand(gf, inv_a);

    ggml_tensor * sx = ggml_sin(ctx0, ggml_mul(ctx0, x, a));
    sx = ggml_sqr(ctx0, sx);
    sx = ggml_mul(ctx0, sx, inv_a);
    return ggml_add(ctx0, x, sx);
}

// a [T, C] and b [T, C] -> [2T, C] with a on the even steps
ggml_tensor * mtmd_graph_kokoro::interleave(ggml_tensor * a, ggml_tensor * b) const {
    const int64_t n_t = a->ne[0], n_ch = a->ne[1];
    ggml_tensor * ab = ggml_concat(ctx0, ggml_reshape_3d(ctx0, ggml_cont(ctx0, a), 1, n_t, n_ch),
                                         ggml_reshape_3d(ctx0, ggml_cont(ctx0, b), 1, n_t, n_ch), 0);
    return ggml_reshape_2d(ctx0, ggml_cont(ctx0, ab), 2 * n_t, n_ch);
}

// AdainResBlk1d, upsample doubles the length
ggml_tensor * mtmd_graph_kokoro::adain_resblk(const std::string & name, ggml_tensor * x, ggml_tensor * style, bool upsample) const {
    const int64_t n_t = x->ne[0], n_ch = x->ne[1];

    ggml_tensor * r = adain(name + ".norm1", x, style);
    r = ggml_leaky_relu(ctx0, r, 0.2f, false);
    if (upsample) {
        ggml_tensor * w = tensor(name + ".pool.weight");
        ggml_tensor * b = tensor(name + ".pool.bias");
        auto tap = [&](int k) {
            return ggml_reshape_2d(ctx0, ggml_view_1d(ctx0, w, n_ch, (size_t) k * n_ch * ggml_element_size(w)), 1, n_ch);
        };
        ggml_tensor * next = ggml_cont(ctx0, ggml_view_2d(ctx0, r, n_t - 1, n_ch, r->nb[1], ggml_element_size(r)));
        next = ggml_pad(ctx0, next, 1, 0, 0, 0);
        ggml_tensor * even = ggml_mul(ctx0, r, tap(1));
        ggml_tensor * odd  = ggml_add(ctx0, ggml_mul(ctx0, r, tap(2)), ggml_mul(ctx0, next, tap(0)));
        r = ggml_add(ctx0, interleave(even, odd), ggml_reshape_2d(ctx0, b, 1, n_ch));
    }
    r = conv(name + ".conv1", r, 1, 1, 1);
    r = adain(name + ".norm2", r, style);
    r = ggml_leaky_relu(ctx0, r, 0.2f, false);
    r = conv(name + ".conv2", r, 1, 1, 1);

    ggml_tensor * sc = upsample ? interleave(x, x) : x;
    if (has_tensor(name + ".conv1x1.weight")) {
        sc = conv(name + ".conv1x1", sc, 1, 0, 1);
    }
    return ggml_scale(ctx0, ggml_add(ctx0, r, sc), (float) M_SQRT1_2);
}

// AdaINResBlock1 of the generator: three units with dilations 1/3/5 on convs1
ggml_tensor * mtmd_graph_kokoro::gen_resblock(const std::string & name, ggml_tensor * x, ggml_tensor * style) const {
    static const int dil[3] = {1, 3, 5};
    for (int j = 0; j < 3; j++) {
        const std::string js = std::to_string(j);
        const int k = (int) tensor(name + ".convs1." + js + ".weight")->ne[0];
        ggml_tensor * xt = adain(name + ".adain1." + js, x, style);
        xt = snake(name + ".alpha1." + js, xt);
        xt = conv(name + ".convs1." + js, xt, 1, (k * dil[j] - dil[j]) / 2, dil[j]);
        xt = adain(name + ".adain2." + js, xt, style);
        xt = snake(name + ".alpha2." + js, xt);
        xt = conv(name + ".convs2." + js, xt, 1, (k - 1) / 2, 1);
        x = ggml_add(ctx0, xt, x);
    }
    return x;
}

ggml_tensor * mtmd_graph_kokoro::input(const char * name, ggml_type type, int64_t ne0, int64_t ne1) const {
    ggml_tensor * t = ggml_new_tensor_2d(ctx0, type, ne0, ne1);
    ggml_set_name(t, name);
    ggml_set_input(t);
    return t;
}

ggml_cgraph * mtmd_graph_kokoro::output(const char * name, ggml_tensor * t) const {
    ggml_set_name(t, name);
    ggml_set_output(t);
    ggml_build_forward_expand(gf, t);
    return gf;
}

// tokens -> text encoder CNN output [C, n_tok]
ggml_cgraph * mtmd_graph_kokoro::build_text() {
    const std::string p = "a.gen.text.";
    ggml_tensor * tokens = input("inp_tokens", GGML_TYPE_I32, n_tok, 1);
    tokens = ggml_reshape_1d(ctx0, tokens, n_tok);

    ggml_tensor * x = ggml_get_rows(ctx0, tensor(p + "embedding.weight"), tokens); // [C, T]
    for (int i = 0; has_tensor(p + "cnn." + std::to_string(i) + ".0.weight"); i++) {
        const std::string q = p + "cnn." + std::to_string(i);
        const int k = (int) tensor(q + ".0.weight")->ne[0];
        x = conv(q + ".0", ggml_cont(ctx0, ggml_transpose(ctx0, x)), 1, (k - 1) / 2, 1);
        x = ggml_norm(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, x)), 1e-5f);
        x = ggml_add(ctx0, ggml_mul(ctx0, x, tensor(q + ".1.gamma")), tensor(q + ".1.beta"));
        x = ggml_leaky_relu(ctx0, x, 0.2f, false);
    }
    return output("out_text", x);
}

// shared LSTM output [C, n_frames] -> F0 and energy curves, 2 steps per frame
ggml_cgraph * mtmd_graph_kokoro::build_f0n() {
    const std::string p = "a.gen.pred.";
    ggml_tensor * inp   = input("inp_x", GGML_TYPE_F32, KOKORO_N_HIDDEN, n_frames);
    ggml_tensor * style = input("inp_style", GGML_TYPE_F32, n_style, 1);
    style = ggml_reshape_1d(ctx0, style, n_style);
    ggml_tensor * x = ggml_cont(ctx0, ggml_transpose(ctx0, inp));

    for (const char * curve : {"F0", "N"}) {
        ggml_tensor * cur = x;
        for (int i = 0; i < 3; i++) {
            const std::string q = p + curve + "." + std::to_string(i);
            cur = adain_resblk(q, cur, style, has_tensor(q + ".pool.weight"));
        }
        cur = conv(p + curve + "_proj", cur, 1, 0, 1);
        ggml_set_name(cur, curve[0] == 'F' ? "out_f0" : "out_n");
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);
    }
    return gf;
}

// aligned text features, F0, energy and the source STFT -> conv_post output [n_fft + 2, n_har]
ggml_cgraph * mtmd_graph_kokoro::build_dec() {
    const std::string p = "a.gen.dec.";
    ggml_tensor * asr   = input("inp_asr", GGML_TYPE_F32, KOKORO_N_HIDDEN, n_frames);
    ggml_tensor * f0    = input("inp_f0", GGML_TYPE_F32, 2 * n_frames, 1);
    ggml_tensor * en    = input("inp_n", GGML_TYPE_F32, 2 * n_frames, 1);
    ggml_tensor * har   = input("inp_har", GGML_TYPE_F32, KOKORO_N_FFT + 2, n_har);
    ggml_tensor * style = input("inp_style", GGML_TYPE_F32, n_style, 1);
    style = ggml_reshape_1d(ctx0, style, n_style);
    asr = ggml_cont(ctx0, ggml_transpose(ctx0, asr));
    har = ggml_cont(ctx0, ggml_transpose(ctx0, har));

    f0 = conv(p + "F0_conv", f0, 2, 1, 1);
    en = conv(p + "N_conv",  en, 2, 1, 1);

    ggml_tensor * x = ggml_concat(ctx0, ggml_concat(ctx0, asr, f0, 1), en, 1);
    x = adain_resblk(p + "encode", x, style, false);

    ggml_tensor * asr_res = conv(p + "asr_res.0", asr, 1, 0, 1);
    for (int i = 0; has_tensor(p + "decode." + std::to_string(i) + ".conv1.weight"); i++) {
        const std::string q = p + "decode." + std::to_string(i);
        x = ggml_concat(ctx0, ggml_concat(ctx0, ggml_concat(ctx0, x, asr_res, 1), f0, 1), en, 1);
        x = adain_resblk(q, x, style, has_tensor(q + ".pool.weight"));
    }

    const std::string g = p + "generator.";
    int n_ups = 0;
    while (has_tensor(g + "ups." + std::to_string(n_ups) + ".weight")) {
        n_ups++;
    }
    for (int i = 0; i < n_ups; i++) {
        const std::string is = std::to_string(i);
        ggml_tensor * up_w = tensor(g + "ups." + is + ".weight");
        ggml_tensor * up_b = tensor(g + "ups." + is + ".bias");
        const int stride = (int) up_w->ne[0] / 2;
        const int trim   = stride / 2;

        x = ggml_leaky_relu(ctx0, x, 0.1f, false);

        ggml_tensor * src_w = tensor(g + "noise_convs." + is + ".weight");
        const int src_k = (int) src_w->ne[0];
        const int src_s = src_k > 1 ? src_k / 2 : 1;
        ggml_tensor * src = conv(g + "noise_convs." + is, har, src_s, src_k > 1 ? (src_s + 1) / 2 : 0, 1);
        src = gen_resblock(g + "noise_res." + is, src, style);

        // Replace 1-thread/group legacy conv_transpose_1d with hardware Tensor-Core/simdgroup GEMM + 256-thread col2im_1d!
        const int up_k  = (int) up_w->ne[0];
        const int up_oc = (int) up_w->ne[1];
        ggml_tensor * w2  = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, up_w, (int64_t) up_k * up_oc, up_w->ne[2])));
        ggml_tensor * xt  = ggml_cont(ctx0, ggml_transpose(ctx0, x));
        ggml_tensor * col = ggml_mul_mat(ctx0, w2, xt);
        x = ggml_col2im_1d(ctx0, col, stride, up_oc, trim);
        x = ggml_add(ctx0, x, ggml_reshape_2d(ctx0, up_b, 1, up_b->ne[0]));
        if (i == n_ups - 1) {
            x = ggml_pad_reflect_1d(ctx0, x, 1, 0);
        }
        x = ggml_add(ctx0, x, src);

        ggml_tensor * acc = nullptr;
        for (int j = 0; j < 3; j++) {
            ggml_tensor * r = gen_resblock(g + "resblocks." + std::to_string(i * 3 + j), x, style);
            acc = acc ? ggml_add(ctx0, acc, r) : r;
        }
        x = ggml_scale(ctx0, acc, 1.0f / 3.0f);
    }
    x = ggml_leaky_relu(ctx0, x, 0.01f, false);
    x = conv(g + "conv_post", x, 1, 3, 1);
    return output("out_spec", ggml_cont(ctx0, ggml_transpose(ctx0, x)));
}

ggml_cgraph * mtmd_graph_kokoro::build() {
    switch (stage) {
        case STAGE_TEXT: return build_text();
        case STAGE_F0N:  return build_f0n();
        case STAGE_DEC:  return build_dec();
    }
    GGML_ABORT("invalid kokoro stage");
}

//
// Host side: RAII per-model cached BiLSTM & linear weights + Vedic SIMD acceleration
//

static std::vector<float> kokoro_read(const mtmd_model & model, const std::string & name, size_t n_expect) {
    std::vector<float> v(n_expect);
    if (model.cbx_read_tensor(name.c_str(), v.data(), v.size()) != n_expect) {
        throw std::runtime_error("kokoro: unexpected tensor " + name);
    }
    return v;
}

struct kokoro_bilstm_weights {
    int n_in = 0;
    std::vector<float> w_ih_fwd, w_hh_fwd, bias_fwd;
    std::vector<float> w_ih_rev, w_hh_rev, bias_rev;
};

struct kokoro_dur_enc_block {
    kokoro_bilstm_weights lstm;
    std::vector<float>    fc_w, fc_b;
};

struct kokoro_host_cache_data {
    int n_embd = 0;
    int n_bins = 0;
    std::vector<float> enc_w, enc_b;
    std::vector<kokoro_dur_enc_block> dur_blocks;
    kokoro_bilstm_weights pred_lstm;
    std::vector<float> proj_w, proj_b;
    kokoro_bilstm_weights shared_lstm;
    kokoro_bilstm_weights text_lstm;
    std::vector<float> src_lin_w;
    float              src_lin_b = 0.0f;
};

static kokoro_bilstm_weights kokoro_load_bilstm(const mtmd_model & model, const std::string & name, int n_in) {
    const int n_h = KOKORO_N_HIDDEN / 2;
    kokoro_bilstm_weights bw;
    bw.n_in     = n_in;
    bw.w_ih_fwd = kokoro_read(model, name + ".weight_ih_l0",         (size_t) 4 * n_h * n_in);
    bw.w_hh_fwd = kokoro_read(model, name + ".weight_hh_l0",         (size_t) 4 * n_h * n_h);
    bw.bias_fwd = kokoro_read(model, name + ".bias_l0",              (size_t) 4 * n_h);
    bw.w_ih_rev = kokoro_read(model, name + ".weight_ih_l0_reverse", (size_t) 4 * n_h * n_in);
    bw.w_hh_rev = kokoro_read(model, name + ".weight_hh_l0_reverse", (size_t) 4 * n_h * n_h);
    bw.bias_rev = kokoro_read(model, name + ".bias_l0_reverse",      (size_t) 4 * n_h);
    return bw;
}

static std::shared_ptr<const kokoro_host_cache_data> kokoro_get_host_cache(const mtmd_model & model, int n_embd) {
    static std::mutex cache_mtx;
    {
        std::lock_guard<std::mutex> lk(cache_mtx);
        if (model.vedic_host_cache) {
            auto existing = std::static_pointer_cast<const kokoro_host_cache_data>(model.vedic_host_cache);
            if (existing->n_embd == n_embd || n_embd <= 0) {
                return existing;
            }
        }
    }

    const int n_h     = KOKORO_N_HIDDEN;
    const int n_style = mtmd_graph_kokoro::n_style;
    const int n_cat   = n_h + n_style;
    if (n_embd <= 0) {
        n_embd = (int) model.cbx_tensors.at("a.gen.bert_enc.weight")->ne[0];
    }

    auto c = std::make_shared<kokoro_host_cache_data>();
    c->n_embd = n_embd;
    c->enc_w  = kokoro_read(model, "a.gen.bert_enc.weight", (size_t) n_h * n_embd);
    c->enc_b  = kokoro_read(model, "a.gen.bert_enc.bias",   (size_t) n_h);

    for (int il = 0; model.cbx_tensors.count(mtmd_format("a.gen.pred.text_encoder.lstms.%d.weight_ih_l0", 2 * il)); il++) {
        kokoro_dur_enc_block blk;
        blk.lstm = kokoro_load_bilstm(model, mtmd_format("a.gen.pred.text_encoder.lstms.%d", 2 * il), n_cat);
        const std::string norm = mtmd_format("a.gen.pred.text_encoder.lstms.%d.fc", 2 * il + 1);
        blk.fc_w = kokoro_read(model, norm + ".weight", (size_t) 2 * n_h * n_style);
        blk.fc_b = kokoro_read(model, norm + ".bias",   (size_t) 2 * n_h);
        c->dur_blocks.push_back(std::move(blk));
    }

    c->pred_lstm = kokoro_load_bilstm(model, "a.gen.pred.lstm", n_cat);
    const ggml_tensor * proj = model.cbx_tensors.at("a.gen.pred.duration_proj.linear_layer.weight");
    c->n_bins = (int) proj->ne[1];
    c->proj_w = kokoro_read(model, "a.gen.pred.duration_proj.linear_layer.weight", (size_t) c->n_bins * n_h);
    c->proj_b = kokoro_read(model, "a.gen.pred.duration_proj.linear_layer.bias",   (size_t) c->n_bins);

    c->shared_lstm = kokoro_load_bilstm(model, "a.gen.pred.shared", n_cat);
    c->text_lstm   = kokoro_load_bilstm(model, "a.gen.text.lstm",   n_h);

    c->src_lin_w = kokoro_read(model, "a.gen.dec.generator.m_source.l_linear.weight", KOKORO_N_HARM);
    const auto lb = kokoro_read(model, "a.gen.dec.generator.m_source.l_linear.bias", 1);
    c->src_lin_b = lb[0];

    std::lock_guard<std::mutex> lk(cache_mtx);
    model.vedic_host_cache = c;
    return c;
}

static inline void kokoro_run_bilstm(const kokoro_bilstm_weights & bw, const float * x, int n_t, std::vector<float> & y) {
    const int n_h = KOKORO_N_HIDDEN / 2;
    y.assign((size_t) n_t * 2 * n_h, 0.0f);
#ifdef GGML_USE_VEDIC
    vedic_bilstm_layer_f32(
        x, n_t, bw.n_in, n_h,
        bw.w_ih_fwd.data(), bw.w_hh_fwd.data(), bw.bias_fwd.data(),
        bw.w_ih_rev.data(), bw.w_hh_rev.data(), bw.bias_rev.data(),
        y.data());
#else
    std::vector<float> gi(4 * n_h), gh(4 * n_h), h(n_h), c(n_h);
    auto matvec = [](const float * w, const float * vx, int n_out, int n_in, float * vy) {
        for (int o = 0; o < n_out; o++) {
            const float * row = w + (size_t) o * n_in;
            float sum = 0.0f;
            for (int i = 0; i < n_in; i++) sum += row[i] * vx[i];
            vy[o] = sum;
        }
    };
    for (int dir = 0; dir < 2; dir++) {
        const auto & w_ih = dir == 0 ? bw.w_ih_fwd : bw.w_ih_rev;
        const auto & w_hh = dir == 0 ? bw.w_hh_fwd : bw.w_hh_rev;
        const auto & bias = dir == 0 ? bw.bias_fwd : bw.bias_rev;
        std::fill(h.begin(), h.end(), 0.0f);
        std::fill(c.begin(), c.end(), 0.0f);
        for (int s = 0; s < n_t; s++) {
            const int t = dir == 0 ? s : n_t - 1 - s;
            matvec(w_ih.data(), x + (size_t) t * bw.n_in, 4 * n_h, bw.n_in, gi.data());
            matvec(w_hh.data(), h.data(), 4 * n_h, n_h, gh.data());
            float * out = y.data() + (size_t) t * 2 * n_h + (size_t) dir * n_h;
            for (int j = 0; j < n_h; j++) {
                const float ig = 1.0f / (1.0f + expf(-(gi[j] + gh[j] + bias[j])));
                const float fg = 1.0f / (1.0f + expf(-(gi[n_h + j] + gh[n_h + j] + bias[n_h + j])));
                const float gg = tanhf(gi[2 * n_h + j] + gh[2 * n_h + j] + bias[2 * n_h + j]);
                const float og = 1.0f / (1.0f + expf(-(gi[3 * n_h + j] + gh[3 * n_h + j] + bias[3 * n_h + j])));
                c[j] = fg * c[j] + ig * gg;
                h[j] = og * tanhf(c[j]);
                out[j] = h[j];
            }
        }
    }
#endif
}

static inline void kokoro_gemv(const float * w, const float * x, const float * b, int n_out, int n_in, float * y) {
#ifdef GGML_USE_VEDIC
    vedic_gemv_rows_f32(w, x, b, n_out, n_in, y);
#else
    for (int o = 0; o < n_out; o++) {
        const float * row = w + (size_t) o * n_in;
        float sum = b ? b[o] : 0.0f;
        for (int i = 0; i < n_in; i++) sum += row[i] * x[i];
        y[o] = sum;
    }
#endif
}

// rows of x repeated by their duration: [n_tok, n_ch] -> [n_frames, n_ch]
static std::vector<float> kokoro_align(const std::vector<float> & x, const std::vector<int32_t> & dur, int n_ch) {
    size_t total = 0;
    for (int32_t d : dur) total += (size_t) std::max(0, d);
    std::vector<float> y(total * (size_t) n_ch);
    size_t off = 0;
    for (size_t t = 0; t < dur.size(); t++) {
        const float * src = x.data() + t * (size_t) n_ch;
        for (int32_t r = 0; r < dur[t]; r++) {
            memcpy(y.data() + off, src, (size_t) n_ch * sizeof(float));
            off += (size_t) n_ch;
        }
    }
    return y;
}

int mtmd_graph_kokoro::prosody(const mtmd_model & model, const float * bert, int n_embd, const float * text_cnn, int n_tok,
                               const float * style, float speed, std::vector<float> & shared, std::vector<float> & asr,
                               const mtmd_kokoro_prosody_ctrl * ctrl, std::vector<int32_t> * out_dur) {
    const int n_h   = KOKORO_N_HIDDEN;
    const int n_cat = n_h + n_style;
    const auto cache = kokoro_get_host_cache(model, n_embd);

    std::vector<float> x((size_t) n_tok * n_cat);
    for (int t = 0; t < n_tok; t++) {
        float * row = x.data() + (size_t) t * n_cat;
        kokoro_gemv(cache->enc_w.data(), bert + (size_t) t * n_embd, cache->enc_b.data(), n_h, n_embd, row);
        memcpy(row + n_h, style, n_style * sizeof(float));
    }

    // DurationEncoder: cached BiLSTMs + AdaLayerNorm
    std::vector<float> y;
    std::vector<float> gamma_beta(2 * n_h);
    for (const auto & blk : cache->dur_blocks) {
        kokoro_run_bilstm(blk.lstm, x.data(), n_tok, y);
        kokoro_gemv(blk.fc_w.data(), style, blk.fc_b.data(), 2 * n_h, n_style, gamma_beta.data());
        for (int t = 0; t < n_tok; t++) {
            const float * src = y.data() + (size_t) t * n_h;
            float * dst = x.data() + (size_t) t * n_cat;
            double mean = 0.0, var = 0.0;
            for (int j = 0; j < n_h; j++) {
                mean += src[j];
            }
            mean /= n_h;
            for (int j = 0; j < n_h; j++) {
                var += (src[j] - mean) * (src[j] - mean);
            }
            const double scale = 1.0 / sqrt(var / n_h + 1e-5);
            for (int j = 0; j < n_h; j++) {
                const float v = (float) ((src[j] - mean) * scale);
                dst[j] = (1.0f + gamma_beta[j]) * v + gamma_beta[n_h + j];
            }
        }
    }

    // Durations: frames per phoneme token (1 frame = 25 ms)
    kokoro_run_bilstm(cache->pred_lstm, x.data(), n_tok, y);
    const int n_bins = cache->n_bins;
    std::vector<int32_t> dur(n_tok);
    std::vector<float> logits(n_bins);
    int n_frames = 0;
    for (int t = 0; t < n_tok; t++) {
        kokoro_gemv(cache->proj_w.data(), y.data() + (size_t) t * n_h, cache->proj_b.data(), n_bins, n_h, logits.data());
        float sum = 0.0f;
        for (int j = 0; j < n_bins; j++) {
#ifdef GGML_USE_VEDIC
            sum += vedic_sigmoid_fast_f32(logits[j]);
#else
            sum += 1.0f / (1.0f + expf(-logits[j]));
#endif
        }
        float tok_speed = speed;
        if (ctrl && ctrl->token_rate_mul && ctrl->token_rate_mul[t] > 0.05f) {
            tok_speed *= ctrl->token_rate_mul[t];
        }
        dur[t] = std::max(1, (int) nearbyintf(sum / tok_speed));
        n_frames += dur[t];
    }

    if (ctrl && ctrl->out_durations) {
        memcpy(ctrl->out_durations, dur.data(), (size_t) n_tok * sizeof(int32_t));
    }
    if (out_dur) {
        *out_dur = dur;
    }

    const auto x_aligned = kokoro_align(x, dur, n_cat);
    kokoro_run_bilstm(cache->shared_lstm, x_aligned.data(), n_frames, shared);

    kokoro_run_bilstm(cache->text_lstm, text_cnn, n_tok, y);
    asr = kokoro_align(y, dur, n_h);
    return n_frames;
}

// hn-nsf source: f0 [2 * n_frames] -> harmonic source, then its STFT as [n_har, 22] rows of magnitudes and phases
int mtmd_graph_kokoro::har_source(const mtmd_model & model, const std::vector<float> & f0, std::mt19937 & rng, std::vector<float> & har,
                                  const mtmd_kokoro_prosody_ctrl * ctrl) {
    const int n_f0      = (int) f0.size();
    const int64_t n_wav = (int64_t) n_f0 * KOKORO_UPS;
    const auto cache    = kokoro_get_host_cache(model, 0);

#ifdef GGML_USE_VEDIC
    std::vector<float> src((size_t) n_wav);
    std::vector<float> uv_vec, ns_vec;
    const float * uv_ptr = nullptr;
    const float * ns_ptr = nullptr;
    if (ctrl && ctrl->uv_scale > 0.0f && std::fabs(ctrl->uv_scale - 1.0f) > 1e-4f) {
        uv_vec.assign((size_t) n_f0, ctrl->uv_scale);
        uv_ptr = uv_vec.data();
    }
    if (ctrl && ctrl->noise_scale > 0.0f && std::fabs(ctrl->noise_scale - 1.0f) > 1e-4f) {
        ns_vec.assign((size_t) n_f0, ctrl->noise_scale);
        ns_ptr = ns_vec.data();
    }
    const uint64_t seed64 = ((uint64_t) rng() << 32) | (uint64_t) rng();
    vedic_kokoro_sinegen_f32(
        f0.data(), n_f0, KOKORO_UPS, KOKORO_N_HARM, KOKORO_SR,
        cache->src_lin_w.data(), cache->src_lin_b,
        uv_ptr, ns_ptr, nullptr, seed64, src.data());

    const int n_bins = KOKORO_N_FFT / 2 + 1;
    const int n_har  = (int) (n_wav / KOKORO_HOP) + 1;
    GGML_ASSERT(n_f0 % 2 == 0 && n_har == n_har_of(n_f0 / 2));
    har.resize((size_t) n_har * 2 * n_bins);
    vedic_kokoro_stft20_f32(src.data(), n_wav, har.data());
    return n_har;
#else
    GGML_UNUSED(ctrl);
    std::vector<float> phase((size_t) n_f0 * KOKORO_N_HARM);
    for (int h = 0; h < KOKORO_N_HARM; h++) {
        float cum = 0.0f;
        for (int i = 0; i < n_f0; i++) {
            float rad = f0[i] * (float) (h + 1) / KOKORO_SR;
            rad -= floorf(rad);
            cum += rad;
            phase[(size_t) i * KOKORO_N_HARM + h] = cum * 2.0f * (float) M_PI * KOKORO_UPS;
        }
    }
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> src((size_t) n_wav);
    for (int64_t t = 0; t < n_wav; t++) {
        const float pos  = std::max(0.0f, ((float) t + 0.5f) / KOKORO_UPS - 0.5f);
        const int   i0   = std::min((int) pos, n_f0 - 1);
        const int   i1   = std::min(i0 + 1, n_f0 - 1);
        const float frac = pos - (float) i0;
        const float uv   = f0[t / KOKORO_UPS] > 10.0f ? 1.0f : 0.0f;
        const float namp = uv * 0.003f + (1.0f - uv) * 0.1f / 3.0f;
        float merged = cache->src_lin_b;
        for (int h = 0; h < KOKORO_N_HARM; h++) {
            const float ph = (1.0f - frac) * phase[(size_t) i0 * KOKORO_N_HARM + h] + frac * phase[(size_t) i1 * KOKORO_N_HARM + h];
            merged += cache->src_lin_w[h] * (0.1f * sinf(ph) * uv + namp * gauss(rng));
        }
        src[(size_t) t] = tanhf(merged);
    }

    const int n_bins = KOKORO_N_FFT / 2 + 1;
    const int n_har  = (int) (n_wav / KOKORO_HOP) + 1;
    GGML_ASSERT(n_f0 % 2 == 0 && n_har == n_har_of(n_f0 / 2));
    float win[KOKORO_N_FFT], tab_cos[KOKORO_N_FFT], tab_sin[KOKORO_N_FFT];
    for (int i = 0; i < KOKORO_N_FFT; i++) {
        win[i]     = 0.5f - 0.5f * cosf(2.0f * (float) M_PI * i / KOKORO_N_FFT);
        tab_cos[i] = cosf(2.0f * (float) M_PI * i / KOKORO_N_FFT);
        tab_sin[i] = sinf(2.0f * (float) M_PI * i / KOKORO_N_FFT);
    }
    har.resize((size_t) n_har * 2 * n_bins);
    for (int fr = 0; fr < n_har; fr++) {
        float frame[KOKORO_N_FFT];
        for (int i = 0; i < KOKORO_N_FFT; i++) {
            int64_t idx = (int64_t) fr * KOKORO_HOP - KOKORO_N_FFT / 2 + i;
            if (idx < 0) idx = -idx;
            if (idx >= n_wav) idx = 2 * (n_wav - 1) - idx;
            frame[i] = src[(size_t) idx] * win[i];
        }
        float * out = har.data() + (size_t) fr * 2 * n_bins;
        for (int k = 0; k < n_bins; k++) {
            float re = 0.0f, im = 0.0f;
            for (int i = 0; i < KOKORO_N_FFT; i++) {
                const int a = (k * i) % KOKORO_N_FFT;
                re += frame[i] * tab_cos[a];
                im -= frame[i] * tab_sin[a];
            }
            out[k]          = sqrtf(re * re + im * im);
            out[n_bins + k] = atan2f(im, re);
        }
    }
    return n_har;
#endif
}

// F0 has 2 steps per frame
int mtmd_graph_kokoro::n_har_of(int n_frames) {
    return 2 * n_frames * KOKORO_UPS / KOKORO_HOP + 1;
}

// conv_post rows [n_frames, 22] -> waveform: magnitude exp(x), phase sin(x), hann overlap-add
void mtmd_graph_kokoro::istft(const std::vector<float> & spec, std::vector<float> & audio) {
    const int n_bins   = KOKORO_N_FFT / 2 + 1;
    const int n_frames = (int) (spec.size() / (2 * n_bins));
    const int64_t n_out = (int64_t) std::max(0, n_frames - 1) * KOKORO_HOP;
    audio.resize((size_t) n_out);
    if (n_out <= 0) {
        return;
    }
#ifdef GGML_USE_VEDIC
    vedic_kokoro_istft20_f32(spec.data(), n_frames, audio.data());
#else
    float win[KOKORO_N_FFT], tab_cos[KOKORO_N_FFT], tab_sin[KOKORO_N_FFT];
    for (int i = 0; i < KOKORO_N_FFT; i++) {
        win[i]     = 0.5f - 0.5f * cosf(2.0f * (float) M_PI * i / KOKORO_N_FFT);
        tab_cos[i] = cosf(2.0f * (float) M_PI * i / KOKORO_N_FFT);
        tab_sin[i] = sinf(2.0f * (float) M_PI * i / KOKORO_N_FFT);
    }
    std::vector<float> acc((size_t) n_out + KOKORO_N_FFT, 0.0f);
    std::vector<float> wsum((size_t) n_out + KOKORO_N_FFT, 0.0f);
    for (int fr = 0; fr < n_frames; fr++) {
        const float * row = spec.data() + (size_t) fr * 2 * n_bins;
        float re[KOKORO_N_FFT / 2 + 1], im[KOKORO_N_FFT / 2 + 1];
        for (int k = 0; k < n_bins; k++) {
            const float mag = expf(row[k]);
            const float ph  = sinf(row[n_bins + k]);
            re[k] = mag * cosf(ph);
            im[k] = mag * sinf(ph);
        }
        for (int i = 0; i < KOKORO_N_FFT; i++) {
            float v = 0.0f;
            for (int k = 0; k < n_bins; k++) {
                const int   a = (k * i) % KOKORO_N_FFT;
                const float w = (k == 0 || k == KOKORO_N_FFT / 2) ? 1.0f : 2.0f;
                v += w * (re[k] * tab_cos[a] - im[k] * tab_sin[a]);
            }
            const size_t o = (size_t) fr * KOKORO_HOP + i;
            acc[o]  += v / KOKORO_N_FFT * win[i];
            wsum[o] += win[i] * win[i];
        }
    }
    for (size_t i = 0; i < audio.size(); i++) {
        const size_t j = i + KOKORO_N_FFT / 2;
        audio[i] = wsum[j] > 1e-11f ? acc[j] / wsum[j] : 0.0f;
    }
#endif
}
