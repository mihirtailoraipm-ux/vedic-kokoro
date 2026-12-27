// vedic-kokoro-quantize.cpp
// Standalone --vedic-preset tts-edge GGUF quantizer for Kokoro-82M.
// Requires vedic-llama.cpp (libggml + VQ3_H / Q4_K kernels) for execution.

#include "ggml.h"
#include "gguf.h"
#include "vedic-audio.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s [--vedic-preset tts-edge] <input-kokoro-f32.gguf> <output-kokoro.gguf> [TYPE]\n"
        "Note: Requires vedic-llama.cpp runtime (VQ3_H + Q4_K).\n", prog);
}

static ggml_type parse_ggml_type_name(const std::string & s) {
    if (s == "Q8_0"   || s == "q8_0")   return GGML_TYPE_Q8_0;
    if (s == "Q4_K_M" || s == "Q4_K" || s == "q4_k") return GGML_TYPE_Q4_K;
    if (s == "Q6_K"   || s == "q6_k")   return GGML_TYPE_Q6_K;
    if (s == "F16"    || s == "f16")    return GGML_TYPE_F16;
    if (s == "VQ3_H"  || s == "vq3_h")  return GGML_TYPE_VQ3_H;
    if (s == "VQ2_H"  || s == "vq2_h")  return GGML_TYPE_VQ2_H;
    return GGML_TYPE_COUNT;
}

int main(int argc, char ** argv) {
    if (!vedic_kokoro_verify_vedic_llama_runtime()) {
        return 1;
    }

    bool use_tts_edge_preset = false;
    std::string in_path, out_path, type_arg;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--vedic-preset") == 0 && i + 1 < argc) {
            if (std::strcmp(argv[i + 1], "tts-edge") != 0) {
                std::fprintf(stderr, "error: unsupported preset '%s' (expected 'tts-edge')\n", argv[i + 1]);
                return 1;
            }
            use_tts_edge_preset = true;
            ++i;
        } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (in_path.empty()) {
            in_path = argv[i];
        } else if (out_path.empty()) {
            out_path = argv[i];
        } else if (type_arg.empty()) {
            type_arg = argv[i];
        }
    }

    if (in_path.empty() || out_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    ggml_type uniform_type = GGML_TYPE_COUNT;
    if (!use_tts_edge_preset) {
        if (type_arg.empty()) {
            use_tts_edge_preset = true;
        } else {
            uniform_type = parse_ggml_type_name(type_arg);
            if (uniform_type == GGML_TYPE_COUNT) {
                std::fprintf(stderr, "error: unknown quantization type '%s'\n", type_arg.c_str());
                return 1;
            }
        }
    }

    ggml_context * ctx_data = nullptr;
    gguf_init_params gparams = { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_data };
    gguf_context * ctx_in = gguf_init_from_file(in_path.c_str(), gparams);
    if (!ctx_in || !ctx_data) {
        std::fprintf(stderr, "error: failed to open input GGUF '%s'\n", in_path.c_str());
        return 1;
    }

    gguf_context * ctx_out = gguf_init_empty();
    gguf_set_kv(ctx_out, ctx_in);

    const int64_t n_tensors = gguf_get_n_tensors(ctx_in);
    std::vector<std::vector<uint8_t>> owned_buffers;
    owned_buffers.reserve((size_t) n_tensors);

    double bytes_in = 0.0, bytes_out = 0.0;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_in, i);
        ggml_tensor * cur = ggml_get_tensor(ctx_data, name);
        if (!cur) {
            std::fprintf(stderr, "error: missing tensor '%s'\n", name);
            gguf_free(ctx_out);
            gguf_free(ctx_in);
            ggml_free(ctx_data);
            return 1;
        }

        const size_t src_bytes = ggml_nbytes(cur);
        bytes_in += (double) src_bytes;

        ggml_type dst_type = GGML_TYPE_COUNT;
        if (use_tts_edge_preset) {
            dst_type = vedic_kokoro_tts_edge_select_type(name, cur->ne[0], cur->ne[1]);
        } else if (cur->ne[0] >= 32 && cur->ne[1] > 1 && std::strstr(name, "weight") != nullptr &&
                   std::strstr(name, "norm") == nullptr) {
            dst_type = uniform_type;
        }
        if (dst_type == GGML_TYPE_COUNT || cur->type != GGML_TYPE_F32) {
            gguf_add_tensor(ctx_out, cur);
            bytes_out += (double) src_bytes;
            continue;
        }

        const int64_t n_per_row = cur->ne[0];
        const int64_t nrows     = ggml_nrows(cur);
        const size_t  row_size  = ggml_row_size(dst_type, n_per_row);
        owned_buffers.emplace_back(row_size * (size_t) nrows);
        uint8_t * qbuf = owned_buffers.back().data();

        ggml_quantize_chunk(dst_type, (const float *) cur->data, qbuf, 0, nrows, n_per_row, nullptr);

        cur->type = dst_type;
        cur->data = qbuf;
        cur->nb[0] = ggml_type_size(dst_type);
        cur->nb[1] = row_size;
        cur->nb[2] = cur->nb[1] * (size_t) cur->ne[1];
        cur->nb[3] = cur->nb[2] * (size_t) cur->ne[2];

        gguf_add_tensor(ctx_out, cur);
        bytes_out += (double) owned_buffers.back().size();
        std::printf("[%2lld/%2lld] %-36s -> %-8s (%.2f MiB -> %.2f MiB)\n",
                    (long long) (i + 1), (long long) n_tensors, name, ggml_type_name(dst_type),
                    src_bytes / (1024.0 * 1024.0), owned_buffers.back().size() / (1024.0 * 1024.0));
    }

    if (!gguf_write_to_file(ctx_out, out_path.c_str(), false)) {
        std::fprintf(stderr, "error: failed to write quantized GGUF '%s'\n", out_path.c_str());
        gguf_free(ctx_out);
        gguf_free(ctx_in);
        ggml_free(ctx_data);
        return 1;
    }

    std::printf("vedic-kokoro-quantize: weight tensors %.2f MiB -> %.2f MiB (%.2fx compression) written to %s\n",
                bytes_in / (1024.0 * 1024.0), bytes_out / (1024.0 * 1024.0),
                bytes_in / std::max(1.0, bytes_out), out_path.c_str());

    gguf_free(ctx_out);
    gguf_free(ctx_in);
    ggml_free(ctx_data);
    return 0;
}
