---
license: apache-2.0
library_name: gguf
pipeline_tag: text-to-speech
language:
  - en
  - hi
  - es
  - fr
  - it
  - pt
  - ja
  - zh
base_model:
  - hexgrad/Kokoro-82M
tags:
  - vedic-kokoro
  - vedic-llama.cpp
  - kokoro
  - tts
  - ssml
  - full-duplex
  - realtime-audio
  - voice-matching
  - gguf
---

# Kokoro-82M-Vedic-GGUF (Vedic-Kokoro + Vedic-Duplex)

Pre-quantized mixed-precision GGUF speech weights (`--vedic-preset tts-edge`) and multimodal vocoder projector (`mmproj`) converted from [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M) (Apache 2.0 License) for **Vedic-Kokoro**.

`Vedic-Kokoro` builds on the `ggml`, `mtmd`, and `llama-server` C/C++ foundations of upstream [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (Georgi Gerganov and contributors, MIT License).

- **Vedic-Kokoro Repository:** [https://github.com/mihirtailoraipm-ux/vedic-kokoro](https://github.com/mihirtailoraipm-ux/vedic-kokoro)
- **Required Execution Runtime:** [https://github.com/mihirtailoraipm-ux/vedic-llama.cpp](https://github.com/mihirtailoraipm-ux/vedic-llama.cpp) (`vedic/main`)
- **Public Technical Overview & Benchmarks (Notion):** [https://gold-magician-df3.notion.site/Vedic-Kokoro-v1-0-0-Sub-110ms-Emotional-TTS-and-Full-Duplex-Local-Voice-443bd9a4a0d6811eae84df3048360ab2](https://gold-magician-df3.notion.site/Vedic-Kokoro-v1-0-0-Sub-110ms-Emotional-TTS-and-Full-Duplex-Local-Voice-443bd9a4a0d6811eae84df3048360ab2)
- **Pre-Quantized Companion Brain LLM GGUFs (Meta Llama & Alibaba Qwen):** [https://huggingface.co/Mihirt10](https://huggingface.co/Mihirt10)
- **Base Weights Credit:** [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M) (Apache 2.0)

---

## Important Execution Requirement

`Vedic-Kokoro` is an individual project that **requires `vedic-llama.cpp` for execution**. Stock `llama.cpp` cannot load `Kokoro-82M-Vedic-TTS-Edge.gguf`.

Why `vedic-llama.cpp` is required:
1. `Kokoro-82M-Vedic-TTS-Edge.gguf` compresses ALBERT feed-forward and token embedding tensors into `VQ3_H` (`3.625` bits per weight, storing 16 weights as small offsets around a local base value instead of zero - hence the name Vedic, as it is inspired by the base-offset sutras of Vedic mathematics). Only `vedic-llama.cpp` provides `VQ3_H` execution kernels across CPU, Apple Metal, NVIDIA CUDA, AMD ROCm, and Vulkan.
2. Full-duplex `/v1/realtime` voice mode (`vedic-kokoro-server --vedic-duplex`) pairs these TTS weights with pre-quantized `VQ2_H` / `VQ3_H` Brain LLMs and rotated `4.25`-bit `kv_nq4_h` KV cache from `vedic-llama.cpp`.

---

## Files in This Repository

| File | Size | Purpose |
|---|---|---|
| `Kokoro-82M-Vedic-TTS-Edge.gguf` | `39.77 MiB` | ALBERT PL-BERT text encoder (`3.11 MiB` neural weights compressed `7.1x` from `22.18 MiB` FP32 via `VQ3_H` + `Q4_K`, plus `36.66 MiB` embedded offline pronunciation lexicon) |
| `mmproj-Kokoro-82M-F16.gguf` | `198.80 MiB` | `StyleTTS2` prosody predictor, 54-voice style manifold (`[510, 256]`), and `iSTFTNet` vocoder preserved in `F16` for artifact-free harmonic phase synthesis |

---

## Plain-English Summary

`hexgrad/Kokoro-82M` gives clean speech from an 82M non-autoregressive model that does not hallucinate words or skip digits. Python/PyTorch and ONNX wrappers (`kokoro`, `kokoro-onnx`) work well in Python or ONNX workflows, while native C/C++ desktop, kiosk, and game builders often need a single binary without Python at runtime, without `espeak-ng`, and without full-sentence audio buffering.

`Vedic-Kokoro` upgrades Kokoro in pure C11 and C++17:
- **7.1x Smaller Encoder Weights With Exact Sample-Duration Parity:** `Kokoro-82M-Vedic-TTS-Edge.gguf` shrinks 32-bit ALBERT weights from `22.18 MiB` to `2.89 - 3.11 MiB` (`39.77 MiB` total file), preserving exact `160,200`-sample (`6.675s`) duration parity with `F32` (whereas uniform `Q8_0` drifts by `75 ms`) at `8.78 dB` log-STFT spectral SNR (`0.9964` frame-aligned acoustic envelope cosine).
- **Fast Host and GPU DSP:** Angle-addition harmonic recurrence cuts `SineGen` trigonometric calls by **9x** (`216,000` down to `24,000` per second). A Good-Thomas `4 x 5` prime-factor butterfly cuts 20-point STFT/iSTFT multiplies by **13.75x** (`440` down to `32` multiplies per frame). Fused `Snake` kernels and 256-thread GPU `col2im_1d` upsampling reach **`9.05x to 10.76x` realtime** synthesis speed on an Apple M4 Pro (24 GB).
- **89 to 104 ms Streaming Time-To-First-Audio:** Tiled `200 ms` Overlap-Save vocoding with a `5 ms` cosine crossfade starts audio playback in **`88.95 to 103.86 ms`** (`109.34 ms` medium) instead of waiting `1,376 ms` for the full sentence.
- **Emotions, Google Cloud SSML, and Reference-Clip Voice Matching:** Steers Kokoro's internal duration (`dur`), base-offset pitch (`F0`), vocal energy (`en`), breath voicing (`uv`), and split `style_pred[128..255]` latents before the vocoder runs. Supports `<google:style>`, `[excited]`, `[calm]`, `[empathetic]`, `[firm]`, `[whisper]`, speaker-matched `[breath]` / `[sigh]` / `[chuckle]`, `--tts-speaker-file` reference-clip voice matching (54-voice manifold blend + pitch lock), `48 kHz` Studio Air, and `-16 LUFS` mastering.
- **Full-Duplex Voice With Pre-Quantized Vedic GGUF LLMs:** Speaks micro-clauses while `Llama-3.1-8B`, `Qwen2.5-14B`, or `Qwen2.5-32B` is still decoding, soft-ducks `-12 dB` on short coughs (`40 to 120 ms`), and cuts in at `140 ms` on real user speech with syllable-exact LLM KV cache rollback. *(Use headphones in `v1.0.0` so your microphone does not pick up speaker output; open-speaker echo cancellation is planned for `v2.0`.)*

---

## Comparison vs Original Kokoro: Numbers and Performance

Measured on an Apple M4 Pro (24 GiB unified RAM, Metal GPU + ARM64 CPU) on official `Kokoro-82M` weights.

| Metric | Original Kokoro (`hexgrad/Kokoro-82M` PyTorch; `kokoro-onnx` ~150 MB) | Stock `llama.cpp` Kokoro (`F32` / `Q8_0`) | `Vedic-Kokoro` (`Kokoro-82M-Vedic-TTS-Edge.gguf`) |
|---|---|---|---|
| **Runtime Environment Footprint** | `~2,500 MB` PyTorch (`~150 MB` ONNX) + `espeak-ng` | `~25 MB` C++ (`espeak-ng` required outside EN) | **`~20 MB` C++ (`zero Python at runtime`, `0` `espeak-ng`)** |
| **Backbone File Size** | `312 MiB` (`kokoro-v1_0.pth` FP32 + `.pt` voices) | `58.91 MiB` (`F32`) / `42.83 MiB` (`Q8_0`) + `198.80 MiB` `mmproj` | **`39.77 MiB` (`tts-edge`) + `198.80 MiB` `mmproj`** |
| **ALBERT Neural Weight Tensors** | `22.18 MiB` (`32.00` bpw) | `22.18 MiB` (`F32`) / `5.92 - 6.10 MiB` (`Q8_0`, `8.8` bpw) | **`2.89 - 3.11 MiB` (`~4.5` bpw, `7.1x` smaller than FP32)** |
| **Fidelity & Duration Parity vs FP32** | `1.0000` (FP32 reference, `160,200` samples) | `Q8_0`: `12.68 dB` log-STFT SNR (`75 ms` duration drift) | **`8.78 dB` log-STFT SNR + exact `160,200`-sample match** |
| **`SineGen` Trig Calls per Second** | `216,000` | `216,000` | **`24,000` (`9x` fewer, `80.85 dB` SNR)** |
| **`20-pt` STFT / iSTFT Multiplies / Frame** | `440` | `440` | **`32` (`13.75x` fewer, `130.96 dB` SNR)** |
| **Synthesis Speed (30.5s audio, M4 Pro)** | `~5x to 8x` warm (after Python/ONNX load) | `4.61x` realtime (`6.61s`) | **`9.05x` incl. cold load (`3.37s`, `10.76x` warm)** |
| **HTTP Streaming Time-To-First-Audio** | Sentence-buffered (`~350 to 900 ms`) | `1,376.0 ms` (single chunk after flush) | **`88.95 - 103.86 ms` min / `109.34 ms` medium** |
| **Full-Duplex Brain-LLM-to-Speech Latency** | External ASR + LLM + TTS pipeline (`~600 to 1,500 ms`) | Not supported with text-only Brain LLM | **`145.38 ms` (0.5B) / `624.92 ms` (cold 8B Vedic) over `/v1/realtime`** |

---

## Comparison vs Original Kokoro: Features

| Feature | Original Kokoro (`hexgrad/Kokoro-82M`) | Stock `llama.cpp` Kokoro | `Vedic-Kokoro` |
|---|---|---|---|
| **Zero Python at runtime, zero `espeak-ng`** | No | Partial (EN only without `espeak-ng`) | **Yes** |
| **Sub-110ms tiled Overlap-Save audio streaming** | No | No | **Yes (`200 ms` tiles + `5 ms` crossfade)** |
| **Google Cloud SSML (`<speak>`, `<prosody>`, `<break>`, `<emphasis>`, `<say-as>`, `<phoneme>`)** | No | No | **Yes** |
| **Emotional `<google:style>` (`lively`, `calm`, `empathetic`, `firm`, `apologetic`)** | No | No | **Yes** |
| **Inline acting tags (`[excited]`, `[calm]`, `[firm]`, `[sad]`, `[whisper]`)** | No | No | **Yes** |
| **Speaker-matched `[breath]`, `[sigh]`, and `[chuckle]`** | No | No | **Yes** |
| **Multi-speaker dialogue (`<\|speaker:0\|>`, `[speaker:name]`, `<voice>`)** | Manual script loop | No | **Yes** |
| **Millisecond `<mark>` JSON timestamps and word spans** | No | No | **Yes (`"return_marks": true`)** |
| **C++ text normalizer (`$42.50`, `3:30pm`, `2026-12-27`, `1st`, URLs)** | Partial in Python | No | **Yes** |
| **Pure-C++ Hindi Devanagari and Spanish/Romance G2P** | Needs `misaki` + `espeak-ng` | No | **Yes** |
| **OpenAI voice names (`alloy`, `nova`, `echo`, `onyx`, etc.) and blends** | No | No | **Yes (`af_heart:0.65+bf_emma:0.35`)** |
| **Reference-clip voice matching (`--tts-speaker-file`)** | No | Errors out | **Yes (54-voice manifold blend + `F0` pitch lock)** |
| **48 kHz Studio Air output and `-16 LUFS` broadcast loudness** | No (24 kHz raw) | No (24 kHz raw) | **Yes (`VEDIC_KOKORO_48K=1` + LUFS)** |
| **Full-Duplex `/v1/realtime` with cough soft-duck and KV rollback** | No | No | **Yes (`--vedic-duplex`, use headphones in v1.0.0)** |

---

## How to Run TTS and Full-Duplex Voice With Pre-Quantized Vedic GGUFs

### Step 1: Build `vedic-kokoro` (Linked to `vedic-llama.cpp`)

```bash
git clone -b vedic/main https://github.com/mihirtailoraipm-ux/vedic-llama.cpp.git
git clone https://github.com/mihirtailoraipm-ux/vedic-kokoro.git
cd vedic-kokoro

# Use -DGGML_METAL=ON on macOS, -DGGML_CUDA=ON on NVIDIA, or -DGGML_VULKAN=ON on AMD/Intel
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON
cmake --build build --config Release -j
```

### Step 2: Download `Kokoro-82M-Vedic-GGUF` and a Pre-Quantized Brain LLM GGUF

```bash
# Download Vedic-Kokoro TTS weights (converted from hexgrad/Kokoro-82M)
hf download Mihirt10/Kokoro-82M-Vedic-GGUF \
  Kokoro-82M-Vedic-TTS-Edge.gguf \
  mmproj-Kokoro-82M-F16.gguf \
  --local-dir ./models

# Choose one pre-quantized Vedic Brain LLM for your machine's RAM:
# - 8 GB laptop:  Mihirt10/Llama-3.1-8B-Instruct-Vedic-GGUF (Meta Llama-3.1-8B)
# - 16 GB laptop: Mihirt10/Qwen2.5-14B-Instruct-Vedic-GGUF  (Alibaba Qwen2.5-14B)
# - 24 GB system: Mihirt10/Qwen2.5-32B-Instruct-Vedic-GGUF  (Alibaba Qwen2.5-32B)
hf download Mihirt10/Llama-3.1-8B-Instruct-Vedic-GGUF \
  Llama-3.1-8B-Instruct-vedic-laptop-8gb.gguf \
  --local-dir ./models
```

### Step 3: Run CLI Speech Synthesis or Full-Duplex `/v1/realtime` Voice

```bash
# A. Expressive CLI TTS with SSML, whisper, and automatic currency/time normalization
./build/bin/vedic-kokoro-tts \
  -m ./models/Kokoro-82M-Vedic-TTS-Edge.gguf \
  -mm ./models/mmproj-Kokoro-82M-F16.gguf \
  -p '<speak><google:style name="lively">Order 1st total is $42.50 at 3:30pm.</google:style><break time="250ms"/>[whisper] Generated locally in C++ with zero Python at runtime.</speak>' \
  --tts-voice nova \
  -o sample.wav

# B. Full-Duplex /v1/realtime Server (use headphones in v1.0.0)
./build/bin/vedic-kokoro-server \
  -m ./models/Llama-3.1-8B-Instruct-vedic-laptop-8gb.gguf \
  -ngl 99 -fa on -ctk kv_nq4_h -ctv kv_nq4_h -c 16384 \
  --vedic-duplex \
  --vedic-tts-model ./models/Kokoro-82M-Vedic-TTS-Edge.gguf \
  --vedic-tts-mmproj ./models/mmproj-Kokoro-82M-F16.gguf \
  --tts-voice nova \
  --port 8090
```

---

## Real-World Use-Case Scenarios

1. **Private Offline Medical Triage and Clinic Desk:** Patient audio never leaves the local computer. Uses `[empathetic]` and `[calm]` voice delivery, reads dates and dosages accurately, and ignores brief patient coughs via `-12 dB` soft-ducking.
2. **Hands-Free Local Coding and Debugging Partner (With Headphones):** Pairs `Qwen2.5-14B` (`64k` context) or `Qwen2.5-32B` (`16k` context) with `Vedic-Kokoro` on a 16 GB or 24 GB laptop. When you interrupt mid-answer, syllable-exact KV rollback trims unspoken tokens so conversation context stays exact.
3. **Bilingual Hindi and English Retail or Banking Kiosk:** Runs as one `~20 MB` C++ binary with zero Python at runtime and zero `espeak-ng`, reading Hindi Devanagari, English, currency, and account numbers with zero word hallucinations.
4. **Air-Gapped Factory and Aircraft Maintenance Headset:** Operates offline on noisy shop floors where short tool clanks (`< 120 ms`) only duck volume briefly while spoken commands (`"Stop, repeat step three"`) interrupt in `140 ms`.
5. **Local Game NPC Voice and `-16 LUFS` Audiobook Mastering:** Uses only `39.77 MiB` for the TTS GGUF, leaving GPU VRAM free for 3D rendering while offering `[whisper]`, `[breath]`, `[sigh]`, `[chuckle]`, `--tts-speaker-file` reference-clip voice matching, `<mark>` lip-sync timestamps, and `48 kHz` Studio Air.
6. **Interactive Language Coach:** Supports English, Spanish, Hindi, French, Italian, and Portuguese with `<phoneme>` IPA control, vocal affect mirroring, and quiet `-6 dB` active-listening backchannels.
