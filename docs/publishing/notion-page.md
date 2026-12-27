# Vedic-Kokoro v1.0.0: Sub-110ms Emotional TTS and Full-Duplex Local Voice

Built on the `ggml`, `mtmd`, and `llama-server` C/C++ foundations of upstream [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (Georgi Gerganov and contributors, MIT License) and [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M) speech weights (Apache 2.0 License).

`Vedic-Kokoro` (`v1.0.0`) is an individual, MIT-licensed C11 and C++17 text-to-speech and full-duplex voice runtime with zero Python at runtime, sub-4-bit local base-offset encoder compression, neural-latent prosody control, and live LLM KV cache rollback.

- **Project Separation Rule:** `Vedic-Kokoro` is not merged into `vedic-llama.cpp` (`vedic/main`). Both projects remain separate repositories, and `Vedic-Kokoro` depends on `vedic-llama.cpp` for execution (`VQ3_H`, `VQ2_H`, `kv_nq4_h`, and `ggml-vedic` kernels).
- **Vedic-Kokoro GitHub Repository:** https://github.com/mihirtailoraipm-ux/vedic-kokoro
- **Required Runtime (`vedic-llama.cpp`):** https://github.com/mihirtailoraipm-ux/vedic-llama.cpp
- **Pre-Quantized TTS Weights (from `hexgrad/Kokoro-82M`):** https://huggingface.co/Mihirt10/Kokoro-82M-Vedic-GGUF
- **Pre-Quantized Brain LLM Checkpoints (Meta Llama & Alibaba Qwen):** https://huggingface.co/Mihirt10
- **Companion `vedic-llama.cpp` Notion Hub:** https://gold-magician-df3.notion.site/vedic-llama-cpp-v1-0-0-Faster-Small-Memory-Local-LLMs-and-Multiplier-Free-AI-Chip-Math-442bd9a4a0d681bb897cc3202ff1ebea

---

## Key Results at a Glance

- **7.1x Smaller Encoder Weights With Exact Duration Parity:** Compresses 32-bit ALBERT weight tensors from `22.18 MiB` to `2.89 - 3.11 MiB` (`39.77 MiB` total GGUF with embedded offline English lexicon). Preserves exact `160,200`-sample (`6.675s`) duration parity with FP32 (where uniform `Q8_0` drifts by `75 ms`) at `8.78 dB` log-STFT spectral SNR.
- **89 to 104 ms Streaming First Audio:** Tiled `200 ms` Overlap-Save vocoding with a `5 ms` cosine crossfade cuts HTTP Time-To-First-Audio from `1,376.0 ms` down to `88.95 - 103.86 ms` (`109.34 ms` medium), and synthesizes multi-paragraph speech at `9.05x to 10.76x` realtime on an Apple M4 Pro (24 GB).
- **Zero Python at Runtime and Zero `espeak-ng`:** One self-contained C++ binary adds Google Cloud SSML, inline acting tags (`[excited]`, `[calm]`, `[whisper]`), speaker-matched `[breath]` / `[sigh]` / `[chuckle]`, pure-C++ Hindi and Spanish G2P, `48 kHz` Studio Air, `-16 LUFS` loudness, and `--tts-speaker-file` reference-clip voice matching (54-voice manifold blend + pitch lock).
- **Full-Duplex Voice With Pre-Quantized Vedic LLMs:** Speaks micro-clauses concurrently while an `8B`, `14B`, or `32B` Vedic Brain LLM decodes. Soft-ducks `-12 dB` on short coughs (`40 to 120 ms`) and interrupts in `140 ms` on real human speech with syllable-exact LLM KV cache rollback (use headphones in `v1.0.0`).

---

## 1. Architecture Separation and Execution Dependency on `vedic-llama.cpp`

`Vedic-Kokoro` and `vedic-llama.cpp` stay separate so the core LLM engine on `vedic/main` stays lean while voice applications evolve independently.

At the same time, `Vedic-Kokoro` enforces a strict build-time and startup dependency on `vedic-llama.cpp`:
1. `Kokoro-82M-Vedic-TTS-Edge.gguf` stores feed-forward and token embedding layers in `VQ3_H` (`3.625` bits per weight, grouping 16 weights as small offsets around a local base value instead of zero - hence the name Vedic, as it is inspired by the base-offset sutras of Vedic mathematics). Stock `llama.cpp` does not contain `VQ3_H` kernels and cannot load the file.
2. In full-duplex `/v1/realtime` mode, `vedic-kokoro-server --vedic-duplex` executes `VQ2_H` and `VQ3_H` Vedic Brain LLM weights alongside rotated `4.25`-bit `kv_nq4_h` KV cache from `vedic-llama.cpp`.
3. `CMakeLists.txt` checks for `ggml/include/ggml-vedic.h` and `GGML_TYPE_VQ3_H` at build time, and `vedic_kokoro_verify_vedic_llama_runtime()` verifies `VQ3_H`, `VQ2_H`, and `KV_NQ4_H` registration at process startup.

---

## 2. Comparison vs Original Kokoro: Numbers and Performance

Measured on an Apple M4 Pro (24.0 GiB unified RAM, Metal GPU + ARM64 CPU) using official `hexgrad/Kokoro-82M` weights. Python and ONNX wrappers (`kokoro`, `kokoro-onnx`) work well in Python/ONNX stacks; the table below compares runtime footprint and C++ streaming performance.

| Metric | Original Kokoro (`hexgrad/Kokoro-82M` PyTorch; `kokoro-onnx` ~150 MB) | Stock `llama.cpp` Kokoro (`F32` / `Q8_0`) | `Vedic-Kokoro` (`tts-edge` on `vedic-llama.cpp`) |
|---|---|---|---|
| **Runtime Environment Footprint** | `~2,500 MB` PyTorch (`~150 MB` ONNX) + `espeak-ng` | `~25 MB` C++ (`espeak-ng` required outside EN) | **`~20 MB` pure C++ (`zero Python at runtime`, `0` `espeak-ng`)** |
| **Backbone File Size** | `312 MiB` (`kokoro-v1_0.pth` FP32 + `.pt` voices) | `58.91 MiB` (`F32`) / `42.83 MiB` (`Q8_0`) + `198.80 MiB` `mmproj` | **`39.77 MiB` (`tts-edge`) + `198.80 MiB` `mmproj`** |
| **ALBERT Neural Weight Tensors** | `22.18 MiB` (`32.00` bpw) | `22.18 MiB` (`F32`) / `5.92 - 6.10 MiB` (`Q8_0`, `8.8` bpw) | **`2.89 - 3.11 MiB` (`~4.5` bpw, `7.1x` smaller than FP32)** |
| **Log-STFT Spectral SNR & Duration vs FP32** | `160,200` samples (FP32 reference) | `Q8_0`: `12.68 dB` log-STFT SNR (`75 ms` duration drift) | **`8.78 dB` log-STFT SNR + exact `160,200`-sample match** |
| **`SineGen` Trig Calls per Second** | `216,000` (`9` harmonics x `24,000 Hz`) | `216,000` scalar `sinf()` calls | **`24,000` (`9x` fewer, `80.85 dB` harmonic SNR)** |
| **`20-pt` STFT / iSTFT Multiplies / Frame** | `440` (`20 x 11` DFT or padded FFT) | `440` scalar nested loop | **`32` (`13.75x` fewer, `130.96 dB` reconstruction SNR)** |
| **`Snake` Kernel Passes (48 layers)** | `240` unfused ops (`5` per layer) | `240` unfused GGML ops + 1-thread `conv_transpose_1d` | **`48` fused `Snake` passes + 256-thread `col2im_1d`** |
| **Synthesis Speed (30.5s paragraph, M4 Pro)** | `~5x to 8x` warm (after Python/ONNX load) | `4.61x` realtime (`6.61s` wall time) | **`9.05x` incl. cold load (`3.37s`, `10.76x` warm)** |
| **HTTP Streaming Time-To-First-Audio** | Sentence-buffered (`~350 to 900 ms`) | `1,376.0 ms` (single chunk after flush) | **`88.95 - 103.86 ms` min / `109.34 ms` medium** |
| **Live Brain-LLM-to-Speech Duplex Latency** | External ASR + LLM + TTS pipeline (`~600 to 1,500 ms`) | Not supported with text-only Brain LLM | **`145.38 ms` (0.5B) / `624.92 ms` (cold 8B Vedic) over `/v1/realtime`** |

---

## 3. Comparison vs Original Kokoro: Features

| Capability | Original Kokoro (`hexgrad/Kokoro-82M`) | Stock `llama.cpp` Kokoro | `Vedic-Kokoro` |
|---|---|---|---|
| **Runs with zero Python at runtime** | No (PyTorch; ONNX ports need ONNX Runtime + phonemizer) | Yes | **Yes** |
| **Runs without `espeak-ng` installed** | No | English only | **Yes (embedded EN lexicon + pure-C++ Hindi and Romance G2P)** |
| **True sub-110ms tiled audio streaming** | No | No | **Yes (`200 ms` Overlap-Save tiles + `5 ms` cosine crossfade)** |
| **Google Cloud SSML (`<speak>`, `<prosody>`, `<break>`, `<emphasis>`, `<sub>`, `<phoneme>`)** | No | No | **Yes (steers neural `dur`, `f0`, `en`, and IPA stress)** |
| **Emotional `<google:style>` (`lively`, `calm`, `empathetic`, `firm`, `apologetic`)** | No | No | **Yes (timbre-locked `style_pred` + base-offset `F0` shaping)** |
| **Inline acting tags (`[excited]`, `[calm]`, `[firm]`, `[sad]`, `[whisper]`)** | No | No | **Yes (includes aspirated `har_source` true whisper)** |
| **Speaker-matched `[breath]`, `[sigh]`, and `[chuckle]`** | No | No | **Yes (synthesized through active speaker's vocal tract)** |
| **Multi-speaker dialogue (`<\|speaker:0\|>`, `[speaker:name]`, `<voice>`)** | Manual script loop | No | **Yes (inline speaker switches in one call)** |
| **Millisecond `<mark>` JSON timestamps and word spans** | No | No | **Yes (`"return_marks": true` returns `timepoints` and `words`)** |
| **Pure-C++ currency, date, time, ordinal, and Markdown normalizer** | Partial in Python | No | **Yes (`$42.50`, `3:30pm`, `2026-12-27`, `1st`, URLs)** |
| **OpenAI `/v1/audio/speech` voice names (`alloy`, `nova`, etc.) and blends** | No | Rejected | **Yes, plus blends (`af_heart:0.65+bf_emma:0.35`)** |
| **Reference-clip voice matching (`--tts-speaker-file`) from WAV/MP3** | No (54 fixed files) | Errors out | **Yes (54-voice manifold blend + median `F0` pitch lock)** |
| **48 kHz Studio Air upsampler and `-16 LUFS` broadcast loudness** | 24 kHz raw | 24 kHz raw | **Yes (`VEDIC_KOKORO_48K=1` + ITU-R BS.1770 LUFS)** |
| **Full-Duplex `/v1/realtime` with `-12 dB` cough duck and KV rollback** | No | No | **Yes (`vedic-kokoro-server --vedic-duplex`, use headphones in v1.0.0)** |

---

## 4. How the 7 Vedic-Kokoro Upgrades Work in Plain English

1. **Angle-Addition Harmonic Recurrence in `SineGen`:** Instead of calling 9 separate `sinf()` functions for every sample (`216,000` times per second), the engine computes the base pitch angle once per sample and steps through harmonics 2 to 9 via `sin((k+1)*a) = 2*cos(a)*sin(k*a) - sin((k-1)*a)`. That cuts trigonometric work by `9x` (`80.85 dB` SNR).
2. **Good-Thomas `4 x 5` Prime-Factor 20-Point STFT and iSTFT:** Because `20 = 4 * 5` and `gcd(4, 5) = 1`, the 20 audio samples map onto a `4 x 5` grid with zero twiddle factors between axes. The 4-point axis uses pure additions and subtractions (`0` multiplies), cutting frame work from `440` multiplies to `32` multiplies (`13.75x` reduction, `130.96 dB` SNR).
3. **Fused `Snake` Vocoder Kernels and 256-Thread GPU Upsampling:** All 48 `Snake` layers run as 1 fused pass instead of 5 separate tensor passes, `ups.0` and `ups.1` use hardware GEMM plus 256-thread `col2im_1d`, and BiLSTM prosody weights stay cached in RAM across requests.
4. **200 ms Overlap-Save Streaming Tiles:** `STAGE_DEC` emits an 8-frame (`200 ms`) first audio tile with a 6-frame context halo and a `5 ms` cosine crossfade, starting playback in `88.95 to 103.86 ms`.
5. **Sub-4-Bit `--vedic-preset tts-edge`:** Keeps small 1D filters and the `mmproj` vocoder in FP16, attention layers in `Q4_K`, and feed-forward plus embedding matrices in local base-offset `VQ3_H` (hence the name Vedic, as it is inspired by the base-offset sutras of Vedic mathematics), shrinking ALBERT weights `7.1x` (`22.18 MiB` to `2.89 - 3.11 MiB`) with exact `160,200`-sample duration parity and `8.78 dB` log-STFT spectral SNR vs FP32.
6. **Timbre-Locked Neural-Latent Emotion and Reference-Clip Voice Matching:** Locks speaker identity `ref_s[0..127]` while steering prosody `ref_s[128..255]`, phoneme durations `dur`, base-offset pitch `F0 = F0_base + delta_F0`, energy `en`, and breath voicing `uv` before the vocoder runs. `--tts-speaker-file` projects any reference clip onto Kokoro's 54-voice style manifold and locks median `F0` (`0 MB` extra weights).
7. **Zero-Model-RAM Full-Duplex Spinal Reflex:** A sub-20ms C11 DSP state machine soft-ducks `-12 dB` on `40 to 120 ms` transient sounds (coughs or taps) and auto-recovers if they stop, or fades out and rolls back the Brain LLM KV cache (`llama_memory_seq_rm`) to the exact spoken word on `>= 140 ms` sustained human speech.

---

## 5. How to Use Full-Duplex Realtime Voice With Pre-Quantized Vedic GGUF Weights

**Important note on headphones:** Use headphones in `v1.0.0` so your microphone does not pick up speaker output (open-speaker echo cancellation is planned for `v2.0`).

1. **Build `vedic-kokoro` against `vedic-llama.cpp` (`vedic/main`):** Clone both repos side by side and run `cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON && cmake --build build -j` (use `-DGGML_CUDA=ON` on NVIDIA or `-DGGML_VULKAN=ON` on AMD/Intel).
2. **Download `Kokoro-82M-Vedic-GGUF` and a pre-quantized Vedic Brain LLM for your machine's RAM:**
   - **8 GB Laptop:** `Mihirt10/Llama-3.1-8B-Instruct-Vedic-GGUF` (Meta `Llama-3.1-8B-Instruct-vedic-laptop-8gb.gguf`, `~3.2 GiB` combined)
   - **16 GB Laptop (up to 64k context):** `Mihirt10/Qwen2.5-14B-Instruct-Vedic-GGUF` (Alibaba `Qwen2.5-14B-Instruct-vedic-laptop-8gb.gguf`, `~5.4 GiB` combined)
   - **24 GB Workstation / Mac (32B dense):** `Mihirt10/Qwen2.5-32B-Instruct-Vedic-GGUF` (Alibaba `Qwen2.5-32B-Instruct-vedic-laptop-16gb.gguf`, `~12.4 GiB` combined)
3. **Start `vedic-kokoro-server --vedic-duplex`** with `-ctk kv_nq4_h -ctv kv_nq4_h -fa on` and `--vedic-tts-model Kokoro-82M-Vedic-TTS-Edge.gguf --vedic-tts-mmproj mmproj-Kokoro-82M-F16.gguf`.
4. **Connect over WebSocket (`ws://127.0.0.1:8090/v1/realtime`):** Set `"turn_detection": {"type": "vedic_duplex"}` and stream 20 ms `PCM16` microphone chunks while wearing headphones, even while the assistant speaks.

---

## 6. Real-World Use-Case Scenarios

1. **Private Offline Clinic and Hospital Intake Desk:** Patient audio stays 100% on local hardware. Speaks in `[empathetic]` or `[calm]` prosody, reads dosages and appointment times cleanly, and ignores brief patient coughs via `-12 dB` soft-ducking.
2. **Hands-Free Local Coding and Debugging Partner (With Headphones):** Runs `Qwen2.5-14B` (`64k` context) or `Qwen2.5-32B` (`16k` context) locally with fast voice answers and exact KV rollback whenever you interrupt mid-explanation.
3. **Bilingual Hindi and English Retail, Railway, or Banking Kiosk:** Ships as one `~20 MB` C++ binary with zero Python at runtime and zero `espeak-ng`, reading Hindi Devanagari, English, prices, and digits without LLM word skipping.
4. **Air-Gapped Factory Floor and Aircraft Maintenance Voice Manual:** Ignores short wrench clanks (`< 120 ms`) via soft-duck recovery while cutting in within `140 ms` when the technician says `"Stop, repeat step three"`.
5. **Local Game Character Dialogue and `-16 LUFS` Audiobook Studio:** Uses only `39.77 MiB` for the TTS GGUF while providing `[whisper]`, `[breath]`, `[sigh]`, `[chuckle]`, `--tts-speaker-file` reference-clip voice matching, `<mark>` lip-sync word timestamps, `48 kHz` Studio Air, and `-16 LUFS` mastering.
6. **Interactive Language Tutor With Instant Interruption:** Teaches English, Spanish, French, Italian, Portuguese, and Hindi pronunciation with `<phoneme>` IPA tags, vocal tone mirroring, and `-6 dB` active-listening backchannels.

---

## 7. Honest Current Limits (`v1.0.0`)

1. **Headphones in full-duplex mode:** Use headphones in `v1.0.0` so your microphone does not pick up speaker output (open-speaker echo cancellation is planned for `v2.0`).
2. **Reference-clip voice matching (`--tts-speaker-file`):** Blends across Kokoro's 54-voice style manifold and locks median `F0` (`0 MB` extra encoder weights); rare accents outside the 54-voice subspace wait for a `< 1 MB` neural speaker adapter in `v2.0`.
3. **Built-in C++ G2P languages:** Covers English (`175k` embedded lexicon + letter rules), Hindi Devanagari, Spanish, Italian, Portuguese, and core French with zero `espeak-ng`; raw Japanese kanji and Chinese hanzi still require pre-phonemized input.
