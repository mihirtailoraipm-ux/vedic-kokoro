# Vedic-Kokoro TTS and Vedic-Duplex Realtime Voice Guide

Built on the `ggml`, `mtmd`, and `llama-server` C/C++ foundations of upstream [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (Georgi Gerganov and contributors, MIT License) and [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M) speech weights (Apache 2.0 License).

This guide explains how `Vedic-Kokoro` and `Vedic-Duplex` work on top of `vedic-llama.cpp`, and gives step-by-step commands for Windows, Linux, and macOS.

`Vedic-Kokoro` is an individual project. It is not merged into `vedic-llama.cpp` (`vedic/main`), and it requires `vedic-llama.cpp` to build and execute. While Python and ONNX wrappers such as `kokoro` and `kokoro-onnx` work well in Python or ONNX workflows, `Vedic-Kokoro` gives C/C++ desktop, kiosk, and game builders one ~20 MB executable with zero Python at runtime and zero `espeak-ng` binary.

---

## 1. What Changed in Plain English (Before vs After)

### 1.1 Harmonic Pitch Source (`SineGen`)
- **Before:** For every audio sample (`24,000` times per second), the engine called 9 separate trigonometric `sinf()` functions and 9 Gaussian random number calls for the 9 voice harmonics (`216,000` `sinf` calls per second of speech).
- **After (Angle-Addition Recurrence):** Once the engine computes the base pitch angle `phi`, each higher harmonic `(k+1)*phi` uses a 1-multiply recurrence: `sin((k+1)*phi) = 2*cos(phi)*sin(k*phi) - sin((k-1)*phi)`. The sum of 9 independent Gaussian noise channels also reduces to 1 L2-scaled Gaussian sample. This cuts trigonometric and random calls by **9x** (`80.85 dB` harmonic SNR).

### 1.2 20-Point Short-Time Fourier Transform (`STFT` and `iSTFT`)
- **Before:** Stock code ran a `20 x 11` matrix loop (`440` multiplies per 5-sample hop) because 20 is not a power of two.
- **After (Good-Thomas `4 x 5` Prime-Factor Butterfly):** Because `20 = 4 * 5` and `gcd(4, 5) = 1`, the 20 samples map onto a `4 x 5` grid with zero twiddle factors between axes. The 4-point axis uses only additions and subtractions (`0` multiplies), and the 5-point axis uses `8` multiplies. Total work drops from `440` multiplies to **`32` multiplies per frame** (`13.75x` fewer multiplies, `130.96 dB` reconstruction SNR).

### 1.3 Vocoder `Snake` Activation and Upsampling Across All GPUs and CPUs
- **Before:** Each of the 48 `Snake` layers (`x + sin^2(a*x) / a`) ran as 5 separate tensor passes (`240` passes total), and `ups.0` / `ups.1` transposed convolutions launched 1 scalar thread per GPU threadgroup.
- **After:**
  - On CPU: Fused single-pass ARM64 NEON and x86-64 AVX2 `vedic_snake_rows_f32` (`144.46 dB` SNR).
  - On GPU (Metal, CUDA, Vulkan, ROCm): Reordered graph nodes unlock single-kernel `Snake` autofusion across all 48 layers, replace 1-thread `conv_transpose_1d` with hardware GEMM + 256-thread `col2im_1d`, and remove 55 redundant 3D tensor permutation copies.
  - All 6 BiLSTM prosody weights are cached once per loaded model in RAM and run through a 4-row SIMD GEMV + Pade-(3,3) gate kernel.

### 1.4 Sub-110ms Tiled Overlap-Save Streaming
- **Before:** Stock `llama.cpp` Kokoro synthesized the entire sentence or paragraph in one buffer before emitting the first audio sample (`1,376 ms` wait on a 7.6-second sentence, `6,129 ms` wait on a 30-second paragraph).
- **After:** `STAGE_DEC` decodes `200 ms` first tiles (8 frames) and `300 ms` steady tiles (12 frames) with a 6-frame receptive-field halo and a `5 ms` raised-cosine equal-power crossfade. Time-To-First-Audio drops to **`88.95 to 103.86 ms`** (`109.34 ms` medium) on HTTP chunked streaming.

### 1.5 `--vedic-preset tts-edge` Mixed-Precision Quantization
- Keeps 1D convolution filters (`ne0 < 32`) and the `mmproj` vocoder in FP16, keeps shared ALBERT attention matrices in `Q4_K`, and compresses FFN and embedding weights to 3.625-bit local base-offset `VQ3_H` (measuring 16 weights as small offsets around a local base instead of zero - hence the name Vedic, as it is inspired by the base-offset sutras of Vedic mathematics; executed by `vedic-llama.cpp`).
- Shrinks the 32-bit ALBERT weight matrices **7.1x** (`22.18 MiB` down to `2.89 - 3.11 MiB`, total GGUF file with embedded English lexicon `58.91 MiB` down to `39.77 MiB`) with **`8.78 dB` log-STFT spectral SNR** and exact `160,200`-sample (`6.675s`) duration parity with `F32` (whereas uniform `Q8_0` at `12.68 dB` drifts by `75 ms`).

---

## 2. Google Cloud SSML, Inline Emotions, Normalizer, Multilingual G2P, and Reference-Clip Voice Matching

### 2.1 Supported Google Cloud SSML Tags
Pass any `<speak>...</speak>` string directly to `vedic-kokoro-tts -p`, `POST /tts`, or `POST /v1/audio/speech`:
- `<speak>`, `<p>`, `<s>` (automatic paragraph and sentence pauses)
- `<break time="350ms"/>` or `<break strength="medium|strong|x-strong"/>`
- `<prosody rate="fast|115%" pitch="+2st|+10%" volume="+3dB|loud">`
- `<google:style name="lively|calm|empathetic|firm|apologetic">`
- `<emphasis level="strong|moderate|reduced">`
- `<say-as interpret-as="characters|digits|cardinal|ordinal|date|time|telephone|currency|fraction|unit|expletive">` (includes automatic 1 kHz censor bleep for `expletive`)
- `<sub alias="World Wide Web">WWW</sub>`
- `<phoneme alphabet="ipa|x-sampa" ph="...">word</phoneme>`
- `<voice name="af_heart|bm_george|nova|af_heart:0.7+bf_emma:0.3">`
- `<lang xml:lang="en-US|en-GB|es|hi|fr|it|pt">`
- `<mark name="cue_1"/>` (returns exact millisecond JSON `timepoints` and `words` when `"return_marks": true` is sent to `POST /tts`)

### 2.2 Inline Acting and Multi-Speaker Tags (Zero XML Required)
Write natural acting tags inline without XML:
- Styles: `[excited]`, `[lively]`, `[happy]`, `[calm]`, `[empathetic]`, `[warm]`, `[firm]`, `[serious]`, `[sad]`, `[apologetic]`, `[whisper]`
- Vocal-tract non-verbals (synthesized through Kokoro `STAGE_DEC` in the active speaker's own voice): `[breath]`, `[sigh]`, `[chuckle]`
- Pauses and multi-speaker dialogue: `[pause]`, `[pause:400ms]`, `[speaker:af_heart]`, `[speaker:bm_george]`, `<|speaker:0|>` .. `<|speaker:7|>`

### 2.3 Pure-C++ Text Normalizer and Multilingual G2P
- Expands `$42.50`, `EUR 19.99`, `99.5%`, `3:30pm`, `2026-12-27`, `1st/2nd/3rd`, `1/2`, `Dr.`, `Mr.`, `vs.`, `%`, `&`, URLs, and Markdown formatting before phonemization.
- Built-in rule-based phonetic G2P for **Hindi Devanagari** (`--tts-lang hi --tts-voice hf_alpha`, including inherent schwa deletion, nasalization, and aspirated stops), **Spanish** (`--tts-lang es --tts-voice ef_dora`), **Italian** (`if_sara`), **Portuguese** (`pf_dora`), and **French** (`ff_siwis`).

### 2.4 OpenAI Voice Aliases, Multi-Voice Blending, and `--tts-speaker-file` Reference-Clip Voice Matching
- **OpenAI `/v1/audio/speech` aliases:** `alloy`, `nova`, `echo`, `onyx`, `fable`, `shimmer`, `coral`, `sage`, `ash` work out of the box.
- **Voice blending:** Combine any voices with weights, such as `--tts-voice "af_heart:0.65+bf_emma:0.35"`.
- **Reference-clip voice matching (`--tts-speaker-file`):** Pass any `.wav` or `.mp3` reference voice clip (`--tts-speaker-file ref.wav`). `Vedic-Kokoro` extracts median pitch (`F0`), formant tilt, and spectral envelope from the clip, projects onto Kokoro's 54-voice style manifold via simplex convex combination, and locks the base `F0` via base-offset pitch shaping (`0` extra encoder weights).
- **48 kHz Studio Air and LUFS Mastering:** Set `VEDIC_KOKORO_48K=1` for 48 kHz polyphase half-band upsampling with gated sibilant air excitation, and pass `"loudness": -16.0` on `/tts` for ITU-R BS.1770 K-weighted LUFS broadcast loudness normalization.

---

## 3. Vedic-Duplex Full-Duplex `/v1/realtime` Voice Controller (`--vedic-duplex`)

Most speech-to-speech models force you to use a 7B audio LLM and lose conversation synchronization when interrupted.

**Important note on headphones:** Use headphones in `v1.0.0` so your microphone does not pick up speaker output (open-speaker echo cancellation is planned for `v2.0`).

`Vedic-Duplex` separates the **Brain**, the **Spinal Reflex**, and the **Vocal Tract**:
1. **Any Pre-Quantized Vedic Brain LLM (`-m`):** Use Meta `Llama-3.1-8B-Instruct-vedic-laptop-8gb.gguf`, Alibaba `Qwen2.5-14B-Instruct-vedic-laptop-8gb.gguf`, or Alibaba `Qwen2.5-32B-Instruct-vedic-laptop-16gb.gguf` with `-ctk kv_nq4_h -ctv kv_nq4_h -fa on`.
2. **0 MB Sub-20ms C11 DSP Spinal Reflex (`vedic_duplex_reflex_step_f32`):**
   - **`40 to 120 ms` sound while speaking (`SOFT_DUCK`):** Smoothly ducks assistant playback by `-12 dB` (`0.25x`). If it was only a cough or desk tap (`< 140 ms`), smoothly restores gain to `0 dB` (`RESTORE_GAIN`) without interrupting the sentence.
   - **`>= 140 ms` sustained human speech (`BARGE_IN_CUT`):** Fades out the speaker in `5 ms` (zero click), aborts TTS synthesis, cancels LLM decoding, and triggers **syllable-exact KV cache rollback** (`llama_memory_seq_rm`), retaining only the exact byte prefix the user actually heard through their headphones.
   - **Active listening cues (`BACKCHANNEL_CUE`) and auto turn-end (`USER_TURN_END`):** Emits pre-warmed `-6 dB` backchannels (`"Mm-hmm."`, `"Right."`, `"Got it."`) on natural mid-thought pauses and automatically commits user turns after `580 ms` of end-of-turn silence.
   - **4-D Vocal Affect Mirroring:** Measures user pitch (`F0`), pitch slope, energy, and syllable rate to reply in matching `[lively]`, `[calm]`, `[empathetic]`, or `[firm]` prosody.
3. **Sidecar TTS (`--vedic-tts-model` + `--vedic-tts-mmproj`) and Optional Sidecar ASR (`--vedic-asr-model` + `--vedic-asr-mmproj`):** Streams micro-clauses of 4 to 9 words into `200 ms` PCM tiles concurrently while the Brain LLM is still generating tokens (`145.38 ms` measured end-to-end first audio delta on `0.5B`; `624.92 ms` cold `8B`).

---

## 4. Step-by-Step Commands

### Step 1: Run Expressive CLI Speech Synthesis (`vedic-kokoro-tts`)

```bash
# Google Cloud SSML + inline whisper + automatic currency and time expansion
./build/bin/vedic-kokoro-tts \
    -m ./models/Kokoro-82M-Vedic-TTS-Edge.gguf \
    -mm ./models/mmproj-Kokoro-82M-F16.gguf \
    -p '<speak><google:style name="lively">Dr. Patel paid $42.50 at 3:30pm!</google:style><break time="300ms"/>[whisper] Zero Python ran at runtime on this machine.</speak>' \
    --tts-voice nova \
    -o demo.wav

# Multi-speaker dialogue with vocal-tract breath, sigh, and chuckle
./build/bin/vedic-kokoro-tts \
    -m ./models/Kokoro-82M-Vedic-TTS-Edge.gguf \
    -mm ./models/mmproj-Kokoro-82M-F16.gguf \
    -p '[breath] <|speaker:0|> [excited] Wait, did you hear that latency? [chuckle] <|speaker:1|> [calm] [sigh] Under one hundred ten milliseconds to first audio.' \
    -o dialogue.wav

# Reference-clip voice matching (54-voice manifold blend + pitch lock) + 48 kHz Studio Air output
VEDIC_KOKORO_48K=1 ./build/bin/vedic-kokoro-tts \
    -m ./models/Kokoro-82M-Vedic-TTS-Edge.gguf \
    -mm ./models/mmproj-Kokoro-82M-F16.gguf \
    --tts-speaker-file reference_voice.wav \
    -p 'This sentence matches the median pitch and closest vocal timbre blend of the reference audio file.' \
    -o matched_48k.wav
```

### Step 2: Run OpenAI-Compatible Streaming TTS Server (`/v1/audio/speech` and `/tts`)

```bash
./build/bin/vedic-kokoro-server \
    -m ./models/Kokoro-82M-Vedic-TTS-Edge.gguf \
    -mm ./models/mmproj-Kokoro-82M-F16.gguf \
    -ngl 99 --port 8080

# Stream raw 24 kHz 16-bit PCM chunks (~90-105 ms Time-To-First-Audio)
curl -N -X POST http://127.0.0.1:8080/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{"model":"kokoro","input":"[lively] Streaming starts right away!","voice":"nova","response_format":"pcm","stream":true}' \
    --output stream.pcm
```

### Step 3: Run Full-Duplex `/v1/realtime` Voice Server (`--vedic-duplex`, Wear Headphones in `v1.0.0`)

```bash
./build/bin/vedic-kokoro-server \
    -m ./models/Llama-3.1-8B-Instruct-vedic-laptop-8gb.gguf \
    -ngl 99 -fa on -ctk kv_nq4_h -ctv kv_nq4_h -c 16384 \
    --vedic-duplex \
    --vedic-tts-model ./models/Kokoro-82M-Vedic-TTS-Edge.gguf \
    --vedic-tts-mmproj ./models/mmproj-Kokoro-82M-F16.gguf \
    --tts-voice nova \
    --port 8090
```
