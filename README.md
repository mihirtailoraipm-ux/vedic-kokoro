# Vedic-Kokoro

Fast C++ text-to-speech and full-duplex voice runtime powered by Vedic math DSP kernels and neural-latent prosody control.

- **Individual Repository:** [https://github.com/mihirtailoraipm-ux/vedic-kokoro](https://github.com/mihirtailoraipm-ux/vedic-kokoro)
- **Required Execution Engine:** [https://github.com/mihirtailoraipm-ux/vedic-llama.cpp](https://github.com/mihirtailoraipm-ux/vedic-llama.cpp) (`vedic/main`)
- **Reference Integration Branch:** [https://github.com/mihirtailoraipm-ux/vedic-llama.cpp/tree/vedic/kokoro-duplex](https://github.com/mihirtailoraipm-ux/vedic-llama.cpp/tree/vedic/kokoro-duplex)
- **Pre-Quantized Vedic TTS Weights:** [https://huggingface.co/Mihirt10/Kokoro-82M-Vedic-GGUF](https://huggingface.co/Mihirt10/Kokoro-82M-Vedic-GGUF)
- **Pre-Quantized Vedic LLM Brain Weights:** [https://huggingface.co/Mihirt10](https://huggingface.co/Mihirt10)
- **License:** MIT (code) / Apache 2.0 (`Kokoro-82M` weights)

---

## 1. Architecture Separation and Required Dependency

`Vedic-Kokoro` and `vedic-llama.cpp` are two separate projects. `Vedic-Kokoro` is not merged into `vedic-llama.cpp` (`vedic/main`).

**Important rule:** `Vedic-Kokoro` depends on `vedic-llama.cpp` to build and run. Stock `llama.cpp` cannot execute `Vedic-Kokoro`.

Why `vedic-llama.cpp` is required:
1. `Kokoro-82M-Vedic-TTS-Edge.gguf` stores neural layers in `VQ3_H` (`3.625` bits per weight, Nikhilam base-offset sub-blocks). Only `vedic-llama.cpp` contains the CPU, Apple Metal, NVIDIA CUDA, AMD ROCm, and Vulkan kernels for `VQ3_H`.
2. In full-duplex voice mode (`vedic-kokoro-server --vedic-duplex`), the server runs a Vedic GGUF language model (`VQ2_H` and `VQ3_H` weights plus `kv_nq4_h` rotated 4.25-bit KV cache) as the thinking brain while `Vedic-Kokoro` speaks concurrently.
3. Both CMake (`CMakeLists.txt`) and a startup check (`vedic_kokoro_verify_vedic_llama_runtime()`) verify that `ggml-vedic` and `VQ3_H`/`VQ2_H`/`KV_NQ4_H` are active before execution starts.

---

## 2. What Vedic-Kokoro Changes (Plain ASD-STE100 Explanation)

Original `hexgrad/Kokoro-82M` is an 82-million-parameter non-autoregressive speech model. Because it is non-autoregressive, it does not skip words, slur digits, or enter infinite loops like large autoregressive audio models. However, stock Kokoro requires Python, PyTorch, and `espeak-ng`, buffers entire sentences before playing sound, and offers no emotion tags, no voice cloning, and no full-duplex listening.

`Vedic-Kokoro` fixes each bottleneck in pure C11 and C++17:

1. **Harmonic Voice Source (`SineGen` Baudhayana Recurrence):**
   - **Before:** The vocoder ran 9 separate `sinf()` calls and 9 random noise calls for every audio sample (`216,000` trigonometric calls per second of 24 kHz speech).
   - **After:** We compute the base pitch angle once per sample. We get harmonics 2 through 9 with a 1-multiply angle-addition loop: `sin((k+1)*a) = 2*cos(a)*sin(k*a) - sin((k-1)*a)`. We also combine 9 Gaussian noise draws into 1 L2-scaled sample. Trigonometric calls drop by **9x** (`80.85 dB` signal-to-noise ratio).
2. **20-Point Short-Time Fourier Transform (`4 x 5` Prime-Factor Butterfly):**
   - **Before:** A 20-point window is not a power of two, so stock code used a `20 x 11` matrix loop (`440` multiplies per 5-sample hop).
   - **After:** Because `20 = 4 * 5` and `4` and `5` share no common factor, we map the 20 samples onto a `4 x 5` grid (Good-Thomas Chinese Remainder Theorem). The 4-point axis uses only additions and subtractions (`0` multiplies). The 5-point axis uses `8` multiplies. Work drops from `440` multiplies to **`32` multiplies per frame** (`13.75x` reduction, `130.96 dB` reconstruction accuracy).
3. **Fused `Snake` Vocoder Kernels and 256-Thread GPU Upsampling:**
   - **Before:** All 48 `Snake` layers (`x + sin^2(a*x)/a`) ran as 5 separate tensor passes (`240` passes total). The 1D upsamplers (`ups.0` and `ups.1`) launched only 1 thread per GPU group, and BiLSTM weights were copied on every sentence.
   - **After:** CPU uses a single-pass SIMD `Snake` kernel (ARM64 NEON and x86-64 AVX2, `144.46 dB` SNR). GPUs fuse each `Snake` layer into 1 kernel, run upsampling through hardware matrix units plus 256-thread `col2im_1d`, and cache BiLSTM weights once at load time.
4. **Sub-110ms Overlap-Save Audio Streaming:**
   - **Before:** The engine waited until the full sentence or paragraph finished before sending the first sample (`1,376 ms` wait on a 7.6-second sentence).
   - **After:** The decoder generates a `200 ms` first tile (8 frames) and `300 ms` steady tiles (12 frames) with a 6-frame context halo and a `5 ms` cosine crossfade. First audio arrives in **`103.86 ms`**.
5. **Sub-4-Bit Mixed-Precision Preset (`--vedic-preset tts-edge`):**
   - **Before:** Uncompressed 32-bit ALBERT encoder matrices took `22.18 MiB` (`58.91 MiB` total GGUF with the `36.66 MiB` offline English pronunciation lexicon).
   - **After:** Keeping tiny 1D filters in 16-bit float, attention matrices in `Q4_K`, and feed-forward plus token embeddings in 3.625-bit `VQ3_H` shrinks ALBERT weights **7.1x** to **`3.11 MiB`** (`39.77 MiB` total GGUF). Waveform cosine similarity against exact 32-bit float is **`0.996406`**, which beats 8-bit `Q8_0` (`0.992392`, `42.83 MiB`).
6. **Neural-Latent Emotions, Google Cloud SSML, and Voice Cloning:**
   - **Before:** Post-processing audio wrappers shift pitch after synthesis, which distorts vocal formants and sounds robotic.
   - **After:** Kokoro splits each 256-value voice vector into speaker vocal-tract identity (`0..127`) and prosody delivery (`128..255`). `Vedic-Kokoro` locks speaker identity (`0..127`) and steers `128..255`, phoneme duration (`dur`), Nikhilam base-offset pitch (`F0 = F0_base + delta_F0`), vocal energy (`en`), and breath voicing (`uv`) **before** the vocoder generates sound.
7. **Zero-Model-RAM Spinal Reflex for Full-Duplex Voice (`--vedic-duplex`):**
   - **Before:** Speech-to-speech models use one small audio LLM that weakens coding and math quality, cuts off sentences when a user coughs, and corrupts conversation history when interrupted.
   - **After:** A pure-C DSP reflex (`0 MB` extra neural weights, under `20 ms` step time) monitors incoming microphone audio while any smart 8B, 14B, or 32B Vedic LLM speaks:
     - Sounds lasting `40 to 120 ms` trigger a polite **`-12 dB` soft volume duck**. If the sound stops before `140 ms` (a cough or desk tap), volume returns smoothly to `0 dB` without stopping speech.
     - Human speech lasting **`140 ms` or longer** fades playback out in `5 ms`, stops synthesis, and **rolls back the Brain LLM KV cache (`llama_memory_seq_rm`) to the exact word the user heard**.

---

## 3. Comparison vs Original Kokoro: Numbers and Performance

Measured on an Apple M4 Pro (24 GiB unified RAM) using official `hexgrad/Kokoro-82M` weights. Raw benchmark outputs live in `benchmarks/kokoro-vedic-v1.5.json` and `benchmarks/kokoro-vedic-v1.5.md`.

| Metric | Original Kokoro (`hexgrad/Kokoro-82M` Python / PyTorch) | Stock `llama.cpp` Kokoro (`F32` / `Q8_0`) | `Vedic-Kokoro` (`tts-edge` on `vedic-llama.cpp`) |
|---|---|---|---|
| **Runtime Environment Size** | `~2,500 MB` (`Python` + `PyTorch` + `misaki` + `espeak-ng`) | `~25 MB` C++ (`espeak-ng` still needed outside English) | **`~20 MB` pure C++ (`0` Python, `0` `espeak-ng`)** |
| **Backbone File Size** | `312 MiB` (`kokoro-v1_0.pth` FP32 + `.pt` voices) | `58.91 MiB` (`F32`) / `42.83 MiB` (`Q8_0`) + `198.80 MiB` `mmproj` | **`39.77 MiB` (`tts-edge` GGUF) + `198.80 MiB` `mmproj`** |
| **ALBERT Neural Weight Tensors** | `22.18 MiB` (`32.00` bits/weight) | `22.18 MiB` (`F32`) / `6.10 MiB` (`Q8_0`, `8.81` bpw) | **`3.11 MiB` (`4.49` bpw, `7.1x` smaller than FP32)** |
| **Waveform Cosine Similarity vs FP32** | `1.000000` (FP32 reference) | `0.992392` (`Q8_0`, drifts `75 ms` on 6.68s clip) | **`0.996406` (beats `Q8_0`, exact `160,200`-sample match)** |
| **`SineGen` Trig Calls per Second of Audio** | `216,000` (`9` harmonics x `24,000 Hz`) | `216,000` scalar `sinf()` calls | **`24,000` (`9x` fewer, `80.85 dB` harmonic SNR)** |
| **`20-pt` STFT / iSTFT Multiplies per Frame** | `440` (`20 x 11` DFT or padded FFT) | `440` scalar nested loop | **`32` (`13.75x` fewer, `130.96 dB` reconstruction SNR)** |
| **`Snake` Activation Kernel Passes (48 layers)** | `240` unfused PyTorch ops (`5` per layer) | `240` unfused GGML ops + 1-thread `conv_transpose_1d` | **`48` fused `Snake` passes (`1` per layer) + 256-thread `col2im_1d`** |
| **Synthesis Speed (30.5s paragraph)** | `~5x to 8x` warm (`1.5s to 3.0s` cold Python import) | `4.61x` realtime (`6.61s` wall time) | **`9.04x` end-to-end incl. cold load (`3.37s`, `10.76x` warm)** |
| **HTTP Streaming Time-To-First-Audio** | Sentence-buffered (`~350 to 900 ms`, external server required) | `1,376.0 ms` (flushes 1 chunk after full sentence) | **`103.86 ms` min / `110.39 ms` medium (200 ms tiles)** |
| **Live Brain-LLM-to-Speech Duplex First Audio** | External pipeline required (`~600 to 1,500 ms`) | Not supported with text-only Brain LLM | **`145.38 ms` over `/v1/realtime` WebSocket** |

---

## 4. Comparison vs Original Kokoro: Features

| Capability | Original Kokoro (`hexgrad/Kokoro-82M`) | Stock `llama.cpp` Kokoro | `Vedic-Kokoro` |
|---|---|---|---|
| **Runs without Python, PyTorch, or ONNX** | No | Yes | **Yes** |
| **Runs without `espeak-ng` installed** | No (`misaki` calls `espeak-ng` for OOV and non-EN) | English lexicon only; non-EN fails without external IPA | **Yes (embedded EN lexicon + pure-C++ Hindi and Romance G2P)** |
| **True sub-110ms tiled audio streaming** | No (full-clause synthesis) | No (buffers entire prompt) | **Yes (200 ms Overlap-Save tiles + 5 ms cosine crossfade)** |
| **Google Cloud SSML (`<speak>`, `<prosody>`, `<break>`, `<emphasis>`, `<sub>`, `<phoneme>`)** | No | No (single global `speed` float only) | **Yes (steers neural `dur`, `f0`, `en`, and IPA stress)** |
| **Emotional `<google:style>` (`lively`, `calm`, `empathetic`, `firm`, `apologetic`)** | No | No | **Yes (timbre-locked `style_pred` + Nikhilam `F0` shaping)** |
| **Inline acting tags (`[excited]`, `[calm]`, `[firm]`, `[sad]`, `[whisper]`)** | No | No | **Yes (includes aspirated `har_source` true whisper)** |
| **Speaker-matched `[breath]`, `[sigh]`, and `[chuckle]`** | No | No | **Yes (synthesized through active speaker's vocal tract)** |
| **Multi-speaker dialogue in one request (`<\|speaker:0\|>`, `[speaker:name]`, `<voice>`)** | Manual Python script only | No | **Yes (inline speaker switches in CLI and HTTP API)** |
| **Exact `<mark>` JSON timestamps and per-word karaoke spans** | No | No | **Yes (`"return_marks": true` returns ms `timepoints` and `words`)** |
| **Automatic currency, date, time, ordinal, and Markdown normalizer** | Partial in Python | No | **Yes (`$42.50`, `3:30pm`, `2026-12-27`, `1st`, `%`, URLs)** |
| **OpenAI `/v1/audio/speech` voice names (`alloy`, `nova`, `echo`, `onyx`, etc.)** | No | Rejected (requires `af_heart` IDs) | **Yes, plus custom blends (`af_heart:0.65+bf_emma:0.35`)** |
| **Zero-shot voice cloning from reference WAV/MP3 (`--tts-speaker-file`)** | No (locked to 54 fixed `.pt` voices) | Errors out at startup | **Yes (54-voice style-manifold projection + Nikhilam `F0` lock)** |
| **48 kHz Studio Air upsampler and `-16 LUFS` broadcast loudness** | 24 kHz only, unnormalized | 24 kHz only, no `loudness` control | **Yes (`VEDIC_KOKORO_48K=1` + ITU-R BS.1770 LUFS target)** |
| **Full-Duplex `/v1/realtime` WebSocket with any 8B / 14B / 32B Brain LLM** | No | No | **Yes (`vedic-kokoro-server --vedic-duplex`)** |
| **Two-stage `-12 dB` cough soft-ducking + `140 ms` barge-in with KV rollback** | No | No | **Yes (keeps exact spoken words in LLM KV memory)** |

---

## 5. Quickstart: Build Vedic-Kokoro Against vedic-llama.cpp

### Step 1: Clone Both Separate Repositories Side by Side

```bash
git clone -b vedic/main https://github.com/mihirtailoraipm-ux/vedic-llama.cpp.git
git clone https://github.com/mihirtailoraipm-ux/vedic-kokoro.git
```

*(Note: If you clone only `vedic-kokoro`, CMake automatically downloads `vedic-llama.cpp` (`vedic/main`) during configuration. You can also pass `-DVEDIC_LLAMA_DIR=/path/to/vedic-llama.cpp`.)*

### Step 2: Build the C++ Binaries

Pick the command for your hardware:

```bash
cd vedic-kokoro

# macOS Apple Silicon (Metal GPU + ARM64 NEON)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON
cmake --build build --config Release -j

# Linux or Windows with NVIDIA GPU (CUDA)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --config Release -j

# Linux, Windows, or Steam Deck with AMD / Intel GPU (Vulkan)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build --config Release -j

# CPU-only laptop or Raspberry Pi / ARM SBC
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j

# Verify all 3 unit and duplex contract test suites
ctest --test-dir build -C Release --output-on-failure
```

This builds three executables in `build/bin/`:
- `vedic-kokoro-tts`: Command-line speech synthesizer (SSML, inline acting tags, voice cloning, 48 kHz output).
- `vedic-kokoro-server`: Streaming HTTP (`/v1/audio/speech`, `/tts`) and full-duplex WebSocket (`/v1/realtime`) server.
- `vedic-kokoro-quantize`: Standalone `--vedic-preset tts-edge` GGUF quantizer.

---

## 6. How to Run Expressive TTS (CLI and Streaming HTTP)

### Step 1: Download the Vedic-Kokoro GGUF Weights

```bash
hf download Mihirt10/Kokoro-82M-Vedic-GGUF \
  Kokoro-82M-Vedic-TTS-Edge.gguf \
  mmproj-Kokoro-82M-F16.gguf \
  --local-dir ./models
```

### Step 2: Generate Emotional Speech, Dialogue, Multilingual Audio, or Cloned Voices

```bash
# 1. Google Cloud SSML + inline whisper + automatic currency and time normalization
./build/bin/vedic-kokoro-tts \
  -m ./models/Kokoro-82M-Vedic-TTS-Edge.gguf \
  -mm ./models/mmproj-Kokoro-82M-F16.gguf \
  -p '<speak><google:style name="lively">Dr. Rao paid $42.50 at 3:30pm!</google:style><break time="300ms"/>[whisper] Zero Python ran on this machine.</speak>' \
  --tts-voice nova \
  -o demo.wav

# 2. Two-speaker dialogue with speaker-matched breath, chuckle, and sigh
./build/bin/vedic-kokoro-tts \
  -m ./models/Kokoro-82M-Vedic-TTS-Edge.gguf \
  -mm ./models/mmproj-Kokoro-82M-F16.gguf \
  -p '[breath] <|speaker:0|> [excited] Did you hear how fast that started? [chuckle] <|speaker:1|> [calm] [sigh] First audio arrived in one hundred four milliseconds.' \
  -o dialogue.wav

# 3. Zero-shot voice cloning from any 3-10s WAV/MP3 + 48 kHz Studio Air output
VEDIC_KOKORO_48K=1 ./build/bin/vedic-kokoro-tts \
  -m ./models/Kokoro-82M-Vedic-TTS-Edge.gguf \
  -mm ./models/mmproj-Kokoro-82M-F16.gguf \
  --tts-speaker-file my_reference_voice.wav \
  -p 'This voice matches the pitch and vocal timbre of the reference recording.' \
  -o cloned_48k.wav
```

### Step 3: Stream Sub-110ms OpenAI-Compatible Audio Over HTTP

```bash
./build/bin/vedic-kokoro-server \
  -m ./models/Kokoro-82M-Vedic-TTS-Edge.gguf \
  -mm ./models/mmproj-Kokoro-82M-F16.gguf \
  -ngl 99 --port 8080

# Stream raw 24 kHz 16-bit PCM tiles (~104 ms Time-To-First-Audio)
curl -N -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"kokoro","input":"[lively] Audio starts playing before the rest of the sentence finishes.","voice":"nova","response_format":"pcm","stream":true}' \
  --output stream.pcm

# Get exact millisecond SSML <mark> timestamps, word spans, and -16 LUFS mastering
curl -s -X POST http://127.0.0.1:8080/tts \
  -H "Content-Type: application/json" \
  -d '{"input":"<speak><mark name=\"intro\"/>Welcome to Vedic Kokoro.<mark name=\"outro\"/></speak>","voice":"af_heart","loudness":-16.0,"return_marks":true}'
```

---

## 7. How to Use Full-Duplex Realtime Voice With Vedic GGUF LLM Weights

In full-duplex mode, `vedic-kokoro-server` loads **two Vedic models in one C++ process**:
1. **The Brain (`-m`):** Any pre-quantized Vedic GGUF LLM (`8B`, `14B`, or `32B`) running with our rotated `4.25`-bit KV cache (`-ctk kv_nq4_h -ctv kv_nq4_h -fa on`).
2. **The Mouth (`--vedic-tts-model` + `--vedic-tts-mmproj`):** `Kokoro-82M-Vedic-TTS-Edge.gguf` (`39.77 MiB`), which synthesizes 4-to-9-word clauses concurrently while the Brain LLM is still generating tokens.

### Step 1: Pick and Download a Vedic GGUF Brain Weight for Your Computer's RAM

| Your Computer RAM / VRAM | Recommended Vedic Brain GGUF Repo | File to Download | Total Brain + TTS Disk Size |
|---|---|---|---|
| **8 GB Laptop** | `Mihirt10/Llama-3.1-8B-Instruct-Vedic-GGUF` | `Llama-3.1-8B-Instruct-vedic-laptop-8gb.gguf` | `~3.2 GiB` |
| **16 GB Laptop (up to 64k context)** | `Mihirt10/Qwen2.5-14B-Instruct-Vedic-GGUF` | `Qwen2.5-14B-Instruct-vedic-laptop-8gb.gguf` | `~5.3 GiB` |
| **24 GB Workstation / Mac (32B dense)** | `Mihirt10/Qwen2.5-32B-Instruct-Vedic-GGUF` | `Qwen2.5-32B-Instruct-vedic-laptop-8gb.gguf` or `laptop-16gb.gguf` | `~11.0 to 12.1 GiB` |

Download both the Vedic Brain LLM and Vedic-Kokoro TTS weights:

```bash
# 1. Download Vedic-Kokoro TTS weights (39.77 MiB + 198.80 MiB mmproj)
hf download Mihirt10/Kokoro-82M-Vedic-GGUF \
  Kokoro-82M-Vedic-TTS-Edge.gguf \
  mmproj-Kokoro-82M-F16.gguf \
  --local-dir ./models

# 2A. For an 8 GB laptop: download Llama-3.1-8B Vedic GGUF
hf download Mihirt10/Llama-3.1-8B-Instruct-Vedic-GGUF \
  Llama-3.1-8B-Instruct-vedic-laptop-8gb.gguf \
  --local-dir ./models

# 2B. Or for a 16 GB laptop: download Qwen2.5-14B Vedic GGUF
hf download Mihirt10/Qwen2.5-14B-Instruct-Vedic-GGUF \
  Qwen2.5-14B-Instruct-vedic-laptop-8gb.gguf \
  --local-dir ./models

# 2C. Or for a 24 GB machine: download Qwen2.5-32B Vedic GGUF
hf download Mihirt10/Qwen2.5-32B-Instruct-Vedic-GGUF \
  Qwen2.5-32B-Instruct-vedic-laptop-16gb.gguf \
  --local-dir ./models
```

### Step 2: Start `vedic-kokoro-server` in Full-Duplex Mode (`--vedic-duplex`)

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

*(Optional: If you also want built-in streaming microphone speech-to-text inside the same server process, add `--vedic-asr-model <asr.gguf> --vedic-asr-mmproj <asr-mmproj.gguf>`.)*

### Step 3: Stream Duplex Voice and Interrupt Mid-Sentence Over WebSocket (`/v1/realtime`)

Connect any WebSocket client to `ws://127.0.0.1:8090/v1/realtime`:
1. Send `session.update` with `"turn_detection": {"type": "vedic_duplex"}`.
2. Stream 20 ms microphone `PCM16` frames (`24,000 Hz`, mono, base64) in `input_audio_buffer.append` events, **even while the assistant is speaking**, or send text prompts with `conversation.item.create` + `response.create`.
3. Play incoming `response.audio.delta` base64 `PCM16` chunks immediately (`145.38 ms` measured latency to first audio).
4. Watch what happens automatically when you make sound while the assistant talks:
   - **Short cough or tap (`40 to 120 ms`):** The server emits `vedic_duplex.gain` (`-12 dB`), lowers assistant volume politely, and restores `0 dB` when the noise stops.
   - **Real interruption (`>= 140 ms` human speech):** The server fades out in `5 ms`, emits `input_audio_buffer.speech_started` with `"vedic_barge_in": true` and `"spoken_bytes_retained"`, truncates unspoken tokens from the Brain LLM KV cache, and answers your new question right away.

Minimal Python WebSocket test client (`pip install websockets`):

```python
import asyncio, base64, json, websockets

async def main():
    uri = "ws://127.0.0.1:8090/v1/realtime"
    async with websockets.connect(uri, max_size=32 * 1024 * 1024) as ws:
        print("Connected:", json.loads(await ws.recv())["type"])

        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "voice": "nova",
                "turn_detection": {"type": "vedic_duplex", "barge_in_ms": 140}
            }
        }))
        await ws.recv()

        await ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Explain how solar panels work in five sentences."}]
            }
        }))
        await ws.send(json.dumps({"type": "response.create"}))

        pcm_out = bytearray()
        while True:
            event = json.loads(await ws.recv())
            if event["type"] in ("response.output_audio.delta", "response.audio.delta"):
                pcm_out.extend(base64.b64decode(event["delta"]))
            elif event["type"] == "response.done":
                break

        print(f"Received {len(pcm_out)} bytes ({len(pcm_out) / 48000:.2f}s of 24 kHz PCM16 speech)")

asyncio.run(main())
```

---

## 8. Real-World Use-Case Scenarios

1. **Private Offline Clinic and Hospital Intake Desk:**
   Patient symptoms and medical history stay 100% inside the building with zero cloud API uploads. The assistant speaks in `[empathetic]` or `[calm]` prosody, reads dosages and appointment times accurately via `<say-as>`, and does not cut off its instructions when a sick patient coughs (`-12 dB` soft-duck recovers automatically).
2. **Hands-Free Local Coding and Debugging Partner:**
   Run `Qwen2.5-14B` (`64k` context on a 16 GB laptop) or `Qwen2.5-32B` (`16k` context on a 24 GB machine) with `-ctk kv_nq4_h` and `Vedic-Kokoro`. Talk through stack traces aloud while typing. When you spot the bug mid-explanation and interrupt (`"Hold on, check line 42 instead"`), syllable-exact KV rollback erases the unspoken paragraph so the LLM never gets confused about what it already told you.
3. **Bilingual Hindi and English Banking, Railway, or Retail Kiosk:**
   Deploy one self-contained C++ binary (`~20 MB`) on low-cost kiosk PCs with no Python environment and no `espeak-ng` package. Switch cleanly between English and Hindi Devanagari, and read currency (`$42.50`), dates, and ticket numbers with zero autoregressive word skipping.
4. **Air-Gapped Factory Floor, Aviation, and Field-Service Voice Manual:**
   A technician with gloves on asks for torque specs over a headset with zero internet access. Brief wrench clanks under `120 ms` only duck the audio briefly instead of triggering false interruptions, while a spoken `"Stop, repeat step three"` cuts in within `140 ms`.
5. **Local Game NPC Dialogue and `-16 LUFS` Audiobook Production:**
   Because `Kokoro-82M-Vedic-TTS-Edge.gguf` takes only `39.77 MiB`, game engines keep almost all GPU VRAM for rendering. Use `[whisper]`, `[breath]`, `[sigh]`, `[chuckle]`, `<|speaker:0..7|>`, `--tts-speaker-file` voice cloning, `<mark>` word timestamps for character lip-sync, `48 kHz` Studio Air, and `-16 LUFS` mastering.
6. **Interactive Language Tutor With Live Pronunciation and Interruption:**
   Practice English, Spanish, French, Italian, Portuguese, or Hindi conversation locally. `Vedic-Kokoro` gives exact IPA pronunciation via `<phoneme>`, mirrors learner pace and vocal energy, emits quiet `-6 dB` `"Mm-hmm"` listening cues during mid-sentence pauses, and lets the student interrupt naturally at any syllable.

---

## 9. Repository Layout

- `CMakeLists.txt`: Top-level build file with hard `vedic-llama.cpp` (`VQ3_H` / `ggml-vedic.h`) dependency check.
- `include/vedic-audio.h` and `src/vedic-audio.c`: Zero-dependency C11 Vedic DSP kernels (`SineGen` Baudhayana recurrence, `4 x 5` Good-Thomas STFT/iSTFT, SIMD `Snake`, 48 kHz Studio Air, `-16 LUFS` normalizer, and sub-20ms Duplex Spinal Reflex).
- `tools/mtmd/`: Vedic-Kokoro neural pipeline, Google Cloud SSML + inline emotion parser, pure-C++ normalizer, multilingual G2P, 54-voice style-manifold voice cloner, and 200 ms Overlap-Save streamer.
- `tools/tts/`: `vedic-kokoro-tts` CLI tool.
- `tools/quantize/`: `vedic-kokoro-quantize` (`--vedic-preset tts-edge`).
- `tools/server/`: `vedic-kokoro-server` (`/v1/audio/speech`, `/tts`, and full-duplex `/v1/realtime`).
- `tests/`: `test-vedic-audio`, `test-vedic-tts-ssml`, and `test-vedic-duplex`.
- `benchmarks/`: `kokoro-vedic-bench.py`, `kokoro-vedic-v1.5.md`, and `kokoro-vedic-v1.5.json`.
