# Vedic-Kokoro (Phase 1.5) and Vedic-Duplex (Phase 1.6) Real-Weight Benchmark Report

- **Hardware:** Apple M4 Pro (24.0 GiB unified RAM, Metal GPU + ARM64 NEON CPU)
- **Source Weights:** `hexgrad/Kokoro-82M` / `ggml-org/Kokoro-82M-GGUF` (Apache 2.0) + `Qwen2.5-0.5B-Instruct-Q4_K_M` (live `/v1/realtime` Brain LLM verification)
- **Safety Guard:** Executed inside `benchmarks/run-safe-iteration.sh` (`CRONTAB_RESTORED_IDENTICAL=OK`, `0 MiB` swap growth)
- **Raw Telemetry:** [kokoro-vedic-v1.5.json](kokoro-vedic-v1.5.json)
- **Reproducible Harness:** [kokoro-vedic-bench.py](kokoro-vedic-bench.py)

---

## 1. Model Compression and Acoustic Fidelity (`--vedic-preset tts-edge`)

| Backbone Variant | Total GGUF File (incl. `36.66 MiB` Lexicon) | ALBERT Weight Tensors Only | Duration (`-s 42`) | Log-STFT Spectral SNR vs `F32` | Acoustic Envelope Cosine | Cold CLI Speed (`6.68s` clip) |
|---|---|---|---|---|---|---|
| `Kokoro-82M-F32.gguf` | `58.91 MiB` | `22.18 MiB` (`32.00 bpw`) | `6.675s` (`160,200` samples) | `inf` (ref) | `1.000000` (ref) | `4.46x` (`RTF 0.2241`) |
| `Kokoro-82M-Q8_0.gguf` | `42.83 MiB` | `6.10 MiB` (`8.81 bpw`) | `6.600s` (`158,400` samples, `75 ms` drift) | `12.68 dB` | `0.992392` | `6.08x` (`RTF 0.1645`) |
| **`Kokoro-82M-Vedic-TTS-Edge.gguf`** | **`39.77 MiB`** | **`3.11 MiB` (`~4.49 bpw`)** | **`6.675s` (`160,200` samples, exact match)** | **`8.78 dB`** | **`0.996406`** | **`6.12x` (`RTF 0.1634`)** |

---

## 2. Synthesis Throughput and Streaming Time-To-First-Audio (TTFA)

| Workload | Output Audio | Process / Stream Time | Realtime Speedup | RTF / TTFA | Integrity |
|---|---|---|---|---|---|
| Short CLI (`Metal GPU`) | `2.325s` | `0.736s` (incl. load) | `3.16x` | `RTF 0.3167` | `0` NaN/Inf |
| Medium CLI (`Metal GPU`) | `6.675s` | `1.102s` (incl. load) | `6.06x` (`10.76x` warm vocoder) | `RTF 0.1651` | `0` NaN/Inf |
| Long Multi-Paragraph CLI (`Metal GPU`) | `30.475s` | `3.369s` (incl. load) | **`9.04x`** | **`RTF 0.1106`** | `0` NaN/Inf |
| Medium CLI (`CPU-only -ngl 0` + Metal mmproj) | `6.650s` | `1.106s` (incl. load) | `6.01x` | `RTF 0.1663` | `0` NaN/Inf |
| HTTP `/v1/audio/speech` Stream (Short, blend) | `3.325s` | `627.71 ms` (`34` chunks) | `5.30x` | **`TTFA = 103.86 ms`** | Click-free |
| HTTP `/v1/audio/speech` Stream (Medium, `nova`) | `7.600s` | `1380.75 ms` (`76` chunks) | `5.50x` | **`TTFA = 110.39 ms`** | Click-free |
| HTTP `/v1/audio/speech` Stream (Long `32.2s`, `alloy`) | `32.200s` | `5987.76 ms` (`322` chunks) | `5.38x` | **`TTFA = 256.81 ms`** | Click-free |

---

## 3. Quantitative SSML, Inline Acting Emotions, Multilingual G2P, Mastering, and Voice Matching

| Feature / Style | Duration | RMS Loudness | Peak | ZCR (Hz) | Verified Behavior |
|---|---|---|---|---|---|
| `neutral` baseline | `4.150s` | `-27.71 dBFS` | `0.4815` | `1388.92` | Baseline reference cadence |
| `<google:style name="lively">` | `3.725s` | `-27.33 dBFS` | `0.4740` | `1344.97` | **10.2% faster** energetic cadence, `+0.38 dB` |
| `<google:style name="calm">` | `4.800s` | `-28.09 dBFS` | `0.6314` | `1435.83` | **15.7% slower** relaxed cadence, `-0.38 dB` |
| `<google:style name="empathetic">` | `4.675s` | `-28.02 dBFS` | `0.4392` | `1435.94` | Warm widened pitch range, gentle dynamics |
| `<google:style name="firm">` | `4.000s` | `-27.77 dBFS` | `0.5710` | `1346.00` | Crisp falling phrase tilt (`-2.5 st`) |
| `[whisper]` | `4.725s` | `-29.16 dBFS` | `0.3627` | `1448.04` | Suppressed harmonic voicing + aspirated noise |
| `[breath]` + `[chuckle]` + `[sigh]` + `<\|speaker:0..1\|>` | `10.667s` | `-28.81 dBFS` | `0.6078` | `1233.90` | 2-speaker dialogue + vocal-tract non-verbals (`7.37x` RT) |
| SSML `<mark>` + `"loudness": -16.0` + `$42.50` / `3:30pm` | `9.738s` | **`-16.78 dBFS`** | `0.9550` | `1873.18` | 3 exact JSON `<mark>` timepoints (`0`, `5550`, `9750 ms`) + 12 word spans |
| Hindi Devanagari (`hf_alpha`, `--tts-lang hi`) | `4.500s` | `-19.73 dBFS` | `0.6168` | `843.11` | Pure-C++ Panini/Shiksha G2P (`0` Python/`espeak-ng`) |
| Spanish (`ef_dora`, `--tts-lang es`) | `3.625s` | `-26.56 dBFS` | `1.0000` | `1557.24` | Pure-C++ Spanish G2P (`0` Python/`espeak-ng`) |
| `VEDIC_KOKORO_48K=1` Studio Air | `6.675s` | `-26.61 dBFS` | `0.6332` | `1642.40` | `48,000 Hz` (`320,400` samples) half-band polyphase + air |
| `--tts-speaker-file` Reference-Clip Voice Match | `6.125s` | `-27.95 dBFS` | `0.6317` | `1698.45` | Matched `am_puck:0.40+am_liam:0.31+am_fenrir:0.29 (F0_lock=133.1Hz)` |

---

## 4. Live Full-Duplex `/v1/realtime` WebSocket Verification (`--vedic-duplex`)

| Full-Duplex Test Stage | Measured Telemetry | Pass/Fail |
|---|---|---|
| Session Negotiation (`session.created`) | `turn_detection.type = "vedic_duplex"`, `soft_duck_db = -12.0`, `barge_in_ms = 140` | **PASS** |
| End-to-End Brain LLM -> Sidecar Kokoro First Audio Delta | **`145.38 ms`** (`13` PCM deltas streamed before interruption) | **PASS** |
| `60 ms` Transient Cough Injection Mid-Speech | `cough_soft_duck_triggered = true` (`-12 dB`), `cough_gain_restored = true` (`0 dB`), zero false cut | **PASS** |
| `240 ms` Sustained User Speech Barge-In @ `638.54 ms` | `vedic_barge_in = true`, `heard_ms = 638.54`, **`spoken_bytes_retained = 5`** (`"Solar"`) | **PASS** |
| Post-Rollback KV Cache Coherence (`"what is two plus two?"`) | Replied `"4"` + streamed `3` spoken PCM tiles on the same WebSocket session | **PASS** |
