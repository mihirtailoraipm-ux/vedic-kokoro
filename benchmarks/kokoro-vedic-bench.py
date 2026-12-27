#!/usr/bin/env python3
"""
benchmarks/kokoro-vedic-bench.py

End-to-end real-weight verification and benchmark suite for Vedic-Kokoro (Phase 1.5)
and Vedic-Duplex /v1/realtime (Phase 1.6) using zero external pip packages.
"""

import argparse
import base64
import hashlib
import http.client
import json
import math
import os
import random
import socket
import struct
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path


def read_wav_f32(path: Path):
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw == 2:
        vals = struct.unpack(f"<{n * ch}h", raw)
        pcm = [v / 32768.0 for v in vals[::ch]]
    elif sw == 4:
        vals = struct.unpack(f"<{n * ch}f", raw)
        pcm = list(vals[::ch])
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")
    return sr, pcm


def audio_metrics(sr: int, pcm: list):
    if not pcm:
        return {"duration_s": 0.0, "rms_dbfs": -120.0, "peak": 0.0, "zcr_hz": 0.0, "nan_inf": 0}
    n = len(pcm)
    nan_inf = sum(1 for x in pcm if math.isnan(x) or math.isinf(x))
    sq = sum(x * x for x in pcm if not (math.isnan(x) or math.isinf(x)))
    rms = math.sqrt(sq / max(1, n))
    rms_db = 20.0 * math.log10(max(rms, 1e-9))
    peak = max(abs(x) for x in pcm if not (math.isnan(x) or math.isinf(x)))
    zc = 0
    for i in range(1, n):
        if (pcm[i - 1] >= 0.0 and pcm[i] < 0.0) or (pcm[i - 1] < 0.0 and pcm[i] >= 0.0):
            zc += 1
    dur = n / float(sr)
    zcr_hz = (zc / (2.0 * dur)) if dur > 0 else 0.0
    return {
        "sample_rate": sr,
        "n_samples": n,
        "duration_s": round(dur, 4),
        "rms_dbfs": round(rms_db, 2),
        "peak": round(peak, 4),
        "zcr_hz": round(zcr_hz, 2),
        "nan_inf": nan_inf,
    }


def log_stft_spectral_snr_db(ref: list, tst: list, n_fft: int = 256, hop: int = 128) -> float:
    """Standard Hann-windowed log-power STFT spectral magnitude SNR (dB)."""
    n = min(len(ref), len(tst))
    if n <= n_fft:
        return 0.0
    win = [0.5 - 0.5 * math.cos(2.0 * math.pi * k / n_fft) for k in range(n_fft)]
    tw_cos = [[math.cos(2.0 * math.pi * b * k / n_fft) for k in range(n_fft)] for b in range(n_fft // 2 + 1)]
    tw_sin = [[math.sin(2.0 * math.pi * b * k / n_fft) for k in range(n_fft)] for b in range(n_fft // 2 + 1)]
    sig_pow = 0.0
    err_pow = 0.0
    for off in range(0, n - n_fft, hop * 4):
        xr = [ref[off + k] * win[k] for k in range(n_fft)]
        xt = [tst[off + k] * win[k] for k in range(n_fft)]
        for b in range(1, n_fft // 2 + 1):
            c_row, s_row = tw_cos[b], tw_sin[b]
            rr = sum(xr[k] * c_row[k] for k in range(n_fft))
            ri = sum(xr[k] * s_row[k] for k in range(n_fft))
            tr = sum(xt[k] * c_row[k] for k in range(n_fft))
            ti = sum(xt[k] * s_row[k] for k in range(n_fft))
            lr = math.log10(rr * rr + ri * ri + 1e-7)
            lt = math.log10(tr * tr + ti * ti + 1e-7)
            sig_pow += lr * lr
            err_pow += (lr - lt) ** 2
    return round(10.0 * math.log10(sig_pow / max(err_pow, 1e-12)), 2)


def acoustic_envelope_cosine(ref: list, tst: list, hop: int = 600, max_lag: int = 2) -> float:
    """3-feature frame-aligned acoustic envelope cosine (log energy, log delta-energy, ZCR)."""
    def feats(pcm):
        out = []
        for i in range(0, len(pcm) - hop, hop):
            seg = pcm[i : i + hop]
            e = math.sqrt(sum(x * x for x in seg) / hop + 1e-12)
            de = math.sqrt(sum((seg[k] - seg[k - 1]) ** 2 for k in range(1, hop)) / hop + 1e-12)
            zc = sum(1 for k in range(1, hop) if (seg[k] >= 0.0) != (seg[k - 1] >= 0.0)) / hop
            out.append((math.log10(e), math.log10(de), zc))
        return out

    fr = feats(ref)
    ft = feats(tst)
    if not fr or not ft:
        return 0.0
    sims = []
    for i, a in enumerate(fr):
        best = -1.0
        for j in range(max(0, i - max_lag), min(len(ft), i + max_lag + 1)):
            b = ft[j]
            den = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
            c = sum(x * y for x, y in zip(a, b)) / max(den, 1e-12)
            if c > best:
                best = c
        sims.append(best)
    return round(sum(sims) / len(sims), 6)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_health(port: int, timeout_s: float = 45.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.2)
    return False


# Minimal pure-Python RFC 6455 WebSocket client for /v1/realtime verification
class SimpleWSClient:
    def __init__(self, host: str, port: int, path: str, timeout: float = 15.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake closed prematurely")
            buf += chunk
        header, self.rem = buf.split(b"\r\n\r\n", 1)
        if b"101" not in header.splitlines()[0]:
            raise RuntimeError(f"WebSocket handshake failed: {header.decode('latin1', 'replace')}")

    def _recv_exact(self, n: int) -> bytes:
        while len(self.rem) < n:
            chunk = self.sock.recv(max(4096, n - len(self.rem)))
            if not chunk:
                raise EOFError("WebSocket closed")
            self.rem += chunk
        out, self.rem = self.rem[:n], self.rem[n:]
        return out

    def send_json(self, obj: dict):
        payload = json.dumps(obj).encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])  # FIN + text frame
        ln = len(payload)
        if ln < 126:
            header.append(0x80 | ln)
        elif ln < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", ln))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", ln))
        header.extend(mask)
        masked = bytes(payload[i] ^ mask[i & 3] for i in range(ln))
        self.sock.sendall(bytes(header) + masked)

    def recv_json(self, timeout: float = 15.0):
        self.sock.settimeout(timeout)
        while True:
            b0, b1 = self._recv_exact(2)
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            ln = b1 & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", self._recv_exact(2))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            data = self._recv_exact(ln)
            if masked:
                data = bytes(data[i] ^ mask[i & 3] for i in range(ln))
            if opcode == 0x8:  # close
                return None
            if opcode == 0x9:  # ping -> pong
                pong = bytearray([0x8A, 0x80 | len(data)]) + os.urandom(4)
                self.sock.sendall(bytes(pong))
                continue
            if opcode == 0x1:
                return json.loads(data.decode("utf-8"))

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def make_harmonic_pcm16_b64(sr: int, duration_ms: int, f0_hz: float = 185.0, amp: float = 0.28) -> str:
    n = (sr * duration_ms) // 1000
    samples = []
    two_pi = 2.0 * math.pi
    for i in range(n):
        t = i / float(sr)
        val = amp * (
            0.65 * math.sin(two_pi * f0_hz * t)
            + 0.25 * math.sin(2.0 * two_pi * f0_hz * t)
            + 0.10 * math.sin(3.0 * two_pi * f0_hz * t)
        )
        s16 = max(-32767, min(32767, int(round(val * 32767.0))))
        samples.append(s16)
    raw = struct.pack(f"<{len(samples)}h", *samples)
    return base64.b64encode(raw).decode("ascii")


def make_silence_pcm16_b64(sr: int, duration_ms: int) -> str:
    n = (sr * duration_ms) // 1000
    return base64.b64encode(b"\x00\x00" * n).decode("ascii")


def run_tts_cli(tts_bin: Path, model: Path, mmproj: Path, prompt: str, out_wav: Path,
                voice: str = "af_heart", lang: str = "", spk_file: Path = None,
                ngl: int = 99, seed: int = 42, verbose: bool = False, env_extra: dict = None):
    cmd = [
        str(tts_bin),
        "-s", str(seed),
        "-m", str(model),
        "-mm", str(mmproj),
        "-p", prompt,
        "-ngl", str(ngl),
        "-o", str(out_wav),
    ]
    if verbose:
        cmd.append("-v")
    if spk_file is not None:
        cmd += ["--tts-speaker-file", str(spk_file)]
    elif voice:
        cmd += ["--tts-voice", voice]
    if lang:
        cmd += ["--tts-lang", lang]
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    t0 = time.monotonic()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env=env)
    wall_s = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"llama-tts failed ({proc.returncode}):\n{proc.stdout}")
    sr, pcm = read_wav_f32(out_wav)
    m = audio_metrics(sr, pcm)
    m["wall_s"] = round(wall_s, 4)
    m["x_realtime"] = round(m["duration_s"] / max(wall_s, 1e-6), 2)
    m["rtf"] = round(wall_s / max(m["duration_s"], 1e-6), 4)
    return m, pcm, proc.stdout


def stream_ttfa_benchmark(port: int, text: str, voice: str = "nova"):
    body = json.dumps({
        "model": "kokoro",
        "input": text,
        "voice": voice,
        "response_format": "pcm",
        "stream": True,
    }).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    t0 = time.monotonic()
    conn.request("POST", "/v1/audio/speech", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", "replace")
        conn.close()
        raise RuntimeError(f"/v1/audio/speech returned {resp.status}: {err}")

    chunk_times_ms = []
    chunk_bytes = []
    total_raw = bytearray()
    while True:
        chunk = resp.read(4800)  # ~100 ms of 24 kHz 16-bit PCM
        if not chunk:
            break
        dt_ms = (time.monotonic() - t0) * 1000.0
        chunk_times_ms.append(round(dt_ms, 2))
        chunk_bytes.append(len(chunk))
        total_raw.extend(chunk)
    total_ms = (time.monotonic() - t0) * 1000.0
    conn.close()

    n_s16 = len(total_raw) // 2
    s16 = struct.unpack(f"<{n_s16}h", total_raw[: n_s16 * 2])
    pcm = [v / 32768.0 for v in s16]
    max_step = max((abs(pcm[i] - pcm[i - 1]) for i in range(1, len(pcm))), default=0.0)
    audio_dur_s = n_s16 / 24000.0
    return {
        "ttfa_ms": chunk_times_ms[0] if chunk_times_ms else -1.0,
        "total_stream_ms": round(total_ms, 2),
        "audio_duration_s": round(audio_dur_s, 3),
        "stream_x_realtime": round((audio_dur_s * 1000.0) / max(total_ms, 1e-3), 2),
        "n_chunks": len(chunk_times_ms),
        "max_sample_step": round(max_step, 4),
        "rms_dbfs": audio_metrics(24000, pcm)["rms_dbfs"],
    }


def resolve_bin(bin_dir: Path, primary: str, fallback: str) -> Path:
    for cand in (primary, f"{primary}.exe", f"Release/{primary}.exe", fallback, f"{fallback}.exe"):
        p = bin_dir / cand
        if p.exists():
            return p
    return bin_dir / primary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="build")
    ap.add_argument("--staging-dir", default="/tmp/vedic_kokoro_staging")
    ap.add_argument("--brain-model", default="")
    ap.add_argument("--brain-kv-type", default="")
    ap.add_argument("--out-json", default="benchmarks/kokoro-vedic-v1.5.json")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    bin_dir = repo_root / args.build_dir / "bin"
    quant_bin = resolve_bin(bin_dir, "vedic-kokoro-quantize", "llama-quantize")
    tts_bin = resolve_bin(bin_dir, "vedic-kokoro-tts", "llama-tts")
    srv_bin = resolve_bin(bin_dir, "vedic-kokoro-server", "llama-server")

    staging = Path(args.staging_dir)
    orig_dir = staging / "orig"
    quant_dir = staging / "quant"
    wav_dir = staging / "samples"
    quant_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    f32_backbone = orig_dir / "Kokoro-82M-F32.gguf"
    f16_mmproj = orig_dir / "mmproj-Kokoro-82M-F16.gguf"
    if not f32_backbone.exists() or not f16_mmproj.exists():
        raise FileNotFoundError(f"Missing Kokoro GGUF files in {orig_dir}")

    results = {"models": {}, "fidelity": {}, "throughput": {}, "streaming": {}, "emotions": {}, "features": {}, "duplex": {}}

    # 1. Quantize backbone with --vedic-preset tts-edge (and Q8_0 reference)
    vedic_backbone = quant_dir / "Kokoro-82M-Vedic-TTS-Edge.gguf"
    q8_backbone = quant_dir / "Kokoro-82M-Q8_0.gguf"

    print("[1/6] Quantizing Kokoro-82M backbone with --vedic-preset tts-edge ...", flush=True)
    subprocess.run(
        [str(quant_bin), "--vedic-preset", "tts-edge", str(f32_backbone), str(vedic_backbone), "Q4_K_M"],
        check=True,
    )
    subprocess.run(
        [str(quant_bin), str(f32_backbone), str(q8_backbone), "Q8_0"],
        check=True,
    )

    f32_mb = f32_backbone.stat().st_size / (1024 * 1024)
    q8_mb = q8_backbone.stat().st_size / (1024 * 1024)
    vedic_mb = vedic_backbone.stat().st_size / (1024 * 1024)
    mmproj_mb = f16_mmproj.stat().st_size / (1024 * 1024)

    results["models"] = {
        "backbone_f32_mib": round(f32_mb, 2),
        "backbone_q8_0_mib": round(q8_mb, 2),
        "backbone_vedic_tts_edge_mib": round(vedic_mb, 2),
        "backbone_compression_vs_f32": round(f32_mb / max(vedic_mb, 1e-6), 2),
        "mmproj_f16_mib": round(mmproj_mb, 2),
        "total_f32_bundle_mib": round(f32_mb + mmproj_mb, 2),
        "total_vedic_bundle_mib": round(vedic_mb + mmproj_mb, 2),
    }
    print("   Model sizes:", json.dumps(results["models"]), flush=True)

    # 2. Fidelity & Throughput (F32 vs Q8_0 vs Vedic-TTS-Edge on Metal GPU & CPU)
    ref_text = "Vedic mathematics accelerates neural speech synthesis with crystal clear harmonic fidelity."
    print("[2/6] Measuring F32 vs Q8_0 vs Vedic-TTS-Edge fidelity & throughput ...", flush=True)
    m_f32, pcm_f32, _ = run_tts_cli(tts_bin, f32_backbone, f16_mmproj, ref_text, wav_dir / "ref_f32.wav", voice="af_heart")
    m_q8, pcm_q8, _ = run_tts_cli(tts_bin, q8_backbone, f16_mmproj, ref_text, wav_dir / "ref_q8.wav", voice="af_heart")
    m_ved, pcm_ved, _ = run_tts_cli(tts_bin, vedic_backbone, f16_mmproj, ref_text, wav_dir / "ref_vedic.wav", voice="af_heart")
    results["fidelity"] = {
        "f32": m_f32,
        "q8_0": m_q8,
        "vedic_tts_edge": m_ved,
        "vedic_log_stft_snr_db_vs_f32": log_stft_spectral_snr_db(pcm_f32, pcm_ved),
        "q8_0_log_stft_snr_db_vs_f32": log_stft_spectral_snr_db(pcm_f32, pcm_q8),
        "q8_0_acoustic_envelope_cosine_vs_f32": acoustic_envelope_cosine(pcm_f32, pcm_q8),
        "vedic_acoustic_envelope_cosine_vs_f32": acoustic_envelope_cosine(pcm_f32, pcm_ved),
    }

    long_passage = (
        "Welcome to Vedic Kokoro inside llama dot C plus plus. "
        "By combining Baudhayana harmonic recurrence, Good Thomas Chinese Remainder Theorem Fourier transforms, "
        "and Dvandvayoga fused Snake activations, a compact eighty two million parameter speech model runs "
        "completely locally in pure C and C plus plus with zero Python runtime. "
        "Even long multi paragraph audiobooks stream smoothly in two hundred millisecond tiles without clicks or drift."
    )
    m_short_gpu, _, _ = run_tts_cli(tts_bin, vedic_backbone, f16_mmproj, "Hello from Vedic Kokoro.", wav_dir / "short_gpu.wav", ngl=99)
    m_med_gpu, _, _ = run_tts_cli(tts_bin, vedic_backbone, f16_mmproj, ref_text, wav_dir / "med_gpu.wav", ngl=99)
    m_long_gpu, _, _ = run_tts_cli(tts_bin, vedic_backbone, f16_mmproj, long_passage, wav_dir / "long_gpu.wav", ngl=99)
    m_med_cpu, _, _ = run_tts_cli(tts_bin, vedic_backbone, f16_mmproj, ref_text, wav_dir / "med_cpu.wav", ngl=0)
    results["throughput"] = {
        "short_metal_gpu": m_short_gpu,
        "medium_metal_gpu": m_med_gpu,
        "long_metal_gpu": m_long_gpu,
        "medium_cpu_only": m_med_cpu,
    }
    print("   Throughput:", json.dumps(results["throughput"]), flush=True)

    # 3. Server Streaming TTFA, /tts <mark> Timepoints, LUFS Mastering & 48 kHz Studio Air
    print("[3/6] Benchmarking streaming TTFA (<35 ms target) & HTTP /tts timepoints ...", flush=True)
    tts_port = find_free_port()
    srv_proc = subprocess.Popen(
        [
            str(srv_bin),
            "-m", str(vedic_backbone),
            "-mm", str(f16_mmproj),
            "--port", str(tts_port),
            "-ngl", "99",
            "-c", "1024",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        if not wait_for_health(tts_port, 45.0):
            raise RuntimeError("TTS llama-server did not become healthy in time")
        # Warmup one short request so Metal pipelines are compiled
        _ = stream_ttfa_benchmark(tts_port, "Warmup request.", voice="nova")

        ttfa_runs = [
            stream_ttfa_benchmark(tts_port, ref_text, voice="nova"),
            stream_ttfa_benchmark(tts_port, long_passage, voice="alloy"),
            stream_ttfa_benchmark(tts_port, "[lively] Streaming audio starts before you finish blinking!", voice="af_heart:0.7+bf_emma:0.3"),
        ]
        results["streaming"] = {
            "runs": ttfa_runs,
            "min_ttfa_ms": min(r["ttfa_ms"] for r in ttfa_runs),
            "avg_ttfa_ms": round(sum(r["ttfa_ms"] for r in ttfa_runs) / len(ttfa_runs), 2),
        }
        print("   Streaming TTFA:", json.dumps(results["streaming"]), flush=True)

        # Test /tts with Google Cloud SSML + <mark> JSON timepoints + -16 LUFS loudness normalization!
        ssml_marks_req = json.dumps({
            "input": (
                '<speak><mark name="intro"/>'
                '<google:style name="lively">Dr. Patel paid $42.50 at 3:30pm!</google:style>'
                '<break time="300ms"/><mark name="whisper_part"/>'
                '[whisper] And the secret code is 2026. <mark name="done"/></speak>'
            ),
            "voice": "nova",
            "return_marks": True,
            "loudness": -16.0,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{tts_port}/tts",
            data=ssml_marks_req,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            marks_resp = json.loads(r.read().decode("utf-8"))
        b64_payload = marks_resp.get("audioContent") or marks_resp.get("audio", "")
        wav_bytes = base64.b64decode(b64_payload)
        marks_wav_path = wav_dir / "ssml_marks_lufs.wav"
        marks_wav_path.write_bytes(wav_bytes)
        sr_mk, pcm_mk = read_wav_f32(marks_wav_path)
        results["features"]["ssml_marks_and_lufs"] = {
            "timepoints": marks_resp.get("timepoints", []),
            "word_count": len(marks_resp.get("words", [])),
            "audio": audio_metrics(sr_mk, pcm_mk),
        }
    finally:
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=5)
        except Exception:
            srv_proc.kill()

    # 4. Quantitative Emotion & Non-Verbal Acting Tag Verification
    print("[4/6] Verifying SSML & inline emotions (neutral, lively, calm, empathetic, firm, whisper, breath/sigh/chuckle) ...", flush=True)
    emo_sentence = "We actually solved the local voice latency barrier today!"
    styles = {
        "neutral": emo_sentence,
        "lively": f'<speak><google:style name="lively">{emo_sentence}</google:style></speak>',
        "calm": f'<speak><google:style name="calm">{emo_sentence}</google:style></speak>',
        "empathetic": f'<speak><google:style name="empathetic">{emo_sentence}</google:style></speak>',
        "firm": f'<speak><google:style name="firm">{emo_sentence}</google:style></speak>',
        "whisper": f"[whisper] {emo_sentence}",
        "nonverbals_dialogue": (
            "[breath] <|speaker:0|> [excited] Wait, did you hear that? [chuckle] "
            "<|speaker:1|> [calm] [sigh] Yes, every breath and chuckle comes from the vocal tract itself."
        ),
    }
    for sname, sprompt in styles.items():
        m_st, _, _ = run_tts_cli(tts_bin, vedic_backbone, f16_mmproj, sprompt, wav_dir / f"emo_{sname}.wav", voice="af_heart")
        results["emotions"][sname] = m_st

    # 5. Multilingual G2P (Hindi Devanagari + Spanish), 48 kHz Studio Air, and Zero-Shot 54-Voice Manifold Cloning
    print("[5/6] Verifying Hindi/Spanish zero-Python G2P, 48 kHz Studio Air, and --tts-speaker-file voice cloning ...", flush=True)
    m_hi, _, _ = run_tts_cli(
        tts_bin, vedic_backbone, f16_mmproj,
        "नमस्ते भारत, वैदिक गणित बहुत तेज़ और सुंदर है।",
        wav_dir / "lang_hindi.wav", voice="hf_alpha", lang="hi"
    )
    m_es, _, _ = run_tts_cli(
        tts_bin, vedic_backbone, f16_mmproj,
        "Hola amigos, la síntesis de voz védica funciona al instante.",
        wav_dir / "lang_spanish.wav", voice="ef_dora", lang="es"
    )
    m_48k, _, _ = run_tts_cli(
        tts_bin, vedic_backbone, f16_mmproj,
        ref_text, wav_dir / "studio_48k.wav", voice="af_heart",
        env_extra={"VEDIC_KOKORO_48K": "1"}
    )
    # Generate a British male reference clip (bm_george), then clone it purely from raw audio via --tts-speaker-file!
    ref_spk_wav = wav_dir / "ref_bm_george.wav"
    run_tts_cli(
        tts_bin, vedic_backbone, f16_mmproj,
        "Good evening from London, this reference clip tests acoustic manifold voice cloning.",
        ref_spk_wav, voice="bm_george"
    )
    m_clone, _, clone_log = run_tts_cli(
        tts_bin, vedic_backbone, f16_mmproj,
        "And now I am speaking a brand new sentence cloned directly from that reference wav file!",
        wav_dir / "cloned_from_wav.wav", voice="", spk_file=ref_spk_wav, verbose=True
    )
    clone_line = ""
    for ln in clone_log.splitlines():
        if "Vedic voice manifold clone" in ln:
            clone_line = ln.strip()
            break
    results["features"]["hindi_devanagari"] = m_hi
    results["features"]["spanish_phonetic"] = m_es
    results["features"]["studio_48khz"] = m_48k
    results["features"]["zero_shot_voice_clone"] = {"metrics": m_clone, "manifold_match": clone_line}

    # 6. Live Vedic-Duplex /v1/realtime WebSocket Test (Brain LLM + Sidecar Vedic-Kokoro + Cough Soft-Duck + Barge-In KV Rollback!)
    if args.brain_model and Path(args.brain_model).exists():
        print("[6/6] Running live full-duplex /v1/realtime WebSocket cough soft-duck + barge-in KV rollback test ...", flush=True)
        rt_port = find_free_port()
        rt_cmd = [
            str(srv_bin),
            "-m", str(args.brain_model),
            "--vedic-duplex",
            "--vedic-tts-model", str(vedic_backbone),
            "--vedic-tts-mmproj", str(f16_mmproj),
            "--tts-voice", "nova",
            "--port", str(rt_port),
            "-ngl", "99",
            "-c", "4096",
            "-np", "1",
        ]
        if args.brain_kv_type:
            rt_cmd += ["-fa", "on", "-ctk", args.brain_kv_type, "-ctv", args.brain_kv_type]
        rt_proc = subprocess.Popen(
            rt_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            if not wait_for_health(rt_port, 60.0):
                raise RuntimeError("Vedic-Duplex llama-server did not become healthy in time")

            ws = SimpleWSClient("127.0.0.1", rt_port, "/v1/realtime", timeout=20.0)
            t_ws0 = time.monotonic()
            ev_created = ws.recv_json(timeout=15.0)

            # Settle background noise floor with 200 ms silence
            ws.send_json({"type": "input_audio_buffer.append", "audio": make_silence_pcm16_b64(16000, 200)})

            # Ask Brain LLM a multi-sentence question so Sidecar Kokoro streams multiple audio tiles
            ws.send_json({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Explain how solar panels work in five detailed sentences."}],
                },
            })
            ws.send_json({"type": "response.create"})
            t_resp_req = time.monotonic()

            first_audio_delta_ms = None
            audio_deltas_before_barge = 0
            audio_bytes_before_barge = 0
            saw_soft_duck = False
            saw_gain_restored = False
            barge_in_event = None
            cough_injected = False
            barge_injected = False

            while time.monotonic() - t_resp_req < 25.0:
                ev = ws.recv_json(timeout=15.0)
                if not ev:
                    break
                etype = ev.get("type", "")
                if etype == "response.output_audio.delta":
                    if first_audio_delta_ms is None:
                        first_audio_delta_ms = round((time.monotonic() - t_resp_req) * 1000.0, 2)
                    audio_deltas_before_barge += 1
                    audio_bytes_before_barge += len(base64.b64decode(ev.get("delta", "")))

                    # On first audio tile: simulate a 60 ms transient cough followed by 240 ms silence!
                    if not cough_injected:
                        cough_injected = True
                        ws.send_json({"type": "input_audio_buffer.append", "audio": make_harmonic_pcm16_b64(16000, 60, 175.0, 0.25)})
                        ws.send_json({"type": "input_audio_buffer.append", "audio": make_silence_pcm16_b64(16000, 240)})
                    # After >= 2 audio tiles and cough recovery: simulate ~650 ms heard speech, then inject 240 ms user barge-in!
                    elif audio_deltas_before_barge >= 2 and saw_soft_duck and not barge_injected:
                        barge_injected = True
                        time.sleep(0.55)  # simulate ~650+ ms real playback elapsed (2-3 words heard) before user interrupts
                        ws.send_json({"type": "input_audio_buffer.append", "audio": make_harmonic_pcm16_b64(16000, 240, 190.0, 0.30)})
                elif etype == "vedic.duplex.soft_duck":
                    saw_soft_duck = True
                elif etype == "vedic.duplex.gain_restored":
                    saw_gain_restored = True
                elif etype == "input_audio_buffer.speech_started" and ev.get("vedic_barge_in"):
                    barge_in_event = ev
                elif etype == "response.done":
                    # Wait cleanly for response.done (either cancelled after barge-in or completed)
                    break

            # Drain any trailing events until barge_in_event if barge was injected right before response.done
            if barge_injected and barge_in_event is None:
                t_drain = time.monotonic()
                while time.monotonic() - t_drain < 2.0:
                    try:
                        ev = ws.recv_json(timeout=0.5)
                        if not ev:
                            break
                        if ev.get("type") == "input_audio_buffer.speech_started" and ev.get("vedic_barge_in"):
                            barge_in_event = ev
                            break
                    except Exception:
                        break

            # Follow-up user turn AFTER syllable-exact KV rollback to prove KV cache remains coherent!
            ws.send_json({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Switch topic: what is two plus two? Reply with just the number."}],
                },
            })
            ws.send_json({"type": "response.create"})
            followup_text = ""
            followup_audio_chunks = 0
            t_fu = time.monotonic()
            while time.monotonic() - t_fu < 20.0:
                ev = ws.recv_json(timeout=15.0)
                if not ev:
                    break
                et = ev.get("type", "")
                if et == "response.output_text.delta":
                    followup_text += ev.get("delta", "")
                elif et == "response.output_audio.delta":
                    followup_audio_chunks += 1
                elif et == "response.done":
                    break

            ws.close()
            results["duplex"] = {
                "session_turn_detection": ev_created.get("session", {}).get("audio", {}).get("input", {}).get("turn_detection"),
                "first_full_s2s_audio_delta_ms": first_audio_delta_ms,
                "audio_deltas_streamed": audio_deltas_before_barge,
                "cough_soft_duck_triggered": saw_soft_duck,
                "cough_gain_restored": saw_gain_restored,
                "barge_in_event": barge_in_event,
                "post_rollback_followup_text": followup_text.strip(),
                "post_rollback_followup_audio_tiles": followup_audio_chunks,
            }
            print("   Duplex E2E:", json.dumps(results["duplex"]), flush=True)
        finally:
            rt_proc.terminate()
            try:
                rt_proc.wait(timeout=5)
            except Exception:
                rt_proc.kill()

    out_path = repo_root / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved full benchmark telemetry to {out_path}", flush=True)


if __name__ == "__main__":
    main()
