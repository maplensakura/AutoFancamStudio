"""Zero-Qt audio waveform extraction and in-memory scrub PCM caching via FFmpeg."""

from __future__ import annotations

import math
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .env_check import find_ffmpeg
from .paths import subprocess_no_window_kwargs

DEFAULT_WAVEFORM_SAMPLE_RATE: int = 2000
DEFAULT_WAVEFORM_BINS: int = 3000
DEFAULT_SCRUB_SAMPLE_RATE: int = 22050
MIN_SCRUB_SAMPLE_RATE: int = 8000
MAX_SCRUB_AUDIO_BYTES: int = 64 * 1024 * 1024  # 64 MB RAM cap (~25.3 min at 22050Hz int16 mono)


@dataclass
class AudioWaveformData:
    """Compact min/max peak and RMS envelope plus optional in-memory mono PCM for audio scrubbing."""

    peaks_min: np.ndarray
    peaks_max: np.ndarray
    rms: np.ndarray
    duration_sec: float
    sample_rate: int
    num_bins: int
    global_peak: float
    scrub_pcm_i16: np.ndarray | None = None
    scrub_sample_rate: int = 0

    @property
    def has_scrub_audio(self) -> bool:
        return (
            self.scrub_pcm_i16 is not None
            and self.scrub_pcm_i16.size > 0
            and self.scrub_sample_rate > 0
        )


def choose_scrub_sample_rate(
    duration_sec: float,
    target_sample_rate: int = DEFAULT_SCRUB_SAMPLE_RATE,
    max_bytes: int = MAX_SCRUB_AUDIO_BYTES,
) -> int:
    """Choose a mono int16 scrub sample rate guaranteed to stay within max_bytes for long clips."""
    target_sr = max(MIN_SCRUB_SAMPLE_RATE, int(target_sample_rate))
    dur = float(duration_sec or 0.0)
    if dur <= 0.1 or max_bytes <= 0:
        return target_sr
    max_samples = max(1, int(max_bytes) // 2)
    safe_sr = int(max_samples // max(1.0, dur))
    if safe_sr >= target_sr:
        return target_sr
    return max(MIN_SCRUB_SAMPLE_RATE, safe_sr)


def slice_scrub_audio_chunk(
    pcm_i16: np.ndarray | None,
    sample_rate: int,
    timestamp_sec: float,
    duration_ms: float = 100.0,
    fade_ms: float = 5.0,
    volume: float = 1.0,
    anchor: str = "start",
) -> bytes:
    """Slice a short mono int16 PCM snippet with smooth anti-click fade-in/out envelope.

    anchor:
      - 'start': [t, t + duration_ms] (ideal for scrubbing & segment start-edge audition)
      - 'end': [t - duration_ms, t] (ideal for segment end-edge audition)
      - 'center': [t - duration_ms/2, t + duration_ms/2]
    """
    if pcm_i16 is None or pcm_i16.size == 0 or sample_rate <= 0:
        return b""
    vol = max(0.0, min(1.0, float(volume)))
    if vol <= 1e-4:
        return b""

    sr = int(sample_rate)
    n_total = int(pcm_i16.size)
    n_chunk = max(4, int(round(sr * max(10.0, float(duration_ms)) / 1000.0)))
    n_chunk = min(n_chunk, n_total)
    t = max(0.0, float(timestamp_sec))
    t_idx = int(round(t * sr))

    mode = str(anchor or "start").strip().lower()
    if mode == "end":
        end_idx = max(n_chunk, min(n_total, t_idx))
        start_idx = max(0, end_idx - n_chunk)
    elif mode == "center":
        half = n_chunk // 2
        start_idx = max(0, min(n_total - n_chunk, t_idx - half))
        end_idx = min(n_total, start_idx + n_chunk)
    else:
        start_idx = max(0, min(n_total - n_chunk, t_idx))
        end_idx = min(n_total, start_idx + n_chunk)

    seg = pcm_i16[start_idx:end_idx]
    if seg.size < 4:
        return b""

    out = seg.astype(np.float32, copy=True)
    if vol < 0.9999:
        out *= np.float32(vol)

    fade_n = int(round(sr * max(0.0, float(fade_ms)) / 1000.0))
    fade_n = min(fade_n, out.size // 2)
    if fade_n >= 2:
        # Raised-cosine ramp starts & ends strictly at 0.0 for zero DC click
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
        out[:fade_n] *= ramp
        out[-fade_n:] *= ramp[::-1]
    elif out.size >= 2:
        out[0] = 0.0
        out[-1] = 0.0

    clipped = np.clip(np.round(out), -32768.0, 32767.0).astype("<i2")
    return clipped.tobytes()


def compute_waveform_envelope(
    samples_i16: np.ndarray,
    duration_sec: float,
    sample_rate: int = DEFAULT_WAVEFORM_SAMPLE_RATE,
    target_bins: int = DEFAULT_WAVEFORM_BINS,
) -> AudioWaveformData | None:
    """Compute a fixed-resolution min/max/RMS envelope from signed 16-bit mono PCM."""
    arr = np.asarray(samples_i16)
    if arr.size == 0:
        return None

    sig = np.clip(arr.astype(np.float32) / 32768.0, -1.0, 1.0)
    sr = max(1, int(sample_rate))
    eff_dur = float(duration_sec) if duration_sec > 1e-4 else (arr.size / float(sr))

    n = sig.size
    bins = max(1, int(target_bins))
    if n >= bins:
        edges = np.linspace(0, n, bins + 1, dtype=np.int64)
        starts = edges[:-1]
        p_min = np.minimum(np.minimum.reduceat(sig, starts), 0.0)
        p_max = np.maximum(np.maximum.reduceat(sig, starts), 0.0)
        sq_sums = np.add.reduceat(sig * sig, starts)
        counts = np.maximum(1, edges[1:] - starts).astype(np.float32)
        rms = np.sqrt(np.maximum(0.0, sq_sums / counts))
    else:
        idx = np.clip((np.arange(bins, dtype=np.int64) * n) // bins, 0, n - 1)
        s_mapped = sig[idx]
        p_min = np.minimum(s_mapped, 0.0)
        p_max = np.maximum(s_mapped, 0.0)
        rms = np.abs(s_mapped)

    p_min_f = p_min.astype(np.float32)
    p_max_f = p_max.astype(np.float32)
    rms_f = rms.astype(np.float32)
    global_peak = float(max(float(np.abs(p_min_f).max()), float(p_max_f.max())))

    return AudioWaveformData(
        peaks_min=p_min_f,
        peaks_max=p_max_f,
        rms=rms_f,
        duration_sec=eff_dur,
        sample_rate=sr,
        num_bins=int(p_max_f.size),
        global_peak=global_peak,
    )


def extract_audio_waveform(
    video_path: str | Path,
    duration_sec: float = 0.0,
    target_bins: int = DEFAULT_WAVEFORM_BINS,
    sample_rate: int | None = None,
    ffmpeg_path: str | None = None,
    cancel_event: threading.Event | None = None,
    retain_scrub_pcm: bool = False,
    max_scrub_bytes: int = MAX_SCRUB_AUDIO_BYTES,
) -> AudioWaveformData | None:
    """Decode mono PCM via FFmpeg pipe and return waveform envelope (+ optional scrub PCM cache)."""
    if cancel_event is not None and cancel_event.is_set():
        return None

    path = Path(video_path)
    if not path.is_file():
        return None

    ff = ffmpeg_path or find_ffmpeg()
    if not ff:
        return None

    if retain_scrub_pcm:
        req_sr = DEFAULT_SCRUB_SAMPLE_RATE if sample_rate is None else int(sample_rate)
        sr = choose_scrub_sample_rate(
            duration_sec=duration_sec,
            target_sample_rate=max(MIN_SCRUB_SAMPLE_RATE, req_sr),
            max_bytes=max_scrub_bytes,
        )
    else:
        sr = max(100, int(DEFAULT_WAVEFORM_SAMPLE_RATE if sample_rate is None else sample_rate))
    cmd = [
        str(ff),
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "s16le",
        "pipe:1",
    ]

    proc: subprocess.Popen[bytes] | None = None
    chunks: list[bytes] = []
    cancelled = False
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=65536,
            **subprocess_no_window_kwargs(),
        )
        stdout = proc.stdout
        if stdout is None:
            return None
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            chunk = stdout.read(65536)
            if not chunk:
                break
            chunks.append(chunk)
    except Exception:
        return None
    finally:
        if proc is not None:
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            if cancelled and proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass

    if cancelled or proc is None or proc.returncode != 0:
        return None

    raw = b"".join(chunks)
    if len(raw) < 2:
        return None
    raw = raw[: (len(raw) // 2) * 2]
    samples_i16 = np.frombuffer(raw, dtype="<i2")
    wf = compute_waveform_envelope(
        samples_i16=samples_i16,
        duration_sec=duration_sec,
        sample_rate=sr,
        target_bins=target_bins,
    )
    if wf is not None and retain_scrub_pcm and samples_i16.size > 0:
        cap = max(16384, int(max_scrub_bytes))
        if int(samples_i16.nbytes) <= cap:
            wf.scrub_pcm_i16 = np.ascontiguousarray(samples_i16, dtype="<i2")
            wf.scrub_sample_rate = sr
        else:
            stride = max(2, int(math.ceil(float(samples_i16.nbytes) / float(cap))))
            down = np.ascontiguousarray(samples_i16[::stride], dtype="<i2")
            max_samples = max(1, cap // 2)
            if down.size > max_samples:
                down = np.ascontiguousarray(down[:max_samples], dtype="<i2")
            wf.scrub_pcm_i16 = down
            wf.scrub_sample_rate = max(100, int(round(sr / float(stride))))
    return wf
