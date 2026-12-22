"""Zero-Qt audio waveform extraction using FFmpeg low-rate mono PCM piping."""

from __future__ import annotations

import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .env_check import find_ffmpeg
from .paths import subprocess_no_window_kwargs

DEFAULT_WAVEFORM_SAMPLE_RATE: int = 2000
DEFAULT_WAVEFORM_BINS: int = 3000


@dataclass
class AudioWaveformData:
    """Compact min/max peak and RMS envelope for timeline waveform rendering."""

    peaks_min: np.ndarray
    peaks_max: np.ndarray
    rms: np.ndarray
    duration_sec: float
    sample_rate: int
    num_bins: int
    global_peak: float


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
    sample_rate: int = DEFAULT_WAVEFORM_SAMPLE_RATE,
    ffmpeg_path: str | None = None,
    cancel_event: threading.Event | None = None,
) -> AudioWaveformData | None:
    """Decode mono low-rate PCM via FFmpeg pipe and return waveform envelope (None if no audio/cancelled)."""
    if cancel_event is not None and cancel_event.is_set():
        return None

    path = Path(video_path)
    if not path.is_file():
        return None

    ff = ffmpeg_path or find_ffmpeg()
    if not ff:
        return None

    sr = max(100, int(sample_rate))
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
    return compute_waveform_envelope(
        samples_i16=samples_i16,
        duration_sec=duration_sec,
        sample_rate=sr,
        target_bins=target_bins,
    )
