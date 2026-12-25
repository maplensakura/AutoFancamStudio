"""Real-time preview playback engine: master clock, frame-dropping FFmpeg proxy stream, and PCM audio."""

from __future__ import annotations

import bisect
import collections
import ctypes
import hashlib
import logging
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .env_check import find_ffmpeg
from .paths import get_preview_proxy_dir, subprocess_no_window_kwargs
from .video_io import VideoFrameData, VideoMetadata, VideoReader, compute_proxy_size

logger = logging.getLogger("autofancam.preview")

# Bounded LRU cache of the fastest working decode backend per (path, proxy_w, proxy_h)
# so resume/replay skips re-probing (e.g. 10-bit HEVC unsupported by scale_cuda).
_MAX_DECODE_MODE_CACHE = 32
_WORKING_DECODE_MODE: collections.OrderedDict[tuple[str, int, int], str] = collections.OrderedDict()
_MODE_CACHE_LOCK = threading.Lock()


def clear_decode_mode_cache() -> None:
    """Clear cached per-file preview decode modes."""
    with _MODE_CACHE_LOCK:
        _WORKING_DECODE_MODE.clear()


def get_cached_decode_mode(path: str, pw: int, ph: int) -> str | None:
    key = (str(path), int(pw), int(ph))
    with _MODE_CACHE_LOCK:
        val = _WORKING_DECODE_MODE.get(key)
        if val is not None:
            _WORKING_DECODE_MODE.move_to_end(key)
        return val


def _set_cached_decode_mode(path: str, pw: int, ph: int, mode: str) -> None:
    key = (str(path), int(pw), int(ph))
    with _MODE_CACHE_LOCK:
        _WORKING_DECODE_MODE[key] = mode
        _WORKING_DECODE_MODE.move_to_end(key)
        while len(_WORKING_DECODE_MODE) > _MAX_DECODE_MODE_CACHE:
            _WORKING_DECODE_MODE.popitem(last=False)


class PlaybackClock:
    """Monotonic master playback clock locking tightly to audio elapsed time with wall-clock fallback."""

    MAX_SUBTICK_INTERP_SEC: float = 0.012  # Smooths 10ms WASAPI ticks without racing ahead of audio

    def __init__(
        self,
        start_pts: float = 0.0,
        wall_clock_fn: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._wall_clock_fn = wall_clock_fn
        self._start_pts = float(start_pts)
        self._wall_start = float(wall_clock_fn())
        self._last_pts = float(start_pts)
        self._audio_active = False
        self._audio_elapsed = 0.0
        self._audio_wall_anchor = self._wall_start
        self._expect_audio = False
        self._audio_startup_timeout = 0.25

    def start(
        self,
        start_pts: float,
        expect_audio: bool = False,
        audio_startup_timeout: float = 0.25,
    ) -> None:
        self._start_pts = max(0.0, float(start_pts))
        now = float(self._wall_clock_fn())
        self._wall_start = now
        self._last_pts = self._start_pts
        self._audio_active = False
        self._audio_elapsed = 0.0
        self._audio_wall_anchor = now
        self._expect_audio = bool(expect_audio)
        self._audio_startup_timeout = max(0.05, float(audio_startup_timeout))

    def update_audio_elapsed(self, elapsed_sec: float | None) -> None:
        """Update authoritative audio clock elapsed seconds since playback start."""
        now = float(self._wall_clock_fn())
        if elapsed_sec is not None and elapsed_sec > 0.0:
            val = float(elapsed_sec)
            if not self._audio_active:
                self._audio_elapsed = val
                self._audio_wall_anchor = now
                self._audio_active = True
                self._expect_audio = False
            elif val > self._audio_elapsed + 1e-6:
                self._audio_elapsed = val
                self._audio_wall_anchor = now
            elif val >= self._audio_elapsed - 0.02:
                self._audio_active = True
        elif self._audio_active:
            # Audio stopped unexpectedly; re-anchor wall clock smoothly to _last_pts
            self._start_pts = self._last_pts
            self._wall_start = now
            self._audio_active = False
            self._audio_elapsed = 0.0
            self._expect_audio = False
        elif self._expect_audio and (now - self._wall_start) >= self._audio_startup_timeout:
            # Audio device failed to start in time; fall back smoothly from _start_pts
            self._wall_start = now
            self._expect_audio = False

    @property
    def is_audio_master(self) -> bool:
        return self._audio_active

    def current_pts(self) -> float:
        now = float(self._wall_clock_fn())
        if self._audio_active:
            sub = min(self.MAX_SUBTICK_INTERP_SEC, max(0.0, now - self._audio_wall_anchor))
            pts = self._start_pts + self._audio_elapsed + sub
        elif self._expect_audio:
            if (now - self._wall_start) < self._audio_startup_timeout:
                # Hold at start_pts while WASAPI initializes so wall clock never races ahead
                pts = self._start_pts
            else:
                self._wall_start = now
                self._expect_audio = False
                pts = self._start_pts
        else:
            pts = self._start_pts + max(0.0, now - self._wall_start)
        if pts < self._last_pts:
            pts = self._last_pts
        else:
            self._last_pts = pts
        return pts

    @staticmethod
    def select_frame_from_queue(
        frames: collections.deque[VideoFrameData],
        fps: float,
        now_pts: float,
    ) -> tuple[VideoFrameData | None, int]:
        """Select the frame matching now_pts from a PTS-ordered deque, dropping stale frames."""
        if not frames:
            return (None, 0)
        frame_dur = 1.0 / max(1.0, float(fps))
        early_margin = 0.45 * frame_dur
        if frames[0].pts > now_pts + early_margin:
            return (None, 0)

        dropped = 0
        late_threshold = now_pts + 0.15 * frame_dur
        while len(frames) > 1 and frames[1].pts <= late_threshold:
            frames.popleft()
            dropped += 1
        return (frames.popleft(), dropped)


def _read_exact(stream, nbytes: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = nbytes
    while remaining > 0:
        try:
            chunk = stream.read(remaining)
        except Exception:
            return None
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _terminate_proc(proc: subprocess.Popen[bytes] | None, wait_timeout: float = 0.6) -> None:
    if proc is None:
        return
    if proc.stdout is not None:
        try:
            proc.stdout.close()
        except Exception:
            pass
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=wait_timeout)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=0.5)
            except Exception:
                pass


def cleanup_preview_proxy(path: str | Path | None) -> None:
    """Safely delete a generated preview proxy file if it exists."""
    if not path:
        return
    try:
        p = Path(path)
        if p.is_file():
            p.unlink(missing_ok=True)
    except Exception:
        pass


def _sanitize_proxy_stem(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return (cleaned[:40] or "video")


def generate_preview_proxy(
    source_path: str | Path,
    meta: VideoMetadata,
    output_path: str | Path | None = None,
    proxy_max_dim: int = 1280,
    prefer_nvenc: bool = True,
    progress_callback: Callable[[int], None] | None = None,
    cancel_event: threading.Event | None = None,
    ffmpeg_path: str | None = None,
    gop_size: int = 15,
) -> Path:
    """Generate a lightweight 720p 8-bit short-GOP H.264 video-only proxy for fast playback & scrubbing.

    Uses a 4-tier hardware-first ladder when prefer_nvenc=True:
      1. cuda_gpu_scale_nvenc: end-to-end VRAM NVDEC -> scale_cuda -> h264_nvenc (rotation==0)
      2. cuda_dec_nvenc: NVDEC -> CPU scale -> h264_nvenc (handles rotated phone clips)
      3. cpu_dec_nvenc: CPU decode -> CPU scale -> h264_nvenc (handles 10-bit 4:2:2 / ProRes)
      4. libx264: ultrafast CPU fallback with matching short GOP (-g 15 -bf 0)
    All subprocesses run with CREATE_NO_WINDOW on Windows.
    """
    ff = find_ffmpeg(ffmpeg_path)
    if not ff:
        raise RuntimeError("FFmpeg is required to generate a preview proxy.")

    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source video not found: {src}")

    pw, ph = compute_proxy_size(meta.width, meta.height, max(256, int(proxy_max_dim)))
    gop = max(1, int(gop_size))
    if output_path is None:
        digest = hashlib.sha1(
            f"{src.resolve()}|{time.time_ns()}|{pw}x{ph}|g{gop}".encode("utf-8", errors="ignore")
        ).hexdigest()[:8]
        out_path = get_preview_proxy_dir() / f"proxy_{_sanitize_proxy_stem(src.stem)}_{digest}.mp4"
    else:
        out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".tmp.mp4")

    # (tier_name, input_args, vf_expr, enc_args)
    candidates: list[tuple[str, list[str], str, list[str]]] = []
    if prefer_nvenc:
        nvenc_base = [
            "-c:v", "h264_nvenc",
            "-preset", "p1",
            "-tune", "ll",
            "-rc", "constqp",
            "-qp", "24",
            "-g", str(gop),
            "-bf", "0",
        ]
        hw_dec_ok = bool(meta.supports_cuda_hwdecode())
        rot = int(getattr(meta, "rotation", 0) or 0)
        if hw_dec_ok and rot == 0:
            candidates.append(
                (
                    "cuda_gpu_scale_nvenc",
                    ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"],
                    f"scale_cuda={pw}:{ph}:format=nv12,setpts=PTS-STARTPTS",
                    nvenc_base,
                )
            )
        if hw_dec_ok:
            candidates.append(
                (
                    "cuda_dec_nvenc",
                    ["-hwaccel", "cuda"],
                    f"scale={pw}:{ph}:flags=fast_bilinear,setpts=PTS-STARTPTS",
                    [*nvenc_base, "-pix_fmt", "yuv420p"],
                )
            )
        candidates.append(
            (
                "cpu_dec_nvenc",
                [],
                f"scale={pw}:{ph}:flags=fast_bilinear,setpts=PTS-STARTPTS",
                [*nvenc_base, "-pix_fmt", "yuv420p"],
            )
        )
    candidates.append(
        (
            "libx264",
            [],
            f"scale={pw}:{ph}:flags=fast_bilinear,setpts=PTS-STARTPTS",
            [
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-crf", "23",
                "-g", str(gop),
                "-bf", "0",
                "-pix_fmt", "yuv420p",
            ],
        )
    )

    duration = max(0.1, float(meta.duration or 0.0))
    last_err = ""

    for tier_name, input_args, vf_expr, enc_args in candidates:
        if cancel_event is not None and cancel_event.is_set():
            cleanup_preview_proxy(tmp_out)
            raise InterruptedError("Preview proxy generation cancelled.")

        cleanup_preview_proxy(tmp_out)
        t_tier0 = time.perf_counter()
        cmd = [
            ff,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            *input_args,
            "-i",
            str(src),
            "-vf",
            vf_expr,
            "-fps_mode",
            "passthrough",
            "-an",
            "-sn",
            "-dn",
            *enc_args,
            "-movflags",
            "+faststart",
            "-progress",
            "pipe:1",
            "-nostats",
            str(tmp_out),
        ]

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=1,
                text=True,
                encoding="utf-8",
                errors="replace",
                **subprocess_no_window_kwargs(),
            )
        except Exception as exc:
            last_err = f"{tier_name}: {exc}"
            continue

        stderr_chunks: list[str] = []
        done_evt = threading.Event()

        def _drain_stderr() -> None:
            if proc.stderr is None:
                return
            try:
                while True:
                    chunk = proc.stderr.read(4096)
                    if not chunk:
                        break
                    stderr_chunks.append(chunk)
            except Exception:
                pass

        def _cancel_watcher() -> None:
            if cancel_event is None:
                return
            while not done_evt.is_set():
                if cancel_event.is_set():
                    _terminate_proc(proc, wait_timeout=0.5)
                    return
                done_evt.wait(timeout=0.05)

        t_err = threading.Thread(target=_drain_stderr, daemon=True)
        t_err.start()
        t_watch = threading.Thread(target=_cancel_watcher, daemon=True)
        if cancel_event is not None:
            t_watch.start()

        last_pct = -1
        try:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    if cancel_event is not None and cancel_event.is_set():
                        _terminate_proc(proc, wait_timeout=0.5)
                        break
                    line = raw_line.strip()
                    if not line:
                        continue
                    us_val: int | None = None
                    if line.startswith("out_time_us="):
                        val_s = line.split("=", 1)[1].strip()
                        if val_s.lstrip("-").isdigit():
                            us_val = int(val_s)
                    elif line.startswith("out_time_ms="):
                        val_s = line.split("=", 1)[1].strip()
                        if val_s.lstrip("-").isdigit():
                            us_val = int(val_s)
                    if us_val is not None and us_val >= 0 and progress_callback is not None:
                        pct = int(min(99, max(0, round(100.0 * (us_val / 1_000_000.0) / duration))))
                        if pct != last_pct:
                            last_pct = pct
                            progress_callback(pct)
            rc = proc.wait(timeout=5.0)
        except Exception as exc:
            _terminate_proc(proc, wait_timeout=0.5)
            rc = -1
            last_err = f"{tier_name}: {exc}"
        finally:
            done_evt.set()
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            t_err.join(timeout=0.5)
            if t_watch.is_alive():
                t_watch.join(timeout=0.3)

        if cancel_event is not None and cancel_event.is_set():
            cleanup_preview_proxy(tmp_out)
            raise InterruptedError("Preview proxy generation cancelled.")

        if rc == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0:
            tmp_out.replace(out_path)
            elapsed = time.perf_counter() - t_tier0
            logger.info(
                "[PreviewProxy] Generated %s (%dx%d, g=%d, bf=0, tier=%s) in %.2fs",
                out_path.name,
                pw,
                ph,
                gop,
                tier_name,
                elapsed,
            )
            if progress_callback is not None:
                progress_callback(100)
            return out_path

        err_txt = "".join(stderr_chunks).strip()
        last_err = f"{tier_name} exited with code {rc}: {err_txt[-400:]}"
        logger.warning("[PreviewProxy] Tier %s failed, falling back: %s", tier_name, err_txt[-200:])
        cleanup_preview_proxy(tmp_out)

    raise RuntimeError(f"Failed to generate preview proxy: {last_err}")


# =============================================================================
# RAM-Adaptive Byte-Budgeted Frame LRU Cache & Async Coalescing Frame Scrubber
# =============================================================================


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def detect_system_ram_bytes() -> int:
    """Return total physical system RAM in bytes (defaults to 16 GiB on failure)."""
    try:
        if sys.platform == "win32":
            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                if stat.ullTotalPhys > 0:
                    return int(stat.ullTotalPhys)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return int(pages * page_size)
    except Exception:
        pass
    return 16 * (1024 ** 3)


def compute_adaptive_frame_cache_bytes(total_ram_bytes: int | None = None) -> int:
    """Choose a safe preview frame cache byte budget based on total physical RAM."""
    ram = detect_system_ram_bytes() if total_ram_bytes is None else int(total_ram_bytes)
    gib = 1024 ** 3
    if ram >= 24 * gib:
        return 1024 * 1024 * 1024  # 1024 MB (32 GB+ systems)
    if ram >= 12 * gib:
        return 512 * 1024 * 1024  # 512 MB (16 GB systems)
    return 256 * 1024 * 1024  # 256 MB (8 GB systems)


class FrameLRUCache:
    """Thread-safe byte-budgeted LRU cache for decoded preview frames."""

    def __init__(self, max_bytes: int | None = None) -> None:
        self._max_bytes = max(
            16 * 1024 * 1024,
            int(compute_adaptive_frame_cache_bytes() if max_bytes is None else max_bytes),
        )
        self._data: collections.OrderedDict[tuple[int, bool], tuple[float, np.ndarray]] = (
            collections.OrderedDict()
        )
        self._used_bytes: int = 0
        self._lock = threading.Lock()

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            if isinstance(key, int):
                return (key, False) in self._data
            return key in self._data

    def get(self, frame_idx: int, high_res: bool = False) -> tuple[float, np.ndarray] | None:
        key = (int(frame_idx), bool(high_res))
        with self._lock:
            val = self._data.get(key)
            if val is not None:
                self._data.move_to_end(key)
            return val

    def put(
        self,
        frame_idx: int,
        pts: float,
        bgr: np.ndarray,
        high_res: bool = False,
    ) -> None:
        key = (int(frame_idx), bool(high_res))
        nbytes = int(bgr.nbytes)
        with self._lock:
            old = self._data.pop(key, None)
            if old is not None:
                self._used_bytes = max(0, self._used_bytes - int(old[1].nbytes))
            self._data[key] = (float(pts), bgr)
            self._used_bytes += nbytes
            while self._used_bytes > self._max_bytes and len(self._data) > 1:
                _, evicted = self._data.popitem(last=False)
                self._used_bytes = max(0, self._used_bytes - int(evicted[1].nbytes))

    def clear(self, only_normal: bool = False) -> None:
        with self._lock:
            if not only_normal:
                self._data.clear()
                self._used_bytes = 0
                return
            keep: collections.OrderedDict[tuple[int, bool], tuple[float, np.ndarray]] = (
                collections.OrderedDict()
            )
            used = 0
            for k, v in self._data.items():
                if k[1]:
                    keep[k] = v
                    used += int(v[1].nbytes)
            self._data = keep
            self._used_bytes = used


class AsyncFrameScrubber:
    """Single-worker async frame decoder with latest-request coalescing and proxy awareness.

    Keeps PyAV VideoReader instances strictly owned by one background thread so scrubbing
    never blocks the Qt UI thread. While scrubbing rapidly, obsolete intermediate seek
    requests are discarded and only the latest target frame is decoded.
    """

    def __init__(
        self,
        on_frame_ready: Callable[[int, int, float, np.ndarray, bool], None],
        normal_max_dim: int = 1280,
        hires_max_dim: int = 1920,
    ) -> None:
        self._on_frame_ready = on_frame_ready
        self._normal_max_dim = max(128, int(normal_max_dim))
        self._hires_max_dim = max(256, int(hires_max_dim))

        self._cond = threading.Condition()
        self._stop = False
        self._generation = 0
        self._config_ver = 0
        self._force_reopen = False
        self._source_path: str | None = None
        self._proxy_path: str | None = None
        self._proxy_enabled: bool = False
        self._source_start_offset: float = 0.0
        # (generation, frame_idx, target_pts, high_res)
        self._pending: tuple[int, int, float, bool] | None = None

        self.decode_count: int = 0
        self.coalesced_count: int = 0
        self.last_used_proxy: bool = False

        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    @property
    def generation(self) -> int:
        with self._cond:
            return self._generation

    def configure(
        self,
        source_path: str | None,
        proxy_path: str | None = None,
        proxy_enabled: bool = False,
        source_start_offset: float = 0.0,
    ) -> int:
        with self._cond:
            self._source_path = str(source_path) if source_path else None
            self._proxy_path = str(proxy_path) if proxy_path else None
            self._proxy_enabled = bool(proxy_enabled and self._proxy_path)
            self._source_start_offset = float(source_start_offset or 0.0)
            self._pending = None
            self._force_reopen = True
            self._generation += 1
            self._config_ver += 1
            self._cond.notify_all()
            return self._generation

    def set_proxy(
        self,
        proxy_path: str | None,
        enabled: bool,
        source_start_offset: float = 0.0,
    ) -> int:
        with self._cond:
            self._proxy_path = str(proxy_path) if proxy_path else None
            self._proxy_enabled = bool(enabled and self._proxy_path)
            self._source_start_offset = float(source_start_offset or 0.0)
            self._pending = None
            self._force_reopen = True
            self._generation += 1
            self._config_ver += 1
            self._cond.notify_all()
            return self._generation

    def cancel_pending(self) -> int:
        with self._cond:
            self._pending = None
            self._generation += 1
            self._cond.notify_all()
            return self._generation

    def request(self, frame_idx: int, target_pts: float, high_res: bool = False) -> int:
        """Queue a non-blocking frame decode, coalescing any unstarted older request."""
        with self._cond:
            if self._stop or not self._source_path:
                return self._generation
            if self._pending is not None:
                self.coalesced_count += 1
            gen = self._generation
            self._pending = (gen, int(frame_idx), max(0.0, float(target_pts)), bool(high_res))
            self._cond.notify()
            return gen

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._pending = None
            self._generation += 1
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _worker_loop(self) -> None:
        orig_reader: VideoReader | None = None
        proxy_reader: VideoReader | None = None
        active_orig_path: str | None = None
        active_proxy_path: str | None = None
        seen_cfg_ver = -1

        def _close_readers() -> None:
            nonlocal orig_reader, proxy_reader, active_orig_path, active_proxy_path
            if orig_reader is not None:
                try:
                    orig_reader.close()
                except Exception:
                    pass
                orig_reader = None
            if proxy_reader is not None:
                try:
                    proxy_reader.close()
                except Exception:
                    pass
                proxy_reader = None
            active_orig_path = None
            active_proxy_path = None

        try:
            while True:
                with self._cond:
                    while not self._stop and self._pending is None and self._config_ver == seen_cfg_ver:
                        self._cond.wait(timeout=0.25)
                    if self._stop:
                        break
                    cfg_ver = self._config_ver
                    force_reopen = self._force_reopen
                    self._force_reopen = False
                    src_path = self._source_path
                    prx_path = self._proxy_path
                    prx_enabled = self._proxy_enabled
                    start_off = self._source_start_offset
                    req = self._pending
                    self._pending = None

                if cfg_ver != seen_cfg_ver or force_reopen:
                    seen_cfg_ver = cfg_ver
                    if force_reopen or active_orig_path != src_path:
                        if orig_reader is not None:
                            try:
                                orig_reader.close()
                            except Exception:
                                pass
                            orig_reader = None
                        active_orig_path = src_path
                    if force_reopen or active_proxy_path != prx_path:
                        if proxy_reader is not None:
                            try:
                                proxy_reader.close()
                            except Exception:
                                pass
                            proxy_reader = None
                        active_proxy_path = prx_path

                if req is None or not src_path:
                    continue

                gen, frame_idx, target_pts, high_res = req
                use_proxy = bool(
                    (not high_res) and prx_enabled and prx_path and Path(prx_path).is_file()
                )
                fdata: VideoFrameData | None = None
                decoded_pts = target_pts

                if use_proxy and prx_path is not None:
                    try:
                        if proxy_reader is None:
                            proxy_reader = VideoReader(prx_path)
                        adj_pts = max(0.0, target_pts - start_off)
                        fdata = proxy_reader.read_frame_at_time(
                            adj_pts,
                            proxy_max_dim=self._normal_max_dim,
                            seek_back_margin=0.0,
                            allow_sequential=True,
                        )
                        if fdata is not None and fdata.bgr is not None:
                            decoded_pts = float(fdata.pts) + start_off
                        else:
                            fdata = None
                    except Exception:
                        fdata = None
                    if fdata is None and proxy_reader is not None:
                        try:
                            proxy_reader.close()
                        except Exception:
                            pass
                        proxy_reader = None

                if fdata is None or fdata.bgr is None:
                    use_proxy = False
                    try:
                        if orig_reader is None:
                            orig_reader = VideoReader(src_path)
                        fdata = orig_reader.read_frame_at_time(
                            target_pts,
                            proxy_max_dim=(
                                self._hires_max_dim if high_res else self._normal_max_dim
                            ),
                            seek_back_margin=0.0,
                            allow_sequential=True,
                        )
                        if fdata is not None and fdata.bgr is not None:
                            decoded_pts = float(fdata.pts)
                        else:
                            fdata = None
                    except Exception:
                        fdata = None
                    if fdata is None and orig_reader is not None:
                        try:
                            orig_reader.close()
                        except Exception:
                            pass
                        orig_reader = None

                if fdata is None or fdata.bgr is None:
                    continue

                with self._cond:
                    if self._stop or gen != self._generation:
                        continue
                    self.decode_count += 1
                    self.last_used_proxy = use_proxy

                try:
                    self._on_frame_ready(gen, frame_idx, decoded_pts, fdata.bgr, high_res)
                except Exception:
                    pass
        finally:
            _close_readers()


class PreviewVideoStream:
    """Background hardware-accelerated FFmpeg proxy stream with ring buffer and frame dropping."""

    def __init__(
        self,
        path: str,
        meta: VideoMetadata,
        start_time: float = 0.0,
        proxy_max_dim: int = 960,
        pts_table: list[float] | None = None,
        buffer_size: int = 24,
        use_hw_decode: bool = True,
        first_frame_timeout: float = 1.5,
        ffmpeg_path: str | None = None,
        source_rotation_override: int | None = None,
        source_start_offset: float = 0.0,
    ) -> None:
        self.path = str(path)
        self.meta = meta
        self.start_time = max(0.0, float(start_time))
        self._video_start_time = float(getattr(meta, "video_start_time", 0.0) or 0.0)
        self._source_start_offset = float(source_start_offset or 0.0)
        self.proxy_max_dim = max(64, int(proxy_max_dim))
        self.proxy_size = compute_proxy_size(meta.width, meta.height, self.proxy_max_dim)
        self._source_rotation = (
            int(meta.rotation) if source_rotation_override is None else int(source_rotation_override)
        )
        self._fps = meta.fps if meta.fps > 1e-3 else 30.0
        self._pts_table = list(pts_table) if pts_table else None
        self._base_pts_idx = self._find_base_pts_index()
        self.buffer_size = max(4, int(buffer_size))
        self.use_hw_decode = bool(use_hw_decode)
        self.first_frame_timeout = max(0.3, float(first_frame_timeout))
        self.ffmpeg_path = find_ffmpeg(ffmpeg_path)
        self.backend: str = "uninitialized"

        self._buf: collections.deque[VideoFrameData] = collections.deque()
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._eof = False

        self._proc: subprocess.Popen[bytes] | None = None
        self._producer_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_chunks: list[bytes] = []

    def _find_base_pts_index(self) -> int:
        if not self._pts_table:
            return 0
        target = self.start_time - 0.5 / self._fps
        idx = bisect.bisect_left(self._pts_table, target)
        return max(0, min(len(self._pts_table) - 1, idx))

    def _pts_for_offset(self, k: int) -> float:
        if self._pts_table:
            idx = self._base_pts_idx + k
            if 0 <= idx < len(self._pts_table):
                return self._pts_table[idx]
        effective_start = max(self.start_time, self._video_start_time)
        return effective_start + (k / self._fps)

    def _effective_seek_time(self) -> float:
        """Compute seek time in this file's own timeline (accounting for zero-based proxy)."""
        return max(0.0, self.start_time - self._source_start_offset)

    def _candidate_modes(self) -> list[str]:
        pw, ph = self.proxy_size
        if not self.use_hw_decode or not self.meta.supports_cuda_hwdecode():
            return ["ffmpeg_cpu"]
        base = (
            ["cuda_gpu_scale", "cuda_cpu_scale", "ffmpeg_cpu"]
            if self._source_rotation == 0
            else ["cuda_cpu_scale", "ffmpeg_cpu"]
        )
        cached = get_cached_decode_mode(self.path, pw, ph)
        if cached in base:
            return [cached] + [m for m in base if m != cached]
        return base

    def _build_ffmpeg_cmd(self, ff: str, mode: str) -> list[str]:
        pw, ph = self.proxy_size
        if mode == "cuda_gpu_scale":
            input_args = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
            vf = f"scale_cuda={pw}:{ph}:format=nv12,hwdownload,format=nv12"
        elif mode == "cuda_cpu_scale":
            input_args = ["-hwaccel", "cuda"]
            vf = f"scale={pw}:{ph}:flags=fast_bilinear"
        else:
            input_args = []
            vf = f"scale={pw}:{ph}:flags=fast_bilinear"

        cmd: list[str] = [ff, "-hide_banner", "-loglevel", "error", *input_args]
        seek_t = self._effective_seek_time()
        # Hybrid fast-accurate seek: coarse pre-input seek + fine post-input trim
        if seek_t > 2.0:
            cmd.extend(["-ss", f"{seek_t - 1.5:.6f}"])
            cmd.extend(["-i", self.path])
            cmd.extend(["-ss", "1.500000"])
        elif seek_t > 1e-4:
            cmd.extend(["-i", self.path])
            cmd.extend(["-ss", f"{seek_t:.6f}"])
        else:
            cmd.extend(["-i", self.path])

        cmd.extend(
            [
                "-vf",
                vf,
                "-fps_mode",
                "passthrough",
                "-an",
                "-sn",
                "-dn",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "pipe:1",
            ]
        )
        return cmd

    def _try_start_ffmpeg_mode(
        self, ff: str, mode: str
    ) -> tuple[subprocess.Popen[bytes], bytes] | None:
        pw, ph = self.proxy_size
        frame_bytes = pw * ph * 3
        cmd = self._build_ffmpeg_cmd(ff, mode)
        self._stderr_chunks = []

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=max(frame_bytes * 2, 1 << 20),
                **subprocess_no_window_kwargs(),
            )
        except Exception:
            return None

        assert proc.stdout is not None and proc.stderr is not None

        def _drain_stderr() -> None:
            while True:
                try:
                    chunk = proc.stderr.read(4096)  # type: ignore[union-attr]
                except Exception:
                    break
                if not chunk:
                    break
                self._stderr_chunks.append(chunk)

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()

        # Read first frame with bounded timeout so 10-bit HEVC or broken hwaccel fails fast
        first_box: list[bytes | None] = [None]
        done_evt = threading.Event()

        def _read_first() -> None:
            first_box[0] = _read_exact(proc.stdout, frame_bytes)
            done_evt.set()

        t_first = threading.Thread(target=_read_first, daemon=True)
        t_first.start()
        finished = done_evt.wait(timeout=self.first_frame_timeout)

        first_bytes = first_box[0] if finished else None
        if not finished or first_bytes is None:
            _terminate_proc(proc, wait_timeout=0.5)
            t_first.join(timeout=0.3)
            stderr_thread.join(timeout=0.3)
            return None

        self._proc = proc
        self._stderr_thread = stderr_thread
        return proc, first_bytes

    def _push_frame(self, fdata: VideoFrameData) -> bool:
        with self._cond:
            while len(self._buf) >= self.buffer_size and not self._stop_event.is_set():
                self._cond.wait(timeout=0.05)
            if self._stop_event.is_set():
                return False
            self._buf.append(fdata)
            self._cond.notify_all()
            return True

    def _mark_eof(self) -> None:
        with self._cond:
            self._eof = True
            self._cond.notify_all()

    def start(self) -> bool:
        """Launch FFmpeg (with fast fallback) or PyAV CPU fallback in a background thread."""
        self._stop_event.clear()
        with self._cond:
            self._buf.clear()
            self._eof = False

        pw, ph = self.proxy_size
        started: tuple[subprocess.Popen[bytes], bytes, str] | None = None
        if self.ffmpeg_path:
            for mode in self._candidate_modes():
                if self._stop_event.is_set():
                    return False
                res = self._try_start_ffmpeg_mode(self.ffmpeg_path, mode)
                if res is not None:
                    proc, first_bytes = res
                    started = (proc, first_bytes, mode)
                    _set_cached_decode_mode(self.path, pw, ph, mode)
                    self.backend = mode
                    break

        if started is not None:
            proc, first_bytes, _mode = started
            frame_bytes = pw * ph * 3

            def _ffmpeg_producer() -> None:
                k = 0
                try:
                    first_arr = np.frombuffer(first_bytes, dtype=np.uint8).reshape((ph, pw, 3)).copy()
                    if not self._push_frame(
                        VideoFrameData(index=self._base_pts_idx + k, pts=self._pts_for_offset(k), dts=None, bgr=first_arr)
                    ):
                        return
                    k += 1
                    assert proc.stdout is not None
                    while not self._stop_event.is_set():
                        raw = _read_exact(proc.stdout, frame_bytes)
                        if raw is None:
                            break
                        arr = np.frombuffer(raw, dtype=np.uint8).reshape((ph, pw, 3)).copy()
                        if not self._push_frame(
                            VideoFrameData(
                                index=self._base_pts_idx + k,
                                pts=self._pts_for_offset(k),
                                dts=None,
                                bgr=arr,
                            )
                        ):
                            break
                        k += 1
                finally:
                    self._mark_eof()

            self._producer_thread = threading.Thread(target=_ffmpeg_producer, daemon=True)
            self._producer_thread.start()
            return True

        # Fallback: PyAV CPU decoder in background thread
        self.backend = "pyav_cpu"

        def _pyav_producer() -> None:
            try:
                with VideoReader(self.path) as vr:
                    for fdata in vr.iter_frames(
                        start_time=self.start_time, proxy_max_dim=self.proxy_max_dim
                    ):
                        if self._stop_event.is_set():
                            break
                        if fdata.bgr is None:
                            continue
                        if not self._push_frame(fdata):
                            break
            except Exception:
                pass
            finally:
                self._mark_eof()

        self._producer_thread = threading.Thread(target=_pyav_producer, daemon=True)
        self._producer_thread.start()
        return True

    def pop_for_time(self, target_pts: float) -> tuple[VideoFrameData | None, int]:
        """Pop the best frame for target_pts from the ring buffer, dropping stale frames."""
        with self._cond:
            frame, dropped = PlaybackClock.select_frame_from_queue(
                self._buf, self._fps, float(target_pts)
            )
            if frame is not None or dropped > 0:
                self._cond.notify_all()
            return frame, dropped

    def is_eof(self) -> bool:
        with self._cond:
            return self._eof and not self._buf

    def buffered_count(self) -> int:
        with self._cond:
            return len(self._buf)

    def close(self) -> None:
        """Stop producer thread and cleanly terminate FFmpeg subprocess."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        proc = self._proc
        self._proc = None
        _terminate_proc(proc, wait_timeout=0.6)
        if self._producer_thread is not None and self._producer_thread.is_alive():
            self._producer_thread.join(timeout=1.5)
        self._producer_thread = None
        if self._stderr_thread is not None and self._stderr_thread.is_alive():
            self._stderr_thread.join(timeout=0.5)
        self._stderr_thread = None
        with self._cond:
            self._buf.clear()


class PreviewAudioPlayer:
    """FFmpeg PCM S16LE + QtMultimedia QAudioSink preview audio player with instant stop & headless fallback."""

    SAMPLE_RATE = 48000
    CHANNELS = 2
    BYTES_PER_SAMPLE = 2  # Int16
    BYTES_PER_SEC = SAMPLE_RATE * CHANNELS * BYTES_PER_SAMPLE  # 192000 bytes/sec
    SINK_BUFFER_MS = 80  # Low-latency 80ms WASAPI ring buffer (eliminates 250ms stop tail & reduces A/V lag)
    SINK_BUFFER_BYTES = ((BYTES_PER_SEC * SINK_BUFFER_MS) // 1000) & ~3  # 15360 bytes (4-byte aligned)
    MAX_BUFFER_BYTES = BYTES_PER_SEC // 2  # 0.5s reader cap (~96 KB)
    PREBUFFER_BYTES = ((BYTES_PER_SEC * 25) // 1000) & ~3  # ~25ms prebuffer

    def __init__(self, parent=None) -> None:
        self._parent = parent
        self._muted: bool = False
        self._volume: float = 1.0
        self._active: bool = False
        self._backend_available: bool = False
        self._ffmpeg_path = find_ffmpeg()

        self._sink = None
        self._io_device = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._buf = bytearray()
        self._buf_lock = threading.Lock()
        self._eof = False

        self._init_qt_audio_refs()

    def _init_qt_audio_refs(self) -> None:
        self._QAudioFormat = None
        self._QAudioSink = None
        self._QMediaDevices = None
        self._QAudio = None
        try:
            from PySide6.QtGui import QGuiApplication
            from PySide6.QtMultimedia import QAudio, QAudioFormat, QAudioSink, QMediaDevices

            app = QGuiApplication.instance()
            if app is not None and app.platformName().lower() == "offscreen":
                self._backend_available = False
                return
            self._QAudio = QAudio
            self._QAudioFormat = QAudioFormat
            self._QAudioSink = QAudioSink
            self._QMediaDevices = QMediaDevices
            self._backend_available = True
        except Exception:
            self._backend_available = False

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def is_muted(self) -> bool:
        return self._muted

    @property
    def volume(self) -> float:
        return self._volume

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        self._apply_volume()

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, min(1.0, float(volume)))
        self._apply_volume()

    def _apply_volume(self) -> None:
        if self._sink is not None:
            try:
                self._sink.setVolume(0.0 if self._muted else self._volume)
            except Exception:
                pass

    @classmethod
    def build_ffmpeg_audio_cmd(cls, ffmpeg_path: str, path: str, start_time: float) -> list[str]:
        """Build hybrid-accurate FFmpeg PCM decode command aligned with video seek."""
        seek_t = max(0.0, float(start_time))
        cmd = [
            str(ffmpeg_path),
            "-hide_banner",
            "-loglevel",
            "error",
        ]
        if seek_t > 1.5:
            cmd.extend(["-ss", f"{seek_t - 0.8:.6f}", "-i", str(path), "-ss", "0.800000"])
        elif seek_t > 1e-4:
            cmd.extend(["-i", str(path), "-ss", f"{seek_t:.6f}"])
        else:
            cmd.extend(["-i", str(path)])
        cmd.extend(
            [
                "-vn",
                "-sn",
                "-dn",
                "-ac",
                str(cls.CHANNELS),
                "-ar",
                str(cls.SAMPLE_RATE),
                "-f",
                "s16le",
                "pipe:1",
            ]
        )
        return cmd

    def start(self, path: str, start_time: float, has_audio: bool) -> bool:
        """Start decoding and playing audio from start_time. Safely returns False if unavailable."""
        self.stop()
        if not has_audio or not self._backend_available or not self._ffmpeg_path:
            return False

        try:
            dev = self._QMediaDevices.defaultAudioOutput()
            if dev is None or dev.isNull():
                return False
            fmt = self._QAudioFormat()
            fmt.setSampleRate(self.SAMPLE_RATE)
            fmt.setChannelCount(self.CHANNELS)
            fmt.setSampleFormat(self._QAudioFormat.SampleFormat.Int16)
        except Exception:
            return False

        cmd = self.build_ffmpeg_audio_cmd(self._ffmpeg_path, str(path), start_time)
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=65536,
                **subprocess_no_window_kwargs(),
            )
        except Exception:
            return False

        self._stop_event.clear()
        self._eof = False
        with self._buf_lock:
            self._buf.clear()

        self._proc = proc
        assert proc.stdout is not None and proc.stderr is not None

        def _drain_stderr() -> None:
            while True:
                try:
                    chunk = proc.stderr.read(4096)  # type: ignore[union-attr]
                except Exception:
                    break
                if not chunk:
                    break

        self._stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        self._stderr_thread.start()

        def _audio_reader() -> None:
            chunk_size = 8192
            try:
                while not self._stop_event.is_set():
                    with self._buf_lock:
                        space = self.MAX_BUFFER_BYTES - len(self._buf)
                    if space < chunk_size:
                        time.sleep(0.008)
                        continue
                    try:
                        data = proc.stdout.read(min(chunk_size, space))  # type: ignore[union-attr]
                    except Exception:
                        break
                    if not data:
                        break
                    with self._buf_lock:
                        self._buf.extend(data)
            finally:
                self._eof = True

        self._reader_thread = threading.Thread(target=_audio_reader, daemon=True)
        self._reader_thread.start()

        try:
            sink = self._QAudioSink(dev, fmt, self._parent)
            sink.setBufferSize(self.SINK_BUFFER_BYTES)  # ~80ms low-latency ring buffer
            sink.setVolume(0.0 if self._muted else self._volume)
            io_dev = sink.start()
            if io_dev is None:
                self.stop()
                return False
            self._sink = sink
            self._io_device = io_dev
            self._active = True
        except Exception:
            self.stop()
            return False

        # Wait briefly for a tiny pre-buffer so audio starts cleanly on the first pump
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < 0.06 and not self._eof:
            with self._buf_lock:
                if len(self._buf) >= self.PREBUFFER_BYTES:
                    break
            time.sleep(0.004)
        self.pump()
        return True

    def pump(self) -> None:
        """Feed buffered PCM bytes into QAudioSink (must be called on the Qt main thread)."""
        if not self._active or self._sink is None or self._io_device is None:
            return
        try:
            free = int(self._sink.bytesFree())
        except Exception:
            return
        if free <= 0:
            return
        # Align to 4-byte stereo Int16 frame boundary
        free -= free % 4
        if free <= 0:
            return
        with self._buf_lock:
            avail = len(self._buf)
            take = min(free, avail)
            take -= take % 4
            if take <= 0:
                return
            chunk = bytes(self._buf[:take])
            del self._buf[:take]
        try:
            self._io_device.write(chunk)
        except Exception:
            pass

    def elapsed_sec(self) -> float | None:
        """Return processed audio elapsed time in seconds, or None if inactive."""
        if not self._active or self._sink is None or self._QAudio is None:
            return None
        try:
            state = self._sink.state()
            if state not in (self._QAudio.State.ActiveState, self._QAudio.State.IdleState):
                return None
            us = int(self._sink.processedUSecs())
            if us > 0:
                return us / 1_000_000.0
        except Exception:
            return None
        return None

    def stop(self) -> None:
        """Immediately silence & reset audio sink (zero drain tail) and terminate FFmpeg subprocess."""
        self._active = False
        self._stop_event.set()
        sink = self._sink
        self._sink = None
        self._io_device = None
        if sink is not None:
            try:
                sink.setVolume(0.0)
            except Exception:
                pass
            try:
                # reset() immediately discards queued WASAPI audio instead of draining on stop()
                sink.reset()
            except Exception:
                pass
            try:
                sink.stop()
            except Exception:
                pass
            try:
                sink.deleteLater()
            except Exception:
                pass

        proc = self._proc
        self._proc = None
        _terminate_proc(proc, wait_timeout=0.5)
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)
        self._reader_thread = None
        if self._stderr_thread is not None and self._stderr_thread.is_alive():
            self._stderr_thread.join(timeout=0.4)
        self._stderr_thread = None
        with self._buf_lock:
            self._buf.clear()
