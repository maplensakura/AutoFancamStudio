"""Real-time preview playback engine: master clock, frame-dropping FFmpeg proxy stream, and PCM audio."""

from __future__ import annotations

import bisect
import collections
import concurrent.futures
import ctypes
import hashlib
import logging
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import av
import numpy as np

from .env_check import find_ffmpeg, probe_opencl_tonemap_device, probe_vulkan_placebo_device
from .hdr_tonemap import (
    build_ffmpeg_hdr_libplacebo_vf,
    build_ffmpeg_hdr_tonemap_vf,
    tonemap_bgr_numpy,
)
from .paths import get_preview_proxy_dir, safe_cuda_available, subprocess_no_window_kwargs
from .video_io import VideoFrameData, VideoMetadata, VideoReader, compute_proxy_size
from .waveform import AudioWaveformData, slice_scrub_audio_chunk

logger = logging.getLogger("autofancam.preview")

# Bounded LRU cache of the fastest working decode backend per (path, proxy_w, proxy_h, hdr_tm)
# so resume/replay skips re-probing (e.g. 10-bit HEVC unsupported by scale_cuda).
_MAX_DECODE_MODE_CACHE = 32
_WORKING_DECODE_MODE: collections.OrderedDict[tuple[str, int, int, bool], str] = collections.OrderedDict()
_MODE_CACHE_LOCK = threading.Lock()


def clear_decode_mode_cache() -> None:
    """Clear cached per-file preview decode modes."""
    with _MODE_CACHE_LOCK:
        _WORKING_DECODE_MODE.clear()


def get_cached_decode_mode(
    path: str, pw: int, ph: int, hdr_tonemap: bool = False
) -> str | None:
    key = (str(path), int(pw), int(ph), bool(hdr_tonemap))
    with _MODE_CACHE_LOCK:
        val = _WORKING_DECODE_MODE.get(key)
        if val is not None:
            _WORKING_DECODE_MODE.move_to_end(key)
        return val


def _set_cached_decode_mode(
    path: str, pw: int, ph: int, mode: str, hdr_tonemap: bool = False
) -> None:
    key = (str(path), int(pw), int(ph), bool(hdr_tonemap))
    with _MODE_CACHE_LOCK:
        _WORKING_DECODE_MODE[key] = mode
        _WORKING_DECODE_MODE.move_to_end(key)
        while len(_WORKING_DECODE_MODE) > _MAX_DECODE_MODE_CACHE:
            _WORKING_DECODE_MODE.popitem(last=False)


class _PyAVContainerPool:
    """Thread-safe checkout/checkin LRU pool of open PyAV containers for instant <30ms proxy play."""

    def __init__(self, max_entries: int = 8) -> None:
        self._max_entries = max(2, int(max_entries))
        self._lock = threading.Lock()
        self._idle: collections.OrderedDict[str, list[Any]] = collections.OrderedDict()
        self._evicted: set[str] = set()

    @staticmethod
    def _norm(path: str | Path) -> str:
        try:
            return str(Path(path).resolve())
        except Exception:
            return str(path)

    def checkout(self, path: str | Path, configure_video: bool = False) -> Any:
        key = self._norm(path)
        with self._lock:
            self._evicted.discard(key)
            bucket = self._idle.get(key)
            if bucket:
                container = bucket.pop()
                if not bucket:
                    self._idle.pop(key, None)
                else:
                    self._idle.move_to_end(key)
                return container
        container = av.open(str(path))
        if configure_video and container.streams.video:
            try:
                container.streams.video[0].thread_type = "AUTO"
            except Exception:
                pass
        return container

    def checkin(self, path: str | Path, container: Any) -> None:
        if container is None:
            return
        key = self._norm(path)
        to_close: list[Any] = []
        with self._lock:
            if key in self._evicted or not Path(key).is_file():
                to_close.append(container)
            else:
                bucket = self._idle.get(key)
                if bucket is None:
                    bucket = []
                    self._idle[key] = bucket
                if len(bucket) >= 2:
                    to_close.append(container)
                else:
                    bucket.append(container)
                    self._idle.move_to_end(key)
                total = sum(len(b) for b in self._idle.values())
                while total > self._max_entries and self._idle:
                    oldest_key, oldest_bucket = next(iter(self._idle.items()))
                    to_close.append(oldest_bucket.pop(0))
                    total -= 1
                    if not oldest_bucket:
                        self._idle.pop(oldest_key, None)
        for c in to_close:
            try:
                c.close()
            except Exception:
                pass

    def evict(self, path: str | Path) -> None:
        key = self._norm(path)
        to_close: list[Any] = []
        with self._lock:
            self._evicted.add(key)
            bucket = self._idle.pop(key, None)
            if bucket:
                to_close.extend(bucket)
        for c in to_close:
            try:
                c.close()
            except Exception:
                pass

    def clear(self) -> None:
        to_close: list[Any] = []
        with self._lock:
            for bucket in self._idle.values():
                to_close.extend(bucket)
            self._idle.clear()
            self._evicted.clear()
        for c in to_close:
            try:
                c.close()
            except Exception:
                pass


_PROXY_VIDEO_POOL = _PyAVContainerPool(max_entries=8)
_PROXY_AUDIO_POOL = _PyAVContainerPool(max_entries=8)


def clear_proxy_reader_pool() -> None:
    """Close and release all cached persistent PyAV proxy video & audio readers."""
    _PROXY_VIDEO_POOL.clear()
    _PROXY_AUDIO_POOL.clear()


_PROCESS_SUSPEND_RESUME: int = 0x0800


def _win_suspend_resume_pid(pid: int, suspend: bool) -> bool:
    """Suspend or resume a Windows process in <0.1ms via ntdll NtSuspendProcess/NtResumeProcess."""
    if sys.platform != "win32" or pid <= 0:
        return False
    handle = None
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        ntdll = ctypes.windll.ntdll  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(_PROCESS_SUSPEND_RESUME, False, int(pid))
        if not handle:
            return False
        fn = ntdll.NtSuspendProcess if suspend else ntdll.NtResumeProcess
        status = int(fn(handle))
        return status == 0
    except Exception:
        return False
    finally:
        if handle:
            try:
                ctypes.windll.kernel32.CloseHandle(handle)  # type: ignore[attr-defined]
            except Exception:
                pass


class ProxyProcessController:
    """Thread-safe non-blocking pause/resume controller for background proxy FFmpeg subprocesses."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._procs: set[subprocess.Popen[Any]] = set()
        self._suspended_pids: set[int] = set()
        self._paused: bool = False
        self._resume_event = threading.Event()
        self._resume_event.set()

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def active_count(self) -> int:
        with self._lock:
            return sum(1 for p in self._procs if p.poll() is None)

    def register(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._procs.add(proc)
            if self._paused and proc.poll() is None:
                pid = int(getattr(proc, "pid", 0) or 0)
                if pid > 0 and pid not in self._suspended_pids:
                    if _win_suspend_resume_pid(pid, suspend=True):
                        self._suspended_pids.add(pid)

    def unregister(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._procs.discard(proc)
            pid = int(getattr(proc, "pid", 0) or 0)
            self._suspended_pids.discard(pid)

    def pause(self) -> bool:
        """Freeze all active proxy FFmpeg processes in <1ms without killing progress."""
        with self._lock:
            self._paused = True
            self._resume_event.clear()
            ok = False
            for proc in list(self._procs):
                if proc.poll() is not None:
                    self._procs.discard(proc)
                    continue
                pid = int(getattr(proc, "pid", 0) or 0)
                if pid > 0:
                    if pid in self._suspended_pids:
                        ok = True
                    elif _win_suspend_resume_pid(pid, suspend=True):
                        self._suspended_pids.add(pid)
                        ok = True
            return ok or self._paused

    def resume(self) -> bool:
        """Resume all suspended proxy FFmpeg processes in <1ms from exact paused point."""
        with self._lock:
            resumed_any = False
            for proc in list(self._procs):
                pid = int(getattr(proc, "pid", 0) or 0)
                if pid in self._suspended_pids:
                    if _win_suspend_resume_pid(pid, suspend=False):
                        resumed_any = True
                    self._suspended_pids.discard(pid)
            for pid in list(self._suspended_pids):
                _win_suspend_resume_pid(pid, suspend=False)
                self._suspended_pids.discard(pid)
            self._paused = False
            self._resume_event.set()
            return resumed_any or True

    def resume_all_for_cancel(self) -> None:
        """Always resume any suspended processes prior to termination so zero zombies remain."""
        self.resume()

    def wait_if_paused(self, cancel_event: threading.Event | None = None) -> bool:
        """Block worker between chunks while paused; return False if cancelled."""
        while not self._resume_event.is_set():
            if cancel_event is not None and cancel_event.is_set():
                return False
            self._resume_event.wait(timeout=0.05)
        return not (cancel_event is not None and cancel_event.is_set())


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


def _async_reap_proc(
    proc: subprocess.Popen[bytes] | None,
    threads: Sequence[threading.Thread | None] = (),
    wait_timeout: float = 0.5,
    on_done: Callable[[], None] | None = None,
) -> None:
    """Signal FFmpeg to stop immediately without blocking UI, reaping process & threads on a daemon thread."""
    if proc is not None:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    alive_threads = [t for t in threads if t is not None and t.is_alive()]
    if proc is None and not alive_threads:
        if on_done is not None:
            try:
                on_done()
            except Exception:
                pass
        return

    def _reaper() -> None:
        if proc is not None and proc.poll() is None:
            try:
                proc.wait(timeout=wait_timeout)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
        for t in alive_threads:
            try:
                t.join(timeout=1.5)
            except Exception:
                pass
        if on_done is not None:
            try:
                on_done()
            except Exception:
                pass

    threading.Thread(target=_reaper, daemon=True).start()


def cleanup_preview_proxy(path: str | Path | None) -> None:
    """Evict pooled PyAV handles and safely delete a generated preview proxy file if it exists."""
    if not path:
        return
    _PROXY_VIDEO_POOL.evict(path)
    _PROXY_AUDIO_POOL.evict(path)
    try:
        p = Path(path)
        if p.is_file():
            p.unlink(missing_ok=True)
    except Exception:
        pass


def _sanitize_proxy_stem(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return (cleaned[:40] or "video")


DEFAULT_PROXY_PAD_SEC: float = 2.5
DEFAULT_PROXY_FULL_COVERAGE_RATIO: float = 0.80
DEFAULT_PROXY_CHUNK_SEC: float = 15.0
DEFAULT_PROXY_CHUNK_SPLIT_THRESHOLD_SEC: float = 20.0
_BELOW_NORMAL_PRIORITY_CLASS: int = 0x00004000


def split_proxy_ranges_into_chunks(
    ranges: Sequence[tuple[float, float]],
    chunk_sec: float = DEFAULT_PROXY_CHUNK_SEC,
    split_threshold_sec: float = DEFAULT_PROXY_CHUNK_SPLIT_THRESHOLD_SEC,
) -> list[tuple[float, float]]:
    """Split long proxy spans (> split_threshold_sec) into contiguous ~chunk_sec short spans."""
    target_chunk = max(5.0, float(chunk_sec))
    threshold = max(target_chunk, float(split_threshold_sec))
    chunks: list[tuple[float, float]] = []
    for raw_s, raw_e in ranges:
        s = max(0.0, float(raw_s))
        e = max(s, float(raw_e))
        dur = e - s
        if dur < 0.10:
            continue
        if dur <= threshold:
            chunks.append((round(s, 3), round(e, 3)))
            continue
        n = max(2, int(round(dur / target_chunk)))
        step = dur / float(n)
        for i in range(n):
            c_s = s if i == 0 else round(s + i * step, 3)
            c_e = e if i == (n - 1) else round(s + (i + 1) * step, 3)
            if c_e - c_s >= 0.10:
                chunks.append((c_s, c_e))
    return chunks


def _background_proc_kwargs() -> dict[str, Any]:
    """Subprocess kwargs hiding console window and lowering CPU priority on Windows."""
    kw = dict(subprocess_no_window_kwargs())
    if sys.platform == "win32":
        kw["creationflags"] = int(kw.get("creationflags", 0)) | _BELOW_NORMAL_PRIORITY_CLASS
    return kw


def _proxy_cpu_threads(parallel_workers: int = 1) -> int:
    """Choose balanced FFmpeg CPU decode/filter threads for background proxy generation."""
    cpus = os.cpu_count() or 4
    if parallel_workers >= 2:
        return max(2, min(10, cpus // 2))
    return max(2, min(16, max(8, cpus - 2)))


@dataclass
class ProxySpan:
    """One generated 720p proxy file mapped cleanly back to source timeline PTS."""

    src_start: float
    src_end: float
    proxy_path: str
    is_full: bool = False
    baked_sdr: bool = True
    has_audio: bool = False

    @property
    def duration_sec(self) -> float:
        return max(0.0, float(self.src_end) - float(self.src_start))


class ProxyCoverageMap:
    """Maps source timeline timestamps to full-video or segment-buffered 720p proxy files."""

    def __init__(self, spans: Sequence[ProxySpan] = (), is_full: bool = False) -> None:
        self.spans: list[ProxySpan] = sorted(
            [s for s in spans if s.proxy_path], key=lambda s: (s.src_start, s.src_end)
        )
        self.is_full: bool = bool(is_full) or (
            len(self.spans) == 1 and bool(self.spans[0].is_full)
        )

    @classmethod
    def from_single_file(
        cls,
        proxy_path: str | Path,
        duration_sec: float,
        source_start_offset: float = 0.0,
        baked_sdr: bool = True,
        has_audio: bool = False,
    ) -> ProxyCoverageMap:
        off = float(source_start_offset or 0.0)
        end = max(off, off + max(0.0, float(duration_sec or 0.0)))
        return cls(
            spans=[
                ProxySpan(
                    src_start=off,
                    src_end=end,
                    proxy_path=str(proxy_path),
                    is_full=True,
                    baked_sdr=bool(baked_sdr),
                    has_audio=bool(has_audio),
                )
            ],
            is_full=True,
        )

    def add_span(self, span: ProxySpan) -> None:
        """Insert or replace a completed span in sorted timeline order."""
        if not span.proxy_path:
            return
        self.spans = [
            s
            for s in self.spans
            if s.proxy_path != span.proxy_path
            and not (abs(s.src_start - span.src_start) < 0.05 and abs(s.src_end - span.src_end) < 0.05)
        ]
        self.spans.append(span)
        self.spans.sort(key=lambda s: (s.src_start, s.src_end))

    def contiguous_chain_from(self, pts: float, margin: float = 0.05) -> list[ProxySpan]:
        """Return ordered contiguous proxy spans starting from the span covering pts."""
        first = self.resolve(pts, margin=margin)
        if first is None:
            return []
        if self.is_full and len(self.spans) == 1:
            return [first]
        chain: list[ProxySpan] = [first]
        try:
            start_idx = self.spans.index(first)
        except ValueError:
            return chain
        cur_end = float(first.src_end)
        for sp in self.spans[start_idx + 1 :]:
            if float(sp.src_start) <= cur_end + 0.15 and Path(sp.proxy_path).is_file():
                chain.append(sp)
                cur_end = max(cur_end, float(sp.src_end))
            else:
                break
        return chain

    def __bool__(self) -> bool:
        return bool(self.spans)

    @property
    def primary_path(self) -> str | None:
        return self.spans[0].proxy_path if self.spans else None

    @property
    def baked_sdr(self) -> bool:
        return bool(self.spans[0].baked_sdr) if self.spans else True

    def all_paths(self) -> list[str]:
        seen: list[str] = []
        for s in self.spans:
            if s.proxy_path and s.proxy_path not in seen:
                seen.append(s.proxy_path)
        return seen

    def resolve(self, pts: float, margin: float = 0.05) -> ProxySpan | None:
        """Return the proxy span covering source timestamp pts, or None to fall back to source."""
        if not self.spans:
            return None
        if self.is_full and len(self.spans) == 1:
            sp = self.spans[0]
            return sp if Path(sp.proxy_path).is_file() else None
        t = float(pts)
        m = max(0.0, float(margin))
        for sp in self.spans:
            if sp.src_start - m <= t <= sp.src_end + m:
                if Path(sp.proxy_path).is_file():
                    return sp
        return None

    def covers_ranges(
        self,
        ranges: Sequence[tuple[float, float]],
        tol: float = 0.15,
    ) -> bool:
        """Return True if every requested (start, end) range is covered by existing proxy spans."""
        if not self.spans:
            return False
        if self.is_full:
            return all(Path(s.proxy_path).is_file() for s in self.spans)
        for rs, re_t in ranges:
            # Support coverage across contiguous 15s sub-chunks as well as single spans
            pos = float(rs)
            target_end = float(re_t) - tol
            progressed = True
            while pos < target_end and progressed:
                progressed = False
                for sp in self.spans:
                    if (
                        sp.src_start <= pos + tol
                        and sp.src_end > pos + 1e-4
                        and Path(sp.proxy_path).is_file()
                    ):
                        pos = float(sp.src_end)
                        progressed = True
                        break
            if pos < target_end:
                return False
        return True

    def find_reusable_span(
        self,
        src_start: float,
        src_end: float,
        baked_sdr: bool,
        tol: float = 0.10,
        require_audio: bool = False,
    ) -> ProxySpan | None:
        """Find an existing valid span matching/covering [src_start, src_end] with matching HDR bake."""
        for sp in self.spans:
            if (
                bool(sp.baked_sdr) == bool(baked_sdr)
                and (not require_audio or bool(sp.has_audio))
                and not sp.is_full
                and sp.src_start <= float(src_start) + tol
                and sp.src_end >= float(src_end) - tol
                and Path(sp.proxy_path).is_file()
            ):
                return sp
        return None

    def cleanup(self) -> None:
        for p in self.all_paths():
            cleanup_preview_proxy(p)
        self.spans.clear()
        self.is_full = False


def compute_proxy_target_ranges(
    segment_plan: Any,
    total_duration: float,
    pad_sec: float = DEFAULT_PROXY_PAD_SEC,
    full_coverage_ratio: float = DEFAULT_PROXY_FULL_COVERAGE_RATIO,
) -> list[tuple[float, float]] | None:
    """Compute buffered kept-segment ranges for fast proxy generation, or None for full-video proxy.

    Returns None when no trim is active or when buffered kept ranges cover >= full_coverage_ratio
    of the source video (where a single full-video proxy is cleaner and nearly as fast).
    """
    dur = max(0.0, float(total_duration or 0.0))
    if segment_plan is None or dur <= 0.1:
        return None
    if hasattr(segment_plan, "is_full_single_segment") and segment_plan.is_full_single_segment():
        return None
    raw_ranges = (
        segment_plan.enabled_ranges()
        if hasattr(segment_plan, "enabled_ranges")
        else []
    )
    if not raw_ranges:
        return None

    pad = max(0.0, float(pad_sec))
    expanded: list[tuple[float, float]] = []
    for s, e in raw_ranges:
        lo = max(0.0, float(s) - pad)
        hi = min(dur, float(e) + pad)
        if hi - lo >= 0.10:
            expanded.append((lo, hi))
    if not expanded:
        return None

    expanded.sort(key=lambda r: (r[0], r[1]))
    merged: list[tuple[float, float]] = [expanded[0]]
    for lo, hi in expanded[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + 0.5:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))

    covered_sec = sum(hi - lo for lo, hi in merged)
    if covered_sec >= dur * max(0.1, min(1.0, float(full_coverage_ratio))):
        return None
    return [(round(lo, 3), round(hi, 3)) for lo, hi in merged]


def auto_proxy_reason(meta: VideoMetadata | None) -> str | None:
    """Return trigger reason code if source footage warrants background Auto Proxy, else None.

    Trigger thresholds:
      - '4k60': 4K+ (>=3600px) at >=48fps
      - 'high_bitrate': video/container bitrate > 80 Mbps
      - '4k_10bit_422': 4K+ 10-bit 4:2:2 / non-NVDEC stream
      - '4k_10bit_hdr': 4K+ 10-bit HDR (PQ / HLG)
    """
    if meta is None:
        return None
    max_dim = max(int(getattr(meta, "width", 0) or 0), int(getattr(meta, "height", 0) or 0))
    is_4k = max_dim >= 3600
    fps = float(getattr(meta, "fps", 0.0) or 0.0)
    if is_4k and fps >= 48.0:
        return "4k60"

    br_bps = getattr(meta, "video_bitrate_bps", None) or getattr(meta, "container_bitrate_bps", None)
    if (not br_bps or br_bps <= 0):
        fsize = getattr(meta, "file_size_bytes", None)
        dur = float(getattr(meta, "duration", 0.0) or 0.0)
        if fsize and dur > 0.1:
            br_bps = int(round((float(fsize) * 8.0) / dur))
    br_mbps = (float(br_bps) / 1_000_000.0) if br_bps and br_bps > 0 else 0.0
    if br_mbps > 80.0:
        return "high_bitrate"

    if is_4k and meta.is_10bit_source():
        pf = (getattr(meta, "pix_fmt", None) or "").strip().lower()
        if "422" in pf or "p210" in pf or not meta.supports_cuda_hwdecode():
            return "4k_10bit_422"
        if meta.is_hdr_source():
            return "4k_10bit_hdr"

    return None


def should_auto_generate_proxy(meta: VideoMetadata | None) -> bool:
    """Return True when source footage meets heavy-footage Auto Background Proxy thresholds."""
    return auto_proxy_reason(meta) is not None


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
    hdr_tonemap: bool = True,
    start_sec: float | None = None,
    end_sec: float | None = None,
    low_priority: bool = True,
    include_audio: bool = False,
    process_controller: ProxyProcessController | None = None,
    parallel_workers: int = 1,
) -> Path:
    """Generate a lightweight 720p 8-bit short-GOP H.264 proxy for fast playback & scrubbing.

    Optionally trims to [start_sec, end_sec] using hybrid accurate seek + setpts=PTS-STARTPTS
    so segment-buffered proxy files map linearly to source PTS (proxy_pts = src_pts - start_sec).
    For HDR (PQ/HLG) sources when hdr_tonemap=True, prefers Vulkan libplacebo GPU downscale +
    static-peak Hable GLSL shader + NVENC (3.5x-4.0x faster than zscale), falling back cleanly.
    When include_audio=True and source has audio (Scheme 1A), muxes audio into the .mp4 proxy
    (-c:a copy if already AAC, else aac 192k 48kHz stereo) for <100ms PyAV instant playback.
    All subprocesses run with CREATE_NO_WINDOW (and BELOW_NORMAL priority when low_priority=True).
    """
    ff = find_ffmpeg(ffmpeg_path)
    if not ff:
        raise RuntimeError("FFmpeg is required to generate a preview proxy.")

    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source video not found: {src}")

    pw, ph = compute_proxy_size(meta.width, meta.height, max(256, int(proxy_max_dim)))
    gop = max(1, int(gop_size))
    is_ranged = start_sec is not None and end_sec is not None and float(end_sec) > float(start_sec) + 0.05
    clip_start = max(0.0, float(start_sec)) if is_ranged else 0.0
    clip_end = float(end_sec) if is_ranged else max(0.1, float(meta.duration or 0.0))
    clip_dur = max(0.1, clip_end - clip_start) if is_ranged else max(0.1, float(meta.duration or 0.0))

    if output_path is None:
        range_tag = f"|{clip_start:.3f}-{clip_end:.3f}" if is_ranged else "|full"
        digest = hashlib.sha1(
            f"{src.resolve()}|{time.time_ns()}|{pw}x{ph}|g{gop}{range_tag}".encode("utf-8", errors="ignore")
        ).hexdigest()[:8]
        suffix_tag = f"_{int(round(clip_start))}s_{int(round(clip_end))}s" if is_ranged else ""
        out_path = get_preview_proxy_dir() / f"proxy_{_sanitize_proxy_stem(src.stem)}{suffix_tag}_{digest}.mp4"
    else:
        out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".tmp.mp4")

    # Scheme 1A audio muxing: copy AAC directly, transcode non-AAC (e.g. Opus/PCM) to AAC 192k
    mux_audio = bool(include_audio and getattr(meta, "has_audio", False))
    if mux_audio:
        src_acodec = (getattr(meta, "audio_codec", None) or "").strip().lower()
        if src_acodec == "aac":
            audio_args = [
                "-map", "0:v:0",
                "-map", "0:a:0?",
                "-c:a", "copy",
                "-avoid_negative_ts", "make_zero",
            ]
        else:
            audio_args = [
                "-map", "0:v:0",
                "-map", "0:a:0?",
                "-c:a", "aac",
                "-b:a", "192k",
                "-ac", "2",
                "-ar", "48000",
                "-avoid_negative_ts", "make_zero",
            ]
    else:
        audio_args = ["-an"]

    # (tier_name, input_args, vf_expr, enc_args)
    candidates: list[tuple[str, list[str], str, list[str]]] = []
    use_hdr_bake = bool(hdr_tonemap and meta.is_hdr_source())
    nvenc_base = [
        "-c:v", "h264_nvenc",
        "-preset", "p1",
        "-tune", "ll",
        "-rc", "constqp",
        "-qp", "24",
        "-g", str(gop),
        "-bf", "0",
    ]
    if use_hdr_bake:
        sdr_tags = [
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-colorspace", "bt709",
            "-color_range", "tv",
        ]
        vf_zscale = (
            build_ffmpeg_hdr_tonemap_vf(meta.color, pw, ph, mode="zscale")
            + ",setpts=PTS-STARTPTS"
        )
        # Priority: CPU decode + Vulkan libplacebo GPU scale/GLSL static-Hable + NVENC (~3.5x-4.0x)
        # -> CPU zscale + NVENC -> CPU zscale + libx264 (zero peak pumping, exact PQ/HLG parity).
        if prefer_nvenc:
            vk_dev = probe_vulkan_placebo_device(ff)
            if vk_dev is not None:
                try:
                    vf_vk = (
                        build_ffmpeg_hdr_libplacebo_vf(meta.color, pw, ph)
                        + ",setpts=PTS-STARTPTS"
                    )
                    candidates.append(
                        (
                            "hdr_cpu_vulkan_libplacebo_nvenc",
                            ["-init_hw_device", f"vulkan=vk:{vk_dev}", "-filter_hw_device", "vk"],
                            vf_vk,
                            [*nvenc_base, *sdr_tags],
                        )
                    )
                except Exception as exc:
                    logger.debug("[PreviewProxy] Vulkan libplacebo filter setup skipped: %s", exc)
            candidates.append(
                (
                    "hdr_cpu_zscale_nvenc",
                    [],
                    vf_zscale,
                    [*nvenc_base, "-pix_fmt", "yuv420p", *sdr_tags],
                )
            )
            ocl_dev = probe_opencl_tonemap_device(ff)
            if ocl_dev:
                vf_ocl = (
                    build_ffmpeg_hdr_tonemap_vf(meta.color, pw, ph, mode="opencl")
                    + ",setpts=PTS-STARTPTS"
                )
                candidates.append(
                    (
                        "hdr_opencl_nvenc",
                        ["-init_hw_device", f"opencl=ocl:{ocl_dev}", "-filter_hw_device", "ocl"],
                        vf_ocl,
                        [*nvenc_base, *sdr_tags],
                    )
                )
        candidates.append(
            (
                "hdr_zscale_libx264",
                [],
                vf_zscale,
                [
                    "-c:v", "libx264",
                    "-preset", "ultrafast",
                    "-crf", "23",
                    "-g", str(gop),
                    "-bf", "0",
                    "-pix_fmt", "yuv420p",
                    *sdr_tags,
                ],
            )
        )
    else:
        if prefer_nvenc:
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

    duration = max(0.1, float(clip_dur))
    last_err = ""
    proc_kwargs = _background_proc_kwargs() if low_priority else subprocess_no_window_kwargs()
    thread_args = (
        ["-threads", str(_proxy_cpu_threads(parallel_workers=parallel_workers))]
        if low_priority
        else []
    )

    for tier_name, input_args, vf_expr, enc_args in candidates:
        if process_controller is not None:
            if not process_controller.wait_if_paused(cancel_event):
                cleanup_preview_proxy(tmp_out)
                raise InterruptedError("Preview proxy generation cancelled.")
        if cancel_event is not None and cancel_event.is_set():
            cleanup_preview_proxy(tmp_out)
            raise InterruptedError("Preview proxy generation cancelled.")

        cleanup_preview_proxy(tmp_out)
        t_tier0 = time.perf_counter()
        cmd: list[str] = [
            ff,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            *thread_args,
            *input_args,
        ]
        if is_ranged:
            if clip_start > 1.5:
                cmd.extend(["-ss", f"{clip_start - 0.8:.6f}", "-i", str(src), "-ss", "0.800000"])
            elif clip_start > 1e-4:
                cmd.extend(["-i", str(src), "-ss", f"{clip_start:.6f}"])
            else:
                cmd.extend(["-i", str(src)])
            cmd.extend(["-t", f"{clip_dur:.6f}"])
        else:
            cmd.extend(["-i", str(src)])

        cmd.extend(
            [
                "-vf",
                vf_expr,
                "-fps_mode",
                "passthrough",
                *audio_args,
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
        )

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=1,
                text=True,
                encoding="utf-8",
                errors="replace",
                **proc_kwargs,
            )
        except Exception as exc:
            last_err = f"{tier_name}: {exc}"
            continue

        if process_controller is not None:
            process_controller.register(proc)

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
                    if process_controller is not None:
                        process_controller.resume_all_for_cancel()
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
                        if process_controller is not None:
                            process_controller.resume_all_for_cancel()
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
            if process_controller is not None:
                process_controller.resume_all_for_cancel()
            _terminate_proc(proc, wait_timeout=0.5)
            rc = -1
            last_err = f"{tier_name}: {exc}"
        finally:
            done_evt.set()
            if process_controller is not None:
                process_controller.unregister(proc)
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
                "[PreviewProxy] Generated %s (%dx%d, g=%d, bf=0, audio=%s, tier=%s) in %.2fs",
                out_path.name,
                pw,
                ph,
                gop,
                mux_audio,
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


def generate_segmented_preview_proxy(
    source_path: str | Path,
    meta: VideoMetadata,
    target_ranges: Sequence[tuple[float, float]] | None = None,
    existing_map: ProxyCoverageMap | None = None,
    proxy_max_dim: int = 1280,
    prefer_nvenc: bool = True,
    progress_callback: Callable[[int], None] | None = None,
    cancel_event: threading.Event | None = None,
    ffmpeg_path: str | None = None,
    gop_size: int = 15,
    hdr_tonemap: bool = True,
    low_priority: bool = True,
    partial_spans_out: list[ProxySpan] | None = None,
    include_audio: bool = True,
    chunk_sec: float = DEFAULT_PROXY_CHUNK_SEC,
    split_threshold_sec: float = DEFAULT_PROXY_CHUNK_SPLIT_THRESHOLD_SEC,
    span_completed_callback: Callable[[ProxySpan], None] | None = None,
    process_controller: ProxyProcessController | None = None,
) -> ProxyCoverageMap:
    """Generate full-video or segment-buffered proxies with 15s chunking, 2-way Vulkan HDR
    parallelism, incremental span_completed emission, and non-blocking pause/resume support.

    Reuses already-completed spans from existing_map when resuming or rebuilding after trim edits.
    """
    src_offset = float(getattr(meta, "video_start_time", 0.0) or 0.0)
    src_dur = max(0.0, float(meta.duration or 0.0))
    span_has_audio = bool(include_audio and getattr(meta, "has_audio", False))
    is_full_mode = not target_ranges

    if is_full_mode and src_dur <= float(split_threshold_sec):
        out_path = generate_preview_proxy(
            source_path=source_path,
            meta=meta,
            proxy_max_dim=proxy_max_dim,
            prefer_nvenc=prefer_nvenc,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            ffmpeg_path=ffmpeg_path,
            gop_size=gop_size,
            hdr_tonemap=hdr_tonemap,
            low_priority=low_priority,
            include_audio=include_audio,
            process_controller=process_controller,
        )
        pmap = ProxyCoverageMap.from_single_file(
            proxy_path=out_path,
            duration_sec=src_dur,
            source_start_offset=src_offset,
            baked_sdr=bool(hdr_tonemap),
            has_audio=span_has_audio,
        )
        if pmap.spans:
            if partial_spans_out is not None and pmap.spans[0] not in partial_spans_out:
                partial_spans_out.append(pmap.spans[0])
            if span_completed_callback is not None:
                try:
                    span_completed_callback(pmap.spans[0])
                except Exception:
                    pass
        return pmap

    if is_full_mode:
        clean_ranges = [(src_offset, src_offset + src_dur)]
    else:
        clean_ranges = [
            (max(0.0, float(s)), max(0.0, float(e)))
            for s, e in (target_ranges or ())
            if float(e) - float(s) >= 0.10
        ]
        if not clean_ranges:
            return generate_segmented_preview_proxy(
                source_path=source_path,
                meta=meta,
                target_ranges=None,
                existing_map=existing_map,
                proxy_max_dim=proxy_max_dim,
                prefer_nvenc=prefer_nvenc,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
                ffmpeg_path=ffmpeg_path,
                gop_size=gop_size,
                hdr_tonemap=hdr_tonemap,
                low_priority=low_priority,
                partial_spans_out=partial_spans_out,
                include_audio=include_audio,
                chunk_sec=chunk_sec,
                split_threshold_sec=split_threshold_sec,
                span_completed_callback=span_completed_callback,
                process_controller=process_controller,
            )

    # Enable 2-way parallel encoding for >=2 chunks on >=8-core CPU with Vulkan HDR placebo
    use_hdr_bake = bool(hdr_tonemap and meta.is_hdr_source())
    ff_exe = find_ffmpeg(ffmpeg_path)
    vk_parallel_ok = bool(
        use_hdr_bake
        and prefer_nvenc
        and ff_exe
        and probe_vulkan_placebo_device(ff_exe) is not None
    )
    can_parallel = bool((os.cpu_count() or 4) >= 8 and vk_parallel_ok)

    # When 2-way Vulkan parallel is active and a single long range would produce 3 odd chunks
    # (leaving 1 worker idle on the tail chunk), balance evenly into 4 chunks (~12.5s each)
    # so both workers finish together for maximum ~3.5x-4.0x throughput.
    if (
        can_parallel
        and len(clean_ranges) == 1
        and existing_map is None
    ):
        rs0, re0 = clean_ranges[0]
        if (re0 - rs0) > float(split_threshold_sec):
            raw_n = max(2, int(round((re0 - rs0) / max(5.0, float(chunk_sec)))))
            if raw_n == 3:
                step4 = (re0 - rs0) / 4.0
                chunk_ranges = [
                    (
                        rs0 if i == 0 else round(rs0 + i * step4, 3),
                        re0 if i == 3 else round(rs0 + (i + 1) * step4, 3),
                    )
                    for i in range(4)
                ]
            else:
                chunk_ranges = split_proxy_ranges_into_chunks(
                    clean_ranges,
                    chunk_sec=chunk_sec,
                    split_threshold_sec=split_threshold_sec,
                )
        else:
            chunk_ranges = clean_ranges
    else:
        chunk_ranges = split_proxy_ranges_into_chunks(
            clean_ranges,
            chunk_sec=chunk_sec,
            split_threshold_sec=split_threshold_sec,
        )
    if not chunk_ranges:
        chunk_ranges = clean_ranges

    total_span_dur = max(0.1, sum(e - s for s, e in chunk_ranges))
    chunk_durs = [max(0.1, e - s) for s, e in chunk_ranges]
    chunk_pcts: list[float] = [0.0] * len(chunk_ranges)
    spans_by_idx: dict[int, ProxySpan] = {}
    pending_indices: list[int] = []
    prog_lock = threading.Lock()
    last_overall = -1

    def _emit_overall_progress() -> None:
        nonlocal last_overall
        if progress_callback is None:
            return
        with prog_lock:
            done_weighted = sum(
                chunk_durs[i] * (max(0.0, min(100.0, chunk_pcts[i])) / 100.0)
                for i in range(len(chunk_ranges))
            )
            pct = int(min(99, max(0, round(100.0 * done_weighted / total_span_dur))))
            if pct > last_overall:
                last_overall = pct
                progress_callback(pct)

    for idx, (rs, re_t) in enumerate(chunk_ranges):
        reusable = (
            existing_map.find_reusable_span(
                rs,
                re_t,
                baked_sdr=bool(hdr_tonemap),
                require_audio=span_has_audio,
            )
            if existing_map is not None
            else None
        )
        if reusable is not None:
            spans_by_idx[idx] = reusable
            chunk_pcts[idx] = 100.0
            if partial_spans_out is not None and reusable not in partial_spans_out:
                partial_spans_out.append(reusable)
            if span_completed_callback is not None:
                try:
                    span_completed_callback(reusable)
                except Exception:
                    pass
        else:
            pending_indices.append(idx)

    _emit_overall_progress()

    max_workers = 2 if (len(pending_indices) >= 2 and can_parallel) else 1

    def _run_chunk(chunk_idx: int) -> ProxySpan:
        if process_controller is not None:
            if not process_controller.wait_if_paused(cancel_event):
                raise InterruptedError("Preview proxy generation cancelled.")
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Preview proxy generation cancelled.")
        rs, re_t = chunk_ranges[chunk_idx]

        def _chunk_prog(seg_pct: int) -> None:
            with prog_lock:
                chunk_pcts[chunk_idx] = float(max(0, min(100, int(seg_pct))))
            _emit_overall_progress()

        out_path = generate_preview_proxy(
            source_path=source_path,
            meta=meta,
            proxy_max_dim=proxy_max_dim,
            prefer_nvenc=prefer_nvenc,
            progress_callback=_chunk_prog,
            cancel_event=cancel_event,
            ffmpeg_path=ff_exe,
            gop_size=gop_size,
            hdr_tonemap=hdr_tonemap,
            start_sec=rs,
            end_sec=re_t,
            low_priority=low_priority,
            include_audio=include_audio,
            process_controller=process_controller,
            parallel_workers=max_workers,
        )
        span = ProxySpan(
            src_start=rs,
            src_end=re_t,
            proxy_path=str(out_path),
            is_full=False,
            baked_sdr=bool(hdr_tonemap),
            has_audio=span_has_audio,
        )
        with prog_lock:
            chunk_pcts[chunk_idx] = 100.0
            spans_by_idx[chunk_idx] = span
            if partial_spans_out is not None and span not in partial_spans_out:
                partial_spans_out.append(span)
        _emit_overall_progress()
        if span_completed_callback is not None:
            try:
                span_completed_callback(span)
            except Exception:
                pass
        return span

    if max_workers == 1:
        for idx in pending_indices:
            _run_chunk(idx)
    else:
        first_err: BaseException | None = None
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_chunk, idx) for idx in pending_indices]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    fut.result()
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
                    if cancel_event is not None and not cancel_event.is_set():
                        # Let sibling worker finish cleanly or abort on real cancel
                        if isinstance(exc, InterruptedError):
                            cancel_event.set()
        if first_err is not None:
            raise first_err

    spans = [spans_by_idx[i] for i in range(len(chunk_ranges)) if i in spans_by_idx]
    if progress_callback is not None:
        progress_callback(100)
    return ProxyCoverageMap(spans=spans, is_full=is_full_mode)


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
        self._source_meta: VideoMetadata | None = None
        self._proxy_path: str | None = None
        self._proxy_map: ProxyCoverageMap | None = None
        self._proxy_enabled: bool = False
        self._source_start_offset: float = 0.0
        self._hdr_tonemap: bool = True
        self._proxy_baked_sdr: bool = True
        # (generation, frame_idx, target_pts, high_res)
        self._pending: tuple[int, int, float, bool] | None = None
        # Low-priority background warmup queue: (generation, frame_idx, target_pts)
        self._warmup_queue: collections.deque[tuple[int, int, float]] = collections.deque()

        self.decode_count: int = 0
        self.warmup_decode_count: int = 0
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
        source_meta: VideoMetadata | None = None,
        hdr_tonemap: bool = True,
        proxy_baked_sdr: bool = True,
        precomputed_meta: VideoMetadata | None = None,
    ) -> int:
        resolved_meta = source_meta if source_meta is not None else precomputed_meta
        with self._cond:
            self._source_path = str(source_path) if source_path else None
            self._source_meta = resolved_meta
            self._proxy_path = str(proxy_path) if proxy_path else None
            self._proxy_map = (
                ProxyCoverageMap.from_single_file(
                    self._proxy_path,
                    duration_sec=float(resolved_meta.duration if resolved_meta is not None else 0.0),
                    source_start_offset=float(source_start_offset or 0.0),
                    baked_sdr=bool(proxy_baked_sdr),
                )
                if self._proxy_path
                else None
            )
            self._proxy_enabled = bool(proxy_enabled and self._proxy_path)
            self._source_start_offset = float(source_start_offset or 0.0)
            self._hdr_tonemap = bool(hdr_tonemap)
            self._proxy_baked_sdr = bool(proxy_baked_sdr)
            self._pending = None
            self._warmup_queue.clear()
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
        proxy_baked_sdr: bool = True,
    ) -> int:
        with self._cond:
            self._proxy_path = str(proxy_path) if proxy_path else None
            dur = float(self._source_meta.duration if self._source_meta is not None else 0.0)
            self._proxy_map = (
                ProxyCoverageMap.from_single_file(
                    self._proxy_path,
                    duration_sec=dur,
                    source_start_offset=float(source_start_offset or 0.0),
                    baked_sdr=bool(proxy_baked_sdr),
                )
                if self._proxy_path
                else None
            )
            self._proxy_enabled = bool(enabled and self._proxy_path)
            self._source_start_offset = float(source_start_offset or 0.0)
            self._proxy_baked_sdr = bool(proxy_baked_sdr)
            self._pending = None
            self._warmup_queue.clear()
            self._force_reopen = True
            self._generation += 1
            self._config_ver += 1
            self._cond.notify_all()
            return self._generation

    def set_proxy_map(
        self,
        proxy_map: ProxyCoverageMap | None,
        enabled: bool,
    ) -> int:
        """Configure full-video or segment-buffered ProxyCoverageMap for timeline scrubbing."""
        with self._cond:
            self._proxy_map = proxy_map if (proxy_map is not None and bool(proxy_map)) else None
            self._proxy_path = self._proxy_map.primary_path if self._proxy_map is not None else None
            self._proxy_enabled = bool(enabled and self._proxy_map is not None)
            self._proxy_baked_sdr = (
                self._proxy_map.baked_sdr if self._proxy_map is not None else True
            )
            self._pending = None
            self._warmup_queue.clear()
            self._force_reopen = True
            self._generation += 1
            self._config_ver += 1
            self._cond.notify_all()
            return self._generation

    def set_hdr_tonemap(self, enabled: bool) -> int:
        """Toggle HDR -> SDR tone-mapping (automatically bypasses baked-SDR proxy when disabled)."""
        with self._cond:
            self._hdr_tonemap = bool(enabled)
            self._pending = None
            self._warmup_queue.clear()
            self._force_reopen = True
            self._generation += 1
            self._config_ver += 1
            self._cond.notify_all()
            return self._generation

    def cancel_pending(self) -> int:
        with self._cond:
            self._pending = None
            self._warmup_queue.clear()
            self._generation += 1
            self._cond.notify_all()
            return self._generation

    def warmup(
        self,
        frames: Sequence[tuple[int, float]] | int = 6,
        fps: float | None = None,
    ) -> int:
        """Schedule low-priority background pre-decoding of initial frames (preempted on any user scrub)."""
        with self._cond:
            if self._stop or not self._source_path:
                return self._generation
            gen = self._generation
            self._warmup_queue.clear()
            if isinstance(frames, int):
                count = max(0, int(frames))
                if count <= 0:
                    return gen
                eff_fps = float(
                    fps
                    if fps and fps > 1e-3
                    else (
                        self._source_meta.fps
                        if self._source_meta is not None and self._source_meta.fps > 1e-3
                        else 30.0
                    )
                )
                max_frames = (
                    int(self._source_meta.frame_count_estimate)
                    if self._source_meta is not None and self._source_meta.frame_count_estimate > 0
                    else count
                )
                n = min(count, max(1, max_frames))
                items = [(i, i / eff_fps) for i in range(n)]
            else:
                items = [(int(fi), max(0.0, float(pt))) for fi, pt in frames]
            for fi, pt in items:
                self._warmup_queue.append((gen, fi, pt))
            if self._warmup_queue:
                self._cond.notify()
            return gen

    def request(self, frame_idx: int, target_pts: float, high_res: bool = False) -> int:
        """Queue a non-blocking frame decode, coalescing any unstarted older request and preempting warmup."""
        with self._cond:
            if self._stop or not self._source_path:
                return self._generation
            # User scrub immediately preempts any remaining background warmup frames
            if self._warmup_queue:
                self._warmup_queue.clear()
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
            self._warmup_queue.clear()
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
                    while (
                        not self._stop
                        and self._pending is None
                        and not self._warmup_queue
                        and self._config_ver == seen_cfg_ver
                    ):
                        self._cond.wait(timeout=0.25)
                    if self._stop:
                        break
                    cfg_ver = self._config_ver
                    force_reopen = self._force_reopen
                    self._force_reopen = False
                    src_path = self._source_path
                    src_meta = self._source_meta
                    prx_path = self._proxy_path
                    prx_map = self._proxy_map
                    prx_enabled = self._proxy_enabled
                    start_off = self._source_start_offset
                    hdr_tm = self._hdr_tonemap
                    prx_baked_sdr = self._proxy_baked_sdr
                    is_warmup = False
                    if self._pending is not None:
                        req = self._pending
                        self._pending = None
                    elif self._warmup_queue:
                        w_gen, w_idx, w_pts = self._warmup_queue.popleft()
                        req = (w_gen, w_idx, w_pts, False)
                        is_warmup = True
                    else:
                        req = None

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
                src_is_hdr = bool(src_meta.is_hdr_source()) if src_meta is not None else False
                resolved_span: ProxySpan | None = None
                if (not high_res) and prx_enabled:
                    if prx_map is not None:
                        resolved_span = prx_map.resolve(target_pts)
                    elif prx_path and Path(prx_path).is_file():
                        resolved_span = ProxySpan(
                            src_start=start_off,
                            src_end=float("inf"),
                            proxy_path=prx_path,
                            is_full=True,
                            baked_sdr=prx_baked_sdr,
                        )
                span_baked_sdr = resolved_span.baked_sdr if resolved_span is not None else prx_baked_sdr
                # Bypass baked-SDR proxy whenever user disables HDR -> SDR on an HDR source
                proxy_hdr_ok = (not src_is_hdr) or (hdr_tm == span_baked_sdr)
                use_proxy = bool(resolved_span is not None and proxy_hdr_ok)
                fdata: VideoFrameData | None = None
                decoded_pts = target_pts

                if use_proxy and resolved_span is not None:
                    span_path = resolved_span.proxy_path
                    span_off = float(resolved_span.src_start)
                    try:
                        if active_proxy_path != span_path:
                            if proxy_reader is not None:
                                try:
                                    proxy_reader.close()
                                except Exception:
                                    pass
                                proxy_reader = None
                            active_proxy_path = span_path
                        if proxy_reader is None:
                            proxy_reader = VideoReader(span_path, hdr_tonemap=False)
                        adj_pts = max(0.0, target_pts - span_off)
                        fdata = proxy_reader.read_frame_at_time(
                            adj_pts,
                            proxy_max_dim=self._normal_max_dim,
                            seek_back_margin=0.0,
                            allow_sequential=True,
                        )
                        if fdata is not None and fdata.bgr is not None:
                            decoded_pts = float(fdata.pts) + span_off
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
                        active_proxy_path = None

                if fdata is None or fdata.bgr is None:
                    use_proxy = False
                    try:
                        if orig_reader is None:
                            orig_reader = VideoReader(
                                src_path,
                                precomputed_meta=src_meta,
                                hdr_tonemap=hdr_tm,
                            )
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
                    # Drop in-flight warmup frame immediately if user scrub preempted it
                    if is_warmup and self._pending is not None:
                        continue
                    self.decode_count += 1
                    if is_warmup:
                        self.warmup_decode_count += 1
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
        hdr_tonemap: bool = True,
        is_proxy_stream: bool = False,
        proxy_spans: Sequence[ProxySpan] | None = None,
    ) -> None:
        self.path = str(path)
        self.meta = meta
        self.hdr_tonemap = bool(hdr_tonemap)
        self._active_hdr_tonemap = bool(self.hdr_tonemap and self.meta.is_hdr_source())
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
        self.is_proxy_stream = bool(is_proxy_stream or proxy_spans)
        self._proxy_spans: list[ProxySpan] = list(proxy_spans) if proxy_spans else []
        self.backend: str = "uninitialized"

        self._buf: collections.deque[VideoFrameData] = collections.deque()
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._eof = False
        self._master_pts: float = self.start_time
        self._has_master_pts: bool = False
        self.producer_dropped_count: int = 0
        self._last_mode_timed_out: bool = False

        self._proc: subprocess.Popen[bytes] | None = None
        self._producer_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_chunks: list[bytes] = []

    def update_master_pts(self, pts: float) -> None:
        """Inform the background decoder of the current master clock PTS so stale frames are skipped early."""
        val = float(pts)
        with self._cond:
            if not self._has_master_pts or val > self._master_pts:
                self._master_pts = val
                self._has_master_pts = True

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
        if self._active_hdr_tonemap:
            if safe_cuda_available()[0]:
                if self.use_hw_decode and self.meta.supports_cuda_hwdecode():
                    base = (
                        ["hdr_cuda_scale_bgr48", "hdr_cuda_bgr48", "hdr_cpu_bgr48", "hdr_zscale"]
                        if self._source_rotation == 0
                        else ["hdr_cuda_bgr48", "hdr_cpu_bgr48", "hdr_zscale"]
                    )
                else:
                    base = ["hdr_cpu_bgr48", "hdr_zscale"]
            else:
                base = ["hdr_zscale"]
            cached = get_cached_decode_mode(self.path, pw, ph, hdr_tonemap=True)
            if cached in base:
                return [cached] + [m for m in base if m != cached]
            return base
        if not self.use_hw_decode or not self.meta.supports_cuda_hwdecode():
            return ["ffmpeg_cpu"]
        base = (
            ["cuda_gpu_scale", "cuda_cpu_scale", "ffmpeg_cpu"]
            if self._source_rotation == 0
            else ["cuda_cpu_scale", "ffmpeg_cpu"]
        )
        cached = get_cached_decode_mode(self.path, pw, ph, hdr_tonemap=False)
        if cached in base:
            return [cached] + [m for m in base if m != cached]
        return base

    def _mode_pix_fmt_and_bpp(self, mode: str) -> tuple[str, int]:
        if mode in ("hdr_cuda_scale_bgr48", "hdr_cuda_bgr48", "hdr_cpu_bgr48"):
            return ("bgr48le", 6)
        return ("bgr24", 3)

    def _build_ffmpeg_cmd(self, ff: str, mode: str) -> list[str]:
        pw, ph = self.proxy_size
        out_pix_fmt, _ = self._mode_pix_fmt_and_bpp(mode)
        if mode == "hdr_cuda_scale_bgr48":
            # Downscale 4K 10-bit p010le in VRAM (~16x less PCIe bandwidth than downloading 4K)
            input_args = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
            vf = f"scale_cuda={pw}:{ph}:format=p010le,hwdownload,format=p010le"
        elif mode == "hdr_cuda_bgr48":
            input_args = ["-hwaccel", "cuda"]
            vf = f"scale={pw}:{ph}:flags=fast_bilinear"
        elif mode == "hdr_cpu_bgr48":
            input_args = []
            vf = f"scale={pw}:{ph}:flags=fast_bilinear"
        elif mode == "hdr_zscale":
            input_args = []
            vf = build_ffmpeg_hdr_tonemap_vf(
                self.meta.color, pw, ph, mode="zscale", for_bgr24_pipe=True
            )
        elif mode == "cuda_gpu_scale":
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
        # Hybrid fast-accurate seek: tight 0.8s post-input trim cuts 4K60 startup latency ~2x
        if seek_t > 1.5:
            cmd.extend(["-ss", f"{seek_t - 0.8:.6f}"])
            cmd.extend(["-i", self.path])
            cmd.extend(["-ss", "0.800000"])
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
                out_pix_fmt,
                "pipe:1",
            ]
        )
        return cmd

    def _try_start_ffmpeg_mode(
        self, ff: str, mode: str
    ) -> tuple[subprocess.Popen[bytes], bytes] | None:
        pw, ph = self.proxy_size
        _, bpp = self._mode_pix_fmt_and_bpp(mode)
        frame_bytes = pw * ph * bpp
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
        eff_timeout = self.first_frame_timeout
        if self._active_hdr_tonemap or self._effective_seek_time() > 2.0:
            eff_timeout = max(eff_timeout, 3.5)
        finished = done_evt.wait(timeout=eff_timeout)
        self._last_mode_timed_out = not finished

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

    def _start_pyav_proxy_stream(self) -> bool:
        """Ultra-fast (<30ms) persistent PyAV decoder for 720p short-GOP proxy files & 15s chunk chains."""
        spans: list[ProxySpan] = list(self._proxy_spans)
        if not spans:
            spans = [
                ProxySpan(
                    src_start=self._source_start_offset,
                    src_end=float("inf"),
                    proxy_path=self.path,
                    is_full=True,
                    baked_sdr=not self._active_hdr_tonemap,
                )
            ]
        spans = [s for s in spans if s.proxy_path and Path(s.proxy_path).is_file()]
        if not spans:
            return False

        pw, ph = self.proxy_size
        frame_dur = 1.0 / max(1.0, self._fps)

        def _open_span_iter(span: ProxySpan, seek_src_pts: float):
            container = _PROXY_VIDEO_POOL.checkout(span.proxy_path, configure_video=True)
            vstreams = container.streams.video
            if not vstreams:
                _PROXY_VIDEO_POOL.checkin(span.proxy_path, container)
                return None
            vstream = vstreams[0]
            local_seek = max(0.0, float(seek_src_pts) - float(span.src_start))
            try:
                container.seek(int(local_seek * av.time_base), backward=True, any_frame=False)
            except Exception:
                try:
                    container.seek(0, backward=True, any_frame=False)
                except Exception:
                    pass
            tb = float(vstream.time_base) if vstream.time_base else (1.0 / max(1.0, self._fps))
            return container, vstream, tb, container.decode(vstream)

        def _frame_to_bgr(frame: Any) -> np.ndarray:
            if frame.width == pw and frame.height == ph:
                arr = frame.to_ndarray(format="bgr24")
            else:
                arr = frame.reformat(width=pw, height=ph, format="bgr24").to_ndarray()
            return np.ascontiguousarray(arr)

        def _should_skip_stale(frame_pts: float, consec_drops: int) -> bool:
            with self._cond:
                if not self._has_master_pts:
                    return False
                lag = self._master_pts - frame_pts
                if lag <= 2.0 * frame_dur:
                    return False
                buf_len = len(self._buf)
            if buf_len > 0:
                return consec_drops < 8
            return consec_drops < 3 and lag > 3.0 * frame_dur

        # Decode the very first frame synchronously so start() returns ready in ~20ms
        first_span_idx = 0
        opened = None
        first_fdata: VideoFrameData | None = None
        last_src_pts = self.start_time - frame_dur
        k = 0
        try:
            opened = _open_span_iter(spans[first_span_idx], self.start_time)
            if opened is None:
                return False
            container, vstream, tb, frame_iter = opened
            target_tol = self.start_time - 0.5 * frame_dur
            fallback_frame = None
            fallback_pts = self.start_time
            for frm in frame_iter:
                if self._stop_event.is_set():
                    _PROXY_VIDEO_POOL.checkin(spans[first_span_idx].proxy_path, container)
                    return False
                local_pts = (float(frm.pts) * tb) if frm.pts is not None else max(0.0, self.start_time - spans[first_span_idx].src_start)
                src_pts = float(spans[first_span_idx].src_start) + local_pts
                if src_pts < target_tol:
                    fallback_frame = frm
                    fallback_pts = src_pts
                    continue
                first_bgr = _frame_to_bgr(frm)
                first_fdata = VideoFrameData(
                    index=self._base_pts_idx + k,
                    pts=src_pts,
                    dts=None,
                    bgr=first_bgr,
                )
                last_src_pts = src_pts
                k += 1
                break
            if first_fdata is None and fallback_frame is not None:
                first_bgr = _frame_to_bgr(fallback_frame)
                first_fdata = VideoFrameData(
                    index=self._base_pts_idx + k,
                    pts=fallback_pts,
                    dts=None,
                    bgr=first_bgr,
                )
                last_src_pts = fallback_pts
                k += 1
            if first_fdata is None:
                _PROXY_VIDEO_POOL.checkin(spans[first_span_idx].proxy_path, container)
                return False
        except Exception:
            if opened is not None:
                try:
                    opened[0].close()
                except Exception:
                    pass
            return False

        self.backend = "pyav_proxy"
        self._push_frame(first_fdata)

        def _pyav_proxy_producer() -> None:
            nonlocal k, last_src_pts
            cur_container = container
            cur_path = spans[first_span_idx].proxy_path
            cur_tb = tb
            cur_iter = frame_iter
            cur_span = spans[first_span_idx]
            consec_drops = 0
            consec_dup_pts = 0
            consec_decode_errors = 0
            max_consec_decode_errors = 5
            try:
                span_idx = first_span_idx
                while not self._stop_event.is_set():
                    span_fatal = False
                    while not self._stop_event.is_set():
                        try:
                            frm = next(cur_iter)
                            consec_decode_errors = 0
                        except StopIteration:
                            break
                        except Exception as exc:
                            consec_decode_errors += 1
                            logger.warning(
                                "PyAV proxy decode error (%d/%d) in %s: %s",
                                consec_decode_errors,
                                max_consec_decode_errors,
                                cur_path,
                                exc,
                            )
                            if consec_decode_errors >= max_consec_decode_errors:
                                span_fatal = True
                                break
                            continue

                        local_pts = (
                            (float(frm.pts) * cur_tb)
                            if frm.pts is not None
                            else (last_src_pts + frame_dur - cur_span.src_start)
                        )
                        src_pts = float(cur_span.src_start) + local_pts
                        if src_pts <= last_src_pts + 0.25 * frame_dur:
                            consec_dup_pts += 1
                            if consec_dup_pts <= 2:
                                continue
                            # Repeated or non-monotonic PTS: advance linearly so playback never stalls
                            src_pts = last_src_pts + frame_dur
                        else:
                            consec_dup_pts = 0

                        if _should_skip_stale(src_pts, consec_drops):
                            consec_drops += 1
                            self.producer_dropped_count += 1
                            last_src_pts = src_pts
                            k += 1
                            continue
                        consec_drops = 0
                        try:
                            bgr = _frame_to_bgr(frm)
                        except Exception as exc:
                            consec_decode_errors += 1
                            logger.warning(
                                "PyAV proxy frame convert error (%d/%d) in %s: %s",
                                consec_decode_errors,
                                max_consec_decode_errors,
                                cur_path,
                                exc,
                            )
                            if consec_decode_errors >= max_consec_decode_errors:
                                span_fatal = True
                                break
                            continue
                        last_src_pts = src_pts
                        if not self._push_frame(
                            VideoFrameData(
                                index=self._base_pts_idx + k,
                                pts=src_pts,
                                dts=None,
                                bgr=bgr,
                            )
                        ):
                            return
                        k += 1

                    if span_fatal:
                        try:
                            cur_container.close()
                        except Exception:
                            pass
                        cur_container = None
                        break

                    # Current span reached EOF: return container to pool and chain next contiguous 15s chunk
                    if cur_container is not None:
                        _PROXY_VIDEO_POOL.checkin(cur_path, cur_container)
                        cur_container = None

                    span_idx += 1
                    if span_idx >= len(spans) or self._stop_event.is_set():
                        break
                    cur_span = spans[span_idx]
                    nxt = _open_span_iter(cur_span, last_src_pts + frame_dur)
                    if nxt is None:
                        break
                    cur_container, _vs, cur_tb, cur_iter = nxt
                    cur_path = cur_span.proxy_path
            finally:
                if cur_container is not None:
                    _PROXY_VIDEO_POOL.checkin(cur_path, cur_container)
                self._mark_eof()

        self._producer_thread = threading.Thread(target=_pyav_proxy_producer, daemon=True)
        self._producer_thread.start()
        return True

    def start(self) -> bool:
        """Launch persistent PyAV proxy fast-path, FFmpeg stream, or PyAV CPU fallback."""
        self._stop_event.clear()
        with self._cond:
            self._buf.clear()
            self._eof = False

        if self.is_proxy_stream and not self._active_hdr_tonemap:
            if self._start_pyav_proxy_stream():
                return True

        pw, ph = self.proxy_size
        started: tuple[subprocess.Popen[bytes], bytes, str] | None = None
        any_hw_timeout = False
        _slow_cpu_modes = {"hdr_cpu_bgr48", "hdr_zscale", "ffmpeg_cpu"}
        if self.ffmpeg_path:
            for mode in self._candidate_modes():
                if self._stop_event.is_set():
                    return False
                self._last_mode_timed_out = False
                res = self._try_start_ffmpeg_mode(self.ffmpeg_path, mode)
                if res is not None:
                    proc, first_bytes = res
                    started = (proc, first_bytes, mode)
                    # Never poison the fast-path mode cache with a slow CPU fallback triggered by transient timeout
                    if not (any_hw_timeout and mode in _slow_cpu_modes):
                        _set_cached_decode_mode(
                            self.path, pw, ph, mode, hdr_tonemap=self._active_hdr_tonemap
                        )
                    self.backend = mode
                    break
                if self._last_mode_timed_out and mode not in _slow_cpu_modes:
                    any_hw_timeout = True

        if started is not None:
            proc, first_bytes, mode_used = started
            _, bpp = self._mode_pix_fmt_and_bpp(mode_used)
            frame_bytes = pw * ph * bpp
            is_bgr48 = bpp == 6
            frame_dur = 1.0 / max(1.0, self._fps)

            def _decode_raw(raw_buf: bytes) -> np.ndarray:
                if is_bgr48:
                    arr16 = np.frombuffer(raw_buf, dtype=np.uint16).reshape((ph, pw, 3))
                    return tonemap_bgr_numpy(arr16, self.meta.color, use_gpu=True)
                return np.frombuffer(raw_buf, dtype=np.uint8).reshape((ph, pw, 3)).copy()

            def _should_skip_stale(frame_pts: float, consec_drops: int) -> bool:
                with self._cond:
                    if not self._has_master_pts:
                        return False
                    lag = self._master_pts - frame_pts
                    if lag <= 2.0 * frame_dur:
                        return False
                    buf_len = len(self._buf)
                # When ring buffer already has frames queued, skip stale frames aggressively
                if buf_len > 0:
                    return consec_drops < 8
                # When display buffer is empty, cap consecutive skips tightly so FPS never collapses
                max_empty_skips = 4 if is_bgr48 else 3
                return consec_drops < max_empty_skips and lag > 3.0 * frame_dur

            def _ffmpeg_producer() -> None:
                k = 0
                consec_drops = 0
                try:
                    first_arr = _decode_raw(first_bytes)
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
                        f_pts = self._pts_for_offset(k)
                        if _should_skip_stale(f_pts, consec_drops):
                            consec_drops += 1
                            self.producer_dropped_count += 1
                            k += 1
                            continue
                        consec_drops = 0
                        arr = _decode_raw(raw)
                        if not self._push_frame(
                            VideoFrameData(
                                index=self._base_pts_idx + k,
                                pts=f_pts,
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
                with VideoReader(
                    self.path,
                    precomputed_meta=self.meta,
                    hdr_tonemap=self._active_hdr_tonemap,
                ) as vr:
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
        t = float(target_pts)
        with self._cond:
            if not self._has_master_pts or t > self._master_pts:
                self._master_pts = t
                self._has_master_pts = True
            frame, dropped = PlaybackClock.select_frame_from_queue(
                self._buf, self._fps, t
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

    def close(self, async_cleanup: bool = False) -> None:
        """Stop producer thread and cleanly terminate FFmpeg subprocess."""
        self._stop_event.set()
        with self._cond:
            self._buf.clear()
            self._cond.notify_all()
        proc = self._proc
        self._proc = None
        prod = self._producer_thread
        self._producer_thread = None
        stde = self._stderr_thread
        self._stderr_thread = None
        if async_cleanup:
            _async_reap_proc(proc, (prod, stde), wait_timeout=0.6)
            return
        _terminate_proc(proc, wait_timeout=0.6)
        if prod is not None and prod.is_alive():
            prod.join(timeout=1.5)
        if stde is not None and stde.is_alive():
            stde.join(timeout=0.5)
        with self._cond:
            self._buf.clear()


class PreparedAudioPipe:
    """Thread-safe, zero-Qt PCM decode pipe (persistent PyAV proxy or FFmpeg) for main-thread QAudioSink attachment."""

    def __init__(
        self,
        proc: subprocess.Popen[bytes] | None,
        reader_thread: threading.Thread,
        stderr_thread: threading.Thread | None,
        stop_event: threading.Event,
        buf: bytearray,
        buf_lock: threading.Lock,
        eof_box: list[bool],
        backend: str = "ffmpeg",
    ) -> None:
        self.proc: subprocess.Popen[bytes] | None = proc
        self.reader_thread: threading.Thread | None = reader_thread
        self.stderr_thread: threading.Thread | None = stderr_thread
        self.stop_event = stop_event
        self.buf = buf
        self.buf_lock = buf_lock
        self.eof_box = eof_box
        self.backend = str(backend)
        self._attached = False

    @classmethod
    def start_pyav(
        cls,
        spans: Sequence[ProxySpan],
        start_time: float,
        cancel_event: threading.Event | None = None,
        prebuffer_timeout: float = 0.08,
    ) -> PreparedAudioPipe | None:
        """Decode 48kHz stereo S16LE PCM from persistent pooled PyAV proxy container(s) in <15ms."""
        valid_spans = [s for s in spans if s.proxy_path and Path(s.proxy_path).is_file()]
        if not valid_spans:
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None

        start_pts = max(0.0, float(start_time))
        first_span = valid_spans[0]
        try:
            first_container = _PROXY_AUDIO_POOL.checkout(first_span.proxy_path, configure_video=False)
        except Exception:
            return None
        if not first_container.streams.audio:
            _PROXY_AUDIO_POOL.checkin(first_span.proxy_path, first_container)
            return None

        stop_event = threading.Event()
        buf = bytearray()
        buf_lock = threading.Lock()
        eof_box = [False]
        sr = PreviewAudioPlayer.SAMPLE_RATE
        max_buf = PreviewAudioPlayer.MAX_BUFFER_BYTES

        def _append_pcm(data: bytes) -> bool:
            if not data:
                return True
            offset = 0
            total = len(data)
            while offset < total and not stop_event.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    return False
                with buf_lock:
                    space = max_buf - len(buf)
                    if space >= 4:
                        take = min(total - offset, space & ~3)
                        if take > 0:
                            buf.extend(data[offset : offset + take])
                            offset += take
                            continue
                time.sleep(0.005)
            return not stop_event.is_set()

        def _pyav_audio_reader() -> None:
            cur_container = first_container
            cur_path = first_span.proxy_path
            samples_emitted = 0
            emitted_any = False
            resampler = av.AudioResampler(format="s16", layout="stereo", rate=sr)
            try:
                for span_idx, span in enumerate(valid_spans):
                    if stop_event.is_set() or (cancel_event is not None and cancel_event.is_set()):
                        break
                    if span_idx > 0:
                        try:
                            cur_container = _PROXY_AUDIO_POOL.checkout(
                                span.proxy_path, configure_video=False
                            )
                            cur_path = span.proxy_path
                        except Exception:
                            break
                        if not cur_container.streams.audio:
                            _PROXY_AUDIO_POOL.checkin(cur_path, cur_container)
                            cur_container = None
                            break

                    astream = cur_container.streams.audio[0]
                    atb = float(astream.time_base) if astream.time_base else (1.0 / float(sr))
                    target_src_pts = start_pts + (samples_emitted / float(sr))
                    local_seek = max(0.0, target_src_pts - float(span.src_start))
                    try:
                        cur_container.seek(
                            int(local_seek * av.time_base), backward=True, any_frame=False
                        )
                    except Exception:
                        try:
                            cur_container.seek(0, backward=True, any_frame=False)
                        except Exception:
                            pass

                    running_local_pts = local_seek
                    span_trimmed = False
                    try:
                        for packet in cur_container.demux(astream):
                            if stop_event.is_set() or (
                                cancel_event is not None and cancel_event.is_set()
                            ):
                                break
                            if packet.dts is None:
                                continue
                            for frame in packet.decode():
                                if stop_event.is_set():
                                    break
                                f_sr = float(frame.sample_rate or sr)
                                f_dur = float(frame.samples) / max(1.0, f_sr)
                                if frame.pts is not None:
                                    f_local_pts = float(frame.pts) * atb
                                else:
                                    f_local_pts = running_local_pts
                                running_local_pts = f_local_pts + f_dur

                                f_src_start = float(span.src_start) + f_local_pts
                                f_src_end = f_src_start + f_dur
                                expected_pts = start_pts + (samples_emitted / float(sr))

                                if not span_trimmed and f_src_end <= expected_pts - 0.0005:
                                    continue

                                out_frames = resampler.resample(frame)
                                if not out_frames:
                                    continue
                                pcm_parts: list[bytes] = []
                                for rf in out_frames:
                                    nbytes = int(rf.samples) * 4
                                    if nbytes > 0 and rf.planes:
                                        pcm_parts.append(bytes(rf.planes[0])[:nbytes])
                                if not pcm_parts:
                                    continue
                                pcm = pcm_parts[0] if len(pcm_parts) == 1 else b"".join(pcm_parts)

                                if not span_trimmed:
                                    span_trimmed = True
                                    if f_src_start < expected_pts:
                                        skip_s = int(round((expected_pts - f_src_start) * sr))
                                        skip_b = min(len(pcm), max(0, skip_s * 4))
                                        pcm = pcm[skip_b:]
                                    elif (
                                        (f_src_start - expected_pts) > 0.004
                                        and (f_src_start - expected_pts) < 0.25
                                    ):
                                        pad_s = int(round((f_src_start - expected_pts) * sr))
                                        if pad_s > 0:
                                            pcm = (b"\x00" * (pad_s * 4)) + pcm

                                if pcm:
                                    emitted_any = True
                                    samples_emitted += len(pcm) // 4
                                    if not _append_pcm(pcm):
                                        break
                    except Exception:
                        try:
                            cur_container.close()
                        except Exception:
                            pass
                        cur_container = None
                        break

                    if cur_container is not None:
                        _PROXY_AUDIO_POOL.checkin(cur_path, cur_container)
                        cur_container = None

                # Flush resampler tail on clean EOF
                if not stop_event.is_set():
                    try:
                        flushed = resampler.resample(None)
                        if flushed:
                            for rf in flushed:
                                nbytes = int(rf.samples) * 4
                                if nbytes > 0 and rf.planes:
                                    _append_pcm(bytes(rf.planes[0])[:nbytes])
                    except Exception:
                        pass
            finally:
                if cur_container is not None:
                    _PROXY_AUDIO_POOL.checkin(cur_path, cur_container)
                eof_box[0] = True

        reader_thread = threading.Thread(target=_pyav_audio_reader, daemon=True)
        reader_thread.start()

        pipe = cls(
            proc=None,
            reader_thread=reader_thread,
            stderr_thread=None,
            stop_event=stop_event,
            buf=buf,
            buf_lock=buf_lock,
            eof_box=eof_box,
            backend="pyav_proxy",
        )

        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < prebuffer_timeout and not eof_box[0]:
            if cancel_event is not None and cancel_event.is_set():
                pipe.close()
                return None
            with buf_lock:
                if len(buf) >= PreviewAudioPlayer.PREBUFFER_BYTES:
                    break
            time.sleep(0.002)
        if cancel_event is not None and cancel_event.is_set():
            pipe.close()
            return None
        return pipe

    @classmethod
    def start(
        cls,
        path: str,
        start_time: float,
        ffmpeg_path: str | None = None,
        cancel_event: threading.Event | None = None,
        prebuffer_timeout: float = 0.15,
    ) -> PreparedAudioPipe | None:
        """Spawn FFmpeg PCM S16LE decoder and pre-fill buffer off the Qt main thread."""
        ff = find_ffmpeg(ffmpeg_path)
        if not ff:
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None

        cmd = PreviewAudioPlayer.build_ffmpeg_audio_cmd(ff, str(path), start_time)
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=65536,
                **subprocess_no_window_kwargs(),
            )
        except Exception:
            return None

        stop_event = threading.Event()
        buf = bytearray()
        buf_lock = threading.Lock()
        eof_box = [False]
        assert proc.stdout is not None and proc.stderr is not None

        def _drain_stderr() -> None:
            while True:
                try:
                    chunk = proc.stderr.read(4096)  # type: ignore[union-attr]
                except Exception:
                    break
                if not chunk:
                    break

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()

        max_buf = PreviewAudioPlayer.MAX_BUFFER_BYTES

        def _audio_reader() -> None:
            chunk_size = 8192
            try:
                while not stop_event.is_set():
                    with buf_lock:
                        space = max_buf - len(buf)
                    if space < chunk_size:
                        time.sleep(0.008)
                        continue
                    try:
                        data = proc.stdout.read(min(chunk_size, space))  # type: ignore[union-attr]
                    except Exception:
                        break
                    if not data:
                        break
                    with buf_lock:
                        buf.extend(data)
            finally:
                eof_box[0] = True

        reader_thread = threading.Thread(target=_audio_reader, daemon=True)
        reader_thread.start()

        pipe = cls(
            proc=proc,
            reader_thread=reader_thread,
            stderr_thread=stderr_thread,
            stop_event=stop_event,
            buf=buf,
            buf_lock=buf_lock,
            eof_box=eof_box,
        )

        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < prebuffer_timeout and not eof_box[0]:
            if cancel_event is not None and cancel_event.is_set():
                pipe.close()
                return None
            with buf_lock:
                if len(buf) >= PreviewAudioPlayer.PREBUFFER_BYTES:
                    break
            time.sleep(0.004)
        if cancel_event is not None and cancel_event.is_set():
            pipe.close()
            return None
        return pipe

    def close(self) -> None:
        """Cleanly terminate subprocess and threads if never attached to QAudioSink."""
        if self._attached:
            return
        self.stop_event.set()
        proc = self.proc
        self.proc = None
        _terminate_proc(proc, wait_timeout=0.5)
        if self.reader_thread is not None and self.reader_thread.is_alive():
            self.reader_thread.join(timeout=1.0)
        self.reader_thread = None
        if self.stderr_thread is not None and self.stderr_thread.is_alive():
            self.stderr_thread.join(timeout=0.4)
        self.stderr_thread = None
        with self.buf_lock:
            self.buf.clear()


class PreviewAudioPlayer:
    """FFmpeg PCM S16LE + QtMultimedia QAudioSink preview audio player with instant stop & headless fallback."""

    SAMPLE_RATE = 48000
    CHANNELS = 2
    BYTES_PER_SAMPLE = 2  # Int16
    BYTES_PER_SEC = SAMPLE_RATE * CHANNELS * BYTES_PER_SAMPLE  # 192000 bytes/sec
    SINK_BUFFER_MS = 80  # Low-latency 80ms WASAPI ring buffer (eliminates 250ms stop tail & reduces A/V lag)
    SINK_BUFFER_BYTES = ((BYTES_PER_SEC * SINK_BUFFER_MS) // 1000) & ~3  # 15360 bytes (4-byte aligned)
    OUTPUT_LATENCY_SEC = 0.045  # Compensates processedUSecs() lead ahead of acoustic WASAPI speaker output
    MAX_BUFFER_BYTES = BYTES_PER_SEC // 2  # 0.5s reader cap (~96 KB)
    PREBUFFER_BYTES = ((BYTES_PER_SEC * 25) // 1000) & ~3  # ~25ms prebuffer

    def __init__(self, parent=None) -> None:
        self._parent = parent
        self._muted: bool = False
        self._volume: float = 1.0
        self._fade_gain: float = 1.0
        self._active: bool = False
        self._backend_available: bool = False
        self._ffmpeg_path = find_ffmpeg()

        self._sink = None
        self._sink_device_id: bytes | None = None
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
        self._QtAudio = None
        self._active_audio_states: tuple[Any, ...] = ()
        try:
            from PySide6.QtGui import QGuiApplication
            from PySide6.QtMultimedia import QAudio, QAudioFormat, QAudioSink, QMediaDevices

            try:
                from PySide6.QtMultimedia import QtAudio
            except Exception:
                QtAudio = QAudio  # PySide6 < 6.7 fallback

            app = QGuiApplication.instance()
            if app is not None and app.platformName().lower() == "offscreen":
                self._backend_available = False
                return
            self._QAudio = QAudio
            self._QtAudio = QtAudio
            states: list[Any] = []
            for mod in (QtAudio, QAudio):
                st_enum = getattr(mod, "State", None)
                if st_enum is not None:
                    for attr in ("ActiveState", "IdleState"):
                        val = getattr(st_enum, attr, None)
                        if val is not None and val not in states:
                            states.append(val)
            self._active_audio_states = tuple(states)
            self._QAudioFormat = QAudioFormat
            self._QAudioSink = QAudioSink
            self._QMediaDevices = QMediaDevices
            self._backend_available = True
        except Exception:
            self._backend_available = False

    @property
    def backend_available(self) -> bool:
        return self._backend_available

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def is_muted(self) -> bool:
        return self._muted

    @property
    def volume(self) -> float:
        return self._volume

    @property
    def fade_gain(self) -> float:
        return self._fade_gain

    @property
    def effective_volume(self) -> float:
        if self._muted:
            return 0.0
        return max(0.0, min(1.0, self._volume * self._fade_gain))

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        self._apply_volume()

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, min(1.0, float(volume)))
        self._apply_volume()

    def set_fade_gain(self, gain: float) -> None:
        """Apply transient master fade gain (0.0..1.0) without altering user volume preference."""
        g = max(0.0, min(1.0, float(gain)))
        if abs(g - self._fade_gain) <= 1e-4 and (g not in (0.0, 1.0) or g == self._fade_gain):
            return
        self._fade_gain = g
        self._apply_volume()

    def _apply_volume(self) -> None:
        if self._sink is not None:
            try:
                self._sink.setVolume(self.effective_volume)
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

    def _destroy_sink(self) -> None:
        """Permanently stop and dispose the cached QAudioSink (device change or app close)."""
        sink = self._sink
        self._sink = None
        self._sink_device_id = None
        self._io_device = None
        if sink is not None:
            try:
                sink.setVolume(0.0)
            except Exception:
                pass
            try:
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

    def _ensure_persistent_sink(self) -> bool:
        """Ensure a persistent QAudioSink exists for the current default output device (Qt main thread)."""
        if not self._backend_available:
            return False
        try:
            dev = self._QMediaDevices.defaultAudioOutput()
            if dev is None or dev.isNull():
                self._destroy_sink()
                return False
            try:
                dev_id = bytes(dev.id())
            except Exception:
                dev_id = str(getattr(dev, "description", lambda: "")()).encode("utf-8", errors="ignore")
            if self._sink is not None and self._sink_device_id == dev_id:
                return True
            self._destroy_sink()
            fmt = self._QAudioFormat()
            fmt.setSampleRate(self.SAMPLE_RATE)
            fmt.setChannelCount(self.CHANNELS)
            fmt.setSampleFormat(self._QAudioFormat.SampleFormat.Int16)
            sink = self._QAudioSink(dev, fmt, self._parent)
            sink.setBufferSize(self.SINK_BUFFER_BYTES)  # ~80ms low-latency ring buffer
            sink.setVolume(0.0)
            self._sink = sink
            self._sink_device_id = dev_id
            return True
        except Exception:
            self._destroy_sink()
            return False

    def warmup_sink(self) -> bool:
        """Pre-initialize and suspend the persistent QAudioSink off the first Play critical path."""
        if self._active or not self._backend_available:
            return False
        if self._sink is not None:
            return True
        if not self._ensure_persistent_sink() or self._sink is None:
            return False
        try:
            self._sink.setVolume(0.0)
            io_dev = self._sink.start()
            if io_dev is None:
                self._destroy_sink()
                return False
            self._sink.reset()
            self._sink.suspend()
            self._io_device = None
            return True
        except Exception:
            self._destroy_sink()
            return False

    def _start_persistent_sink(self) -> bool:
        """Reset and restart the persistent QAudioSink cleanly in ~8ms (zero stale tail, zero clock drift)."""
        if not self._ensure_persistent_sink() or self._sink is None:
            return False
        for attempt in range(2):
            try:
                assert self._sink is not None
                self._sink.setVolume(0.0)
                self._sink.reset()
                self._sink.setVolume(self.effective_volume)
                io_dev = self._sink.start()
                if io_dev is not None:
                    self._io_device = io_dev
                    return True
            except Exception:
                pass
            if attempt == 0:
                self._destroy_sink()
                if not self._ensure_persistent_sink():
                    return False
        return False

    def attach_prepared(self, pipe: PreparedAudioPipe | None, fade_gain: float = 1.0) -> bool:
        """Attach a worker-prepared PCM pipe (PyAV or FFmpeg) to the persistent QAudioSink on Qt main thread."""
        self.stop(async_cleanup=True)
        if pipe is None:
            return False
        if not self._backend_available:
            pipe.close()
            return False

        self._fade_gain = max(0.0, min(1.0, float(fade_gain)))
        pipe._attached = True
        self._proc = pipe.proc
        self._reader_thread = pipe.reader_thread
        self._stderr_thread = pipe.stderr_thread
        self._stop_event = pipe.stop_event
        self._buf = pipe.buf
        self._buf_lock = pipe.buf_lock
        self._eof = bool(pipe.eof_box[0])

        if not self._start_persistent_sink():
            self.stop(async_cleanup=True)
            return False
        self._active = True
        self.pump()
        return True

    def start(self, path: str, start_time: float, has_audio: bool) -> bool:
        """Start decoding and playing audio from start_time. Safely returns False if unavailable."""
        self.stop(async_cleanup=True)
        if not has_audio or not self._backend_available or not self._ffmpeg_path:
            return False

        if not self._ensure_persistent_sink():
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

        stop_evt = self._stop_event
        buf = self._buf
        buf_lock = self._buf_lock

        def _audio_reader() -> None:
            chunk_size = 8192
            try:
                while not stop_evt.is_set():
                    with buf_lock:
                        space = self.MAX_BUFFER_BYTES - len(buf)
                    if space < chunk_size:
                        time.sleep(0.008)
                        continue
                    try:
                        data = proc.stdout.read(min(chunk_size, space))  # type: ignore[union-attr]
                    except Exception:
                        break
                    if not data:
                        break
                    with buf_lock:
                        buf.extend(data)
            finally:
                if self._stop_event is stop_evt:
                    self._eof = True

        self._reader_thread = threading.Thread(target=_audio_reader, daemon=True)
        self._reader_thread.start()

        if not self._start_persistent_sink():
            self.stop(async_cleanup=True)
            return False
        self._active = True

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
        """Return latency-compensated audio elapsed time in seconds, or None if inactive."""
        if not self._active or self._sink is None:
            return None
        try:
            state = self._sink.state()
            state_name = getattr(state, "name", None)
            if state_name is not None:
                # Handles PySide6 6.7+ where QAudioSink.state() returns QtAudio.State != QAudio.State
                if state_name not in ("ActiveState", "IdleState"):
                    return None
            elif self._active_audio_states and state not in self._active_audio_states:
                return None
            us = int(self._sink.processedUSecs())
            if us > 0:
                sec = us / 1_000_000.0
                return max(1e-6, sec - self.OUTPUT_LATENCY_SEC)
        except Exception:
            return None
        return None

    def stop(self, async_cleanup: bool = False) -> None:
        """Immediately silence, reset & suspend persistent audio sink (0.0ms tail) and stop decoder."""
        self._active = False
        self._fade_gain = 1.0
        old_stop_evt = self._stop_event
        old_buf = self._buf
        old_buf_lock = self._buf_lock
        old_stop_evt.set()
        self._io_device = None
        sink = self._sink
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
                sink.suspend()
            except Exception:
                pass

        proc = self._proc
        self._proc = None
        reader = self._reader_thread
        self._reader_thread = None
        stderr_t = self._stderr_thread
        self._stderr_thread = None

        if async_cleanup:
            # Swap in fresh synchronization primitives so subsequent start()/attach_prepared() never races
            self._stop_event = threading.Event()
            self._buf = bytearray()
            self._buf_lock = threading.Lock()
            self._eof = False

            def _clear_old_buf() -> None:
                with old_buf_lock:
                    old_buf.clear()

            _async_reap_proc(proc, (reader, stderr_t), wait_timeout=0.5, on_done=_clear_old_buf)
            return

        _terminate_proc(proc, wait_timeout=0.5)
        if reader is not None and reader.is_alive():
            reader.join(timeout=1.0)
        if stderr_t is not None and stderr_t.is_alive():
            stderr_t.join(timeout=0.4)
        with old_buf_lock:
            old_buf.clear()

    def close(self) -> None:
        """Stop playback synchronously and dispose the persistent QAudioSink on app shutdown."""
        self.stop(async_cleanup=False)
        self._destroy_sink()


class AudioScrubPlayer:
    """Zero-latency in-memory mono PCM snippet player for timeline & trim-edge audio scrubbing."""

    def __init__(self, parent=None) -> None:
        self._parent = parent
        self._waveform: AudioWaveformData | None = None
        self._enabled: bool = True
        self._muted: bool = False
        self._volume: float = 1.0
        self._last_trigger_ts: float = 0.0
        self._backend_available: bool = False
        self._sink = None
        self._io_device = None
        self._sink_sr: int = 0
        self.last_snippet_info: tuple[float, float, str, int] | None = None
        self.play_count: int = 0
        self._init_qt_audio_refs()

    def _init_qt_audio_refs(self) -> None:
        self._QAudioFormat = None
        self._QAudioSink = None
        self._QMediaDevices = None
        try:
            from PySide6.QtGui import QGuiApplication
            from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices

            app = QGuiApplication.instance()
            if app is not None and app.platformName().lower() == "offscreen":
                self._backend_available = False
                return
            self._QAudioFormat = QAudioFormat
            self._QAudioSink = QAudioSink
            self._QMediaDevices = QMediaDevices
            self._backend_available = True
        except Exception:
            self._backend_available = False

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def has_audio_cache(self) -> bool:
        return self._waveform is not None and self._waveform.has_scrub_audio

    def set_waveform(self, waveform: AudioWaveformData | None) -> None:
        self.stop()
        self._waveform = waveform
        self._last_trigger_ts = 0.0

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        if not self._enabled:
            self.stop()

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        if self._muted:
            self.stop()

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, min(1.0, float(volume)))

    def _ensure_sink(self, sample_rate: int) -> bool:
        if not self._backend_available:
            return False
        sr = int(sample_rate)
        if self._sink is not None and self._io_device is not None and self._sink_sr == sr:
            return True
        self._release_sink()
        try:
            dev = self._QMediaDevices.defaultAudioOutput()
            if dev is None or dev.isNull():
                return False
            fmt = self._QAudioFormat()
            fmt.setSampleRate(sr)
            fmt.setChannelCount(1)
            fmt.setSampleFormat(self._QAudioFormat.SampleFormat.Int16)
            sink = self._QAudioSink(dev, fmt, self._parent)
            buf_bytes = max(4096, ((sr * 2 * 160) // 1000) & ~1)
            sink.setBufferSize(buf_bytes)
            sink.setVolume(1.0)
            io_dev = sink.start()
            if io_dev is None:
                sink.deleteLater()
                return False
            self._sink = sink
            self._io_device = io_dev
            self._sink_sr = sr
            return True
        except Exception:
            self._release_sink()
            return False

    def _release_sink(self) -> None:
        sink = self._sink
        self._sink = None
        self._io_device = None
        self._sink_sr = 0
        if sink is not None:
            try:
                sink.setVolume(0.0)
            except Exception:
                pass
            try:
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

    def play_snippet(
        self,
        timestamp_sec: float,
        duration_ms: float = 100.0,
        throttle_ms: float = 65.0,
        anchor: str = "start",
        fade_ms: float = 5.0,
    ) -> bool:
        """Play a short anti-click PCM snippet from cached mono audio (non-blocking)."""
        if not self._enabled or self._muted or self._volume <= 1e-4:
            return False
        wf = self._waveform
        if wf is None or not wf.has_scrub_audio:
            return False

        now = time.perf_counter()
        if throttle_ms > 0.0 and (now - self._last_trigger_ts) * 1000.0 < float(throttle_ms):
            return False

        pcm_bytes = slice_scrub_audio_chunk(
            pcm_i16=wf.scrub_pcm_i16,
            sample_rate=wf.scrub_sample_rate,
            timestamp_sec=timestamp_sec,
            duration_ms=duration_ms,
            fade_ms=fade_ms,
            volume=self._volume,
            anchor=anchor,
        )
        if not pcm_bytes:
            return False

        self._last_trigger_ts = now
        self.last_snippet_info = (
            float(timestamp_sec),
            float(duration_ms),
            str(anchor),
            len(pcm_bytes),
        )
        self.play_count += 1

        if self._ensure_sink(wf.scrub_sample_rate) and self._sink is not None:
            try:
                self._sink.reset()
                io_dev = self._sink.start()
                if io_dev is not None:
                    self._io_device = io_dev
                    io_dev.write(pcm_bytes)
            except Exception:
                pass
        return True

    def stop(self) -> None:
        """Immediately silence any active scrub snippet without blocking UI."""
        self._release_sink()
