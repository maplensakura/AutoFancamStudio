"""Pure-Python segment editing plan, transition specs, filename sanitization, and playback helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

MIN_SEGMENT_DURATION_SEC: float = 0.10
MIN_TRANSITION_DURATION_SEC: float = 0.20
MAX_TRANSITION_DURATION_SEC: float = 1.00
DEFAULT_TRANSITION_DURATION_SEC: float = 0.40
MIN_MASTER_FADE_SEC: float = 0.10
MAX_MASTER_FADE_SEC: float = 5.00
DEFAULT_MASTER_FADE_SEC: float = 0.50

_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_WHITESPACE_RUN_RE = re.compile(r"\s+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_RESERVED_WIN_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


class TransitionType(str, Enum):
    """Supported transition effects between adjacent enabled segments in Merge mode."""

    HARD_CUT = "hard_cut"
    CROSS_DISSOLVE = "cross_dissolve"
    DIP_BLACK = "dip_black"
    DIP_WHITE = "dip_white"


class ExportMode(str, Enum):
    """Multi-segment export mode."""

    MERGE = "merge"
    BATCH_SPLIT = "batch_split"


def sanitize_segment_label(label: str, max_len: int = 40) -> str:
    """Sanitize a user segment label for safe Windows/POSIX filenames."""
    raw = str(label or "").strip()
    if not raw:
        return ""
    cleaned = _INVALID_FILENAME_CHARS_RE.sub("_", raw)
    cleaned = _WHITESPACE_RUN_RE.sub("_", cleaned)
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_ .")
    if not cleaned:
        return ""
    if max_len > 0 and len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("_ .")
    if not cleaned:
        return ""
    if cleaned.upper() in _RESERVED_WIN_NAMES:
        cleaned = f"{cleaned}_clip"
    return cleaned


def build_segment_output_filename(
    src_stem: str,
    index_1based: int,
    total_count: int,
    label: str,
    ext: str,
) -> str:
    """Build a Windows-safe batch-split segment output filename."""
    clean_stem = sanitize_segment_label(src_stem, max_len=120) or "video"
    clean_label = sanitize_segment_label(label, max_len=40)
    digits = max(2, len(str(max(1, int(total_count)))))
    idx_str = f"{max(1, int(index_1based)):0{digits}d}"
    norm_ext = str(ext or ".mp4").strip()
    if not norm_ext.startswith("."):
        norm_ext = f".{norm_ext}"
    if clean_label:
        return f"{clean_stem}_{idx_str}_{clean_label}{norm_ext}"
    return f"{clean_stem}_{idx_str}{norm_ext}"


def normalize_keep_ranges(
    keep_ranges: Sequence[tuple[float, float]] | None,
    duration: float,
    min_len: float = 0.05,
) -> list[tuple[float, float]]:
    """Clamp, filter, sort, and merge (start_sec, end_sec) keep intervals."""
    if not keep_ranges:
        return []
    dur = max(0.0, float(duration))
    valid: list[tuple[float, float]] = []
    for pair in keep_ranges:
        if pair is None or len(pair) < 2:
            continue
        s = max(0.0, float(pair[0]))
        e = float(pair[1])
        if dur > 0.0:
            s = min(s, dur)
            e = min(e, dur)
        if e - s >= min_len:
            valid.append((s, e))
    if not valid:
        return []
    valid.sort(key=lambda item: (item[0], item[1]))
    merged: list[tuple[float, float]] = [valid[0]]
    for s, e in valid[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e + 1e-4:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def is_range_covered_by(
    seg_start: float,
    seg_end: float,
    tracked_ranges: Sequence[tuple[float, float]] | None,
    tol: float = 0.15,
) -> bool:
    """Return True if [seg_start, seg_end] is covered by tracked_ranges (or None = full video)."""
    if tracked_ranges is None:
        return True
    s = float(seg_start)
    e = float(seg_end)
    if e <= s:
        return True
    merged = normalize_keep_ranges(tracked_ranges, duration=max(e, 1e9), min_len=0.0)
    if not merged:
        return False
    check_s = s + min(tol, 0.25 * (e - s))
    check_e = e - min(tol, 0.25 * (e - s))
    return any(ms <= check_s + 1e-6 and me >= check_e - 1e-6 for ms, me in merged)


def sample_timestamps_in_ranges(
    keep_ranges: Sequence[tuple[float, float]],
    num_samples: int,
) -> list[float]:
    """Distribute num_samples evenly across the total duration of keep_ranges."""
    n = max(1, int(num_samples))
    merged = normalize_keep_ranges(keep_ranges, duration=1e12, min_len=0.01)
    if not merged:
        return [0.0]

    total_dur = sum(e - s for s, e in merged)
    if total_dur <= 1e-4:
        return [merged[0][0]]

    if n == 1:
        offsets = [0.5 * total_dur]
    else:
        margin = min(0.5, total_dur * 0.05)
        start_off = margin
        end_off = max(start_off, total_dur - margin)
        if end_off <= start_off + 1e-6:
            offsets = [0.5 * total_dur] * n
        else:
            step = (end_off - start_off) / float(n - 1)
            offsets = [start_off + i * step for i in range(n)]

    result: list[float] = []
    for off in offsets:
        rem = max(0.0, min(total_dur, off))
        mapped = merged[-1][1]
        for s, e in merged:
            seg_len = e - s
            if rem <= seg_len + 1e-9:
                mapped = max(s, min(e, s + rem))
                break
            rem -= seg_len
        result.append(float(mapped))
    return result


def clamp_timestamp_to_ranges(
    ts: float,
    keep_ranges: Sequence[tuple[float, float]],
    edge_pad: float = 0.02,
) -> float:
    """Clamp timestamp into the nearest valid interval in keep_ranges."""
    merged = normalize_keep_ranges(keep_ranges, duration=1e12, min_len=0.01)
    if not merged:
        return max(0.0, float(ts))

    t = float(ts)
    best_t = merged[0][0]
    best_dist = float("inf")
    for s, e in merged:
        pad = min(edge_pad, 0.25 * (e - s))
        lo = s + pad
        hi = e - pad
        if lo <= t <= hi:
            return t
        cand = lo if t < lo else hi
        dist = abs(t - cand)
        if dist < best_dist:
            best_dist = dist
            best_t = cand
    return float(best_t)


def owning_range_for_timestamp(
    ts: float,
    keep_ranges: Sequence[tuple[float, float]],
) -> tuple[float, float] | None:
    """Return the normalized keep range (start, end) owning ts, or the nearest one."""
    merged = normalize_keep_ranges(keep_ranges, duration=1e12, min_len=0.01)
    if not merged:
        return None
    t = float(ts)
    for s, e in merged:
        if (s - 1e-4) <= t <= (e + 1e-4):
            return (float(s), float(e))
    best = merged[0]
    best_dist = float("inf")
    for s, e in merged:
        dist = (s - t) if t < s else (t - e if t > e else 0.0)
        if dist < best_dist:
            best_dist = dist
            best = (s, e)
    return (float(best[0]), float(best[1]))


def clamp_timestamp_to_owning_range(
    orig_ts: float,
    cand_ts: float,
    keep_ranges: Sequence[tuple[float, float]],
    edge_pad: float = 0.02,
) -> float:
    """Clamp cand_ts strictly within the single keep range that owns orig_ts."""
    owner = owning_range_for_timestamp(orig_ts, keep_ranges)
    if owner is None:
        return max(0.0, float(cand_ts))
    s, e = owner
    pad = min(edge_pad, 0.25 * max(0.0, e - s))
    lo = s + pad
    hi = max(lo, e - pad)
    return float(max(lo, min(hi, float(cand_ts))))


def clamp_transition_duration(
    requested_sec: float,
    seg_a_dur: float,
    seg_b_dur: float,
) -> float:
    """Clamp transition duration so adjacent transitions never overlap (>45% of shorter segment)."""
    req = max(0.0, float(requested_sec))
    shorter = max(0.0, min(float(seg_a_dur), float(seg_b_dur)))
    return min(req, 0.45 * shorter)


def resolve_master_fade_durations(
    total_duration_sec: float,
    intro_enabled: bool,
    intro_sec: float,
    outro_enabled: bool,
    outro_sec: float,
) -> tuple[float, float]:
    """Resolve effective (intro_sec, outro_sec) clamped proportionally so fades never overlap."""
    total = max(0.0, float(total_duration_sec))
    if total <= 1e-4:
        return (0.0, 0.0)
    d_in = max(0.0, min(MAX_MASTER_FADE_SEC, float(intro_sec))) if intro_enabled else 0.0
    d_out = max(0.0, min(MAX_MASTER_FADE_SEC, float(outro_sec))) if outro_enabled else 0.0
    if d_in <= 1e-6 and d_out <= 1e-6:
        return (0.0, 0.0)
    if d_in > 0.0 and d_out > 0.0:
        if (d_in + d_out) > total:
            scale = total / (d_in + d_out)
            d_in *= scale
            d_out *= scale
        return (d_in, d_out)
    return (min(d_in, total), min(d_out, total))


def evaluate_linear_fade_gain(
    out_t: float,
    total_duration_sec: float,
    eff_intro_sec: float,
    eff_outro_sec: float,
) -> float:
    """Evaluate linear master fade gain in [0.0, 1.0] for output timestamp out_t in [0, total_dur]."""
    total = max(0.0, float(total_duration_sec))
    if total <= 1e-4 or (eff_intro_sec <= 1e-6 and eff_outro_sec <= 1e-6):
        return 1.0
    t = max(0.0, min(total, float(out_t)))
    gain = 1.0
    if eff_intro_sec > 1e-6 and t < eff_intro_sec:
        gain = min(gain, max(0.0, t / eff_intro_sec))
    rem = total - t
    if eff_outro_sec > 1e-6 and rem < eff_outro_sec:
        gain = min(gain, max(0.0, rem / eff_outro_sec))
    return max(0.0, min(1.0, gain))


def evaluate_master_fade_gain(
    plan: SegmentPlan | None,
    pts: float,
    total_duration_sec: float | None = None,
) -> float:
    """Evaluate post-watermark master fade gain (0.0=black/silent, 1.0=normal) at source PTS."""
    if plan is None or not plan.has_master_fade():
        return 1.0
    enabled = plan.enabled_segments()
    if not enabled:
        return 1.0
    t = max(0.0, float(pts))

    # Batch Split: each enabled segment receives its own independent intro/outro fade
    if plan.export_mode == ExportMode.BATCH_SPLIT and len(enabled) > 1:
        tol = 0.03
        for seg in enabled:
            if (seg.start_sec - tol) <= t <= (seg.end_sec + tol):
                dur = seg.duration_sec
                eff_in, eff_out = resolve_master_fade_durations(
                    dur,
                    plan.intro_fade_enabled,
                    plan.intro_fade_sec,
                    plan.outro_fade_enabled,
                    plan.outro_fade_sec,
                )
                return evaluate_linear_fade_gain(t - seg.start_sec, dur, eff_in, eff_out)
        return 1.0

    # Single-segment or Merge mode: map source PTS to merged output timeline
    out_dur = plan.effective_duration_sec()
    if out_dur <= 1e-4 and total_duration_sec is not None:
        out_dur = max(0.0, float(total_duration_sec))
    if out_dur <= 1e-4:
        return 1.0

    eff_in, eff_out = resolve_master_fade_durations(
        out_dur,
        plan.intro_fade_enabled,
        plan.intro_fade_sec,
        plan.outro_fade_enabled,
        plan.outro_fade_sec,
    )
    if eff_in <= 1e-6 and eff_out <= 1e-6:
        return 1.0

    if len(enabled) == 1:
        seg = enabled[0]
        return evaluate_linear_fade_gain(t - seg.start_sec, out_dur, eff_in, eff_out)

    tol = 0.03
    acc = 0.0
    is_cross = plan.transition_type == TransitionType.CROSS_DISSOLVE
    for i, seg in enumerate(enabled):
        if i > 0 and is_cross:
            acc -= clamp_transition_duration(
                plan.transition_duration_sec,
                enabled[i - 1].duration_sec,
                seg.duration_sec,
            )
        if (seg.start_sec - tol) <= t <= (seg.end_sec + tol):
            local_t = max(0.0, min(seg.duration_sec, t - seg.start_sec))
            return evaluate_linear_fade_gain(acc + local_t, out_dur, eff_in, eff_out)
        acc += seg.duration_sec
    return 1.0


@dataclass
class VideoSegment:
    """Single timeline segment representing a kept (enabled) or skipped (disabled) span."""

    seg_id: str
    start_sec: float
    end_sec: float
    enabled: bool = True
    label: str = ""

    @property
    def duration_sec(self) -> float:
        return max(0.0, float(self.end_sec) - float(self.start_sec))

    def to_dict(self) -> dict[str, Any]:
        return {
            "seg_id": str(self.seg_id),
            "start_sec": round(float(self.start_sec), 6),
            "end_sec": round(float(self.end_sec), 6),
            "enabled": bool(self.enabled),
            "label": str(self.label),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], fallback_id: str = "seg_1") -> VideoSegment:
        s = max(0.0, float(data.get("start_sec", 0.0)))
        e = max(s, float(data.get("end_sec", s)))
        return cls(
            seg_id=str(data.get("seg_id") or fallback_id),
            start_sec=s,
            end_sec=e,
            enabled=bool(data.get("enabled", True)),
            label=str(data.get("label", ""))[:48],
        )


def _safe_transition_type(raw: Any) -> TransitionType:
    if isinstance(raw, TransitionType):
        return raw
    try:
        return TransitionType(str(raw))
    except Exception:
        return TransitionType.HARD_CUT


def _safe_export_mode(raw: Any) -> ExportMode:
    if isinstance(raw, ExportMode):
        return raw
    try:
        return ExportMode(str(raw))
    except Exception:
        return ExportMode.MERGE


@dataclass
class SegmentPlan:
    """Non-destructive multi-segment edit plan over a single source video."""

    duration_sec: float
    segments: list[VideoSegment] = field(default_factory=list)
    transition_type: TransitionType = TransitionType.HARD_CUT
    transition_duration_sec: float = DEFAULT_TRANSITION_DURATION_SEC
    export_mode: ExportMode = ExportMode.MERGE
    # v3.3.0 independent post-watermark Intro / Outro master fades (OFF by default)
    intro_fade_enabled: bool = False
    intro_fade_sec: float = DEFAULT_MASTER_FADE_SEC
    outro_fade_enabled: bool = False
    outro_fade_sec: float = DEFAULT_MASTER_FADE_SEC

    def __post_init__(self) -> None:
        self.duration_sec = max(0.0, float(self.duration_sec))
        self.transition_type = _safe_transition_type(self.transition_type)
        self.export_mode = _safe_export_mode(self.export_mode)
        self.transition_duration_sec = max(
            MIN_TRANSITION_DURATION_SEC,
            min(MAX_TRANSITION_DURATION_SEC, float(self.transition_duration_sec)),
        )
        self.intro_fade_enabled = bool(self.intro_fade_enabled)
        self.outro_fade_enabled = bool(self.outro_fade_enabled)
        self.intro_fade_sec = max(
            MIN_MASTER_FADE_SEC, min(MAX_MASTER_FADE_SEC, float(self.intro_fade_sec))
        )
        self.outro_fade_sec = max(
            MIN_MASTER_FADE_SEC, min(MAX_MASTER_FADE_SEC, float(self.outro_fade_sec))
        )
        if not self.segments:
            self.segments = [
                VideoSegment(
                    seg_id="seg_1",
                    start_sec=0.0,
                    end_sec=self.duration_sec,
                    enabled=True,
                    label="",
                )
            ]

    @classmethod
    def full_video(cls, duration_sec: float) -> SegmentPlan:
        """Create a default single enabled segment covering the entire video."""
        dur = max(0.0, float(duration_sec))
        return cls(
            duration_sec=dur,
            segments=[
                VideoSegment(
                    seg_id="seg_1",
                    start_sec=0.0,
                    end_sec=dur,
                    enabled=True,
                    label="",
                )
            ],
            transition_type=TransitionType.HARD_CUT,
            transition_duration_sec=DEFAULT_TRANSITION_DURATION_SEC,
            export_mode=ExportMode.MERGE,
        )

    def _next_seg_id(self) -> str:
        used = {s.seg_id for s in self.segments}
        idx = len(self.segments) + 1
        while f"seg_{idx}" in used:
            idx += 1
        return f"seg_{idx}"

    def enabled_segments(self) -> list[VideoSegment]:
        return [s for s in self.segments if s.enabled]

    def enabled_ranges(self) -> list[tuple[float, float]]:
        return [(s.start_sec, s.end_sec) for s in self.segments if s.enabled]

    def is_full_single_segment(self, tol: float = 0.05) -> bool:
        """Return True when no trim edit is active (1 enabled segment covering full video)."""
        if len(self.segments) != 1:
            return False
        seg = self.segments[0]
        if not seg.enabled:
            return False
        if seg.start_sec > tol:
            return False
        if self.duration_sec > 0.0 and seg.end_sec < max(0.0, self.duration_sec - tol):
            return False
        return True

    def find_segment_index_at(self, t: float, strict: bool = False) -> int:
        """Return index of segment containing t; when strict=True, returns -1 inside deleted gaps."""
        if not self.segments:
            return -1
        tt = max(0.0, min(self.duration_sec, float(t))) if self.duration_sec > 0.0 else max(0.0, float(t))
        for i, seg in enumerate(self.segments):
            if seg.start_sec - 1e-4 <= tt <= seg.end_sec + 1e-4:
                return i
        if strict:
            return -1
        for i, seg in enumerate(self.segments):
            if tt <= seg.end_sec + 1e-6 or i == len(self.segments) - 1:
                return i
        return len(self.segments) - 1

    def segment_index_at(self, t: float) -> int:
        """Return the index of the segment containing timestamp t (clamped to valid range)."""
        idx = self.find_segment_index_at(t, strict=False)
        return max(0, idx)

    def segment_index_by_id(self, seg_id: str) -> int:
        """Return the index of the segment matching seg_id, or -1 if not found."""
        target = str(seg_id)
        for i, seg in enumerate(self.segments):
            if seg.seg_id == target:
                return i
        return -1

    def _resolve_seg_index(self, index_or_id: int | str) -> int:
        if isinstance(index_or_id, str):
            return self.segment_index_by_id(index_or_id)
        idx = int(index_or_id)
        return idx if 0 <= idx < len(self.segments) else -1

    def segment_bound_limits(
        self,
        index_or_id: int | str,
        edge: str,
        min_dur: float = MIN_SEGMENT_DURATION_SEC,
    ) -> tuple[float, float]:
        """Return valid (min_sec, max_sec) bounds for an enabled segment edge."""
        idx = self._resolve_seg_index(index_or_id)
        if idx < 0:
            return (0.0, self.duration_sec)
        seg = self.segments[idx]
        md = max(0.01, float(min_dur))
        if edge == "start":
            hi = max(seg.start_sec, seg.end_sec - md)
            if idx == 0:
                lo = 0.0
            else:
                prev = self.segments[idx - 1]
                lo = prev.start_sec if not prev.enabled else prev.end_sec
            return (min(lo, hi), hi)
        if edge == "end":
            lo = min(seg.end_sec, seg.start_sec + md)
            if idx == len(self.segments) - 1:
                hi = self.duration_sec
            else:
                nxt = self.segments[idx + 1]
                hi = nxt.end_sec if not nxt.enabled else nxt.start_sec
            return (lo, max(lo, hi))
        return (seg.start_sec, seg.end_sec)

    def adjust_segment_bounds(
        self,
        index_or_id: int | str,
        new_start: float | None = None,
        new_end: float | None = None,
        min_dur: float = MIN_SEGMENT_DURATION_SEC,
    ) -> bool:
        """Fine-tune an enabled segment's start/end bounds without overlapping adjacent enabled spans."""
        idx = self._resolve_seg_index(index_or_id)
        if idx < 0 or self.duration_sec <= 0.0:
            return False
        if not self.segments[idx].enabled:
            return False

        target_id = self.segments[idx].seg_id
        changed = False
        eps = 1e-4

        if new_start is not None:
            idx = self.segment_index_by_id(target_id)
            if idx >= 0:
                lo, hi = self.segment_bound_limits(idx, "start", min_dur=min_dur)
                seg = self.segments[idx]
                clamped = max(lo, min(hi, float(new_start)))
                if abs(clamped - seg.start_sec) > eps:
                    if idx > 0 and not self.segments[idx - 1].enabled:
                        prev = self.segments[idx - 1]
                        contiguous = abs(prev.end_sec - seg.start_sec) <= eps
                        if clamped <= prev.start_sec + eps:
                            seg.start_sec = prev.start_sec
                            del self.segments[idx - 1]
                        elif clamped < prev.end_sec - eps or contiguous:
                            prev.end_sec = clamped
                            seg.start_sec = clamped
                        else:
                            seg.start_sec = clamped
                    else:
                        if clamped - seg.start_sec > eps:
                            # Insert disabled spacer only when shrinking away from a contiguous boundary
                            contiguous_left = (
                                (idx == 0 and seg.start_sec <= eps)
                                or (idx > 0 and abs(self.segments[idx - 1].end_sec - seg.start_sec) <= eps)
                            )
                            if contiguous_left:
                                gap = VideoSegment(
                                    seg_id=self._next_seg_id(),
                                    start_sec=seg.start_sec,
                                    end_sec=clamped,
                                    enabled=False,
                                    label="",
                                )
                                seg.start_sec = clamped
                                self.segments.insert(idx, gap)
                            else:
                                seg.start_sec = clamped
                        else:
                            # Expanding start into a deleted empty gap
                            seg.start_sec = clamped
                    changed = True

        if new_end is not None:
            idx = self.segment_index_by_id(target_id)
            if idx >= 0:
                lo, hi = self.segment_bound_limits(idx, "end", min_dur=min_dur)
                seg = self.segments[idx]
                clamped = max(lo, min(hi, float(new_end)))
                if abs(clamped - seg.end_sec) > eps:
                    if idx < len(self.segments) - 1 and not self.segments[idx + 1].enabled:
                        nxt = self.segments[idx + 1]
                        contiguous = abs(nxt.start_sec - seg.end_sec) <= eps
                        if nxt.end_sec - clamped <= eps:
                            seg.end_sec = nxt.end_sec
                            del self.segments[idx + 1]
                        elif clamped > nxt.start_sec + eps or contiguous:
                            seg.end_sec = clamped
                            nxt.start_sec = clamped
                        else:
                            seg.end_sec = clamped
                    else:
                        if seg.end_sec - clamped > eps:
                            contiguous_right = (
                                (idx == len(self.segments) - 1 and abs(self.duration_sec - seg.end_sec) <= eps)
                                or (
                                    idx < len(self.segments) - 1
                                    and abs(self.segments[idx + 1].start_sec - seg.end_sec) <= eps
                                )
                            )
                            if contiguous_right:
                                gap = VideoSegment(
                                    seg_id=self._next_seg_id(),
                                    start_sec=clamped,
                                    end_sec=seg.end_sec,
                                    enabled=False,
                                    label="",
                                )
                                seg.end_sec = clamped
                                self.segments.insert(idx + 1, gap)
                            else:
                                seg.end_sec = clamped
                        else:
                            # Expanding end into a deleted empty gap
                            seg.end_sec = clamped
                    changed = True

        return changed

    def set_in(self, t: float) -> bool:
        """Non-destructively mark everything before t as disabled, keeping [t, seg.end] enabled."""
        if not self.segments or self.duration_sec <= MIN_SEGMENT_DURATION_SEC:
            return False
        tt = max(0.0, min(self.duration_sec, float(t)))
        idx = self.find_segment_index_at(tt, strict=True)
        if idx < 0:
            # Playhead inside a deleted gap: disable strictly earlier segments if at least one stays enabled
            later_enabled = any(s.enabled and s.start_sec >= tt - 1e-4 for s in self.segments)
            if not later_enabled:
                return False
            changed = False
            for s in self.segments:
                if s.end_sec <= tt + 1e-4 and s.enabled:
                    s.enabled = False
                    changed = True
            return changed
        seg = self.segments[idx]

        # If playhead is near the boundary between segments, allow disabling strictly earlier ones
        if abs(tt - seg.start_sec) <= 1e-4:
            changed = False
            for i in range(idx):
                if self.segments[i].enabled:
                    self.segments[i].enabled = False
                    changed = True
            if not seg.enabled:
                seg.enabled = True
                changed = True
            return changed

        if (tt - seg.start_sec) < MIN_SEGMENT_DURATION_SEC or (seg.end_sec - tt) < MIN_SEGMENT_DURATION_SEC:
            return False

        left = VideoSegment(
            seg_id=self._next_seg_id(),
            start_sec=seg.start_sec,
            end_sec=tt,
            enabled=False,
            label="",
        )
        right = VideoSegment(
            seg_id=seg.seg_id,
            start_sec=tt,
            end_sec=seg.end_sec,
            enabled=True,
            label=seg.label,
        )
        for i in range(idx):
            self.segments[i].enabled = False
        self.segments[idx : idx + 1] = [left, right]
        return True

    def set_out(self, t: float) -> bool:
        """Non-destructively mark everything after t as disabled, keeping [seg.start, t] enabled."""
        if not self.segments or self.duration_sec <= MIN_SEGMENT_DURATION_SEC:
            return False
        tt = max(0.0, min(self.duration_sec, float(t)))
        idx = self.find_segment_index_at(tt, strict=True)
        if idx < 0:
            # Playhead inside a deleted gap: disable strictly later segments if at least one stays enabled
            earlier_enabled = any(s.enabled and s.end_sec <= tt + 1e-4 for s in self.segments)
            if not earlier_enabled:
                return False
            changed = False
            for s in self.segments:
                if s.start_sec >= tt - 1e-4 and s.enabled:
                    s.enabled = False
                    changed = True
            return changed
        seg = self.segments[idx]

        if abs(tt - seg.end_sec) <= 1e-4:
            changed = False
            for i in range(idx + 1, len(self.segments)):
                if self.segments[i].enabled:
                    self.segments[i].enabled = False
                    changed = True
            if not seg.enabled:
                seg.enabled = True
                changed = True
            return changed

        if (tt - seg.start_sec) < MIN_SEGMENT_DURATION_SEC or (seg.end_sec - tt) < MIN_SEGMENT_DURATION_SEC:
            return False

        left = VideoSegment(
            seg_id=seg.seg_id,
            start_sec=seg.start_sec,
            end_sec=tt,
            enabled=True,
            label=seg.label,
        )
        right = VideoSegment(
            seg_id=self._next_seg_id(),
            start_sec=tt,
            end_sec=seg.end_sec,
            enabled=False,
            label="",
        )
        for i in range(idx + 1, len(self.segments)):
            self.segments[i].enabled = False
        self.segments[idx : idx + 1] = [left, right]
        return True

    def split_at(self, t: float) -> bool:
        """Split the segment containing t into two segments keeping enabled state."""
        if not self.segments or self.duration_sec <= 2.0 * MIN_SEGMENT_DURATION_SEC:
            return False
        tt = max(0.0, min(self.duration_sec, float(t)))
        idx = self.find_segment_index_at(tt, strict=True)
        if idx < 0:
            return False
        seg = self.segments[idx]
        if (tt - seg.start_sec) < MIN_SEGMENT_DURATION_SEC or (seg.end_sec - tt) < MIN_SEGMENT_DURATION_SEC:
            return False

        left = VideoSegment(
            seg_id=seg.seg_id,
            start_sec=seg.start_sec,
            end_sec=tt,
            enabled=seg.enabled,
            label=seg.label,
        )
        right = VideoSegment(
            seg_id=self._next_seg_id(),
            start_sec=tt,
            end_sec=seg.end_sec,
            enabled=seg.enabled,
            label="",
        )
        self.segments[idx : idx + 1] = [left, right]
        return True

    def can_delete_segment(self, index_or_id: int | str) -> bool:
        """Return True if segment can be removed while keeping >=1 segment and >=1 enabled segment."""
        if len(self.segments) <= 1:
            return False
        idx = self._resolve_seg_index(index_or_id)
        if idx < 0:
            return False
        seg = self.segments[idx]
        if seg.enabled and len(self.enabled_segments()) <= 1:
            return False
        return True

    def delete_segment(self, index_or_id: int | str) -> bool:
        """Non-destructively remove a segment from the plan (Undo-safe, keeps >=1 enabled segment)."""
        if not self.can_delete_segment(index_or_id):
            return False
        idx = self._resolve_seg_index(index_or_id)
        del self.segments[idx]
        return True

    def set_segment_enabled(self, index: int, enabled: bool) -> bool:
        """Enable/disable a segment while guaranteeing at least one enabled segment remains."""
        if not (0 <= index < len(self.segments)):
            return False
        seg = self.segments[index]
        target = bool(enabled)
        if seg.enabled == target:
            return False
        if not target and len(self.enabled_segments()) <= 1:
            return False
        seg.enabled = target
        return True

    def toggle_segment_enabled(self, index: int) -> bool:
        """Toggle enabled state of a segment (refuses to disable the last enabled segment)."""
        if not (0 <= index < len(self.segments)):
            return False
        return self.set_segment_enabled(index, not self.segments[index].enabled)

    def set_segment_label(self, index: int, label: str) -> bool:
        """Update short label for a segment (used as batch export filename suffix)."""
        if not (0 <= index < len(self.segments)):
            return False
        new_lbl = str(label or "").strip()[:48]
        if self.segments[index].label == new_lbl:
            return False
        self.segments[index].label = new_lbl
        return True

    def set_transition(
        self,
        transition_type: TransitionType | str,
        duration_sec: float | None = None,
    ) -> bool:
        """Update transition type and optional duration (clamped to 0.20s-1.00s)."""
        new_type = _safe_transition_type(transition_type)
        new_dur = self.transition_duration_sec
        if duration_sec is not None:
            new_dur = max(
                MIN_TRANSITION_DURATION_SEC,
                min(MAX_TRANSITION_DURATION_SEC, float(duration_sec)),
            )
        changed = (new_type != self.transition_type) or (abs(new_dur - self.transition_duration_sec) > 1e-6)
        self.transition_type = new_type
        self.transition_duration_sec = new_dur
        return changed

    def set_export_mode(self, mode: ExportMode | str) -> bool:
        """Switch between merge and batch_split export modes."""
        new_mode = _safe_export_mode(mode)
        changed = new_mode != self.export_mode
        self.export_mode = new_mode
        return changed

    def has_master_fade(self) -> bool:
        """Return True when either intro fade-in or outro fade-out is enabled."""
        return bool(self.intro_fade_enabled or self.outro_fade_enabled)

    def set_master_fade(
        self,
        intro_enabled: bool | None = None,
        intro_sec: float | None = None,
        outro_enabled: bool | None = None,
        outro_sec: float | None = None,
    ) -> bool:
        """Update independent Intro/Outro master fade settings and return True if changed."""
        new_in_en = self.intro_fade_enabled if intro_enabled is None else bool(intro_enabled)
        new_out_en = self.outro_fade_enabled if outro_enabled is None else bool(outro_enabled)
        new_in_s = (
            self.intro_fade_sec
            if intro_sec is None
            else max(MIN_MASTER_FADE_SEC, min(MAX_MASTER_FADE_SEC, float(intro_sec)))
        )
        new_out_s = (
            self.outro_fade_sec
            if outro_sec is None
            else max(MIN_MASTER_FADE_SEC, min(MAX_MASTER_FADE_SEC, float(outro_sec)))
        )
        changed = (
            new_in_en != self.intro_fade_enabled
            or new_out_en != self.outro_fade_enabled
            or abs(new_in_s - self.intro_fade_sec) > 1e-6
            or abs(new_out_s - self.outro_fade_sec) > 1e-6
        )
        self.intro_fade_enabled = new_in_en
        self.outro_fade_enabled = new_out_en
        self.intro_fade_sec = new_in_s
        self.outro_fade_sec = new_out_s
        return changed

    def reset_full(self) -> bool:
        """Reset segment list to a single enabled segment spanning the full video."""
        if self.is_full_single_segment() and not self.segments[0].label:
            return False
        self.segments = [
            VideoSegment(
                seg_id="seg_1",
                start_sec=0.0,
                end_sec=self.duration_sec,
                enabled=True,
                label="",
            )
        ]
        return True

    def effective_duration_sec(self) -> float:
        """Compute total output duration accounting for enabled spans and cross-dissolve overlaps."""
        enabled = self.enabled_segments()
        if not enabled:
            return 0.0
        total = sum(s.duration_sec for s in enabled)
        if (
            self.export_mode == ExportMode.MERGE
            and self.transition_type == TransitionType.CROSS_DISSOLVE
            and len(enabled) > 1
        ):
            for a, b in zip(enabled, enabled[1:]):
                total -= clamp_transition_duration(
                    self.transition_duration_sec, a.duration_sec, b.duration_sec
                )
        return max(0.0, total)

    # ------------------------------------------------------------------
    # WYSIWYG Preview Playback Helpers
    # ------------------------------------------------------------------

    def resolve_playback_start(self, pts: float, eps: float = 0.04) -> float | None:
        """Resolve a valid playback start timestamp inside enabled segments."""
        enabled = self.enabled_segments()
        if not enabled:
            return None
        t = max(0.0, float(pts))
        for seg in enabled:
            if seg.start_sec - eps <= t < seg.end_sec - eps:
                return max(seg.start_sec, t)
        for seg in enabled:
            if seg.start_sec > t - eps:
                return seg.start_sec
        return enabled[0].start_sec

    def resolve_playback_tick(
        self, pts: float, fps: float = 30.0
    ) -> tuple[str, float | None]:
        """Return ('continue', None), ('jump', next_start_sec), or ('stop', end_sec)."""
        if self.is_full_single_segment():
            return ("continue", None)
        enabled = self.enabled_segments()
        if not enabled:
            return ("stop", 0.0)

        frame_dt = 1.0 / max(1.0, float(fps))
        t = float(pts)

        for i, seg in enumerate(enabled):
            if seg.start_sec - 1.5 * frame_dt <= t < seg.end_sec - 0.5 * frame_dt:
                return ("continue", None)
            if seg.end_sec - 0.5 * frame_dt <= t <= seg.end_sec + 1.5 * frame_dt:
                nxt = enabled[i + 1] if (i + 1) < len(enabled) else None
                if nxt is None:
                    return ("stop", seg.end_sec)
                if abs(nxt.start_sec - seg.end_sec) <= 1.5 * frame_dt:
                    return ("continue", None)
                return ("jump", nxt.start_sec)

        # Playhead is currently inside a disabled gap or before first / after last enabled segment
        for seg in enabled:
            if seg.start_sec > t - 0.5 * frame_dt:
                if abs(seg.start_sec - t) <= 1.5 * frame_dt:
                    return ("continue", None)
                return ("jump", seg.start_sec)
        return ("stop", enabled[-1].end_sec)

    # ------------------------------------------------------------------
    # Serialization (for 60-step Undo/Redo snapshots)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_sec": round(float(self.duration_sec), 6),
            "segments": [s.to_dict() for s in self.segments],
            "transition_type": self.transition_type.value,
            "transition_duration_sec": round(float(self.transition_duration_sec), 4),
            "export_mode": self.export_mode.value,
            "intro_fade_enabled": bool(self.intro_fade_enabled),
            "intro_fade_sec": round(float(self.intro_fade_sec), 4),
            "outro_fade_enabled": bool(self.outro_fade_enabled),
            "outro_fade_sec": round(float(self.outro_fade_sec), 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], duration_fallback: float = 0.0) -> SegmentPlan:
        dur = max(0.0, float(data.get("duration_sec", duration_fallback)))
        raw_segs = data.get("segments") or []
        segs: list[VideoSegment] = []
        if isinstance(raw_segs, list):
            for i, item in enumerate(raw_segs):
                if isinstance(item, dict):
                    seg = VideoSegment.from_dict(item, fallback_id=f"seg_{i + 1}")
                    if dur > 0.0:
                        seg.start_sec = min(seg.start_sec, dur)
                        seg.end_sec = min(seg.end_sec, dur)
                    if seg.end_sec > seg.start_sec + 1e-4 or len(raw_segs) == 1:
                        segs.append(seg)
        if not segs:
            plan = cls.full_video(dur)
            plan.set_master_fade(
                intro_enabled=bool(data.get("intro_fade_enabled", False)),
                intro_sec=float(data.get("intro_fade_sec", DEFAULT_MASTER_FADE_SEC)),
                outro_enabled=bool(data.get("outro_fade_enabled", False)),
                outro_sec=float(data.get("outro_fade_sec", DEFAULT_MASTER_FADE_SEC)),
            )
            return plan
        segs.sort(key=lambda s: (s.start_sec, s.end_sec))
        if not any(s.enabled for s in segs):
            segs[0].enabled = True
        return cls(
            duration_sec=dur,
            segments=segs,
            transition_type=_safe_transition_type(data.get("transition_type", TransitionType.HARD_CUT.value)),
            transition_duration_sec=float(data.get("transition_duration_sec", DEFAULT_TRANSITION_DURATION_SEC)),
            export_mode=_safe_export_mode(data.get("export_mode", ExportMode.MERGE.value)),
            intro_fade_enabled=bool(data.get("intro_fade_enabled", False)),
            intro_fade_sec=float(data.get("intro_fade_sec", DEFAULT_MASTER_FADE_SEC)),
            outro_fade_enabled=bool(data.get("outro_fade_enabled", False)),
            outro_fade_sec=float(data.get("outro_fade_sec", DEFAULT_MASTER_FADE_SEC)),
        )
