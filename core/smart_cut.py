"""Pure-Python anti-fragmentation interval merger and Smart Cut Advisor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .segments import (
    DEFAULT_TRANSITION_DURATION_SEC,
    MIN_SEGMENT_DURATION_SEC,
    ExportMode,
    SegmentPlan,
    TransitionType,
    VideoSegment,
)

DEFAULT_SMART_CUT_MIN_GAP_SEC: float = 10.0
DEFAULT_SMART_CUT_MIN_CLIP_SEC: float = 3.0
DEFAULT_SMART_CUT_PADDING_SEC: float = 0.5

_PRESENT_TRACK_STATES: frozenset[str] = frozenset(
    {"locked_face", "locked_body", "locked_manual", "interpolated"}
)


@dataclass
class CutAdvisorParams:
    """Anti-fragmentation thresholds for Smart Cut Advisor."""

    min_missing_gap_sec: float = DEFAULT_SMART_CUT_MIN_GAP_SEC
    min_clip_duration_sec: float = DEFAULT_SMART_CUT_MIN_CLIP_SEC
    padding_sec: float = DEFAULT_SMART_CUT_PADDING_SEC


@dataclass
class SmartCutSuggestion:
    """Non-destructive suggested split plan produced by interval merging."""

    has_suggestion: bool
    duration_sec: float
    keep_ranges: list[tuple[float, float]]
    missing_ranges: list[tuple[float, float]]
    total_keep_sec: float
    total_missing_sec: float
    suggested_plan: SegmentPlan


def _fallback_full_suggestion(
    dur: float,
    transition_type: TransitionType,
    transition_duration_sec: float,
    export_mode: ExportMode,
) -> SmartCutSuggestion:
    keep = [(0.0, dur)] if dur > 0.0 else []
    plan = SegmentPlan(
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
        transition_type=transition_type,
        transition_duration_sec=transition_duration_sec,
        export_mode=export_mode,
    )
    return SmartCutSuggestion(
        has_suggestion=False,
        duration_sec=dur,
        keep_ranges=keep,
        missing_ranges=[],
        total_keep_sec=dur,
        total_missing_sec=0.0,
        suggested_plan=plan,
    )


def merge_presence_intervals(
    present_spans: Sequence[tuple[float, float]],
    duration_sec: float,
    merge_gap_sec: float = DEFAULT_SMART_CUT_MIN_GAP_SEC,
    min_clip_sec: float = DEFAULT_SMART_CUT_MIN_CLIP_SEC,
    padding_sec: float = DEFAULT_SMART_CUT_PADDING_SEC,
    micro_blip_sec: float = 0.0,
    transition_type: TransitionType = TransitionType.HARD_CUT,
    transition_duration_sec: float = DEFAULT_TRANSITION_DURATION_SEC,
    export_mode: ExportMode = ExportMode.MERGE,
) -> SmartCutSuggestion:
    """Merge raw presence spans into coherent keep/missing ranges without fragmentation."""
    dur = max(0.0, float(duration_sec))
    gap_thresh = max(0.0, float(merge_gap_sec))
    min_clip = max(0.0, float(min_clip_sec))
    pad = max(0.0, float(padding_sec))
    blip = max(0.0, float(micro_blip_sec))

    if dur <= 1e-4:
        return _fallback_full_suggestion(
            dur, transition_type, transition_duration_sec, export_mode
        )

    # 1) Clamp, filter invalid, sort, and union overlapping/touching spans
    raw: list[tuple[float, float]] = []
    for pair in present_spans:
        if pair is None or len(pair) < 2:
            continue
        s = max(0.0, min(dur, float(pair[0])))
        e = max(0.0, min(dur, float(pair[1])))
        if e > s + 1e-5:
            raw.append((s, e))

    if not raw:
        return _fallback_full_suggestion(
            dur, transition_type, transition_duration_sec, export_mode
        )

    raw.sort(key=lambda item: (item[0], item[1]))
    normalized: list[tuple[float, float]] = [raw[0]]
    for s, e in raw[1:]:
        ps, pe = normalized[-1]
        if s <= pe + 1e-4:
            normalized[-1] = (ps, max(pe, e))
        else:
            normalized.append((s, e))

    # 2) Optional isolated micro-blip rejection before gap merging
    if blip > 0.0 and len(normalized) > 1:
        isolation_gap = max(1.0, 2.0 * blip)
        filtered: list[tuple[float, float]] = []
        n_norm = len(normalized)
        for i, (s, e) in enumerate(normalized):
            if (e - s) < blip:
                left_gap = (s - normalized[i - 1][1]) if i > 0 else float("inf")
                right_gap = (normalized[i + 1][0] - e) if (i + 1) < n_norm else float("inf")
                if left_gap >= isolation_gap and right_gap >= isolation_gap:
                    continue
            filtered.append((s, e))
        normalized = filtered

    if not normalized:
        return _fallback_full_suggestion(
            dur, transition_type, transition_duration_sec, export_mode
        )

    # 3) Merge short gaps (< merge_gap_sec)
    merged: list[tuple[float, float]] = [normalized[0]]
    for s, e in normalized[1:]:
        ps, pe = merged[-1]
        if (s - pe) < gap_thresh:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))

    # 4) Filter short noise clips (< min_clip_sec)
    kept = [(s, e) for s, e in merged if (e - s) >= min_clip]

    # 5) Safety fallback if nothing survives
    if not kept:
        return _fallback_full_suggestion(
            dur, transition_type, transition_duration_sec, export_mode
        )

    # 6) Apply symmetric natural padding clamped to [0, dur]
    padded = [(max(0.0, s - pad), min(dur, e + pad)) for s, e in kept]

    # 7) Re-merge overlapping or near-touching padded spans
    join_tol = max(MIN_SEGMENT_DURATION_SEC, 0.25)
    final_keep: list[tuple[float, float]] = [padded[0]]
    for s, e in padded[1:]:
        ps, pe = final_keep[-1]
        if (s - pe) <= join_tol:
            final_keep[-1] = (ps, max(pe, e))
        else:
            final_keep.append((s, e))

    # Snap tiny edge slivers cleanly to video bounds
    if final_keep[0][0] < MIN_SEGMENT_DURATION_SEC:
        final_keep[0] = (0.0, final_keep[0][1])
    if (dur - final_keep[-1][1]) < MIN_SEGMENT_DURATION_SEC:
        final_keep[-1] = (final_keep[-1][0], dur)

    # 8) Build contiguous enabled/disabled segments covering [0.0, dur]
    segments: list[VideoSegment] = []
    missing_ranges: list[tuple[float, float]] = []
    keep_ranges: list[tuple[float, float]] = []
    cursor = 0.0
    seg_idx = 1

    for ks, ke in final_keep:
        gap_len = ks - cursor
        if gap_len >= MIN_SEGMENT_DURATION_SEC:
            missing_ranges.append((cursor, ks))
            segments.append(
                VideoSegment(
                    seg_id=f"seg_{seg_idx}",
                    start_sec=cursor,
                    end_sec=ks,
                    enabled=False,
                    label="",
                )
            )
            seg_idx += 1
        else:
            ks = cursor
        if ke > ks + 1e-5:
            keep_ranges.append((ks, ke))
            segments.append(
                VideoSegment(
                    seg_id=f"seg_{seg_idx}",
                    start_sec=ks,
                    end_sec=ke,
                    enabled=True,
                    label="",
                )
            )
            seg_idx += 1
        cursor = ke

    if (dur - cursor) >= MIN_SEGMENT_DURATION_SEC:
        missing_ranges.append((cursor, dur))
        segments.append(
            VideoSegment(
                seg_id=f"seg_{seg_idx}",
                start_sec=cursor,
                end_sec=dur,
                enabled=False,
                label="",
            )
        )
    elif segments:
        segments[-1].end_sec = dur
        if segments[-1].enabled and keep_ranges:
            keep_ranges[-1] = (keep_ranges[-1][0], dur)

    if not segments or not any(s.enabled for s in segments):
        return _fallback_full_suggestion(
            dur, transition_type, transition_duration_sec, export_mode
        )

    total_keep = sum(e - s for s, e in keep_ranges)
    total_missing = sum(e - s for s, e in missing_ranges)
    has_suggestion = bool(missing_ranges and total_missing >= MIN_SEGMENT_DURATION_SEC)

    plan = SegmentPlan(
        duration_sec=dur,
        segments=segments,
        transition_type=transition_type,
        transition_duration_sec=transition_duration_sec,
        export_mode=export_mode,
    )
    return SmartCutSuggestion(
        has_suggestion=has_suggestion,
        duration_sec=dur,
        keep_ranges=keep_ranges,
        missing_ranges=missing_ranges,
        total_keep_sec=total_keep,
        total_missing_sec=total_missing,
        suggested_plan=plan,
    )


def analyze_track_for_smart_cuts(
    track_result: Any,
    params: CutAdvisorParams | None = None,
    base_plan: SegmentPlan | None = None,
) -> SmartCutSuggestion:
    """Analyze a TrackResult (zero AI cost) for long target-absent intervals."""
    p = params or CutAdvisorParams()
    t_type = base_plan.transition_type if base_plan is not None else TransitionType.HARD_CUT
    t_dur = (
        base_plan.transition_duration_sec
        if base_plan is not None
        else DEFAULT_TRANSITION_DURATION_SEC
    )
    e_mode = base_plan.export_mode if base_plan is not None else ExportMode.MERGE

    frames = getattr(track_result, "frames", None) or []
    meta = getattr(track_result, "video_meta", None)
    fps = float(getattr(meta, "fps", 30.0) or 30.0)
    frame_dt = 1.0 / max(1.0, fps)
    meta_dur = float(getattr(meta, "duration", 0.0) or 0.0)
    last_end = (float(frames[-1].pts) + frame_dt) if frames else 0.0
    duration_sec = max(meta_dur, last_end)

    if not frames or duration_sec <= 1e-4:
        return _fallback_full_suggestion(duration_sec, t_type, t_dur, e_mode)

    present_spans: list[tuple[float, float]] = []
    n = len(frames)
    i = 0
    while i < n:
        if getattr(frames[i], "state", "") not in _PRESENT_TRACK_STATES:
            i += 1
            continue
        start_i = i
        while i + 1 < n and getattr(frames[i + 1], "state", "") in _PRESENT_TRACK_STATES:
            i += 1
        end_i = i
        s_pts = max(0.0, float(frames[start_i].pts))
        e_pts = min(duration_sec, float(frames[end_i].pts) + frame_dt)
        if e_pts > s_pts + 1e-5:
            present_spans.append((s_pts, e_pts))
        i += 1

    return merge_presence_intervals(
        present_spans=present_spans,
        duration_sec=duration_sec,
        merge_gap_sec=p.min_missing_gap_sec,
        min_clip_sec=p.min_clip_duration_sec,
        padding_sec=p.padding_sec,
        micro_blip_sec=0.5,
        transition_type=t_type,
        transition_duration_sec=t_dur,
        export_mode=e_mode,
    )
