"""Zero-Qt project persistence (.afproj) for AutoFancam Studio.

Stores complete studio workspace state in a single atomic gzip-compressed JSON
file (with automatic plaintext JSON read compatibility):
  - Source video absolute + relative paths and resolution/duration fingerprint
  - Compact array-encoded TrackResult (0-second reopen without re-tracking)
  - Base64 float32 IdentityBank & SessionImpostorExclusions (zero pickle, Re-Lock ready)
  - SegmentPlan, StudioPreset dict (including HDR->SDR & export settings), and ui_state
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
import gzip
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence
import uuid

import numpy as np

from .paths import APP_VERSION
from .reid import BodyFeature
from .sampler import IdentityBank, IdentitySampleRecord
from .segments import SegmentPlan
from .tracker import (
    ExcludedImpostorEntry,
    ManualAnchor,
    SessionImpostorExclusions,
    TrackFrame,
    TrackResult,
    TrackerConfig,
    TrackingTiming,
    WarningMarker,
    classify_warning_severity,
)
from .video_io import ColorMetadata, VideoMetadata

PROJECT_EXTENSION: str = ".afproj"
PROJECT_MAGIC: str = "autofancam_studio_project"
PROJECT_SCHEMA_VERSION: int = 1
_GZIP_MAGIC: bytes = b"\x1f\x8b"


class ProjectFormatError(ValueError):
    """Raised when a .afproj file is malformed or uses an unsupported schema version."""


# ---------------------------------------------------------------------------
# Safe NumPy float32 <-> base64 helpers (zero pickle)
# ---------------------------------------------------------------------------


def encode_f32_array(arr: np.ndarray | None) -> dict[str, Any] | None:
    """Encode a NumPy array as little-endian float32 base64 dict (zero pickle)."""
    if arr is None:
        return None
    a = np.ascontiguousarray(arr, dtype="<f4")
    return {
        "shape": [int(d) for d in a.shape],
        "dtype": "float32",
        "b64": base64.b64encode(a.tobytes()).decode("ascii"),
    }


def decode_f32_array(obj: Any) -> np.ndarray | None:
    """Decode a base64 float32 dict (or fallback JSON list) into a float32 ndarray."""
    if obj is None:
        return None
    if isinstance(obj, dict) and "b64" in obj:
        shape_raw = obj.get("shape")
        if not isinstance(shape_raw, list) or not all(
            isinstance(d, int) and d >= 0 for d in shape_raw
        ):
            raise ProjectFormatError("Invalid encoded float32 array shape.")
        raw = base64.b64decode(str(obj["b64"]).encode("ascii"))
        expected_elems = 1
        for d in shape_raw:
            expected_elems *= d
        if len(raw) != expected_elems * 4:
            raise ProjectFormatError(
                f"Encoded float32 byte length mismatch: expected {expected_elems * 4}, got {len(raw)}."
            )
        return np.frombuffer(raw, dtype="<f4").reshape(tuple(shape_raw)).astype(np.float32, copy=True)
    if isinstance(obj, (list, tuple)):
        return np.asarray(obj, dtype=np.float32)
    raise ProjectFormatError(f"Unsupported array encoding type: {type(obj).__name__}")


def _finite_round(val: Any, ndigits: int = 4, fallback: float = 0.0) -> float:
    try:
        fv = float(val)
    except Exception:
        return fallback
    if not math.isfinite(fv):
        return fallback
    return round(fv, ndigits)


def _sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _round_box(box: Sequence[float] | None, ndigits: int = 3) -> list[float] | None:
    if box is None or len(box) < 4:
        return None
    return [_finite_round(box[i], ndigits) for i in range(4)]


def _parse_box(raw: Any) -> tuple[float, float, float, float] | None:
    if raw is None or not isinstance(raw, (list, tuple)) or len(raw) < 4:
        return None
    return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))


# ---------------------------------------------------------------------------
# Source Video Fingerprint & Relink Helpers
# ---------------------------------------------------------------------------


@dataclass
class SourceVideoRef:
    """Source video location and media fingerprint for portable loading and Relink checks."""

    abs_path: str = ""
    rel_path: str | None = None
    file_name: str = ""
    width: int = 0
    height: int = 0
    fps: float = 0.0
    duration: float = 0.0
    frame_count_estimate: int = 0
    file_size_bytes: int | None = None
    rotation: int = 0

    @classmethod
    def from_video_meta(
        cls,
        video_path: str | Path,
        meta: VideoMetadata | None = None,
        project_dir: str | Path | None = None,
    ) -> SourceVideoRef:
        vp = Path(video_path).resolve()
        rel_path: str | None = None
        if project_dir is not None:
            try:
                rel_raw = os.path.relpath(str(vp), str(Path(project_dir).resolve()))
                rel_path = Path(rel_raw).as_posix()
            except ValueError:
                rel_path = None
        file_size: int | None = None
        if meta is not None and meta.file_size_bytes is not None:
            file_size = int(meta.file_size_bytes)
        else:
            try:
                if vp.is_file():
                    file_size = int(vp.stat().st_size)
            except OSError:
                file_size = None
        return cls(
            abs_path=str(vp),
            rel_path=rel_path,
            file_name=vp.name,
            width=int(meta.width) if meta is not None else 0,
            height=int(meta.height) if meta is not None else 0,
            fps=round(float(meta.fps), 4) if meta is not None else 0.0,
            duration=round(float(meta.duration), 4) if meta is not None else 0.0,
            frame_count_estimate=int(meta.frame_count_estimate) if meta is not None else 0,
            file_size_bytes=file_size,
            rotation=int(meta.rotation) if meta is not None else 0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "abs_path": str(self.abs_path),
            "rel_path": self.rel_path,
            "file_name": str(self.file_name),
            "width": int(self.width),
            "height": int(self.height),
            "fps": float(self.fps),
            "duration": float(self.duration),
            "frame_count_estimate": int(self.frame_count_estimate),
            "file_size_bytes": int(self.file_size_bytes) if self.file_size_bytes is not None else None,
            "rotation": int(self.rotation),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceVideoRef:
        if not isinstance(data, dict):
            return cls()
        abs_p = str(data.get("abs_path", "") or "")
        fname = str(data.get("file_name", "") or "")
        if not fname and abs_p:
            fname = Path(abs_p).name
        rel_raw = data.get("rel_path")
        rel_p = str(rel_raw) if isinstance(rel_raw, str) and rel_raw.strip() else None
        size_raw = data.get("file_size_bytes")
        size_val = int(size_raw) if size_raw is not None else None
        return cls(
            abs_path=abs_p,
            rel_path=rel_p,
            file_name=fname,
            width=int(data.get("width", 0) or 0),
            height=int(data.get("height", 0) or 0),
            fps=float(data.get("fps", 0.0) or 0.0),
            duration=float(data.get("duration", 0.0) or 0.0),
            frame_count_estimate=int(data.get("frame_count_estimate", 0) or 0),
            file_size_bytes=size_val,
            rotation=int(data.get("rotation", 0) or 0),
        )


@dataclass
class SourceMismatchReport:
    """Comparison result between saved project source fingerprint and a candidate video."""

    is_compatible: bool
    resolution_mismatch: bool
    duration_mismatch: bool
    fps_mismatch: bool
    expected_res: tuple[int, int]
    actual_res: tuple[int, int]
    expected_duration: float
    actual_duration: float
    duration_diff_sec: float


def resolve_source_video_path(
    source_ref: SourceVideoRef,
    project_path: str | Path | None = None,
) -> Path | None:
    """Resolve source video via absolute path, project-relative path, or sibling filename."""
    candidates: list[Path] = []
    if source_ref.abs_path:
        candidates.append(Path(source_ref.abs_path))
    if project_path is not None:
        proj_dir = Path(project_path).resolve().parent
        if source_ref.rel_path:
            candidates.append((proj_dir / Path(source_ref.rel_path)).resolve())
        if source_ref.file_name:
            candidates.append((proj_dir / source_ref.file_name).resolve())

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            if cand.is_file():
                return cand.resolve()
        except OSError:
            continue
    return None


def check_source_video_compatibility(
    expected: SourceVideoRef,
    actual_meta: VideoMetadata,
    duration_abs_tol_sec: float = 1.0,
    duration_rel_tol: float = 0.02,
    fps_tol: float = 0.75,
) -> SourceMismatchReport:
    """Check if a relinked/resolved video matches the saved project's resolution & duration."""
    exp_w, exp_h = int(expected.width), int(expected.height)
    act_w, act_h = int(actual_meta.width), int(actual_meta.height)
    res_mismatch = bool(exp_w > 0 and exp_h > 0 and (exp_w != act_w or exp_h != act_h))

    exp_dur = max(0.0, float(expected.duration))
    act_dur = max(0.0, float(actual_meta.duration))
    dur_diff = abs(act_dur - exp_dur)
    dur_tol = max(float(duration_abs_tol_sec), exp_dur * float(duration_rel_tol))
    dur_mismatch = bool(exp_dur > 0.0 and dur_diff > dur_tol)

    exp_fps = float(expected.fps)
    act_fps = float(actual_meta.fps)
    fps_mismatch = bool(exp_fps > 0.0 and act_fps > 0.0 and abs(act_fps - exp_fps) > float(fps_tol))

    is_compat = (not res_mismatch) and (not dur_mismatch)
    return SourceMismatchReport(
        is_compatible=is_compat,
        resolution_mismatch=res_mismatch,
        duration_mismatch=dur_mismatch,
        fps_mismatch=fps_mismatch,
        expected_res=(exp_w, exp_h),
        actual_res=(act_w, act_h),
        expected_duration=exp_dur,
        actual_duration=act_dur,
        duration_diff_sec=dur_diff,
    )


# ---------------------------------------------------------------------------
# IdentityBank & SessionImpostorExclusions Serialization (zero pickle)
# ---------------------------------------------------------------------------


def serialize_identity_bank(bank: IdentityBank) -> dict[str, Any]:
    """Serialize IdentityBank with base64 float32 NumPy embeddings (zero pickle)."""
    return {
        "face_embeddings": [encode_f32_array(e) for e in bank.face_embeddings],
        "negative_face_embeddings": [encode_f32_array(e) for e in bank.negative_face_embeddings],
        "body_embeddings": [encode_f32_array(e) for e in bank.body_embeddings],
        "color_descriptors": [encode_f32_array(e) for e in bank.color_descriptors],
        "negative_body_embeddings": [encode_f32_array(e) for e in bank.negative_body_embeddings],
        "negative_color_descriptors": [
            encode_f32_array(e) for e in bank.negative_color_descriptors
        ],
        "db_face_embeddings": [encode_f32_array(e) for e in getattr(bank, "db_face_embeddings", [])],
        "db_impostor_face_embeddings": [
            encode_f32_array(e) for e in getattr(bank, "db_impostor_face_embeddings", [])
        ],
        "db_profile_ref": dict(bank.db_profile_ref) if getattr(bank, "db_profile_ref", None) else None,
        "samples": [
            {
                "timestamp": round(float(s.timestamp), 6),
                "bbox": _round_box(s.bbox, 3),
                "angle_label": str(s.angle_label),
                "has_face": bool(s.has_face),
                "has_body": bool(s.has_body),
                "face_bbox": _round_box(s.face_bbox, 3),
            }
            for s in bank.samples
        ],
    }


def deserialize_identity_bank(data: dict[str, Any]) -> IdentityBank:
    """Restore IdentityBank from base64 float32 (or legacy list) JSON dict."""
    bank = IdentityBank()
    if not isinstance(data, dict):
        return bank

    def _dec_list(key: str) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for item in data.get(key, []) or []:
            arr = decode_f32_array(item)
            if arr is not None:
                out.append(arr)
        return out

    bank.face_embeddings = _dec_list("face_embeddings")
    bank.negative_face_embeddings = _dec_list("negative_face_embeddings")
    bank.body_embeddings = _dec_list("body_embeddings")
    bank.color_descriptors = _dec_list("color_descriptors")
    bank.negative_body_embeddings = _dec_list("negative_body_embeddings")
    bank.negative_color_descriptors = _dec_list("negative_color_descriptors")
    bank.db_face_embeddings = _dec_list("db_face_embeddings")
    bank.db_impostor_face_embeddings = _dec_list("db_impostor_face_embeddings")
    ref_raw = data.get("db_profile_ref")
    bank.db_profile_ref = dict(ref_raw) if isinstance(ref_raw, dict) else None

    samples: list[IdentitySampleRecord] = []
    for s in data.get("samples", []) or []:
        if not isinstance(s, dict):
            continue
        bbox = _parse_box(s.get("bbox"))
        if bbox is None:
            continue
        samples.append(
            IdentitySampleRecord(
                timestamp=float(s.get("timestamp", 0.0)),
                bbox=bbox,
                angle_label=str(s.get("angle_label", "auto")),
                has_face=bool(s.get("has_face", False)),
                has_body=bool(s.get("has_body", False)),
                face_bbox=_parse_box(s.get("face_bbox")),
            )
        )
    bank.samples = samples
    return bank


def serialize_session_exclusions(exclusions: SessionImpostorExclusions) -> list[dict[str, Any]]:
    """Serialize SessionImpostorExclusions with base64 float32 features (zero pickle)."""
    out: list[dict[str, Any]] = []
    for entry in exclusions.entries:
        body_payload: dict[str, Any] | None = None
        if entry.body_feature is not None:
            body_payload = {
                "deep_embedding": encode_f32_array(entry.body_feature.deep_embedding),
                "color_descriptor": encode_f32_array(entry.body_feature.color_descriptor),
            }
        out.append(
            {
                "frame_index": int(entry.frame_index),
                "pts": round(float(entry.pts), 6),
                "bbox": _round_box(entry.bbox, 3),
                "face_embedding": encode_f32_array(entry.face_embedding),
                "body_feature": body_payload,
                "label": str(entry.label or ""),
            }
        )
    return out


def deserialize_session_exclusions(data: Any) -> SessionImpostorExclusions:
    """Restore SessionImpostorExclusions from JSON list."""
    ex = SessionImpostorExclusions()
    if not isinstance(data, list):
        return ex
    for item in data:
        if not isinstance(item, dict):
            continue
        bbox = _parse_box(item.get("bbox"))
        if bbox is None:
            continue
        face_emb = decode_f32_array(item.get("face_embedding"))
        body_feat: BodyFeature | None = None
        bf_raw = item.get("body_feature")
        if isinstance(bf_raw, dict):
            deep = decode_f32_array(bf_raw.get("deep_embedding"))
            col = decode_f32_array(bf_raw.get("color_descriptor"))
            if deep is not None and col is not None:
                body_feat = BodyFeature(deep_embedding=deep, color_descriptor=col)
        ex.add_entry(
            ExcludedImpostorEntry(
                frame_index=int(item.get("frame_index", 0)),
                pts=float(item.get("pts", 0.0)),
                bbox=bbox,
                face_embedding=face_emb,
                body_feature=body_feat,
                label=str(item.get("label", "") or ""),
            )
        )
    return ex


# ---------------------------------------------------------------------------
# Compact Array Serialization for TrackResult
# ---------------------------------------------------------------------------


def serialize_track_result_compact(track: TrackResult) -> dict[str, Any]:
    """Serialize TrackResult using state palette + compact row arrays for tiny gzip files."""
    state_to_idx: dict[str, int] = {}
    state_palette: list[str] = []
    compact_frames: list[list[Any]] = []

    for f in track.frames:
        st = str(f.state)
        st_idx = state_to_idx.get(st)
        if st_idx is None:
            st_idx = len(state_palette)
            state_to_idx[st] = st_idx
            state_palette.append(st)
        row: list[Any] = [
            int(f.frame_index),
            _finite_round(f.pts, 6),
            _finite_round(f.raw_center[0], 3),
            _finite_round(f.raw_center[1], 3),
            _finite_round(f.smoothed_center[0], 3),
            _finite_round(f.smoothed_center[1], 3),
            st_idx,
            _finite_round(f.confidence, 4),
            _finite_round(f.face_similarity, 4),
            _finite_round(f.body_similarity, 4),
        ]
        bx = _round_box(f.bbox, 3)
        fbx = _round_box(f.face_bbox, 3)
        if fbx is not None:
            row.append(bx)
            row.append(fbx)
        elif bx is not None:
            row.append(bx)
        compact_frames.append(row)

    payload: dict[str, Any] = {
        "format": "compact_v1",
        "video_meta": asdict(track.video_meta),
        "config": asdict(track.config),
        "state_palette": state_palette,
        "frames": compact_frames,
        "warnings": [asdict(w) for w in track.warnings],
    }
    if track.timing is not None:
        payload["timing"] = asdict(track.timing)
    if track.tracked_ranges is not None:
        payload["tracked_ranges"] = [
            [round(float(s), 6), round(float(e), 6)] for s, e in track.tracked_ranges
        ]
    if getattr(track, "manual_anchors", None):
        payload["manual_anchors"] = [
            [
                int(a.frame_index),
                _finite_round(a.pts, 6),
                _finite_round(a.center[0], 3),
                _finite_round(a.center[1], 3),
                _round_box(a.bbox, 3),
            ]
            for a in track.manual_anchors
        ]
    return payload


def deserialize_track_result_compact(payload: dict[str, Any]) -> TrackResult:
    """Restore TrackResult from compact_v1 array format (or legacy dict-per-frame format)."""
    if not isinstance(payload, dict):
        raise ProjectFormatError("Invalid track_result payload.")

    vm_raw = dict(payload.get("video_meta", {}) or {})
    color_raw = vm_raw.pop("color", {}) or {}
    valid_color_keys = {f.name for f in fields(ColorMetadata)}
    color = ColorMetadata(**{k: v for k, v in color_raw.items() if k in valid_color_keys})
    valid_vm_keys = {f.name for f in fields(VideoMetadata)} - {"color"}
    meta = VideoMetadata(
        **{k: v for k, v in vm_raw.items() if k in valid_vm_keys},
        color=color,
    )

    valid_cfg_keys = {f.name for f in fields(TrackerConfig)}
    cfg_raw = payload.get("config", {}) or {}
    cfg = TrackerConfig(**{k: v for k, v in cfg_raw.items() if k in valid_cfg_keys})

    timing: TrackingTiming | None = None
    timing_raw = payload.get("timing")
    if isinstance(timing_raw, dict):
        valid_timing_keys = {f.name for f in fields(TrackingTiming)}
        timing = TrackingTiming(
            **{k: v for k, v in timing_raw.items() if k in valid_timing_keys}
        )

    palette = [str(s) for s in (payload.get("state_palette") or [])]
    raw_frames = payload.get("frames") or []
    frames: list[TrackFrame] = []
    is_compact = payload.get("format") == "compact_v1" or (
        bool(raw_frames) and isinstance(raw_frames[0], list)
    )

    if is_compact:
        for row in raw_frames:
            if not isinstance(row, list) or len(row) < 10:
                continue
            st_raw = row[6]
            if isinstance(st_raw, int) and 0 <= st_raw < len(palette):
                st_str = palette[st_raw]
            else:
                st_str = str(st_raw)
            bbox = _parse_box(row[10]) if len(row) > 10 else None
            face_bbox = _parse_box(row[11]) if len(row) > 11 else None
            frames.append(
                TrackFrame(
                    frame_index=int(row[0]),
                    pts=float(row[1]),
                    raw_center=(float(row[2]), float(row[3])),
                    smoothed_center=(float(row[4]), float(row[5])),
                    bbox=bbox,
                    state=st_str,
                    confidence=float(row[7]),
                    face_similarity=float(row[8]),
                    body_similarity=float(row[9]),
                    face_bbox=face_bbox,
                )
            )
    else:
        for f in raw_frames:
            if not isinstance(f, dict):
                continue
            frames.append(
                TrackFrame(
                    frame_index=int(f["frame_index"]),
                    pts=float(f["pts"]),
                    raw_center=(float(f["raw_center"][0]), float(f["raw_center"][1])),
                    smoothed_center=(
                        float(f["smoothed_center"][0]),
                        float(f["smoothed_center"][1]),
                    ),
                    bbox=_parse_box(f.get("bbox")),
                    state=str(f["state"]),
                    confidence=float(f["confidence"]),
                    face_similarity=float(f["face_similarity"]),
                    body_similarity=float(f["body_similarity"]),
                    face_bbox=_parse_box(f.get("face_bbox")),
                )
            )

    warnings: list[WarningMarker] = []
    for w in payload.get("warnings") or []:
        if not isinstance(w, dict):
            continue
        wm = WarningMarker(
            start_frame=int(w["start_frame"]),
            end_frame=int(w["end_frame"]),
            start_pts=float(w["start_pts"]),
            end_pts=float(w["end_pts"]),
            duration=float(w["duration"]),
            reason=str(w["reason"]),
            min_confidence=float(w["min_confidence"]),
            severity=str(w.get("severity", "") or ""),
        )
        if wm.severity not in ("high", "low"):
            wm.severity = classify_warning_severity(wm, frames=frames, src_w=float(meta.width or 0))
        warnings.append(wm)

    raw_ranges = payload.get("tracked_ranges")
    tracked_ranges: list[tuple[float, float]] | None = None
    if isinstance(raw_ranges, list):
        tracked_ranges = [
            (float(pair[0]), float(pair[1]))
            for pair in raw_ranges
            if isinstance(pair, (list, tuple)) and len(pair) >= 2
        ]

    manual_anchors: list[ManualAnchor] = []
    raw_anchors = payload.get("manual_anchors")
    if isinstance(raw_anchors, list):
        for item in raw_anchors:
            if isinstance(item, list) and len(item) >= 4:
                manual_anchors.append(
                    ManualAnchor(
                        frame_index=int(item[0]),
                        pts=float(item[1]),
                        center=(float(item[2]), float(item[3])),
                        bbox=_parse_box(item[4]) if len(item) > 4 else None,
                    )
                )
            elif isinstance(item, dict) and isinstance(item.get("center"), (list, tuple)):
                cen = item["center"]
                if len(cen) >= 2:
                    manual_anchors.append(
                        ManualAnchor(
                            frame_index=int(item.get("frame_index", 0)),
                            pts=float(item.get("pts", 0.0)),
                            center=(float(cen[0]), float(cen[1])),
                            bbox=_parse_box(item.get("bbox")),
                        )
                    )
    if not manual_anchors:
        for f in frames:
            if f.state == "locked_manual":
                manual_anchors.append(
                    ManualAnchor(
                        frame_index=f.frame_index,
                        pts=f.pts,
                        center=f.raw_center,
                        bbox=f.bbox,
                    )
                )
    manual_anchors.sort(key=lambda a: a.frame_index)

    return TrackResult(
        video_meta=meta,
        frames=frames,
        warnings=warnings,
        config=cfg,
        timing=timing,
        tracked_ranges=tracked_ranges,
        manual_anchors=manual_anchors,
    )


# ---------------------------------------------------------------------------
# StudioProject Dataclass & Atomic Gzip / Plaintext JSON I/O
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class StudioProject:
    """Complete AutoFancam Studio project state saved to / loaded from .afproj."""

    source: SourceVideoRef
    preset: dict[str, Any] = field(default_factory=dict)
    segment_plan: SegmentPlan | None = None
    track_result: TrackResult | None = None
    identity_bank: IdentityBank | None = None
    session_exclusions: SessionImpostorExclusions | None = None
    ui_state: dict[str, Any] = field(default_factory=dict)
    schema_version: int = PROJECT_SCHEMA_VERSION
    app_version: str = APP_VERSION
    created_utc: str = field(default_factory=_utc_now_iso)
    updated_utc: str = field(default_factory=_utc_now_iso)
    project_path: str | None = None

    def to_payload(self, project_dir: str | Path | None = None) -> dict[str, Any]:
        """Build a JSON-serializable payload dict (recomputing rel_path when project_dir is set)."""
        src_ref = SourceVideoRef(
            abs_path=self.source.abs_path,
            rel_path=self.source.rel_path,
            file_name=self.source.file_name,
            width=self.source.width,
            height=self.source.height,
            fps=self.source.fps,
            duration=self.source.duration,
            frame_count_estimate=self.source.frame_count_estimate,
            file_size_bytes=self.source.file_size_bytes,
            rotation=self.source.rotation,
        )
        if project_dir is not None and src_ref.abs_path:
            try:
                rel_raw = os.path.relpath(
                    str(Path(src_ref.abs_path).resolve()),
                    str(Path(project_dir).resolve()),
                )
                src_ref.rel_path = Path(rel_raw).as_posix()
            except ValueError:
                src_ref.rel_path = None

        payload: dict[str, Any] = {
            "magic": PROJECT_MAGIC,
            "schema_version": int(self.schema_version),
            "app_version": str(self.app_version or APP_VERSION),
            "created_utc": str(self.created_utc or _utc_now_iso()),
            "updated_utc": _utc_now_iso(),
            "source": src_ref.to_dict(),
            "preset": dict(self.preset or {}),
            "segment_plan": self.segment_plan.to_dict() if self.segment_plan is not None else None,
            "track_result": (
                serialize_track_result_compact(self.track_result)
                if self.track_result is not None
                else None
            ),
            "identity_bank": (
                serialize_identity_bank(self.identity_bank)
                if self.identity_bank is not None
                else None
            ),
            "session_exclusions": (
                serialize_session_exclusions(self.session_exclusions)
                if self.session_exclusions is not None and self.session_exclusions.count > 0
                else []
            ),
            "ui_state": dict(self.ui_state or {}),
        }
        return payload

    @classmethod
    def from_payload(
        cls,
        payload: dict[str, Any],
        project_path: str | Path | None = None,
    ) -> StudioProject:
        """Validate and reconstruct a StudioProject from a parsed JSON dict."""
        if not isinstance(payload, dict):
            raise ProjectFormatError("Project file root must be a JSON object.")

        magic = payload.get("magic")
        if magic is not None and magic != PROJECT_MAGIC:
            raise ProjectFormatError(f"Unrecognized project file format: {magic!r}")
        if magic is None and "source" not in payload:
            raise ProjectFormatError("Missing required project metadata fields.")

        raw_ver = payload.get("schema_version", 1)
        try:
            schema_ver = int(raw_ver)
        except Exception as exc:
            raise ProjectFormatError(f"Invalid schema_version: {raw_ver!r}") from exc
        if schema_ver < 1 or schema_ver > PROJECT_SCHEMA_VERSION:
            raise ProjectFormatError(
                f"Unsupported project schema_version {schema_ver} "
                f"(supported <= {PROJECT_SCHEMA_VERSION})."
            )

        src = SourceVideoRef.from_dict(payload.get("source") or {})
        preset_dict = dict(payload.get("preset") or {}) if isinstance(payload.get("preset"), dict) else {}

        seg_raw = payload.get("segment_plan")
        seg_plan = (
            SegmentPlan.from_dict(seg_raw, duration_fallback=src.duration)
            if isinstance(seg_raw, dict)
            else None
        )

        trk_raw = payload.get("track_result")
        track_res = (
            deserialize_track_result_compact(trk_raw)
            if isinstance(trk_raw, dict)
            else None
        )

        bank_raw = payload.get("identity_bank")
        bank = (
            deserialize_identity_bank(bank_raw)
            if isinstance(bank_raw, dict)
            else None
        )

        excl_raw = payload.get("session_exclusions")
        exclusions = deserialize_session_exclusions(excl_raw)

        ui_raw = payload.get("ui_state")
        ui_state = dict(ui_raw) if isinstance(ui_raw, dict) else {}

        return cls(
            source=src,
            preset=preset_dict,
            segment_plan=seg_plan,
            track_result=track_res,
            identity_bank=bank,
            session_exclusions=exclusions,
            ui_state=ui_state,
            schema_version=schema_ver,
            app_version=str(payload.get("app_version", APP_VERSION) or APP_VERSION),
            created_utc=str(payload.get("created_utc", "") or ""),
            updated_utc=str(payload.get("updated_utc", "") or ""),
            project_path=str(Path(project_path).resolve()) if project_path is not None else None,
        )


def save_project(
    project: StudioProject,
    path: str | Path,
    compress: bool = True,
    compresslevel: int = 5,
) -> Path:
    """Atomically save a StudioProject to disk via temp file + fsync + os.replace()."""
    out = Path(path)
    if out.suffix.lower() != PROJECT_EXTENSION:
        out = out.with_suffix(PROJECT_EXTENSION)
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    payload = project.to_payload(project_dir=out.parent)
    project.updated_utc = str(payload["updated_utc"])
    project.project_path = str(out)
    if isinstance(payload.get("source"), dict):
        project.source.rel_path = payload["source"].get("rel_path")

    json_bytes = json.dumps(
        _sanitize_json_value(payload),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    data_bytes = (
        gzip.compress(json_bytes, compresslevel=max(1, min(9, int(compresslevel))))
        if compress
        else json_bytes
    )

    tmp_path = out.with_name(f".{out.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data_bytes)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, out)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return out


def load_project(path: str | Path) -> StudioProject:
    """Load a StudioProject from gzip-compressed or plaintext JSON .afproj file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Project file not found: {p}")

    raw = p.read_bytes()
    if not raw:
        raise ProjectFormatError("Project file is empty.")

    try:
        if raw[:2] == _GZIP_MAGIC:
            text_bytes = gzip.decompress(raw)
        else:
            text_bytes = raw
        payload = json.loads(text_bytes.decode("utf-8"))
    except ProjectFormatError:
        raise
    except Exception as exc:
        raise ProjectFormatError(f"Failed to parse project file: {exc}") from exc

    return StudioProject.from_payload(payload, project_path=p)
