"""Keyframe extraction, YOLO person detection, and multi-angle IdentityBank."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np
import torch

from .paths import is_frozen, resolve_yolo_model_path, safe_cuda_available, safe_fp16_available

logger = logging.getLogger("autofancam.sampler")
from .reid import AppearanceReIDExtractor, BodyFeature, _l2_normalize
from .segments import (
    clamp_timestamp_to_owning_range,
    clamp_timestamp_to_ranges,
    normalize_keep_ranges,
    owning_range_for_timestamp,
    sample_timestamps_in_ranges,
)
from .video_io import VideoMetadata, VideoReader

if TYPE_CHECKING:
    from .tracker import FaceEmbeddingExtractor


@dataclass
class PersonDetection:
    """Single detected person in full-resolution video coordinates."""

    det_id: int
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2) in full source resolution
    confidence: float
    area: float


@dataclass
class SampledKeyframe:
    """Extracted keyframe with full-res image and person detections."""

    sample_index: int
    timestamp: float
    frame_bgr: np.ndarray  # Full-resolution BGR image
    detections: list[PersonDetection] = field(default_factory=list)


@dataclass
class IdentitySampleRecord:
    """Metadata for a user-selected multi-angle reference sample."""

    timestamp: float
    bbox: tuple[float, float, float, float]
    angle_label: str
    has_face: bool
    has_body: bool
    face_bbox: tuple[float, float, float, float] | None = None


class YOLOPersonDetector:
    """Ultralytics YOLO person detector (class 0) with FP16, batching, and CUDA->CPU OOM fallback."""

    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        conf: float = 0.35,
        device: str = "auto",
        use_fp16: bool = True,
    ) -> None:
        from ultralytics import YOLO

        try:
            from ultralytics.cfg import DEFAULT_CFG_DICT

            self._supports_quantize = "quantize" in DEFAULT_CFG_DICT
        except Exception:
            self._supports_quantize = False

        resolved_model = resolve_yolo_model_path(model_name)
        self.model_name = resolved_model
        self.conf = conf
        cuda_ok, _ = safe_cuda_available()
        if device == "auto":
            self.device = "cuda:0" if cuda_ok else "cpu"
        else:
            self.device = device
        if bool(use_fp16 and self.device != "cpu" and cuda_ok):
            fp16_ok, fp16_reason = safe_fp16_available()
            self.use_fp16 = bool(fp16_ok)
            if not fp16_ok:
                msg = f"[YOLO] Auto-disabled FP16 ({fp16_reason}); using FP32."
                logger.info(msg)
                if not is_frozen():
                    print(msg, flush=True)
        else:
            self.use_fp16 = False
        self._fp16_kwargs: dict[str, object] = self._build_fp16_kwargs()
        self.model = YOLO(resolved_model)

    def _build_fp16_kwargs(self) -> dict[str, object]:
        if not self.use_fp16:
            return {}
        return {"quantize": "fp16"} if self._supports_quantize else {"half": True}

    def _fallback_to_fp32(self, reason: str) -> None:
        self.use_fp16 = False
        self._fp16_kwargs = {}
        try:
            if hasattr(self.model, "predictor"):
                self.model.predictor = None
            inner = getattr(self.model, "model", None)
            if inner is not None and hasattr(inner, "float"):
                inner.float()
        except Exception:
            pass
        msg = f"[YOLO] {reason}; switching to FP32 permanently."
        logger.warning(msg)
        if not is_frozen():
            print(msg, flush=True)

    @property
    def device_summary(self) -> str:
        """Human-readable device and precision label."""
        prec = "FP16" if self.use_fp16 else "FP32"
        return f"{self.device} ({prec})"

    @staticmethod
    def _result_has_nonfinite(result: object) -> bool:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return False
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        return not (bool(np.all(np.isfinite(xyxy))) and bool(np.all(np.isfinite(confs))))

    @staticmethod
    def _parse_result(result: object, sx: float, sy: float) -> list[PersonDetection]:
        detections: list[PersonDetection] = []
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()

        valid_rows: list[tuple[float, float, float, float, float]] = []
        for orig_i in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[orig_i]
            conf_val = float(confs[orig_i])
            if not (
                math.isfinite(float(x1))
                and math.isfinite(float(y1))
                and math.isfinite(float(x2))
                and math.isfinite(float(y2))
                and math.isfinite(conf_val)
            ):
                continue
            bx1 = float(x1) * sx
            by1 = float(y1) * sy
            bx2 = float(x2) * sx
            by2 = float(y2) * sy
            if not (
                math.isfinite(bx1)
                and math.isfinite(by1)
                and math.isfinite(bx2)
                and math.isfinite(by2)
            ):
                continue
            if bx2 <= bx1 or by2 <= by1:
                continue
            valid_rows.append((bx1, by1, bx2, by2, conf_val))

        # Sort left-to-right for deterministic UI indexing [0], [1], ...
        valid_rows.sort(key=lambda row: row[0])
        for det_idx, (bx1, by1, bx2, by2, conf_val) in enumerate(valid_rows):
            area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            detections.append(
                PersonDetection(
                    det_id=det_idx,
                    bbox=(bx1, by1, bx2, by2),
                    confidence=conf_val,
                    area=area,
                )
            )
        return detections

    def detect_batch(
        self,
        frames_bgr: Sequence[np.ndarray],
        conf: float | None = None,
        scale_to: tuple[int, int] | None = None,
    ) -> list[list[PersonDetection]]:
        """Run batched person detection and optionally map boxes to (target_w, target_h)."""
        if not frames_bgr:
            return []

        score_thresh = self.conf if conf is None else conf
        src_list = list(frames_bgr)

        try:
            results = self.model.predict(
                source=src_list,
                classes=[0],
                conf=score_thresh,
                device=self.device,
                verbose=False,
                **self._fp16_kwargs,
            )
            if self.use_fp16 and any(self._result_has_nonfinite(r) for r in results):
                self._fallback_to_fp32(
                    f"Non-finite (NaN/Inf) YOLO detections detected under FP16 on {self.device}"
                )
                results = self.model.predict(
                    source=src_list,
                    classes=[0],
                    conf=score_thresh,
                    device=self.device,
                    verbose=False,
                )
        except Exception as exc:
            if self.device != "cpu" and ("CUDA" in str(exc).upper() or "OUT OF MEMORY" in str(exc).upper()):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.device = "cpu"
                self.use_fp16 = False
                self._fp16_kwargs = {}
                results = self.model.predict(
                    source=src_list,
                    classes=[0],
                    conf=score_thresh,
                    device="cpu",
                    verbose=False,
                )
            else:
                raise

        per_frame: list[list[PersonDetection]] = []
        for idx, frame in enumerate(src_list):
            if idx >= len(results):
                per_frame.append([])
                continue
            h_in, w_in = frame.shape[:2]
            if scale_to is not None:
                w_out, h_out = scale_to
                sx = w_out / float(max(1, w_in))
                sy = h_out / float(max(1, h_in))
            else:
                sx = 1.0
                sy = 1.0
            per_frame.append(self._parse_result(results[idx], sx=sx, sy=sy))
        return per_frame

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf: float | None = None,
        scale_to: tuple[int, int] | None = None,
    ) -> list[PersonDetection]:
        """Run person detection and optionally map boxes to (target_w, target_h)."""
        return self.detect_batch([frame_bgr], conf=conf, scale_to=scale_to)[0]


def _resize_for_proxy(frame_bgr: np.ndarray, proxy_max_dim: int | None) -> np.ndarray:
    if not proxy_max_dim or proxy_max_dim <= 0:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    max_dim = max(w, h)
    if max_dim <= proxy_max_dim:
        return frame_bgr
    scale = proxy_max_dim / float(max_dim)
    return cv2.resize(
        frame_bgr,
        (max(2, int(round(w * scale))), max(2, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def extract_keyframes(
    video_path: str | Path,
    num_samples: int = 12,
    detector: YOLOPersonDetector | None = None,
    conf: float = 0.35,
    proxy_max_dim: int | None = 1280,
    keep_ranges: Sequence[tuple[float, float]] | None = None,
    hdr_tonemap: bool = True,
) -> tuple[VideoMetadata, list[SampledKeyframe]]:
    """Extract N evenly spaced keyframes (5-20) and detect people in full-res coords."""
    if not (5 <= num_samples <= 20):
        raise ValueError(f"num_samples must be between 5 and 20, got {num_samples}")

    det = detector or YOLOPersonDetector(conf=conf)
    keyframes: list[SampledKeyframe] = []

    with VideoReader(video_path, hdr_tonemap=hdr_tonemap) as reader:
        meta = reader.metadata
        duration = max(0.0, meta.duration)
        norm_ranges = (
            normalize_keep_ranges(keep_ranges, duration)
            if keep_ranges is not None
            else []
        )
        if norm_ranges:
            timestamps = sample_timestamps_in_ranges(norm_ranges, num_samples)
        elif duration <= 0.0:
            timestamps = [0.0]
        else:
            margin = min(0.5, duration * 0.05)
            start_t = margin
            end_t = max(start_t, duration - margin)
            timestamps = np.linspace(start_t, end_t, num_samples).tolist()

        for idx, ts in enumerate(timestamps):
            req_t = float(ts)
            owner = owning_range_for_timestamp(req_t, norm_ranges) if norm_ranges else None
            if owner is not None:
                req_t = clamp_timestamp_to_owning_range(req_t, req_t, norm_ranges)
            frame_data = reader.read_frame_at_time(req_t)
            if frame_data is None:
                continue
            if owner is not None and not (owner[0] - 0.05 <= float(frame_data.pts) <= owner[1] + 0.05):
                retry_req = reader.read_frame_at_time(req_t, seek_back_margin=0.0)
                if (
                    retry_req is not None
                    and retry_req.bgr is not None
                    and (owner[0] - 0.05 <= float(retry_req.pts) <= owner[1] + 0.05)
                ):
                    frame_data = retry_req
                else:
                    mid_t = 0.5 * (owner[0] + owner[1])
                    retry_fd = reader.read_frame_at_time(mid_t, seek_back_margin=0.0)
                    if retry_fd is not None and retry_fd.bgr is not None:
                        frame_data = retry_fd
            full_bgr = frame_data.bgr
            h_full, w_full = full_bgr.shape[:2]
            proxy_bgr = _resize_for_proxy(full_bgr, proxy_max_dim)
            detections = det.detect(proxy_bgr, conf=conf, scale_to=(w_full, h_full))

            # Auto-recover dark/empty intro, outro, or blackout keyframes by probing nearby timestamps
            luma_now = float(np.mean(cv2.cvtColor(proxy_bgr, cv2.COLOR_BGR2GRAY))) if proxy_bgr.size > 0 else 0.0
            span_dur = (owner[1] - owner[0]) if owner is not None else duration
            if (not detections or luma_now < 12.0) and span_dur >= 1.5 and duration >= 2.0:
                n_ts = len(timestamps)
                if idx == n_ts - 1:
                    probe_deltas = (-2.0, -4.0, -6.0, -8.0, -10.0, -12.0)
                elif idx == 0:
                    probe_deltas = (2.0, 4.0, 6.0, 8.0)
                else:
                    probe_deltas = (1.5, -1.5, 3.0, -3.0)
                for delta in probe_deltas:
                    cand_t = req_t + delta
                    if owner is not None:
                        cand_t = clamp_timestamp_to_owning_range(req_t, cand_t, norm_ranges)
                    elif norm_ranges:
                        cand_t = clamp_timestamp_to_ranges(cand_t, norm_ranges)
                    else:
                        cand_t = max(0.05, min(max(0.05, duration - 0.05), cand_t))
                    if abs(cand_t - float(frame_data.pts)) < 0.25:
                        continue
                    alt_fd = reader.read_frame_at_time(cand_t)
                    if alt_fd is None or alt_fd.bgr is None:
                        continue
                    if owner is not None and not (owner[0] - 0.05 <= float(alt_fd.pts) <= owner[1] + 0.05):
                        continue
                    alt_full = alt_fd.bgr
                    ah, aw = alt_full.shape[:2]
                    alt_proxy = _resize_for_proxy(alt_full, proxy_max_dim)
                    alt_luma = float(np.mean(cv2.cvtColor(alt_proxy, cv2.COLOR_BGR2GRAY))) if alt_proxy.size > 0 else 0.0
                    if alt_luma < 12.0:
                        continue
                    alt_dets = det.detect(alt_proxy, conf=conf, scale_to=(aw, ah))
                    if alt_dets:
                        frame_data = alt_fd
                        full_bgr = alt_full
                        detections = alt_dets
                        break

            kf_ts = float(frame_data.pts)
            if owner is not None:
                kf_ts = max(owner[0], min(owner[1], kf_ts))
            keyframes.append(
                SampledKeyframe(
                    sample_index=idx,
                    timestamp=kf_ts,
                    frame_bgr=full_bgr,
                    detections=detections,
                )
            )

    return meta, keyframes


def resample_single_keyframe(
    video_path: str | Path,
    sample_index: int,
    target_timestamp: float,
    detector: YOLOPersonDetector | None = None,
    conf: float = 0.35,
    proxy_max_dim: int | None = 1280,
    duration_hint: float | None = None,
    keep_ranges: Sequence[tuple[float, float]] | None = None,
    anchor_timestamp: float | None = None,
    hdr_tonemap: bool = True,
) -> SampledKeyframe | None:
    """Decode and detect people on a single frame clamped safely inside video or owning keep range."""
    det = detector or YOLOPersonDetector(conf=conf)
    with VideoReader(video_path, hdr_tonemap=hdr_tonemap) as reader:
        duration = max(0.0, float(reader.metadata.duration or duration_hint or 0.0))
        norm_ranges = (
            normalize_keep_ranges(keep_ranges, duration)
            if keep_ranges is not None
            else []
        )
        owner: tuple[float, float] | None = None
        if norm_ranges:
            if anchor_timestamp is not None:
                owner = owning_range_for_timestamp(float(anchor_timestamp), norm_ranges)
                clamped_ts = clamp_timestamp_to_owning_range(
                    float(anchor_timestamp), float(target_timestamp), norm_ranges
                )
            else:
                owner = owning_range_for_timestamp(float(target_timestamp), norm_ranges)
                clamped_ts = clamp_timestamp_to_ranges(target_timestamp, norm_ranges)
            if duration > 0.05:
                clamped_ts = max(0.0, min(duration - 0.05, clamped_ts))
        elif duration > 0.05:
            clamped_ts = max(0.0, min(duration - 0.05, float(target_timestamp)))
        else:
            clamped_ts = 0.0

        frame_data = reader.read_frame_at_time(clamped_ts)
        if frame_data is None or frame_data.bgr is None:
            return None

        full_bgr = frame_data.bgr
        h_full, w_full = full_bgr.shape[:2]
        proxy_bgr = _resize_for_proxy(full_bgr, proxy_max_dim)
        detections = det.detect(proxy_bgr, conf=conf, scale_to=(w_full, h_full))
        kf_ts = float(frame_data.pts)
        if owner is not None:
            kf_ts = max(owner[0], min(owner[1], kf_ts))
        return SampledKeyframe(
            sample_index=int(sample_index),
            timestamp=kf_ts,
            frame_bgr=full_bgr,
            detections=detections,
        )


def draw_keyframe_detections(keyframe: SampledKeyframe) -> np.ndarray:
    """Render annotated keyframe showing sample index, timestamp, and numbered boxes."""
    vis = keyframe.frame_bgr.copy()
    h, w = vis.shape[:2]
    thickness = max(2, int(round(min(w, h) / 400)))
    font_scale = max(0.6, min(w, h) / 900.0)

    palette = [
        (0, 220, 120),
        (255, 160, 40),
        (60, 190, 255),
        (220, 80, 255),
        (80, 230, 255),
    ]

    for det in keyframe.detections:
        if len(det.bbox) < 4 or not all(math.isfinite(float(v)) for v in det.bbox[:4]):
            continue
        color = palette[det.det_id % len(palette)]
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
        label = f"[{det.det_id}] {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ly = max(th + 8, y1)
        cv2.rectangle(vis, (x1, ly - th - 8), (x1 + tw + 10, ly), color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 5, ly - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )

    header = f"Sample #{keyframe.sample_index} @ {keyframe.timestamp:.2f}s"
    cv2.rectangle(vis, (8, 8), (8 + 420, 48), (15, 15, 15), -1)
    cv2.putText(
        vis,
        header,
        (16, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    return vis


def save_contact_sheet(
    keyframes: Sequence[SampledKeyframe],
    output_path: str | Path,
    cols: int = 4,
    tile_width: int = 480,
) -> Path:
    """Save a tiled contact sheet of annotated keyframes for easy multi-angle target picking."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not keyframes:
        raise ValueError("No keyframes provided for contact sheet")

    tiles: list[np.ndarray] = []
    for kf in keyframes:
        vis = draw_keyframe_detections(kf)
        h, w = vis.shape[:2]
        tile_h = max(2, int(round(tile_width * (h / float(max(1, w))))))
        tiles.append(cv2.resize(vis, (tile_width, tile_h), interpolation=cv2.INTER_AREA))

    tile_h, tile_w = tiles[0].shape[:2]
    rows = int(math.ceil(len(tiles) / float(cols)))
    canvas = np.full((rows * tile_h, cols * tile_w, 3), 24, dtype=np.uint8)

    for i, tile in enumerate(tiles):
        r = i // cols
        c = i % cols
        if tile.shape[:2] != (tile_h, tile_w):
            tile = cv2.resize(tile, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = tile

    cv2.imwrite(str(out), canvas)
    return out


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-8 else 0.0


class IdentityBank:
    """Multi-angle target identity bank combining face embeddings, Re-ID, and hard negatives."""

    def __init__(self) -> None:
        self.face_embeddings: list[np.ndarray] = []
        self.negative_face_embeddings: list[np.ndarray] = []
        self.body_embeddings: list[np.ndarray] = []
        self.color_descriptors: list[np.ndarray] = []
        self.negative_body_embeddings: list[np.ndarray] = []
        self.negative_color_descriptors: list[np.ndarray] = []
        self.samples: list[IdentitySampleRecord] = []
        # Tier-1 Permanent Face DB referee (strictly isolated from session body/color Re-ID)
        self.db_face_embeddings: list[np.ndarray] = []
        self.db_impostor_face_embeddings: list[np.ndarray] = []
        self.db_profile_ref: dict[str, object] | None = None

    @property
    def num_samples(self) -> int:
        return len(self.samples)

    @property
    def has_face_db(self) -> bool:
        return len(self.db_face_embeddings) > 0

    @property
    def has_any_face_embeddings(self) -> bool:
        return bool(self.face_embeddings or self.db_face_embeddings)

    @property
    def has_session_negative_face_embeddings(self) -> bool:
        return bool(self.negative_face_embeddings)

    @property
    def has_any_negative_face_embeddings(self) -> bool:
        return bool(self.negative_face_embeddings or self.db_impostor_face_embeddings)

    @property
    def has_any_identity(self) -> bool:
        return bool(
            self.samples
            or self.body_embeddings
            or self.face_embeddings
            or self.db_face_embeddings
        )

    def attach_face_db_context(self, ctx: object | None) -> None:
        """Attach an isolated FaceDBMatchContext as Tier-1 face referee (never mutates body Re-ID)."""
        if ctx is None or not getattr(ctx, "target_embeddings", None):
            self.db_face_embeddings = []
            self.db_impostor_face_embeddings = []
            self.db_profile_ref = None
            return
        self.db_face_embeddings = [
            _l2_normalize(np.asarray(e, dtype=np.float32))
            for e in getattr(ctx, "target_embeddings", [])
            if float(np.linalg.norm(e)) > 0.0
        ]
        excl = bool(getattr(ctx, "exclude_teammates", True))
        self.db_impostor_face_embeddings = (
            [
                _l2_normalize(np.asarray(e, dtype=np.float32))
                for e in getattr(ctx, "impostor_embeddings", [])
                if float(np.linalg.norm(e)) > 0.0
            ]
            if excl
            else []
        )
        self.db_profile_ref = {
            "member_id": str(getattr(ctx, "member_id", "") or ""),
            "member_name": str(getattr(ctx, "member_name", "") or ""),
            "group_id": str(getattr(ctx, "group_id", "") or ""),
            "group_name": str(getattr(ctx, "group_name", "") or ""),
            "exclude_teammates": excl,
            "impostor_member_count": int(getattr(ctx, "impostor_member_count", 0) or 0),
        }

    def add_sample(
        self,
        frame_bgr: np.ndarray,
        bbox: Sequence[float],
        timestamp: float = 0.0,
        angle_label: str = "auto",
        face_extractor: FaceEmbeddingExtractor | None = None,
        reid_extractor: AppearanceReIDExtractor | None = None,
    ) -> IdentitySampleRecord:
        """Extract and store multi-angle face & body features for a selected person box."""
        box = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        has_face = False
        has_body = False
        face_bbox: tuple[float, float, float, float] | None = None

        if face_extractor is not None:
            face_emb: np.ndarray | None = None
            raw_fbox: Sequence[float] | None = None
            if hasattr(face_extractor, "extract_in_person_crop_with_box"):
                res_wb = face_extractor.extract_in_person_crop_with_box(frame_bgr, box)
                if res_wb is not None:
                    face_emb, raw_fbox = res_wb
            else:
                face_emb = face_extractor.extract_in_person_crop(frame_bgr, box)
            if face_emb is not None and float(np.linalg.norm(face_emb)) > 0.0:
                self.face_embeddings.append(_l2_normalize(face_emb))
                has_face = True
                if raw_fbox is not None and len(raw_fbox) >= 4:
                    face_bbox = (
                        float(raw_fbox[0]),
                        float(raw_fbox[1]),
                        float(raw_fbox[2]),
                        float(raw_fbox[3]),
                    )

        if reid_extractor is not None:
            feats = reid_extractor.extract(frame_bgr, [box])
            if feats:
                feat = feats[0]
                if float(np.linalg.norm(feat.deep_embedding)) > 0.0:
                    self.body_embeddings.append(_l2_normalize(feat.deep_embedding))
                    self.color_descriptors.append(_l2_normalize(feat.color_descriptor))
                    has_body = True

        record = IdentitySampleRecord(
            timestamp=float(timestamp),
            bbox=box,
            angle_label=angle_label,
            has_face=has_face,
            has_body=has_body,
            face_bbox=face_bbox,
        )
        self.samples.append(record)
        if len(self.face_embeddings) >= 4:
            self.prune_outlier_faces()
        return record

    def prune_outlier_faces(self, min_max_sim: float = 0.20) -> int:
        """Drop outlier positive face embeddings whose max cosine similarity to others is < min_max_sim."""
        n = len(self.face_embeddings)
        if n < 4:
            return 0
        normed = [_l2_normalize(e) for e in self.face_embeddings]
        keep_mask: list[bool] = []
        for i in range(n):
            max_other = max(
                float(np.dot(normed[i], normed[j])) for j in range(n) if j != i
            )
            keep_mask.append(max_other >= min_max_sim)
        if all(keep_mask) or not any(keep_mask):
            return 0

        face_sample_indices = [
            idx for idx, s in enumerate(self.samples) if getattr(s, "has_face", False)
        ]
        aligned = len(face_sample_indices) == n
        new_embs: list[np.ndarray] = []
        removed = 0
        for i, keep in enumerate(keep_mask):
            if keep:
                new_embs.append(self.face_embeddings[i])
            else:
                removed += 1
                if aligned:
                    rec = self.samples[face_sample_indices[i]]
                    rec.has_face = False
                    rec.face_bbox = None
        self.face_embeddings = new_embs
        return removed

    def add_negative_face(
        self,
        frame_bgr: np.ndarray,
        bbox: Sequence[float],
        face_extractor: FaceEmbeddingExtractor | None,
        pos_guard_threshold: float = 0.45,
    ) -> bool:
        """Extract and store a negative face embedding from a non-target person box."""
        if face_extractor is None:
            return False
        face_emb = face_extractor.extract_in_person_crop(frame_bgr, bbox)
        if face_emb is None or float(np.linalg.norm(face_emb)) <= 0.0:
            return False
        normed = _l2_normalize(face_emb)
        # Guard against accidentally adding the target herself if boxes mis-aligned
        if self.face_embeddings and self.match_face(normed, top_k=1) >= float(pos_guard_threshold):
            return False
        self.negative_face_embeddings.append(normed)
        return True

    def add_negative_body(
        self,
        frame_bgr: np.ndarray,
        bbox: Sequence[float],
        reid_extractor: AppearanceReIDExtractor | None,
    ) -> bool:
        """Extract and store a negative body appearance feature from a non-target person box."""
        if reid_extractor is None:
            return False
        feats = reid_extractor.extract(frame_bgr, [bbox])
        if not feats:
            return False
        feat = feats[0]
        if float(np.linalg.norm(feat.deep_embedding)) <= 0.0:
            return False
        norm_feat = BodyFeature(
            deep_embedding=_l2_normalize(feat.deep_embedding),
            color_descriptor=_l2_normalize(feat.color_descriptor),
        )
        if self.body_embeddings and self.match_body(norm_feat, top_k=1) >= 0.88:
            return False
        self.negative_body_embeddings.append(norm_feat.deep_embedding)
        self.negative_color_descriptors.append(norm_feat.color_descriptor)
        return True

    def add_keyframe_selection(
        self,
        keyframe: SampledKeyframe,
        det_id: int,
        angle_label: str = "auto",
        face_extractor: FaceEmbeddingExtractor | None = None,
        reid_extractor: AppearanceReIDExtractor | None = None,
    ) -> tuple[IdentitySampleRecord, int]:
        """Add chosen detection as positive target and harvest non-overlapping negatives."""
        chosen = next((d for d in keyframe.detections if d.det_id == det_id), None)
        if chosen is None:
            raise ValueError(f"Detection [{det_id}] not found in sample #{keyframe.sample_index}")
        rec = self.add_sample(
            keyframe.frame_bgr,
            chosen.bbox,
            timestamp=keyframe.timestamp,
            angle_label=angle_label,
            face_extractor=face_extractor,
            reid_extractor=reid_extractor,
        )
        neg_added = 0
        for other in keyframe.detections:
            if other.det_id == det_id:
                continue
            if _box_iou(chosen.bbox, other.bbox) < 0.20:
                if face_extractor is not None:
                    if self.add_negative_face(keyframe.frame_bgr, other.bbox, face_extractor):
                        neg_added += 1
                if reid_extractor is not None:
                    self.add_negative_body(keyframe.frame_bgr, other.bbox, reid_extractor)
        return rec, neg_added

    @staticmethod
    def _match_face_pool(
        face_emb: np.ndarray, pool: Sequence[np.ndarray], top_k: int
    ) -> float:
        if not pool:
            return 0.0
        q = _l2_normalize(face_emb)
        sims = [
            s
            for ref in pool
            if ref.shape == q.shape and math.isfinite(s := float(np.dot(q, ref)))
        ]
        if not sims:
            return 0.0
        sims.sort(reverse=True)
        k = min(max(1, int(top_k)), len(sims))
        score = sum(sims[:k]) / float(k)
        if not math.isfinite(score):
            return 0.0
        return max(0.0, min(1.0, score))

    def match_db_face(self, face_emb: np.ndarray, top_k: int = 3) -> float:
        """Compute top-k cosine similarity against permanent Face DB target embeddings only."""
        return self._match_face_pool(face_emb, self.db_face_embeddings, top_k=top_k)

    def match_db_impostor_face(self, face_emb: np.ndarray, top_k: int = 2) -> float:
        """Compute top-k cosine similarity against same-group teammate Face DB impostors."""
        return self._match_face_pool(face_emb, self.db_impostor_face_embeddings, top_k=top_k)

    def is_db_impostor_veto(
        self,
        face_emb: np.ndarray,
        lock_threshold: float = 0.40,
        impostor_floor: float = 0.38,
        impostor_margin: float = 0.08,
    ) -> tuple[bool, float, float]:
        """Evaluate relative Impostor Margin against Face DB same-group teammates."""
        if not self.db_impostor_face_embeddings:
            return False, self.match_db_face(face_emb), 0.0
        t_sim = self.match_db_face(face_emb)
        i_sim = self.match_db_impostor_face(face_emb)
        vetoed = bool(
            i_sim >= float(impostor_floor)
            and (t_sim - i_sim) < float(impostor_margin)
            and (i_sim > t_sim + 0.04 or t_sim < float(lock_threshold) + 0.08)
        )
        return vetoed, t_sim, i_sim

    def is_db_high_conf_target(
        self,
        face_emb: np.ndarray,
        body_update_threshold: float = 0.45,
        impostor_floor: float = 0.38,
        impostor_margin: float = 0.08,
    ) -> bool:
        """Return True strictly when permanent Face DB verifies target with safe teammate margin."""
        if not self.db_face_embeddings:
            return False
        vetoed, t_sim, i_sim = self.is_db_impostor_veto(
            face_emb,
            impostor_floor=impostor_floor,
            impostor_margin=impostor_margin,
        )
        if vetoed or t_sim < float(body_update_threshold):
            return False
        if self.db_impostor_face_embeddings and (t_sim - i_sim) < float(impostor_margin):
            return False
        return True

    def match_face(self, face_emb: np.ndarray, top_k: int = 3) -> float:
        """Compute top-k average cosine similarity against session & Face DB face embeddings."""
        sess_sim = self._match_face_pool(face_emb, self.face_embeddings, top_k=top_k)
        db_sim = self._match_face_pool(face_emb, self.db_face_embeddings, top_k=top_k)
        return max(sess_sim, db_sim)

    def match_session_negative_face(self, face_emb: np.ndarray, top_k: int = 2) -> float:
        """Compute top-k average cosine similarity against session-only negative face embeddings."""
        return self._match_face_pool(face_emb, self.negative_face_embeddings, top_k=top_k)

    def match_negative_face(self, face_emb: np.ndarray, top_k: int = 2) -> float:
        """Compute top-k average cosine similarity against session & Face DB impostor embeddings."""
        sess_neg = self._match_face_pool(face_emb, self.negative_face_embeddings, top_k=top_k)
        db_neg = self._match_face_pool(face_emb, self.db_impostor_face_embeddings, top_k=top_k)
        return max(sess_neg, db_neg)

    @staticmethod
    def _match_body_gallery(
        body_feat: BodyFeature,
        deep_refs: Sequence[np.ndarray],
        color_refs: Sequence[np.ndarray],
        top_k: int,
        deep_weight: float,
        color_weight: float,
    ) -> float:
        if not deep_refs:
            return 0.0
        sims: list[float] = []
        for deep_ref, col_ref in zip(deep_refs, color_refs):
            if deep_ref.shape != body_feat.deep_embedding.shape:
                continue
            ref = BodyFeature(deep_embedding=deep_ref, color_descriptor=col_ref)
            sims.append(
                AppearanceReIDExtractor.compute_similarity(
                    body_feat, ref, deep_weight=deep_weight, color_weight=color_weight
                )
            )
        if not sims:
            return 0.0
        sims.sort(reverse=True)
        k = min(top_k, len(sims))
        return float(sum(sims[:k]) / float(k))

    def match_body(
        self,
        body_feat: BodyFeature,
        top_k: int = 3,
        deep_weight: float = 0.65,
        color_weight: float = 0.35,
    ) -> float:
        """Compute top-k average cosine similarity against stored body appearance features."""
        return self._match_body_gallery(
            body_feat,
            self.body_embeddings,
            self.color_descriptors,
            top_k=top_k,
            deep_weight=deep_weight,
            color_weight=color_weight,
        )

    def match_negative_body(
        self,
        body_feat: BodyFeature,
        top_k: int = 2,
        deep_weight: float = 0.65,
        color_weight: float = 0.35,
    ) -> float:
        """Compute top-k average cosine similarity against stored negative body features."""
        return self._match_body_gallery(
            body_feat,
            self.negative_body_embeddings,
            self.negative_color_descriptors,
            top_k=top_k,
            deep_weight=deep_weight,
            color_weight=color_weight,
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "face_embeddings": [e.tolist() for e in self.face_embeddings],
            "negative_face_embeddings": [e.tolist() for e in self.negative_face_embeddings],
            "body_embeddings": [e.tolist() for e in self.body_embeddings],
            "color_descriptors": [e.tolist() for e in self.color_descriptors],
            "negative_body_embeddings": [e.tolist() for e in self.negative_body_embeddings],
            "negative_color_descriptors": [e.tolist() for e in self.negative_color_descriptors],
            "samples": [asdict(s) for s in self.samples],
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> IdentityBank:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        bank = cls()
        bank.face_embeddings = [
            np.asarray(v, dtype=np.float32) for v in payload.get("face_embeddings", [])
        ]
        bank.negative_face_embeddings = [
            np.asarray(v, dtype=np.float32) for v in payload.get("negative_face_embeddings", [])
        ]
        bank.body_embeddings = [
            np.asarray(v, dtype=np.float32) for v in payload.get("body_embeddings", [])
        ]
        bank.color_descriptors = [
            np.asarray(v, dtype=np.float32) for v in payload.get("color_descriptors", [])
        ]
        bank.negative_body_embeddings = [
            np.asarray(v, dtype=np.float32) for v in payload.get("negative_body_embeddings", [])
        ]
        bank.negative_color_descriptors = [
            np.asarray(v, dtype=np.float32) for v in payload.get("negative_color_descriptors", [])
        ]
        bank.samples = [
            IdentitySampleRecord(
                timestamp=float(s["timestamp"]),
                bbox=tuple(float(x) for x in s["bbox"]),  # type: ignore[arg-type]
                angle_label=str(s["angle_label"]),
                has_face=bool(s["has_face"]),
                has_body=bool(s["has_body"]),
                face_bbox=(
                    tuple(float(x) for x in s["face_bbox"][:4])  # type: ignore[arg-type]
                    if isinstance(s.get("face_bbox"), (list, tuple)) and len(s["face_bbox"]) >= 4
                    else None
                ),
            )
            for s in payload.get("samples", [])
        ]
        return bank
