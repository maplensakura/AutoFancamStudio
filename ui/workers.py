"""Background QThread workers for keyframe extraction, AI tracking, re-lock, and export."""

from __future__ import annotations

import logging
import threading
import time
from typing import Sequence

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from core.color_grade import ColorGradeParams
from core.env_check import probe_export_capabilities
from core.exporter import BatchExportResult, ExportConfig, ExportResult, VideoExporter
from core.paths import APP_VERSION, flush_app_logs, release_cuda_cache
from core.update_checker import (
    DEFAULT_UPDATE_TIMEOUT_SEC,
    GITHUB_LATEST_RELEASE_API,
    check_github_latest_release,
)

logger = logging.getLogger("autofancam.workers")
from core.preview_player import (
    PreparedAudioPipe,
    PreviewVideoStream,
    ProxyCoverageMap,
    ProxyProcessController,
    ProxySpan,
    generate_preview_proxy,
    generate_segmented_preview_proxy,
)
from core.segments import ExportMode, SegmentPlan
from core.reid import AppearanceReIDExtractor
from core.sampler import (
    IdentityBank,
    PersonDetection,
    SampledKeyframe,
    YOLOPersonDetector,
    extract_keyframes,
    resample_single_keyframe,
)
from core.tracker import (
    DualLockTracker,
    ExcludedImpostorEntry,
    FaceEmbeddingExtractor,
    SessionImpostorExclusions,
    TrackResult,
    TrackerConfig,
)
from core.transform import TransformParams
from core.video_io import VideoMetadata, _demux_frame_pts
from core.watermark import WatermarkConfig
from core.waveform import (
    DEFAULT_SCRUB_SAMPLE_RATE,
    DEFAULT_WAVEFORM_BINS,
    DEFAULT_WAVEFORM_SAMPLE_RATE,
    extract_audio_waveform,
)


class KeyframeExtractWorker(QThread):
    """Extracts N evenly spaced keyframes and runs YOLO person detection off the UI thread."""

    status = Signal(str)
    finished_ok = Signal(object, object, object)  # VideoMetadata, list[SampledKeyframe], YOLOPersonDetector
    failed = Signal(str)

    def __init__(
        self,
        video_path: str,
        num_samples: int = 12,
        yolo_model: str = "yolo11n.pt",
        yolo_conf: float = 0.35,
        proxy_max_dim: int = 1280,
        detector: YOLOPersonDetector | None = None,
        keep_ranges: Sequence[tuple[float, float]] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.video_path = video_path
        self.num_samples = max(5, min(20, int(num_samples)))
        self.yolo_model = yolo_model
        self.yolo_conf = yolo_conf
        self.proxy_max_dim = proxy_max_dim
        self.detector = detector
        self.keep_ranges = list(keep_ranges) if keep_ranges else None

    def run(self) -> None:
        try:
            self.status.emit("Loading YOLO person detector...")
            det = self.detector or YOLOPersonDetector(
                model_name=self.yolo_model, conf=self.yolo_conf, device="auto"
            )
            self.status.emit(f"Extracting {self.num_samples} keyframes...")
            meta, keyframes = extract_keyframes(
                self.video_path,
                num_samples=self.num_samples,
                detector=det,
                conf=self.yolo_conf,
                proxy_max_dim=self.proxy_max_dim,
                keep_ranges=self.keep_ranges,
            )
            self.finished_ok.emit(meta, keyframes, det)
        except Exception as exc:
            logger.exception("KeyframeExtractWorker failed for %s", self.video_path)
            flush_app_logs()
            self.failed.emit(str(exc))


class TrackingWorker(QThread):
    """Builds IdentityBank and executes DualLockTracker in a background thread."""

    status = Signal(str)
    progress = Signal(int, int, float, float)  # done, total, fps, eta_sec
    finished_ok = Signal(object, object)  # TrackResult, IdentityBank
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        video_path: str,
        keyframes: Sequence[SampledKeyframe],
        selections: Sequence[tuple[int, int]],  # (sample_index, det_id)
        tracker_config: TrackerConfig,
        detector: YOLOPersonDetector | None = None,
        reid_extractor: AppearanceReIDExtractor | None = None,
        face_extractor: FaceEmbeddingExtractor | None = None,
        enable_face: bool = True,
        keep_ranges: Sequence[tuple[float, float]] | None = None,
        face_db_context: object | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.video_path = video_path
        self.keyframes = list(keyframes)
        self.selections = list(selections)
        self.tracker_config = tracker_config
        self.detector = detector
        self.reid_extractor = reid_extractor
        self.face_extractor = face_extractor
        self.face_db_context = face_db_context
        has_db = bool(
            face_db_context is not None and getattr(face_db_context, "is_valid", False)
        )
        self.enable_face = bool(enable_face or has_db)
        self.keep_ranges = list(keep_ranges) if keep_ranges else None
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            reid = self.reid_extractor
            if reid is None:
                self.status.emit("Loading Appearance Re-ID model...")
                reid = AppearanceReIDExtractor(
                    device=self.tracker_config.device,
                    use_fp16=self.tracker_config.use_fp16,
                )
            self.reid_extractor = reid

            face_ext: FaceEmbeddingExtractor | None = None
            if self.enable_face:
                face_ext = self.face_extractor
                if face_ext is None:
                    self.status.emit("Loading InsightFace ArcFace model...")
                    face_ext = FaceEmbeddingExtractor(
                        device=self.tracker_config.face_device,
                        verbose=self.tracker_config.verbose,
                    )
                self.face_extractor = face_ext

            self.status.emit("Building multi-angle target IdentityBank...")
            bank = IdentityBank()
            if self.face_db_context is not None and getattr(self.face_db_context, "is_valid", False):
                bank.attach_face_db_context(self.face_db_context)
            kf_map = {kf.sample_index: kf for kf in self.keyframes}
            for s_idx, d_id in self.selections:
                if self._cancel_event.is_set():
                    self.cancelled.emit()
                    return
                kf = kf_map.get(s_idx)
                if kf is None:
                    continue
                bank.add_keyframe_selection(
                    kf,
                    d_id,
                    angle_label="user",
                    face_extractor=face_ext,
                    reid_extractor=reid,
                )

            if not bank.has_any_identity:
                raise ValueError("No valid target samples or Face DB profile selected.")

            det = self.detector or YOLOPersonDetector(
                model_name=self.tracker_config.yolo_model,
                conf=self.tracker_config.yolo_conf,
                device=self.tracker_config.device,
                use_fp16=self.tracker_config.use_fp16,
            )
            self.detector = det
            tracker = DualLockTracker(
                config=self.tracker_config,
                detector=det,
                reid_extractor=reid,
                face_extractor=face_ext,
                enable_face=self.enable_face,
            )

            self.status.emit(
                f"Tracking ({len(bank.face_embeddings) + len(bank.db_face_embeddings)} target faces, "
                f"{len(bank.negative_face_embeddings) + len(bank.db_impostor_face_embeddings)} negative faces)..."
            )
            t0 = time.perf_counter()
            last_emit = t0

            def _on_prog(done: int, total: int) -> None:
                nonlocal last_emit
                now = time.perf_counter()
                if done < total and (now - last_emit) < 0.12:
                    return
                last_emit = now
                elapsed = max(1e-6, now - t0)
                fps = done / elapsed
                eta = max(0, total - done) / max(1e-3, fps)
                self.progress.emit(done, total, fps, eta)

            result = tracker.track_video(
                self.video_path,
                bank,
                progress_callback=_on_prog,
                cancel_event=self._cancel_event,
                keep_ranges=self.keep_ranges,
            )
            self.finished_ok.emit(result, bank)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            logger.exception("TrackingWorker failed for %s", self.video_path)
            flush_app_logs()
            self.failed.emit(str(exc))
        finally:
            release_cuda_cache()


class ExportWorker(QThread):
    """Exports full-resolution reframed, graded, and watermarked video (Merge or Batch Split)."""

    progress = Signal(int, int, float, float)  # written, total, fps, eta_sec
    batch_progress = Signal(int, int, int, int, float, float)  # seg_idx, seg_total, written, total, fps, eta_sec
    finished_ok = Signal(object)  # ExportResult | BatchExportResult
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        source_video: str,
        output_path: str,
        track_result: TrackResult,
        transform_params: TransformParams,
        grade_params: ColorGradeParams,
        watermark_cfg: WatermarkConfig,
        export_config: ExportConfig,
        segment_plan: SegmentPlan | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.source_video = source_video
        self.output_path = output_path
        self.track_result = track_result
        self.transform_params = transform_params
        self.grade_params = grade_params
        self.watermark_cfg = watermark_cfg
        self.export_config = export_config
        self.segment_plan = segment_plan
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            release_cuda_cache()
            exporter = VideoExporter(ffmpeg_path=self.export_config.ffmpeg_path)
            t0 = time.perf_counter()
            last_emit = t0
            last_seg_idx = -1

            def _on_prog(done: int, total: int) -> None:
                nonlocal last_emit
                now = time.perf_counter()
                if done < total and (now - last_emit) < 0.15:
                    return
                last_emit = now
                elapsed = max(1e-6, now - t0)
                fps = done / elapsed
                eta = max(0, total - done) / max(1e-3, fps)
                self.progress.emit(done, total, fps, eta)

            plan = self.segment_plan
            if plan is None or (plan.is_full_single_segment() and not plan.has_master_fade()):
                res: ExportResult = exporter.export(
                    source_video=self.source_video,
                    output_path=self.output_path,
                    track_result=self.track_result,
                    transform_params=self.transform_params,
                    grade_params=self.grade_params,
                    watermark_cfg=self.watermark_cfg,
                    export_config=self.export_config,
                    progress_callback=_on_prog,
                    cancel_event=self._cancel_event,
                )
                self.finished_ok.emit(res)
            elif plan.export_mode == ExportMode.BATCH_SPLIT and not plan.is_full_single_segment():
                def _on_batch_prog(
                    overall_done: int,
                    overall_total: int,
                    seg_idx: int,
                    seg_total: int,
                    _fname: str,
                ) -> None:
                    nonlocal last_emit, last_seg_idx
                    now = time.perf_counter()
                    if (
                        seg_idx == last_seg_idx
                        and overall_done < overall_total
                        and (now - last_emit) < 0.15
                    ):
                        return
                    last_emit = now
                    last_seg_idx = seg_idx
                    elapsed = max(1e-6, now - t0)
                    fps = overall_done / elapsed
                    eta = max(0, overall_total - overall_done) / max(1e-3, fps)
                    self.batch_progress.emit(
                        seg_idx, seg_total, overall_done, overall_total, fps, eta
                    )

                batch_res: BatchExportResult = exporter.export_segments_batch(
                    source_video=self.source_video,
                    output_dir=self.output_path,
                    track_result=self.track_result,
                    transform_params=self.transform_params,
                    segment_plan=plan,
                    grade_params=self.grade_params,
                    watermark_cfg=self.watermark_cfg,
                    export_config=self.export_config,
                    progress_callback=_on_batch_prog,
                    cancel_event=self._cancel_event,
                )
                self.finished_ok.emit(batch_res)
            else:
                res = exporter.export_segments_merged(
                    source_video=self.source_video,
                    output_path=self.output_path,
                    track_result=self.track_result,
                    transform_params=self.transform_params,
                    segment_plan=plan,
                    grade_params=self.grade_params,
                    watermark_cfg=self.watermark_cfg,
                    export_config=self.export_config,
                    progress_callback=_on_prog,
                    cancel_event=self._cancel_event,
                )
                self.finished_ok.emit(res)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            logger.exception("ExportWorker failed for %s -> %s", self.source_video, self.output_path)
            flush_app_logs()
            self.failed.emit(str(exc))
        finally:
            release_cuda_cache()


class SingleFrameDetectWorker(QThread):
    """Runs YOLO person detection on one source frame for the Quick Re-Lock dialog."""

    finished_ok = Signal(object)  # list[PersonDetection]
    failed = Signal(str)

    def __init__(
        self,
        frame_bgr: np.ndarray,
        detector: YOLOPersonDetector | None = None,
        conf: float = 0.30,
        proxy_max_dim: int = 1280,
        target_size: tuple[int, int] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.frame_bgr = frame_bgr
        self.detector = detector
        self.conf = conf
        self.proxy_max_dim = int(proxy_max_dim)
        self.target_size = (
            (int(target_size[0]), int(target_size[1])) if target_size is not None else None
        )

    def run(self) -> None:
        try:
            det = self.detector or YOLOPersonDetector(conf=self.conf, device="auto")
            h, w = self.frame_bgr.shape[:2]
            out_w, out_h = self.target_size if self.target_size is not None else (w, h)
            in_frame = self.frame_bgr
            if self.proxy_max_dim > 0 and max(w, h) > self.proxy_max_dim:
                scale = self.proxy_max_dim / float(max(w, h))
                nw = max(2, int(round(w * scale)))
                nh = max(2, int(round(h * scale)))
                in_frame = cv2.resize(in_frame, (nw, nh), interpolation=cv2.INTER_AREA)
            dets: list[PersonDetection] = det.detect(
                in_frame, conf=self.conf, scale_to=(out_w, out_h)
            )
            self.finished_ok.emit(dets)
        except Exception as exc:
            logger.exception("SingleFrameDetectWorker failed")
            flush_app_logs()
            self.failed.emit(str(exc))


class RelockTrackWorker(QThread):
    """Enriches IdentityBank at a re-lock frame and re-tracks the affected segment off the UI thread."""

    status = Signal(str)
    progress = Signal(int, int, float, float)  # done, total, fps, eta_sec
    finished_ok = Signal(object, object)  # TrackResult, IdentityBank
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        video_path: str,
        track_result: TrackResult,
        identity_bank: IdentityBank | None,
        frame_index: int,
        frame_bgr: np.ndarray,
        selected_center: tuple[float, float],
        selected_bbox: tuple[float, float, float, float] | None = None,
        frame_detections: Sequence[PersonDetection] | None = None,
        mode: str = "smart_converge",
        session_exclusions: SessionImpostorExclusions | None = None,
        detector: YOLOPersonDetector | None = None,
        reid_extractor: AppearanceReIDExtractor | None = None,
        face_extractor: FaceEmbeddingExtractor | None = None,
        enable_face: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.video_path = str(video_path)
        self.track_result = track_result
        self.identity_bank = identity_bank
        self.frame_index = int(frame_index)
        self.frame_bgr = frame_bgr
        self.selected_center = (float(selected_center[0]), float(selected_center[1]))
        self.selected_bbox = (
            tuple(float(v) for v in selected_bbox) if selected_bbox is not None else None  # type: ignore[assignment]
        )
        self.frame_detections = list(frame_detections) if frame_detections else None
        self.mode = str(mode or "smart_converge")
        self.session_exclusions = session_exclusions
        self.detector = detector
        self.reid_extractor = reid_extractor
        self.face_extractor = face_extractor
        self.enable_face = bool(enable_face)
        self.relock_summary: dict = {}
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            cfg = self.track_result.config
            reid = self.reid_extractor
            if reid is None:
                self.status.emit("Loading Appearance Re-ID model...")
                reid = AppearanceReIDExtractor(
                    device=cfg.device,
                    use_fp16=cfg.use_fp16,
                )
            self.reid_extractor = reid

            face_ext: FaceEmbeddingExtractor | None = None
            if self.enable_face:
                face_ext = self.face_extractor
                if face_ext is None:
                    self.status.emit("Loading InsightFace ArcFace model...")
                    face_ext = FaceEmbeddingExtractor(
                        device=cfg.face_device,
                        verbose=cfg.verbose,
                    )
                self.face_extractor = face_ext

            det = self.detector or YOLOPersonDetector(
                model_name=cfg.yolo_model,
                conf=cfg.yolo_conf,
                device=cfg.device,
                use_fp16=cfg.use_fp16,
            )
            self.detector = det
            tracker = DualLockTracker(
                config=cfg,
                detector=det,
                reid_extractor=reid,
                face_extractor=face_ext,
                enable_face=self.enable_face,
            )
            self.status.emit("Re-locking target and re-tracking segment...")
            t0 = time.perf_counter()
            last_emit = t0

            def _on_prog(done: int, total: int) -> None:
                nonlocal last_emit
                now = time.perf_counter()
                if done < total and (now - last_emit) < 0.12:
                    return
                last_emit = now
                elapsed = max(1e-6, now - t0)
                fps = done / elapsed
                eta = max(0, total - done) / max(1e-3, fps)
                self.progress.emit(done, total, fps, eta)

            updated_track, updated_bank = tracker.relock_and_retrack(
                video_path=self.video_path,
                track_result=self.track_result,
                identity_bank=self.identity_bank,
                frame_index=self.frame_index,
                frame_bgr=self.frame_bgr,
                selected_center=self.selected_center,
                selected_bbox=self.selected_bbox,
                frame_detections=self.frame_detections,
                mode=self.mode,
                progress_callback=_on_prog,
                cancel_event=self._cancel_event,
                session_exclusions=self.session_exclusions,
            )
            self.relock_summary = dict(getattr(tracker, "last_relock_summary", {}) or {})
            self.finished_ok.emit(updated_track, updated_bank)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            logger.exception(
                "RelockTrackWorker failed for %s at frame %d",
                self.video_path,
                self.frame_index,
            )
            flush_app_logs()
            self.failed.emit(str(exc))
        finally:
            release_cuda_cache()


class ExcludeTrackWorker(QThread):
    """Marks a wrongly locked person as 'Not Target / Excluded' and runs localized re-track."""

    status = Signal(str)
    progress = Signal(int, int, float, float)  # done, total, fps, eta_sec
    finished_ok = Signal(object, object)  # TrackResult, ExcludedImpostorEntry | None
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        video_path: str,
        track_result: TrackResult,
        identity_bank: IdentityBank | None,
        session_exclusions: SessionImpostorExclusions,
        frame_index: int,
        frame_bgr: np.ndarray,
        excluded_bbox: tuple[float, float, float, float] | None = None,
        frame_detections: Sequence[PersonDetection] | None = None,
        mode: str = "smart_converge",
        detector: YOLOPersonDetector | None = None,
        reid_extractor: AppearanceReIDExtractor | None = None,
        face_extractor: FaceEmbeddingExtractor | None = None,
        enable_face: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.video_path = str(video_path)
        self.track_result = track_result
        self.identity_bank = identity_bank
        self.session_exclusions = session_exclusions
        self.frame_index = int(frame_index)
        self.frame_bgr = frame_bgr
        self.excluded_bbox = (
            tuple(float(v) for v in excluded_bbox) if excluded_bbox is not None else None  # type: ignore[assignment]
        )
        self.frame_detections = list(frame_detections) if frame_detections else None
        self.mode = str(mode or "smart_converge")
        self.detector = detector
        self.reid_extractor = reid_extractor
        self.face_extractor = face_extractor
        self.enable_face = bool(enable_face)
        self.relock_summary: dict = {}
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            cfg = self.track_result.config
            reid = self.reid_extractor
            if reid is None:
                self.status.emit("Loading Appearance Re-ID model...")
                reid = AppearanceReIDExtractor(device=cfg.device, use_fp16=cfg.use_fp16)
            self.reid_extractor = reid

            face_ext: FaceEmbeddingExtractor | None = None
            if self.enable_face:
                face_ext = self.face_extractor
                if face_ext is None:
                    self.status.emit("Loading InsightFace ArcFace model...")
                    face_ext = FaceEmbeddingExtractor(
                        device=cfg.face_device, verbose=cfg.verbose
                    )
                self.face_extractor = face_ext

            det = self.detector or YOLOPersonDetector(
                model_name=cfg.yolo_model,
                conf=cfg.yolo_conf,
                device=cfg.device,
                use_fp16=cfg.use_fp16,
            )
            self.detector = det
            tracker = DualLockTracker(
                config=cfg,
                detector=det,
                reid_extractor=reid,
                face_extractor=face_ext,
                enable_face=self.enable_face,
            )
            self.status.emit("Excluding wrong person and re-acquiring target...")
            t0 = time.perf_counter()
            last_emit = t0

            def _on_prog(done: int, total: int) -> None:
                nonlocal last_emit
                now = time.perf_counter()
                if done < total and (now - last_emit) < 0.12:
                    return
                last_emit = now
                elapsed = max(1e-6, now - t0)
                fps = done / elapsed
                eta = max(0, total - done) / max(1e-3, fps)
                self.progress.emit(done, total, fps, eta)

            updated_track, entry = tracker.exclude_and_retrack(
                video_path=self.video_path,
                track_result=self.track_result,
                identity_bank=self.identity_bank,
                session_exclusions=self.session_exclusions,
                frame_index=self.frame_index,
                frame_bgr=self.frame_bgr,
                excluded_bbox=self.excluded_bbox,
                frame_detections=self.frame_detections,
                mode=self.mode,
                progress_callback=_on_prog,
                cancel_event=self._cancel_event,
            )
            self.relock_summary = dict(getattr(tracker, "last_relock_summary", {}) or {})
            self.finished_ok.emit(updated_track, entry)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            logger.exception(
                "ExcludeTrackWorker failed for %s at frame %d",
                self.video_path,
                self.frame_index,
            )
            flush_app_logs()
            self.failed.emit(str(exc))
        finally:
            release_cuda_cache()


class EncoderProbeWorker(QThread):
    """Background runtime probe of FFmpeg hardware/software export encoders."""

    finished_ok = Signal(object)  # dict[str, bool]

    def __init__(self, ffmpeg_path: str | None = None, parent=None) -> None:
        super().__init__(parent)
        self.ffmpeg_path = ffmpeg_path

    def run(self) -> None:
        try:
            caps = probe_export_capabilities(ffmpeg_path=self.ffmpeg_path, probe_hw=True)
            self.finished_ok.emit(caps)
        except Exception:
            self.finished_ok.emit({})


class SingleKeyframeResampleWorker(QThread):
    """Resamples and runs YOLO detection on a single keyframe timestamp off the UI thread."""

    finished_ok = Signal(int, object, int, object)  # sample_index, SampledKeyframe, step_index, YOLOPersonDetector
    failed = Signal(int, str)  # sample_index, error_message

    def __init__(
        self,
        video_path: str,
        sample_index: int,
        target_timestamp: float,
        step_index: int,
        detector: YOLOPersonDetector | None = None,
        yolo_conf: float = 0.35,
        proxy_max_dim: int = 1280,
        duration_hint: float | None = None,
        keep_ranges: Sequence[tuple[float, float]] | None = None,
        anchor_timestamp: float | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.video_path = video_path
        self.sample_index = int(sample_index)
        self.target_timestamp = float(target_timestamp)
        self.step_index = int(step_index)
        self.detector = detector
        self.yolo_conf = float(yolo_conf)
        self.proxy_max_dim = int(proxy_max_dim)
        self.duration_hint = duration_hint
        self.keep_ranges = list(keep_ranges) if keep_ranges else None
        self.anchor_timestamp = float(anchor_timestamp) if anchor_timestamp is not None else None
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            if self._cancel_event.is_set():
                return
            det = self.detector or YOLOPersonDetector(conf=self.yolo_conf, device="auto")
            if self._cancel_event.is_set():
                return
            kf = resample_single_keyframe(
                video_path=self.video_path,
                sample_index=self.sample_index,
                target_timestamp=self.target_timestamp,
                detector=det,
                conf=self.yolo_conf,
                proxy_max_dim=self.proxy_max_dim,
                duration_hint=self.duration_hint,
                keep_ranges=self.keep_ranges,
                anchor_timestamp=self.anchor_timestamp,
            )
            if self._cancel_event.is_set():
                return
            if kf is None:
                self.failed.emit(
                    self.sample_index,
                    f"Could not decode frame at {self.target_timestamp:.2f}s.",
                )
                return
            self.finished_ok.emit(self.sample_index, kf, self.step_index, det)
        except Exception as exc:
            if not self._cancel_event.is_set():
                logger.exception(
                    "SingleKeyframeResampleWorker failed for %s (sample=%d, t=%.2fs)",
                    self.video_path,
                    self.sample_index,
                    self.target_timestamp,
                )
                flush_app_logs()
                self.failed.emit(self.sample_index, str(exc))


class PreviewProxyWorker(QThread):
    """Generates a 720p 8-bit H.264 smooth preview proxy (full or segment-buffered) off the UI thread."""

    progress = Signal(int)
    span_completed = Signal(object)  # ProxySpan (incremental 15s chunk availability)
    finished_ok = Signal(str)  # primary proxy file path (legacy signal)
    finished_map = Signal(object)  # ProxyCoverageMap
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        source_video: str,
        video_meta: VideoMetadata,
        proxy_max_dim: int = 1280,
        prefer_nvenc: bool = True,
        ffmpeg_path: str | None = None,
        hdr_tonemap: bool = True,
        target_ranges: Sequence[tuple[float, float]] | None = None,
        existing_map: ProxyCoverageMap | None = None,
        low_priority: bool = True,
        include_audio: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.source_video = str(source_video)
        self.video_meta = video_meta
        self.proxy_max_dim = int(proxy_max_dim)
        self.prefer_nvenc = bool(prefer_nvenc)
        self.ffmpeg_path = ffmpeg_path
        self.hdr_tonemap = bool(hdr_tonemap)
        self.target_ranges = list(target_ranges) if target_ranges else None
        self.existing_map = existing_map
        self.low_priority = bool(low_priority)
        self.include_audio = bool(include_audio)
        self.is_segmented: bool = bool(self.target_ranges)
        self.last_progress_pct: int = 0
        self.partial_spans: list[ProxySpan] = []
        self._cancel_event = threading.Event()
        self._proc_controller = ProxyProcessController()

    @property
    def is_paused(self) -> bool:
        return self._proc_controller.is_paused

    def pause(self) -> bool:
        """Non-blocking (<1ms) freeze of active FFmpeg proxy processes without losing progress."""
        return self._proc_controller.pause()

    def resume(self) -> bool:
        """Non-blocking (<1ms) resume of suspended FFmpeg proxy processes."""
        return self._proc_controller.resume()

    def request_cancel(self) -> None:
        self._cancel_event.set()
        self._proc_controller.resume_all_for_cancel()

    def run(self) -> None:
        def _emit_prog(pct: int) -> None:
            self.last_progress_pct = int(pct)
            self.progress.emit(int(pct))

        def _emit_span(span: ProxySpan) -> None:
            if not self._cancel_event.is_set():
                self.span_completed.emit(span)

        try:
            proxy_map = generate_segmented_preview_proxy(
                source_path=self.source_video,
                meta=self.video_meta,
                target_ranges=self.target_ranges,
                existing_map=self.existing_map,
                proxy_max_dim=self.proxy_max_dim,
                prefer_nvenc=self.prefer_nvenc,
                progress_callback=_emit_prog,
                cancel_event=self._cancel_event,
                ffmpeg_path=self.ffmpeg_path,
                hdr_tonemap=self.hdr_tonemap,
                low_priority=self.low_priority,
                partial_spans_out=self.partial_spans,
                include_audio=self.include_audio,
                span_completed_callback=_emit_span,
                process_controller=self._proc_controller,
            )
            if self._cancel_event.is_set():
                self.cancelled.emit()
                return
            self.finished_map.emit(proxy_map)
            if proxy_map.primary_path:
                self.finished_ok.emit(str(proxy_map.primary_path))
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            if not self._cancel_event.is_set():
                logger.exception("PreviewProxyWorker failed for %s", self.source_video)
                flush_app_logs()
                self.failed.emit(str(exc))


class AudioWaveformWorker(QThread):
    """Extracts audio waveform envelope and in-memory mono scrub PCM in one FFmpeg pass."""

    finished_ok = Signal(str, object)  # video_path, AudioWaveformData | None

    def __init__(
        self,
        video_path: str,
        duration_sec: float = 0.0,
        target_bins: int = DEFAULT_WAVEFORM_BINS,
        sample_rate: int = DEFAULT_SCRUB_SAMPLE_RATE,
        ffmpeg_path: str | None = None,
        retain_scrub_pcm: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.video_path = str(video_path)
        self.duration_sec = float(duration_sec)
        self.target_bins = int(target_bins)
        self.sample_rate = int(sample_rate)
        self.ffmpeg_path = ffmpeg_path
        self.retain_scrub_pcm = bool(retain_scrub_pcm)
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            data = extract_audio_waveform(
                video_path=self.video_path,
                duration_sec=self.duration_sec,
                target_bins=self.target_bins,
                sample_rate=self.sample_rate,
                ffmpeg_path=self.ffmpeg_path,
                cancel_event=self._cancel_event,
                retain_scrub_pcm=self.retain_scrub_pcm,
            )
            if not self._cancel_event.is_set():
                self.finished_ok.emit(self.video_path, data)
        except Exception:
            if not self._cancel_event.is_set():
                self.finished_ok.emit(self.video_path, None)


class VideoWarmupWorker(QThread):
    """Pre-demuxes the packet PTS table off the UI thread right after video load."""

    finished_ok = Signal(str, object)  # video_path, list[float] | None

    def __init__(self, video_path: str, parent=None) -> None:
        super().__init__(parent)
        self.video_path = str(video_path)
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            if self._cancel_event.is_set():
                return
            pts_table = _demux_frame_pts(self.video_path) or None
            if not self._cancel_event.is_set():
                self.finished_ok.emit(self.video_path, pts_table)
        except Exception:
            if not self._cancel_event.is_set():
                self.finished_ok.emit(self.video_path, None)


class PlaybackStartWorker(QThread):
    """Starts PreviewVideoStream and prepares FFmpeg PCM audio pipe off the UI thread.

    Strictly avoids constructing QAudioSink inside the worker thread; emits a PreparedAudioPipe
    for the Qt main thread to attach to QAudioSink after verifying generation freshness.
    """

    ready = Signal(int, float, object, object, object)  # gen, start_pts, stream, audio_pipe, pts_table
    failed = Signal(int, str)

    def __init__(
        self,
        generation: int,
        stream_path: str,
        audio_source_path: str,
        video_meta: VideoMetadata,
        start_pts: float,
        pts_table: list[float] | None = None,
        need_demux_pts: bool = False,
        source_rotation_override: int | None = None,
        source_start_offset: float = 0.0,
        hdr_tonemap: bool = True,
        has_audio: bool = False,
        audio_backend_available: bool = False,
        proxy_max_dim: int = 960,
        buffer_size: int = 24,
        ffmpeg_path: str | None = None,
        is_proxy_stream: bool = False,
        proxy_spans: Sequence[ProxySpan] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.generation = int(generation)
        self.stream_path = str(stream_path)
        self.audio_source_path = str(audio_source_path)
        self.video_meta = video_meta
        self.start_pts = max(0.0, float(start_pts))
        self.pts_table = list(pts_table) if pts_table else None
        self.need_demux_pts = bool(need_demux_pts)
        self.source_rotation_override = source_rotation_override
        self.source_start_offset = float(source_start_offset or 0.0)
        self.hdr_tonemap = bool(hdr_tonemap)
        self.has_audio = bool(has_audio)
        self.audio_backend_available = bool(audio_backend_available)
        self.proxy_max_dim = int(proxy_max_dim)
        self.buffer_size = int(buffer_size)
        self.ffmpeg_path = ffmpeg_path
        self.is_proxy_stream = bool(is_proxy_stream or proxy_spans)
        self.proxy_spans: list[ProxySpan] | None = list(proxy_spans) if proxy_spans else None
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        stream: PreviewVideoStream | None = None
        audio_pipe: PreparedAudioPipe | None = None
        try:
            if self._cancel_event.is_set():
                return

            resolved_pts = self.pts_table
            if resolved_pts is None and self.need_demux_pts and not self.is_proxy_stream:
                try:
                    resolved_pts = _demux_frame_pts(self.audio_source_path) or None
                except Exception:
                    resolved_pts = None
            if self._cancel_event.is_set():
                return

            stream = PreviewVideoStream(
                path=self.stream_path,
                meta=self.video_meta,
                start_time=self.start_pts,
                proxy_max_dim=self.proxy_max_dim,
                pts_table=resolved_pts,
                buffer_size=self.buffer_size,
                source_rotation_override=self.source_rotation_override,
                source_start_offset=self.source_start_offset,
                hdr_tonemap=self.hdr_tonemap,
                ffmpeg_path=self.ffmpeg_path,
                is_proxy_stream=self.is_proxy_stream,
                proxy_spans=self.proxy_spans,
            )

            # Start audio PCM pipe in parallel with video stream to cut startup latency
            audio_box: list[PreparedAudioPipe | None] = [None]
            audio_thread: threading.Thread | None = None
            if self.has_audio and self.audio_backend_available:
                use_proxy_audio = bool(
                    self.is_proxy_stream
                    and self.proxy_spans
                    and self.proxy_spans[0].has_audio
                )

                def _prep_audio() -> None:
                    pipe: PreparedAudioPipe | None = None
                    if use_proxy_audio and self.proxy_spans:
                        pipe = PreparedAudioPipe.start_pyav(
                            spans=self.proxy_spans,
                            start_time=self.start_pts,
                            cancel_event=self._cancel_event,
                        )
                    if pipe is None and not self._cancel_event.is_set():
                        pipe = PreparedAudioPipe.start(
                            path=self.audio_source_path,
                            start_time=self.start_pts,
                            ffmpeg_path=self.ffmpeg_path,
                            cancel_event=self._cancel_event,
                        )
                    audio_box[0] = pipe

                audio_thread = threading.Thread(target=_prep_audio, daemon=True)
                audio_thread.start()

            ok = stream.start()
            if audio_thread is not None:
                audio_thread.join(timeout=2.0)
                audio_pipe = audio_box[0]

            if not ok or self._cancel_event.is_set():
                if audio_pipe is not None:
                    audio_pipe.close()
                    audio_pipe = None
                stream.close()
                stream = None
                return

            self.ready.emit(self.generation, self.start_pts, stream, audio_pipe, resolved_pts)
            stream = None
            audio_pipe = None
        except Exception as exc:
            if audio_pipe is not None:
                try:
                    audio_pipe.close()
                except Exception:
                    pass
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            if not self._cancel_event.is_set():
                logger.exception("PlaybackStartWorker failed for %s", self.stream_path)
                flush_app_logs()
                self.failed.emit(self.generation, str(exc))


class UpdateCheckWorker(QThread):
    """Background non-blocking GitHub Releases latest-version query."""

    finished_result = Signal(object, bool)  # UpdateCheckResult, is_manual

    def __init__(
        self,
        current_version: str = APP_VERSION,
        is_manual: bool = False,
        api_url: str = GITHUB_LATEST_RELEASE_API,
        timeout_sec: float = DEFAULT_UPDATE_TIMEOUT_SEC,
        urlopen_fn=None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.current_version = str(current_version or APP_VERSION)
        self.is_manual = bool(is_manual)
        self.api_url = str(api_url)
        self.timeout_sec = float(timeout_sec)
        self.urlopen_fn = urlopen_fn

    def run(self) -> None:
        res = check_github_latest_release(
            current_version=self.current_version,
            api_url=self.api_url,
            timeout_sec=self.timeout_sec,
            urlopen_fn=self.urlopen_fn,
        )
        self.finished_result.emit(res, self.is_manual)
