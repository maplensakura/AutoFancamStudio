"""High-quality GPU-accelerated FFmpeg pipe exporter with lossless audio muxing and VFR-to-CFR sync."""

from __future__ import annotations

import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Iterator

import av
import cv2
import numpy as np

from .color_grade import ColorGradeParams, apply_grade, apply_grade_tensor
from .env_check import ffmpeg_supports_encoder, find_ffmpeg
from .paths import safe_cuda_available, subprocess_no_window_kwargs
from .tracker import TrackResult
from .transform import TransformParams, affine_to_torch_theta, compute_clamped_affine, transform_frame
from .video_io import ColorMetadata, VideoMetadata, VideoReader, _apply_rotation
from .watermark import WatermarkConfig, WatermarkRenderer


class ExportPreset(str, Enum):
    HEVC_NEAR_LOSSLESS = "hevc_near_lossless"
    H264_HIGH_QUALITY = "h264_high_quality"
    PRORES_422 = "prores_422"


@dataclass
class ExportConfig:
    """FFmpeg export configuration."""

    preset: ExportPreset = ExportPreset.HEVC_NEAR_LOSSLESS
    target_fps: float | None = None  # Defaults to source metadata fps
    hevc_cq: int = 15
    h264_cq: int = 15
    nvenc_preset: str = "p5"
    x265_preset: str = "medium"
    x264_preset: str = "medium"
    preserve_color_metadata: bool = True
    copy_audio: bool = True
    use_gpu_grade: bool = True
    use_gpu_pipeline: bool = True
    use_hw_decode: bool = True
    queue_size: int = 8
    verbose: bool = True
    ffmpeg_path: str | None = None


@dataclass
class ExportTiming:
    """Per-stage export timing and active backend telemetry."""

    decode_sec: float = 0.0
    transform_sec: float = 0.0
    grade_sec: float = 0.0
    watermark_sec: float = 0.0
    pipe_write_sec: float = 0.0
    total_sec: float = 0.0
    decode_backend: str = ""
    render_backend: str = ""


@dataclass
class ExportResult:
    """Summary of completed FFmpeg export run."""

    output_path: str
    encoder_used: str
    width: int
    height: int
    target_fps: float
    source_frames_read: int
    cfr_frames_written: int
    frames_duplicated: int
    frames_dropped: int
    duration_sec: float
    elapsed_sec: float
    has_audio: bool
    timing: ExportTiming | None = None


def _yuv_matrix_coeffs(color_meta: ColorMetadata | None) -> tuple[float, float, float, float, float]:
    """Return (kr, kb, y_offset, y_scale, c_scale) matching source YUV metadata."""
    cs = (color_meta.colorspace if color_meta else None) or "bt709"
    cr = (color_meta.color_range if color_meta else None) or "tv"

    if cs in ("smpte170m", "bt470bg"):
        kr, kb = 0.299, 0.114
    elif cs in ("bt2020nc", "bt2020c"):
        kr, kb = 0.2627, 0.0593
    else:
        kr, kb = 0.2126, 0.0722

    if cr == "pc":
        y_off, y_scale, c_scale = 0.0, 1.0, 1.0
    else:
        y_off, y_scale, c_scale = 16.0, 255.0 / 219.0, 255.0 / 224.0

    return kr, kb, y_off, y_scale, c_scale


class GPUFrameRenderer:
    """CUDA-accelerated transform (bicubic), float32 color grading, and alpha watermark renderer."""

    def __init__(
        self,
        transform_params: TransformParams,
        grade_params: ColorGradeParams,
        watermark_cfg: WatermarkConfig | None = None,
        color_meta: ColorMetadata | None = None,
        apply_grade_on_gpu: bool = True,
    ) -> None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for GPUFrameRenderer.")

        self.device = torch.device("cuda")
        self.transform_params = transform_params
        self.grade_params = grade_params
        self.watermark_cfg = watermark_cfg
        self.apply_grade_on_gpu = bool(apply_grade_on_gpu)
        self.out_w = max(2, int(transform_params.output_width))
        self.out_h = max(2, int(transform_params.output_height))

        self._kr, self._kb, self._y_off, self._y_scale, self._c_scale = _yuv_matrix_coeffs(
            color_meta
        )
        self._kg = 1.0 - self._kr - self._kb
        self._cr_to_r = 2.0 * (1.0 - self._kr)
        self._cb_to_b = 2.0 * (1.0 - self._kb)
        self._cr_to_g = 2.0 * self._kr * (1.0 - self._kr) / self._kg
        self._cb_to_g = 2.0 * self._kb * (1.0 - self._kb) / self._kg

        # Pre-upload watermark ROI once on GPU (only used when grading also runs on GPU or is identity)
        self._wm_fg: torch.Tensor | None = None
        self._wm_alpha: torch.Tensor | None = None
        self._wm_rect: tuple[int, int, int, int] | None = None
        self._apply_wm_on_gpu = bool(
            self.apply_grade_on_gpu or self.grade_params.is_identity()
        )
        if self._apply_wm_on_gpu and watermark_cfg is not None and watermark_cfg.enabled:
            roi_info = WatermarkRenderer().get_overlay_roi(self.out_w, self.out_h, watermark_cfg)
            if roi_info is not None:
                roi_bgra, rect = roi_info
                self._wm_rect = rect
                self._wm_fg = torch.from_numpy(
                    roi_bgra[:, :, :3].astype(np.float32) * (1.0 / 255.0)
                ).to(self.device)
                self._wm_alpha = torch.from_numpy(
                    roi_bgra[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
                ).to(self.device)

        self._pin_in: torch.Tensor | None = None
        self._uv_scale_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._ev0 = torch.cuda.Event(enable_timing=True)
        self._ev1 = torch.cuda.Event(enable_timing=True)
        self._ev2 = torch.cuda.Event(enable_timing=True)
        self._ev3 = torch.cuda.Event(enable_timing=True)

    def _pinned_upload(self, arr: np.ndarray):
        import torch

        arr_c = np.ascontiguousarray(arr)
        pin = self._pin_in
        if pin is None or tuple(pin.shape) != arr_c.shape or pin.dtype != torch.uint8:
            pin = torch.empty(arr_c.shape, dtype=torch.uint8, pin_memory=True)
            self._pin_in = pin
        np.copyto(pin.numpy(), arr_c, casting="no")
        return pin.to(self.device, non_blocking=True)

    @staticmethod
    def _apply_gpu_rotation(tensor_nchw, rotation: int):
        import torch

        if rotation == 90:
            return torch.rot90(tensor_nchw, k=-1, dims=(2, 3))
        if rotation == 180:
            return torch.rot90(tensor_nchw, k=2, dims=(2, 3))
        if rotation == 270:
            return torch.rot90(tensor_nchw, k=1, dims=(2, 3))
        return tensor_nchw

    def _finish_frame(
        self,
        t_bgr_01,
        out_pin,
    ) -> tuple[np.ndarray, tuple[float, float, float]]:
        import torch

        self._ev1.record()
        if self.apply_grade_on_gpu and not self.grade_params.is_identity():
            t_bgr_01 = apply_grade_tensor(t_bgr_01, self.grade_params)

        self._ev2.record()
        if self._wm_rect is not None and self._wm_fg is not None and self._wm_alpha is not None:
            x0, y0, x1, y1 = self._wm_rect
            roi = t_bgr_01[y0:y1, x0:x1]
            t_bgr_01[y0:y1, x0:x1] = self._wm_fg * self._wm_alpha + roi * (1.0 - self._wm_alpha)

        self._ev3.record()
        out_u8 = torch.round(t_bgr_01.mul_(255.0)).clamp_(0.0, 255.0).to(torch.uint8)
        if out_pin is not None:
            out_pin.copy_(out_u8, non_blocking=False)
            out_np = out_pin.numpy()
        else:
            out_np = out_u8.cpu().numpy()

        t_xfm = self._ev0.elapsed_time(self._ev1) * 1e-3
        t_grd = self._ev1.elapsed_time(self._ev2) * 1e-3
        t_wm = self._ev2.elapsed_time(self._ev3) * 1e-3
        return out_np, (t_xfm, t_grd, t_wm)

    def render_yuv(
        self,
        yuv_arr: np.ndarray,
        fmt: str,
        coded_w: int,
        coded_h: int,
        rotation: int,
        center_xy: tuple[float, float],
        out_pin=None,
    ) -> tuple[np.ndarray, tuple[float, float, float]]:
        """Warp YUV420/NV12 on GPU before YUV->BGR conversion, then grade & watermark."""
        import torch
        import torch.nn.functional as F

        with torch.inference_mode():
            t_u8 = self._pinned_upload(yuv_arr)
            self._ev0.record()

            y_p = t_u8[:coded_h, :coded_w].unsqueeze(0).unsqueeze(0).float()
            if fmt == "nv12":
                uv_p = (
                    t_u8[coded_h:, :coded_w]
                    .reshape(coded_h // 2, coded_w // 2, 2)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .float()
                )
            else:
                u_rows = coded_h // 4
                u_p = t_u8[coded_h : coded_h + u_rows, :coded_w].reshape(
                    1, 1, coded_h // 2, coded_w // 2
                ).float()
                v_p = t_u8[coded_h + u_rows :, :coded_w].reshape(
                    1, 1, coded_h // 2, coded_w // 2
                ).float()
                uv_p = torch.cat([u_p, v_p], dim=1)

            if rotation in (90, 180, 270):
                y_p = self._apply_gpu_rotation(y_p, rotation)
                uv_p = self._apply_gpu_rotation(uv_p, rotation)

            disp_h = int(y_p.shape[2])
            disp_w = int(y_p.shape[3])

            matrix, _ = compute_clamped_affine(disp_w, disp_h, center_xy, self.transform_params)
            theta_np = affine_to_torch_theta(matrix, disp_w, disp_h, self.out_w, self.out_h)
            theta_gpu = torch.from_numpy(theta_np).unsqueeze(0).to(self.device, non_blocking=True)

            gy = F.affine_grid(theta_gpu, (1, 1, self.out_h, self.out_w), align_corners=True)
            wy = F.grid_sample(
                y_p, gy, mode="bicubic", padding_mode="reflection", align_corners=True
            )[0, 0]

            uv_key = (disp_w, disp_h)
            uv_scale = self._uv_scale_cache.get(uv_key)
            if uv_scale is None:
                uv_scale = torch.tensor(
                    [(disp_w - 1.0) / float(disp_w), (disp_h - 1.0) / float(disp_h)],
                    device=self.device,
                    dtype=torch.float32,
                ).view(1, 1, 1, 2)
                self._uv_scale_cache[uv_key] = uv_scale

            wuv = F.grid_sample(
                uv_p,
                gy * uv_scale,
                mode="bilinear",
                padding_mode="reflection",
                align_corners=False,
            )[0]

            y_lin = (wy - self._y_off) * self._y_scale
            cb = (wuv[0] - 128.0) * self._c_scale
            cr = (wuv[1] - 128.0) * self._c_scale

            r = y_lin + self._cr_to_r * cr
            b = y_lin + self._cb_to_b * cb
            g = y_lin - self._cr_to_g * cr - self._cb_to_g * cb
            t_bgr_01 = torch.stack([b, g, r], dim=2).clamp_(0.0, 255.0).mul_(1.0 / 255.0)
            return self._finish_frame(t_bgr_01, out_pin)

    def render_bgr(
        self,
        frame_bgr: np.ndarray,
        center_xy: tuple[float, float],
        out_pin=None,
    ) -> tuple[np.ndarray, tuple[float, float, float]]:
        """Warp post-rotation BGR24 on GPU (bicubic), then grade & watermark."""
        import torch
        import torch.nn.functional as F

        src_h, src_w = frame_bgr.shape[:2]
        with torch.inference_mode():
            t_u8 = self._pinned_upload(frame_bgr)
            self._ev0.record()

            src_nchw = t_u8.permute(2, 0, 1).unsqueeze(0).float().mul_(1.0 / 255.0)
            matrix, _ = compute_clamped_affine(src_w, src_h, center_xy, self.transform_params)
            theta_np = affine_to_torch_theta(matrix, src_w, src_h, self.out_w, self.out_h)
            theta_gpu = torch.from_numpy(theta_np).unsqueeze(0).to(self.device, non_blocking=True)

            grid = F.affine_grid(theta_gpu, (1, 3, self.out_h, self.out_w), align_corners=True)
            warped = F.grid_sample(
                src_nchw, grid, mode="bicubic", padding_mode="reflection", align_corners=True
            )[0]
            t_bgr_01 = warped.permute(1, 2, 0).contiguous().clamp_(0.0, 1.0)
            return self._finish_frame(t_bgr_01, out_pin)


def _iter_export_frames(
    source_video: str | Path,
    meta: VideoMetadata,
    use_hw_decode: bool = True,
) -> Iterator[tuple[int, float, str, np.ndarray, str, int, int, int]]:
    """Fast PyAV export decoder: CUDA HWAccel nv12 -> CPU AUTO yuv420p -> CPU bgr24."""
    fps = meta.fps if meta.fps > 1e-3 else 30.0
    rotation = meta.rotation

    def _calc_pts(frame: av.VideoFrame, stream: av.video.stream.VideoStream, idx: int) -> float:
        if frame.pts is not None and stream.time_base is not None:
            return float(frame.pts * stream.time_base)
        if frame.time is not None:
            return float(frame.time)
        return idx / fps

    container = None
    stream = None
    first_frame = None
    first_arr = None
    fmt = "bgr24"
    backend = "pyav_cpu_bgr24"

    if use_hw_decode:
        try:
            from av.codec.hwaccel import HWAccel

            cand_c = av.open(
                str(source_video),
                hwaccel=HWAccel(device_type="cuda", allow_software_fallback=True),
            )
            try:
                cand_s = cand_c.streams.video[0]
                for fr in cand_c.decode(cand_s):
                    arr = fr.to_ndarray(format="nv12")
                    cw, ch = int(fr.width), int(fr.height)
                    if (
                        cw % 2 == 0
                        and ch % 2 == 0
                        and arr.ndim == 2
                        and arr.shape == (ch * 3 // 2, cw)
                    ):
                        container = cand_c
                        stream = cand_s
                        first_frame = fr
                        first_arr = arr
                        fmt = "nv12"
                        backend = "pyav_cuda_nv12"
                    break
            except Exception:
                pass
            if container is None:
                cand_c.close()
        except Exception:
            pass

    if container is None:
        container = av.open(str(source_video))
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for fr in container.decode(stream):
            first_frame = fr
            cw, ch = int(fr.width), int(fr.height)
            pname = getattr(getattr(fr, "format", None), "name", "")
            if pname in ("yuv420p", "yuvj420p") and cw % 2 == 0 and ch % 2 == 0:
                arr = fr.to_ndarray(format="yuv420p")
                if arr.ndim == 2 and arr.shape == (ch * 3 // 2, cw):
                    first_arr = arr
                    fmt = "yuv420p"
                    backend = "pyav_cpu_yuv420p"
            if first_arr is None:
                bgr = fr.to_ndarray(format="bgr24")
                first_arr = np.ascontiguousarray(_apply_rotation(bgr, rotation))
                fmt = "bgr24"
                backend = "pyav_cpu_bgr24"
            break

    try:
        if first_frame is None or first_arr is None or stream is None:
            return

        cw = int(first_frame.width)
        ch = int(first_frame.height)
        pts0 = _calc_pts(first_frame, stream, 0)
        yield (0, pts0, fmt, first_arr, backend, cw, ch, rotation)

        idx = 1
        for fr in container.decode(stream):
            pts = _calc_pts(fr, stream, idx)
            if fmt == "bgr24":
                bgr = fr.to_ndarray(format="bgr24")
                arr = np.ascontiguousarray(_apply_rotation(bgr, rotation))
            else:
                arr = fr.to_ndarray(format=fmt)
            yield (idx, pts, fmt, arr, backend, int(fr.width), int(fr.height), rotation)
            idx += 1
    finally:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass


def _to_bgr24_cpu(
    arr: np.ndarray, fmt: str, coded_w: int, coded_h: int, rotation: int
) -> np.ndarray:
    if fmt == "bgr24":
        return arr
    if fmt == "nv12":
        bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)
    else:
        bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_I420)
    return np.ascontiguousarray(_apply_rotation(bgr, rotation))


class VideoExporter:
    """Pipes processed full-res BGR frames into FFmpeg while copying original audio."""

    def __init__(self, ffmpeg_path: str | None = None) -> None:
        self.ffmpeg_path = find_ffmpeg(ffmpeg_path)
        if not self.ffmpeg_path:
            raise FileNotFoundError(
                "FFmpeg executable not found. Install Gyan.FFmpeg or set AUTOFANCAM_FFMPEG."
            )

    def resolve_encoder(self, config: ExportConfig) -> tuple[str, list[str]]:
        """Select optimal available FFmpeg video encoder and codec arguments."""
        ff = config.ffmpeg_path or self.ffmpeg_path
        assert ff is not None

        if config.preset == ExportPreset.PRORES_422:
            if not ffmpeg_supports_encoder(ff, "prores_ks", probe_hw=False):
                raise RuntimeError("FFmpeg does not support 'prores_ks' encoder.")
            return (
                "prores_ks",
                [
                    "-c:v",
                    "prores_ks",
                    "-profile:v",
                    "2",
                    "-vendor",
                    "apl0",
                    "-pix_fmt",
                    "yuv422p10le",
                ],
            )

        if config.preset == ExportPreset.H264_HIGH_QUALITY:
            if ffmpeg_supports_encoder(ff, "h264_nvenc", probe_hw=True):
                return (
                    "h264_nvenc",
                    [
                        "-c:v",
                        "h264_nvenc",
                        "-rc",
                        "vbr",
                        "-cq",
                        str(int(config.h264_cq)),
                        "-b:v",
                        "0",
                        "-preset",
                        config.nvenc_preset,
                        "-profile:v",
                        "high",
                        "-pix_fmt",
                        "yuv420p",
                    ],
                )
            if ffmpeg_supports_encoder(ff, "libx264", probe_hw=False):
                return (
                    "libx264",
                    [
                        "-c:v",
                        "libx264",
                        "-crf",
                        str(int(config.h264_cq)),
                        "-preset",
                        config.x264_preset,
                        "-profile:v",
                        "high",
                        "-pix_fmt",
                        "yuv420p",
                    ],
                )
            raise RuntimeError("Neither 'h264_nvenc' nor 'libx264' is available in FFmpeg.")

        # Near-lossless H.265 / HEVC: prefer NVENC CQ 15, fallback to libx265 CRF 15
        if ffmpeg_supports_encoder(ff, "hevc_nvenc", probe_hw=True):
            return (
                "hevc_nvenc",
                [
                    "-c:v",
                    "hevc_nvenc",
                    "-rc",
                    "vbr",
                    "-cq",
                    str(int(config.hevc_cq)),
                    "-b:v",
                    "0",
                    "-preset",
                    config.nvenc_preset,
                    "-pix_fmt",
                    "yuv420p",
                    "-tag:v",
                    "hvc1",
                ],
            )

        if ffmpeg_supports_encoder(ff, "libx265", probe_hw=False):
            return (
                "libx265",
                [
                    "-c:v",
                    "libx265",
                    "-crf",
                    str(int(config.hevc_cq)),
                    "-preset",
                    config.x265_preset,
                    "-pix_fmt",
                    "yuv420p",
                    "-tag:v",
                    "hvc1",
                ],
            )

        raise RuntimeError("Neither 'hevc_nvenc' nor 'libx265' is available in FFmpeg.")

    def _render_frame(
        self,
        src_bgr: np.ndarray,
        center_xy: tuple[float, float],
        transform_params: TransformParams,
        grade_params: ColorGradeParams,
        watermark_cfg: WatermarkConfig | None,
        wm_renderer: WatermarkRenderer,
        use_gpu_grade: bool,
    ) -> bytes:
        reframed = transform_frame(src_bgr, center_xy, transform_params)
        graded = apply_grade(reframed, grade_params, use_gpu=use_gpu_grade)
        if watermark_cfg is not None and watermark_cfg.enabled:
            graded = wm_renderer.apply(graded, watermark_cfg)
        return np.ascontiguousarray(graded).tobytes()

    @staticmethod
    def _center_for_pts(track_result: TrackResult, pts: float) -> tuple[float, float]:
        frames = track_result.frames
        if not frames:
            meta = track_result.video_meta
            return (meta.width * 0.5, meta.height * 0.5)
        if pts <= frames[0].pts:
            return frames[0].smoothed_center
        if pts >= frames[-1].pts:
            return frames[-1].smoothed_center

        # Binary search for bracketing track frames
        lo, hi = 0, len(frames) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if frames[mid].pts <= pts:
                lo = mid
            else:
                hi = mid

        f0 = frames[lo]
        f1 = frames[hi]
        dt = f1.pts - f0.pts
        if dt <= 1e-6:
            return f0.smoothed_center
        alpha = max(0.0, min(1.0, (pts - f0.pts) / dt))
        cx = f0.smoothed_center[0] + (f1.smoothed_center[0] - f0.smoothed_center[0]) * alpha
        cy = f0.smoothed_center[1] + (f1.smoothed_center[1] - f0.smoothed_center[1]) * alpha
        return (cx, cy)

    def export(
        self,
        source_video: str | Path,
        output_path: str | Path,
        track_result: TrackResult,
        transform_params: TransformParams,
        grade_params: ColorGradeParams | None = None,
        watermark_cfg: WatermarkConfig | None = None,
        export_config: ExportConfig | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ExportResult:
        """Render reframed/graded/watermarked frames via 3-stage async GPU pipeline into FFmpeg."""
        t_start = time.perf_counter()
        cfg = export_config or ExportConfig()
        grade = grade_params or ColorGradeParams()
        wm_renderer = WatermarkRenderer()

        ff = cfg.ffmpeg_path or self.ffmpeg_path
        assert ff is not None
        encoder_name, codec_args = self.resolve_encoder(cfg)

        out_path = Path(output_path)
        if cfg.preset == ExportPreset.PRORES_422 and out_path.suffix.lower() != ".mov":
            out_path = out_path.with_suffix(".mov")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        meta: VideoMetadata = track_result.video_meta
        target_fps = float(cfg.target_fps or meta.fps or 30.0)
        if target_fps <= 0.0:
            target_fps = 30.0
        frame_step = 1.0 / target_fps

        out_w = int(transform_params.output_width)
        out_h = int(transform_params.output_height)
        use_audio = bool(cfg.copy_audio and meta.has_audio)

        cmd: list[str] = [
            ff,
            "-y",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            f"{target_fps:.6f}",
            "-i",
            "-",
        ]

        if use_audio:
            cmd.extend(["-i", str(Path(source_video))])

        cmd.extend(["-map", "0:v:0"])
        if use_audio:
            cmd.extend(["-map", "1:a?", "-c:a", "copy", "-shortest"])

        target_pix_fmt = "yuv422p10le" if cfg.preset == ExportPreset.PRORES_422 else "yuv420p"
        if cfg.preserve_color_metadata:
            cmd.extend(["-vf", meta.color.to_ffmpeg_filter(target_pix_fmt, default_bt709=True)])
            cmd.extend(meta.color.to_ffmpeg_args(default_bt709=True))

        cmd.extend(codec_args)

        if out_path.suffix.lower() in (".mp4", ".mov"):
            cmd.extend(["-movflags", "+faststart"])

        cmd.append(str(out_path))

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=max(out_w * out_h * 3 * 2, 4 << 20),
            **subprocess_no_window_kwargs(),
        )
        assert proc.stdin is not None and proc.stderr is not None

        stderr_chunks: list[bytes] = []

        def _drain_stderr() -> None:
            while True:
                chunk = proc.stderr.read(4096)  # type: ignore[union-attr]
                if not chunk:
                    break
                stderr_chunks.append(chunk)

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()

        q_size = max(2, int(cfg.queue_size))
        est_total_cfr = max(1, int(round((meta.duration or 1.0) * target_fps)))
        timing = ExportTiming()

        cuda_ok, _ = safe_cuda_available()
        effective_hw_decode = bool(cfg.use_hw_decode and cuda_ok)
        effective_gpu_pipeline = bool(cfg.use_gpu_pipeline and cuda_ok)
        effective_gpu_grade = bool(cfg.use_gpu_grade and cuda_ok)

        # Initialize GPU renderer & pinned output pool if enabled and CUDA available
        gpu_renderer: GPUFrameRenderer | None = None
        free_out_q: queue.Queue = queue.Queue()
        if effective_gpu_pipeline:
            try:
                import torch

                gpu_renderer = GPUFrameRenderer(
                    transform_params=transform_params,
                    grade_params=grade,
                    watermark_cfg=watermark_cfg,
                    color_meta=meta.color,
                    apply_grade_on_gpu=effective_gpu_grade,
                )
                timing.render_backend = "torch_cuda"
                for _ in range(q_size + 3):
                    free_out_q.put(
                        torch.empty((out_h, out_w, 3), dtype=torch.uint8, pin_memory=True)
                    )
            except Exception:
                gpu_renderer = None

        if gpu_renderer is None:
            timing.render_backend = "cpu_cv2_numpy"

        q_dec: queue.Queue = queue.Queue(maxsize=q_size)
        q_out: queue.Queue = queue.Queue(maxsize=q_size)
        stop_event = threading.Event()
        errors: list[BaseException] = []
        broken_pipe = False
        cancelled = False

        source_frames_read = 0
        cfr_frames_written = 0
        frames_duplicated = 0

        def _q_put(q: queue.Queue, item: object) -> bool:
            while not stop_event.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    stop_event.set()
                    return False
                try:
                    q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def _q_get(q: queue.Queue):
            while not stop_event.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    stop_event.set()
                    return None, False
                try:
                    return q.get(timeout=0.1), True
                except queue.Empty:
                    continue
            return None, False

        def _decoder_worker() -> None:
            nonlocal source_frames_read
            try:
                dec_iter = _iter_export_frames(
                    source_video, meta=meta, use_hw_decode=effective_hw_decode
                )
                prev_item = None
                curr_item = None

                t_d0 = time.perf_counter()
                try:
                    curr_item = next(dec_iter)
                    source_frames_read += 1
                    timing.decode_backend = curr_item[4]
                except StopIteration:
                    curr_item = None
                timing.decode_sec += time.perf_counter() - t_d0

                if curr_item is not None:
                    slot_idx = 0
                    last_emitted_src_idx = -1
                    while not stop_event.is_set():
                        if cancel_event is not None and cancel_event.is_set():
                            stop_event.set()
                            break
                        target_t = slot_idx * frame_step
                        while curr_item is not None and curr_item[1] < target_t:
                            prev_item = curr_item
                            t_d = time.perf_counter()
                            try:
                                curr_item = next(dec_iter)
                                source_frames_read += 1
                            except StopIteration:
                                curr_item = None
                                timing.decode_sec += time.perf_counter() - t_d
                                break
                            timing.decode_sec += time.perf_counter() - t_d

                        if curr_item is None:
                            if prev_item is not None and target_t <= (
                                meta.duration - 0.5 * frame_step
                            ):
                                chosen = prev_item
                            else:
                                break
                        elif prev_item is not None and (
                            abs(prev_item[1] - target_t) <= abs(curr_item[1] - target_t)
                        ):
                            chosen = prev_item
                        else:
                            chosen = curr_item

                        c_idx, c_pts, c_fmt, c_arr, _, c_w, c_h, c_rot = chosen
                        if c_idx == last_emitted_src_idx:
                            if not _q_put(q_dec, (c_idx, c_pts, "dup", None, c_w, c_h, c_rot)):
                                break
                        else:
                            if not _q_put(q_dec, (c_idx, c_pts, c_fmt, c_arr, c_w, c_h, c_rot)):
                                break
                            last_emitted_src_idx = c_idx

                        slot_idx += 1
                        if meta.duration > 0.0 and (slot_idx * frame_step) > (
                            meta.duration + 0.5 * frame_step
                        ):
                            break
            except BaseException as exc:
                errors.append(exc)
                stop_event.set()
            finally:
                while True:
                    try:
                        q_dec.put(None, timeout=0.1)
                        break
                    except queue.Full:
                        if stop_event.is_set():
                            try:
                                q_dec.get_nowait()
                            except queue.Empty:
                                pass

        def _writer_worker() -> None:
            nonlocal cfr_frames_written, broken_pipe
            last_out_np: np.ndarray | None = None
            last_out_pin = None
            try:
                while not stop_event.is_set():
                    item, ok = _q_get(q_out)
                    if not ok or item is None:
                        break
                    kind, out_np, out_pin = item
                    if kind == "eof":
                        break
                    if kind == "dup":
                        if last_out_np is not None:
                            t_w0 = time.perf_counter()
                            proc.stdin.write(memoryview(last_out_np))  # type: ignore[union-attr]
                            timing.pipe_write_sec += time.perf_counter() - t_w0
                            cfr_frames_written += 1
                    else:
                        t_w0 = time.perf_counter()
                        proc.stdin.write(memoryview(out_np))  # type: ignore[union-attr]
                        timing.pipe_write_sec += time.perf_counter() - t_w0
                        cfr_frames_written += 1
                        if last_out_pin is not None:
                            free_out_q.put(last_out_pin)
                        last_out_np = out_np
                        last_out_pin = out_pin

                    if progress_callback is not None:
                        progress_callback(cfr_frames_written, est_total_cfr)
            except BrokenPipeError:
                broken_pipe = True
                stop_event.set()
            except BaseException as exc:
                errors.append(exc)
                stop_event.set()

        dec_thread = threading.Thread(target=_decoder_worker, daemon=True)
        wr_thread = threading.Thread(target=_writer_worker, daemon=True)
        dec_thread.start()
        wr_thread.start()

        try:
            while not stop_event.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    stop_event.set()
                    break
                item, ok = _q_get(q_dec)
                if not ok or item is None:
                    break
                c_idx, c_pts, c_fmt, c_arr, c_w, c_h, c_rot = item
                if c_fmt == "dup":
                    frames_duplicated += 1
                    if not _q_put(q_out, ("dup", None, None)):
                        break
                    continue

                center = self._center_for_pts(track_result, c_pts)
                out_np = None
                out_pin = None

                if gpu_renderer is not None:
                    out_pin, ok_pin = _q_get(free_out_q)
                    if not ok_pin:
                        break
                    try:
                        if c_fmt in ("nv12", "yuv420p"):
                            out_np, (t_x, t_g, t_w) = gpu_renderer.render_yuv(
                                c_arr, c_fmt, c_w, c_h, c_rot, center, out_pin=out_pin
                            )
                        else:
                            out_np, (t_x, t_g, t_w) = gpu_renderer.render_bgr(
                                c_arr, center, out_pin=out_pin
                            )
                        timing.transform_sec += t_x
                        timing.grade_sec += t_g
                        timing.watermark_sec += t_w

                        # If user disabled GPU grading while keeping GPU pipeline, finish grade+wm on CPU
                        if not effective_gpu_grade and not grade.is_identity():
                            t_g0 = time.perf_counter()
                            graded = apply_grade(out_np, grade, use_gpu=False)
                            timing.grade_sec += time.perf_counter() - t_g0
                            if watermark_cfg is not None and watermark_cfg.enabled:
                                t_w0 = time.perf_counter()
                                graded = wm_renderer.apply(graded, watermark_cfg)
                                timing.watermark_sec += time.perf_counter() - t_w0
                            out_np = np.ascontiguousarray(graded)
                            free_out_q.put(out_pin)
                            out_pin = None
                    except Exception as exc:
                        if "CUDA" in str(exc).upper() or "OUT OF MEMORY" in str(exc).upper():
                            if out_pin is not None:
                                free_out_q.put(out_pin)
                                out_pin = None
                            gpu_renderer = None
                            timing.render_backend = "cpu_cv2_numpy"
                            out_np = None
                        else:
                            if out_pin is not None:
                                free_out_q.put(out_pin)
                            raise

                if out_np is None:
                    src_bgr = _to_bgr24_cpu(c_arr, c_fmt, c_w, c_h, c_rot)
                    t0_x = time.perf_counter()
                    reframed = transform_frame(src_bgr, center, transform_params)
                    t1_g = time.perf_counter()
                    graded = apply_grade(reframed, grade, use_gpu=effective_gpu_grade)
                    t2_w = time.perf_counter()
                    if watermark_cfg is not None and watermark_cfg.enabled:
                        graded = wm_renderer.apply(graded, watermark_cfg)
                    t3_w = time.perf_counter()
                    timing.transform_sec += t1_g - t0_x
                    timing.grade_sec += t2_w - t1_g
                    timing.watermark_sec += t3_w - t2_w
                    out_np = np.ascontiguousarray(graded)
                    out_pin = None

                if not _q_put(q_out, ("frame", out_np, out_pin)):
                    if out_pin is not None:
                        free_out_q.put(out_pin)
                    break

            if not stop_event.is_set():
                while not stop_event.is_set():
                    try:
                        q_out.put(("eof", None, None), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            errors.append(exc)
            stop_event.set()
        finally:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                stop_event.set()
            dec_thread.join(timeout=3.0)
            wr_thread.join(timeout=3.0)
            try:
                proc.stdin.close()
            except Exception:
                pass

        if cancelled:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            stderr_thread.join(timeout=2.0)
            try:
                if out_path.is_file():
                    out_path.unlink()
            except Exception:
                pass
            raise InterruptedError("Export cancelled by user")

        returncode = proc.wait()
        stderr_thread.join(timeout=5.0)
        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()

        if errors:
            raise errors[0]

        if broken_pipe or returncode != 0:
            raise RuntimeError(
                f"FFmpeg export failed (rc={returncode}, encoder={encoder_name}):\n{stderr_text}"
            )

        elapsed = time.perf_counter() - t_start
        timing.total_sec = elapsed
        unique_written = max(0, cfr_frames_written - frames_duplicated)
        frames_dropped = max(0, source_frames_read - unique_written)

        if cfg.verbose:
            tot = max(1e-6, elapsed)
            eff_fps = cfr_frames_written / tot
            print(
                f"[Exporter] Active pipeline | decode={timing.decode_backend or 'none'} | "
                f"render={timing.render_backend} | encoder={encoder_name} "
                f"({out_w}x{out_h} @ {target_fps:.2f}fps)",
                flush=True,
            )
            print(
                "[Exporter] Timing breakdown: "
                f"decode={timing.decode_sec:.2f}s | "
                f"transform={timing.transform_sec:.2f}s | "
                f"color_grade={timing.grade_sec:.2f}s | "
                f"watermark={timing.watermark_sec:.2f}s | "
                f"pipe_write={timing.pipe_write_sec:.2f}s | "
                f"total={timing.total_sec:.2f}s ({cfr_frames_written} frames @ {eff_fps:.1f} fps)",
                flush=True,
            )

        return ExportResult(
            output_path=str(out_path.resolve()),
            encoder_used=encoder_name,
            width=out_w,
            height=out_h,
            target_fps=target_fps,
            source_frames_read=source_frames_read,
            cfr_frames_written=cfr_frames_written,
            frames_duplicated=frames_duplicated,
            frames_dropped=frames_dropped,
            duration_sec=cfr_frames_written / target_fps,
            elapsed_sec=elapsed,
            has_audio=use_audio,
            timing=timing,
        )
