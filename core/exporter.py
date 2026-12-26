"""High-quality GPU-accelerated FFmpeg pipe exporter with lossless audio muxing and VFR-to-CFR sync."""

from __future__ import annotations

import errno
import logging
import math
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Iterator

import av
import cv2
import numpy as np

from .color_grade import (
    LUT_BAKE_SIZE,
    ColorGradeParams,
    apply_grade,
    apply_lut3d_tensor,
    bake_lut3d,
    lut3d_to_torch_tensor,
    write_cube_lut,
)
from .env_check import ffmpeg_supports_encoder, find_ffmpeg
from .hdr_tonemap import tonemap_bgr01_tensor, tonemap_bgr_numpy
from .paths import safe_cuda_available, safe_fp16_available, subprocess_no_window_kwargs
from .segments import (
    ExportMode,
    SegmentPlan,
    TransitionType,
    VideoSegment,
    build_segment_output_filename,
    clamp_transition_duration,
    resolve_master_fade_durations,
)
from .tracker import TrackResult
from .transform import (
    ASPECT_PRESETS,
    RESOLUTION_PRESETS,
    TransformParams,
    affine_to_torch_theta,
    compute_clamped_affine,
    snap_even_dimension,
    transform_frame,
)
from .video_io import ColorMetadata, VideoMetadata, _apply_rotation
from .watermark import WatermarkConfig, WatermarkRenderer

logger = logging.getLogger(__name__)

SVTAV1_MAX_BITRATE_MBPS: float = 100.0
_PIPE_CHUNK_BYTES: int = 4 << 20
_INVALID_WIN_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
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


def _sanitize_output_path(output_path: str | Path, req_ext: str) -> Path:
    """Validate and sanitize output filename for Windows/POSIX while preserving directory."""
    raw = str(output_path).strip()
    if not raw:
        raise ValueError("Output path must not be empty.")
    out_path = Path(raw)
    if out_path.exists() and out_path.is_dir():
        raise ValueError(f"Output path points to a directory: {out_path}")

    raw_name = out_path.name
    if not raw_name or raw_name in (".", ".."):
        raise ValueError(f"Invalid output filename: {output_path}")

    p_tmp = Path(raw_name)
    stem = _INVALID_WIN_FILENAME_RE.sub("_", p_tmp.stem).rstrip(" .")
    if not stem or stem.upper() in _RESERVED_WIN_NAMES:
        raise ValueError(f"Invalid or reserved output filename: {raw_name}")

    ext = p_tmp.suffix.lower()
    if ext != req_ext.lower():
        ext = req_ext
    else:
        ext = p_tmp.suffix
    return out_path.with_name(f"{stem}{ext}")


def format_ffmpeg_lut3d_filter(cube_path: str | Path) -> str:
    """Build an FFmpeg lut3d filter expression with Windows-safe path escaping."""
    resolved = str(Path(cube_path).resolve()).replace("\\", "/")
    escaped = resolved.replace(":", r"\:").replace("'", r"\'")
    return f"lut3d=file='{escaped}':interp=trilinear"


def _tail_lines(text: str, max_lines: int = 20) -> str:
    """Return the last `max_lines` lines of text cleanly stripped."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "<empty>"
    return "\n".join(lines[-max_lines:])


def _format_ffmpeg_failure(
    cmd: list[str],
    returncode: int | None,
    encoder_name: str,
    stderr_text: str,
    pipe_error: BaseException | None = None,
) -> str:
    """Build detailed diagnostic message with full FFmpeg command and stderr tail."""
    cmd_str = subprocess.list2cmdline(cmd)
    stderr_tail = _tail_lines(stderr_text, max_lines=20)
    parts = [
        f"FFmpeg export failed (rc={returncode}, encoder={encoder_name})",
        f"Command: {cmd_str}",
    ]
    if pipe_error is not None:
        parts.append(f"Pipe error: {type(pipe_error).__name__}: {pipe_error}")
    parts.append(f"Stderr (last 20 lines):\n{stderr_tail}")
    return "\n".join(parts)


def _write_pipe_frame(pipe_stdin: object, arr: np.ndarray, proc: subprocess.Popen) -> None:
    """Write a contiguous frame buffer to FFmpeg stdin in bounded chunks."""
    mv = memoryview(np.ascontiguousarray(arr)).cast("B")
    total = len(mv)
    offset = 0
    while offset < total:
        if proc.poll() is not None:
            raise BrokenPipeError(
                errno.EPIPE,
                f"FFmpeg process exited early with returncode={proc.returncode}",
            )
        end = min(total, offset + _PIPE_CHUNK_BYTES)
        written = pipe_stdin.write(mv[offset:end])  # type: ignore[attr-defined]
        if written is None:
            offset = end
        elif written == 0:
            raise BrokenPipeError(errno.EPIPE, "FFmpeg stdin pipe accepted 0 bytes")
        else:
            offset += written


class ExportPreset(str, Enum):
    """Legacy v1 export presets (preserved for 100% backward compatibility)."""

    HEVC_NEAR_LOSSLESS = "hevc_near_lossless"
    H264_HIGH_QUALITY = "h264_high_quality"
    PRORES_422 = "prores_422"


class ExportCodec(str, Enum):
    """Phase 2 supported video codecs and mezzanine profiles."""

    H264_8BIT = "h264_8bit"
    HEVC_8BIT = "hevc_8bit"
    HEVC_10BIT = "hevc_10bit"
    PRORES_422_PROXY = "prores_422_proxy"
    PRORES_422_LT = "prores_422_lt"
    PRORES_422_STANDARD = "prores_422_standard"
    DNXHR_SQ = "dnxhr_sq"
    DNXHR_HQ = "dnxhr_hq"
    DNXHR_HQX = "dnxhr_hqx"
    AV1 = "av1"


class RateControlMode(str, Enum):
    """Bitrate / quality rate-control modes for H.264, H.265, and AV1."""

    AUTO_MATCH_SOURCE = "auto_match"
    CUSTOM_VBR = "custom_vbr"
    CONSTANT_QUALITY = "cq"


class AutoMatchStrategy(str, Enum):
    """Sub-modes for Auto-Match Source bitrate calculation."""

    MATCH_SOURCE = "match_100"
    SMART_CROP_SCALED = "smart_crop_scaled"


class CQTier(str, Enum):
    """Constant Quality / CRF preset tiers."""

    NEAR_LOSSLESS = "near_lossless"
    HIGH = "high"
    BALANCED = "balanced"
    CUSTOM = "custom"


CQ_TIER_VALUES: dict[CQTier, int] = {
    CQTier.NEAR_LOSSLESS: 15,
    CQTier.HIGH: 18,
    CQTier.BALANCED: 22,
}

MEZZANINE_CODECS: frozenset[ExportCodec] = frozenset(
    {
        ExportCodec.PRORES_422_PROXY,
        ExportCodec.PRORES_422_LT,
        ExportCodec.PRORES_422_STANDARD,
        ExportCodec.DNXHR_SQ,
        ExportCodec.DNXHR_HQ,
        ExportCodec.DNXHR_HQX,
    }
)

MP4_COPY_AUDIO_CODECS: frozenset[str] = frozenset(
    {"aac", "mp3", "ac3", "eac3", "alac", "mp2"}
)
MOV_COPY_AUDIO_CODECS: frozenset[str] = frozenset(
    {
        "aac",
        "mp3",
        "ac3",
        "eac3",
        "alac",
        "mp2",
        "pcm_s16le",
        "pcm_s16be",
        "pcm_s24le",
        "pcm_s24be",
        "pcm_s32le",
        "pcm_s32be",
        "pcm_f32le",
        "pcm_f32be",
        "pcm_u8",
    }
)


def is_mezzanine_codec(codec: ExportCodec) -> bool:
    """Return True for ProRes / DNxHR mezzanine codecs whose bitrate is fixed by profile."""
    return codec in MEZZANINE_CODECS


def codec_container_extension(codec: ExportCodec) -> str:
    """Return target container extension ('.mov' for ProRes/DNxHR, '.mp4' otherwise)."""
    return ".mov" if is_mezzanine_codec(codec) else ".mp4"


def preset_to_codec(preset: ExportPreset | str) -> ExportCodec:
    """Map legacy v1 ExportPreset value to its Phase 2 ExportCodec."""
    val = preset.value if isinstance(preset, ExportPreset) else str(preset)
    if val == ExportPreset.H264_HIGH_QUALITY.value:
        return ExportCodec.H264_8BIT
    if val == ExportPreset.PRORES_422.value:
        return ExportCodec.PRORES_422_STANDARD
    return ExportCodec.HEVC_8BIT


def codec_to_legacy_preset(codec: ExportCodec) -> ExportPreset:
    """Map Phase 2 ExportCodec to nearest legacy v1 ExportPreset for backward-compatible JSON."""
    if codec == ExportCodec.H264_8BIT:
        return ExportPreset.H264_HIGH_QUALITY
    if is_mezzanine_codec(codec):
        return ExportPreset.PRORES_422
    return ExportPreset.HEVC_NEAR_LOSSLESS


def is_audio_copy_compatible(audio_codec: str | None, container_ext: str) -> bool:
    """Check whether source audio stream can be safely stream-copied into target container."""
    if not audio_codec:
        return True
    codec_low = audio_codec.strip().lower()
    ext = container_ext.strip().lower()
    if ext == ".mov":
        return codec_low in MOV_COPY_AUDIO_CODECS or codec_low.startswith("pcm_")
    return codec_low in MP4_COPY_AUDIO_CODECS


def resolve_audio_args(
    has_audio: bool,
    audio_codec: str | None,
    container_ext: str,
    copy_audio: bool = True,
    allow_fallback: bool = True,
) -> tuple[str, list[str]]:
    """Return (audio_mode, ffmpeg_args): stream-copy when compatible, else AAC 320k fallback."""
    if not (copy_audio and has_audio):
        return ("none", [])
    if is_audio_copy_compatible(audio_codec, container_ext) or not allow_fallback:
        return ("copy", ["-map", "1:a?", "-c:a", "copy", "-shortest"])
    return ("aac_320k", ["-map", "1:a?", "-c:a", "aac", "-b:a", "320k", "-shortest"])


def _fmt_mbps(mbps: float) -> str:
    """Format Mbps cleanly for FFmpeg CLI flags (e.g. 50.0 -> '50M', 37.5 -> '37.5M')."""
    val = max(0.5, round(float(mbps), 1))
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val))}M"
    return f"{val:.1f}M"


def min_bitrate_floor_mbps(out_w: int, out_h: int, target_fps: float) -> float:
    """Compute resolution/FPS-aware minimum bitrate floor (e.g. 4K60 >= 50 Mbps, 1080p60 >= 20 Mbps)."""
    px_rate = max(1.0, float(out_w) * float(out_h) * max(1.0, float(target_fps)))
    knots = (
        (27_648_000.0, 10.0),   # 720p30
        (62_208_000.0, 12.0),   # 1080p30
        (124_416_000.0, 20.0),  # 1080p60
        (248_832_000.0, 35.0),  # 4K30
        (497_664_000.0, 50.0),  # 4K60
        (995_328_000.0, 90.0),  # 4K120 / 8K30
    )
    if px_rate <= knots[0][0]:
        return knots[0][1]
    for (r0, b0), (r1, b1) in zip(knots, knots[1:]):
        if px_rate <= r1:
            t = (px_rate - r0) / (r1 - r0)
            return round(b0 + (b1 - b0) * t, 1)
    # Extrapolate linearly above highest knot, capped at 300 Mbps
    extra_ratio = px_rate / knots[-1][0]
    return round(min(300.0, knots[-1][1] * extra_ratio), 1)


def compute_auto_match_bitrate_mbps(
    src_meta: VideoMetadata | None,
    out_w: int,
    out_h: int,
    target_fps: float,
    strategy: AutoMatchStrategy = AutoMatchStrategy.SMART_CROP_SCALED,
) -> tuple[float, str]:
    """Compute target Mbps and human-readable explanation for Auto-Match Source mode."""
    floor_mbps = min_bitrate_floor_mbps(out_w, out_h, target_fps)
    src_bps = src_meta.video_bitrate_bps if src_meta is not None else None
    src_mbps = (src_bps / 1_000_000.0) if (src_bps and src_bps > 0) else None

    if src_mbps is None or src_mbps < 0.2:
        fallback = round(max(floor_mbps, 20.0), 1)
        return fallback, f"Source bitrate unavailable; using {fallback:.1f} Mbps floor"

    if strategy == AutoMatchStrategy.MATCH_SOURCE:
        clamped = round(max(1.0, min(300.0, src_mbps)), 1)
        return clamped, f"Matched 100% of source ({src_mbps:.1f} Mbps)"

    src_area = (
        max(1.0, float(src_meta.width * src_meta.height))
        if (src_meta is not None and src_meta.width > 0 and src_meta.height > 0)
        else max(1.0, float(out_w * out_h))
    )
    out_area = max(1.0, float(out_w * out_h))
    area_ratio = min(1.5, out_area / src_area)
    fps_ratio = (
        min(1.5, max(0.5, float(target_fps) / float(src_meta.fps)))
        if (src_meta is not None and src_meta.fps > 1.0)
        else 1.0
    )
    scaled = src_mbps * area_ratio * fps_ratio
    cap_mbps = min(300.0, max(1.0, math.floor(src_mbps * 1.25 * 10.0) / 10.0))
    raw_target = max(floor_mbps, min(300.0, scaled))
    final_mbps = round(min(cap_mbps, raw_target), 1)
    if raw_target > cap_mbps + 1e-6:
        note = (
            f"Source {src_mbps:.1f} Mbps × {area_ratio * 100:.0f}% area = "
            f"{scaled:.1f} Mbps -> capped at 1.25× source ({final_mbps:.1f} Mbps)"
        )
    elif scaled < floor_mbps:
        note = (
            f"Source {src_mbps:.1f} Mbps × {area_ratio * 100:.0f}% area = "
            f"{scaled:.1f} Mbps -> clamped to {floor_mbps:.1f} Mbps floor"
        )
    else:
        note = (
            f"Source {src_mbps:.1f} Mbps × {area_ratio * 100:.0f}% area -> "
            f"{final_mbps:.1f} Mbps"
        )
    return final_mbps, note


@dataclass(frozen=True)
class ExportRecommendation:
    """Smart Auto Export recommendation derived from source video metadata and encoder caps."""

    aspect_ratio: str
    output_width: int
    output_height: int
    codec: ExportCodec
    encoder_backend: str
    rate_control: RateControlMode
    auto_match_strategy: AutoMatchStrategy
    cq_tier: CQTier
    cq_value: int
    target_bitrate_mbps: float
    preserve_color_metadata: bool
    copy_audio: bool
    is_10bit_source: bool
    effective_crop_width: int
    effective_crop_height: int
    source_bitrate_mbps: float | None
    res_reason_key: str
    codec_reason_key: str
    rc_reason_key: str
    summary_en: str


def _parse_aspect_ratio(aspect_ratio: str, fallback_w: int, fallback_h: int) -> tuple[float, float]:
    if aspect_ratio in ASPECT_PRESETS:
        aw, ah = ASPECT_PRESETS[aspect_ratio]
        return float(aw), float(ah)
    if ":" in aspect_ratio:
        try:
            a, b = aspect_ratio.split(":", 1)
            fa, fb = float(a.strip()), float(b.strip())
            if fa > 0.0 and fb > 0.0:
                return fa, fb
        except Exception:
            pass
    return float(max(1, fallback_w)), float(max(1, fallback_h))


def recommend_export_profile(
    meta: VideoMetadata,
    aspect_ratio: str = "9:16",
    encoder_caps: dict[str, bool] | None = None,
    custom_size: tuple[int, int] | None = None,
) -> ExportRecommendation:
    """Recommend resolution, codec, and rate-control profile for the given source video."""
    src_w = max(2, int(meta.width))
    src_h = max(2, int(meta.height))
    is_custom = aspect_ratio.strip().lower() == "custom"

    if is_custom:
        if custom_size is not None:
            out_w = snap_even_dimension(custom_size[0], minimum=64, maximum=4320)
            out_h = snap_even_dimension(custom_size[1], minimum=64, maximum=4320)
        else:
            out_w = snap_even_dimension(src_w, minimum=64, maximum=4320)
            out_h = snap_even_dimension(src_h, minimum=64, maximum=4320)
        target_ratio = out_w / float(out_h)
        src_ratio = src_w / float(src_h)
        if src_ratio > target_ratio:
            eff_h = src_h
            eff_w = max(2, int(round(src_h * target_ratio)))
        else:
            eff_w = src_w
            eff_h = max(2, int(round(src_w / target_ratio)))
        res_reason_key = "res_custom"
    else:
        aw, ah = _parse_aspect_ratio(aspect_ratio, src_w, src_h)
        target_ratio = aw / ah
        src_ratio = src_w / float(src_h)

        if src_ratio > target_ratio:
            eff_h = src_h
            eff_w = max(2, int(round(src_h * target_ratio)))
        else:
            eff_w = src_w
            eff_h = max(2, int(round(src_w / target_ratio)))

        if aspect_ratio == "9:16":
            if eff_h >= 3200 and eff_w >= 1800:
                out_w, out_h, res_reason_key = 2160, 3840, "res_4k_vertical"
            elif eff_h >= 2000 and eff_w >= 1150:
                out_w, out_h, res_reason_key = 1440, 2560, "res_4k_crop"
            elif min(src_w, src_h) <= 740:
                out_w, out_h, res_reason_key = 720, 1280, "res_720p"
            else:
                out_w, out_h, res_reason_key = 1080, 1920, "res_1080p"
        elif aspect_ratio in RESOLUTION_PRESETS and RESOLUTION_PRESETS[aspect_ratio]:
            presets = sorted(RESOLUTION_PRESETS[aspect_ratio], key=lambda item: item[1] * item[2])
            chosen = presets[0]
            for cand in presets:
                if cand[1] <= eff_w * 1.05 and cand[2] <= eff_h * 1.05:
                    chosen = cand
            out_w, out_h = int(chosen[1]), int(chosen[2])
            res_reason_key = "res_matched"
        else:
            out_w = snap_even_dimension(eff_w, minimum=64, maximum=4320)
            out_h = snap_even_dimension(eff_h, minimum=64, maximum=4320)
            res_reason_key = "res_matched"

    is_10bit = meta.is_10bit_source()
    if is_10bit:
        codec = ExportCodec.HEVC_10BIT
        nvenc_ok = True if encoder_caps is None else bool(encoder_caps.get("hevc_nvenc_10bit", False))
        codec_reason_key = "codec_hevc10_nvenc" if nvenc_ok else "codec_hevc10_cpu"
        encoder_backend = "hevc_nvenc" if nvenc_ok else "libx265"
    else:
        codec = ExportCodec.H264_8BIT
        nvenc_ok = True if encoder_caps is None else bool(encoder_caps.get("h264_nvenc", False))
        codec_reason_key = "codec_h264_nvenc" if nvenc_ok else "codec_h264_cpu"
        encoder_backend = "h264_nvenc" if nvenc_ok else "libx264"

    fps = float(meta.fps) if meta.fps and meta.fps > 1e-3 else 30.0
    floor_mbps = min_bitrate_floor_mbps(out_w, out_h, fps)
    src_mbps = (
        (meta.video_bitrate_bps / 1_000_000.0)
        if (meta.video_bitrate_bps is not None and meta.video_bitrate_bps > 0)
        else None
    )

    if codec == ExportCodec.H264_8BIT:
        cand_cq = 19
        cand_tier = CQTier.CUSTOM
    elif src_mbps is not None and src_mbps >= floor_mbps * 2.0:
        cand_cq = 16
        cand_tier = CQTier.CUSTOM
    else:
        cand_cq = 18
        cand_tier = CQTier.HIGH

    est_cq = estimate_export_size(
        ExportConfig(
            codec=codec,
            rate_control=RateControlMode.CONSTANT_QUALITY,
            cq_value=cand_cq,
            hevc_cq=cand_cq,
        ),
        out_w=out_w,
        out_h=out_h,
        target_fps=fps,
        duration_sec=max(1.0, float(meta.duration or 1.0)),
        src_meta=meta,
    )

    if src_mbps is not None and (
        src_mbps < floor_mbps * 1.15 or est_cq.video_mbps > src_mbps * 1.25
    ):
        rc_mode = RateControlMode.AUTO_MATCH_SOURCE
        target_mbps, _ = compute_auto_match_bitrate_mbps(
            src_meta=meta,
            out_w=out_w,
            out_h=out_h,
            target_fps=fps,
            strategy=AutoMatchStrategy.SMART_CROP_SCALED,
        )
        rc_reason_key = "rc_auto_match_cap"
        rc_desc = f"Auto-Match ({target_mbps:.1f} Mbps <= 1.25x source)"
    else:
        rc_mode = RateControlMode.CONSTANT_QUALITY
        target_mbps = est_cq.video_mbps
        rc_reason_key = "rc_cq_master" if cand_cq <= 16 else "rc_cq_high"
        rc_desc = f"CQ {cand_cq} (~{target_mbps:.1f} Mbps)"

    summary_en = (
        f"{out_w}x{out_h} | {codec.value} ({encoder_backend}) | {rc_desc} "
        f"| crop {eff_w}x{eff_h}"
    )
    return ExportRecommendation(
        aspect_ratio=aspect_ratio,
        output_width=out_w,
        output_height=out_h,
        codec=codec,
        encoder_backend=encoder_backend,
        rate_control=rc_mode,
        auto_match_strategy=AutoMatchStrategy.SMART_CROP_SCALED,
        cq_tier=cand_tier,
        cq_value=cand_cq,
        target_bitrate_mbps=round(max(10.0, min(300.0, target_mbps)), 1)
        if rc_mode != RateControlMode.AUTO_MATCH_SOURCE
        else float(target_mbps),
        preserve_color_metadata=True,
        copy_audio=True,
        is_10bit_source=is_10bit,
        effective_crop_width=eff_w,
        effective_crop_height=eff_h,
        source_bitrate_mbps=round(src_mbps, 2) if src_mbps is not None else None,
        res_reason_key=res_reason_key,
        codec_reason_key=codec_reason_key,
        rc_reason_key=rc_reason_key,
        summary_en=summary_en,
    )


@dataclass(frozen=True)
class QuickExportPreset:
    """One-click export preset specification."""

    key: str
    label: str
    description: str
    codec: ExportCodec
    rate_control: RateControlMode
    target_bitrate_mbps: float = 50.0
    cq_tier: CQTier = CQTier.NEAR_LOSSLESS
    cq_value: int = 15
    target_aspect: str | None = None
    target_resolution: tuple[int, int] | None = None


QUICK_EXPORT_PRESETS: dict[str, QuickExportPreset] = {
    "social_2k": QuickExportPreset(
        key="social_2k",
        label="Social 2K Universal (X / IG / YouTube · H.264 1440p)",
        description="H.264 8-bit · 1440×2560 (9:16 2K QHD) · CQ 19 · Universal SNS",
        codec=ExportCodec.H264_8BIT,
        rate_control=RateControlMode.CONSTANT_QUALITY,
        cq_tier=CQTier.CUSTOM,
        cq_value=19,
        target_aspect="9:16",
        target_resolution=(1440, 2560),
    ),
    "youtube_4k60_master": QuickExportPreset(
        key="youtube_4k60_master",
        label="YouTube 4K60 Master",
        description="H.265 10-bit (main10) · CQ 16 · Source Color + Lossless Audio",
        codec=ExportCodec.HEVC_10BIT,
        rate_control=RateControlMode.CONSTANT_QUALITY,
        cq_tier=CQTier.CUSTOM,
        cq_value=16,
    ),
    "social_media": QuickExportPreset(
        key="social_media",
        label="Social Media (IG Reels / TikTok)",
        description="H.264 8-bit · 1080×1920 (9:16) · 25 Mbps VBR",
        codec=ExportCodec.H264_8BIT,
        rate_control=RateControlMode.CUSTOM_VBR,
        target_bitrate_mbps=25.0,
        target_aspect="9:16",
        target_resolution=(1080, 1920),
    ),
    "editing_mezzanine": QuickExportPreset(
        key="editing_mezzanine",
        label="Editing Mezzanine (DaVinci Resolve)",
        description="ProRes 422 LT (.mov) · 10-bit 4:2:2 Editing Intermediate",
        codec=ExportCodec.PRORES_422_LT,
        rate_control=RateControlMode.CONSTANT_QUALITY,
    ),
}


@dataclass
class ExportEstimate:
    """Realtime output bitrate and file size estimate for the Export panel."""

    video_mbps: float
    audio_kbps: float
    total_mbps: float
    estimated_bytes: float
    is_approximate: bool
    note: str

    def format_size(self) -> str:
        mb = self.estimated_bytes / (1024.0 * 1024.0)
        if mb >= 1024.0:
            return f"{mb / 1024.0:.2f} GB"
        return f"{mb:.1f} MB"


@dataclass
class ExportConfig:
    """FFmpeg export configuration (100% backward compatible with v1 ExportConfig)."""

    preset: ExportPreset = ExportPreset.HEVC_NEAR_LOSSLESS
    codec: ExportCodec | None = None
    rate_control: RateControlMode = RateControlMode.CONSTANT_QUALITY
    auto_match_strategy: AutoMatchStrategy = AutoMatchStrategy.SMART_CROP_SCALED
    target_bitrate_mbps: float = 50.0
    cq_value: int | None = None
    target_fps: float | None = None  # Defaults to source metadata fps
    hevc_cq: int = 15
    h264_cq: int = 15
    nvenc_preset: str = "p4"
    x265_preset: str = "medium"
    x264_preset: str = "medium"
    svtav1_preset: int = 6
    preserve_color_metadata: bool = True
    hdr_to_sdr: bool = False
    copy_audio: bool = True
    allow_audio_fallback: bool = True
    use_gpu_grade: bool = True
    use_gpu_pipeline: bool = True
    use_hw_decode: bool = True
    queue_size: int = 8
    verbose: bool = True
    ffmpeg_path: str | None = None

    def effective_codec(self) -> ExportCodec:
        if self.codec is not None:
            return self.codec
        return preset_to_codec(self.preset)

    def effective_cq(self) -> int:
        if self.cq_value is not None:
            return max(1, min(51, int(self.cq_value)))
        if self.effective_codec() == ExportCodec.H264_8BIT:
            return max(1, min(51, int(self.h264_cq)))
        return max(1, min(51, int(self.hevc_cq)))

    def container_extension(self) -> str:
        return codec_container_extension(self.effective_codec())


def estimate_export_size(
    config: ExportConfig,
    out_w: int,
    out_h: int,
    target_fps: float,
    duration_sec: float,
    src_meta: VideoMetadata | None = None,
) -> ExportEstimate:
    """Estimate output video bitrate (Mbps) and file size (MB/GB) for Export panel display."""
    codec = config.effective_codec()
    fps = max(1.0, float(target_fps or (src_meta.fps if src_meta else 30.0) or 30.0))
    dur = max(0.0, float(duration_sec))
    norm_1080p30 = (float(out_w) * float(out_h) * fps) / (1920.0 * 1080.0 * 29.97)
    is_approx = False

    if is_mezzanine_codec(codec):
        # Official Apple ProRes & Avid DNxHR reference rates @ 1080p29.97
        ref_mbps = {
            ExportCodec.PRORES_422_PROXY: 45.0,
            ExportCodec.PRORES_422_LT: 102.0,
            ExportCodec.PRORES_422_STANDARD: 147.0,
            ExportCodec.DNXHR_SQ: 145.0,
            ExportCodec.DNXHR_HQ: 220.0,
            ExportCodec.DNXHR_HQX: 220.0,
        }[codec]
        video_mbps = round(max(5.0, ref_mbps * norm_1080p30), 1)
        note = "Profile-determined mezzanine bitrate"
    elif config.rate_control == RateControlMode.CUSTOM_VBR:
        video_mbps = round(max(10.0, min(300.0, float(config.target_bitrate_mbps))), 1)
        note = f"Target VBR {video_mbps:.1f} Mbps (max {1.5 * video_mbps:.1f} Mbps)"
    elif config.rate_control == RateControlMode.AUTO_MATCH_SOURCE:
        video_mbps, note = compute_auto_match_bitrate_mbps(
            src_meta=src_meta,
            out_w=out_w,
            out_h=out_h,
            target_fps=fps,
            strategy=config.auto_match_strategy,
        )
    else:
        # Empirical Constant Quality estimate scaled by pixel rate, codec efficiency & CQ curve
        cq = config.effective_cq()
        codec_factor = {
            ExportCodec.H264_8BIT: 1.00,
            ExportCodec.HEVC_8BIT: 0.68,
            ExportCodec.HEVC_10BIT: 0.78,
            ExportCodec.AV1: 0.55,
        }.get(codec, 0.75)
        # Anchor: H.264 1080p29.97 CQ18 ~ 14 Mbps -> 1080p60 CQ18 ~ 28 Mbps, HEVC 10-bit 4K60 CQ16 ~ 109 Mbps
        cq_scale = 2.0 ** ((18.0 - float(cq)) / 6.0)
        video_mbps = round(max(2.0, 14.0 * norm_1080p30 * codec_factor * cq_scale), 1)
        is_approx = True
        note = f"Constant Quality CQ/CRF {cq} (content-dependent)"

    audio_kbps = 0.0
    if config.copy_audio and src_meta is not None and src_meta.has_audio:
        ext = config.container_extension()
        if is_audio_copy_compatible(src_meta.audio_codec, ext):
            audio_kbps = (
                src_meta.audio_bitrate_bps / 1000.0
                if (src_meta.audio_bitrate_bps and src_meta.audio_bitrate_bps > 0)
                else 192.0
            )
        else:
            audio_kbps = 320.0

    total_mbps = video_mbps + (audio_kbps / 1000.0)
    est_bytes = ((video_mbps * 1_000_000.0 + audio_kbps * 1000.0) / 8.0) * dur
    return ExportEstimate(
        video_mbps=video_mbps,
        audio_kbps=audio_kbps,
        total_mbps=total_mbps,
        estimated_bytes=est_bytes,
        is_approximate=is_approx,
        note=note,
    )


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
    audio_mode_used: str = ""
    codec_used: str = ""


@dataclass(frozen=True)
class QuantizedSegmentSpec:
    """Enabled segment quantized to exact CFR integer frame boundaries."""

    seg_id: str
    label: str
    start_sec: float
    end_sec: float
    frame_count: int
    duration_sec: float


@dataclass(frozen=True)
class QuantizedSeamSpec:
    """Transition seam between two adjacent enabled segments quantized to CFR frames."""

    transition_type: TransitionType
    transition_frames: int
    half_frames: int
    duration_sec: float


@dataclass
class BatchExportResult:
    """Summary of completed Batch Split multi-segment export run."""

    output_dir: str
    results: list[ExportResult]
    total_segments: int
    total_duration_sec: float
    total_elapsed_sec: float
    encoder_used: str
    audio_mode_used: str


def quantize_segment_plan(
    segment_plan: SegmentPlan,
    target_fps: float,
) -> tuple[list[QuantizedSegmentSpec], list[QuantizedSeamSpec], int]:
    """Quantize enabled segments and transition seams to exact CFR frame boundaries."""
    fps = max(1.0, float(target_fps))
    enabled = segment_plan.enabled_segments()
    if not enabled:
        return [], [], 0

    q_segs: list[QuantizedSegmentSpec] = []
    for seg in enabled:
        n_frames = max(1, int(round(seg.duration_sec * fps)))
        dur = n_frames / fps
        q_segs.append(
            QuantizedSegmentSpec(
                seg_id=seg.seg_id,
                label=seg.label,
                start_sec=float(seg.start_sec),
                end_sec=float(seg.start_sec) + dur,
                frame_count=n_frames,
                duration_sec=dur,
            )
        )

    q_seams: list[QuantizedSeamSpec] = []
    for a, b in zip(q_segs, q_segs[1:]):
        if segment_plan.transition_type == TransitionType.HARD_CUT:
            q_seams.append(QuantizedSeamSpec(TransitionType.HARD_CUT, 0, 0, 0.0))
            continue
        d_clamped = clamp_transition_duration(
            segment_plan.transition_duration_sec, a.duration_sec, b.duration_sec
        )
        max_m = int(math.floor(0.45 * min(a.frame_count, b.frame_count)))
        if segment_plan.transition_type == TransitionType.CROSS_DISSOLVE:
            m = min(max_m, int(round(d_clamped * fps)))
            if m < 1:
                q_seams.append(QuantizedSeamSpec(TransitionType.HARD_CUT, 0, 0, 0.0))
            else:
                q_seams.append(
                    QuantizedSeamSpec(TransitionType.CROSS_DISSOLVE, m, 0, m / fps)
                )
        else:
            h = min(max_m // 2, int(round(d_clamped * fps * 0.5)))
            if h < 1:
                q_seams.append(QuantizedSeamSpec(TransitionType.HARD_CUT, 0, 0, 0.0))
            else:
                m = 2 * h
                q_seams.append(
                    QuantizedSeamSpec(segment_plan.transition_type, m, h, m / fps)
                )

    total_frames = sum(s.frame_count for s in q_segs) - sum(
        sm.transition_frames
        for sm in q_seams
        if sm.transition_type == TransitionType.CROSS_DISSOLVE
    )
    return q_segs, q_seams, max(1, total_frames)


def build_segment_audio_filtergraph(
    segment_plan: SegmentPlan,
    target_fps: float,
    has_audio: bool,
    container_ext: str = ".mp4",
    copy_audio: bool = True,
    input_index: int = 1,
) -> tuple[str | None, list[str], str]:
    """Build exact CFR-quantized FFmpeg filter_complex audio graph and codec args."""
    if not (has_audio and copy_audio):
        return (None, [], "none")

    q_segs, q_seams, total_out_frames = quantize_segment_plan(segment_plan, target_fps)
    if not q_segs:
        return (None, [], "none")

    fps = max(1.0, float(target_fps))
    total_out_dur = total_out_frames / fps
    eff_in, eff_out = resolve_master_fade_durations(
        total_out_dur,
        segment_plan.intro_fade_enabled,
        segment_plan.intro_fade_sec,
        segment_plan.outro_fade_enabled,
        segment_plan.outro_fade_sec,
    )
    has_master_fade = (eff_in > 1e-4) or (eff_out > 1e-4)

    ext = container_ext.strip().lower()
    if ext == ".mov":
        audio_codec_args = ["-c:a", "pcm_s24le"]
        audio_mode = "pcm_s24le"
    else:
        audio_codec_args = ["-c:a", "aac", "-b:a", "320k"]
        audio_mode = "aac_320k"

    k = len(q_segs)
    filters: list[str] = []
    for i, seg in enumerate(q_segs):
        start = max(0.0, seg.start_sec)
        dur = max(1.0 / fps, seg.duration_sec)
        chain: list[str] = [
            f"atrim=start={start:.6f}:duration={dur:.6f}",
            "asetpts=PTS-STARTPTS",
        ]

        # Left boundary fade-in (skip outer 20ms micro-fade when master intro fade is active)
        if i == 0:
            if start > 0.005 and eff_in <= 1e-4:
                d_in = min(0.020, 0.25 * dur)
                chain.append(f"afade=t=in:st=0:d={d_in:.6f}")
        else:
            left_seam = q_seams[i - 1]
            if left_seam.transition_type == TransitionType.HARD_CUT:
                d_in = min(0.020, 0.25 * dur)
                chain.append(f"afade=t=in:st=0:d={d_in:.6f}")
            elif left_seam.transition_type == TransitionType.DIP_BLACK:
                d_in = min(left_seam.duration_sec * 0.5, 0.45 * dur)
                if d_in > 1e-4:
                    chain.append(f"afade=t=in:st=0:d={d_in:.6f}:curve=tri")
            elif left_seam.transition_type == TransitionType.DIP_WHITE:
                d_in = min(0.15, left_seam.duration_sec * 0.5, 0.25 * dur)
                if d_in > 1e-4:
                    chain.append(f"afade=t=in:st=0:d={d_in:.6f}:curve=tri")

        # Right boundary fade-out (skip outer 20ms micro-fade when master outro fade is active)
        if i == k - 1:
            if (
                eff_out <= 1e-4
                and segment_plan.duration_sec > 0.0
                and (segment_plan.duration_sec - seg.end_sec) > 0.005
            ):
                d_out = min(0.020, 0.25 * dur)
                st_out = max(0.0, dur - d_out)
                chain.append(f"afade=t=out:st={st_out:.6f}:d={d_out:.6f}")
        else:
            right_seam = q_seams[i]
            if right_seam.transition_type == TransitionType.HARD_CUT:
                d_out = min(0.020, 0.25 * dur)
                st_out = max(0.0, dur - d_out)
                chain.append(f"afade=t=out:st={st_out:.6f}:d={d_out:.6f}")
            elif right_seam.transition_type == TransitionType.DIP_BLACK:
                d_out = min(right_seam.duration_sec * 0.5, 0.45 * dur)
                if d_out > 1e-4:
                    st_out = max(0.0, dur - d_out)
                    chain.append(f"afade=t=out:st={st_out:.6f}:d={d_out:.6f}:curve=tri")
            elif right_seam.transition_type == TransitionType.DIP_WHITE:
                d_out = min(0.15, right_seam.duration_sec * 0.5, 0.25 * dur)
                if d_out > 1e-4:
                    st_out = max(0.0, dur - d_out)
                    chain.append(f"afade=t=out:st={st_out:.6f}:d={d_out:.6f}:curve=tri")

        bus_lbl = "[amaster]" if has_master_fade else "[aout]"
        out_pad = bus_lbl if k == 1 else f"[a{i}]"
        filters.append(f"[{input_index}:a]{','.join(chain)}{out_pad}")

    if k > 1:
        bus_lbl = "[amaster]" if has_master_fade else "[aout]"
        has_cross = any(
            sm.transition_type == TransitionType.CROSS_DISSOLVE for sm in q_seams
        )
        if not has_cross:
            pads = "".join(f"[a{i}]" for i in range(k))
            filters.append(f"{pads}concat=n={k}:v=0:a=1{bus_lbl}")
        else:
            cur = "[a0]"
            for j in range(k - 1):
                nxt = f"[a{j + 1}]"
                out_lbl = bus_lbl if j == k - 2 else f"[amix{j + 1}]"
                seam = q_seams[j]
                if seam.transition_type == TransitionType.CROSS_DISSOLVE:
                    filters.append(
                        f"{cur}{nxt}acrossfade=d={seam.duration_sec:.6f}:c1=tri:c2=tri{out_lbl}"
                    )
                else:
                    filters.append(f"{cur}{nxt}concat=n=2:v=0:a=1{out_lbl}")
                cur = out_lbl

    if has_master_fade:
        master_chain: list[str] = []
        if eff_in > 1e-4:
            master_chain.append(f"afade=t=in:st=0:d={eff_in:.6f}:curve=tri")
        if eff_out > 1e-4:
            st_m_out = max(0.0, total_out_dur - eff_out)
            master_chain.append(f"afade=t=out:st={st_m_out:.6f}:d={eff_out:.6f}:curve=tri")
        filters.append(f"[amaster]{','.join(master_chain)}[aout]")

    return (";".join(filters), audio_codec_args, audio_mode)


def _effective_hdr_to_sdr(meta: VideoMetadata, config: ExportConfig) -> bool:
    """Return True when source is HDR (PQ/HLG) and HDR -> SDR tone-mapping is enabled."""
    return bool(config.hdr_to_sdr and meta.is_hdr_source())


def _effective_output_color(meta: VideoMetadata, config: ExportConfig) -> ColorMetadata:
    """Return canonical BT.709 SDR tags when HDR -> SDR is active, else source color metadata."""
    if _effective_hdr_to_sdr(meta, config):
        return ColorMetadata.sdr_bt709(color_range="tv")
    return meta.color


def _should_prefer_cpu_decode(meta: VideoMetadata, use_hw_decode: bool) -> bool:
    """Prefer multi-threaded CPU yuv420p decode for 8-bit H.264/HEVC to avoid NVDEC->CPU->GPU PCIe bounce."""
    if not use_hw_decode:
        return True
    if meta.is_10bit_source():
        return False
    codec = (meta.video_codec or "").lower()
    pix = (meta.pix_fmt or "").lower()
    is_8bit_420 = (not pix) or (pix in ("yuv420p", "yuvj420p", "nv12"))
    if (os.cpu_count() or 1) >= 4 and is_8bit_420 and codec in ("h264", "hevc", "h265"):
        return True
    return False


def _should_use_nv12_pipe(
    gpu_renderer: GPUFrameRenderer | None,
    encoder_name: str,
    target_pix_fmt: str,
    out_w: int,
    out_h: int,
    effective_gpu_grade: bool,
    grade_is_identity: bool,
) -> bool:
    """Return True when 8-bit NVENC export can accept GPU-rendered NV12 directly without swscale."""
    if gpu_renderer is None:
        return False
    if not (effective_gpu_grade or grade_is_identity):
        return False
    if (out_w % 2 != 0) or (out_h % 2 != 0):
        return False
    return encoder_name in ("h264_nvenc", "hevc_nvenc") and target_pix_fmt == "yuv420p"


def _bgr24_to_nv12_cpu(bgr: np.ndarray) -> np.ndarray:
    """Fallback CPU BGR24 -> NV12 converter used only if GPU falls back mid-export."""
    h, w = bgr.shape[:2]
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    y = i420[:h, :w]
    u_rows = h // 4
    u = i420[h : h + u_rows, :w].reshape(h // 2, w // 2)
    v = i420[h + u_rows :, :w].reshape(h // 2, w // 2)
    uv = np.empty((h // 2, w), dtype=np.uint8)
    uv[:, 0::2] = u
    uv[:, 1::2] = v
    return np.ascontiguousarray(np.vstack([y, uv]))


def _yuv_matrix_coeffs(color_meta: ColorMetadata | None) -> tuple[float, float, float, float, float]:
    """Return (kr, kb, y_offset, y_scale, c_scale) matching source YUV metadata."""
    cs = (color_meta.colorspace if color_meta else None) or "bt709"
    if cs == "rgb":
        cs = "bt709"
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
    """CUDA-accelerated ROI transform (FP32 bicubic), FP16 33^3 LUT grading, watermark & NV12 renderer."""

    def __init__(
        self,
        transform_params: TransformParams,
        grade_params: ColorGradeParams,
        watermark_cfg: WatermarkConfig | None = None,
        color_meta: ColorMetadata | None = None,
        apply_grade_on_gpu: bool = True,
        use_fp16_lut: bool = True,
        profile_gpu_events: bool = False,
        out_color_meta: ColorMetadata | None = None,
        hdr_to_sdr: bool = False,
    ) -> None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for GPUFrameRenderer.")

        self.device = torch.device("cuda")
        self.transform_params = transform_params
        self.grade_params = grade_params
        self.watermark_cfg = watermark_cfg
        self.apply_grade_on_gpu = bool(apply_grade_on_gpu)
        self._in_color_meta = color_meta
        self.hdr_to_sdr = bool(hdr_to_sdr and color_meta is not None and color_meta.is_hdr())
        self._out_color_meta = (
            out_color_meta
            if out_color_meta is not None
            else (ColorMetadata.sdr_bt709("tv") if self.hdr_to_sdr else color_meta)
        )
        self._in_is_full_range = bool(
            (self._in_color_meta.color_range if self._in_color_meta else None) == "pc"
        )
        if use_fp16_lut:
            fp16_ok, fp16_reason = safe_fp16_available()
            self.use_fp16_lut = bool(fp16_ok)
            if not fp16_ok:
                logging.getLogger("autofancam.exporter").info(
                    "[GPUFrameRenderer] Auto-disabled FP16 LUT path (%s); using FP32.",
                    fp16_reason,
                )
        else:
            self.use_fp16_lut = False
        self.profile_gpu_events = bool(profile_gpu_events)
        self.out_w = max(2, int(transform_params.output_width))
        self.out_h = max(2, int(transform_params.output_height))

        # Input YUV -> BGR matrix uses source color metadata (e.g. BT.2020 for HDR)
        self._kr, self._kb, self._y_off, self._y_scale, self._c_scale = _yuv_matrix_coeffs(
            self._in_color_meta
        )
        self._kg = 1.0 - self._kr - self._kb
        self._cr_to_r = 2.0 * (1.0 - self._kr)
        self._cb_to_b = 2.0 * (1.0 - self._kb)
        self._cr_to_g = 2.0 * self._kr * (1.0 - self._kr) / self._kg
        self._cb_to_g = 2.0 * self._kb * (1.0 - self._kb) / self._kg

        # Fused YUV [0..255] -> BGR [0..1] linear matrix (3x3) + bias (3,) for single GEMM
        ys = self._y_scale / 255.0
        cs = self._c_scale / 255.0
        m_yuv2bgr = [
            [ys, ys, ys],
            [self._cb_to_b * cs, -self._cb_to_g * cs, 0.0],
            [0.0, -self._cr_to_g * cs, self._cr_to_r * cs],
        ]
        b_yuv2bgr = [
            (-self._y_off * self._y_scale - 128.0 * self._cb_to_b * self._c_scale) / 255.0,
            (-self._y_off * self._y_scale + 128.0 * (self._cb_to_g + self._cr_to_g) * self._c_scale) / 255.0,
            (-self._y_off * self._y_scale - 128.0 * self._cr_to_r * self._c_scale) / 255.0,
        ]
        self._m_yuv2bgr = torch.tensor(m_yuv2bgr, device=self.device, dtype=torch.float32)
        self._b_yuv2bgr = torch.tensor(b_yuv2bgr, device=self.device, dtype=torch.float32)

        # Output BGR [0..1] -> NV12 matrices use target output color metadata (BT.709 when HDR->SDR)
        out_kr, out_kb, out_y_off, out_y_scale, out_c_scale = _yuv_matrix_coeffs(
            self._out_color_meta
        )
        out_kg = 1.0 - out_kr - out_kb
        y_range = 255.0 / out_y_scale
        c_range = 255.0 / out_c_scale
        self._y_clamp = (16.0, 235.0) if out_y_off > 0.0 else (0.0, 255.0)
        self._c_clamp = (16.0, 240.0) if out_y_off > 0.0 else (0.0, 255.0)
        cb_den = 2.0 * (1.0 - out_kb)
        cr_den = 2.0 * (1.0 - out_kr)
        m_bgr2y = [out_kb * y_range, out_kg * y_range, out_kr * y_range]
        m_bgr2uv = [
            [((1.0 - out_kb) / cb_den) * c_range, (-out_kb / cr_den) * c_range],
            [(-out_kg / cb_den) * c_range, (-out_kg / cr_den) * c_range],
            [(-out_kr / cb_den) * c_range, ((1.0 - out_kr) / cr_den) * c_range],
        ]
        self._m_bgr2y_f32 = torch.tensor(m_bgr2y, device=self.device, dtype=torch.float32).view(3, 1)
        self._b_bgr2y_f32 = torch.tensor([out_y_off], device=self.device, dtype=torch.float32)
        self._m_bgr2uv_f32 = torch.tensor(m_bgr2uv, device=self.device, dtype=torch.float32)
        self._b_bgr2uv_f32 = torch.tensor([128.0, 128.0], device=self.device, dtype=torch.float32)
        self._m_bgr2y_f16 = self._m_bgr2y_f32.half()
        self._b_bgr2y_f16 = self._b_bgr2y_f32.half()
        self._m_bgr2uv_f16 = self._m_bgr2uv_f32.half()
        self._b_bgr2uv_f16 = self._b_bgr2uv_f32.half()

        # Pre-compute NCHW 1x1 conv2d FP16 weights for zero-permute YUV->BGR & BGR->NV12 fast path
        self._w_yuv2bgr16 = self._m_yuv2bgr.t().contiguous().view(3, 3, 1, 1).half()
        self._b_yuv2bgr16 = self._b_yuv2bgr.half()
        # Direct YUV[0..255] -> RGB[-1..1] coefficients (folds flip + 2*x-1 to skip intermediate copies)
        self._yr_c = float(2.0 * ys)
        self._ur_c = 0.0
        self._vr_c = float(2.0 * self._cr_to_r * cs)
        self._br_c = float(2.0 * b_yuv2bgr[2] - 1.0)
        self._yg_c = float(2.0 * ys)
        self._ug_c = float(-2.0 * self._cb_to_g * cs)
        self._vg_c = float(-2.0 * self._cr_to_g * cs)
        self._bg_c = float(2.0 * b_yuv2bgr[1] - 1.0)
        self._yb_c = float(2.0 * ys)
        self._ub_c = float(2.0 * self._cb_to_b * cs)
        self._vb_c = 0.0
        self._bb_c = float(2.0 * b_yuv2bgr[0] - 1.0)

        self._w_bgr2y_c16 = self._m_bgr2y_f16.view(1, 3, 1, 1).contiguous()
        self._w_bgr2uv_c16 = self._m_bgr2uv_f16.t().contiguous().view(2, 3, 1, 1)
        self._w_bgr2y_c32 = self._m_bgr2y_f32.view(1, 3, 1, 1).contiguous()
        self._w_bgr2uv_c32 = self._m_bgr2uv_f32.t().contiguous().view(2, 3, 1, 1)

        # Pre-allocate 1D normalized output coordinates & reusable FP32 grid buffers (in-place add = 0.25ms)
        self._base_x = torch.linspace(-1.0, 1.0, self.out_w, device=self.device, dtype=torch.float32).view(1, self.out_w)
        self._base_y = torch.linspace(-1.0, 1.0, self.out_h, device=self.device, dtype=torch.float32).view(self.out_h, 1)
        self._grid_y_buf = torch.empty((1, self.out_h, self.out_w, 2), device=self.device, dtype=torch.float32)
        self._grid_uv_buf = torch.empty((1, self.out_h, self.out_w, 2), device=self.device, dtype=torch.float32)
        self._grid_cache_key: tuple[bytes, int, int, bool] | None = None
        self._grid_cache_y: torch.Tensor | None = None
        self._grid_cache_uv: torch.Tensor | None = None

        # Pre-bake and upload unified 33^3 3D LUT once on GPU (FP16 fast path preserves max<=1 parity)
        self._lut_tensor: torch.Tensor | None = None
        if self.apply_grade_on_gpu and not self.grade_params.is_identity():
            baked = bake_lut3d(self.grade_params, size=LUT_BAKE_SIZE)
            lut_dtype = torch.float16 if self.use_fp16_lut else torch.float32
            self._lut_tensor = lut3d_to_torch_tensor(baked, self.device, dtype=lut_dtype)

        # Pre-upload watermark ROI once on GPU (both FP32 and FP16 views for zero-cast blending)
        self._wm_fg: torch.Tensor | None = None
        self._wm_alpha: torch.Tensor | None = None
        self._wm_1m_alpha: torch.Tensor | None = None
        self._wm_fg16: torch.Tensor | None = None
        self._wm_alpha16: torch.Tensor | None = None
        self._wm_1m_alpha16: torch.Tensor | None = None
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
                self._wm_1m_alpha = 1.0 - self._wm_alpha
                self._wm_fg16 = self._wm_fg.half()
                self._wm_alpha16 = self._wm_alpha.half()
                self._wm_1m_alpha16 = self._wm_1m_alpha.half()
                self._wm_fg16_chw = self._wm_fg16.permute(2, 0, 1).unsqueeze(0).contiguous()
                self._wm_alpha16_chw = self._wm_alpha16.permute(2, 0, 1).unsqueeze(0).contiguous()
                self._wm_1m_alpha16_chw = self._wm_1m_alpha16.permute(2, 0, 1).unsqueeze(0).contiguous()

        # 3-slot CUDA-Event synchronized pinned upload rings (prevents CPU overwrite of in-flight H2D DMA)
        self._pin_ring_size: int = 3
        self._pin_rings: dict[str, list] = {}

        # Dedicated D2H copy stream for asynchronous GPU->pinned-RAM overlap
        self._d2h_stream = torch.cuda.Stream(device=self.device)

        self._ev0 = torch.cuda.Event(enable_timing=True) if self.profile_gpu_events else None
        self._ev1 = torch.cuda.Event(enable_timing=True) if self.profile_gpu_events else None
        self._ev2 = torch.cuda.Event(enable_timing=True) if self.profile_gpu_events else None
        self._ev3 = torch.cuda.Event(enable_timing=True) if self.profile_gpu_events else None

    def _pinned_upload(self, arr: np.ndarray):
        """Copy full uint8 frame into an event-synchronized pinned ring slot & upload asynchronously."""
        return self._pinned_upload_flat("_pin_in", arr)

    def _pinned_upload_flat(self, attr: str, arr: np.ndarray):
        """Copy contiguous or strided 2D/3D uint8/uint16 slice into event-synced pinned ring & upload."""
        import torch

        is_u16 = arr.dtype == np.uint16
        if not is_u16 and arr.dtype != np.uint8:
            arr = np.asarray(arr, dtype=np.uint8)
        if is_u16 and not hasattr(torch, "uint16"):
            return torch.from_numpy(arr.astype(np.int32, copy=False)).to(
                self.device, non_blocking=False
            )

        ring = self._pin_rings.get(attr)
        if ring is None:
            # [next_slot_idx, [[buf_or_None, h2d_done_event_or_None], ...]]
            ring = [0, [[None, None] for _ in range(self._pin_ring_size)]]
            self._pin_rings[attr] = ring

        slot_idx: int = ring[0]
        ring[0] = (slot_idx + 1) % self._pin_ring_size
        slot = ring[1][slot_idx]

        # Wait for this slot's previous H2D DMA to finish before overwriting or reallocating its buffer
        h2d_ev = slot[1]
        if h2d_ev is not None:
            h2d_ev.synchronize()

        nbytes = int(arr.nbytes)
        buf = slot[0]
        if buf is None or int(buf.numel()) < nbytes:
            buf = torch.empty((max(nbytes, 2),), dtype=torch.uint8, pin_memory=True)
            slot[0] = buf

        if is_u16:
            view = buf[:nbytes].view(torch.uint16).view(arr.shape)
        else:
            view = buf[:nbytes].view(arr.shape)
        np.copyto(view.numpy(), arr, casting="no")
        t_gpu = view.to(self.device, non_blocking=True)

        if h2d_ev is None:
            h2d_ev = torch.cuda.Event(enable_timing=False)
            slot[1] = h2d_ev
        h2d_ev.record(torch.cuda.current_stream(self.device))
        return t_gpu

    def _compute_roi_aabb(
        self,
        matrix: np.ndarray,
        src_w: int,
        src_h: int,
        align_even: bool = True,
    ) -> tuple[int, int, int, int] | None:
        """Inverse-map output corners to source AABB; returns (rx0, ry0, rx1, ry1) if beneficial."""
        try:
            mat_3x3 = np.array(
                [
                    [float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[0, 2])],
                    [float(matrix[1, 0]), float(matrix[1, 1]), float(matrix[1, 2])],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            inv_mat = np.linalg.inv(mat_3x3)[:2]
        except np.linalg.LinAlgError:
            return None

        corners = np.array(
            [
                [0.0, 0.0, 1.0],
                [float(self.out_w - 1), 0.0, 1.0],
                [0.0, float(self.out_h - 1), 1.0],
                [float(self.out_w - 1), float(self.out_h - 1), 1.0],
            ],
            dtype=np.float64,
        )
        src_pts = corners @ inv_mat.T
        pad = 8
        rx0 = max(0, int(math.floor(float(src_pts[:, 0].min()))) - pad)
        ry0 = max(0, int(math.floor(float(src_pts[:, 1].min()))) - pad)
        rx1 = min(src_w, int(math.ceil(float(src_pts[:, 0].max()))) + pad)
        ry1 = min(src_h, int(math.ceil(float(src_pts[:, 1].max()))) + pad)
        if align_even:
            rx0 = rx0 & ~1
            ry0 = ry0 & ~1
            rx1 = min(src_w & ~1, (rx1 + 1) & ~1)
            ry1 = min(src_h & ~1, (ry1 + 1) & ~1)
        rw = rx1 - rx0
        rh = ry1 - ry0
        if rw < 16 or rh < 16:
            return None
        if (rw * rh) >= int(0.85 * src_w * src_h):
            return None
        return (rx0, ry0, rx1, ry1)

    def _get_affine_grids(
        self, theta_np: np.ndarray, disp_w: int, disp_h: int, need_uv: bool
    ):
        """Build exact FP32 Y & UV sampling grids in-place (~0.25ms), cached on Stationary Lock."""
        import torch

        key = (theta_np.tobytes(), int(disp_w), int(disp_h), bool(need_uv))
        if self._grid_cache_key == key and self._grid_cache_y is not None:
            return self._grid_cache_y, self._grid_cache_uv

        a00 = float(theta_np[0, 0])
        a01 = float(theta_np[0, 1])
        a02 = float(theta_np[0, 2])
        a10 = float(theta_np[1, 0])
        a11 = float(theta_np[1, 1])
        a12 = float(theta_np[1, 2])

        # Exact FP32 affine grid matching F.affine_grid(..., align_corners=True) via 1D broadcast add
        torch.add(
            self._base_x * a00,
            self._base_y * a01 + a02,
            out=self._grid_y_buf[0, :, :, 0],
        )
        torch.add(
            self._base_x * a10,
            self._base_y * a11 + a12,
            out=self._grid_y_buf[0, :, :, 1],
        )
        grid_y = self._grid_y_buf

        grid_uv = None
        if need_uv:
            sx = (disp_w - 1.0) / float(disp_w)
            sy = (disp_h - 1.0) / float(disp_h)
            torch.add(
                self._base_x * (a00 * sx),
                self._base_y * (a01 * sx) + (a02 * sx),
                out=self._grid_uv_buf[0, :, :, 0],
            )
            torch.add(
                self._base_x * (a10 * sy),
                self._base_y * (a11 * sy) + (a12 * sy),
                out=self._grid_uv_buf[0, :, :, 1],
            )
            grid_uv = self._grid_uv_buf

        self._grid_cache_key = key
        self._grid_cache_y = grid_y
        self._grid_cache_uv = grid_uv
        return grid_y, grid_uv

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

    def _warp_yuv_to_bgr01(
        self,
        yuv_arr: np.ndarray,
        fmt: str,
        coded_w: int,
        coded_h: int,
        rotation: int,
        center_xy: tuple[float, float],
        zoom_override: float | None = None,
    ):
        import torch
        import torch.nn.functional as F

        eff_tp = self._effective_transform(zoom_override)

        roi_box = None
        matrix = None
        if rotation == 0:
            matrix, _ = compute_clamped_affine(coded_w, coded_h, center_xy, eff_tp)
            roi_box = self._compute_roi_aabb(matrix, coded_w, coded_h, align_even=True)

        if roi_box is not None and matrix is not None:
            rx0, ry0, rx1, ry1 = roi_box
            disp_w = rx1 - rx0
            disp_h = ry1 - ry0
            y_roi = yuv_arr[ry0:ry1, rx0:rx1]
            y_p = self._pinned_upload_flat("_pin_y_flat", y_roi).unsqueeze(0).unsqueeze(0).float()

            if fmt == "nv12":
                uv_full = yuv_arr[coded_h : coded_h + coded_h // 2, :coded_w].reshape(
                    coded_h // 2, coded_w // 2, 2
                )
                uv_roi = uv_full[ry0 // 2 : ry1 // 2, rx0 // 2 : rx1 // 2, :]
                uv_p = (
                    self._pinned_upload_flat("_pin_uv_flat", uv_roi)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .float()
                )
            else:
                u_rows = coded_h // 4
                u_full = yuv_arr[coded_h : coded_h + u_rows, :coded_w].reshape(
                    coded_h // 2, coded_w // 2
                )
                v_full = yuv_arr[coded_h + u_rows :, :coded_w].reshape(
                    coded_h // 2, coded_w // 2
                )
                u_g = self._pinned_upload_flat(
                    "_pin_u_flat", u_full[ry0 // 2 : ry1 // 2, rx0 // 2 : rx1 // 2]
                )
                v_g = self._pinned_upload_flat(
                    "_pin_v_flat", v_full[ry0 // 2 : ry1 // 2, rx0 // 2 : rx1 // 2]
                )
                uv_p = torch.stack((u_g, v_g), dim=0).unsqueeze(0).float()

            if self._ev0 is not None:
                self._ev0.record()

            mat_use = matrix.copy()
            mat_use[0, 2] = matrix[0, 2] + matrix[0, 0] * rx0 + matrix[0, 1] * ry0
            mat_use[1, 2] = matrix[1, 2] + matrix[1, 0] * rx0 + matrix[1, 1] * ry0
        else:
            t_u8 = self._pinned_upload(yuv_arr)
            if self._ev0 is not None:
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
            mat_use = matrix if matrix is not None else compute_clamped_affine(disp_w, disp_h, center_xy, eff_tp)[0]

        if fmt == "yuv420p10le":
            # Exact 10-bit [0..1023] -> 8-bit-equivalent [0..255] float scaling:
            # limited tv: 64/4=16, 876/4=219, 512/4=128, 896/4=224 (exact); full pc: 255/1023.
            scale_10 = (255.0 / 1023.0) if self._in_is_full_range else 0.25
            y_p.mul_(scale_10)
            uv_p.mul_(scale_10)

        theta_np = affine_to_torch_theta(mat_use, disp_w, disp_h, self.out_w, self.out_h)
        gy, gy_uv = self._get_affine_grids(theta_np, disp_w, disp_h, need_uv=True)

        wy = F.grid_sample(
            y_p, gy, mode="bicubic", padding_mode="reflection", align_corners=True
        )[0, 0]
        wuv = F.grid_sample(
            uv_p, gy_uv, mode="bilinear", padding_mode="reflection", align_corners=False
        )[0]

        # Single fused GEMM YUV -> BGR [0, 1] (replaces 14 unfused elementwise kernels)
        yuv_flat = torch.stack((wy, wuv[0], wuv[1]), dim=2).view(-1, 3)
        bgr_flat = torch.addmm(self._b_yuv2bgr, yuv_flat, self._m_yuv2bgr)
        return bgr_flat.view(self.out_h, self.out_w, 3).clamp_(0.0, 1.0)

    def _warp_bgr_to_bgr01(
        self,
        frame_bgr: np.ndarray,
        center_xy: tuple[float, float],
        zoom_override: float | None = None,
    ):
        import torch
        import torch.nn.functional as F

        eff_tp = self._effective_transform(zoom_override)
        src_h, src_w = frame_bgr.shape[:2]
        matrix, _ = compute_clamped_affine(src_w, src_h, center_xy, eff_tp)
        roi_box = self._compute_roi_aabb(matrix, src_w, src_h, align_even=False)

        if roi_box is not None:
            rx0, ry0, rx1, ry1 = roi_box
            disp_w = rx1 - rx0
            disp_h = ry1 - ry0
            t_u8 = self._pinned_upload_flat("_pin_y_flat", frame_bgr[ry0:ry1, rx0:rx1, :])
            mat_use = matrix.copy()
            mat_use[0, 2] = matrix[0, 2] + matrix[0, 0] * rx0 + matrix[0, 1] * ry0
            mat_use[1, 2] = matrix[1, 2] + matrix[1, 0] * rx0 + matrix[1, 1] * ry0
        else:
            disp_w, disp_h = src_w, src_h
            t_u8 = self._pinned_upload(frame_bgr)
            mat_use = matrix

        if self._ev0 is not None:
            self._ev0.record()

        inv_scale = (1.0 / 65535.0) if frame_bgr.dtype == np.uint16 else (1.0 / 255.0)
        src_nchw = t_u8.permute(2, 0, 1).unsqueeze(0).float().mul_(inv_scale)
        theta_np = affine_to_torch_theta(mat_use, disp_w, disp_h, self.out_w, self.out_h)
        grid, _ = self._get_affine_grids(theta_np, disp_w, disp_h, need_uv=False)
        warped = F.grid_sample(
            src_nchw, grid, mode="bicubic", padding_mode="reflection", align_corners=True
        )[0]
        return warped.permute(1, 2, 0).contiguous().clamp_(0.0, 1.0)

    def _bgr_nchw_to_nv12_gpu(self, bgr_nchw):
        """Zero-permute NCHW (1, 3, H, W) BGR [0,1] -> uint8 NV12 via 1x1 conv2d (~0.89ms)."""
        import torch
        import torch.nn.functional as F

        is_f16 = bgr_nchw.dtype == torch.float16
        w_y = self._w_bgr2y_c16 if is_f16 else self._w_bgr2y_c32
        b_y = self._b_bgr2y_f16 if is_f16 else self._b_bgr2y_f32
        w_uv = self._w_bgr2uv_c16 if is_f16 else self._w_bgr2uv_c32
        b_uv = self._b_bgr2uv_f16 if is_f16 else self._b_bgr2uv_f32
        y_min, y_max = self._y_clamp
        c_min, c_max = self._c_clamp

        y_out = (
            F.conv2d(bgr_nchw, w_y, b_y)[0, 0]
            .round_()
            .clamp_(y_min, y_max)
            .to(torch.uint8)
        )
        bgr_half = F.avg_pool2d(bgr_nchw, kernel_size=2, stride=2)
        uv_out = (
            F.conv2d(bgr_half, w_uv, b_uv)[0]
            .round_()
            .clamp_(c_min, c_max)
            .to(torch.uint8)
            .permute(1, 2, 0)
            .reshape(self.out_h // 2, self.out_w)
        )
        return torch.cat((y_out, uv_out), dim=0)

    def _bgr01_to_nv12_gpu(self, t_bgr_01):
        """Convert (out_h, out_w, 3) BGR [0,1] (FP16 or FP32) to uint8 NV12 on GPU."""
        return self._bgr_nchw_to_nv12_gpu(t_bgr_01.permute(2, 0, 1).unsqueeze(0))

    def _render_yuv_nv12_nchw_fast(
        self,
        yuv_arr: np.ndarray,
        fmt: str,
        coded_w: int,
        coded_h: int,
        rotation: int,
        center_xy: tuple[float, float],
        out_pin,
        zoom_override: float | None,
        async_d2h: bool,
        master_fade_gain: float = 1.0,
    ):
        """Zero-permute NCHW fast path for 8-bit NVENC export (ROI -> FP32 warp -> FP16 LUT -> WM -> NV12)."""
        import torch
        import torch.nn.functional as F

        with torch.inference_mode():
            eff_tp = self._effective_transform(zoom_override)

            roi_box = None
            matrix = None
            if rotation == 0:
                matrix, _ = compute_clamped_affine(coded_w, coded_h, center_xy, eff_tp)
                roi_box = self._compute_roi_aabb(matrix, coded_w, coded_h, align_even=True)

            if roi_box is not None and matrix is not None:
                rx0, ry0, rx1, ry1 = roi_box
                disp_w = rx1 - rx0
                disp_h = ry1 - ry0
                y_roi = yuv_arr[ry0:ry1, rx0:rx1]
                y_p = self._pinned_upload_flat("_pin_y_flat", y_roi).unsqueeze(0).unsqueeze(0).float()

                if fmt == "nv12":
                    uv_full = yuv_arr[coded_h : coded_h + coded_h // 2, :coded_w].reshape(
                        coded_h // 2, coded_w // 2, 2
                    )
                    uv_roi = uv_full[ry0 // 2 : ry1 // 2, rx0 // 2 : rx1 // 2, :]
                    uv_p = (
                        self._pinned_upload_flat("_pin_uv_flat", uv_roi)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .float()
                    )
                else:
                    u_rows = coded_h // 4
                    u_full = yuv_arr[coded_h : coded_h + u_rows, :coded_w].reshape(
                        coded_h // 2, coded_w // 2
                    )
                    v_full = yuv_arr[coded_h + u_rows :, :coded_w].reshape(
                        coded_h // 2, coded_w // 2
                    )
                    u_g = self._pinned_upload_flat(
                        "_pin_u_flat", u_full[ry0 // 2 : ry1 // 2, rx0 // 2 : rx1 // 2]
                    )
                    v_g = self._pinned_upload_flat(
                        "_pin_v_flat", v_full[ry0 // 2 : ry1 // 2, rx0 // 2 : rx1 // 2]
                    )
                    uv_p = torch.stack((u_g, v_g), dim=0).unsqueeze(0).float()

                mat_use = matrix.copy()
                mat_use[0, 2] = matrix[0, 2] + matrix[0, 0] * rx0 + matrix[0, 1] * ry0
                mat_use[1, 2] = matrix[1, 2] + matrix[1, 0] * rx0 + matrix[1, 1] * ry0
            else:
                t_u8 = self._pinned_upload(yuv_arr)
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
                mat_use = (
                    matrix
                    if matrix is not None
                    else compute_clamped_affine(disp_w, disp_h, center_xy, eff_tp)[0]
                )

            theta_np = affine_to_torch_theta(mat_use, disp_w, disp_h, self.out_w, self.out_h)
            gy, gy_uv = self._get_affine_grids(theta_np, disp_w, disp_h, need_uv=True)

            wy = F.grid_sample(
                y_p, gy, mode="bicubic", padding_mode="reflection", align_corners=True
            )
            wuv = F.grid_sample(
                uv_p, gy_uv, mode="bilinear", padding_mode="reflection", align_corners=False
            )

            if self._lut_tensor is not None:
                # Direct FP16 YUV -> RGB[-1,1] grid -> 33^3 LUT -> NCHW (zero full-frame permutes!)
                y_h = wy[0, 0].half()
                u_h = wuv[0, 0].half()
                v_h = wuv[0, 1].half()
                r_g = (y_h * self._yr_c + v_h * self._vr_c + self._br_c).clamp_(-1.0, 1.0)
                g_g = (y_h * self._yg_c + u_h * self._ug_c + v_h * self._vg_c + self._bg_c).clamp_(-1.0, 1.0)
                b_g = (y_h * self._yb_c + u_h * self._ub_c + self._bb_c).clamp_(-1.0, 1.0)
                lut_grid = torch.stack((r_g, g_g, b_g), dim=-1).view(1, 1, self.out_h, self.out_w, 3)
                lut_t = (
                    self._lut_tensor
                    if self._lut_tensor.dtype == torch.float16
                    else self._lut_tensor.half()
                )
                bgr_nchw = F.grid_sample(
                    lut_t,
                    lut_grid,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=True,
                )[:, :, 0, :, :].clamp_(0.0, 1.0)
            else:
                yuv_nchw = torch.cat((wy, wuv), dim=1).half()
                bgr_nchw = F.conv2d(yuv_nchw, self._w_yuv2bgr16, self._b_yuv2bgr16).clamp_(0.0, 1.0)

            if self._wm_rect is not None and self._wm_fg16 is not None:
                x0, y0, x1, y1 = self._wm_rect
                roi = bgr_nchw[:, :, y0:y1, x0:x1]
                bgr_nchw[:, :, y0:y1, x0:x1] = (
                    self._wm_fg16_chw * self._wm_alpha16_chw + roi * self._wm_1m_alpha16_chw
                )

            # Stage 5: Post-watermark master fade (fades video + watermark together to pure black)
            if master_fade_gain < 0.9999:
                bgr_nchw.mul_(max(0.0, float(master_fade_gain)))

            out_u8 = self._bgr_nchw_to_nv12_gpu(bgr_nchw)

            if async_d2h and out_pin is not None:
                ready_ev = torch.cuda.Event(enable_timing=False)
                done_ev = torch.cuda.Event(enable_timing=False)
                compute_stream = torch.cuda.current_stream(self.device)
                ready_ev.record(compute_stream)
                out_u8.record_stream(self._d2h_stream)
                with torch.cuda.stream(self._d2h_stream):
                    self._d2h_stream.wait_event(ready_ev)
                    out_pin.copy_(out_u8, non_blocking=True)
                    done_ev.record(self._d2h_stream)
                return out_pin.numpy(), done_ev, (0.0, 0.0, 0.0)

            if out_pin is not None:
                out_pin.copy_(out_u8, non_blocking=False)
                return out_pin.numpy(), (0.0, 0.0, 0.0)
            return out_u8.cpu().numpy(), (0.0, 0.0, 0.0)

    def render_graded_only(
        self,
        frame_arr: np.ndarray,
        fmt: str,
        coded_w: int,
        coded_h: int,
        rotation: int,
        center_xy: tuple[float, float],
        zoom_override: float | None = None,
        as_tensor: bool = False,
    ):
        """Stage 1 + Stage 2: Warp (FP32 ROI Affine + Auto Zoom) and apply 33^3 LUT without watermark."""
        import torch

        with torch.inference_mode():
            if fmt in ("nv12", "yuv420p", "yuv420p10le"):
                t_bgr_01 = self._warp_yuv_to_bgr01(
                    frame_arr,
                    fmt,
                    coded_w,
                    coded_h,
                    rotation,
                    center_xy,
                    zoom_override=zoom_override,
                )
            else:
                t_bgr_01 = self._warp_bgr_to_bgr01(
                    frame_arr,
                    center_xy,
                    zoom_override=zoom_override,
                )
            if self.hdr_to_sdr:
                t_bgr_01 = tonemap_bgr01_tensor(t_bgr_01, self._in_color_meta)
            if self._ev1 is not None:
                self._ev1.record()
            if self._lut_tensor is not None:
                t_bgr_01 = apply_lut3d_tensor(t_bgr_01, self._lut_tensor)
            if self._ev2 is not None:
                self._ev2.record()
            if as_tensor:
                return t_bgr_01
            out_u8 = torch.round(t_bgr_01.float().mul(255.0)).clamp_(0.0, 255.0).to(torch.uint8)
            return out_u8.cpu().numpy()

    def apply_watermark_only(
        self,
        graded,
        out_pin=None,
        in_place: bool = True,
        output_format: str = "bgr24",
        async_d2h: bool = False,
        master_fade_gain: float = 1.0,
    ):
        """Stage 4 + Stage 5: Composite watermark ROI, apply optional post-watermark master fade, and download."""
        import torch

        with torch.inference_mode():
            if isinstance(graded, np.ndarray):
                t_u8 = self._pinned_upload(graded)
                if self._ev0 is not None:
                    self._ev0.record()
                if self._ev1 is not None:
                    self._ev1.record()
                if self._ev2 is not None:
                    self._ev2.record()
                t_bgr_01 = t_u8.float().mul_(1.0 / 255.0)
            else:
                t_bgr_01 = graded if in_place else graded.clone()

            if self._wm_rect is not None and self._wm_fg is not None and self._wm_alpha is not None:
                x0, y0, x1, y1 = self._wm_rect
                roi = t_bgr_01[y0:y1, x0:x1]
                if t_bgr_01.dtype == torch.float16 and self._wm_fg16 is not None:
                    t_bgr_01[y0:y1, x0:x1] = (
                        self._wm_fg16 * self._wm_alpha16 + roi * self._wm_1m_alpha16
                    )
                else:
                    if t_bgr_01.dtype != torch.float32:
                        t_bgr_01 = t_bgr_01.float()
                        roi = t_bgr_01[y0:y1, x0:x1]
                    t_bgr_01[y0:y1, x0:x1] = (
                        self._wm_fg * self._wm_alpha + roi * self._wm_1m_alpha
                    )

            if self._ev3 is not None:
                self._ev3.record()

            # Stage 5: Post-watermark master fade (fades video + watermark together to pure black)
            if master_fade_gain < 0.9999:
                t_bgr_01.mul_(max(0.0, float(master_fade_gain)))

            if output_format == "nv12":
                out_u8 = self._bgr01_to_nv12_gpu(t_bgr_01)
            else:
                out_u8 = torch.round(t_bgr_01.mul_(255.0)).clamp_(0.0, 255.0).to(torch.uint8)

            if async_d2h and out_pin is not None:
                # Overlap D2H DMA on dedicated copy stream with next frame's GPU compute
                ready_ev = torch.cuda.Event(enable_timing=False)
                done_ev = torch.cuda.Event(enable_timing=False)
                compute_stream = torch.cuda.current_stream(self.device)
                ready_ev.record(compute_stream)
                out_u8.record_stream(self._d2h_stream)
                with torch.cuda.stream(self._d2h_stream):
                    self._d2h_stream.wait_event(ready_ev)
                    out_pin.copy_(out_u8, non_blocking=True)
                    done_ev.record(self._d2h_stream)
                out_np = out_pin.numpy()
                return out_np, done_ev, (0.0, 0.0, 0.0)

            if out_pin is not None:
                out_pin.copy_(out_u8, non_blocking=False)
                out_np = out_pin.numpy()
            else:
                out_np = out_u8.cpu().numpy()

            t_xfm = t_grd = t_wm = 0.0
            if (
                self._ev0 is not None
                and self._ev1 is not None
                and self._ev2 is not None
                and self._ev3 is not None
            ):
                try:
                    t_xfm = self._ev0.elapsed_time(self._ev1) * 1e-3
                    t_grd = self._ev1.elapsed_time(self._ev2) * 1e-3
                    t_wm = self._ev2.elapsed_time(self._ev3) * 1e-3
                except Exception:
                    t_xfm = t_grd = t_wm = 0.0
            return out_np, (t_xfm, t_grd, t_wm)

    def _effective_transform(self, zoom_override: float | None) -> TransformParams:
        if (
            zoom_override is None
            or abs(float(zoom_override) - float(self.transform_params.zoom)) <= 1e-6
        ):
            return self.transform_params
        return TransformParams(
            output_width=self.transform_params.output_width,
            output_height=self.transform_params.output_height,
            zoom=float(zoom_override),
            rotation_deg=self.transform_params.rotation_deg,
            headroom_x=self.transform_params.headroom_x,
            headroom_y=self.transform_params.headroom_y,
            interpolation=self.transform_params.interpolation,
        )

    def render_yuv(
        self,
        yuv_arr: np.ndarray,
        fmt: str,
        coded_w: int,
        coded_h: int,
        rotation: int,
        center_xy: tuple[float, float],
        out_pin=None,
        zoom_override: float | None = None,
        output_format: str = "bgr24",
        async_d2h: bool = False,
        master_fade_gain: float = 1.0,
    ):
        """Warp YUV420/NV12 on GPU before YUV->BGR conversion, then grade & watermark."""
        if (
            output_format == "nv12"
            and fmt in ("nv12", "yuv420p")
            and not self.hdr_to_sdr
            and self.use_fp16_lut
            and not self.profile_gpu_events
            and (self.apply_grade_on_gpu or self.grade_params.is_identity())
        ):
            return self._render_yuv_nv12_nchw_fast(
                yuv_arr=yuv_arr,
                fmt=fmt,
                coded_w=coded_w,
                coded_h=coded_h,
                rotation=rotation,
                center_xy=center_xy,
                out_pin=out_pin,
                zoom_override=zoom_override,
                async_d2h=async_d2h,
                master_fade_gain=master_fade_gain,
            )
        t_bgr_01 = self.render_graded_only(
            yuv_arr,
            fmt,
            coded_w,
            coded_h,
            rotation,
            center_xy,
            zoom_override=zoom_override,
            as_tensor=True,
        )
        return self.apply_watermark_only(
            t_bgr_01,
            out_pin=out_pin,
            in_place=True,
            output_format=output_format,
            async_d2h=async_d2h,
            master_fade_gain=master_fade_gain,
        )

    def render_bgr(
        self,
        frame_bgr: np.ndarray,
        center_xy: tuple[float, float],
        out_pin=None,
        zoom_override: float | None = None,
        output_format: str = "bgr24",
        async_d2h: bool = False,
        master_fade_gain: float = 1.0,
    ):
        """Warp post-rotation BGR24 on GPU (bicubic), then grade & watermark."""
        t_bgr_01 = self.render_graded_only(
            frame_bgr,
            "bgr24",
            frame_bgr.shape[1],
            frame_bgr.shape[0],
            0,
            center_xy,
            zoom_override=zoom_override,
            as_tensor=True,
        )
        return self.apply_watermark_only(
            t_bgr_01,
            out_pin=out_pin,
            in_place=True,
            output_format=output_format,
            async_d2h=async_d2h,
            master_fade_gain=master_fade_gain,
        )


def _iter_export_frames(
    source_video: str | Path,
    meta: VideoMetadata,
    use_hw_decode: bool = True,
    preserve_10bit: bool = False,
) -> Iterator[tuple[int, float, str, np.ndarray, str, int, int, int]]:
    """Fast PyAV export decoder: CUDA HWAccel nv12/yuv420p10le -> CPU yuv420p/10le -> bgr24/bgr48le."""
    fps = meta.fps if meta.fps > 1e-3 else 30.0
    rotation = meta.rotation
    keep_10bit = bool(preserve_10bit)

    def _calc_pts(frame: av.VideoFrame, stream: av.video.stream.VideoStream, idx: int) -> float:
        if frame.pts is not None and stream.time_base is not None:
            return float(frame.pts * stream.time_base)
        if frame.time is not None:
            return float(frame.time)
        return idx / fps

    container = None
    stream = None
    dec_gen = None
    first_frame = None
    first_arr = None
    fmt = "bgr48le" if keep_10bit else "bgr24"
    backend = "pyav_cpu_bgr48le" if keep_10bit else "pyav_cpu_bgr24"

    if use_hw_decode and not _should_prefer_cpu_decode(meta, use_hw_decode):
        try:
            from av.codec.hwaccel import HWAccel

            cand_c = av.open(
                str(source_video),
                hwaccel=HWAccel(device_type="cuda", allow_software_fallback=True),
            )
            try:
                cand_s = cand_c.streams.video[0]
                cand_gen = iter(cand_c.decode(cand_s))
                fr = next(cand_gen, None)
                if fr is not None:
                    cw, ch = int(fr.width), int(fr.height)
                    target_hw_fmt = "yuv420p10le" if keep_10bit else "nv12"
                    arr = fr.to_ndarray(format=target_hw_fmt)
                    if (
                        cw % 2 == 0
                        and ch % 2 == 0
                        and arr.ndim == 2
                        and arr.shape == (ch * 3 // 2, cw)
                    ):
                        container = cand_c
                        stream = cand_s
                        dec_gen = cand_gen
                        first_frame = fr
                        first_arr = arr
                        fmt = target_hw_fmt
                        backend = (
                            "pyav_cuda_yuv420p10le" if keep_10bit else "pyav_cuda_nv12"
                        )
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
        dec_gen = iter(container.decode(stream))
        fr = next(dec_gen, None)
        if fr is not None:
            first_frame = fr
            cw, ch = int(fr.width), int(fr.height)
            pname = getattr(getattr(fr, "format", None), "name", "")
            if keep_10bit:
                if pname in ("yuv420p10le", "p010le") and cw % 2 == 0 and ch % 2 == 0:
                    try:
                        arr = fr.to_ndarray(format="yuv420p10le")
                        if arr.ndim == 2 and arr.shape == (ch * 3 // 2, cw):
                            first_arr = arr
                            fmt = "yuv420p10le"
                            backend = "pyav_cpu_yuv420p10le"
                    except Exception:
                        first_arr = None
                if first_arr is None:
                    bgr16 = fr.to_ndarray(format="bgr48le")
                    first_arr = np.ascontiguousarray(_apply_rotation(bgr16, rotation))
                    fmt = "bgr48le"
                    backend = "pyav_cpu_bgr48le"
            else:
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

    try:
        if first_frame is None or first_arr is None or stream is None or dec_gen is None:
            return

        cw = int(first_frame.width)
        ch = int(first_frame.height)
        pts0 = _calc_pts(first_frame, stream, 0)
        yield (0, pts0, fmt, first_arr, backend, cw, ch, rotation)

        idx = 1
        for fr in dec_gen:
            pts = _calc_pts(fr, stream, idx)
            if fmt in ("bgr24", "bgr48le"):
                bgr = fr.to_ndarray(format=fmt)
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
    arr: np.ndarray,
    fmt: str,
    coded_w: int,
    coded_h: int,
    rotation: int,
    color_meta: ColorMetadata | None = None,
) -> np.ndarray:
    if fmt in ("bgr24", "bgr48le"):
        return arr
    if fmt == "yuv420p10le":
        # Accurate 10-bit YUV420P10LE -> uint16 BGR48LE preserving HDR shadow precision
        kr, kb, y_off, y_scale, c_scale = _yuv_matrix_coeffs(color_meta)
        kg = 1.0 - kr - kb
        is_pc = bool((color_meta.color_range if color_meta else None) == "pc")
        scale_10 = (255.0 / 1023.0) if is_pc else 0.25
        y_f = arr[:coded_h, :coded_w].astype(np.float32) * scale_10
        u_rows = coded_h // 4
        u_half = arr[coded_h : coded_h + u_rows, :coded_w].reshape(coded_h // 2, coded_w // 2).astype(np.float32) * scale_10
        v_half = arr[coded_h + u_rows :, :coded_w].reshape(coded_h // 2, coded_w // 2).astype(np.float32) * scale_10
        u_f = cv2.resize(u_half, (coded_w, coded_h), interpolation=cv2.INTER_LINEAR)
        v_f = cv2.resize(v_half, (coded_w, coded_h), interpolation=cv2.INTER_LINEAR)
        y_n = (y_f - y_off) * (y_scale / 255.0)
        cb_n = (u_f - 128.0) * (c_scale / 255.0)
        cr_n = (v_f - 128.0) * (c_scale / 255.0)
        r = y_n + (2.0 * (1.0 - kr)) * cr_n
        b = y_n + (2.0 * (1.0 - kb)) * cb_n
        g = y_n - (2.0 * kr * (1.0 - kr) / kg) * cr_n - (2.0 * kb * (1.0 - kb) / kg) * cb_n
        bgr16 = np.clip(np.round(np.stack((b, g, r), axis=-1) * 65535.0), 0.0, 65535.0).astype(np.uint16)
        return np.ascontiguousarray(_apply_rotation(bgr16, rotation))
    if fmt == "nv12":
        bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)
    else:
        bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_I420)
    return np.ascontiguousarray(_apply_rotation(bgr, rotation))


def _iter_segment_cfr_frames(
    source_video: str | Path,
    meta: VideoMetadata,
    start_sec: float,
    frame_count: int,
    target_fps: float,
    use_hw_decode: bool = True,
    cancel_event: threading.Event | None = None,
    timing: ExportTiming | None = None,
    preserve_10bit: bool = False,
) -> Iterator[tuple[int, int, float, str, np.ndarray | None, int, int, int]]:
    """Decode exact CFR slots [0..frame_count-1] starting at start_sec with seek fallback."""
    if frame_count <= 0:
        return
    fps = max(1.0, float(target_fps))
    frame_step = 1.0 / fps
    rotation = meta.rotation
    src_fps = meta.fps if meta.fps > 1e-3 else fps
    keep_10bit = bool(preserve_10bit)

    def _calc_pts(frame: av.VideoFrame, stream: av.video.stream.VideoStream, idx: int) -> float:
        if frame.pts is not None and stream.time_base is not None:
            return float(frame.pts * stream.time_base)
        if frame.time is not None:
            return float(frame.time)
        return idx / src_fps

    def _convert_frame(fr: av.VideoFrame, fmt: str) -> np.ndarray:
        if fmt in ("bgr24", "bgr48le"):
            bgr = fr.to_ndarray(format=fmt)
            return np.ascontiguousarray(_apply_rotation(bgr, rotation))
        return fr.to_ndarray(format=fmt)

    container = None
    stream = None
    dec_gen = None
    fmt = "bgr48le" if keep_10bit else "bgr24"
    backend = "pyav_cpu_bgr48le" if keep_10bit else "pyav_cpu_bgr24"
    first_frame = None
    first_arr = None

    def _open_with_seek(use_cuda: bool):
        cand_c = None
        try:
            if use_cuda:
                from av.codec.hwaccel import HWAccel

                cand_c = av.open(
                    str(source_video),
                    hwaccel=HWAccel(device_type="cuda", allow_software_fallback=True),
                )
            else:
                cand_c = av.open(str(source_video))
            cand_s = cand_c.streams.video[0]
            if not use_cuda:
                cand_s.thread_type = "AUTO"
            tb = float(cand_s.time_base) if cand_s.time_base is not None else 0.0
            if start_sec > 0.5 and tb > 0.0:
                try:
                    cand_c.seek(
                        max(0, int((start_sec - 0.5) / tb)),
                        stream=cand_s,
                        backward=True,
                        any_frame=False,
                    )
                except Exception:
                    cand_c.seek(0, any_frame=False, backward=True)

            cand_gen = iter(cand_c.decode(cand_s))
            fr0 = next(cand_gen, None)
            arr0 = None
            f_fmt = "bgr48le" if keep_10bit else "bgr24"
            b_name = "pyav_cpu_bgr48le" if keep_10bit else "pyav_cpu_bgr24"
            if fr0 is not None:
                cw, ch = int(fr0.width), int(fr0.height)
                if use_cuda:
                    target_hw_fmt = "yuv420p10le" if keep_10bit else "nv12"
                    try:
                        cand_arr = fr0.to_ndarray(format=target_hw_fmt)
                        if (
                            cw % 2 == 0
                            and ch % 2 == 0
                            and cand_arr.ndim == 2
                            and cand_arr.shape == (ch * 3 // 2, cw)
                        ):
                            arr0 = cand_arr
                            f_fmt = target_hw_fmt
                            b_name = (
                                "pyav_cuda_yuv420p10le" if keep_10bit else "pyav_cuda_nv12"
                            )
                    except Exception:
                        arr0 = None
                    if arr0 is None:
                        cand_c.close()
                        return None, None, None, f_fmt, "", None, None
                else:
                    pname = getattr(getattr(fr0, "format", None), "name", "")
                    if keep_10bit:
                        if pname in ("yuv420p10le", "p010le") and cw % 2 == 0 and ch % 2 == 0:
                            try:
                                cand_arr = fr0.to_ndarray(format="yuv420p10le")
                                if cand_arr.ndim == 2 and cand_arr.shape == (ch * 3 // 2, cw):
                                    arr0 = cand_arr
                                    f_fmt = "yuv420p10le"
                                    b_name = "pyav_cpu_yuv420p10le"
                            except Exception:
                                arr0 = None
                        if arr0 is None:
                            arr0 = _convert_frame(fr0, "bgr48le")
                            f_fmt = "bgr48le"
                            b_name = "pyav_cpu_bgr48le"
                    else:
                        if pname in ("yuv420p", "yuvj420p") and cw % 2 == 0 and ch % 2 == 0:
                            cand_arr = fr0.to_ndarray(format="yuv420p")
                            if cand_arr.ndim == 2 and cand_arr.shape == (ch * 3 // 2, cw):
                                arr0 = cand_arr
                                f_fmt = "yuv420p"
                                b_name = "pyav_cpu_yuv420p"
                        if arr0 is None:
                            arr0 = _convert_frame(fr0, "bgr24")
                            f_fmt = "bgr24"
                            b_name = "pyav_cpu_bgr24"
            if fr0 is None or arr0 is None:
                cand_c.close()
                return None, None, None, "bgr24", "", None, None
            # Sparse-keyframe safety: if seek landed after start_sec + 0.08s, restart from 0
            pts0 = _calc_pts(fr0, cand_s, 0)
            if start_sec > 0.5 and pts0 > start_sec + 0.08:
                cand_c.seek(0, any_frame=False, backward=True)
                cand_gen = iter(cand_c.decode(cand_s))
                fr0 = next(cand_gen, None)
                if fr0 is None:
                    cand_c.close()
                    return None, None, None, "bgr24", "", None, None
                arr0 = _convert_frame(fr0, f_fmt)
            return cand_c, cand_s, cand_gen, f_fmt, b_name, fr0, arr0
        except Exception:
            if cand_c is not None:
                try:
                    cand_c.close()
                except Exception:
                    pass
            return None, None, None, "bgr24", "", None, None

    if use_hw_decode and not _should_prefer_cpu_decode(meta, use_hw_decode):
        container, stream, dec_gen, fmt, backend, first_frame, first_arr = _open_with_seek(True)
    if container is None:
        container, stream, dec_gen, fmt, backend, first_frame, first_arr = _open_with_seek(False)

    try:
        if container is None or stream is None or dec_gen is None or first_frame is None or first_arr is None:
            return
        if timing is not None and not timing.decode_backend:
            timing.decode_backend = backend

        src_idx = 0
        curr_item = (
            src_idx,
            _calc_pts(first_frame, stream, src_idx),
            first_arr,
            int(first_frame.width),
            int(first_frame.height),
        )
        prev_item = None
        last_emitted_idx = -1

        for slot_idx in range(frame_count):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Export cancelled by user")
            target_t = start_sec + slot_idx * frame_step
            while curr_item is not None and curr_item[1] < target_t:
                prev_item = curr_item
                t_d0 = time.perf_counter()
                try:
                    fr = next(dec_gen)
                    src_idx += 1
                    arr = _convert_frame(fr, fmt)
                    curr_item = (
                        src_idx,
                        _calc_pts(fr, stream, src_idx),
                        arr,
                        int(fr.width),
                        int(fr.height),
                    )
                except StopIteration:
                    curr_item = None
                if timing is not None:
                    timing.decode_sec += time.perf_counter() - t_d0

            if curr_item is None:
                chosen = prev_item
            elif prev_item is not None and (
                abs(prev_item[1] - target_t) <= abs(curr_item[1] - target_t)
            ):
                chosen = prev_item
            else:
                chosen = curr_item

            if chosen is None:
                break
            c_idx, c_pts, c_arr, c_w, c_h = chosen
            if c_idx == last_emitted_idx:
                yield (slot_idx, c_idx, c_pts, "dup", None, c_w, c_h, rotation)
            else:
                yield (slot_idx, c_idx, c_pts, fmt, c_arr, c_w, c_h, rotation)
                last_emitted_idx = c_idx
    finally:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass


class VideoExporter:
    """Pipes processed full-res BGR frames into FFmpeg while copying original audio."""

    def __init__(self, ffmpeg_path: str | None = None) -> None:
        self.ffmpeg_path = find_ffmpeg(ffmpeg_path)
        if not self.ffmpeg_path:
            raise FileNotFoundError(
                "FFmpeg executable not found. Install Gyan.FFmpeg or set AUTOFANCAM_FFMPEG."
            )

    def _rate_control_args(
        self,
        encoder_name: str,
        config: ExportConfig,
        out_w: int,
        out_h: int,
        target_fps: float,
        src_meta: VideoMetadata | None = None,
    ) -> list[str]:
        """Build rate-control CLI flags for NVENC or CPU encoders."""
        is_nvenc = encoder_name.endswith("_nvenc")
        mode = config.rate_control

        if mode == RateControlMode.AUTO_MATCH_SOURCE:
            target_mbps, _ = compute_auto_match_bitrate_mbps(
                src_meta=src_meta,
                out_w=out_w,
                out_h=out_h,
                target_fps=target_fps,
                strategy=config.auto_match_strategy,
            )
        elif mode == RateControlMode.CUSTOM_VBR:
            target_mbps = max(10.0, min(300.0, float(config.target_bitrate_mbps)))
        else:
            cq = config.effective_cq()
            if is_nvenc:
                # CRITICAL: -b:v 0 is required for NVENC CQ/VBR so NVENC does not clamp to ~20-30 Mbps
                return ["-rc", "vbr", "-cq", str(cq), "-b:v", "0"]
            return ["-crf", str(cq)]

        if encoder_name == "libsvtav1":
            # SVT-AV1 rejects >100,000 kbps and -maxrate in VBR mode
            if target_mbps > SVTAV1_MAX_BITRATE_MBPS:
                msg = (
                    f"[Exporter] libsvtav1 VBR target bitrate {target_mbps:.1f} Mbps exceeds "
                    f"SVT-AV1 limit ({SVTAV1_MAX_BITRATE_MBPS:.0f} Mbps); clamping to "
                    f"{SVTAV1_MAX_BITRATE_MBPS:.0f}M."
                )
                logger.warning(msg)
                if config.verbose:
                    print(msg, flush=True)
                target_mbps = SVTAV1_MAX_BITRATE_MBPS
            return ["-b:v", _fmt_mbps(target_mbps), "-svtav1-params", "rc=1"]
        b_str = _fmt_mbps(target_mbps)
        max_str = _fmt_mbps(target_mbps * 1.5)
        buf_str = _fmt_mbps(target_mbps * 2.0)
        if is_nvenc:
            return ["-rc", "vbr", "-b:v", b_str, "-maxrate", max_str, "-bufsize", buf_str]
        return ["-b:v", b_str, "-maxrate", max_str, "-bufsize", buf_str]

    def resolve_encoder_spec(
        self,
        config: ExportConfig,
        out_w: int = 1080,
        out_h: int = 1920,
        target_fps: float = 30.0,
        src_meta: VideoMetadata | None = None,
        capabilities: dict[str, bool] | None = None,
    ) -> tuple[str, list[str], str]:
        """Select optimal FFmpeg video encoder, codec flags, and target pixel format."""
        ff = config.ffmpeg_path or self.ffmpeg_path
        assert ff is not None
        codec = config.effective_codec()

        def _cap(key: str, enc: str, probe_hw: bool = False, extra: tuple[str, ...] = ()) -> bool:
            if capabilities is not None:
                return bool(capabilities.get(key, False))
            return ffmpeg_supports_encoder(ff, enc, probe_hw=probe_hw, extra_args=extra)

        # --- Mezzanine: ProRes 422 (MOV) ---
        if codec in (
            ExportCodec.PRORES_422_PROXY,
            ExportCodec.PRORES_422_LT,
            ExportCodec.PRORES_422_STANDARD,
        ):
            if not _cap("prores_ks", "prores_ks", probe_hw=False):
                raise RuntimeError("FFmpeg does not support 'prores_ks' encoder.")
            profile_id = {
                ExportCodec.PRORES_422_PROXY: "0",
                ExportCodec.PRORES_422_LT: "1",
                ExportCodec.PRORES_422_STANDARD: "2",
            }[codec]
            return (
                "prores_ks",
                [
                    "-c:v",
                    "prores_ks",
                    "-profile:v",
                    profile_id,
                    "-vendor",
                    "apl0",
                    "-pix_fmt",
                    "yuv422p10le",
                ],
                "yuv422p10le",
            )

        # --- Mezzanine: DNxHR (MOV) ---
        if codec in (ExportCodec.DNXHR_SQ, ExportCodec.DNXHR_HQ, ExportCodec.DNXHR_HQX):
            if not _cap("dnxhd", "dnxhd", probe_hw=False):
                raise RuntimeError("FFmpeg does not support 'dnxhd' (DNxHR) encoder.")
            dnx_profile, dnx_pix = {
                ExportCodec.DNXHR_SQ: ("dnxhr_sq", "yuv422p"),
                ExportCodec.DNXHR_HQ: ("dnxhr_hq", "yuv422p"),
                ExportCodec.DNXHR_HQX: ("dnxhr_hqx", "yuv422p10le"),
            }[codec]
            return (
                "dnxhd",
                [
                    "-c:v",
                    "dnxhd",
                    "-profile:v",
                    dnx_profile,
                    "-pix_fmt",
                    dnx_pix,
                ],
                dnx_pix,
            )

        # --- H.264 8-bit (MP4) ---
        if codec == ExportCodec.H264_8BIT:
            if _cap("h264_nvenc", "h264_nvenc", probe_hw=True):
                rc = self._rate_control_args("h264_nvenc", config, out_w, out_h, target_fps, src_meta)
                return (
                    "h264_nvenc",
                    [
                        "-c:v",
                        "h264_nvenc",
                        *rc,
                        "-preset",
                        config.nvenc_preset,
                        "-profile:v",
                        "high",
                        "-pix_fmt",
                        "yuv420p",
                    ],
                    "yuv420p",
                )
            if _cap("libx264", "libx264", probe_hw=False):
                rc = self._rate_control_args("libx264", config, out_w, out_h, target_fps, src_meta)
                return (
                    "libx264",
                    [
                        "-c:v",
                        "libx264",
                        *rc,
                        "-preset",
                        config.x264_preset,
                        "-profile:v",
                        "high",
                        "-pix_fmt",
                        "yuv420p",
                    ],
                    "yuv420p",
                )
            raise RuntimeError("Neither 'h264_nvenc' nor 'libx264' is available in FFmpeg.")

        # --- H.265 / HEVC 10-bit main10 (MP4) ---
        if codec == ExportCodec.HEVC_10BIT:
            if _cap(
                "hevc_nvenc_10bit",
                "hevc_nvenc",
                probe_hw=True,
                extra=("-profile:v", "main10", "-pix_fmt", "p010le"),
            ):
                rc = self._rate_control_args("hevc_nvenc", config, out_w, out_h, target_fps, src_meta)
                return (
                    "hevc_nvenc",
                    [
                        "-c:v",
                        "hevc_nvenc",
                        *rc,
                        "-preset",
                        config.nvenc_preset,
                        "-profile:v",
                        "main10",
                        "-pix_fmt",
                        "p010le",
                        "-tag:v",
                        "hvc1",
                    ],
                    "p010le",
                )
            if _cap("libx265", "libx265", probe_hw=False):
                rc = self._rate_control_args("libx265", config, out_w, out_h, target_fps, src_meta)
                return (
                    "libx265",
                    [
                        "-c:v",
                        "libx265",
                        *rc,
                        "-preset",
                        config.x265_preset,
                        "-profile:v",
                        "main10",
                        "-pix_fmt",
                        "yuv420p10le",
                        "-tag:v",
                        "hvc1",
                    ],
                    "yuv420p10le",
                )
            raise RuntimeError("Neither 10-bit 'hevc_nvenc' nor 'libx265' is available in FFmpeg.")

        # --- AV1 (MP4): CPU libsvtav1 default; av1_nvenc ONLY when runtime probe passes ---
        if codec == ExportCodec.AV1:
            if _cap("av1_nvenc", "av1_nvenc", probe_hw=True):
                rc = self._rate_control_args("av1_nvenc", config, out_w, out_h, target_fps, src_meta)
                return (
                    "av1_nvenc",
                    [
                        "-c:v",
                        "av1_nvenc",
                        *rc,
                        "-preset",
                        config.nvenc_preset,
                        "-pix_fmt",
                        "yuv420p",
                    ],
                    "yuv420p",
                )
            if _cap("libsvtav1", "libsvtav1", probe_hw=False):
                rc = self._rate_control_args("libsvtav1", config, out_w, out_h, target_fps, src_meta)
                return (
                    "libsvtav1",
                    [
                        "-c:v",
                        "libsvtav1",
                        *rc,
                        "-preset",
                        str(int(config.svtav1_preset)),
                        "-pix_fmt",
                        "yuv420p",
                    ],
                    "yuv420p",
                )
            raise RuntimeError("Neither 'av1_nvenc' nor 'libsvtav1' is available in FFmpeg.")

        # --- H.265 / HEVC 8-bit (MP4, default) ---
        if _cap("hevc_nvenc", "hevc_nvenc", probe_hw=True):
            rc = self._rate_control_args("hevc_nvenc", config, out_w, out_h, target_fps, src_meta)
            return (
                "hevc_nvenc",
                [
                    "-c:v",
                    "hevc_nvenc",
                    *rc,
                    "-preset",
                    config.nvenc_preset,
                    "-pix_fmt",
                    "yuv420p",
                    "-tag:v",
                    "hvc1",
                ],
                "yuv420p",
            )
        if _cap("libx265", "libx265", probe_hw=False):
            rc = self._rate_control_args("libx265", config, out_w, out_h, target_fps, src_meta)
            return (
                "libx265",
                [
                    "-c:v",
                    "libx265",
                    *rc,
                    "-preset",
                    config.x265_preset,
                    "-pix_fmt",
                    "yuv420p",
                    "-tag:v",
                    "hvc1",
                ],
                "yuv420p",
            )
        raise RuntimeError("Neither 'hevc_nvenc' nor 'libx265' is available in FFmpeg.")

    def resolve_encoder(self, config: ExportConfig) -> tuple[str, list[str]]:
        """Backward-compatible wrapper returning (encoder_name, codec_args)."""
        enc, args, _ = self.resolve_encoder_spec(config)
        return enc, args

    def build_ffmpeg_command(
        self,
        source_video: str | Path,
        output_path: str | Path,
        meta: VideoMetadata,
        out_w: int,
        out_h: int,
        config: ExportConfig,
        capabilities: dict[str, bool] | None = None,
        lut3d_cube_path: str | Path | None = None,
        input_pix_fmt: str = "bgr24",
        intro_fade_sec: float = 0.0,
        outro_fade_sec: float = 0.0,
    ) -> tuple[list[str], str, str, Path]:
        """Build complete FFmpeg CLI command; returns (cmd, encoder_name, audio_mode, final_out_path)."""
        ff = config.ffmpeg_path or self.ffmpeg_path
        assert ff is not None

        target_fps = float(config.target_fps or meta.fps or 30.0)
        if target_fps <= 0.0:
            target_fps = 30.0

        req_ext = config.container_extension()
        out_path = _sanitize_output_path(output_path, req_ext)

        encoder_name, codec_args, target_pix_fmt = self.resolve_encoder_spec(
            config=config,
            out_w=out_w,
            out_h=out_h,
            target_fps=target_fps,
            src_meta=meta,
            capabilities=capabilities,
        )
        direct_nv12 = (
            input_pix_fmt == "nv12"
            and lut3d_cube_path is None
            and encoder_name in ("h264_nvenc", "hevc_nvenc")
            and target_pix_fmt == "yuv420p"
        )
        eff_in_pix_fmt = "nv12" if direct_nv12 else "bgr24"
        if direct_nv12:
            # Feed NV12 natively into NVENC to eliminate CPU swscale conversion
            codec_args = list(codec_args)
            for idx_arg in range(len(codec_args) - 1):
                if codec_args[idx_arg] == "-pix_fmt" and codec_args[idx_arg + 1] == "yuv420p":
                    codec_args[idx_arg + 1] = "nv12"
                    break

        total_dur = max(0.0, float(meta.duration or 0.0))
        eff_in, eff_out = resolve_master_fade_durations(
            total_dur,
            intro_fade_sec > 1e-4,
            intro_fade_sec,
            outro_fade_sec > 1e-4,
            outro_fade_sec,
        )
        has_audio_fade = (eff_in > 1e-4) or (eff_out > 1e-4)
        ext_low = out_path.suffix.lower()
        if has_audio_fade and config.copy_audio and meta.has_audio:
            af_parts: list[str] = []
            if eff_in > 1e-4:
                af_parts.append(f"afade=t=in:st=0:d={eff_in:.6f}:curve=tri")
            if eff_out > 1e-4:
                st_out = max(0.0, total_dur - eff_out)
                af_parts.append(f"afade=t=out:st={st_out:.6f}:d={eff_out:.6f}:curve=tri")
            if ext_low == ".mov":
                audio_mode = "pcm_s24le"
                audio_args = ["-map", "1:a?", "-af", ",".join(af_parts), "-c:a", "pcm_s24le", "-shortest"]
            else:
                audio_mode = "aac_320k"
                audio_args = [
                    "-map", "1:a?", "-af", ",".join(af_parts), "-c:a", "aac", "-b:a", "320k", "-shortest"
                ]
        else:
            audio_mode, audio_args = resolve_audio_args(
                has_audio=meta.has_audio,
                audio_codec=meta.audio_codec,
                container_ext=ext_low,
                copy_audio=config.copy_audio,
                allow_fallback=config.allow_audio_fallback,
            )
        use_audio = audio_mode != "none"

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
            eff_in_pix_fmt,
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
            cmd.extend(audio_args)

        vf_parts: list[str] = []
        hdr_active = _effective_hdr_to_sdr(meta, config)
        out_color = _effective_output_color(meta, config)
        # Apply FFmpeg lut3d BEFORE RGB->YUV scale so grading runs identically in RGB space
        if lut3d_cube_path is not None:
            vf_parts.append(format_ffmpeg_lut3d_filter(lut3d_cube_path))
        if config.preserve_color_metadata or hdr_active:
            if direct_nv12:
                vf_parts.append(out_color.to_ffmpeg_setparams_filter(default_bt709=True))
            else:
                vf_parts.append(out_color.to_ffmpeg_filter(target_pix_fmt, default_bt709=True))
            cmd.extend(out_color.to_ffmpeg_args(default_bt709=True))
        if vf_parts:
            cmd.extend(["-vf", ",".join(vf_parts)])

        cmd.extend(codec_args)

        if out_path.suffix.lower() in (".mp4", ".mov"):
            cmd.extend(["-movflags", "+faststart"])

        cmd.append(str(out_path))
        return cmd, encoder_name, audio_mode, out_path

    def build_segmented_ffmpeg_command(
        self,
        source_video: str | Path,
        output_path: str | Path,
        meta: VideoMetadata,
        out_w: int,
        out_h: int,
        segment_plan: SegmentPlan,
        config: ExportConfig,
        capabilities: dict[str, bool] | None = None,
        input_pix_fmt: str = "bgr24",
    ) -> tuple[list[str], str, str, Path]:
        """Build FFmpeg CLI command for multi-segment export with CFR-aligned audio graph."""
        ff = config.ffmpeg_path or self.ffmpeg_path
        assert ff is not None

        target_fps = float(config.target_fps or meta.fps or 30.0)
        if target_fps <= 0.0:
            target_fps = 30.0

        req_ext = config.container_extension()
        out_path = _sanitize_output_path(output_path, req_ext)

        encoder_name, codec_args, target_pix_fmt = self.resolve_encoder_spec(
            config=config,
            out_w=out_w,
            out_h=out_h,
            target_fps=target_fps,
            src_meta=meta,
            capabilities=capabilities,
        )
        direct_nv12 = (
            input_pix_fmt == "nv12"
            and encoder_name in ("h264_nvenc", "hevc_nvenc")
            and target_pix_fmt == "yuv420p"
        )
        eff_in_pix_fmt = "nv12" if direct_nv12 else "bgr24"
        if direct_nv12:
            codec_args = list(codec_args)
            for idx_arg in range(len(codec_args) - 1):
                if codec_args[idx_arg] == "-pix_fmt" and codec_args[idx_arg + 1] == "yuv420p":
                    codec_args[idx_arg + 1] = "nv12"
                    break

        filter_complex, audio_codec_args, audio_mode = build_segment_audio_filtergraph(
            segment_plan=segment_plan,
            target_fps=target_fps,
            has_audio=meta.has_audio,
            container_ext=out_path.suffix.lower(),
            copy_audio=config.copy_audio,
            input_index=1,
        )
        use_audio = filter_complex is not None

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
            eff_in_pix_fmt,
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            f"{target_fps:.6f}",
            "-i",
            "-",
        ]

        if use_audio:
            cmd.extend(["-i", str(Path(source_video))])
            cmd.extend(["-filter_complex", filter_complex])
            cmd.extend(["-map", "0:v:0", "-map", "[aout]"])
            cmd.extend(audio_codec_args)
        else:
            cmd.extend(["-map", "0:v:0"])

        # Never attach FFmpeg lut3d here so Stage 3 transitions & Stage 4 watermark stay un-tinted
        vf_parts: list[str] = []
        hdr_active = _effective_hdr_to_sdr(meta, config)
        out_color = _effective_output_color(meta, config)
        if config.preserve_color_metadata or hdr_active:
            if direct_nv12:
                vf_parts.append(out_color.to_ffmpeg_setparams_filter(default_bt709=True))
            else:
                vf_parts.append(out_color.to_ffmpeg_filter(target_pix_fmt, default_bt709=True))
            cmd.extend(out_color.to_ffmpeg_args(default_bt709=True))
        if vf_parts:
            cmd.extend(["-vf", ",".join(vf_parts)])

        cmd.extend(codec_args)
        if out_path.suffix.lower() in (".mp4", ".mov"):
            cmd.extend(["-movflags", "+faststart"])
        cmd.append(str(out_path))
        return cmd, encoder_name, audio_mode, out_path

    @staticmethod
    def _zoom_for_pts(track_result: TrackResult, pts: float, default_zoom: float) -> float:
        zooms = getattr(track_result, "auto_zooms", None)
        frames = track_result.frames
        if not zooms or not frames or len(zooms) != len(frames):
            return float(default_zoom)
        if pts <= frames[0].pts:
            return float(zooms[0])
        if pts >= frames[-1].pts:
            return float(zooms[-1])
        lo, hi = 0, len(frames) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if frames[mid].pts <= pts:
                lo = mid
            else:
                hi = mid
        dt = frames[hi].pts - frames[lo].pts
        if dt <= 1e-6:
            return float(zooms[lo])
        a = (pts - frames[lo].pts) / dt
        return float(zooms[lo] * (1.0 - a) + zooms[hi] * a)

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
        intro_fade_sec: float = 0.0,
        outro_fade_sec: float = 0.0,
    ) -> ExportResult:
        """Render reframed/graded/watermarked frames via 3-stage async GPU pipeline into FFmpeg."""
        t_start = time.perf_counter()
        cfg = export_config or ExportConfig()
        grade = grade_params or ColorGradeParams()
        wm_renderer = WatermarkRenderer()

        meta: VideoMetadata = track_result.video_meta
        target_fps = float(cfg.target_fps or meta.fps or 30.0)
        if target_fps <= 0.0:
            target_fps = 30.0
        frame_step = 1.0 / target_fps

        out_w = int(transform_params.output_width)
        out_h = int(transform_params.output_height)

        q_size = max(2, int(cfg.queue_size))
        total_dur = max(0.0, float(meta.duration or 0.0))
        est_total_cfr = max(1, int(round((total_dur or 1.0) * target_fps)))
        eff_in, eff_out = resolve_master_fade_durations(
            total_dur,
            intro_fade_sec > 1e-4,
            intro_fade_sec,
            outro_fade_sec > 1e-4,
            outro_fade_sec,
        )
        has_master_fade = (eff_in > 1e-4) or (eff_out > 1e-4)

        def _slot_master_gain(slot_i: int) -> float:
            if not has_master_fade:
                return 1.0
            last_i = max(1, est_total_cfr) - 1
            if eff_in > 1e-4 and slot_i <= 0:
                return 0.0
            if eff_out > 1e-4 and slot_i >= last_i:
                return 0.0
            g = 1.0
            if eff_in > 1e-4:
                t_in = slot_i * frame_step
                if t_in < eff_in:
                    g = min(g, max(0.0, t_in / eff_in))
            if eff_out > 1e-4:
                rem = max(0.0, (last_i - slot_i) * frame_step)
                if rem < eff_out:
                    g = min(g, max(0.0, rem / eff_out))
            return max(0.0, min(1.0, g))

        timing = ExportTiming()

        cuda_ok, _ = safe_cuda_available()
        effective_hw_decode = bool(cfg.use_hw_decode and cuda_ok)
        effective_gpu_pipeline = bool(cfg.use_gpu_pipeline and cuda_ok)
        effective_gpu_grade = bool(cfg.use_gpu_grade and cuda_ok)
        hdr_to_sdr_active = _effective_hdr_to_sdr(meta, cfg)
        out_color = _effective_output_color(meta, cfg)

        # Initialize GPU renderer & pinned output pool before building FFmpeg cmd
        # so CPU non-watermark exports can cleanly attach FFmpeg's lut3d filter,
        # and 8-bit NVENC exports can receive direct GPU NV12 frames.
        gpu_renderer: GPUFrameRenderer | None = None
        free_out_q: queue.Queue = queue.Queue()
        pipe_pix_fmt = "bgr24"
        if effective_gpu_pipeline:
            try:
                import torch

                gpu_renderer = GPUFrameRenderer(
                    transform_params=transform_params,
                    grade_params=grade,
                    watermark_cfg=watermark_cfg,
                    color_meta=meta.color,
                    out_color_meta=out_color,
                    hdr_to_sdr=hdr_to_sdr_active,
                    apply_grade_on_gpu=effective_gpu_grade,
                    use_fp16_lut=True,
                    profile_gpu_events=False,
                )
                timing.render_backend = "torch_cuda"
                probe_enc, _, probe_pix = self.resolve_encoder_spec(
                    config=cfg,
                    out_w=out_w,
                    out_h=out_h,
                    target_fps=target_fps,
                    src_meta=meta,
                )
                if _should_use_nv12_pipe(
                    gpu_renderer=gpu_renderer,
                    encoder_name=probe_enc,
                    target_pix_fmt=probe_pix,
                    out_w=out_w,
                    out_h=out_h,
                    effective_gpu_grade=effective_gpu_grade,
                    grade_is_identity=grade.is_identity(),
                ):
                    pipe_pix_fmt = "nv12"
                pin_shape = (out_h * 3 // 2, out_w) if pipe_pix_fmt == "nv12" else (out_h, out_w, 3)
                for _ in range(q_size + 3):
                    free_out_q.put(
                        torch.empty(pin_shape, dtype=torch.uint8, pin_memory=True)
                    )
            except Exception:
                gpu_renderer = None
                pipe_pix_fmt = "bgr24"

        if gpu_renderer is None:
            timing.render_backend = "cpu_cv2_numpy"

        has_watermark = bool(watermark_cfg is not None and watermark_cfg.enabled)
        use_ffmpeg_lut3d = (
            (gpu_renderer is None)
            and (not grade.is_identity())
            and (not has_watermark)
            and (not has_master_fade)
        )
        temp_cube_path: Path | None = None
        if use_ffmpeg_lut3d:
            tmp = tempfile.NamedTemporaryFile(
                prefix="autofancam_lut_", suffix=".cube", delete=False
            )
            tmp_path = Path(tmp.name)
            tmp.close()
            try:
                write_cube_lut(
                    bake_lut3d(grade, size=LUT_BAKE_SIZE),
                    tmp_path,
                    round_bias_8bit=True,
                )
                temp_cube_path = tmp_path
            except Exception:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass
                use_ffmpeg_lut3d = False

        cmd, encoder_name, audio_mode, out_path = self.build_ffmpeg_command(
            source_video=source_video,
            output_path=output_path,
            meta=meta,
            out_w=out_w,
            out_h=out_h,
            config=cfg,
            lut3d_cube_path=temp_cube_path,
            input_pix_fmt=pipe_pix_fmt,
            intro_fade_sec=eff_in,
            outro_fade_sec=eff_out,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        use_audio = audio_mode != "none"

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=_PIPE_CHUNK_BYTES,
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

        q_dec: queue.Queue = queue.Queue(maxsize=q_size)
        q_out: queue.Queue = queue.Queue(maxsize=q_size)
        stop_event = threading.Event()
        errors: list[BaseException] = []
        broken_pipe = False
        pipe_write_error: BaseException | None = None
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
                    source_video,
                    meta=meta,
                    use_hw_decode=effective_hw_decode,
                    preserve_10bit=hdr_to_sdr_active,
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
                        in_fade_zone = has_master_fade and (
                            _slot_master_gain(slot_idx) < 0.9999
                            or (slot_idx > 0 and _slot_master_gain(slot_idx - 1) < 0.9999)
                        )
                        if c_idx == last_emitted_src_idx and not in_fade_zone:
                            if not _q_put(q_dec, (slot_idx, c_idx, c_pts, "dup", None, c_w, c_h, c_rot)):
                                break
                        else:
                            if not _q_put(q_dec, (slot_idx, c_idx, c_pts, c_fmt, c_arr, c_w, c_h, c_rot)):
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
            nonlocal cfr_frames_written, broken_pipe, pipe_write_error
            last_out_np: np.ndarray | None = None
            last_out_pin = None
            try:
                while not stop_event.is_set():
                    item, ok = _q_get(q_out)
                    if not ok or item is None:
                        break
                    kind, out_np, out_pin, done_ev = item
                    if kind == "eof":
                        break
                    if kind == "dup":
                        if last_out_np is not None:
                            t_w0 = time.perf_counter()
                            _write_pipe_frame(proc.stdin, last_out_np, proc)  # type: ignore[arg-type]
                            timing.pipe_write_sec += time.perf_counter() - t_w0
                            cfr_frames_written += 1
                    else:
                        if done_ev is not None:
                            done_ev.synchronize()
                        t_w0 = time.perf_counter()
                        _write_pipe_frame(proc.stdin, out_np, proc)  # type: ignore[arg-type]
                        timing.pipe_write_sec += time.perf_counter() - t_w0
                        cfr_frames_written += 1
                        if last_out_pin is not None:
                            free_out_q.put(last_out_pin)
                        last_out_np = out_np
                        last_out_pin = out_pin

                    if progress_callback is not None:
                        progress_callback(cfr_frames_written, est_total_cfr)
            except (BrokenPipeError, OSError) as exc:
                # On Windows, writing to an exited child's stdin pipe often raises OSError(EINVAL)
                broken_pipe = True
                pipe_write_error = exc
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
                slot_i, c_idx, c_pts, c_fmt, c_arr, c_w, c_h, c_rot = item
                if c_fmt == "dup":
                    frames_duplicated += 1
                    if not _q_put(q_out, ("dup", None, None, None)):
                        break
                    continue

                frame_fade_gain = _slot_master_gain(slot_i)
                center = self._center_for_pts(track_result, c_pts)
                frame_zoom = self._zoom_for_pts(track_result, c_pts, transform_params.zoom)
                out_np = None
                out_pin = None
                done_ev = None

                if gpu_renderer is not None:
                    out_pin, ok_pin = _q_get(free_out_q)
                    if not ok_pin:
                        break
                    use_async = bool(effective_gpu_grade or grade.is_identity())
                    gpu_fade_gain = frame_fade_gain if use_async else 1.0
                    try:
                        t_gpu0 = time.perf_counter()
                        if c_fmt in ("nv12", "yuv420p", "yuv420p10le"):
                            res_gpu = gpu_renderer.render_yuv(
                                c_arr,
                                c_fmt,
                                c_w,
                                c_h,
                                c_rot,
                                center,
                                out_pin=out_pin,
                                zoom_override=frame_zoom,
                                output_format=pipe_pix_fmt,
                                async_d2h=use_async,
                                master_fade_gain=gpu_fade_gain,
                            )
                        else:
                            res_gpu = gpu_renderer.render_bgr(
                                c_arr,
                                center,
                                out_pin=out_pin,
                                zoom_override=frame_zoom,
                                output_format=pipe_pix_fmt,
                                async_d2h=use_async,
                                master_fade_gain=gpu_fade_gain,
                            )
                        if use_async:
                            out_np, done_ev, (t_x, t_g, t_w) = res_gpu
                            timing.transform_sec += time.perf_counter() - t_gpu0
                        else:
                            out_np, (t_x, t_g, t_w) = res_gpu
                            timing.transform_sec += t_x
                            timing.grade_sec += t_g
                            timing.watermark_sec += t_w

                        # If user disabled GPU grading while keeping GPU pipeline, finish grade+wm+fade on CPU
                        if not effective_gpu_grade and not grade.is_identity():
                            t_g0 = time.perf_counter()
                            graded = apply_grade(out_np, grade, use_gpu=False)
                            timing.grade_sec += time.perf_counter() - t_g0
                            if watermark_cfg is not None and watermark_cfg.enabled:
                                t_w0 = time.perf_counter()
                                graded = wm_renderer.apply(graded, watermark_cfg)
                                timing.watermark_sec += time.perf_counter() - t_w0
                            if frame_fade_gain < 0.9999:
                                graded = cv2.convertScaleAbs(
                                    graded, alpha=max(0.0, frame_fade_gain), beta=0.0
                                )
                            out_np = (
                                _bgr24_to_nv12_cpu(graded)
                                if pipe_pix_fmt == "nv12"
                                else np.ascontiguousarray(graded)
                            )
                            free_out_q.put(out_pin)
                            out_pin = None
                            done_ev = None
                    except Exception as exc:
                        if "CUDA" in str(exc).upper() or "OUT OF MEMORY" in str(exc).upper():
                            if out_pin is not None:
                                free_out_q.put(out_pin)
                                out_pin = None
                            done_ev = None
                            gpu_renderer = None
                            timing.render_backend = "cpu_cv2_numpy"
                            out_np = None
                        else:
                            if out_pin is not None:
                                free_out_q.put(out_pin)
                            raise

                if out_np is None:
                    src_bgr = _to_bgr24_cpu(
                        c_arr, c_fmt, c_w, c_h, c_rot, color_meta=meta.color
                    )
                    t0_x = time.perf_counter()
                    eff_tp = (
                        transform_params
                        if abs(frame_zoom - transform_params.zoom) <= 1e-6
                        else TransformParams(
                            output_width=transform_params.output_width,
                            output_height=transform_params.output_height,
                            zoom=frame_zoom,
                            rotation_deg=transform_params.rotation_deg,
                            headroom_x=transform_params.headroom_x,
                            headroom_y=transform_params.headroom_y,
                            interpolation=transform_params.interpolation,
                        )
                    )
                    reframed = transform_frame(src_bgr, center, eff_tp)
                    if hdr_to_sdr_active:
                        reframed = tonemap_bgr_numpy(reframed, meta.color, use_gpu=False)
                    t1_g = time.perf_counter()
                    if use_ffmpeg_lut3d:
                        graded = reframed
                    else:
                        graded = apply_grade(reframed, grade, use_gpu=False)
                    t2_w = time.perf_counter()
                    if has_watermark and watermark_cfg is not None:
                        graded = wm_renderer.apply(graded, watermark_cfg)
                    if frame_fade_gain < 0.9999:
                        graded = cv2.convertScaleAbs(
                            graded, alpha=max(0.0, frame_fade_gain), beta=0.0
                        )
                    t3_w = time.perf_counter()
                    timing.transform_sec += t1_g - t0_x
                    timing.grade_sec += t2_w - t1_g
                    timing.watermark_sec += t3_w - t2_w
                    out_np = (
                        _bgr24_to_nv12_cpu(graded)
                        if pipe_pix_fmt == "nv12"
                        else np.ascontiguousarray(graded)
                    )
                    out_pin = None
                    done_ev = None

                if not _q_put(q_out, ("frame", out_np, out_pin, done_ev)):
                    if out_pin is not None:
                        free_out_q.put(out_pin)
                    break

            if not stop_event.is_set():
                while not stop_event.is_set():
                    try:
                        q_out.put(("eof", None, None, None), timeout=0.1)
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
            if temp_cube_path is not None:
                try:
                    temp_cube_path.unlink(missing_ok=True)
                except Exception:
                    pass
            try:
                if out_path.is_file():
                    out_path.unlink()
            except Exception:
                pass
            raise InterruptedError("Export cancelled by user")

        returncode = proc.wait()
        stderr_thread.join(timeout=5.0)
        if temp_cube_path is not None:
            try:
                temp_cube_path.unlink(missing_ok=True)
            except Exception:
                pass
        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()

        if broken_pipe or returncode != 0:
            err_msg = _format_ffmpeg_failure(
                cmd=cmd,
                returncode=returncode,
                encoder_name=encoder_name,
                stderr_text=stderr_text,
                pipe_error=pipe_write_error,
            )
            logger.error(err_msg)
            print(f"[Exporter] {err_msg}", flush=True)
            raise RuntimeError(err_msg) from pipe_write_error

        if errors:
            raise errors[0]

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
            audio_mode_used=audio_mode,
            codec_used=cfg.effective_codec().value,
        )

    def export_segments_merged(
        self,
        source_video: str | Path,
        output_path: str | Path,
        track_result: TrackResult,
        transform_params: TransformParams,
        segment_plan: SegmentPlan | None = None,
        grade_params: ColorGradeParams | None = None,
        watermark_cfg: WatermarkConfig | None = None,
        export_config: ExportConfig | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ExportResult:
        """Export merged enabled segments with strict 4-stage order and 2-frame lockstep dissolve."""
        # Fast path: 3-thread async 126fps pipeline for unedited single-segment video
        # (keeps -c:a copy when both fades are OFF; applies Stage 5 fade + afade when ON)
        if segment_plan is None or segment_plan.is_full_single_segment():
            eff_in_s = 0.0
            eff_out_s = 0.0
            if segment_plan is not None and segment_plan.has_master_fade():
                eff_in_s, eff_out_s = resolve_master_fade_durations(
                    track_result.video_meta.duration,
                    segment_plan.intro_fade_enabled,
                    segment_plan.intro_fade_sec,
                    segment_plan.outro_fade_enabled,
                    segment_plan.outro_fade_sec,
                )
            return self.export(
                source_video=source_video,
                output_path=output_path,
                track_result=track_result,
                transform_params=transform_params,
                grade_params=grade_params,
                watermark_cfg=watermark_cfg,
                export_config=export_config,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
                intro_fade_sec=eff_in_s,
                outro_fade_sec=eff_out_s,
            )

        t_start = time.perf_counter()
        cfg = export_config or ExportConfig()
        grade = grade_params or ColorGradeParams()
        wm_renderer = WatermarkRenderer()
        has_watermark = bool(watermark_cfg is not None and watermark_cfg.enabled)

        meta: VideoMetadata = track_result.video_meta
        target_fps = float(cfg.target_fps or meta.fps or 30.0)
        if target_fps <= 0.0:
            target_fps = 30.0

        q_segs, q_seams, total_out_frames = quantize_segment_plan(segment_plan, target_fps)
        if not q_segs:
            raise ValueError("No enabled segments to export.")

        total_out_dur = total_out_frames / target_fps
        eff_master_in, eff_master_out = resolve_master_fade_durations(
            total_out_dur,
            segment_plan.intro_fade_enabled,
            segment_plan.intro_fade_sec,
            segment_plan.outro_fade_enabled,
            segment_plan.outro_fade_sec,
        )
        has_master_fade = (eff_master_in > 1e-4) or (eff_master_out > 1e-4)

        def _merged_master_gain(out_idx: int) -> float:
            if not has_master_fade:
                return 1.0
            last_i = max(1, total_out_frames) - 1
            if eff_master_in > 1e-4 and out_idx <= 0:
                return 0.0
            if eff_master_out > 1e-4 and out_idx >= last_i:
                return 0.0
            g = 1.0
            if eff_master_in > 1e-4:
                t_in = out_idx / target_fps
                if t_in < eff_master_in:
                    g = min(g, max(0.0, t_in / eff_master_in))
            if eff_master_out > 1e-4:
                rem = max(0.0, (last_i - out_idx) / target_fps)
                if rem < eff_master_out:
                    g = min(g, max(0.0, rem / eff_master_out))
            return max(0.0, min(1.0, g))

        out_w = int(transform_params.output_width)
        out_h = int(transform_params.output_height)
        timing = ExportTiming()

        cuda_ok, _ = safe_cuda_available()
        effective_hw_decode = bool(cfg.use_hw_decode and cuda_ok)
        effective_gpu_pipeline = bool(cfg.use_gpu_pipeline and cuda_ok)
        effective_gpu_grade = bool(cfg.use_gpu_grade and cuda_ok)
        hdr_to_sdr_active = _effective_hdr_to_sdr(meta, cfg)
        out_color = _effective_output_color(meta, cfg)

        gpu_renderer: GPUFrameRenderer | None = None
        out_pin = None
        pipe_pix_fmt = "bgr24"
        if effective_gpu_pipeline:
            try:
                import torch

                gpu_renderer = GPUFrameRenderer(
                    transform_params=transform_params,
                    grade_params=grade,
                    watermark_cfg=watermark_cfg,
                    color_meta=meta.color,
                    out_color_meta=out_color,
                    hdr_to_sdr=hdr_to_sdr_active,
                    apply_grade_on_gpu=effective_gpu_grade,
                    use_fp16_lut=True,
                    profile_gpu_events=False,
                )
                timing.render_backend = "torch_cuda"
                probe_enc, _, probe_pix = self.resolve_encoder_spec(
                    config=cfg,
                    out_w=out_w,
                    out_h=out_h,
                    target_fps=target_fps,
                    src_meta=meta,
                )
                if _should_use_nv12_pipe(
                    gpu_renderer=gpu_renderer,
                    encoder_name=probe_enc,
                    target_pix_fmt=probe_pix,
                    out_w=out_w,
                    out_h=out_h,
                    effective_gpu_grade=effective_gpu_grade,
                    grade_is_identity=grade.is_identity(),
                ):
                    pipe_pix_fmt = "nv12"
                pin_shape = (out_h * 3 // 2, out_w) if pipe_pix_fmt == "nv12" else (out_h, out_w, 3)
                out_pin = torch.empty(pin_shape, dtype=torch.uint8, pin_memory=True)
            except Exception:
                gpu_renderer = None
                out_pin = None
                pipe_pix_fmt = "bgr24"

        if gpu_renderer is None:
            timing.render_backend = "cpu_cv2_numpy"

        cmd, encoder_name, audio_mode, out_path = self.build_segmented_ffmpeg_command(
            source_video=source_video,
            output_path=output_path,
            meta=meta,
            out_w=out_w,
            out_h=out_h,
            segment_plan=segment_plan,
            config=cfg,
            input_pix_fmt=pipe_pix_fmt,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        use_audio = audio_mode != "none"

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=_PIPE_CHUNK_BYTES,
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

        source_frames_read = 0
        cfr_frames_written = 0
        frames_duplicated = 0
        broken_pipe = False
        pipe_write_error: BaseException | None = None
        cancelled = False

        def _render_graded_frame(item, last_graded):
            nonlocal source_frames_read, frames_duplicated
            _slot, _c_idx, c_pts, c_fmt, c_arr, c_w, c_h, c_rot = item
            if c_fmt == "dup" or c_arr is None:
                frames_duplicated += 1
                if last_graded is not None:
                    return last_graded
                raise RuntimeError("Duplicate frame received before initial decoded frame.")
            source_frames_read += 1
            center = self._center_for_pts(track_result, c_pts)
            frame_zoom = self._zoom_for_pts(track_result, c_pts, transform_params.zoom)

            if gpu_renderer is not None:
                t0 = time.perf_counter()
                g_t = gpu_renderer.render_graded_only(
                    c_arr,
                    c_fmt,
                    c_w,
                    c_h,
                    c_rot,
                    center,
                    zoom_override=frame_zoom,
                    as_tensor=effective_gpu_grade,
                )
                timing.transform_sec += time.perf_counter() - t0
                if not effective_gpu_grade and not grade.is_identity():
                    t_g0 = time.perf_counter()
                    g_np = apply_grade(g_t, grade, use_gpu=False)
                    timing.grade_sec += time.perf_counter() - t_g0
                    return g_np
                return g_t

            t0_x = time.perf_counter()
            src_bgr = _to_bgr24_cpu(
                c_arr, c_fmt, c_w, c_h, c_rot, color_meta=meta.color
            )
            eff_tp = (
                transform_params
                if abs(frame_zoom - transform_params.zoom) <= 1e-6
                else TransformParams(
                    output_width=transform_params.output_width,
                    output_height=transform_params.output_height,
                    zoom=frame_zoom,
                    rotation_deg=transform_params.rotation_deg,
                    headroom_x=transform_params.headroom_x,
                    headroom_y=transform_params.headroom_y,
                    interpolation=transform_params.interpolation,
                )
            )
            reframed = transform_frame(src_bgr, center, eff_tp)
            if hdr_to_sdr_active:
                reframed = tonemap_bgr_numpy(reframed, meta.color, use_gpu=False)
            t1_g = time.perf_counter()
            graded_cpu = apply_grade(reframed, grade, use_gpu=False)
            t2_g = time.perf_counter()
            timing.transform_sec += t1_g - t0_x
            timing.grade_sec += t2_g - t1_g
            return graded_cpu

        def _blend_pair(g_a, g_b, alpha: float):
            a = float(max(0.0, min(1.0, alpha)))
            if isinstance(g_a, np.ndarray) or isinstance(g_b, np.ndarray):
                arr_a = g_a if isinstance(g_a, np.ndarray) else np.round(g_a.mul(255.0)).clamp(0, 255).byte().cpu().numpy()
                arr_b = g_b if isinstance(g_b, np.ndarray) else np.round(g_b.mul(255.0)).clamp(0, 255).byte().cpu().numpy()
                return np.clip(
                    np.round(arr_a.astype(np.float32) * (1.0 - a) + arr_b.astype(np.float32) * a),
                    0.0,
                    255.0,
                ).astype(np.uint8)
            return g_a * (1.0 - a) + g_b * a

        def _apply_dip(g, dip_type: TransitionType, weight: float):
            w = float(max(0.0, min(1.0, weight)))
            if w <= 0.0:
                return g
            if isinstance(g, np.ndarray):
                if w >= 1.0 - 1e-6:
                    fill_val = 255 if dip_type == TransitionType.DIP_WHITE else 0
                    return np.full_like(g, fill_val, dtype=np.uint8)
                target = 255.0 if dip_type == TransitionType.DIP_WHITE else 0.0
                return np.clip(
                    np.round(g.astype(np.float32) * (1.0 - w) + target * w),
                    0.0,
                    255.0,
                ).astype(np.uint8)
            if w >= 1.0 - 1e-6:
                import torch

                return torch.ones_like(g) if dip_type == TransitionType.DIP_WHITE else torch.zeros_like(g)
            if dip_type == TransitionType.DIP_WHITE:
                return g * (1.0 - w) + w
            return g * (1.0 - w)

        def _emit_frame(g_frame, can_mutate: bool) -> None:
            nonlocal cfr_frames_written
            frame_fade_gain = _merged_master_gain(cfr_frames_written)
            if gpu_renderer is not None and gpu_renderer._apply_wm_on_gpu:
                out_np, (_t_x, _t_g, t_w) = gpu_renderer.apply_watermark_only(
                    g_frame,
                    out_pin=out_pin,
                    in_place=can_mutate,
                    output_format=pipe_pix_fmt,
                    async_d2h=False,
                    master_fade_gain=frame_fade_gain,
                )
                timing.watermark_sec += t_w
            else:
                t_w0 = time.perf_counter()
                if isinstance(g_frame, np.ndarray):
                    base_np = g_frame
                else:
                    base_np = np.round(g_frame.float().mul(255.0)).clamp(0, 255).byte().cpu().numpy()
                if has_watermark and watermark_cfg is not None:
                    base_np = wm_renderer.apply(base_np, watermark_cfg)
                if frame_fade_gain < 0.9999:
                    base_np = cv2.convertScaleAbs(
                        base_np, alpha=max(0.0, frame_fade_gain), beta=0.0
                    )
                out_np = (
                    _bgr24_to_nv12_cpu(base_np)
                    if pipe_pix_fmt == "nv12"
                    else np.ascontiguousarray(base_np)
                )
                timing.watermark_sec += time.perf_counter() - t_w0

            t_p0 = time.perf_counter()
            _write_pipe_frame(proc.stdin, out_np, proc)  # type: ignore[arg-type]
            timing.pipe_write_sec += time.perf_counter() - t_p0
            cfr_frames_written += 1
            if progress_callback is not None:
                progress_callback(cfr_frames_written, total_out_frames)

        cur_stream: Iterator | None = None
        next_stream: Iterator | None = None

        try:
            k = len(q_segs)
            cur_stream = _iter_segment_cfr_frames(
                source_video,
                meta,
                q_segs[0].start_sec,
                q_segs[0].frame_count,
                target_fps,
                use_hw_decode=effective_hw_decode,
                cancel_event=cancel_event,
                timing=timing,
                preserve_10bit=hdr_to_sdr_active,
            )
            cur_last_graded = None
            cur_start_slot = 0

            for seg_i in range(k):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break

                seg_spec = q_segs[seg_i]
                left_seam = q_seams[seg_i - 1] if seg_i > 0 else None
                right_seam = q_seams[seg_i] if seg_i < k - 1 else None

                body_end = seg_spec.frame_count
                if right_seam is not None and right_seam.transition_type == TransitionType.CROSS_DISSOLVE:
                    body_end = seg_spec.frame_count - right_seam.transition_frames

                # Body frames (including incoming dip head and outgoing dip tail)
                for slot in range(cur_start_slot, body_end):
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break
                    try:
                        item = next(cur_stream)  # type: ignore[arg-type]
                    except StopIteration:
                        if cur_last_graded is None:
                            break
                        g_a = cur_last_graded
                    else:
                        g_a = _render_graded_frame(item, cur_last_graded)
                        cur_last_graded = g_a

                    g_out = g_a
                    can_mutate = False
                    if (
                        left_seam is not None
                        and left_seam.transition_type in (TransitionType.DIP_BLACK, TransitionType.DIP_WHITE)
                        and slot < left_seam.half_frames
                    ):
                        w = (left_seam.half_frames - slot) / float(left_seam.half_frames)
                        g_out = _apply_dip(g_out, left_seam.transition_type, w)
                        can_mutate = True
                    elif (
                        right_seam is not None
                        and right_seam.transition_type in (TransitionType.DIP_BLACK, TransitionType.DIP_WHITE)
                        and slot >= seg_spec.frame_count - right_seam.half_frames
                    ):
                        p = slot - (seg_spec.frame_count - right_seam.half_frames)
                        w = (p + 1) / float(right_seam.half_frames)
                        g_out = _apply_dip(g_out, right_seam.transition_type, w)
                        can_mutate = True

                    _emit_frame(g_out, can_mutate=can_mutate)

                if cancelled:
                    break

                # Seam handling into next segment
                if right_seam is not None and right_seam.transition_type == TransitionType.CROSS_DISSOLVE:
                    nxt_spec = q_segs[seg_i + 1]
                    m_frames = right_seam.transition_frames
                    next_stream = _iter_segment_cfr_frames(
                        source_video,
                        meta,
                        nxt_spec.start_sec,
                        nxt_spec.frame_count,
                        target_fps,
                        use_hw_decode=effective_hw_decode,
                        cancel_event=cancel_event,
                        timing=timing,
                        preserve_10bit=hdr_to_sdr_active,
                    )
                    nxt_last_graded = None
                    # 2-frame lockstep blend (strictly bounded memory for 4K60)
                    for step in range(m_frames):
                        if cancel_event is not None and cancel_event.is_set():
                            cancelled = True
                            break
                        try:
                            item_a = next(cur_stream)  # type: ignore[arg-type]
                        except StopIteration:
                            g_a = cur_last_graded
                        else:
                            g_a = _render_graded_frame(item_a, cur_last_graded)
                            cur_last_graded = g_a

                        try:
                            item_b = next(next_stream)
                        except StopIteration:
                            g_b = nxt_last_graded if nxt_last_graded is not None else g_a
                        else:
                            g_b = _render_graded_frame(item_b, nxt_last_graded)
                            nxt_last_graded = g_b

                        if g_a is None and g_b is None:
                            continue
                        if g_a is None:
                            g_blend = g_b
                        elif g_b is None:
                            g_blend = g_a
                        else:
                            alpha = (step + 1) / float(m_frames + 1)
                            g_blend = _blend_pair(g_a, g_b, alpha)
                        _emit_frame(g_blend, can_mutate=True)

                    try:
                        cur_stream.close()  # type: ignore[union-attr]
                    except Exception:
                        pass
                    cur_stream = next_stream
                    next_stream = None
                    cur_last_graded = nxt_last_graded
                    cur_start_slot = m_frames
                elif seg_i + 1 < k:
                    try:
                        cur_stream.close()  # type: ignore[union-attr]
                    except Exception:
                        pass
                    nxt_spec = q_segs[seg_i + 1]
                    cur_stream = _iter_segment_cfr_frames(
                        source_video,
                        meta,
                        nxt_spec.start_sec,
                        nxt_spec.frame_count,
                        target_fps,
                        use_hw_decode=effective_hw_decode,
                        cancel_event=cancel_event,
                        timing=timing,
                        preserve_10bit=hdr_to_sdr_active,
                    )
                    cur_last_graded = None
                    cur_start_slot = 0
        except InterruptedError:
            cancelled = True
        except (BrokenPipeError, OSError) as exc:
            broken_pipe = True
            pipe_write_error = exc
        finally:
            for st in (cur_stream, next_stream):
                if st is not None:
                    try:
                        st.close()  # type: ignore[union-attr]
                    except Exception:
                        pass
            try:
                proc.stdin.close()
            except Exception:
                pass

        if cancelled or (cancel_event is not None and cancel_event.is_set()):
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

        if broken_pipe or returncode != 0:
            err_msg = _format_ffmpeg_failure(
                cmd=cmd,
                returncode=returncode,
                encoder_name=encoder_name,
                stderr_text=stderr_text,
                pipe_error=pipe_write_error,
            )
            logger.error(err_msg)
            print(f"[Exporter] {err_msg}", flush=True)
            try:
                if out_path.is_file():
                    out_path.unlink()
            except Exception:
                pass
            raise RuntimeError(err_msg) from pipe_write_error

        elapsed = time.perf_counter() - t_start
        timing.total_sec = elapsed
        unique_written = max(0, cfr_frames_written - frames_duplicated)
        frames_dropped = max(0, source_frames_read - unique_written)

        if cfg.verbose:
            eff_fps = cfr_frames_written / max(1e-6, elapsed)
            print(
                f"[Exporter] Merged {len(q_segs)} segments ({segment_plan.transition_type.value}) | "
                f"decode={timing.decode_backend or 'none'} | render={timing.render_backend} | "
                f"encoder={encoder_name} | audio={audio_mode} | "
                f"{cfr_frames_written} frames @ {eff_fps:.1f} fps ({elapsed:.2f}s)",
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
            audio_mode_used=audio_mode,
            codec_used=cfg.effective_codec().value,
        )

    def export_segments_batch(
        self,
        source_video: str | Path,
        output_dir: str | Path,
        track_result: TrackResult,
        transform_params: TransformParams,
        segment_plan: SegmentPlan,
        grade_params: ColorGradeParams | None = None,
        watermark_cfg: WatermarkConfig | None = None,
        export_config: ExportConfig | None = None,
        progress_callback: Callable[[int, int, int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> BatchExportResult:
        """Export each enabled segment as a standalone sanitized file with weighted progress."""
        t_start = time.perf_counter()
        cfg = export_config or ExportConfig()
        enabled = segment_plan.enabled_segments()
        if not enabled:
            raise ValueError("No enabled segments to export.")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        src_stem = Path(source_video).stem
        ext = cfg.container_extension()

        meta = track_result.video_meta
        target_fps = float(cfg.target_fps or meta.fps or 30.0)
        if target_fps <= 0.0:
            target_fps = 30.0

        seg_frames = [max(1, int(round(s.duration_sec * target_fps))) for s in enabled]
        total_frames = max(1, sum(seg_frames))
        completed_before = 0
        results: list[ExportResult] = []
        n_segs = len(enabled)

        for i, seg in enumerate(enabled):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Export cancelled by user")

            idx_1 = i + 1
            fname = build_segment_output_filename(src_stem, idx_1, n_segs, seg.label, ext)
            seg_out_path = out_dir / fname
            this_total = seg_frames[i]

            if segment_plan.is_full_single_segment():
                sub_plan: SegmentPlan | None = segment_plan
            else:
                sub_plan = SegmentPlan(
                    duration_sec=segment_plan.duration_sec,
                    segments=[
                        VideoSegment(
                            seg_id=seg.seg_id,
                            start_sec=seg.start_sec,
                            end_sec=seg.end_sec,
                            enabled=True,
                            label=seg.label,
                        )
                    ],
                    transition_type=TransitionType.HARD_CUT,
                    export_mode=ExportMode.MERGE,
                    intro_fade_enabled=segment_plan.intro_fade_enabled,
                    intro_fade_sec=segment_plan.intro_fade_sec,
                    outro_fade_enabled=segment_plan.outro_fade_enabled,
                    outro_fade_sec=segment_plan.outro_fade_sec,
                )

            def _seg_prog(done: int, _seg_tot: int, _base=completed_before, _cap=this_total, _idx=idx_1, _fn=fname) -> None:
                if progress_callback is not None:
                    overall_done = min(total_frames, _base + min(done, _cap))
                    progress_callback(overall_done, total_frames, _idx, n_segs, _fn)

            try:
                res = self.export_segments_merged(
                    source_video=source_video,
                    output_path=seg_out_path,
                    track_result=track_result,
                    transform_params=transform_params,
                    segment_plan=sub_plan,
                    grade_params=grade_params,
                    watermark_cfg=watermark_cfg,
                    export_config=cfg,
                    progress_callback=_seg_prog,
                    cancel_event=cancel_event,
                )
            except InterruptedError:
                try:
                    seg_out_path.unlink(missing_ok=True)
                except Exception:
                    pass
                raise

            results.append(res)
            completed_before += this_total

        total_elapsed = time.perf_counter() - t_start
        return BatchExportResult(
            output_dir=str(out_dir.resolve()),
            results=results,
            total_segments=n_segs,
            total_duration_sec=sum(r.duration_sec for r in results),
            total_elapsed_sec=total_elapsed,
            encoder_used=results[0].encoder_used if results else "",
            audio_mode_used=results[0].audio_mode_used if results else "none",
        )
