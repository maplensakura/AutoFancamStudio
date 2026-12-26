"""VFR-safe video reading and metadata inspection using PyAV."""

from __future__ import annotations

import json
import math
import queue
import struct
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import av
import cv2
import numpy as np

from .env_check import find_ffmpeg, find_ffprobe, probe_opencl_tonemap_device
from .hdr_tonemap import build_ffmpeg_hdr_tonemap_vf, tonemap_bgr_numpy
from .paths import subprocess_no_window_kwargs


_PRIMARIES_MAP = {
    1: "bt709",
    4: "bt470m",
    5: "bt470bg",
    6: "smpte170m",
    7: "smpte240m",
    8: "film",
    9: "bt2020",
    10: "smpte428",
    11: "smpte431",
    12: "smpte432",
    "bt709": "bt709",
    "bt470m": "bt470m",
    "bt470bg": "bt470bg",
    "smpte170m": "smpte170m",
    "smpte240m": "smpte240m",
    "film": "film",
    "bt2020": "bt2020",
    "smpte428": "smpte428",
    "smpte431": "smpte431",
    "smpte432": "smpte432",
}

_TRC_MAP = {
    1: "bt709",
    4: "gamma22",
    5: "gamma28",
    6: "smpte170m",
    7: "smpte240m",
    8: "linear",
    11: "iec61966-2-4",
    12: "bt1361e",
    13: "iec61966-2-1",
    14: "bt2020-10",
    15: "bt2020-12",
    16: "smpte2084",
    18: "arib-std-b67",
    "bt709": "bt709",
    "gamma22": "gamma22",
    "gamma28": "gamma28",
    "smpte170m": "smpte170m",
    "smpte240m": "smpte240m",
    "linear": "linear",
    "iec61966-2-4": "iec61966-2-4",
    "bt1361e": "bt1361e",
    "iec61966_2_1": "iec61966-2-1",
    "iec61966-2-1": "iec61966-2-1",
    "bt2020_10bit": "bt2020-10",
    "bt2020-10": "bt2020-10",
    "bt2020_12bit": "bt2020-12",
    "bt2020-12": "bt2020-12",
    "smpte2084": "smpte2084",
    "arib-std-b67": "arib-std-b67",
    "arib_std_b67": "arib-std-b67",
}

_COLORSPACE_MAP = {
    0: "rgb",
    1: "bt709",
    4: "fcc",
    5: "bt470bg",
    6: "smpte170m",
    7: "smpte240m",
    9: "bt2020nc",
    10: "bt2020c",
    "gbr": "rgb",
    "rgb": "rgb",
    "bt709": "bt709",
    "fcc": "fcc",
    "bt470bg": "bt470bg",
    "smpte170m": "smpte170m",
    "smpte240m": "smpte240m",
    "bt2020nc": "bt2020nc",
    "bt2020_ncl": "bt2020nc",
    "bt2020c": "bt2020c",
    "bt2020_cl": "bt2020c",
}

_RANGE_MAP = {
    0: None,
    1: "tv",
    2: "pc",
    "mpeg": "tv",
    "tv": "tv",
    "limited": "tv",
    "jpeg": "pc",
    "pc": "pc",
    "full": "pc",
}


def _normalize_color_attr(raw: object, table: dict[object, str | None]) -> str | None:
    if raw is None:
        return None
    if hasattr(raw, "value"):
        val = raw.value
        if val in table:
            return table[val]
    if hasattr(raw, "name"):
        name = str(raw.name).lower()
        if name in table:
            return table[name]
    if raw in table:
        return table[raw]
    key = str(raw).strip().lower()
    if key in ("reserved", "unspecified", "unknown", "none", "0", "2"):
        return None
    return table.get(key)


@dataclass
class ColorMetadata:
    """Normalized source color space metadata."""

    primaries: str | None = None
    trc: str | None = None
    colorspace: str | None = None
    color_range: str | None = None

    def hdr_format(self) -> str | None:
        """Return 'pq' for SMPTE ST 2084, 'hlg' for ARIB STD-B67, or None for SDR."""
        if self.trc == "smpte2084":
            return "pq"
        if self.trc == "arib-std-b67":
            return "hlg"
        return None

    def is_hdr(self) -> bool:
        """Return True strictly for PQ/HLG HDR transfer curves (not plain BT.2020 SDR)."""
        return self.hdr_format() is not None

    @classmethod
    def sdr_bt709(cls, color_range: str | None = "tv") -> ColorMetadata:
        """Return canonical Rec.709 SDR metadata (used after HDR -> SDR tone-mapping)."""
        return cls(
            primaries="bt709",
            trc="bt709",
            colorspace="bt709",
            color_range=color_range or "tv",
        )

    def _resolved_tags(self, default_bt709: bool = True) -> tuple[str | None, str | None, str | None, str | None]:
        primaries = self.primaries or ("bt709" if default_bt709 else None)
        trc = self.trc or ("bt709" if default_bt709 else None)
        colorspace = self.colorspace or ("bt709" if default_bt709 else None)
        # Export targets YUV pixel formats; 'rgb' is invalid in setparams and mismatched after RGB->YUV scale
        if colorspace == "rgb":
            colorspace = "bt709"
        color_range = self.color_range or ("tv" if default_bt709 else None)
        return primaries, trc, colorspace, color_range

    def to_ffmpeg_args(self, default_bt709: bool = True) -> list[str]:
        """Build FFmpeg CLI color tags preserving source metadata or defaulting to Rec.709."""
        primaries, trc, colorspace, color_range = self._resolved_tags(default_bt709=default_bt709)

        args: list[str] = []
        if primaries:
            args.extend(["-color_primaries", primaries])
        if trc:
            args.extend(["-color_trc", trc])
        if colorspace:
            args.extend(["-colorspace", colorspace])
        if color_range:
            args.extend(["-color_range", color_range])
        return args

    def to_ffmpeg_filter(self, pix_fmt: str, default_bt709: bool = True) -> str:
        """Build an FFmpeg -vf filter chain for accurate RGB->YUV matrix & color tags."""
        primaries, trc, colorspace, color_range = self._resolved_tags(default_bt709=True)
        assert primaries and trc and colorspace and color_range

        matrix_map = {
            "bt709": "bt709",
            "smpte170m": "bt601",
            "bt470bg": "bt601",
            "fcc": "fcc",
            "bt2020nc": "bt2020",
            "bt2020c": "bt2020",
        }
        out_matrix = matrix_map.get(colorspace, "bt709")
        return (
            f"scale=out_color_matrix={out_matrix}:out_range={color_range},"
            f"format={pix_fmt},"
            f"setparams=color_primaries={primaries}:color_trc={trc}:"
            f"colorspace={colorspace}:range={color_range}"
        )

    def to_ffmpeg_setparams_filter(self, default_bt709: bool = True) -> str:
        """Build metadata-only setparams filter for pre-converted NV12 streams (zero swscale)."""
        primaries, trc, colorspace, color_range = self._resolved_tags(default_bt709=default_bt709)
        assert primaries and trc and colorspace and color_range
        return (
            f"setparams=color_primaries={primaries}:color_trc={trc}:"
            f"colorspace={colorspace}:range={color_range}"
        )


_HIGH_BIT_DEPTH_TOKENS: tuple[str, ...] = (
    "p010",
    "p210",
    "p410",
    "10le",
    "10be",
    "p10",
    "12le",
    "12be",
    "p12",
    "p012",
    "16le",
    "16be",
    "p16",
    "48le",
    "48be",
)

# Pixel formats and codecs unsupported by mainstream NVIDIA NVDEC (e.g. Turing/Ampere/Ada 10-bit 4:2:2)
_CUDA_UNSUPPORTED_PIX_FMT_TOKENS: tuple[str, ...] = (
    "422",
    "444",
    "p210",
    "p410",
    "p212",
    "p412",
    "p216",
    "p416",
    "gbr",
    "rgb",
    "bgr",
    "rgba",
    "bgra",
    "xyz",
    "12le",
    "12be",
    "16le",
    "16be",
)

_CUDA_UNSUPPORTED_CODECS: tuple[str, ...] = (
    "prores",
    "dnxhd",
    "dnxhr",
    "cfhd",
    "ffv1",
    "utvideo",
    "rawvideo",
    "v210",
    "r210",
)


@dataclass
class VideoMetadata:
    """Video stream metadata including post-rotation display size and audio info."""

    path: str
    width: int
    height: int
    coded_width: int
    coded_height: int
    rotation: int
    fps: float
    duration: float
    frame_count_estimate: int
    time_base: float
    color: ColorMetadata = field(default_factory=ColorMetadata)
    has_audio: bool = False
    audio_codec: str | None = None
    audio_sample_rate: int | None = None
    audio_channels: int | None = None
    pix_fmt: str | None = None
    is_vfr_suspected: bool = False
    video_bitrate_bps: int | None = None
    audio_bitrate_bps: int | None = None
    container_bitrate_bps: int | None = None
    file_size_bytes: int | None = None
    video_codec: str | None = None
    video_start_time: float = 0.0
    audio_start_time: float = 0.0

    def is_10bit_source(self) -> bool:
        """Return True if the source stream is 10-bit or higher (avoids 'yuv410p' false positive)."""
        pf = (self.pix_fmt or "").strip().lower()
        if pf:
            return any(tok in pf for tok in _HIGH_BIT_DEPTH_TOKENS)
        return self.color.trc in ("smpte2084", "arib-std-b67", "bt2020-10", "bt2020-12")

    def is_hdr_source(self) -> bool:
        """Return True when the source video uses PQ (SMPTE 2084) or HLG (ARIB STD-B67)."""
        return self.color.is_hdr()

    def supports_cuda_hwdecode(self) -> bool:
        """Return False for 4:2:2/4:4:4/ProRes/12-bit+ streams where NVDEC hangs or fails."""
        pf = (self.pix_fmt or "").strip().lower()
        if pf and any(tok in pf for tok in _CUDA_UNSUPPORTED_PIX_FMT_TOKENS):
            return False
        codec = (self.video_codec or "").strip().lower()
        if codec and codec in _CUDA_UNSUPPORTED_CODECS:
            return False
        return True


def _parse_positive_int(raw: Any) -> int | None:
    if raw is None:
        return None
    try:
        val = int(round(float(str(raw).strip())))
        return val if val > 0 else None
    except Exception:
        return None


def _parse_finite_float(raw: Any) -> float | None:
    if raw is None:
        return None
    try:
        val = float(str(raw).strip())
        return val if math.isfinite(val) else None
    except Exception:
        return None


def probe_media_with_ffprobe(
    path: str | Path, ffmpeg_path: str | None = None
) -> dict[str, Any]:
    """Inspect video/audio bitrates and color tags using ffprobe JSON output."""
    ffprobe = find_ffprobe(ffmpeg_path)
    if not ffprobe:
        return {}
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
            **subprocess_no_window_kwargs(),
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {}
        data = json.loads(proc.stdout)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@dataclass
class VideoFrameData:
    """Single decoded video frame with exact presentation timestamp."""

    index: int
    pts: float
    dts: float | None
    bgr: np.ndarray | None


def _normalize_rotation(angle: float | int | str | None) -> int:
    if angle is None:
        return 0
    try:
        deg = int(round(float(angle))) % 360
    except Exception:
        return 0
    if deg in (90, 180, 270):
        return deg
    if deg == 0:
        return 0
    # Snap to nearest 90-degree step
    return int(round(deg / 90.0) * 90) % 360


def _rotation_from_displaymatrix_bytes(raw: bytes | bytearray | memoryview) -> int | None:
    """Decode clockwise display rotation (0/90/180/270) from a 36-byte int32[9] FFmpeg display matrix."""
    try:
        buf = bytes(raw)
        if len(buf) < 36:
            return None
        m0, m1, _m2, _m3, _m4, _m5, _m6, _m7, _m8 = struct.unpack("<9i", buf[:36])
        if math.hypot(float(m0), float(m1)) < 1e-3:
            return None
        # FFmpeg displaymatrix rotation is CCW = -atan2(m1, m0), so CW = +atan2(m1, m0)
        cw_deg = math.degrees(math.atan2(float(m1), float(m0)))
        return _normalize_rotation(cw_deg)
    except Exception:
        return None


def _extract_rotation_from_ffprobe(ffp_video: dict[str, Any] | None) -> int | None:
    """Extract clockwise display rotation from ffprobe side_data_list or legacy rotate tag."""
    if not isinstance(ffp_video, dict):
        return None
    side_list = ffp_video.get("side_data_list")
    if isinstance(side_list, list):
        for entry in side_list:
            if not isinstance(entry, dict):
                continue
            sd_type = str(entry.get("side_data_type") or "").lower()
            if "display matrix" in sd_type or "displaymatrix" in sd_type or "rotation" in entry:
                raw_rot = entry.get("rotation")
                rot_val = _parse_finite_float(raw_rot)
                if rot_val is not None:
                    # ffprobe Display Matrix rotation is CCW degrees -> negate for CW
                    return _normalize_rotation(-rot_val)
    tags = ffp_video.get("tags")
    if isinstance(tags, dict):
        legacy_rot = tags.get("rotate")
        if legacy_rot is not None:
            return _normalize_rotation(legacy_rot)
    return None


def _extract_rotation(
    stream: av.video.stream.VideoStream,
    first_frame: av.VideoFrame | None,
    ffp_video: dict[str, Any] | None = None,
) -> int:
    # 1. Authoritative ffprobe Display Matrix (matches FFmpeg CLI auto-rotate)
    ffp_rot = _extract_rotation_from_ffprobe(ffp_video)
    if ffp_rot is not None:
        return ffp_rot

    # 2. Legacy stream metadata 'rotate' tag (already CW degrees)
    rot = stream.metadata.get("rotate")
    if rot is not None:
        return _normalize_rotation(rot)

    # 3. PyAV stream/frame side_data (supports both attribute APIs and raw 36-byte int32[9] matrix)
    for container_obj in (stream, first_frame):
        if container_obj is None:
            continue
        side_data = getattr(container_obj, "side_data", None)
        if not side_data:
            continue
        try:
            items = side_data.items() if hasattr(side_data, "items") else enumerate(side_data)
            for key, val in items:
                key_str = str(key).lower()
                type_str = str(getattr(val, "type", "")).lower()
                is_dm = "displaymatrix" in key_str or "displaymatrix" in type_str
                if is_dm or "rotation" in key_str:
                    for attr in ("rotation", "angle"):
                        attr_val = getattr(val, attr, None)
                        if attr_val is not None:
                            num = _parse_finite_float(attr_val)
                            if num is not None:
                                return _normalize_rotation(-num if is_dm else num)
                    if is_dm:
                        dm_rot = _rotation_from_displaymatrix_bytes(val)
                        if dm_rot is not None:
                            return dm_rot
        except Exception:
            pass

    return 0


def _apply_rotation(bgr: np.ndarray, rotation: int) -> np.ndarray:
    if rotation == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if rotation == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if rotation == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


def _downscale_proxy(bgr: np.ndarray, proxy_max_dim: int | None) -> np.ndarray:
    if not proxy_max_dim or proxy_max_dim <= 0:
        return bgr
    h, w = bgr.shape[:2]
    max_dim = max(w, h)
    if max_dim <= proxy_max_dim:
        return bgr
    scale = proxy_max_dim / float(max_dim)
    new_w = max(2, int(round(w * scale)))
    new_h = max(2, int(round(h * scale)))
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


class VideoReader:
    """VFR-safe PyAV video reader with accurate PTS timestamps and rotation handling."""

    def __init__(
        self,
        path: str | Path,
        precomputed_meta: VideoMetadata | None = None,
        hdr_tonemap: bool = True,
    ) -> None:
        self.path = str(Path(path))
        self._container: av.container.InputContainer | None = None
        self._stream: av.video.stream.VideoStream | None = None
        self._meta: VideoMetadata | None = precomputed_meta
        self.hdr_tonemap: bool = bool(hdr_tonemap)
        self._scrub_iter: Iterator[av.VideoFrame] | None = None
        self._scrub_last_pts: float | None = None
        self._open()

    def _open(self) -> None:
        self._container = av.open(self.path)
        if not self._container.streams.video:
            raise ValueError(f"No video stream found in: {self.path}")
        self._stream = self._container.streams.video[0]
        # Enable multi-threaded decoding for high-res sources
        self._stream.thread_type = "AUTO"
        self._scrub_iter = None
        self._scrub_last_pts = None

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        self._scrub_iter = None
        self._scrub_last_pts = None
        if self._container is not None:
            try:
                self._container.close()
            except Exception:
                pass
            self._container = None
            self._stream = None

    @property
    def metadata(self) -> VideoMetadata:
        if self._meta is None:
            self._meta = self._inspect_metadata()
        return self._meta

    @classmethod
    def probe(cls, path: str | Path) -> VideoMetadata:
        """Probe video and audio metadata without keeping the container open."""
        with cls(path) as reader:
            return reader.metadata

    def _inspect_metadata(self) -> VideoMetadata:
        assert self._container is not None and self._stream is not None
        s = self._stream
        cc = s.codec_context

        coded_w = int(cc.width or s.width or 0)
        coded_h = int(cc.height or s.height or 0)
        time_base = float(s.time_base) if s.time_base else (1.0 / 1000.0)

        avg_rate = float(s.average_rate) if s.average_rate else 0.0
        guessed_rate = float(s.guessed_rate) if getattr(s, "guessed_rate", None) else 0.0
        base_rate = float(s.base_rate) if getattr(s, "base_rate", None) else 0.0
        fps = avg_rate or guessed_rate or base_rate or 30.0
        is_vfr = bool(
            avg_rate > 0 and guessed_rate > 0 and abs(avg_rate - guessed_rate) / max(avg_rate, 1e-6) > 0.02
        )

        duration = 0.0
        if s.duration is not None and s.time_base is not None:
            duration = float(s.duration * s.time_base)
        elif self._container.duration is not None:
            duration = float(self._container.duration / av.time_base)

        # Decode first frame to inspect frame-level color tags and side_data rotation
        first_frame: av.VideoFrame | None = None
        try:
            self._container.seek(0, any_frame=False, backward=True)
            for frame in self._container.decode(s):
                first_frame = frame
                break
        except Exception:
            first_frame = None
        finally:
            try:
                self._container.seek(0, any_frame=False, backward=True)
            except Exception:
                pass

        ffp_data = probe_media_with_ffprobe(self.path)
        ffp_streams = ffp_data.get("streams") or []
        ffp_format = ffp_data.get("format") or {}
        ffp_video = next(
            (st for st in ffp_streams if isinstance(st, dict) and st.get("codec_type") == "video"),
            {},
        )
        ffp_audio = next(
            (st for st in ffp_streams if isinstance(st, dict) and st.get("codec_type") == "audio"),
            {},
        )

        rotation = _extract_rotation(s, first_frame, ffp_video=ffp_video)
        if rotation in (90, 270):
            disp_w, disp_h = coded_h, coded_w
        else:
            disp_w, disp_h = coded_w, coded_h

        primaries = (
            _normalize_color_attr(ffp_video.get("color_primaries"), _PRIMARIES_MAP)
            or _normalize_color_attr(
                getattr(first_frame, "color_primaries", None) if first_frame else None,
                _PRIMARIES_MAP,
            )
            or _normalize_color_attr(getattr(cc, "color_primaries", None), _PRIMARIES_MAP)
        )

        trc = (
            _normalize_color_attr(ffp_video.get("color_transfer"), _TRC_MAP)
            or _normalize_color_attr(
                getattr(first_frame, "color_trc", None) if first_frame else None, _TRC_MAP
            )
            or _normalize_color_attr(getattr(cc, "color_trc", None), _TRC_MAP)
        )

        colorspace = (
            _normalize_color_attr(ffp_video.get("color_space"), _COLORSPACE_MAP)
            or _normalize_color_attr(
                getattr(first_frame, "colorspace", None) if first_frame else None,
                _COLORSPACE_MAP,
            )
            or _normalize_color_attr(getattr(cc, "colorspace", None), _COLORSPACE_MAP)
        )

        color_range = (
            _normalize_color_attr(ffp_video.get("color_range"), _RANGE_MAP)
            or _normalize_color_attr(
                getattr(first_frame, "color_range", None) if first_frame else None, _RANGE_MAP
            )
            or _normalize_color_attr(getattr(cc, "color_range", None), _RANGE_MAP)
        )

        frame_count_est = int(s.frames or 0)
        if frame_count_est <= 0 and duration > 0 and fps > 0:
            frame_count_est = max(1, int(round(duration * fps)))

        has_audio = len(self._container.streams.audio) > 0
        audio_codec = None
        audio_sr = None
        audio_ch = None
        audio_bitrate_bps = None
        if has_audio:
            ast = self._container.streams.audio[0]
            acc = ast.codec_context
            audio_codec = ffp_audio.get("codec_name") or getattr(acc, "name", None)
            audio_sr = _parse_positive_int(ffp_audio.get("sample_rate")) or getattr(
                acc, "sample_rate", None
            )
            audio_ch = _parse_positive_int(ffp_audio.get("channels")) or getattr(
                acc, "channels", None
            )
            audio_bitrate_bps = _parse_positive_int(
                ffp_audio.get("bit_rate")
            ) or _parse_positive_int(getattr(acc, "bit_rate", None))

        file_size_bytes = _parse_positive_int(ffp_format.get("size"))
        if file_size_bytes is None:
            try:
                st_size = Path(self.path).stat().st_size
                file_size_bytes = int(st_size) if st_size > 0 else None
            except Exception:
                file_size_bytes = None

        container_bitrate_bps = _parse_positive_int(
            ffp_format.get("bit_rate")
        ) or _parse_positive_int(getattr(self._container, "bit_rate", None))

        video_bitrate_bps = _parse_positive_int(
            ffp_video.get("bit_rate")
        ) or _parse_positive_int(getattr(cc, "bit_rate", None))
        if video_bitrate_bps is None:
            est_audio = audio_bitrate_bps or (192_000 if has_audio else 0)
            if container_bitrate_bps is not None:
                video_bitrate_bps = max(
                    int(container_bitrate_bps * 0.5), container_bitrate_bps - est_audio
                )
            elif file_size_bytes is not None and duration > 0.1:
                gross = int((file_size_bytes * 8.0) / duration)
                video_bitrate_bps = max(100_000, gross - est_audio)

        video_start_time = _parse_finite_float(ffp_video.get("start_time"))
        if video_start_time is None:
            if s.start_time is not None and s.time_base is not None:
                video_start_time = float(s.start_time * s.time_base)
            else:
                video_start_time = 0.0

        audio_start_time = _parse_finite_float(ffp_audio.get("start_time")) if has_audio else 0.0
        if has_audio and audio_start_time is None:
            ast0 = self._container.streams.audio[0]
            if ast0.start_time is not None and ast0.time_base is not None:
                audio_start_time = float(ast0.start_time * ast0.time_base)
            else:
                audio_start_time = 0.0
        if audio_start_time is None:
            audio_start_time = 0.0

        return VideoMetadata(
            path=self.path,
            width=disp_w,
            height=disp_h,
            coded_width=coded_w,
            coded_height=coded_h,
            rotation=rotation,
            fps=fps,
            duration=duration,
            frame_count_estimate=frame_count_est,
            time_base=time_base,
            color=ColorMetadata(
                primaries=primaries,
                trc=trc,
                colorspace=colorspace,
                color_range=color_range,
            ),
            has_audio=has_audio,
            audio_codec=audio_codec,
            audio_sample_rate=audio_sr,
            audio_channels=audio_ch,
            pix_fmt=ffp_video.get("pix_fmt") or getattr(cc, "pix_fmt", None),
            is_vfr_suspected=is_vfr,
            video_bitrate_bps=video_bitrate_bps,
            audio_bitrate_bps=audio_bitrate_bps,
            container_bitrate_bps=container_bitrate_bps,
            file_size_bytes=file_size_bytes,
            video_codec=ffp_video.get("codec_name") or getattr(cc, "name", None),
            video_start_time=float(video_start_time),
            audio_start_time=float(audio_start_time),
        )

    def _frame_pts(self, frame: av.VideoFrame, fallback_index: int) -> float:
        assert self._stream is not None
        if frame.pts is not None and self._stream.time_base is not None:
            return float(frame.pts * self._stream.time_base)
        if frame.time is not None:
            return float(frame.time)
        fps = self.metadata.fps or 30.0
        return fallback_index / fps

    def _frame_dts(self, frame: av.VideoFrame) -> float | None:
        assert self._stream is not None
        if frame.dts is not None and self._stream.time_base is not None:
            return float(frame.dts * self._stream.time_base)
        return None

    def _to_bgr(self, frame: av.VideoFrame, proxy_max_dim: int | None) -> np.ndarray:
        meta = self.metadata
        if self.hdr_tonemap and meta.is_hdr_source():
            # Preserve 10-bit shadow precision via bgr48le, downscale first, then tone-map to SDR BT.709
            bgr16 = frame.to_ndarray(format="bgr48le")
            bgr16 = _apply_rotation(bgr16, meta.rotation)
            bgr16 = _downscale_proxy(bgr16, proxy_max_dim)
            bgr = tonemap_bgr_numpy(bgr16, meta.color, use_gpu=True)
            return np.ascontiguousarray(bgr)
        bgr = frame.to_ndarray(format="bgr24")
        bgr = _apply_rotation(bgr, meta.rotation)
        bgr = _downscale_proxy(bgr, proxy_max_dim)
        return np.ascontiguousarray(bgr)

    def iter_frames(
        self,
        start_time: float = 0.0,
        end_time: float | None = None,
        proxy_max_dim: int | None = None,
        decode_stride: int = 1,
    ) -> Iterator[VideoFrameData]:
        """Iterate decoded frames in PTS order; skip BGR conversion when strided."""
        stride = max(1, int(decode_stride))
        meta = self.metadata

        # Reopen container cleanly on start_time <= 0 to avoid multi-threaded seek stalls
        self._scrub_iter = None
        self._scrub_last_pts = None
        if start_time <= 0.0:
            self.close()
            self._open()
        elif self._container is None or self._stream is None:
            self._open()
        assert self._container is not None and self._stream is not None
        if start_time > 0.0 and self._stream.time_base is not None:
            seek_pts = max(0, int(max(0.0, start_time - 0.5) / float(self._stream.time_base)))
            self._container.seek(seek_pts, stream=self._stream, backward=True, any_frame=False)

        idx = 0
        for frame in self._container.decode(self._stream):
            pts = self._frame_pts(frame, idx)
            if pts + 1e-5 < start_time:
                continue
            if end_time is not None and pts > end_time + 1e-5:
                break
            bgr = (
                self._to_bgr(frame, proxy_max_dim)
                if (stride <= 1 or (idx % stride == 0))
                else None
            )
            yield VideoFrameData(
                index=idx,
                pts=pts,
                dts=self._frame_dts(frame),
                bgr=bgr,
            )
            idx += 1

    def read_frame_at_time(
        self,
        target_time: float,
        proxy_max_dim: int | None = None,
        seek_back_margin: float = 1.0,
        allow_sequential: bool = False,
    ) -> VideoFrameData | None:
        """Seek near target_time and decode forward to return the closest VFR-safe frame."""
        if self._container is None or self._stream is None:
            self._open()
        assert self._container is not None and self._stream is not None

        meta = self.metadata
        target_time = max(0.0, min(target_time, max(0.0, meta.duration)))
        tb = float(self._stream.time_base) if self._stream.time_base else meta.time_base
        fps = meta.fps if meta.fps and meta.fps > 1e-3 else 30.0
        margin = max(0.0, float(seek_back_margin))

        best_frame: av.VideoFrame | None = None
        best_pts = 0.0
        best_diff = float("inf")

        # Fast-path: when scrubbing forward within a short window, continue decoding without re-seeking
        use_seq = bool(
            allow_sequential
            and self._scrub_iter is not None
            and self._scrub_last_pts is not None
            and (1e-4 < (target_time - self._scrub_last_pts) <= 0.60)
        )

        if use_seq:
            assert self._scrub_iter is not None
            last_pts = float(self._scrub_last_pts or 0.0)
            reached_eof = True
            try:
                for i, frame in enumerate(self._scrub_iter):
                    pts = self._frame_pts(frame, i)
                    last_pts = pts
                    diff = abs(pts - target_time)
                    if diff < best_diff:
                        best_diff = diff
                        best_frame = frame
                        best_pts = pts
                    if pts >= target_time and best_frame is not None:
                        reached_eof = False
                        break
                if reached_eof:
                    self._scrub_iter = None
                    self._scrub_last_pts = None
                else:
                    self._scrub_last_pts = last_pts
            except Exception:
                best_frame = None
                self._scrub_iter = None
                self._scrub_last_pts = None

        if best_frame is None:
            def _seek_and_scan(
                back_margin: float,
            ) -> tuple[av.VideoFrame | None, float, float, float, bool]:
                if self._container is None or self._stream is None:
                    self._open()
                assert self._container is not None and self._stream is not None
                seek_sec = max(0.0, target_time - back_margin)
                try:
                    if seek_sec > 0.0 and tb > 0:
                        self._container.seek(
                            int(seek_sec / tb), stream=self._stream, backward=True, any_frame=False
                        )
                    else:
                        self._container.seek(0, any_frame=False, backward=True)
                except Exception:
                    try:
                        self._container.seek(0, any_frame=False, backward=True)
                    except Exception:
                        self._scrub_iter = None
                        self._scrub_last_pts = None
                        return None, 0.0, float("inf"), -1.0, True

                b_frame: av.VideoFrame | None = None
                b_pts = 0.0
                b_diff = float("inf")
                first_pts = -1.0
                last_pts_local = 0.0
                reached_eof = True
                failed = False
                try:
                    dec_iter = self._container.decode(self._stream)
                    self._scrub_iter = dec_iter
                    for i, frame in enumerate(dec_iter):
                        pts = self._frame_pts(frame, i)
                        if i == 0:
                            first_pts = pts
                        last_pts_local = pts
                        diff = abs(pts - target_time)
                        if diff < b_diff:
                            b_diff = diff
                            b_frame = frame
                            b_pts = pts
                        if pts >= target_time and b_frame is not None:
                            reached_eof = False
                            break
                except Exception:
                    failed = True
                    reached_eof = True
                if reached_eof or b_frame is None:
                    self._scrub_iter = None
                    self._scrub_last_pts = None
                else:
                    self._scrub_last_pts = last_pts_local
                return b_frame, b_pts, b_diff, first_pts, failed

            best_frame, best_pts, best_diff, first_pts, decode_failed = _seek_and_scan(margin)
            # Safety fallback for VFR/edit-list streams or EOF-drained containers
            need_retry = (
                decode_failed
                or best_frame is None
                or (
                    margin < 0.25
                    and target_time > 0.05
                    and first_pts > target_time + max(0.05, 1.5 / fps)
                )
            )
            if need_retry:
                retry_margin = max(margin, 0.8)
                if decode_failed or best_frame is None:
                    # Reopen container cleanly to recover from PyAV EOF-drained decoder state
                    self.close()
                    self._open()
                best_frame, best_pts, best_diff, _, _ = _seek_and_scan(retry_margin)

        if best_frame is None:
            self._scrub_iter = None
            self._scrub_last_pts = None
            return None

        if not allow_sequential:
            self._scrub_iter = None
            self._scrub_last_pts = None

        return VideoFrameData(
            index=0,
            pts=best_pts,
            dts=self._frame_dts(best_frame),
            bgr=self._to_bgr(best_frame, proxy_max_dim),
        )


def compute_proxy_size(
    width: int, height: int, proxy_max_dim: int | None
) -> tuple[int, int]:
    """Compute even-aligned proxy (width, height) bounded by proxy_max_dim."""
    w = max(2, int(width))
    h = max(2, int(height))
    if not proxy_max_dim or proxy_max_dim <= 0 or max(w, h) <= proxy_max_dim:
        return (max(2, w - (w % 2)), max(2, h - (h % 2)))
    scale = proxy_max_dim / float(max(w, h))
    new_w = max(2, int(round(w * scale)))
    new_h = max(2, int(round(h * scale)))
    new_w = max(2, new_w - (new_w % 2))
    new_h = max(2, new_h - (new_h % 2))
    return (new_w, new_h)


def _demux_frame_pts(
    path: str | Path, start_time: float = 0.0, end_time: float | None = None
) -> list[float]:
    """Collect sorted video frame PTS timestamps by demuxing packets without decoding."""
    pts_list: list[float] = []
    with av.open(str(path)) as container:
        if not container.streams.video:
            return pts_list
        stream = container.streams.video[0]
        tb = float(stream.time_base) if stream.time_base else (1.0 / 1000.0)
        for pkt in container.demux(stream):
            if pkt.pts is None:
                continue
            pts = float(pkt.pts * tb)
            if pts + 1e-5 < start_time:
                continue
            if end_time is not None and pts > end_time + 1e-5:
                continue
            pts_list.append(pts)
    pts_list.sort()
    return pts_list


class FFmpegProxyReader:
    """Hardware-accelerated FFmpeg subprocess pipe reader outputting downscaled BGR24 proxies."""

    def __init__(
        self,
        path: str | Path,
        proxy_max_dim: int | None = 720,
        decode_stride: int = 1,
        start_time: float = 0.0,
        end_time: float | None = None,
        use_hw_decode: bool = True,
        ffmpeg_path: str | None = None,
        queue_size: int = 16,
        first_frame_timeout: float = 10.0,
        precomputed_meta: VideoMetadata | None = None,
        hdr_tonemap: bool = True,
    ) -> None:
        self.path = str(Path(path))
        self.metadata = (
            precomputed_meta if precomputed_meta is not None else VideoReader.probe(self.path)
        )
        self.hdr_tonemap = bool(hdr_tonemap)
        self._active_hdr_tonemap = bool(self.hdr_tonemap and self.metadata.is_hdr_source())
        self.proxy_max_dim = proxy_max_dim
        self.proxy_size = compute_proxy_size(
            self.metadata.width, self.metadata.height, proxy_max_dim
        )
        self.stride = max(1, int(decode_stride))
        self.start_time = max(0.0, float(start_time))
        self.end_time = float(end_time) if end_time is not None else None
        self.use_hw_decode = bool(use_hw_decode)
        self.ffmpeg_path = find_ffmpeg(ffmpeg_path)
        self.queue_size = max(2, int(queue_size))
        self.first_frame_timeout = max(0.5, float(first_frame_timeout))
        self.backend: str = "uninitialized"

        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_thread: threading.Thread | None = None
        self._reader_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._stderr_chunks: list[bytes] = []

    def __enter__(self) -> FFmpegProxyReader:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Stop reader thread and terminate any active FFmpeg subprocess."""
        self._stop_event.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=2.0)
        self._reader_thread = None
        if self._stderr_thread is not None and self._stderr_thread.is_alive():
            self._stderr_thread.join(timeout=2.0)
        self._stderr_thread = None

    def _build_ffmpeg_cmd(self, ff: str, mode: str) -> list[str]:
        pw, ph = self.proxy_size
        if mode == "hdr_cuda_zscale":
            input_args = ["-hwaccel", "cuda"]
            scale_expr = build_ffmpeg_hdr_tonemap_vf(
                self.metadata.color, pw, ph, mode="zscale", for_bgr24_pipe=True
            )
        elif mode == "hdr_zscale":
            input_args = []
            scale_expr = build_ffmpeg_hdr_tonemap_vf(
                self.metadata.color, pw, ph, mode="zscale", for_bgr24_pipe=True
            )
        elif mode == "hdr_opencl":
            ocl_dev = probe_opencl_tonemap_device(ff)
            input_args = [
                "-init_hw_device",
                f"opencl=ocl:{ocl_dev}",
                "-filter_hw_device",
                "ocl",
            ]
            scale_expr = build_ffmpeg_hdr_tonemap_vf(
                self.metadata.color, pw, ph, mode="opencl", for_bgr24_pipe=True
            )
        elif mode == "cuda_gpu_scale":
            input_args = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
            scale_expr = f"scale_cuda={pw}:{ph}:format=nv12,hwdownload,format=nv12"
        elif mode == "cuda_cpu_scale":
            input_args = ["-hwaccel", "cuda"]
            scale_expr = f"scale={pw}:{ph}"
        else:
            input_args = []
            scale_expr = f"scale={pw}:{ph}"

        if self.stride > 1:
            vf = f"select=not(mod(n\\,{self.stride})),{scale_expr}"
        else:
            vf = scale_expr

        cmd: list[str] = [ff, "-hide_banner", "-loglevel", "error", *input_args]
        if self.start_time > 0.0:
            cmd.extend(["-ss", f"{self.start_time:.6f}"])
        cmd.extend(["-i", self.path])
        if self.end_time is not None:
            dur = max(0.0, self.end_time - self.start_time)
            cmd.extend(["-t", f"{dur:.6f}"])
        cmd.extend(
            [
                "-vf",
                vf,
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "pipe:1",
            ]
        )
        return cmd

    @staticmethod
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

    def _start_ffmpeg(
        self, ff: str, mode: str, verbose: bool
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
        except Exception as exc:
            if verbose:
                print(
                    f"[Decoder] Failed to launch FFmpeg ({mode}): {exc}",
                    flush=True,
                )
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

        # Bounded first-frame wait prevents permanent hang when NVDEC stalls on unsupported formats
        first_box: list[bytes | None] = [None]
        first_done = threading.Event()

        def _read_first() -> None:
            first_box[0] = self._read_exact(proc.stdout, frame_bytes)
            first_done.set()

        first_thread = threading.Thread(target=_read_first, daemon=True)
        first_thread.start()
        timed_out = not first_done.wait(timeout=self.first_frame_timeout)
        first_bytes = None if timed_out else first_box[0]
        if first_bytes is None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.5)
                    except Exception:
                        pass
            try:
                proc.stdout.close()
            except Exception:
                pass
            first_thread.join(timeout=1.0)
            stderr_thread.join(timeout=1.5)
            err_msg = b"".join(self._stderr_chunks).decode("utf-8", errors="replace").strip()
            if verbose:
                if timed_out:
                    detail = f" (timed out after {self.first_frame_timeout:.1f}s" + (
                        f"; {err_msg})" if err_msg else ")"
                    )
                else:
                    detail = f" ({err_msg})" if err_msg else ""
                print(
                    f"[Decoder] FFmpeg mode '{mode}' produced no frames{detail}; trying fallback...",
                    flush=True,
                )
            return None

        self._proc = proc
        self._stderr_thread = stderr_thread
        return proc, first_bytes

    def _resolve_decode_modes(self, verbose: bool = True) -> list[str]:
        """Select safe FFmpeg decode modes, bypassing CUDA for 4:2:2/4:4:4/unsupported formats."""
        meta = self.metadata
        if self._active_hdr_tonemap:
            modes: list[str] = []
            if self.use_hw_decode and meta.supports_cuda_hwdecode():
                modes.append("hdr_cuda_zscale")
            modes.append("hdr_zscale")
            if self.use_hw_decode and probe_opencl_tonemap_device(self.ffmpeg_path):
                modes.append("hdr_opencl")
            return modes
        if not self.use_hw_decode:
            return ["cpu"]
        if not meta.supports_cuda_hwdecode():
            if verbose:
                print(
                    f"[Decoder] Source format (codec={meta.video_codec}, pix_fmt={meta.pix_fmt}) "
                    "is unsupported by NVDEC; using FFmpeg CPU decoder directly.",
                    flush=True,
                )
            return ["cpu"]
        return (
            ["cuda_gpu_scale", "cuda_cpu_scale", "cpu"]
            if meta.rotation == 0
            else ["cuda_cpu_scale", "cpu"]
        )

    def iter_frames(self, verbose: bool = True) -> Iterator[VideoFrameData]:
        """Iterate proxy BGR frames on strided indices and None placeholders on skipped indices."""
        meta = self.metadata
        pw, ph = self.proxy_size
        frame_bytes = pw * ph * 3
        stride = self.stride
        fps = meta.fps if meta.fps > 1e-3 else 30.0

        pts_table: list[float] | None = (
            _demux_frame_pts(self.path, start_time=self.start_time, end_time=self.end_time)
            if meta.is_vfr_suspected
            else None
        )

        def _pts_for_index(idx: int) -> float:
            if pts_table is not None and idx < len(pts_table):
                return pts_table[idx]
            return self.start_time + (idx / fps)

        started: tuple[subprocess.Popen[bytes], bytes] | None = None
        if self.ffmpeg_path:
            modes = self._resolve_decode_modes(verbose=verbose)

            for mode in modes:
                started = self._start_ffmpeg(self.ffmpeg_path, mode, verbose=verbose)
                if started is not None:
                    if mode == "hdr_cuda_zscale":
                        self.backend = "ffmpeg_hdr_cuda_zscale"
                    elif mode == "hdr_zscale":
                        self.backend = "ffmpeg_hdr_zscale"
                    elif mode == "hdr_opencl":
                        self.backend = "ffmpeg_hdr_opencl"
                    else:
                        self.backend = (
                            "ffmpeg_cuda" if mode.startswith("cuda") else "ffmpeg_cpu"
                        )
                    break

        if started is None:
            self.backend = "pyav_cpu"
            if verbose:
                print(
                    "[Decoder] Falling back to PyAV CPU decoder.",
                    flush=True,
                )
            with VideoReader(
                self.path, precomputed_meta=meta, hdr_tonemap=self.hdr_tonemap
            ) as vr:
                yield from vr.iter_frames(
                    start_time=self.start_time,
                    end_time=self.end_time,
                    proxy_max_dim=self.proxy_max_dim,
                    decode_stride=stride,
                )
            return

        proc, first_bytes = started
        assert proc.stdout is not None
        self._stop_event.clear()
        frame_queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=self.queue_size)

        def _put_frame(arr: np.ndarray | None) -> bool:
            while not self._stop_event.is_set():
                try:
                    frame_queue.put(arr, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def _producer() -> None:
            try:
                first_arr = np.frombuffer(first_bytes, dtype=np.uint8).reshape((ph, pw, 3)).copy()
                if not _put_frame(first_arr):
                    return
                while not self._stop_event.is_set():
                    raw = self._read_exact(proc.stdout, frame_bytes)
                    if raw is None:
                        break
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape((ph, pw, 3)).copy()
                    if not _put_frame(arr):
                        break
            finally:
                while True:
                    try:
                        frame_queue.put(None, timeout=0.1)
                        break
                    except queue.Full:
                        if self._stop_event.is_set():
                            try:
                                frame_queue.get_nowait()
                            except queue.Empty:
                                pass

        self._reader_thread = threading.Thread(target=_producer, daemon=True)
        self._reader_thread.start()

        k_count = 0
        try:
            while True:
                arr = frame_queue.get()
                if arr is None:
                    break
                src_idx = k_count * stride
                if k_count > 0:
                    prev_det_idx = (k_count - 1) * stride
                    for j in range(prev_det_idx + 1, src_idx):
                        yield VideoFrameData(
                            index=j,
                            pts=_pts_for_index(j),
                            dts=None,
                            bgr=None,
                        )
                yield VideoFrameData(
                    index=src_idx,
                    pts=_pts_for_index(src_idx),
                    dts=None,
                    bgr=arr,
                )
                k_count += 1

            if k_count > 0:
                last_det_idx = (k_count - 1) * stride
                if pts_table is not None:
                    target_total = len(pts_table)
                elif (
                    self.end_time is None
                    and self.start_time <= 0.0
                    and meta.frame_count_estimate > 0
                ):
                    target_total = min(meta.frame_count_estimate, last_det_idx + stride)
                else:
                    target_total = last_det_idx + 1
                for j in range(last_det_idx + 1, target_total):
                    yield VideoFrameData(
                        index=j,
                        pts=_pts_for_index(j),
                        dts=None,
                        bgr=None,
                    )
        finally:
            self.close()
