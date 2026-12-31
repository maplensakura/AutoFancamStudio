"""Unified float32 Color Grading Engine + 7-Vector Color Slices + 3D LUT Baking & WB Eyedropper."""

from __future__ import annotations

import logging
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .paths import is_force_cpu, safe_cuda_available

logger = logging.getLogger(__name__)

# Rec.709 luminance weights
_LUMA_R = 0.2126
_LUMA_G = 0.7152
_LUMA_B = 0.0722

# Log-space slider scaling constants for invertible Temperature/Tint <-> RGB gains
_K_TEMP = 0.006
_K_TINT = 0.005

LUT_BAKE_SIZE = 33
_MAX_CUBE_CACHE = 8
_MAX_BAKED_CACHE = 32
_MAX_GPU_LUT_CACHE = 4

COLOR_SLICE_ORDER: tuple[str, ...] = (
    "red",
    "yellow",
    "green",
    "cyan",
    "blue",
    "magenta",
    "skin",
)

# (center_hue_deg, half_width_deg)
COLOR_SLICE_SPECS: dict[str, tuple[float, float]] = {
    "red": (0.0, 60.0),
    "yellow": (60.0, 60.0),
    "green": (120.0, 60.0),
    "cyan": (180.0, 60.0),
    "blue": (240.0, 60.0),
    "magenta": (300.0, 60.0),
    "skin": (20.0, 28.0),
}

_cube_lut_cache: OrderedDict[tuple[str, int, int], CubeLUT3D] = OrderedDict()
_baked_lut_cache: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
_gpu_lut_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()


@dataclass
class ColorSliceAdjustment:
    """DaVinci Resolve Color Slice style adjustment for a single hue vector."""

    hue: float = 0.0         # -30.0 to +30.0 degrees
    saturation: float = 0.0  # -100.0 to +100.0
    luminance: float = 0.0   # -100.0 to +100.0 (Density / Luminance)

    def is_identity(self, tol: float = 1e-6) -> bool:
        return (
            abs(float(self.hue)) <= tol
            and abs(float(self.saturation)) <= tol
            and abs(float(self.luminance)) <= tol
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "hue": float(self.hue),
            "saturation": float(self.saturation),
            "luminance": float(self.luminance),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ColorSliceAdjustment:
        if not isinstance(data, dict):
            return cls()
        return cls(
            hue=max(-30.0, min(30.0, float(data.get("hue", 0.0)))),
            saturation=max(-100.0, min(100.0, float(data.get("saturation", 0.0)))),
            luminance=max(-100.0, min(100.0, float(data.get("luminance", 0.0)))),
        )


def default_color_slices() -> dict[str, ColorSliceAdjustment]:
    """Return a fresh dict containing identity adjustments for all 7 color slices."""
    return {k: ColorSliceAdjustment() for k in COLOR_SLICE_ORDER}


def _lut_file_sig(lut_path: str | None) -> tuple[str, int, int] | None:
    if not lut_path or not str(lut_path).strip():
        return None
    try:
        p = Path(lut_path).expanduser().resolve()
        st = p.stat()
        return (str(p), int(st.st_mtime_ns), int(st.st_size))
    except Exception:
        return (str(lut_path), -1, -1)


@dataclass
class ColorGradeParams:
    """Color grading parameters shared identically by GUI preview and final export."""

    temperature: float = 0.0  # -100 (Cool/Blue) to +100 (Warm/Amber)
    tint: float = 0.0         # -100 (Green) to +100 (Magenta)
    exposure: float = 0.0     # EV stops, typically -3.0 to +3.0
    contrast: float = 0.0     # -100 to +100
    highlights: float = 0.0   # -100 to +100
    shadows: float = 0.0      # -100 to +100
    saturation: float = 0.0   # -100 to +100
    vibrance: float = 0.0     # -100 to +100
    whites: float = 0.0       # -100 to +100
    blacks: float = 0.0       # -100 to +100
    slices: dict[str, ColorSliceAdjustment] = field(default_factory=default_color_slices)
    lut_path: str | None = None
    lut_intensity: float = 1.0  # 0.0 to 1.0

    def has_active_slices(self, tol: float = 1e-6) -> bool:
        if not self.slices:
            return False
        for k in COLOR_SLICE_ORDER:
            adj = self.slices.get(k)
            if adj is not None and not adj.is_identity(tol):
                return True
        return False

    def has_active_lut(self, tol: float = 1e-6) -> bool:
        return bool(self.lut_path and str(self.lut_path).strip()) and float(self.lut_intensity) > tol

    def is_identity(self, tol: float = 1e-6) -> bool:
        return (
            abs(self.temperature) <= tol
            and abs(self.tint) <= tol
            and abs(self.exposure) <= tol
            and abs(self.contrast) <= tol
            and abs(self.highlights) <= tol
            and abs(self.shadows) <= tol
            and abs(self.whites) <= tol
            and abs(self.blacks) <= tol
            and abs(self.saturation) <= tol
            and abs(self.vibrance) <= tol
            and not self.has_active_slices(tol)
            and not self.has_active_lut(tol)
        )

    def cache_key(self) -> tuple[Any, ...]:
        slice_tuple = tuple(
            (
                k,
                round(float(adj.hue), 6),
                round(float(adj.saturation), 6),
                round(float(adj.luminance), 6),
            )
            for k in COLOR_SLICE_ORDER
            for adj in (self.slices.get(k, ColorSliceAdjustment()),)
        )
        lut_sig = _lut_file_sig(self.lut_path) if self.has_active_lut() else None
        lut_int = round(max(0.0, min(1.0, float(self.lut_intensity))), 6) if lut_sig else 0.0
        return (
            round(float(self.temperature), 6),
            round(float(self.tint), 6),
            round(float(self.exposure), 6),
            round(float(self.contrast), 6),
            round(float(self.highlights), 6),
            round(float(self.shadows), 6),
            round(float(self.whites), 6),
            round(float(self.blacks), 6),
            round(float(self.saturation), 6),
            round(float(self.vibrance), 6),
            slice_tuple,
            lut_sig,
            lut_int,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": float(self.temperature),
            "tint": float(self.tint),
            "exposure": float(self.exposure),
            "contrast": float(self.contrast),
            "highlights": float(self.highlights),
            "shadows": float(self.shadows),
            "whites": float(self.whites),
            "blacks": float(self.blacks),
            "saturation": float(self.saturation),
            "vibrance": float(self.vibrance),
            "slices": {
                k: self.slices.get(k, ColorSliceAdjustment()).to_dict()
                for k in COLOR_SLICE_ORDER
            },
            "lut_path": (str(self.lut_path).strip() or None) if self.lut_path else None,
            "lut_intensity": max(0.0, min(1.0, float(self.lut_intensity))),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ColorGradeParams:
        if not isinstance(data, dict):
            return cls()
        raw_slices = data.get("slices")
        slices = default_color_slices()
        if isinstance(raw_slices, dict):
            for k in COLOR_SLICE_ORDER:
                if k in raw_slices:
                    slices[k] = ColorSliceAdjustment.from_dict(raw_slices.get(k))
        raw_lut = data.get("lut_path")
        lut_path = str(raw_lut).strip() if raw_lut else None
        if not lut_path:
            lut_path = None
        lut_intensity = max(0.0, min(1.0, float(data.get("lut_intensity", 1.0))))
        return cls(
            temperature=float(data.get("temperature", 0.0)),
            tint=float(data.get("tint", 0.0)),
            exposure=float(data.get("exposure", 0.0)),
            contrast=float(data.get("contrast", 0.0)),
            highlights=float(data.get("highlights", 0.0)),
            shadows=float(data.get("shadows", 0.0)),
            saturation=float(data.get("saturation", 0.0)),
            vibrance=float(data.get("vibrance", 0.0)),
            whites=float(data.get("whites", 0.0)),
            blacks=float(data.get("blacks", 0.0)),
            slices=slices,
            lut_path=lut_path,
            lut_intensity=lut_intensity,
        )


@dataclass(frozen=True)
class CubeLUT3D:
    """Standard Adobe .cube 3D LUT with axis order (B, G, R, RGB) matching R-fastest spec."""

    size: int
    table: np.ndarray  # shape (size, size, size, 3), float32 RGB values
    domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    domain_max: tuple[float, float, float] = (1.0, 1.0, 1.0)
    title: str = ""
    path: str | None = None


def load_cube_lut(path: str | Path) -> CubeLUT3D:
    """Parse a standard Adobe .cube 3D LUT (17/33/65 or any N >= 2) with bounded LRU caching."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"LUT file not found: {p}")

    st = p.stat()
    cache_key = (str(p), int(st.st_mtime_ns), int(st.st_size))
    cached = _cube_lut_cache.get(cache_key)
    if cached is not None:
        _cube_lut_cache.move_to_end(cache_key)
        return cached

    title = ""
    size: int | None = None
    domain_min = (0.0, 0.0, 0.0)
    domain_max = (1.0, 1.0, 1.0)
    rows: list[tuple[float, float, float]] = []

    text = p.read_text(encoding="utf-8", errors="replace")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        upper = line.upper()
        if upper.startswith("TITLE"):
            rest = line[5:].strip()
            if len(rest) >= 2 and rest[0] == '"' and rest[-1] == '"':
                rest = rest[1:-1]
            title = rest
            continue
        if upper.startswith("LUT_3D_SIZE"):
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"Invalid LUT_3D_SIZE directive: '{line}'")
            size = int(parts[1])
            if size < 2 or size > 129:
                raise ValueError(f"Unsupported LUT_3D_SIZE={size} (expected 2..129)")
            continue
        if upper.startswith("LUT_1D_SIZE"):
            raise ValueError("1D .cube LUTs are not supported; please load a 3D .cube LUT.")
        if upper.startswith("DOMAIN_MIN"):
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(f"Invalid DOMAIN_MIN directive: '{line}'")
            domain_min = (float(parts[1]), float(parts[2]), float(parts[3]))
            continue
        if upper.startswith("DOMAIN_MAX"):
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(f"Invalid DOMAIN_MAX directive: '{line}'")
            domain_max = (float(parts[1]), float(parts[2]), float(parts[3]))
            continue
        if upper.startswith("LUT_3D_INPUT_RANGE"):
            parts = line.split()
            if len(parts) == 3:
                lo, hi = float(parts[1]), float(parts[2])
                domain_min = (lo, lo, lo)
                domain_max = (hi, hi, hi)
            continue

        parts = line.split()
        if len(parts) == 3:
            try:
                rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
            except ValueError as exc:
                raise ValueError(f"Malformed RGB triplet in LUT: '{line}'") from exc
        else:
            raise ValueError(f"Unexpected line in .cube LUT: '{line}'")

    if size is None:
        raise ValueError(f"Missing LUT_3D_SIZE header in: {p}")

    expected = size * size * size
    if len(rows) != expected:
        raise ValueError(
            f"LUT entry count mismatch in {p.name}: expected {expected} ({size}^3), got {len(rows)}"
        )

    for c_idx in range(3):
        if domain_max[c_idx] <= domain_min[c_idx] + 1e-8:
            raise ValueError(
                f"Invalid domain bounds for channel {c_idx}: min={domain_min[c_idx]}, max={domain_max[c_idx]}"
            )

    table = np.asarray(rows, dtype=np.float32).reshape(size, size, size, 3)
    lut = CubeLUT3D(
        size=size,
        table=np.ascontiguousarray(table),
        domain_min=domain_min,
        domain_max=domain_max,
        title=title or p.stem,
        path=str(p),
    )
    _cube_lut_cache[cache_key] = lut
    while len(_cube_lut_cache) > _MAX_CUBE_CACHE:
        _cube_lut_cache.popitem(last=False)
    return lut


def write_cube_lut(
    lut_bgr_rgb: np.ndarray,
    path: str | Path,
    title: str = "AutoFancam_Baked_33",
    round_bias_8bit: bool = False,
) -> Path:
    """Write a (N, N, N, 3) float32 RGB LUT (axes B, G, R) to a standard .cube file.

    When round_bias_8bit=True, adds +0.5/255 before clamping so FFmpeg's truncating
    8-bit lut3d filter matches round-to-nearest NumPy and PyTorch outputs.
    """
    arr = np.asarray(lut_bgr_rgb, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] != arr.shape[1] or arr.shape[1] != arr.shape[2] or arr.shape[3] != 3:
        raise ValueError(f"Expected (N, N, N, 3) 3D LUT array, got shape {arr.shape}")
    size = int(arr.shape[0])
    if round_bias_8bit:
        arr = arr + np.float32(0.5 / 255.0)
    flat = np.clip(arr, 0.0, 1.0).reshape(-1, 3)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = [
        f'TITLE "{title}"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    body = [f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in flat.tolist()]
    out.write_text("\n".join(header + body) + "\n", encoding="utf-8")
    return out


@dataclass
class WhiteBalancePickResult:
    """Result of sampling a patch for neutral white balance calculation."""

    x: int
    y: int
    sampled_rgb: tuple[float, float, float]
    rgb_gains: tuple[float, float, float]  # (g_R, g_G, g_B), luminance-preserving
    temperature: float
    tint: float
    clipped_warning: bool
    warning_message: str | None = None


def temp_tint_to_rgb_gains(
    temperature: float, tint: float
) -> tuple[float, float, float]:
    """Convert Temperature/Tint sliders [-100, 100] to luminance-preserving (g_R, g_G, g_B)."""
    t = float(temperature)
    m = float(tint)
    raw_r = math.exp(_K_TEMP * t + 0.5 * _K_TINT * m)
    raw_g = math.exp(-_K_TINT * m)
    raw_b = math.exp(-_K_TEMP * t + 0.5 * _K_TINT * m)
    luma = _LUMA_R * raw_r + _LUMA_G * raw_g + _LUMA_B * raw_b
    luma = max(1e-6, luma)
    return (raw_r / luma, raw_g / luma, raw_b / luma)


def rgb_gains_to_temp_tint(
    g_r: float, g_g: float, g_b: float
) -> tuple[float, float]:
    """Invert luminance-preserving RGB gains (g_R, g_G, g_B) back to (temperature, tint)."""
    lr = math.log(max(1e-6, float(g_r)))
    lg = math.log(max(1e-6, float(g_g)))
    lb = math.log(max(1e-6, float(g_b)))
    temp = (lr - lb) / (2.0 * _K_TEMP)
    tint = (0.5 * (lr + lb) - lg) / (1.5 * _K_TINT)
    temp = max(-100.0, min(100.0, temp))
    tint = max(-100.0, min(100.0, tint))
    return (float(temp), float(tint))


def sample_patch_rgb(
    frame_bgr: np.ndarray,
    x: int,
    y: int,
    patch_size: int = 3,
    method: str = "median",
) -> tuple[float, float, float]:
    """Sample a small square patch (e.g. 3x3 or 5x5) and return (R, G, B) via median or mean."""
    h, w = frame_bgr.shape[:2]
    cx = max(0, min(w - 1, int(x)))
    cy = max(0, min(h - 1, int(y)))
    p_size = max(1, int(patch_size))
    if p_size % 2 == 0:
        p_size += 1
    half = p_size // 2

    x0 = max(0, cx - half)
    x1 = min(w, cx + half + 1)
    y0 = max(0, cy - half)
    y1 = min(h, cy + half + 1)

    patch_bgr = frame_bgr[y0:y1, x0:x1].astype(np.float32)
    if method == "mean":
        val_b, val_g, val_r = [float(v) for v in patch_bgr.mean(axis=(0, 1))]
    else:
        val_b, val_g, val_r = [float(v) for v in np.median(patch_bgr.reshape(-1, 3), axis=0)]
    return (val_r, val_g, val_b)


def pick_white_balance(
    ungraded_frame_bgr: np.ndarray,
    x: int,
    y: int,
    patch_size: int = 3,
    method: str = "median",
) -> WhiteBalancePickResult:
    """Sample a patch on the ungraded frame at (x, y) and compute neutral WB gains."""
    h, w = ungraded_frame_bgr.shape[:2]
    cx = max(0, min(w - 1, int(x)))
    cy = max(0, min(h - 1, int(y)))
    mean_r, mean_g, mean_b = sample_patch_rgb(
        ungraded_frame_bgr, cx, cy, patch_size=patch_size, method=method
    )

    clipped = (mean_r > 245.0) and (mean_g > 245.0) and (mean_b > 245.0)
    warning_msg = (
        f"Sampled patch at ({cx}, {cy}) is clipped/overexposed "
        f"(RGB={mean_r:.1f}, {mean_g:.1f}, {mean_b:.1f} > 245); "
        "neutral WB estimate may be inaccurate."
        if clipped
        else None
    )

    eps = 1.0
    r_safe = max(eps, mean_r)
    g_safe = max(eps, mean_g)
    b_safe = max(eps, mean_b)
    y_luma = _LUMA_R * r_safe + _LUMA_G * g_safe + _LUMA_B * b_safe

    g_r = y_luma / r_safe
    g_g = y_luma / g_safe
    g_b = y_luma / b_safe

    gain_luma = max(1e-6, _LUMA_R * g_r + _LUMA_G * g_g + _LUMA_B * g_b)
    g_r /= gain_luma
    g_g /= gain_luma
    g_b /= gain_luma

    temp, tint = rgb_gains_to_temp_tint(g_r, g_g, g_b)
    return WhiteBalancePickResult(
        x=cx,
        y=cy,
        sampled_rgb=(mean_r, mean_g, mean_b),
        rgb_gains=(float(g_r), float(g_g), float(g_b)),
        temperature=temp,
        tint=tint,
        clipped_warning=clipped,
        warning_message=warning_msg,
    )


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rgb_to_hsv_vec(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized float32 RGB [0,1] -> HSV (H in [0,360), S in [0,1], V in [0,1])."""
    r = rgb[:, 0]
    g = rgb[:, 1]
    b = rgb[:, 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    delta = max_c - min_c

    h = np.zeros_like(max_c, dtype=np.float32)
    mask = delta > 1e-6
    safe_d = np.where(mask, delta, 1.0)

    m_r = mask & (max_c == r)
    m_g = mask & (max_c == g) & (~m_r)
    m_b = mask & (~m_r) & (~m_g)

    h[m_r] = 60.0 * (((g[m_r] - b[m_r]) / safe_d[m_r]) % 6.0)
    h[m_g] = 60.0 * (((b[m_g] - r[m_g]) / safe_d[m_g]) + 2.0)
    h[m_b] = 60.0 * (((r[m_b] - g[m_b]) / safe_d[m_b]) + 4.0)

    s = np.where(max_c > 1e-6, delta / np.maximum(max_c, 1e-6), 0.0).astype(np.float32)
    v = max_c.astype(np.float32)
    return h, s, v


def _hsv_to_rgb_vec(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized float32 HSV (H in [0,360), S,V in [0,1]) -> RGB [0,1]."""
    hp = (h % 360.0) / 60.0
    c = v * s
    x = c * (1.0 - np.abs((hp % 2.0) - 1.0))
    m = v - c
    zeros = np.zeros_like(c, dtype=np.float32)

    sector = np.floor(hp).astype(np.int32) % 6
    r = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5],
        [c, x, zeros, zeros, x, c],
    )
    g = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5],
        [x, c, c, x, zeros, zeros],
    )
    b = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4, sector == 5],
        [zeros, zeros, x, c, c, x],
    )
    return np.stack([r + m, g + m, b + m], axis=-1).astype(np.float32)


def _apply_color_slices_rgb(rgb_flat: np.ndarray, slices: dict[str, ColorSliceAdjustment]) -> np.ndarray:
    """Apply DaVinci Resolve Color Slice style 7-vector adjustments to (N, 3) float32 RGB."""
    h, s, v = _rgb_to_hsv_vec(rgb_flat)
    primary_sat_gate = _smoothstep(0.02, 0.12, s)
    skin_gate = (
        _smoothstep(0.08, 0.22, s)
        * (1.0 - _smoothstep(0.80, 0.98, s))
        * _smoothstep(0.08, 0.20, v)
    )

    d_hue = np.zeros_like(h, dtype=np.float32)
    d_sat = np.zeros_like(s, dtype=np.float32)
    d_lum = np.zeros_like(v, dtype=np.float32)

    for key in COLOR_SLICE_ORDER:
        adj = slices.get(key)
        if adj is None or adj.is_identity():
            continue
        center_deg, half_w = COLOR_SLICE_SPECS[key]
        dist = np.abs(((h - center_deg + 180.0) % 360.0) - 180.0)
        w = np.where(
            dist < half_w,
            0.5 * (1.0 + np.cos(np.float32(math.pi) * (dist / np.float32(half_w)))),
            0.0,
        ).astype(np.float32)
        w *= skin_gate if key == "skin" else primary_sat_gate

        if abs(adj.hue) > 1e-6:
            d_hue += w * np.float32(adj.hue)
        if abs(adj.saturation) > 1e-6:
            d_sat += w * np.float32(adj.saturation / 100.0)
        if abs(adj.luminance) > 1e-6:
            d_lum += w * np.float32(adj.luminance / 100.0)

    h_out = (h + d_hue) % 360.0
    s_out = np.clip(s * np.maximum(0.0, 1.0 + d_sat), 0.0, 1.0)
    v_out = np.clip(v * np.power(np.float32(2.0), np.float32(0.5) * d_lum), 0.0, 1.0)
    return np.clip(_hsv_to_rgb_vec(h_out, s_out, v_out), 0.0, 1.0)


def apply_lut3d_rgb_float32(rgb: np.ndarray, lut_bgr_rgb: np.ndarray) -> np.ndarray:
    """Apply vectorized trilinear 3D LUT lookup on float32 RGB in [0, 1]; LUT axes=(B,G,R,RGB)."""
    orig_shape = rgb.shape
    flat = np.clip(rgb.reshape(-1, 3).astype(np.float32, copy=False), 0.0, 1.0)
    n = int(lut_bgr_rgb.shape[0])
    scale = np.float32(n - 1)

    r = flat[:, 0] * scale
    g = flat[:, 1] * scale
    b = flat[:, 2] * scale

    r0 = np.floor(r).astype(np.int32)
    g0 = np.floor(g).astype(np.int32)
    b0 = np.floor(b).astype(np.int32)
    r0 = np.clip(r0, 0, n - 1)
    g0 = np.clip(g0, 0, n - 1)
    b0 = np.clip(b0, 0, n - 1)
    r1 = np.minimum(r0 + 1, n - 1)
    g1 = np.minimum(g0 + 1, n - 1)
    b1 = np.minimum(b0 + 1, n - 1)

    fr = (r - r0)[:, None]
    fg = (g - g0)[:, None]
    fb = (b - b0)[:, None]

    # Flattened C-order table where index = (b * N + g) * N + r
    lut_flat = lut_bgr_rgb.reshape(-1, 3)
    stride_g = n
    stride_b = n * n

    b0o = b0 * stride_b
    b1o = b1 * stride_b
    g0o = g0 * stride_g
    g1o = g1 * stride_g

    c000 = lut_flat[b0o + g0o + r0]
    c001 = lut_flat[b0o + g0o + r1]
    c010 = lut_flat[b0o + g1o + r0]
    c011 = lut_flat[b0o + g1o + r1]
    c100 = lut_flat[b1o + g0o + r0]
    c101 = lut_flat[b1o + g0o + r1]
    c110 = lut_flat[b1o + g1o + r0]
    c111 = lut_flat[b1o + g1o + r1]

    c00 = c000 + (c001 - c000) * fr
    c01 = c010 + (c011 - c010) * fr
    c10 = c100 + (c101 - c100) * fr
    c11 = c110 + (c111 - c110) * fr

    c0 = c00 + (c01 - c00) * fg
    c1 = c10 + (c11 - c10) * fg

    out = c0 + (c1 - c0) * fb
    return np.clip(out, 0.0, 1.0).reshape(orig_shape).astype(np.float32)


def evaluate_grade_rgb_float32(rgb: np.ndarray, params: ColorGradeParams) -> np.ndarray:
    """Evaluate complete ColorGradeParams pipeline on float32 RGB array in [0, 1]."""
    orig_shape = rgb.shape
    img = np.array(rgb, dtype=np.float32, copy=True).reshape(-1, 3)

    # 1. White Balance gains (RGB order)
    if abs(params.temperature) > 1e-6 or abs(params.tint) > 1e-6:
        g_r, g_g, g_b = temp_tint_to_rgb_gains(params.temperature, params.tint)
        img *= np.array([g_r, g_g, g_b], dtype=np.float32).reshape(1, 3)

    # 2. Exposure (EV stops)
    if abs(params.exposure) > 1e-6:
        img *= np.float32(2.0 ** float(params.exposure))

    np.clip(img, 0.0, 1.0, out=img)

    # 3. Highlights & Shadows (smooth luma masks preserving hue/chroma ratios)
    if abs(params.highlights) > 1e-6 or abs(params.shadows) > 1e-6:
        luma = _LUMA_R * img[:, 0] + _LUMA_G * img[:, 1] + _LUMA_B * img[:, 2]
        new_luma = luma.copy()

        if abs(params.shadows) > 1e-6:
            sh_amt = float(params.shadows) / 100.0
            sh_mask = np.square(1.0 - luma)
            if sh_amt >= 0.0:
                new_luma += sh_amt * 0.45 * sh_mask * (1.0 - luma)
            else:
                new_luma += sh_amt * 0.45 * sh_mask * luma

        if abs(params.highlights) > 1e-6:
            hi_amt = float(params.highlights) / 100.0
            hi_mask = np.square(luma)
            if hi_amt >= 0.0:
                new_luma += hi_amt * 0.45 * hi_mask * (1.0 - luma)
            else:
                new_luma += hi_amt * 0.45 * hi_mask * luma

        np.clip(new_luma, 0.0, 1.0, out=new_luma)
        ratio = np.where(luma > 1e-4, new_luma / np.maximum(luma, 1e-4), 1.0)
        img *= ratio[:, None]
        if params.shadows > 0.0:
            near_black = (luma <= 1e-4)[:, None]
            img = np.where(near_black, new_luma[:, None], img)
        np.clip(img, 0.0, 1.0, out=img)

    # 4. Whites & Blacks (smooth cubic luma endpoint shaping)
    if abs(params.whites) > 1e-6 or abs(params.blacks) > 1e-6:
        luma = _LUMA_R * img[:, 0] + _LUMA_G * img[:, 1] + _LUMA_B * img[:, 2]
        bk_mask = np.power(1.0 - luma, 3)
        wh_mask = np.power(luma, 3)
        new_luma = luma.copy()
        if abs(params.blacks) > 1e-6:
            new_luma += np.float32(float(params.blacks) / 100.0 * 0.20) * bk_mask
        if abs(params.whites) > 1e-6:
            new_luma += np.float32(float(params.whites) / 100.0 * 0.20) * wh_mask
        np.clip(new_luma, 0.0, 1.0, out=new_luma)
        ratio = np.where(luma > 1e-4, new_luma / np.maximum(luma, 1e-4), 1.0)
        img *= ratio[:, None]
        if params.blacks > 0.0:
            near_black = (luma <= 1e-4)[:, None]
            img = np.where(near_black, new_luma[:, None], img)
        np.clip(img, 0.0, 1.0, out=img)

    # 5. Contrast (pivoted around 0.5)
    if abs(params.contrast) > 1e-6:
        c = max(-99.0, min(100.0, float(params.contrast))) / 100.0
        slope = np.float32(1.0 + c if c >= 0.0 else 1.0 + 0.65 * c)
        img = (img - 0.5) * slope + 0.5
        np.clip(img, 0.0, 1.0, out=img)

    # 6. 7-Vector Color Slices (6 primaries + Skin Tone with neutral background protection)
    if params.has_active_slices():
        img = _apply_color_slices_rgb(img, params.slices)

    # 7. Vibrance (saturation-weighted boost, softer on already vivid pixels)
    if abs(params.vibrance) > 1e-6:
        vib = float(params.vibrance) / 100.0
        luma = _LUMA_R * img[:, 0] + _LUMA_G * img[:, 1] + _LUMA_B * img[:, 2]
        max_c = img.max(axis=1)
        min_c = img.min(axis=1)
        sat_est = np.where(max_c > 1e-5, (max_c - min_c) / np.maximum(max_c, 1e-5), 0.0)
        weight = np.maximum(0.0, 1.0 + vib * (1.0 - sat_est))
        img = luma[:, None] + (img - luma[:, None]) * weight[:, None]
        np.clip(img, 0.0, 1.0, out=img)

    # 8. Saturation (Rec.709 luma mix)
    if abs(params.saturation) > 1e-6:
        sat_scale = np.float32(max(0.0, 1.0 + float(params.saturation) / 100.0))
        luma = (_LUMA_R * img[:, 0] + _LUMA_G * img[:, 1] + _LUMA_B * img[:, 2])[:, None]
        img = luma + (img - luma) * sat_scale
        np.clip(img, 0.0, 1.0, out=img)

    # 9. External .cube 3D LUT blended by Intensity
    if params.has_active_lut():
        assert params.lut_path is not None
        try:
            cube = load_cube_lut(params.lut_path)
            dmin = np.array(cube.domain_min, dtype=np.float32).reshape(1, 3)
            dmax = np.array(cube.domain_max, dtype=np.float32).reshape(1, 3)
            norm_rgb = np.clip((img - dmin) / np.maximum(dmax - dmin, 1e-6), 0.0, 1.0)
            lut_out = apply_lut3d_rgb_float32(norm_rgb, cube.table)
            alpha = np.float32(max(0.0, min(1.0, float(params.lut_intensity))))
            img = img * (1.0 - alpha) + lut_out * alpha
            np.clip(img, 0.0, 1.0, out=img)
        except Exception as exc:
            logger.warning("Failed to apply .cube LUT '%s': %s", params.lut_path, exc)

    return np.clip(img, 0.0, 1.0).reshape(orig_shape).astype(np.float32)


def bake_lut3d(params: ColorGradeParams, size: int = LUT_BAKE_SIZE) -> np.ndarray:
    """Bake ColorGradeParams (incl. slices and external .cube LUT) into a cached (N,N,N,3) RGB LUT."""
    n = max(2, int(size))
    cache_key = (n, params.cache_key())
    cached = _baked_lut_cache.get(cache_key)
    if cached is not None:
        _baked_lut_cache.move_to_end(cache_key)
        return cached

    lin = np.linspace(0.0, 1.0, n, dtype=np.float32)
    # indexing='ij' yields bb slowest (axis 0), gg middle (axis 1), rr fastest (axis 2)
    # -> exact Adobe .cube axis order (B, G, R, RGB)
    bb, gg, rr = np.meshgrid(lin, lin, lin, indexing="ij")
    identity_rgb = np.stack([rr, gg, bb], axis=-1)
    if params.is_identity():
        baked = np.ascontiguousarray(identity_rgb, dtype=np.float32)
    else:
        baked = np.ascontiguousarray(
            evaluate_grade_rgb_float32(identity_rgb, params), dtype=np.float32
        )

    _baked_lut_cache[cache_key] = baked
    while len(_baked_lut_cache) > _MAX_BAKED_CACHE:
        _baked_lut_cache.popitem(last=False)
    return baked


def clear_lut_caches() -> None:
    """Clear parsed .cube, baked 3D LUT, and GPU LUT tensor LRU caches."""
    _cube_lut_cache.clear()
    _baked_lut_cache.clear()
    _gpu_lut_cache.clear()


def apply_lut3d_bgr_uint8(frame_bgr: np.ndarray, lut_bgr_rgb: np.ndarray) -> np.ndarray:
    """Apply a baked (N,N,N,3) RGB LUT (axes B,G,R) to a uint8 BGR image using NumPy trilinear lookup."""
    rgb_01 = frame_bgr[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)
    out_rgb = apply_lut3d_rgb_float32(rgb_01, lut_bgr_rgb)
    return np.clip(np.rint(out_rgb[:, :, ::-1] * 255.0), 0.0, 255.0).astype(np.uint8)


def lut3d_to_torch_tensor(
    lut_bgr_rgb: np.ndarray, device: Any, dtype: Any = None
) -> Any:
    """Convert baked (N,N,N,3) (B,G,R,RGB) LUT to a 5D PyTorch tensor (1,3,D=B,H=G,W=R) in BGR order."""
    import torch

    target_dtype = dtype if dtype is not None else torch.float32
    bgr_chw = np.ascontiguousarray(
        lut_bgr_rgb[:, :, :, ::-1].transpose(3, 0, 1, 2), dtype=np.float32
    )
    return torch.from_numpy(bgr_chw).unsqueeze(0).to(device=device, dtype=target_dtype)


def apply_lut3d_tensor(t_bgr_01: Any, lut_tensor_bgr: Any) -> Any:
    """Apply a 5D (1,3,D=B,H=G,W=R) BGR LUT tensor (FP32 or FP16) to a (H,W,3) BGR [0,1] tensor."""
    import torch.nn.functional as F

    h, w, _ = t_bgr_01.shape
    target_dtype = lut_tensor_bgr.dtype
    src = t_bgr_01 if t_bgr_01.dtype == target_dtype else t_bgr_01.to(dtype=target_dtype)
    # grid_sample expects coordinates (x->W=R, y->H=G, z->D=B) in [-1, 1]
    grid = (src.flip(-1).clamp(0.0, 1.0) * 2.0 - 1.0).view(1, 1, h, w, 3)
    out = F.grid_sample(
        lut_tensor_bgr,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return out[0, :, 0, :, :].permute(1, 2, 0).contiguous().clamp_(0.0, 1.0)


def apply_grade_tensor(t: Any, params: ColorGradeParams) -> Any:
    """Apply unified 33^3 LUT color grading on a (H, W, 3) BGR tensor in [0.0, 1.0] on its active device."""
    if params.is_identity():
        return t
    baked = bake_lut3d(params, size=LUT_BAKE_SIZE)
    lut_t = lut3d_to_torch_tensor(baked, t.device)
    return apply_lut3d_tensor(t, lut_t)


def _get_cached_gpu_lut_tensor(params: ColorGradeParams, device: Any) -> Any:
    """Return a device-cached 5D GPU 33^3 LUT tensor (bounded LRU) for fast preview grading."""
    cache_key = (LUT_BAKE_SIZE, str(device), params.cache_key())
    cached = _gpu_lut_cache.get(cache_key)
    if cached is not None:
        _gpu_lut_cache.move_to_end(cache_key)
        return cached
    baked = bake_lut3d(params, size=LUT_BAKE_SIZE)
    lut_t = lut3d_to_torch_tensor(baked, device)
    _gpu_lut_cache[cache_key] = lut_t
    while len(_gpu_lut_cache) > _MAX_GPU_LUT_CACHE:
        _gpu_lut_cache.popitem(last=False)
    return lut_t


def _apply_grade_torch_cuda(frame_bgr: np.ndarray, params: ColorGradeParams) -> np.ndarray:
    import torch

    arr = frame_bgr if frame_bgr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(frame_bgr)
    with torch.inference_mode():
        t = torch.from_numpy(arr).to(device="cuda", dtype=torch.float32).mul_(1.0 / 255.0)
        lut_t = _get_cached_gpu_lut_tensor(params, t.device)
        t = apply_lut3d_tensor(t, lut_t)
        out = torch.round(t.mul_(255.0)).clamp_(0.0, 255.0).to(torch.uint8)
        return out.cpu().numpy()


def apply_grade(
    frame_bgr: np.ndarray,
    params: ColorGradeParams,
    use_gpu: bool = False,
) -> np.ndarray:
    """Apply unified 33^3 baked 3D LUT color grading (0 ms bypass when identity)."""
    if params.is_identity():
        return frame_bgr

    if use_gpu and not is_force_cpu() and safe_cuda_available()[0]:
        try:
            return _apply_grade_torch_cuda(frame_bgr, params)
        except Exception:
            pass

    baked = bake_lut3d(params, size=LUT_BAKE_SIZE)
    return apply_lut3d_bgr_uint8(frame_bgr, baked)
