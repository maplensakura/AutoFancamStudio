"""Single-pass sub-pixel reframing transform with zero-black-corner clamping and offline trajectory stabilization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np


STABILIZATION_LOCKED = "LOCKED"
STABILIZATION_FOLLOWING = "FOLLOWING"

ANCHOR_SMART_CORE = "smart_core"
ANCHOR_BBOX_CENTER = "bbox_center"


ASPECT_PRESETS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "2:3": (1080, 1620),
    "3:2": (1620, 1080),
    "4:5": (1080, 1350),
    "1:1": (1080, 1080),
    "16:9": (1920, 1080),
    "3:4": (1080, 1440),
}

RESOLUTION_PRESETS: dict[str, list[tuple[str, int, int]]] = {
    "9:16": [
        ("720x1280 (HD)", 720, 1280),
        ("1080x1920 (Full HD)", 1080, 1920),
        ("1216x2160 (Native 4K Crop)", 1216, 2160),
        ("1440x2560 (2K QHD)", 1440, 2560),
        ("2160x3840 (4K UHD)", 2160, 3840),
    ],
    "2:3": [
        ("720x1080 (HD)", 720, 1080),
        ("1080x1620 (Full HD)", 1080, 1620),
        ("1440x2160 (Native 4K Crop)", 1440, 2160),
        ("2160x3240 (4K)", 2160, 3240),
    ],
    "3:2": [
        ("1080x720 (HD)", 1080, 720),
        ("1620x1080 (Full HD)", 1620, 1080),
        ("1920x1280 (FHD+)", 1920, 1280),
        ("2160x1440 (2K QHD)", 2160, 1440),
        ("3240x2160 (Native 4K Crop)", 3240, 2160),
    ],
    "4:5": [
        ("1080x1350 (Full HD)", 1080, 1350),
        ("1728x2160 (Native 4K Crop)", 1728, 2160),
        ("2160x2700 (4K)", 2160, 2700),
    ],
    "1:1": [
        ("1080x1080 (Full HD)", 1080, 1080),
        ("2160x2160 (Native 4K Crop)", 2160, 2160),
    ],
    "16:9": [
        ("1920x1080 (Full HD)", 1920, 1080),
        ("2560x1440 (2K QHD)", 2560, 1440),
        ("3840x2160 (4K UHD)", 3840, 2160),
    ],
    "3:4": [
        ("1080x1440 (Full HD)", 1080, 1440),
        ("1620x2160 (Native 4K Crop)", 1620, 2160),
        ("2160x2880 (4K)", 2160, 2880),
    ],
}


def snap_even_dimension(value: int | float, minimum: int = 320, maximum: int = 4320) -> int:
    """Clamp dimension to even bounds and snap odd values to an even mod-2 integer."""
    lo = int(minimum)
    if lo % 2 != 0:
        lo += 1
    hi = int(maximum)
    if hi % 2 != 0:
        hi -= 1
    hi = max(lo, hi)
    v = int(round(float(value)))
    v = max(lo, min(hi, v))
    if v % 2 != 0:
        v = v - 1 if v >= hi else v + 1
    return v


def format_aspect_ratio_label(width: int, height: int) -> str:
    """Format a human-readable simplified aspect ratio (e.g. '2:3' or '≈ 1:1.50')."""
    w = max(1, int(width))
    h = max(1, int(height))
    g = math.gcd(w, h)
    rw, rh = w // g, h // g
    if rw <= 32 and rh <= 32:
        return f"{rw}:{rh}"
    if w >= h:
        return f"≈ {w / float(h):.2f}:1"
    return f"≈ 1:{h / float(w):.2f}"


def compute_native_resolution_for_ratio(
    src_w: int,
    src_h: int,
    ratio_w: float,
    ratio_h: float,
    minimum: int = 320,
    maximum: int = 4320,
) -> tuple[int, int]:
    """Compute the largest mod-2 inscribed resolution of ratio_w:ratio_h inside (src_w, src_h)."""
    sw = float(src_w) if src_w and src_w > 2 else 1920.0
    sh = float(src_h) if src_h and src_h > 2 else 1080.0
    rw = max(0.01, float(ratio_w))
    rh = max(0.01, float(ratio_h))
    target_r = rw / rh
    src_r = sw / sh
    if src_r >= target_r:
        out_h = sh
        out_w = sh * target_r
    else:
        out_w = sw
        out_h = sw / target_r
    return (
        snap_even_dimension(out_w, minimum=minimum, maximum=maximum),
        snap_even_dimension(out_h, minimum=minimum, maximum=maximum),
    )


@dataclass
class TransformParams:
    """Parameters for single-pass reframing, zoom, headroom, and rotation."""

    output_width: int = 1080
    output_height: int = 1920
    zoom: float = 1.0
    rotation_deg: float = 0.0
    headroom_x: float = 0.0
    headroom_y: float = 0.0
    interpolation: int = cv2.INTER_LANCZOS4

    @classmethod
    def from_aspect(cls, aspect: str, **kwargs: Any) -> TransformParams:
        if aspect not in ASPECT_PRESETS:
            raise ValueError(
                f"Unknown aspect preset '{aspect}'. Choose from: {list(ASPECT_PRESETS)}"
            )
        w, h = ASPECT_PRESETS[aspect]
        return cls(output_width=w, output_height=h, **kwargs)


def compute_clamped_affine(
    src_w: int,
    src_h: int,
    center_xy: tuple[float, float],
    params: TransformParams,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute a single-pass 2x3 affine matrix with rotate-before-crop edge protection."""
    if src_w <= 2 or src_h <= 2:
        raise ValueError(f"Invalid source dimensions: {src_w}x{src_h}")

    w_out = max(2, int(params.output_width))
    h_out = max(2, int(params.output_height))
    zoom = max(0.25, float(params.zoom))
    theta = math.radians(float(params.rotation_deg))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    abs_cos = abs(cos_t)
    abs_sin = abs(sin_t)

    # Small inward margin keeps all corner sample coordinates strictly inside [0, W-1] x [0, H-1]
    margin = 0.5 if (src_w > 4 and src_h > 4) else 0.0
    avail_w = float(src_w - 1) - 2.0 * margin
    avail_h = float(src_h - 1) - 2.0 * margin

    s_base = min(avail_w / float(w_out), avail_h / float(h_out))
    denom_w = w_out * abs_cos + h_out * abs_sin
    denom_h = w_out * abs_sin + h_out * abs_cos
    s_max = min(avail_w / max(1e-6, denom_w), avail_h / max(1e-6, denom_h))

    # Dynamic edge protection: automatically cap scale (zoom in slightly if needed)
    # so the rotated output rectangle always fits completely inside the source frame.
    s_desired = s_base / zoom
    s = min(s_desired, s_max)
    s = max(1e-4, s)

    crop_w = s * float(w_out)
    crop_h = s * float(h_out)

    # Apply headroom offset relative to target crop window before boundary clamping
    cx = float(center_xy[0]) + float(params.headroom_x) * crop_w
    cy = float(center_xy[1]) - float(params.headroom_y) * crop_h

    # Rotated AABB half-extents in source pixel space
    ex = 0.5 * s * denom_w
    ey = 0.5 * s * denom_h

    min_cx = margin + ex
    max_cx = (float(src_w - 1) - margin) - ex
    min_cy = margin + ey
    max_cy = (float(src_h - 1) - margin) - ey

    if min_cx > max_cx:
        cx_clamped = 0.5 * float(src_w - 1)
    else:
        cx_clamped = min(max_cx, max(min_cx, cx))

    if min_cy > max_cy:
        cy_clamped = 0.5 * float(src_h - 1)
    else:
        cy_clamped = min(max_cy, max(min_cy, cy))

    ox = 0.5 * float(w_out - 1)
    oy = 0.5 * float(h_out - 1)
    inv_s = 1.0 / s

    # Forward affine M: p_d = (1/s) * R(-theta) * (p_s - c) + o
    a = inv_s * cos_t
    b = inv_s * sin_t
    c = -inv_s * sin_t
    d = inv_s * cos_t

    tx = ox - (a * cx_clamped + b * cy_clamped)
    ty = oy - (c * cx_clamped + d * cy_clamped)

    matrix = np.array([[a, b, tx], [c, d, ty]], dtype=np.float64)
    info = {
        "scale": float(s),
        "effective_zoom": float(s_base / s),
        "clamped_cx": float(cx_clamped),
        "clamped_cy": float(cy_clamped),
        "half_extent_x": float(ex),
        "half_extent_y": float(ey),
        "hit_top_clamp": 1.0 if (min_cy <= max_cy and cy < min_cy - 1e-3) else 0.0,
        "hit_bottom_clamp": 1.0 if (min_cy <= max_cy and cy > max_cy + 1e-3) else 0.0,
        "vertical_slack": float(max(0.0, max_cy - min_cy)),
    }
    return matrix, info


def transform_frame(
    frame_bgr: np.ndarray,
    center_xy: tuple[float, float],
    params: TransformParams,
    border_mode: int = cv2.BORDER_REFLECT_101,
) -> np.ndarray:
    """Apply single-pass sub-pixel cv2.warpAffine reframing to target output resolution."""
    src_h, src_w = frame_bgr.shape[:2]
    matrix, _ = compute_clamped_affine(src_w, src_h, center_xy, params)
    return cv2.warpAffine(
        frame_bgr,
        matrix,
        (int(params.output_width), int(params.output_height)),
        flags=params.interpolation,
        borderMode=border_mode,
        borderValue=(0, 0, 0),
    )


def affine_to_torch_theta(
    matrix: np.ndarray,
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """Convert 2x3 cv2.warpAffine matrix into normalized 2x3 grid_sample theta (align_corners=True)."""
    m3 = np.vstack([np.asarray(matrix, dtype=np.float64), [0.0, 0.0, 1.0]])
    m_inv = np.linalg.inv(m3)
    n_src = np.array(
        [
            [2.0 / float(max(1, src_w - 1)), 0.0, -1.0],
            [0.0, 2.0 / float(max(1, src_h - 1)), -1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    n_dst_inv = np.array(
        [
            [0.5 * float(max(1, out_w - 1)), 0.0, 0.5 * float(max(1, out_w - 1))],
            [0.0, 0.5 * float(max(1, out_h - 1)), 0.5 * float(max(1, out_h - 1))],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return (n_src @ m_inv @ n_dst_inv)[:2, :].astype(np.float32)


# ---------------------------------------------------------------------------
# Phase 1: Offline Dual-State Trajectory Stabilization & Heavy Y-Damping
# ---------------------------------------------------------------------------


@dataclass
class TrajectoryStabilizationConfig:
    """Configuration for offline Stationary Lock (tripod mode) and heavy Y-axis damping."""

    stationary_lock: bool = False
    deadzone_width_ratio: float = 0.10  # 0.04..0.20 of crop width
    anchor_mode: str = ANCHOR_SMART_CORE  # "smart_core" | "bbox_center"
    vertical_lock: bool = False
    # Non-causal lookahead solver tuning parameters
    window_sec: float = 1.0  # Sliding window (~0.8s-1.2s)
    transition_sec: float = 0.42  # S-curve transition (~0.35s-0.5s)
    safety_margin_ratio: float = 0.10  # Unlock when core nears 10% of crop edge
    min_lock_sec: float = 0.25  # Suppress tiny lock flickers
    y_damping_window_sec: float = 1.6  # Heavy non-causal Y damping window
    y_head_top_base_ratio: float = 0.10  # Default headroom_y=0.0 -> 10% top margin
    # v3.2 Dynamic Auto Zoom controls (OFF by default for 100% v1/v2 parity)
    auto_zoom: bool = False
    auto_zoom_target_height: float = 0.65  # 0.50..0.85 of output crop height
    auto_zoom_max_zoom: float = 2.20  # 1.20..3.00 upper cap
    auto_zoom_deadzone: float = 0.08  # 0.04..0.15 relative height deadband (~±8%)
    auto_zoom_damping: float = 1.0  # 0.50..2.00 smoothing/damping multiplier

    def is_active(self) -> bool:
        return bool(self.stationary_lock or self.vertical_lock or self.auto_zoom)


def default_handheld_stabilization_config() -> TrajectoryStabilizationConfig:
    """Recommended general-purpose handheld anti-shake fancam stabilization defaults."""
    return TrajectoryStabilizationConfig(
        stationary_lock=True,
        deadzone_width_ratio=0.08,
        anchor_mode=ANCHOR_SMART_CORE,
        vertical_lock=True,
    )


@dataclass
class TrajectorySolveResult:
    """Output of the offline dual-state stabilization solver."""

    centers: list[tuple[float, float]]
    states: list[str]
    anchor_centers: list[tuple[float, float]]
    crop_width: float
    crop_height: float
    zooms: list[float] | None = None


def compute_crop_dimensions(
    src_w: int,
    src_h: int,
    params: TransformParams,
) -> tuple[float, float, float, float, float, float]:
    """Return (crop_w, crop_h, min_cx, max_cx, min_cy, max_cy) matching compute_clamped_affine."""
    if src_w <= 2 or src_h <= 2:
        raise ValueError(f"Invalid source dimensions: {src_w}x{src_h}")

    w_out = max(2, int(params.output_width))
    h_out = max(2, int(params.output_height))
    zoom = max(0.25, float(params.zoom))
    theta = math.radians(float(params.rotation_deg))
    abs_cos = abs(math.cos(theta))
    abs_sin = abs(math.sin(theta))

    margin = 0.5 if (src_w > 4 and src_h > 4) else 0.0
    avail_w = float(src_w - 1) - 2.0 * margin
    avail_h = float(src_h - 1) - 2.0 * margin

    s_base = min(avail_w / float(w_out), avail_h / float(h_out))
    denom_w = w_out * abs_cos + h_out * abs_sin
    denom_h = w_out * abs_sin + h_out * abs_cos
    s_max = min(avail_w / max(1e-6, denom_w), avail_h / max(1e-6, denom_h))

    s = max(1e-4, min(s_base / zoom, s_max))
    crop_w = s * float(w_out)
    crop_h = s * float(h_out)

    ex = 0.5 * s * denom_w
    ey = 0.5 * s * denom_h
    min_cx = margin + ex
    max_cx = (float(src_w - 1) - margin) - ex
    min_cy = margin + ey
    max_cy = (float(src_h - 1) - margin) - ey
    return crop_w, crop_h, min_cx, max_cx, min_cy, max_cy


def _rolling_percentile_1d(arr: np.ndarray, window: int, q: float = 50.0) -> np.ndarray:
    """Fast symmetric (non-causal) rolling percentile with reflection padding."""
    n = len(arr)
    if n == 0 or window <= 1:
        return arr.astype(np.float64, copy=True)
    win = int(window) | 1  # Ensure odd for symmetric lookahead
    pad = win // 2
    padded = np.pad(arr.astype(np.float64, copy=False), (pad, pad), mode="symmetric")
    views = np.lib.stride_tricks.sliding_window_view(padded, win)
    if q == 50.0:
        return np.median(views, axis=-1).astype(np.float64, copy=False)
    return np.percentile(views, q, axis=-1).astype(np.float64, copy=False)


def _gaussian_smooth_1d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Zero-phase (non-causal) Gaussian low-pass filter with reflection padding."""
    n = len(arr)
    if n <= 1 or sigma <= 1e-3:
        return arr.astype(np.float64, copy=True)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (xs / sigma) ** 2)
    kernel /= float(kernel.sum())
    padded = np.pad(arr.astype(np.float64, copy=False), (radius, radius), mode="symmetric")
    return np.convolve(padded, kernel, mode="valid").astype(np.float64, copy=False)


def _smootherstep(t: np.ndarray) -> np.ndarray:
    """C2-continuous quintic Hermite S-curve over [0, 1]."""
    tc = np.clip(t, 0.0, 1.0)
    return tc * tc * tc * (tc * (tc * 6.0 - 15.0) + 10.0)


def _estimate_fps(pts: Sequence[float], fallback_fps: float = 30.0) -> float:
    if len(pts) >= 2:
        diffs = np.diff(np.asarray(pts, dtype=np.float64))
        pos = diffs[diffs > 1e-4]
        if len(pos) > 0:
            med_dt = float(np.median(pos))
            if 1e-4 < med_dt < 1.0:
                return float(np.clip(1.0 / med_dt, 5.0, 240.0))
    return float(max(5.0, fallback_fps or 30.0))


def _interpolate_missing(values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Linearly interpolate missing entries from valid entries (edge-extrapolated)."""
    out = values.astype(np.float64, copy=True)
    idx = np.flatnonzero(valid_mask)
    if len(idx) == 0:
        return out
    if len(idx) == len(values):
        return out
    all_idx = np.arange(len(values), dtype=np.float64)
    return np.interp(all_idx, idx.astype(np.float64), values[idx]).astype(np.float64)


def _extract_anchors(
    raw_centers: Sequence[tuple[float, float]],
    bboxes: Sequence[tuple[float, float, float, float] | None],
    fps: float,
    anchor_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Compute (anchor_x, anchor_y, w_ref, head_y1, has_any_bbox) for all frames."""
    n = len(raw_centers)
    raw_x = np.array([float(c[0]) for c in raw_centers], dtype=np.float64)
    raw_y = np.array([float(c[1]) for c in raw_centers], dtype=np.float64)

    has_bbox = np.zeros(n, dtype=bool)
    bx1 = np.zeros(n, dtype=np.float64)
    by1 = np.zeros(n, dtype=np.float64)
    bx2 = np.zeros(n, dtype=np.float64)
    by2 = np.zeros(n, dtype=np.float64)
    bcx = raw_x.copy()
    bcy = raw_y.copy()
    bw = np.zeros(n, dtype=np.float64)

    for i, bb in enumerate(bboxes):
        if bb is not None and len(bb) == 4:
            x1, y1, x2, y2 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
            if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                has_bbox[i] = True
                bx1[i], by1[i], bx2[i], by2[i] = x1, y1, x2, y2
                bcx[i] = 0.5 * (x1 + x2)
                bcy[i] = 0.5 * (y1 + y2)
                bw[i] = x2 - x1

    has_any_bbox = bool(np.any(has_bbox))
    if not has_any_bbox:
        return raw_x, raw_y, np.zeros(n, dtype=np.float64), raw_y.copy(), False

    # Interpolate bbox width and head-top y1 across occluded/interpolated gaps
    bw_interp = _interpolate_missing(bw, has_bbox)
    # Estimate head_y1 on missing frames using median (raw_y - by1) offset
    valid_offset = float(np.median(raw_y[has_bbox] - by1[has_bbox]))
    head_y1 = np.where(has_bbox, by1, raw_y - valid_offset)

    # Baseline torso/body width via rolling 40th percentile (robust against arm extensions)
    w_win = max(5, int(round(1.8 * fps))) | 1
    w_ref = _rolling_percentile_1d(bw_interp, w_win, q=40.0)
    w_ref = np.maximum(1.0, w_ref)

    if anchor_mode != ANCHOR_SMART_CORE:
        return bcx, bcy, w_ref, head_y1, True

    # Smart Core (Anti-Arm-Sway):
    # Identify normal-width frames where arms are not extended laterally, build a
    # core reference trajectory, and clamp wide-bbox frames to stay inside the
    # body core bounds [x1 + 0.5*w_ref, x2 - 0.5*w_ref].
    normal_mask = has_bbox & (bw <= 1.12 * w_ref)
    if np.any(normal_mask):
        cx_ref = _interpolate_missing(bcx, normal_mask)
        ref_win = max(3, int(round(0.35 * fps))) | 1
        cx_ref = _rolling_percentile_1d(cx_ref, ref_win, q=50.0)
    else:
        ref_win = max(5, int(round(0.6 * fps))) | 1
        cx_ref = _rolling_percentile_1d(bcx, ref_win, q=50.0)

    core_x = bcx.copy()
    wide_mask = has_bbox & (bw > 1.10 * w_ref)
    if np.any(wide_mask):
        core_lo = bx1 + 0.5 * w_ref
        core_hi = bx2 - 0.5 * w_ref
        # Guard against edge numerical inversions
        lo_safe = np.minimum(core_lo, core_hi)
        hi_safe = np.maximum(core_lo, core_hi)
        core_x[wide_mask] = np.clip(cx_ref[wide_mask], lo_safe[wide_mask], hi_safe[wide_mask])

    # Short rolling median suppresses residual single-frame arm/pose jitter
    med_win = max(3, int(round(0.20 * fps))) | 1
    anchor_x = _rolling_percentile_1d(core_x, med_win, q=50.0)
    anchor_y = _rolling_percentile_1d(bcy, med_win, q=50.0)
    return anchor_x, anchor_y, w_ref, head_y1, True


def _find_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive (start, end) index runs where boolean mask is True."""
    n = len(mask)
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if mask[i]:
            start = i
            while i + 1 < n and mask[i + 1]:
                i += 1
            runs.append((start, i))
        i += 1
    return runs


def _apply_log_deadband_1d(log_vals: np.ndarray, log_dz: float) -> np.ndarray:
    """Symmetric hysteresis deadband in log space to suppress breathing/bobbing."""
    n = len(log_vals)
    if n == 0 or log_dz <= 1e-6:
        return log_vals.astype(np.float64, copy=True)

    def _pass(arr: np.ndarray) -> np.ndarray:
        out = np.empty(n, dtype=np.float64)
        held = float(arr[0])
        out[0] = held
        for i in range(1, n):
            v = float(arr[i])
            if v > held + log_dz:
                held = v - log_dz
            elif v < held - log_dz:
                held = v + log_dz
            out[i] = held
        return out

    fwd = _pass(log_vals)
    bwd = _pass(log_vals[::-1])[::-1]
    return 0.5 * (fwd + bwd)


def _clamp_log_rate_1d(log_vals: np.ndarray, max_step: float) -> np.ndarray:
    """Forward+backward slew-rate clamp in log space to prevent jarring zoom jumps."""
    n = len(log_vals)
    if n <= 1 or max_step <= 1e-6:
        return log_vals.astype(np.float64, copy=True)
    fwd = log_vals.astype(np.float64, copy=True)
    for i in range(1, n):
        diff = fwd[i] - fwd[i - 1]
        if diff > max_step:
            fwd[i] = fwd[i - 1] + max_step
        elif diff < -max_step:
            fwd[i] = fwd[i - 1] - max_step
    bwd = fwd.copy()
    for i in range(n - 2, -1, -1):
        diff = bwd[i] - bwd[i + 1]
        if diff > max_step:
            bwd[i] = bwd[i + 1] + max_step
        elif diff < -max_step:
            bwd[i] = bwd[i + 1] - max_step
    return 0.5 * (fwd + bwd)


def solve_auto_zoom_curve(
    bboxes: Sequence[tuple[float, float, float, float] | None],
    src_w: int,
    src_h: int,
    params: TransformParams,
    config: TrajectoryStabilizationConfig,
    fps: float = 30.0,
) -> np.ndarray:
    """Compute anti-breathing dynamic zoom curve from subject bbox heights.

    Pipeline: missing-frame interpolation -> large-window rolling median ->
    symmetric relative-height deadband (~±8%) -> heavy log-space Gaussian damping
    with rate limit. Guarantees effective_max = max(base_zoom, max_zoom).
    """
    n = len(bboxes)
    base_zoom = max(1.0, float(params.zoom))
    effective_max = max(base_zoom, max(1.0, float(config.auto_zoom_max_zoom)))
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if not config.auto_zoom:
        return np.full(n, base_zoom, dtype=np.float64)

    has_bbox = np.zeros(n, dtype=bool)
    bh = np.zeros(n, dtype=np.float64)
    for i, bb in enumerate(bboxes):
        if bb is not None and len(bb) == 4:
            x1, y1, x2, y2 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
            if x2 > x1 + 1.0 and y2 > y1 + 2.0:
                has_bbox[i] = True
                bh[i] = y2 - y1

    if not np.any(has_bbox):
        return np.full(n, base_zoom, dtype=np.float64)

    eff_fps = float(max(5.0, fps or 30.0))
    bh_interp = _interpolate_missing(bh, has_bbox)

    # Match exact scale denominator used in compute_clamped_affine()
    w_out = max(2, int(params.output_width))
    h_out = max(2, int(params.output_height))
    margin = 0.5 if (src_w > 4 and src_h > 4) else 0.0
    avail_w = float(src_w - 1) - 2.0 * margin
    avail_h = float(src_h - 1) - 2.0 * margin
    s_base = min(avail_w / float(w_out), avail_h / float(h_out))
    crop_h_base = max(4.0, s_base * float(h_out))

    # Stage 1: Large-window rolling median rejects 1-2s arm raises, jumps, and squats
    damping = float(np.clip(config.auto_zoom_damping, 0.5, 2.0))
    med_sec = float(np.clip(2.4 * damping, 1.4, 4.5))
    med_win = max(5, int(round(med_sec * eff_fps))) | 1
    h_med = np.maximum(4.0, _rolling_percentile_1d(bh_interp, med_win, q=50.0))

    # Stage 2: Symmetric relative-height hysteresis deadband (±8% default)
    dz = float(np.clip(config.auto_zoom_deadzone, 0.0, 0.25))
    log_h = np.log(h_med)
    log_dz = math.log(1.0 + dz) if dz > 1e-6 else 0.0
    log_held = _apply_log_deadband_1d(log_h, log_dz)
    h_held = np.maximum(4.0, np.exp(log_held))

    # Stage 3: Desired zoom clamped to [base_zoom, effective_max] + heavy log-zoom damping
    target_ratio = float(np.clip(config.auto_zoom_target_height, 0.50, 0.85))
    z_raw = (target_ratio * crop_h_base) / h_held
    z_clamped = np.clip(z_raw, base_zoom, effective_max)

    log_z = np.log(z_clamped)
    sigma = max(2.0, 0.85 * damping * eff_fps)
    log_z = _gaussian_smooth_1d(log_z, sigma=sigma)

    # Slew-rate guard prevents abrupt zoom pulls on sudden tracking jumps
    max_rate_per_sec = 0.45 / max(0.5, damping)
    log_z = _clamp_log_rate_1d(log_z, max_rate_per_sec / eff_fps)

    return np.clip(np.exp(log_z), base_zoom, effective_max)


def solve_stabilized_trajectory(
    raw_centers: Sequence[tuple[float, float]],
    smoothed_centers: Sequence[tuple[float, float]],
    bboxes: Sequence[tuple[float, float, float, float] | None],
    pts: Sequence[float],
    src_w: int,
    src_h: int,
    params: TransformParams,
    config: TrajectoryStabilizationConfig,
    fps: float = 30.0,
) -> TrajectorySolveResult:
    """Offline non-causal dual-state Stationary Lock + heavy Y-axis damping + Auto Zoom solver.

    When `stationary_lock`, `vertical_lock`, and `auto_zoom` are all False, returns
    `smoothed_centers` completely unchanged (100% v1 parity).
    """
    n = len(smoothed_centers)
    crop_w, crop_h, min_cx, max_cx, min_cy, max_cy = compute_crop_dimensions(src_w, src_h, params)

    if n == 0:
        return TrajectorySolveResult(
            centers=[],
            states=[],
            anchor_centers=[],
            crop_width=crop_w,
            crop_height=crop_h,
            zooms=[] if config.auto_zoom else None,
        )

    # Strict v1 no-op when all stabilization & auto-zoom switches are disabled
    if not config.is_active():
        base_centers = [(float(c[0]), float(c[1])) for c in smoothed_centers]
        return TrajectorySolveResult(
            centers=base_centers,
            states=[STABILIZATION_FOLLOWING] * n,
            anchor_centers=list(base_centers),
            crop_width=crop_w,
            crop_height=crop_h,
            zooms=None,
        )

    eff_fps = _estimate_fps(pts, fallback_fps=fps)

    # Optional per-frame Auto Zoom curve + matching crop dimensions
    zoom_arr: np.ndarray | None = None
    if config.auto_zoom:
        zoom_arr = solve_auto_zoom_curve(
            bboxes=bboxes,
            src_w=src_w,
            src_h=src_h,
            params=params,
            config=config,
            fps=eff_fps,
        )
        crop_w_arr = np.empty(n, dtype=np.float64)
        crop_h_arr = np.empty(n, dtype=np.float64)
        min_cx_arr = np.empty(n, dtype=np.float64)
        max_cx_arr = np.empty(n, dtype=np.float64)
        for i in range(n):
            fp = TransformParams(
                output_width=params.output_width,
                output_height=params.output_height,
                zoom=float(zoom_arr[i]),
                rotation_deg=params.rotation_deg,
                headroom_x=params.headroom_x,
                headroom_y=params.headroom_y,
                interpolation=params.interpolation,
            )
            cw_i, ch_i, minx_i, maxx_i, _, _ = compute_crop_dimensions(src_w, src_h, fp)
            crop_w_arr[i] = cw_i
            crop_h_arr[i] = ch_i
            min_cx_arr[i] = minx_i
            max_cx_arr[i] = maxx_i
        crop_w_ref = float(np.median(crop_w_arr))
    else:
        crop_w_arr = np.full(n, crop_w, dtype=np.float64)
        crop_h_arr = np.full(n, crop_h, dtype=np.float64)
        min_cx_arr = np.full(n, min_cx, dtype=np.float64)
        max_cx_arr = np.full(n, max_cx, dtype=np.float64)
        crop_w_ref = crop_w

    anchor_x, anchor_y, w_ref, head_y1, has_any_bbox = _extract_anchors(
        raw_centers=raw_centers,
        bboxes=bboxes,
        fps=eff_fps,
        anchor_mode=config.anchor_mode,
    )

    base_x = np.array([float(c[0]) for c in smoothed_centers], dtype=np.float64)
    base_y = np.array([float(c[1]) for c in smoothed_centers], dtype=np.float64)

    # ------------------------------------------------------------------
    # X-Axis: Non-Causal Dual-State Stationary Lock (LOCKED / FOLLOWING)
    # ------------------------------------------------------------------
    states = [STABILIZATION_FOLLOWING] * n
    cam_x = base_x.copy()

    if config.stationary_lock:
        dz_ratio = float(np.clip(config.deadzone_width_ratio, 0.04, 0.20))
        dz_radius_ref = 0.5 * dz_ratio * crop_w_ref
        dz_radius_arr = 0.5 * dz_ratio * crop_w_arr
        safety_margin = float(np.clip(config.safety_margin_ratio, 0.02, 0.30))
        safe_half_w_arr = np.maximum(1.0, (0.5 - safety_margin) * crop_w_arr)

        # Subject face/core half-width for safety boundary checks
        r_core = (
            np.minimum(0.08 * crop_w_arr, 0.20 * w_ref)
            if has_any_bbox
            else np.zeros(n, dtype=np.float64)
        )
        # Ensure safety span always strictly exceeds deadzone radius
        max_safe_dev = np.maximum(dz_radius_arr * 1.15, safe_half_w_arr - r_core)

        def _eff_cam_x_at(idx: int, cx_val: float) -> float:
            shifted = cx_val + float(params.headroom_x) * float(crop_w_arr[idx])
            mn = float(min_cx_arr[idx])
            mx = float(max_cx_arr[idx])
            if mn > mx:
                return 0.5 * float(src_w - 1)
            return min(mx, max(mn, shifted))

        # 1) Non-causal centered sliding window classification (~0.8s-1.2s)
        win_n = max(3, int(round(float(np.clip(config.window_sec, 0.4, 2.5)) * eff_fps))) | 1
        half_w = win_n // 2
        locked_mask = np.zeros(n, dtype=bool)

        for i in range(n):
            lo = max(0, i - half_w)
            hi = min(n, i + half_w + 1)
            seg = anchor_x[lo:hi]
            med = float(np.median(seg))
            if float(np.max(np.abs(seg - med))) <= (float(dz_radius_arr[i]) if zoom_arr is not None else dz_radius_ref):
                locked_mask[i] = True

        # 2) Iterative segment refinement: enforce robust median drift & 10% edge safety
        min_lock_n = max(2, int(round(max(0.1, config.min_lock_sec) * eff_fps)))
        for _ in range(12):
            changed = False
            runs = _find_true_runs(locked_mask)
            for s, e in runs:
                if (e - s + 1) < min_lock_n:
                    locked_mask[s : e + 1] = False
                    changed = True
                    continue
                lock_x = float(np.median(anchor_x[s : e + 1]))
                for idx in range(s, e + 1):
                    eff_lock_x = _eff_cam_x_at(idx, lock_x)
                    dev_lock = abs(anchor_x[idx] - lock_x)
                    dev_edge = abs(anchor_x[idx] - eff_lock_x)
                    if dev_lock > float(dz_radius_arr[idx]) * 1.15 or dev_edge > max_safe_dev[idx]:
                        locked_mask[idx] = False
                        changed = True
            if not changed:
                break

        # 3) Build smooth non-causal following trajectory for FOLLOWING segments
        follow_sigma = max(1.0, 0.12 * eff_fps)
        follow_x = _gaussian_smooth_1d(anchor_x, sigma=follow_sigma)

        # Assign constant robust median on LOCKED segments
        cam_x = follow_x.copy()
        locked_runs = _find_true_runs(locked_mask)
        for s, e in locked_runs:
            lock_x = float(np.median(anchor_x[s : e + 1]))
            cam_x[s : e + 1] = lock_x

        # 4) Smooth S-curve transitions (~0.35s-0.5s) across FOLLOWING gaps
        trans_n = max(2, int(round(float(np.clip(config.transition_sec, 0.15, 1.0)) * eff_fps)))
        following_runs = _find_true_runs(~locked_mask)

        for gs, ge in following_runs:
            gap_len = ge - gs + 1
            has_left = gs > 0 and locked_mask[gs - 1]
            has_right = ge < n - 1 and locked_mask[ge + 1]
            left_x = float(cam_x[gs - 1]) if has_left else 0.0
            right_x = float(cam_x[ge + 1]) if has_right else 0.0

            if has_left and has_right and gap_len <= trans_n:
                # Short bridge directly between two locked anchors via pure S-curve
                t = np.linspace(1.0, float(gap_len), gap_len) / float(gap_len + 1)
                w = _smootherstep(t)
                cam_x[gs : ge + 1] = (1.0 - w) * left_x + w * right_x
            else:
                seg = follow_x[gs : ge + 1].copy()
                if has_left and has_right:
                    l_in = min(trans_n, gap_len // 2)
                    l_out = min(trans_n, gap_len - l_in)
                elif has_left:
                    l_in = min(trans_n, gap_len)
                    l_out = 0
                elif has_right:
                    l_in = 0
                    l_out = min(trans_n, gap_len)
                else:
                    l_in = 0
                    l_out = 0

                if l_in > 0:
                    t_in = np.linspace(1.0, float(l_in), l_in) / float(l_in + 1)
                    w_in = _smootherstep(t_in)
                    seg[:l_in] = (1.0 - w_in) * left_x + w_in * seg[:l_in]

                if l_out > 0:
                    t_out = np.linspace(1.0, float(l_out), l_out) / float(l_out + 1)
                    w_out = _smootherstep(t_out)
                    seg[gap_len - l_out :] = (1.0 - w_out) * seg[gap_len - l_out :] + w_out * right_x

                cam_x[gs : ge + 1] = seg

        # 5) Final safety boundary guarantee: subject core never violates 10% crop margin
        headroom_px_x_arr = float(params.headroom_x) * crop_w_arr
        pulled_any = False
        for i in range(n):
            eff_cx = _eff_cam_x_at(i, float(cam_x[i]))
            allowed = float(max_safe_dev[i])
            if anchor_x[i] - eff_cx > allowed:
                needed_eff = anchor_x[i] - allowed
                cam_x[i] = needed_eff - float(headroom_px_x_arr[i])
                locked_mask[i] = False
                pulled_any = True
            elif eff_cx - anchor_x[i] > allowed:
                needed_eff = anchor_x[i] + allowed
                cam_x[i] = needed_eff - float(headroom_px_x_arr[i])
                locked_mask[i] = False
                pulled_any = True

        if pulled_any:
            # Smooth only unlocked frames lightly, then re-enforce safety clamp
            cam_x_sm = _gaussian_smooth_1d(cam_x, sigma=max(0.8, 0.05 * eff_fps))
            cam_x = np.where(locked_mask, cam_x, cam_x_sm)
            for i in range(n):
                if locked_mask[i]:
                    continue
                eff_cx = _eff_cam_x_at(i, float(cam_x[i]))
                allowed = float(max_safe_dev[i])
                if anchor_x[i] - eff_cx > allowed:
                    cam_x[i] = (anchor_x[i] - allowed) - float(headroom_px_x_arr[i])
                elif eff_cx - anchor_x[i] > allowed:
                    cam_x[i] = (anchor_x[i] + allowed) - float(headroom_px_x_arr[i])

        states = [STABILIZATION_LOCKED if bool(m) else STABILIZATION_FOLLOWING for m in locked_mask]

    # ------------------------------------------------------------------
    # Y-Axis: Vertical Lock / Heavy Y-Damping (reuses v1 headroom_y)
    # ------------------------------------------------------------------
    cam_y = base_y.copy()
    if config.vertical_lock:
        y_win = max(5, int(round(max(0.5, config.y_damping_window_sec) * eff_fps))) | 1
        y_sigma = max(2.0, 0.45 * eff_fps)

        if has_any_bbox:
            # Heavily damp head-top y1 to eliminate jump/bounce jitter
            y1_med = _rolling_percentile_1d(head_y1, y_win, q=50.0)
            y1_smooth = _gaussian_smooth_1d(y1_med, sigma=y_sigma)
            # Apply vertical lock deadzone: if total smoothed vertical drift stays within
            # 3% of crop height, hold Y steady at the clip median for true tripod feel.
            y1_clip_med = float(np.median(y1_smooth))
            crop_h_ref = float(np.median(crop_h_arr))
            if float(np.max(np.abs(y1_smooth - y1_clip_med))) <= 0.03 * crop_h_ref:
                y1_smooth = np.full(n, y1_clip_med, dtype=np.float64)

            # Offset so that with headroom_y=0.0, head top sits at 10% from crop top
            # (crop_top = cam_y - headroom_y*crop_h - 0.5*crop_h => y1 - crop_top = (base + headroom_y)*crop_h)
            base_offset_ratio = 0.5 - float(config.y_head_top_base_ratio)
            cam_y = y1_smooth + base_offset_ratio * crop_h_arr

            # Vertical safety guard: keep actual head top safely inside top margin,
            # while relaxing the guard when the user explicitly raises the subject upward (headroom_y < 0).
            headroom_px_y_arr = float(params.headroom_y) * crop_h_arr
            desired_top_ratio = float(config.y_head_top_base_ratio) + float(params.headroom_y)
            if float(params.headroom_y) < 0.0:
                top_guard_ratio = min(0.04, max(-0.08, desired_top_ratio - 0.02))
            else:
                top_guard_ratio = 0.04
            top_guard_arr = top_guard_ratio * crop_h_arr
            bot_guard_arr = 0.55 * crop_h_arr
            adjusted = False
            for i in range(n):
                crop_top = (cam_y[i] - headroom_px_y_arr[i]) - 0.5 * crop_h_arr[i]
                min_y1 = crop_top + top_guard_arr[i]
                max_y1 = crop_top + bot_guard_arr[i]
                if head_y1[i] < min_y1:
                    cam_y[i] -= min_y1 - head_y1[i]
                    adjusted = True
                elif head_y1[i] > max_y1:
                    cam_y[i] += head_y1[i] - max_y1
                    adjusted = True
            if adjusted:
                cam_y = _gaussian_smooth_1d(cam_y, sigma=max(1.0, 0.08 * eff_fps))
                for i in range(n):
                    crop_top = (cam_y[i] - headroom_px_y_arr[i]) - 0.5 * crop_h_arr[i]
                    min_y1 = crop_top + top_guard_arr[i]
                    if head_y1[i] < min_y1:
                        cam_y[i] -= min_y1 - head_y1[i]
        else:
            y_med = _rolling_percentile_1d(anchor_y, y_win, q=50.0)
            cam_y = _gaussian_smooth_1d(y_med, sigma=y_sigma)

    centers = [(float(cam_x[i]), float(cam_y[i])) for i in range(n)]
    anchors = [(float(anchor_x[i]), float(anchor_y[i])) for i in range(n)]
    return TrajectorySolveResult(
        centers=centers,
        states=states,
        anchor_centers=anchors,
        crop_width=crop_w,
        crop_height=crop_h,
        zooms=[float(z) for z in zoom_arr] if zoom_arr is not None else None,
    )


def apply_stabilization_to_track(
    track_result: Any,
    params: TransformParams,
    config: TrajectoryStabilizationConfig,
) -> TrajectorySolveResult | None:
    """Apply offline stabilization & Auto Zoom solver in-place to TrackResult.

    Must be called AFTER v1 recompute_smoothing(). When config.is_active() is False,
    leaves track_result.frames completely untouched for 100% v1 parity.
    """
    frames = getattr(track_result, "frames", None)
    if not frames:
        setattr(track_result, "stabilization_states", [])
        setattr(track_result, "auto_zooms", [])
        return None

    if not config.is_active():
        setattr(track_result, "stabilization_states", [])
        setattr(track_result, "auto_zooms", [])
        return None

    meta = getattr(track_result, "video_meta", None)
    src_w = int(getattr(meta, "width", 1920))
    src_h = int(getattr(meta, "height", 1080))
    fps = float(getattr(meta, "fps", 30.0) or 30.0)

    has_disabled = any(getattr(tf, "state", "") == "untracked_disabled" for tf in frames)
    if not has_disabled:
        raw_centers = [getattr(tf, "raw_center", tf.smoothed_center) for tf in frames]
        smoothed_centers = [tf.smoothed_center for tf in frames]
        bboxes = [getattr(tf, "bbox", None) for tf in frames]
        pts = [float(getattr(tf, "pts", idx / max(1.0, fps))) for idx, tf in enumerate(frames)]

        res = solve_stabilized_trajectory(
            raw_centers=raw_centers,
            smoothed_centers=smoothed_centers,
            bboxes=bboxes,
            pts=pts,
            src_w=src_w,
            src_h=src_h,
            params=params,
            config=config,
            fps=fps,
        )
        for tf, center in zip(frames, res.centers):
            tf.smoothed_center = center
        setattr(track_result, "stabilization_states", res.states)
        setattr(track_result, "auto_zooms", list(res.zooms) if res.zooms is not None else [])
        return res

    # Segment-isolated stabilization & Auto Zoom prevents cross-cut bleed across deleted gaps
    n = len(frames)
    all_states = [STABILIZATION_FOLLOWING] * n
    all_anchors = [getattr(tf, "raw_center", tf.smoothed_center) for tf in frames]
    all_centers = [tf.smoothed_center for tf in frames]
    all_zooms: list[float] | None = (
        [max(1.0, float(params.zoom))] * n if config.auto_zoom else None
    )
    crop_w, crop_h, _, _, _, _ = compute_crop_dimensions(src_w, src_h, params)

    i = 0
    while i < n:
        if getattr(frames[i], "state", "") == "untracked_disabled":
            i += 1
            continue
        start = i
        while i < n and getattr(frames[i], "state", "") != "untracked_disabled":
            i += 1
        sl = frames[start:i]
        sub_res = solve_stabilized_trajectory(
            raw_centers=[getattr(tf, "raw_center", tf.smoothed_center) for tf in sl],
            smoothed_centers=[tf.smoothed_center for tf in sl],
            bboxes=[getattr(tf, "bbox", None) for tf in sl],
            pts=[float(getattr(tf, "pts", (start + k) / max(1.0, fps))) for k, tf in enumerate(sl)],
            src_w=src_w,
            src_h=src_h,
            params=params,
            config=config,
            fps=fps,
        )
        for k, (tf, center) in enumerate(zip(sl, sub_res.centers)):
            tf.smoothed_center = center
            all_centers[start + k] = center
            all_states[start + k] = sub_res.states[k]
            all_anchors[start + k] = sub_res.anchor_centers[k]
            if all_zooms is not None and sub_res.zooms is not None:
                all_zooms[start + k] = float(sub_res.zooms[k])

    setattr(track_result, "stabilization_states", all_states)
    setattr(track_result, "auto_zooms", list(all_zooms) if all_zooms is not None else [])
    return TrajectorySolveResult(
        centers=all_centers,
        states=all_states,
        anchor_centers=all_anchors,
        crop_width=crop_w,
        crop_height=crop_h,
        zooms=all_zooms,
    )
