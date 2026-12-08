"""Single-pass sub-pixel reframing transform with zero-black-corner boundary clamping."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


ASPECT_PRESETS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "4:5": (1080, 1350),
    "1:1": (1080, 1080),
    "16:9": (1920, 1080),
    "3:4": (1080, 1440),
}

RESOLUTION_PRESETS: dict[str, list[tuple[str, int, int]]] = {
    "9:16": [
        ("1080x1920 (Full HD)", 1080, 1920),
        ("1216x2160 (Native 4K Crop)", 1216, 2160),
        ("1440x2560 (2K QHD)", 1440, 2560),
        ("2160x3840 (4K UHD)", 2160, 3840),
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
