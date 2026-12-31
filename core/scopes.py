"""Pure NumPy Rec.709 Vectorscope computation engine (zero Qt dependency)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

REC709_KR = 0.2126
REC709_KG = 0.7152
REC709_KB = 0.0722

# Standard Rec.709 / SMPTE I-Line skin tone indicator angle (degrees from +Cb axis CCW)
SKIN_TONE_ANGLE_DEG = 123.0

# Max Cb/Cr radius plotted at normalized unit circle r = 1.0 (100% primaries stay inside)
VECTORSCOPE_LIMIT = 0.60


def rgb_to_rec709_cbcr(r: float, g: float, b: float) -> tuple[float, float]:
    """Convert normalized RGB [0..1] to Rec.709 (Cb, Cr) in [-0.5..+0.5]."""
    y = REC709_KR * r + REC709_KG * g + REC709_KB * b
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748
    return (float(cb), float(cr))


def cbcr_angle_deg(cb: float, cr: float) -> float:
    """Return counter-clockwise angle in degrees [0, 360) with +Cb=0 deg and +Cr=90 deg."""
    return math.degrees(math.atan2(cr, cb)) % 360.0


def normalize_roi(
    roi: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float] | None:
    """Clamp a normalized (x, y, w, h) ROI safely inside [0.0, 1.0]."""
    if roi is None or len(roi) != 4:
        return None
    x, y, w, h = (float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3]))
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(w) and math.isfinite(h)):
        return None
    w = max(0.01, min(1.0, abs(w)))
    h = max(0.01, min(1.0, abs(h)))
    x = max(0.0, min(1.0 - w, x))
    y = max(0.0, min(1.0 - h, y))
    return (x, y, w, h)


def make_click_skin_roi(
    nx: float,
    ny: float,
    box_size: float = 0.08,
) -> tuple[float, float, float, float]:
    """Build a normalized square ROI centered on (nx, ny) and clamped inside [0.0, 1.0]."""
    s = max(0.02, min(1.0, float(box_size)))
    cx = max(0.0, min(1.0, float(nx)))
    cy = max(0.0, min(1.0, float(ny)))
    x = max(0.0, min(1.0 - s, cx - s * 0.5))
    y = max(0.0, min(1.0 - s, cy - s * 0.5))
    return (x, y, s, s)


@dataclass(frozen=True)
class VectorscopeTarget:
    """Rec.709 75% saturation graticule target point."""

    code: str
    rgb_75: tuple[float, float, float]
    cb: float
    cr: float
    u: float
    v: float
    angle_deg: float
    color_hex: str


def _make_target(code: str, rgb_75: tuple[float, float, float], color_hex: str) -> VectorscopeTarget:
    cb, cr = rgb_to_rec709_cbcr(rgb_75[0], rgb_75[1], rgb_75[2])
    return VectorscopeTarget(
        code=code,
        rgb_75=rgb_75,
        cb=cb,
        cr=cr,
        u=cb / VECTORSCOPE_LIMIT,
        v=cr / VECTORSCOPE_LIMIT,
        angle_deg=cbcr_angle_deg(cb, cr),
        color_hex=color_hex,
    )


_REC709_TARGETS_75: tuple[VectorscopeTarget, ...] = (
    _make_target("R", (0.75, 0.0, 0.0), "#EF4444"),
    _make_target("Mg", (0.75, 0.0, 0.75), "#D946EF"),
    _make_target("B", (0.0, 0.0, 0.75), "#3B82F6"),
    _make_target("Cy", (0.0, 0.75, 0.75), "#06B6D4"),
    _make_target("G", (0.0, 0.75, 0.0), "#22C55E"),
    _make_target("Yl", (0.75, 0.75, 0.0), "#EAB308"),
)


def get_rec709_targets_75() -> tuple[VectorscopeTarget, ...]:
    """Return the 6 standard Rec.709 75% primary/secondary target coordinates."""
    return _REC709_TARGETS_75


@dataclass
class VectorscopeResult:
    """Output buffers and summary stats from a single vectorscope pass."""

    rgba: np.ndarray        # (grid_size, grid_size, 4) uint8 C-contiguous
    density: np.ndarray     # (grid_size, grid_size) float32 normalized [0, 1]
    counts: np.ndarray      # (grid_size, grid_size) int32 raw sample counts
    sample_count: int
    mean_cb: float
    mean_cr: float
    mean_angle_deg: float
    roi_used: tuple[float, float, float, float] | None


def compute_vectorscope(
    frame_bgr: np.ndarray | None,
    roi: tuple[float, float, float, float] | None = None,
    grid_size: int = 128,
    max_samples: int = 28000,
) -> VectorscopeResult | None:
    """Compute a log-gain, pixel-colored Rec.709 YCbCr vectorscope density grid."""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
        return None

    h_full, w_full = frame_bgr.shape[:2]
    norm_roi = normalize_roi(roi)
    if norm_roi is not None:
        rx, ry, rw, rh = norm_roi
        x0 = max(0, min(w_full - 1, int(math.floor(rx * w_full))))
        y0 = max(0, min(h_full - 1, int(math.floor(ry * h_full))))
        x1 = max(x0 + 1, min(w_full, int(math.ceil((rx + rw) * w_full))))
        y1 = max(y0 + 1, min(h_full, int(math.ceil((ry + rh) * h_full))))
        region = frame_bgr[y0:y1, x0:x1]
    else:
        region = frame_bgr

    rh_px, rw_px = region.shape[:2]
    step = max(1, int(math.ceil(math.sqrt((rh_px * rw_px) / float(max(1000, max_samples))))))
    sub = region[::step, ::step]

    b = sub[:, :, 0].reshape(-1).astype(np.float32)
    g = sub[:, :, 1].reshape(-1).astype(np.float32)
    r = sub[:, :, 2].reshape(-1).astype(np.float32)
    inv255 = np.float32(1.0 / 255.0)
    b *= inv255
    g *= inv255
    r *= inv255

    # Exact Rec.709 Cb/Cr coefficients derived from Kr=0.2126, Kg=0.7152, Kb=0.0722
    cb = (
        np.float32(-0.11457211) * r
        + np.float32(-0.38542789) * g
        + np.float32(0.50000000) * b
    )
    cr = (
        np.float32(0.50000000) * r
        + np.float32(-0.45415291) * g
        + np.float32(-0.04584709) * b
    )

    gs = max(32, int(grid_size))
    gs_total = gs * gs
    scale_idx = np.float32((gs - 1) * 0.5 / VECTORSCOPE_LIMIT)
    half_idx = np.float32((gs - 1) * 0.5)

    gx = np.clip(np.rint(cb * scale_idx + half_idx).astype(np.int32), 0, gs - 1)
    gy = np.clip(np.rint(half_idx - cr * scale_idx).astype(np.int32), 0, gs - 1)
    flat_idx = gy * gs + gx

    counts_1d = np.bincount(flat_idx, minlength=gs_total).astype(np.int32)
    sum_r = np.bincount(flat_idx, weights=r, minlength=gs_total).astype(np.float32)
    sum_g = np.bincount(flat_idx, weights=g, minlength=gs_total).astype(np.float32)
    sum_b = np.bincount(flat_idx, weights=b, minlength=gs_total).astype(np.float32)

    nz = counts_1d > 0
    safe_cnt = np.where(nz, counts_1d.astype(np.float32), np.float32(1.0))

    avg_r = sum_r / safe_cnt
    avg_g = sum_g / safe_cnt
    avg_b = sum_b / safe_cnt

    # Log density gain keeps sparse skin-tone traces legible alongside dense backgrounds
    log_d = np.log1p(counts_1d.astype(np.float32))
    max_log = max(float(log_d.max()), 1e-6)
    norm_d = log_d / np.float32(max_log)
    vis = np.where(
        nz,
        np.clip(np.float32(0.30) + np.float32(0.70) * np.power(norm_d, np.float32(0.72)), 0.0, 1.0),
        np.float32(0.0),
    )

    peak_rgb = np.maximum(np.maximum(avg_r, avg_g), avg_b)
    # Subtle neutral floor for pure black/very dark bins so the origin dot remains visible
    low_mask = nz & (peak_rgb < np.float32(0.18))
    if np.any(low_mask):
        avg_r = np.where(low_mask, np.maximum(avg_r, np.float32(0.55)), avg_r)
        avg_g = np.where(low_mask, np.maximum(avg_g, np.float32(0.55)), avg_g)
        avg_b = np.where(low_mask, np.maximum(avg_b, np.float32(0.55)), avg_b)
        peak_rgb = np.maximum(np.maximum(avg_r, avg_g), avg_b)

    lift = np.where(
        nz & (peak_rgb > np.float32(1e-4)),
        np.clip(np.float32(0.60) / np.maximum(peak_rgb, np.float32(0.25)), np.float32(1.0), np.float32(2.2)),
        np.float32(1.0),
    )

    rgba_1d = np.empty((gs_total, 4), dtype=np.uint8)
    rgba_1d[:, 0] = np.clip(avg_r * lift * vis * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
    rgba_1d[:, 1] = np.clip(avg_g * lift * vis * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
    rgba_1d[:, 2] = np.clip(avg_b * lift * vis * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
    rgba_1d[:, 3] = np.clip(vis * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)

    mean_cb = float(cb.mean())
    mean_cr = float(cr.mean())
    return VectorscopeResult(
        rgba=np.ascontiguousarray(rgba_1d.reshape((gs, gs, 4))),
        density=norm_d.reshape((gs, gs)).astype(np.float32),
        counts=counts_1d.reshape((gs, gs)),
        sample_count=int(cb.size),
        mean_cb=mean_cb,
        mean_cr=mean_cr,
        mean_angle_deg=cbcr_angle_deg(mean_cb, mean_cr),
        roi_used=norm_roi,
    )
