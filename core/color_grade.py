"""Unified float32 Color Grading Engine + White Balance Eyedropper (CPU NumPy & optional CUDA)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .paths import is_force_cpu, safe_cuda_available

# Rec.709 luminance weights
_LUMA_R = 0.2126
_LUMA_G = 0.7152
_LUMA_B = 0.0722

# Log-space slider scaling constants for invertible Temperature/Tint <-> RGB gains
_K_TEMP = 0.006
_K_TINT = 0.005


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

    def is_identity(self, tol: float = 1e-6) -> bool:
        return (
            abs(self.temperature) <= tol
            and abs(self.tint) <= tol
            and abs(self.exposure) <= tol
            and abs(self.contrast) <= tol
            and abs(self.highlights) <= tol
            and abs(self.shadows) <= tol
            and abs(self.saturation) <= tol
            and abs(self.vibrance) <= tol
        )

    def to_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ColorGradeParams:
        return cls(
            temperature=float(data.get("temperature", 0.0)),
            tint=float(data.get("tint", 0.0)),
            exposure=float(data.get("exposure", 0.0)),
            contrast=float(data.get("contrast", 0.0)),
            highlights=float(data.get("highlights", 0.0)),
            shadows=float(data.get("shadows", 0.0)),
            saturation=float(data.get("saturation", 0.0)),
            vibrance=float(data.get("vibrance", 0.0)),
        )


@dataclass
class WhiteBalancePickResult:
    """Result of sampling a 5x5 patch for neutral white balance calculation."""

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


def pick_white_balance(
    ungraded_frame_bgr: np.ndarray,
    x: int,
    y: int,
    patch_size: int = 5,
) -> WhiteBalancePickResult:
    """Sample a 5x5 patch on the ungraded frame at (x, y) and compute neutral WB gains."""
    h, w = ungraded_frame_bgr.shape[:2]
    cx = max(0, min(w - 1, int(x)))
    cy = max(0, min(h - 1, int(y)))
    half = max(0, patch_size // 2)

    x0 = max(0, cx - half)
    x1 = min(w, cx + half + 1)
    y0 = max(0, cy - half)
    y1 = min(h, cy + half + 1)

    patch_bgr = ungraded_frame_bgr[y0:y1, x0:x1].astype(np.float32)
    mean_b, mean_g, mean_r = [float(v) for v in patch_bgr.mean(axis=(0, 1))]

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

    # Re-normalize strictly by Rec.709 luminance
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


def _apply_grade_numpy(frame_bgr: np.ndarray, params: ColorGradeParams) -> np.ndarray:
    img = frame_bgr.astype(np.float32) * (1.0 / 255.0)

    # 1. White Balance gains (BGR channel order)
    if abs(params.temperature) > 1e-6 or abs(params.tint) > 1e-6:
        g_r, g_g, g_b = temp_tint_to_rgb_gains(params.temperature, params.tint)
        gains = np.array([g_b, g_g, g_r], dtype=np.float32).reshape(1, 1, 3)
        img *= gains

    # 2. Exposure (EV stops)
    if abs(params.exposure) > 1e-6:
        img *= np.float32(2.0 ** float(params.exposure))

    np.clip(img, 0.0, 1.0, out=img)

    # 3. Highlights & Shadows (smooth luma masks preserving hue/chroma ratios)
    if abs(params.highlights) > 1e-6 or abs(params.shadows) > 1e-6:
        luma = (
            _LUMA_B * img[:, :, 0] + _LUMA_G * img[:, :, 1] + _LUMA_R * img[:, :, 2]
        )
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
        img *= ratio[:, :, None]
        # Pure black pixels raised by positive shadows
        if params.shadows > 0.0:
            near_black = (luma <= 1e-4)[:, :, None]
            img = np.where(near_black, new_luma[:, :, None], img)
        np.clip(img, 0.0, 1.0, out=img)

    # 4. Contrast (pivoted around 0.5)
    if abs(params.contrast) > 1e-6:
        c = max(-99.0, min(100.0, float(params.contrast))) / 100.0
        # Smooth slope: 0.35 at -100, 1.0 at 0, 2.0 at +100
        slope = np.float32(1.0 + c if c >= 0.0 else 1.0 + 0.65 * c)
        img = (img - 0.5) * slope + 0.5
        np.clip(img, 0.0, 1.0, out=img)

    # 5. Vibrance (saturation-weighted boost, softer on already vivid pixels)
    if abs(params.vibrance) > 1e-6:
        vib = float(params.vibrance) / 100.0
        luma = (
            _LUMA_B * img[:, :, 0] + _LUMA_G * img[:, :, 1] + _LUMA_R * img[:, :, 2]
        )
        max_c = img.max(axis=2)
        min_c = img.min(axis=2)
        sat_est = np.where(max_c > 1e-5, (max_c - min_c) / np.maximum(max_c, 1e-5), 0.0)
        weight = np.maximum(0.0, 1.0 + vib * (1.0 - sat_est))
        img = luma[:, :, None] + (img - luma[:, :, None]) * weight[:, :, None]
        np.clip(img, 0.0, 1.0, out=img)

    # 6. Saturation (Rec.709 luma mix)
    if abs(params.saturation) > 1e-6:
        sat_scale = np.float32(max(0.0, 1.0 + float(params.saturation) / 100.0))
        luma = (
            _LUMA_B * img[:, :, 0] + _LUMA_G * img[:, :, 1] + _LUMA_R * img[:, :, 2]
        )[:, :, None]
        img = luma + (img - luma) * sat_scale
        np.clip(img, 0.0, 1.0, out=img)

    return np.clip(np.rint(img * 255.0), 0.0, 255.0).astype(np.uint8)


def apply_grade_tensor(t: "Any", params: ColorGradeParams) -> "Any":
    """Apply float32 color grading on a (H, W, 3) BGR tensor in [0.0, 1.0] on its active device."""
    import torch

    if params.is_identity():
        return t

    dev = t.device
    if abs(params.temperature) > 1e-6 or abs(params.tint) > 1e-6:
        g_r, g_g, g_b = temp_tint_to_rgb_gains(params.temperature, params.tint)
        gains = torch.tensor([g_b, g_g, g_r], device=dev, dtype=torch.float32).view(1, 1, 3)
        t = t * gains

    if abs(params.exposure) > 1e-6:
        t = t * (2.0 ** float(params.exposure))

    t = t.clamp_(0.0, 1.0)

    if abs(params.highlights) > 1e-6 or abs(params.shadows) > 1e-6:
        luma = _LUMA_B * t[:, :, 0] + _LUMA_G * t[:, :, 1] + _LUMA_R * t[:, :, 2]
        new_luma = luma.clone()

        if abs(params.shadows) > 1e-6:
            sh_amt = float(params.shadows) / 100.0
            sh_mask = (1.0 - luma).pow(2)
            if sh_amt >= 0.0:
                new_luma = new_luma + sh_amt * 0.45 * sh_mask * (1.0 - luma)
            else:
                new_luma = new_luma + sh_amt * 0.45 * sh_mask * luma

        if abs(params.highlights) > 1e-6:
            hi_amt = float(params.highlights) / 100.0
            hi_mask = luma.pow(2)
            if hi_amt >= 0.0:
                new_luma = new_luma + hi_amt * 0.45 * hi_mask * (1.0 - luma)
            else:
                new_luma = new_luma + hi_amt * 0.45 * hi_mask * luma

        new_luma = new_luma.clamp_(0.0, 1.0)
        ratio = torch.where(luma > 1e-4, new_luma / luma.clamp_min(1e-4), torch.ones_like(luma))
        t = t * ratio.unsqueeze(2)
        if params.shadows > 0.0:
            near_black = (luma <= 1e-4).unsqueeze(2)
            t = torch.where(near_black, new_luma.unsqueeze(2), t)
        t = t.clamp_(0.0, 1.0)

    if abs(params.contrast) > 1e-6:
        c = max(-99.0, min(100.0, float(params.contrast))) / 100.0
        slope = 1.0 + c if c >= 0.0 else 1.0 + 0.65 * c
        t = ((t - 0.5) * slope + 0.5).clamp_(0.0, 1.0)

    if abs(params.vibrance) > 1e-6:
        vib = float(params.vibrance) / 100.0
        luma = _LUMA_B * t[:, :, 0] + _LUMA_G * t[:, :, 1] + _LUMA_R * t[:, :, 2]
        max_c = t.max(dim=2).values
        min_c = t.min(dim=2).values
        sat_est = torch.where(
            max_c > 1e-5, (max_c - min_c) / max_c.clamp_min(1e-5), torch.zeros_like(max_c)
        )
        weight = (1.0 + vib * (1.0 - sat_est)).clamp_min(0.0)
        luma3 = luma.unsqueeze(2)
        t = (luma3 + (t - luma3) * weight.unsqueeze(2)).clamp_(0.0, 1.0)

    if abs(params.saturation) > 1e-6:
        sat_scale = max(0.0, 1.0 + float(params.saturation) / 100.0)
        luma3 = (_LUMA_B * t[:, :, 0] + _LUMA_G * t[:, :, 1] + _LUMA_R * t[:, :, 2]).unsqueeze(2)
        t = (luma3 + (t - luma3) * sat_scale).clamp_(0.0, 1.0)

    return t


def _apply_grade_torch_cuda(frame_bgr: np.ndarray, params: ColorGradeParams) -> np.ndarray:
    import torch

    with torch.inference_mode():
        t = torch.from_numpy(frame_bgr).to(device="cuda", dtype=torch.float32) * (1.0 / 255.0)
        t = apply_grade_tensor(t, params)
        out = torch.round(t * 255.0).clamp(0.0, 255.0).to(torch.uint8)
        return out.cpu().numpy()


def apply_grade(
    frame_bgr: np.ndarray,
    params: ColorGradeParams,
    use_gpu: bool = False,
) -> np.ndarray:
    """Apply float32 color grading (shared by preview and export for 100% parity)."""
    if params.is_identity():
        return frame_bgr

    if use_gpu and not is_force_cpu() and safe_cuda_available()[0]:
        try:
            return _apply_grade_torch_cuda(frame_bgr, params)
        except Exception:
            pass

    return _apply_grade_numpy(frame_bgr, params)
