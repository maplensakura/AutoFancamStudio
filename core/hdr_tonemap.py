"""Unified HDR (PQ / HLG) to SDR (BT.709) tone-mapping engine (CUDA 1D-texture & NumPy CPU).

Designed for strict cross-path color parity across:
  1. Preview Proxy generation (FFmpeg tonemap_opencl / zscale+tonemap)
  2. Direct Preview & >1.5x Hi-Res Zoom / WB Eyedropper (VideoReader / PreviewVideoStream)
  3. AI Tracking & Keyframe Sampling (FFmpegProxyReader / sampler)
  4. Final GPU & CPU Export (GPUFrameRenderer / VideoExporter)

Zero Qt dependencies. Zero overhead for ordinary SDR clips (including non-PQ/HLG BT.2020 SDR).
"""

from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .paths import get_preview_proxy_dir, safe_cuda_available

logger = logging.getLogger("autofancam.hdr")

# Nominal peak ratio relative to 100-nit SDR reference white (1000 nits / 100 nits = 10.0),
# matching FFmpeg zscale(npl=100) + tonemap=hable:desat=0:peak=10 and tonemap_opencl.
DEFAULT_TONEMAP_PEAK: float = 10.0

# 1D shaper LUT sizes (4x oversampled over 10-bit PQ/HLG code space for artifact-free shadows).
_SHAPER_SIZE: int = 4096

# Hable (Uncharted 2) filmic tone-mapping constants matching FFmpeg vf_tonemap.c.
_HABLE_A: float = 0.15
_HABLE_B: float = 0.50
_HABLE_C: float = 0.10
_HABLE_D: float = 0.20
_HABLE_E: float = 0.02
_HABLE_F: float = 0.30
_HABLE_EF: float = _HABLE_E / _HABLE_F

# Exact ITU-R BT.2020 -> BT.709 linear RGB matrix (row-major RGB -> RGB).
_BT2020_TO_BT709_RGB = np.array(
    [
        [1.66049100, -0.58764114, -0.07284986],
        [-0.12455047, 1.13289990, -0.00834942],
        [-0.01815076, -0.10057890, 1.11872966],
    ],
    dtype=np.float32,
)

# Pre-permuted BT.2020 -> BT.709 linear matrix for BGR channel order (out_bgr = in_bgr @ M_BGR.T).
# Permute indices [2, 1, 0] on both rows and columns.
_BT2020_TO_BT709_BGR = _BT2020_TO_BT709_RGB[np.ix_([2, 1, 0], [2, 1, 0])].copy()

# BT.2020 luminance weights in BGR order: (Kb=0.0593, Kg=0.6780, Kr=0.2627).
_BT2020_LUMA_BGR: tuple[float, float, float] = (0.0593, 0.6780, 0.2627)

_LUT_LOCK = threading.Lock()
_CPU_LUTS: dict[str, np.ndarray] | None = None
_GPU_LUTS: dict[str, dict[str, Any]] = {}
_GPU_GRID_CACHE: dict[tuple[str, int, int], Any] = {}


def _hable_scalar(x: float) -> float:
    return (
        (x * (_HABLE_A * x + _HABLE_C * _HABLE_B) + _HABLE_D * _HABLE_E)
        / (x * (_HABLE_A * x + _HABLE_B) + _HABLE_D * _HABLE_F)
        - _HABLE_EF
    )


def get_hdr_format(color_meta: Any) -> str | None:
    """Return 'pq' for SMPTE ST 2084, 'hlg' for ARIB STD-B67, or None for SDR."""
    if color_meta is None:
        return None
    trc = getattr(color_meta, "trc", None)
    if trc == "smpte2084":
        return "pq"
    if trc == "arib-std-b67":
        return "hlg"
    return None


def is_hdr_color(color_meta: Any) -> bool:
    """Return True strictly for PQ or HLG HDR transfer functions (never plain BT.2020 SDR)."""
    return get_hdr_format(color_meta) is not None


def _needs_bt2020_gamut_map(color_meta: Any) -> bool:
    prim = getattr(color_meta, "primaries", None)
    # Default to BT.2020 gamut for untagged HDR clips; skip matrix only if explicitly BT.709.
    return prim != "bt709"


def _build_cpu_luts() -> dict[str, np.ndarray]:
    """Lazily build high-precision 1D shaper LUTs (zero runtime pow() during frame processing)."""
    global _CPU_LUTS
    if _CPU_LUTS is not None:
        return _CPU_LUTS
    with _LUT_LOCK:
        if _CPU_LUTS is not None:
            return _CPU_LUTS

        e = np.linspace(0.0, 1.0, _SHAPER_SIZE, dtype=np.float64)

        # 1) SMPTE ST 2084 (PQ) EOTF scaled to nominal 100-nit reference white (10000 / 100 = 100.0)
        m1 = 2610.0 / 16384.0
        m2 = (2523.0 / 4096.0) * 128.0
        c1 = 3424.0 / 4096.0
        c2 = (2413.0 / 4096.0) * 32.0
        c3 = (2392.0 / 4096.0) * 32.0
        ep = np.power(e, 1.0 / m2)
        num = np.maximum(ep - c1, 0.0)
        den = np.maximum(c2 - c3 * ep, 1e-12)
        pq_lin = np.power(num / den, 1.0 / m1) * 100.0

        # 2) ARIB STD-B67 (HLG) inverse OETF -> scene-referred linear [0, 1]
        a = 0.17883277
        b = 1.0 - 4.0 * a
        c = 0.5 - a * np.log(4.0 * a)
        hlg_scene = np.where(
            e <= 0.5,
            (e * e) / 3.0,
            (np.exp((e - c) / a) + b) / 12.0,
        )
        hlg_scene = np.clip(hlg_scene, 0.0, 1.0)

        # 3) HLG OOTF gain table indexed by sqrt(Ys) in [0, 1]:
        #    gain(Ys) = 10.0 * (Ys ^ 0.2) = 10.0 * (sqrt(Ys) ^ 0.4) (1000-nit ref / 100-nit white)
        s = e
        hlg_ootf_gain = np.where(s > 0.0, 10.0 * np.power(s, 0.4), 0.0)

        # 4) Display-referred BT.1886 inverse EOTF indexed by sqrt(L) in [0, 1]:
        #    L^(1/2.4) = (sqrt(L))^(1/1.2) — matches libzimg zscale(t=bt709) & tonemap_opencl.
        bt1886_oetf = np.power(s, 1.0 / 1.2)

        _CPU_LUTS = {
            "pq_eotf": pq_lin.astype(np.float32),
            "hlg_inv_oetf": hlg_scene.astype(np.float32),
            "hlg_ootf_gain_sqrt": hlg_ootf_gain.astype(np.float32),
            "bt1886_oetf_sqrt": bt1886_oetf.astype(np.float32),
        }
        return _CPU_LUTS


def _get_gpu_luts(device: Any) -> dict[str, Any]:
    """Return cached 1D texture LUTs (1, 1, 1, N) and gamut matrix on the target CUDA device."""
    dev_key = str(device)
    cached = _GPU_LUTS.get(dev_key)
    if cached is not None:
        return cached
    import torch

    cpu_luts = _build_cpu_luts()
    with _LUT_LOCK:
        cached = _GPU_LUTS.get(dev_key)
        if cached is not None:
            return cached
        dev = torch.device(device)
        entry = {
            k: torch.from_numpy(v).to(device=dev, dtype=torch.float32).view(1, 1, 1, -1).contiguous()
            for k, v in cpu_luts.items()
        }
        # Pre-transpose for (N, 3) @ m_bgr_t and (3, 3, 1, 1) for 1x1 conv2d if needed
        entry["m_2020_709_bgr_t"] = (
            torch.from_numpy(_BT2020_TO_BT709_BGR.T.copy()).to(device=dev, dtype=torch.float32)
        )
        _GPU_LUTS[dev_key] = entry
        return entry


def _lookup_1d_np(x: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Fast piecewise-linear 1D LUT lookup in NumPy float32."""
    max_idx = float(lut.shape[0] - 1)
    pos = np.clip(x, 0.0, 1.0) * max_idx
    i0 = pos.astype(np.int32)
    i1 = np.minimum(i0 + 1, lut.shape[0] - 1)
    frac = pos - i0
    v0 = lut[i0]
    return v0 + (lut[i1] - v0) * frac


def _get_gpu_grid_buf(device: Any, h: int, w_flat: int) -> Any:
    """Return a reusable (1, H, W_flat, 2) float32 grid with y-channel pre-zeroed."""
    import torch

    key = (str(device), int(h), int(w_flat))
    buf = _GPU_GRID_CACHE.get(key)
    if buf is not None:
        return buf
    with _LUT_LOCK:
        buf = _GPU_GRID_CACHE.get(key)
        if buf is not None:
            return buf
        if len(_GPU_GRID_CACHE) >= 8:
            _GPU_GRID_CACHE.clear()
        buf = torch.zeros((1, int(h), int(w_flat), 2), device=device, dtype=torch.float32)
        _GPU_GRID_CACHE[key] = buf
        return buf


def _lookup_1d_cuda_3ch(x_hwc: Any, lut_4d: Any) -> Any:
    """Zero-permute 1D texture lookup on (H, W, 3) CUDA float32 tensor via F.grid_sample."""
    import torch
    import torch.nn.functional as F

    h, w, c = x_hwc.shape
    w_flat = w * c
    grid = _get_gpu_grid_buf(x_hwc.device, h, w_flat)
    gx_dst = grid[0, :, :, 0]
    torch.clamp(x_hwc.reshape(h, w_flat), 0.0, 1.0, out=gx_dst)
    gx_dst.mul_(2.0).sub_(1.0)
    return F.grid_sample(
        lut_4d,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    ).view(h, w, c)


def _lookup_1d_cuda_1ch(x_hw: Any, lut_4d: Any) -> Any:
    """Zero-alloc 1D texture lookup on (H, W) CUDA float32 tensor via F.grid_sample."""
    import torch
    import torch.nn.functional as F

    h, w = x_hw.shape
    grid = _get_gpu_grid_buf(x_hw.device, h, w)
    gx_dst = grid[0, :, :, 0]
    torch.clamp(x_hw, 0.0, 1.0, out=gx_dst)
    gx_dst.mul_(2.0).sub_(1.0)
    return F.grid_sample(
        lut_4d,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )[0, 0]


def tonemap_bgr01_tensor(
    bgr01: Any,
    color_meta: Any,
    peak: float = DEFAULT_TONEMAP_PEAK,
) -> Any:
    """Tone-map a (H, W, 3) CUDA float tensor in [0, 1] BGR from HDR (PQ/HLG) to SDR BT.709.

    Returns the input tensor untouched when color_meta is not HDR.
    """
    hdr_fmt = get_hdr_format(color_meta)
    if hdr_fmt is None:
        return bgr01

    import torch

    x = bgr01 if bgr01.dtype == torch.float32 else bgr01.float()
    gpu_luts = _get_gpu_luts(x.device)

    # 1) Non-linear HDR signal -> display-referred linear light (1.0 == 100 nits)
    if hdr_fmt == "pq":
        lin = _lookup_1d_cuda_3ch(x, gpu_luts["pq_eotf"])
    else:
        scene = _lookup_1d_cuda_3ch(x, gpu_luts["hlg_inv_oetf"])
        kb, kg, kr = _BT2020_LUMA_BGR
        ys = (scene[:, :, 0] * kb + scene[:, :, 1] * kg + scene[:, :, 2] * kr).clamp_(0.0, 1.0)
        gain = _lookup_1d_cuda_1ch(torch.sqrt(ys), gpu_luts["hlg_ootf_gain_sqrt"])
        lin = scene * gain.unsqueeze(-1)

    # 2) Gamut mapping: BT.2020 linear -> BT.709 linear (clamped >= 0)
    if _needs_bt2020_gamut_map(color_meta):
        h, w, _ = lin.shape
        lin = torch.mm(lin.view(-1, 3), gpu_luts["m_2020_709_bgr_t"]).view(h, w, 3).clamp_(min=0.0)

    # 3) Max-RGB Hable filmic tone-mapping (pure arithmetic, zero pow)
    inv_peak_val = float(1.0 / max(1e-6, _hable_scalar(max(1.0, float(peak)))))
    sig = lin.amax(dim=-1, keepdim=True)
    num = sig * (_HABLE_A * sig + (_HABLE_C * _HABLE_B)) + (_HABLE_D * _HABLE_E)
    den = sig * (_HABLE_A * sig + _HABLE_B) + (_HABLE_D * _HABLE_F)
    sig_new = (num / den - _HABLE_EF).clamp_(min=0.0) * inv_peak_val
    scale = torch.where(sig > 1e-6, sig_new / sig.clamp(min=1e-6), torch.zeros_like(sig))
    tm = (lin * scale).clamp_(0.0, 1.0)

    # 4) Display-referred BT.1886 inverse EOTF via sqrt + 1D texture lookup
    return _lookup_1d_cuda_3ch(torch.sqrt(tm), gpu_luts["bt1886_oetf_sqrt"]).clamp_(0.0, 1.0)


def _tonemap_bgr01_numpy(
    bgr01: np.ndarray,
    color_meta: Any,
    peak: float = DEFAULT_TONEMAP_PEAK,
) -> np.ndarray:
    """CPU NumPy implementation of the exact same 1D-shaper HDR -> SDR BT.709 curve."""
    hdr_fmt = get_hdr_format(color_meta)
    if hdr_fmt is None:
        return bgr01

    luts = _build_cpu_luts()
    x = np.asarray(bgr01, dtype=np.float32)

    if hdr_fmt == "pq":
        lin = _lookup_1d_np(x, luts["pq_eotf"])
    else:
        scene = _lookup_1d_np(x, luts["hlg_inv_oetf"])
        kb, kg, kr = _BT2020_LUMA_BGR
        ys = np.clip(scene[:, :, 0] * kb + scene[:, :, 1] * kg + scene[:, :, 2] * kr, 0.0, 1.0)
        gain = _lookup_1d_np(np.sqrt(ys), luts["hlg_ootf_gain_sqrt"])
        lin = scene * gain[:, :, None]

    if _needs_bt2020_gamut_map(color_meta):
        lin = np.maximum(lin @ _BT2020_TO_BT709_BGR.T, 0.0)

    inv_peak_val = np.float32(1.0 / max(1e-6, _hable_scalar(max(1.0, float(peak)))))
    sig = np.max(lin, axis=-1, keepdims=True)
    num = sig * (_HABLE_A * sig + (_HABLE_C * _HABLE_B)) + (_HABLE_D * _HABLE_E)
    den = sig * (_HABLE_A * sig + _HABLE_B) + (_HABLE_D * _HABLE_F)
    sig_new = np.maximum(num / den - _HABLE_EF, 0.0) * inv_peak_val
    scale = np.where(sig > 1e-6, sig_new / np.maximum(sig, 1e-6), 0.0)
    tm = np.clip(lin * scale, 0.0, 1.0)

    return np.clip(_lookup_1d_np(np.sqrt(tm), luts["bt1886_oetf_sqrt"]), 0.0, 1.0)


def tonemap_bgr_numpy(
    frame_bgr: np.ndarray,
    color_meta: Any,
    use_gpu: bool = True,
    peak: float = DEFAULT_TONEMAP_PEAK,
) -> np.ndarray:
    """Tone-map a uint8 or uint16 BGR frame to SDR BT.709 uint8 BGR (CUDA fast path + CPU fallback).

    For SDR color_meta, returns uint8 frames untouched with zero copy / zero overhead.
    """
    if not is_hdr_color(color_meta):
        if frame_bgr.dtype == np.uint8:
            return frame_bgr
        if frame_bgr.dtype == np.uint16:
            return np.ascontiguousarray((frame_bgr >> 8).astype(np.uint8))
        return np.ascontiguousarray(np.clip(np.round(frame_bgr), 0, 255).astype(np.uint8))

    if frame_bgr.dtype == np.uint16:
        inv_scale = 1.0 / 65535.0
    elif frame_bgr.dtype == np.uint8:
        inv_scale = 1.0 / 255.0
    else:
        inv_scale = 1.0

    if use_gpu and safe_cuda_available()[0]:
        try:
            import torch

            with torch.inference_mode():
                if frame_bgr.dtype == np.uint16:
                    if hasattr(torch, "uint16"):
                        arr16 = np.ascontiguousarray(frame_bgr)
                        if not arr16.flags.writeable:
                            arr16 = arr16.copy()
                        t_in = torch.from_numpy(arr16).to(
                            "cuda", non_blocking=False
                        ).float().mul_(inv_scale)
                    else:
                        t_in = torch.from_numpy(frame_bgr.astype(np.int32, copy=False)).to(
                            "cuda", non_blocking=False
                        ).float().mul_(inv_scale)
                elif frame_bgr.dtype == np.uint8:
                    arr8 = frame_bgr if frame_bgr.flags.writeable else frame_bgr.copy()
                    t_in = torch.from_numpy(arr8).to(
                        "cuda", non_blocking=False
                    ).float().mul_(inv_scale)
                else:
                    t_in = torch.from_numpy(np.asarray(frame_bgr, dtype=np.float32)).to(
                        "cuda", non_blocking=False
                    )
                t_out = tonemap_bgr01_tensor(t_in, color_meta, peak=peak)
                out_u8 = torch.round(t_out.mul_(255.0)).clamp_(0.0, 255.0).to(torch.uint8)
                return np.ascontiguousarray(out_u8.cpu().numpy())
        except Exception as exc:
            logger.debug("[HDR] CUDA tonemap fallback to CPU: %s", exc)

    bgr01 = frame_bgr.astype(np.float32) * np.float32(inv_scale)
    sdr01 = _tonemap_bgr01_numpy(bgr01, color_meta, peak=peak)
    return np.ascontiguousarray(np.clip(np.round(sdr01 * 255.0), 0.0, 255.0).astype(np.uint8))


def build_ffmpeg_hdr_setparams(color_meta: Any) -> str:
    """Build explicit input setparams filter so zscale/tonemap_opencl never fail on partial HDR tags."""
    trc = getattr(color_meta, "trc", None) or "smpte2084"
    primaries = getattr(color_meta, "primaries", None) or "bt2020"
    colorspace = getattr(color_meta, "colorspace", None) or "bt2020nc"
    if colorspace == "rgb":
        colorspace = "bt2020nc"
    color_range = getattr(color_meta, "color_range", None) or "tv"
    return (
        f"setparams=color_primaries={primaries}:color_trc={trc}:"
        f"colorspace={colorspace}:range={color_range}"
    )


def build_ffmpeg_hdr_tonemap_vf(
    color_meta: Any,
    target_w: int,
    target_h: int,
    mode: str = "zscale",
    peak: float = DEFAULT_TONEMAP_PEAK,
    for_bgr24_pipe: bool = False,
) -> str:
    """Build FFmpeg video filter chain converting HDR (PQ/HLG) to scaled SDR BT.709.

    Downscales to (target_w, target_h) prior to tone-mapping for ~9x faster 4K -> 720p/960p processing.
    """
    sp = build_ffmpeg_hdr_setparams(color_meta)
    w = max(2, int(target_w))
    h = max(2, int(target_h))
    pk = f"{max(1.0, float(peak)):g}"

    if mode == "opencl":
        chain = (
            f"{sp},"
            f"scale={w}:{h}:flags=fast_bilinear,"
            f"format=p010le,"
            f"hwupload,"
            f"tonemap_opencl=tonemap=hable:desat=0:peak={pk}:t=bt709:p=bt709:m=bt709:r=tv:format=nv12,"
            f"hwdownload,"
            f"format=nv12,"
            f"setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
        )
        if for_bgr24_pipe:
            chain += ",scale=in_color_matrix=bt709:in_range=tv"
        return chain

    # CPU zscale + tonemap fallback (100% deterministic, supports both PQ and HLG)
    chain = (
        f"{sp},"
        f"scale={w}:{h}:flags=fast_bilinear,"
        f"zscale=t=linear:npl=100,"
        f"format=gbrpf32le,"
        f"zscale=p=bt709,"
        f"tonemap=hable:desat=0:peak={pk},"
        f"zscale=t=bt709:m=bt709:r=tv,"
        f"format=yuv420p,"
        f"setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
    )
    if for_bgr24_pipe:
        chain += ",scale=in_color_matrix=bt709:in_range=tv"
    return chain


def _escape_ffmpeg_filter_path(path: str | Path) -> str:
    """Escape a filesystem path for FFmpeg filtergraph single-quoted option syntax."""
    posix = Path(path).resolve().as_posix()
    return posix.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def build_libplacebo_hdr_shader_source(
    color_meta: Any,
    peak: float = DEFAULT_TONEMAP_PEAK,
) -> str:
    """Generate an mpv/libplacebo GLSL hook matching tonemap_bgr01_tensor() mathematically.

    Supports both SMPTE ST 2084 (PQ) and ARIB STD-B67 (HLG) with static Hable (desat=0, peak=10)
    so 4K -> 720p GPU downscaling runs before tone-mapping with zero dynamic peak pumping.
    """
    hdr_fmt = get_hdr_format(color_meta) or "pq"
    gamut_2020 = _needs_bt2020_gamut_map(color_meta)
    pk = max(1.0, float(peak))
    inv_peak = 1.0 / max(1e-6, _hable_scalar(pk))

    if hdr_fmt == "hlg":
        to_linear_glsl = """    vec3 x = clamp(color.rgb, 0.0, 1.0);
    float a = 0.17883277;
    float b = 1.0 - 4.0 * a;
    float c = 0.5 - a * log(4.0 * a);
    vec3 lo = (x * x) / 3.0;
    vec3 hi = (exp((x - vec3(c)) / a) + vec3(b)) / 12.0;
    vec3 scene = clamp(mix(lo, hi, step(vec3(0.5), x)), 0.0, 1.0);
    float ys = clamp(dot(scene, vec3(0.2627, 0.6780, 0.0593)), 0.0, 1.0);
    float gain = ys > 0.0 ? 10.0 * pow(ys, 0.2) : 0.0;
    vec3 lin = scene * gain;"""
    else:
        to_linear_glsl = """    vec3 x = clamp(color.rgb, 0.0, 1.0);
    float m1 = 2610.0 / 16384.0;
    float m2 = (2523.0 / 4096.0) * 128.0;
    float c1 = 3424.0 / 4096.0;
    float c2 = (2413.0 / 4096.0) * 32.0;
    float c3 = (2392.0 / 4096.0) * 32.0;
    vec3 ep = pow(x, vec3(1.0 / m2));
    vec3 num = max(ep - vec3(c1), vec3(0.0));
    vec3 den = max(vec3(c2) - vec3(c3) * ep, vec3(1e-12));
    vec3 lin = pow(num / den, vec3(1.0 / m1)) * 100.0;"""

    if gamut_2020:
        # GLSL mat3 is column-major; columns below match _BT2020_TO_BT709_RGB rows.
        gamut_glsl = """    mat3 m2020_709 = mat3(
        1.66049100, -0.12455047, -0.01815076,
       -0.58764114,  1.13289990, -0.10057890,
       -0.07284986, -0.00834942,  1.11872966
    );
    lin = max(m2020_709 * lin, vec3(0.0));"""
    else:
        gamut_glsl = "    lin = max(lin, vec3(0.0));"

    return (
        f"//!HOOK MAIN\n"
        f"//!BIND HOOKED\n"
        f"//!DESC AutoFancam HDR ({hdr_fmt}) to SDR BT.709 static Hable (peak={pk:g})\n\n"
        f"vec4 hook() {{\n"
        f"    vec4 color = HOOKED_texOff(0);\n"
        f"{to_linear_glsl}\n"
        f"{gamut_glsl}\n"
        f"    float sig = max(lin.r, max(lin.g, lin.b));\n"
        f"    float h_num = sig * ({_HABLE_A:.6f} * sig + {_HABLE_C * _HABLE_B:.6f}) + {_HABLE_D * _HABLE_E:.6f};\n"
        f"    float h_den = sig * ({_HABLE_A:.6f} * sig + {_HABLE_B:.6f}) + {_HABLE_D * _HABLE_F:.6f};\n"
        f"    float sig_new = max(h_num / h_den - {_HABLE_EF:.10f}, 0.0) * {inv_peak:.10f};\n"
        f"    float scale = sig > 1e-6 ? (sig_new / max(sig, 1e-6)) : 0.0;\n"
        f"    vec3 tm = clamp(lin * scale, 0.0, 1.0);\n"
        f"    color.rgb = clamp(pow(tm, vec3(1.0 / 2.4)), 0.0, 1.0);\n"
        f"    return color;\n"
        f"}}\n"
    )


def write_libplacebo_hdr_shader(
    color_meta: Any,
    peak: float = DEFAULT_TONEMAP_PEAK,
    output_dir: str | Path | None = None,
) -> Path:
    """Write (or reuse) the deterministic libplacebo GLSL shader for this HDR transfer/gamut."""
    hdr_fmt = get_hdr_format(color_meta) or "pq"
    gamut_tag = "2020" if _needs_bt2020_gamut_map(color_meta) else "709"
    src = build_libplacebo_hdr_shader_source(color_meta, peak=peak)
    digest = hashlib.sha1(src.encode("utf-8")).hexdigest()[:8]
    shader_dir = Path(output_dir) if output_dir is not None else (get_preview_proxy_dir() / "_shaders")
    shader_dir.mkdir(parents=True, exist_ok=True)
    shader_path = shader_dir / f"hdr_tm_{hdr_fmt}_{gamut_tag}_{digest}.glsl"
    with _LUT_LOCK:
        if not shader_path.is_file():
            tmp_path = shader_path.with_suffix(".tmp.glsl")
            tmp_path.write_text(src, encoding="utf-8", newline="\n")
            tmp_path.replace(shader_path)
    return shader_path


def build_ffmpeg_hdr_libplacebo_vf(
    color_meta: Any,
    target_w: int,
    target_h: int,
    shader_path: str | Path | None = None,
    peak: float = DEFAULT_TONEMAP_PEAK,
    for_bgr24_pipe: bool = False,
) -> str:
    """Build Vulkan libplacebo filter chain for GPU-scaled HDR -> SDR BT.709 proxy encoding.

    Tags input primaries/trc as bt709 while preserving source BT.2020 YUV matrix & range so
    libplacebo decodes YUV -> non-linear RGB and GPU-downscales to (target_w, target_h) without
    applying dynamic tone-mapping, then executes our exact static-peak Hable OUTPUT GLSL hook.
    """
    w = max(2, int(target_w))
    h = max(2, int(target_h))
    colorspace = getattr(color_meta, "colorspace", None) or "bt2020nc"
    if colorspace == "rgb":
        colorspace = "bt2020nc"
    color_range = getattr(color_meta, "color_range", None) or "tv"

    sp_path = (
        Path(shader_path)
        if shader_path is not None
        else write_libplacebo_hdr_shader(color_meta, peak=peak)
    )
    sp_escaped = _escape_ffmpeg_filter_path(sp_path)
    chain = (
        f"setparams=color_primaries=bt709:color_trc=bt709:colorspace={colorspace}:range={color_range},"
        f"libplacebo=w={w}:h={h}:format=nv12:colorspace=bt709:color_primaries=bt709:"
        f"color_trc=bt709:range=tv:downscaler=bilinear:upscaler=bilinear:"
        f"peak_detect=false:dithering=none:deband=false:apply_filmgrain=false:"
        f"custom_shader_path='{sp_escaped}',"
        f"setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
    )
    if for_bgr24_pipe:
        chain += ",scale=in_color_matrix=bt709:in_range=tv"
    return chain
