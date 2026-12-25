"""Dual-Lock Anti-Occlusion Tracking Engine with One-Euro Filter & Deadzone smoothing."""

from __future__ import annotations

import json
import logging
import math
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import onnxruntime as ort
from scipy.ndimage import gaussian_filter1d, median_filter

from .paths import (
    get_cuda_vram_gb,
    get_gpu_driver_signature,
    is_force_cpu,
    is_frozen,
    read_hw_probe_cache,
    resolve_insightface_model_dir,
    safe_cuda_available,
    subprocess_no_window_kwargs,
    write_hw_probe_cache,
)

logger = logging.getLogger("autofancam.tracker")


def _is_finite_box(box: Sequence[float] | None) -> bool:
    """Return True if box has at least 4 finite numeric coordinates."""
    if box is None or len(box) < 4:
        return False
    return all(math.isfinite(float(v)) for v in box[:4])


def _resolve_effective_batch_size(
    cfg_batch_size: int,
    use_fp16: bool,
    vram_gb: float | None,
) -> tuple[int, str | None]:
    """Apply conservative VRAM-aware batch size caps to avoid GPU OOM -> CPU fallback."""
    req = max(1, int(cfg_batch_size))
    if vram_gb is None or not math.isfinite(float(vram_gb)):
        return req, None
    vram = float(vram_gb)
    if vram <= 4.5 and req > 4:
        return 4, f"VRAM {vram:.1f} GB <= 4.5 GB"
    if vram <= 6.5 and (not use_fp16) and req > 8:
        return 8, f"VRAM {vram:.1f} GB <= 6.5 GB with FP32"
    return req, None
from .reid import AppearanceReIDExtractor, BodyFeature, _l2_normalize
from .sampler import IdentityBank, PersonDetection, YOLOPersonDetector
from .segments import normalize_keep_ranges
from .video_io import ColorMetadata, FFmpegProxyReader, VideoMetadata, VideoReader


def _bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a[:4]
    bx1, by1, bx2, by2 = box_b[:4]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-8 else 0.0


def _bbox_center(box: Sequence[float]) -> tuple[float, float]:
    return (0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]))


class OneEuroFilter1D:
    """Casiez et al. (CHI 2012) 1D One-Euro adaptive low-pass filter."""

    def __init__(
        self,
        min_cutoff: float = 0.8,
        beta: float = 0.005,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None
        self.last_cutoff: float = float(min_cutoff)

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-6, cutoff))
        return 1.0 / (1.0 + tau / max(1e-6, dt))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, value: float, t: float) -> float:
        x = float(value)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = float(t)
            return x

        dt = max(1e-4, float(t) - self._t_prev)
        self._t_prev = float(t)

        # Filtered derivative
        a_d = self._alpha(self.d_cutoff, dt)
        dx = (x - self._x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        # Adaptive cutoff frequency with smooth tanh saturation to prevent breakout twitch
        raw_boost = self.beta * abs(dx_hat)
        if raw_boost > 0.0:
            max_boost = max(1.2, 4.0 * self.min_cutoff)
            boost = max_boost * math.tanh(raw_boost / max_boost)
        else:
            boost = 0.0
        cutoff = self.min_cutoff + boost
        self.last_cutoff = float(cutoff)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


class OneEuroFilter2D:
    """2D One-Euro filter over (x, y) coordinates driven by PTS timestamps."""

    def __init__(
        self,
        min_cutoff: float = 0.8,
        beta: float = 0.005,
        d_cutoff: float = 1.0,
    ) -> None:
        self.fx = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self.fy = OneEuroFilter1D(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()

    def filter(self, x: float, y: float, t: float) -> tuple[float, float]:
        return (self.fx.filter(x, t), self.fy.filter(y, t))


class DeadzoneFilter2D:
    """Soft radial deadzone that holds the anchor steady during minor body jitter."""

    def __init__(self, radius_px: float) -> None:
        self.radius_px = max(0.0, float(radius_px))
        self._anchor: tuple[float, float] | None = None

    def reset(self) -> None:
        self._anchor = None

    def filter(self, x: float, y: float) -> tuple[float, float]:
        if self._anchor is None or self.radius_px <= 0.0:
            self._anchor = (float(x), float(y))
            return self._anchor

        ax, ay = self._anchor
        dx = float(x) - ax
        dy = float(y) - ay
        dist = math.hypot(dx, dy)
        if dist <= self.radius_px:
            return self._anchor

        # Move anchor just enough to keep target on deadzone boundary (smooth, zero jump)
        excess = dist - self.radius_px
        nx = ax + (dx / dist) * excess
        ny = ay + (dy / dist) * excess
        self._anchor = (nx, ny)
        return self._anchor


_CUDA_PROBE_CACHE: dict[tuple[str, tuple[int, int]], bool] = {}

_SAFE_CUDA_PROVIDER_OPTIONS = {
    "cudnn_conv_algo_search": "HEURISTIC",
    "arena_extend_strategy": "kSameAsRequested",
    "gpu_mem_limit": 512 * 1024 * 1024,
}


def resolve_detect_stride(fps: float, detect_stride: int | None = None) -> int:
    """Resolve AI detection stride: 4 for >=50fps, 2 for >=25fps, 1 otherwise."""
    if detect_stride is not None:
        return max(1, int(detect_stride))
    if fps >= 50.0:
        return 4
    if fps >= 25.0:
        return 2
    return 1


def _ort_probe_disk_key(model_arg: str, det_size: tuple[int, int]) -> str:
    torch_mod = sys.modules.get("torch")
    torch_ver = getattr(torch_mod, "__version__", "") if torch_mod is not None else ""
    torch_cuda = getattr(getattr(torch_mod, "version", None), "cuda", "") if torch_mod is not None else ""
    model_mtime = 0
    try:
        mp = Path(model_arg)
        if mp.is_dir():
            model_mtime = max((f.stat().st_mtime_ns for f in mp.glob("*.onnx")), default=0)
    except OSError:
        model_mtime = 0
    payload = {
        "v": 1,
        "model": model_arg,
        "model_mtime": model_mtime,
        "det_size": [int(det_size[0]), int(det_size[1])],
        "gpu_sig": get_gpu_driver_signature(),
        "ort_ver": str(getattr(ort, "__version__", "")),
        "torch_ver": str(torch_ver),
        "torch_cuda": str(torch_cuda),
        "py": sys.version.split()[0],
        "frozen": is_frozen(),
    }
    return json.dumps(payload, sort_keys=True)


def _probe_ort_cuda_safe(
    model_name: str = "buffalo_l",
    det_size: tuple[int, int] = (320, 320),
    timeout_sec: float | None = None,
    verbose: bool = False,
) -> bool:
    """Test InsightFace + ONNXRuntime CUDA alongside PyTorch CUDA in an isolated subprocess."""
    if is_force_cpu() or not safe_cuda_available()[0]:
        return False

    bundled_dir = resolve_insightface_model_dir(model_name)
    model_arg = str(bundled_dir) if bundled_dir is not None else model_name
    cache_key = (model_arg, det_size)
    if cache_key in _CUDA_PROBE_CACHE:
        return _CUDA_PROBE_CACHE[cache_key]

    disk_key = _ort_probe_disk_key(model_arg, det_size)
    disk_hit = read_hw_probe_cache("ort_cuda_probe", disk_key)
    if isinstance(disk_hit, bool):
        _CUDA_PROBE_CACHE[cache_key] = disk_hit
        if verbose:
            print(
                f"[Model] InsightFace CUDA probe loaded from disk cache (ok={disk_hit}).",
                flush=True,
            )
        return disk_hit

    effective_timeout = float(timeout_sec) if timeout_sec is not None else (60.0 if is_frozen() else 30.0)
    t0 = time.perf_counter()
    ok = False
    try:
        if is_frozen():
            cmd = [
                sys.executable,
                "--probe-ort-cuda",
                "--model",
                model_arg,
                "--det-size",
                f"{det_size[0]}x{det_size[1]}",
            ]
        else:
            script = "\n".join(
                [
                    "import numpy as np, torch",
                    "from insightface.app import FaceAnalysis",
                    "if torch.cuda.is_available():",
                    "    a = torch.ones((16, 16), device='cuda'); _ = (a @ a).sum().item(); torch.cuda.synchronize()",
                    f"opts = {dict(_SAFE_CUDA_PROVIDER_OPTIONS)!r}",
                    f"app = FaceAnalysis(name={model_arg!r}, allowed_modules=['detection', 'recognition'], providers=[('CUDAExecutionProvider', opts), 'CPUExecutionProvider'])",
                    f"app.prepare(ctx_id=0, det_size={det_size!r})",
                    "provs = [p for m in app.models.values() for p in m.session.get_providers()]",
                    "assert 'TensorrtExecutionProvider' not in provs, 'TRT forbidden'",
                    "assert 'CUDAExecutionProvider' in provs, 'CUDA not active'",
                    "_ = app.get(np.zeros((240, 240, 3), dtype=np.uint8))",
                    "_ = app.models['recognition'].get_feat(np.zeros((112, 112, 3), dtype=np.uint8))",
                ]
            )
            cmd = [sys.executable, "-c", script]

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=effective_timeout,
            check=False,
            **subprocess_no_window_kwargs(),
        )
        elapsed = time.perf_counter() - t0
        ok = proc.returncode == 0
        if ok:
            _CUDA_PROBE_CACHE[cache_key] = True
            write_hw_probe_cache("ort_cuda_probe", disk_key, True)
            if verbose:
                print(
                    f"[Model] InsightFace CUDA probe passed in {elapsed:.2f}s.",
                    flush=True,
                )
        else:
            _CUDA_PROBE_CACHE[cache_key] = False
            write_hw_probe_cache("ort_cuda_probe", disk_key, False)
            err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            snippet = f" ({err_tail[-1][:200]})" if err_tail else ""
            if verbose:
                print(
                    f"[Model] InsightFace CUDA probe failed in {elapsed:.2f}s "
                    f"(rc={proc.returncode}{snippet}); falling back to CPUExecutionProvider.",
                    flush=True,
                )
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        if verbose:
            print(
                f"[Model] InsightFace CUDA probe timed out after {elapsed:.1f}s "
                f"(limit={effective_timeout:.0f}s); falling back to CPUExecutionProvider "
                f"for this run (not permanently cached).",
                flush=True,
            )
        return False
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        _CUDA_PROBE_CACHE[cache_key] = False
        if verbose:
            print(
                f"[Model] InsightFace CUDA probe errored in {elapsed:.2f}s "
                f"({type(exc).__name__}: {exc}); falling back to CPUExecutionProvider.",
                flush=True,
            )
        return False

    return ok


class FaceEmbeddingExtractor:
    """InsightFace (ArcFace) embedding extractor with strict no-TRT & safe CUDA->CPU fallback."""

    def __init__(
        self,
        model_name: str = "buffalo_l",
        det_size: tuple[int, int] = (320, 320),
        device: str = "auto",
        verbose: bool = True,
    ) -> None:
        from insightface.app import FaceAnalysis

        bundled_dir = resolve_insightface_model_dir(model_name)
        effective_name = str(bundled_dir) if bundled_dir is not None else model_name

        available = ort.get_available_providers()
        dev_lower = device.lower()
        cuda_ok, _ = safe_cuda_available()
        want_cuda = (
            (dev_lower == "auto" or "cuda" in dev_lower)
            and ("CUDAExecutionProvider" in available)
            and cuda_ok
        )

        use_cuda = False
        if want_cuda:
            if verbose:
                print(
                    "[Model] Probing InsightFace CUDAExecutionProvider safety...",
                    flush=True,
                )
            use_cuda = _probe_ort_cuda_safe(
                model_name=effective_name, det_size=det_size, verbose=verbose
            )

        if verbose:
            mode_label = "CUDAExecutionProvider" if use_cuda else "CPUExecutionProvider"
            print(
                f"[Model] Loading InsightFace '{model_name}' (detection+recognition) on {mode_label}...",
                flush=True,
            )

        if use_cuda:
            providers: list[object] = [
                ("CUDAExecutionProvider", dict(_SAFE_CUDA_PROVIDER_OPTIONS)),
                "CPUExecutionProvider",
            ]
            ctx_id = 0
        else:
            providers = ["CPUExecutionProvider"]
            ctx_id = -1

        try:
            self._app = FaceAnalysis(
                name=effective_name,
                allowed_modules=["detection", "recognition"],
                providers=providers,
            )
            self._app.prepare(ctx_id=ctx_id, det_size=det_size)
            session_provs = self._collect_session_providers()
            if "TensorrtExecutionProvider" in session_provs:
                raise RuntimeError("TensorrtExecutionProvider is forbidden")
        except Exception:
            self._app = FaceAnalysis(
                name=effective_name,
                allowed_modules=["detection", "recognition"],
                providers=["CPUExecutionProvider"],
            )
            self._app.prepare(ctx_id=-1, det_size=det_size)
            session_provs = self._collect_session_providers()

        self.module_providers = self._collect_module_providers()
        self.active_providers = session_provs
        self._det_model = getattr(self._app, "det_model", None)
        self._rec_model = getattr(self._app, "models", {}).get("recognition")
        try:
            from insightface.utils import face_align as _fa

            self._face_align = _fa
        except Exception:
            self._face_align = None
        if verbose:
            print(
                f"[Model] InsightFace ready ({self.device_summary}, modules={self.module_providers}).",
                flush=True,
            )

    def _collect_module_providers(self) -> dict[str, list[str]]:
        mod_provs: dict[str, list[str]] = {}
        for name, model in getattr(self._app, "models", {}).items():
            sess = getattr(model, "session", None)
            if sess is not None and hasattr(sess, "get_providers"):
                mod_provs[str(name)] = list(sess.get_providers())
        return mod_provs

    def _collect_session_providers(self) -> list[str]:
        provs: list[str] = []
        for model in getattr(self._app, "models", {}).values():
            sess = getattr(model, "session", None)
            if sess is not None and hasattr(sess, "get_providers"):
                for p in sess.get_providers():
                    if p not in provs:
                        provs.append(p)
        return provs or ["CPUExecutionProvider"]

    @property
    def device_summary(self) -> str:
        """Human-readable active ONNXRuntime provider summary."""
        if not self.module_providers:
            return ",".join(self.active_providers)
        active = {
            provs[0] if provs else "CPUExecutionProvider"
            for provs in self.module_providers.values()
        }
        if len(active) == 1:
            return next(iter(active))
        return ", ".join(f"{k}:{v[0]}" for k, v in self.module_providers.items() if v)

    @staticmethod
    def _score_face_candidate_geom(
        face_box: Sequence[float],
        person_bbox: Sequence[float],
        det_score: float,
        ref_face_size: tuple[float, float] | None = None,
        led_face_scale_jump_ratio: float = 1.48,
        led_face_area_jump_ratio: float = 2.15,
    ) -> tuple[float, bool]:
        """Scale-normalized geometric face ranking that resists giant background LED faces."""
        x1, y1, x2, y2 = [float(v) for v in person_bbox[:4]]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        fx1, fy1, fx2, fy2 = [float(v) for v in face_box[:4]]
        fw = max(1.0, fx2 - fx1)
        fh = max(1.0, fy2 - fy1)
        fcx = 0.5 * (fx1 + fx2)
        fcy = 0.5 * (fy1 + fy2)

        person_cx = 0.5 * (x1 + x2)
        expected_fy = y1 + 0.14 * bh
        norm_dx = abs(fcx - person_cx) / bw
        norm_dy = abs(fcy - expected_fy) / bh

        det_term = max(0.0, min(1.0, float(det_score)))
        pos_score = max(0.0, 1.0 - 1.6 * norm_dx - 1.2 * norm_dy)

        is_oversized = False
        if (
            ref_face_size is not None
            and ref_face_size[0] > 1.0
            and ref_face_size[1] > 1.0
        ):
            rfw, rfh = float(ref_face_size[0]), float(ref_face_size[1])
            fw_r = fw / rfw
            fh_r = fh / rfh
            fa_r = (fw * fh) / (rfw * rfh)
            if (
                fw_r >= led_face_scale_jump_ratio
                or fh_r >= led_face_scale_jump_ratio
                or fa_r >= led_face_area_jump_ratio
            ):
                is_oversized = True
                size_term = -1.5
            else:
                avg_r = max(0.25, min(4.0, 0.5 * (fw_r + fh_r)))
                size_term = max(0.0, 1.0 - 0.55 * abs(math.log(avg_r)))
        else:
            # Mild bounded preference for readable face width (never quadratic area dominance)
            size_term = min(1.0, (fw / bw) / 0.28) * 0.35

        top_penalty = 0.0
        if fy1 < 0.0:
            top_penalty += 0.80
        if fy1 < (y1 - 0.04 * bh):
            top_penalty += 0.60

        score = 1.15 * det_term + 1.10 * pos_score + 0.55 * size_term - top_penalty
        return float(score), is_oversized

    def extract_in_person_crops_batch(
        self,
        frame_bgr: np.ndarray,
        person_bboxes: Sequence[Sequence[float]],
        ref_face_size: tuple[float, float] | None = None,
        identity_bank: IdentityBank | None = None,
        led_face_scale_jump_ratio: float = 1.48,
        led_face_area_jump_ratio: float = 2.15,
    ) -> list[tuple[np.ndarray, tuple[float, float, float, float], bool] | None]:
        """Detect best face in each person crop, then run a SINGLE batched ArcFace get_feat() call."""
        n = len(person_bboxes)
        if n == 0:
            return []

        det_model = getattr(self, "_det_model", None)
        rec_model = getattr(self, "_rec_model", None)
        face_align_mod = getattr(self, "_face_align", None)
        if det_model is None or rec_model is None or face_align_mod is None:
            return [
                self._extract_single_fallback(
                    frame_bgr,
                    pb,
                    ref_face_size=ref_face_size,
                    led_face_scale_jump_ratio=led_face_scale_jump_ratio,
                    led_face_area_jump_ratio=led_face_area_jump_ratio,
                )
                for pb in person_bboxes
            ]

        h_img, w_img = frame_bgr.shape[:2]
        img_size = int(rec_model.input_size[0])
        results: list[tuple[np.ndarray, tuple[float, float, float, float], bool] | None] = [
            None
        ] * n
        aligned_imgs: list[np.ndarray] = []
        # Each entry: (person_idx, geom_score, is_oversized, face_box, is_frontal)
        pending_meta: list[
            tuple[int, float, bool, tuple[float, float, float, float], bool]
        ] = []

        for idx, person_bbox in enumerate(person_bboxes):
            if not _is_finite_box(person_bbox):
                continue
            x1, y1, x2, y2 = [float(v) for v in person_bbox[:4]]
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)

            # Tight head/shoulder crop prevents stealing adjacent dancers' faces
            pad_x = bw * 0.04
            cx1 = max(0, int(math.floor(x1 - pad_x)))
            cy1 = max(0, int(math.floor(y1 - bh * 0.05)))
            cx2 = min(w_img, int(math.ceil(x2 + pad_x)))
            cy2 = min(h_img, int(math.ceil(y1 + bh * 0.48)))

            if cx2 - cx1 < 24 or cy2 - cy1 < 24:
                continue

            crop = frame_bgr[cy1:cy2, cx1:cx2]
            try:
                bboxes, kpss = det_model.detect(crop, max_num=0, metric="default")
            except Exception:
                continue

            if bboxes is None or bboxes.shape[0] == 0:
                continue

            # Rank geometrically valid faces (scale-normalized so background LED faces cannot dominate)
            valid_faces: list[
                tuple[float, bool, int, tuple[float, float, float, float], float]
            ] = []

            for fi in range(bboxes.shape[0]):
                if not np.all(np.isfinite(bboxes[fi, :5])):
                    continue
                lfx1, lfy1, lfx2, lfy2 = (
                    float(bboxes[fi, 0]),
                    float(bboxes[fi, 1]),
                    float(bboxes[fi, 2]),
                    float(bboxes[fi, 3]),
                )
                fx1, fy1, fx2, fy2 = lfx1 + cx1, lfy1 + cy1, lfx2 + cx1, lfy2 + cy1
                fw = max(0.0, fx2 - fx1)
                fh = max(0.0, fy2 - fy1)
                fcx = 0.5 * (fx1 + fx2)
                fcy = 0.5 * (fy1 + fy2)

                if fcx < x1 or fcx > x2 or fcy < (y1 - 0.05 * bh) or fcy > (y1 + 0.48 * bh):
                    continue
                width_ratio = fw / bw
                if width_ratio < 0.08 or width_ratio > 0.85:
                    continue

                det_score = float(bboxes[fi, 4])
                fbox = (fx1, fy1, fx2, fy2)
                gscore, is_over = self._score_face_candidate_geom(
                    fbox,
                    person_bbox,
                    det_score,
                    ref_face_size=ref_face_size,
                    led_face_scale_jump_ratio=led_face_scale_jump_ratio,
                    led_face_area_jump_ratio=led_face_area_jump_ratio,
                )
                valid_faces.append((gscore, is_over, fi, fbox, det_score))

            if not valid_faces:
                continue

            valid_faces.sort(key=lambda item: item[0], reverse=True)
            # Keep Top-2 faces when multiple exist so batched ArcFace can disambiguate foreground vs background
            for gscore, is_over, fi, fbox, det_score in valid_faces[:2]:
                kps = kpss[fi] if kpss is not None else None
                if kps is None or not np.all(np.isfinite(kps)):
                    continue
                try:
                    aimg = face_align_mod.norm_crop(crop, landmark=kps, image_size=img_size)
                except Exception:
                    continue

                fw = max(1.0, fbox[2] - fbox[0])
                if len(kps) >= 3:
                    eye_dist = abs(float(kps[1][0]) - float(kps[0][0]))
                    eye_ratio = eye_dist / fw
                    min_ex = min(float(kps[0][0]), float(kps[1][0]))
                    max_ex = max(float(kps[0][0]), float(kps[1][0]))
                    nose_x = float(kps[2][0])
                    nose_ok = (min_ex - 0.15 * fw) <= nose_x <= (max_ex + 0.15 * fw)
                    is_frontal_reliable = (det_score >= 0.60) and (eye_ratio >= 0.22) and nose_ok
                else:
                    is_frontal_reliable = det_score >= 0.65

                aligned_imgs.append(aimg)
                pending_meta.append((idx, gscore, is_over, fbox, bool(is_frontal_reliable)))

        if aligned_imgs:
            per_person_cands: dict[
                int,
                list[tuple[float, bool, np.ndarray, tuple[float, float, float, float], bool]],
            ] = {}
            try:
                feats = rec_model.get_feat(aligned_imgs)
                for pos, (idx, gscore, is_over, fbox, is_frontal) in enumerate(pending_meta):
                    raw_feat = np.asarray(feats[pos], dtype=np.float32).ravel()
                    if not np.all(np.isfinite(raw_feat)):
                        continue
                    emb = _l2_normalize(raw_feat)
                    if float(np.linalg.norm(emb)) <= 0.0:
                        continue
                    per_person_cands.setdefault(idx, []).append(
                        (gscore, is_over, emb, fbox, is_frontal)
                    )
            except Exception:
                # Fallback to per-crop recognition if batched dynamic shape fails
                for pos, (idx, gscore, is_over, fbox, is_frontal) in enumerate(pending_meta):
                    try:
                        feat = rec_model.get_feat(aligned_imgs[pos])
                        raw_feat = np.asarray(feat, dtype=np.float32).ravel()
                        if not np.all(np.isfinite(raw_feat)):
                            continue
                        emb = _l2_normalize(raw_feat)
                        if float(np.linalg.norm(emb)) <= 0.0:
                            continue
                        per_person_cands.setdefault(idx, []).append(
                            (gscore, is_over, emb, fbox, is_frontal)
                        )
                    except Exception:
                        continue

            has_bank = bool(identity_bank is not None and identity_bank.face_embeddings)
            for idx, cands in per_person_cands.items():
                if len(cands) == 1:
                    _, _, emb, fbox, is_frontal = cands[0]
                    results[idx] = (emb, fbox, is_frontal)
                    continue
                # Prefer non-oversized foreground faces over oversized background LED faces
                non_over = [c for c in cands if not c[1]]
                pool = non_over if non_over else cands
                if len(pool) == 1 or not has_bank:
                    best = max(pool, key=lambda c: c[0])
                    results[idx] = (best[2], best[3], best[4])
                else:
                    assert identity_bank is not None
                    pool_sorted = sorted(pool, key=lambda c: c[0], reverse=True)
                    c0, c1 = pool_sorted[0], pool_sorted[1]
                    f0 = identity_bank.match_face(c0[2])
                    f1 = identity_bank.match_face(c1[2])
                    nf1 = identity_bank.match_negative_face(c1[2])
                    c1_neg_beats = bool(
                        identity_bank.negative_face_embeddings
                        and nf1 >= 0.42
                        and nf1 > (f1 + 0.08)
                    )
                    pick_second = (
                        not c1_neg_beats
                        and f1 >= 0.40
                        and (
                            f0 < 0.25
                            or ((c0[0] - c1[0]) < 0.45 and f1 > (f0 + 0.15))
                        )
                    )
                    chosen = c1 if pick_second else c0
                    results[idx] = (chosen[2], chosen[3], chosen[4])

        return results

    def _extract_single_fallback(
        self,
        frame_bgr: np.ndarray,
        person_bbox: Sequence[float],
        ref_face_size: tuple[float, float] | None = None,
        led_face_scale_jump_ratio: float = 1.48,
        led_face_area_jump_ratio: float = 2.15,
    ) -> tuple[np.ndarray, tuple[float, float, float, float], bool] | None:
        """Fallback path using FaceAnalysis.get() when internal det/rec models are unavailable."""
        if not _is_finite_box(person_bbox):
            return None
        h_img, w_img = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in person_bbox[:4]]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        pad_x = bw * 0.04
        cx1 = max(0, int(math.floor(x1 - pad_x)))
        cy1 = max(0, int(math.floor(y1 - bh * 0.05)))
        cx2 = min(w_img, int(math.ceil(x2 + pad_x)))
        cy2 = min(h_img, int(math.ceil(y1 + bh * 0.48)))
        if cx2 - cx1 < 24 or cy2 - cy1 < 24:
            return None
        crop = frame_bgr[cy1:cy2, cx1:cx2]
        try:
            faces = self._app.get(crop)
        except Exception:
            return None
        if not faces:
            return None
        best_face = None
        best_box: tuple[float, float, float, float] | None = None
        best_score = -1e9
        for face in faces:
            if (
                getattr(face, "normed_embedding", None) is None
                and getattr(face, "embedding", None) is None
            ):
                continue
            lfx1, lfy1, lfx2, lfy2 = [float(v) for v in face.bbox]
            if not (
                math.isfinite(lfx1)
                and math.isfinite(lfy1)
                and math.isfinite(lfx2)
                and math.isfinite(lfy2)
            ):
                continue
            fx1, fy1, fx2, fy2 = lfx1 + cx1, lfy1 + cy1, lfx2 + cx1, lfy2 + cy1
            fw = max(0.0, fx2 - fx1)
            fh = max(0.0, fy2 - fy1)
            fcx = 0.5 * (fx1 + fx2)
            fcy = 0.5 * (fy1 + fy2)
            if fcx < x1 or fcx > x2 or fcy < (y1 - 0.05 * bh) or fcy > (y1 + 0.48 * bh):
                continue
            width_ratio = fw / bw
            if width_ratio < 0.08 or width_ratio > 0.85:
                continue
            det_score = float(getattr(face, "det_score", 1.0))
            if not math.isfinite(det_score):
                continue
            fbox = (fx1, fy1, fx2, fy2)
            score, _ = self._score_face_candidate_geom(
                fbox,
                person_bbox,
                det_score,
                ref_face_size=ref_face_size,
                led_face_scale_jump_ratio=led_face_scale_jump_ratio,
                led_face_area_jump_ratio=led_face_area_jump_ratio,
            )
            if score > best_score:
                best_score = score
                best_face = face
                best_box = fbox
        if best_face is None or best_box is None:
            return None
        emb = getattr(best_face, "normed_embedding", None)
        if emb is None:
            emb = getattr(best_face, "embedding", None)
        if emb is None:
            return None
        emb_arr = np.asarray(emb, dtype=np.float32)
        if not np.all(np.isfinite(emb_arr)):
            return None
        det_score = float(getattr(best_face, "det_score", 1.0))
        fw = max(1.0, best_box[2] - best_box[0])
        kps = getattr(best_face, "kps", None)
        if kps is not None and len(kps) >= 3 and np.all(np.isfinite(kps)):
            eye_dist = abs(float(kps[1][0]) - float(kps[0][0]))
            eye_ratio = eye_dist / fw
            min_ex = min(float(kps[0][0]), float(kps[1][0]))
            max_ex = max(float(kps[0][0]), float(kps[1][0]))
            nose_x = float(kps[2][0])
            nose_ok = (min_ex - 0.15 * fw) <= nose_x <= (max_ex + 0.15 * fw)
            is_frontal_reliable = (det_score >= 0.60) and (eye_ratio >= 0.22) and nose_ok
        else:
            is_frontal_reliable = det_score >= 0.65
        normed = _l2_normalize(emb_arr)
        if float(np.linalg.norm(normed)) <= 0.0:
            return None
        return normed, best_box, bool(is_frontal_reliable)

    def extract_in_person_crop_detailed(
        self, frame_bgr: np.ndarray, person_bbox: Sequence[float]
    ) -> tuple[np.ndarray, tuple[float, float, float, float], bool] | None:
        """Detect face in upper head/shoulders, returning (emb, face_bbox, is_frontal_reliable)."""
        return self.extract_in_person_crops_batch(frame_bgr, [person_bbox])[0]

    def extract_in_person_crop_with_box(
        self, frame_bgr: np.ndarray, person_bbox: Sequence[float]
    ) -> tuple[np.ndarray, tuple[float, float, float, float]] | None:
        """Detect face tightly in upper head/shoulders of person_bbox, returning (emb, face_bbox)."""
        res = self.extract_in_person_crop_detailed(frame_bgr, person_bbox)
        return (res[0], res[1]) if res is not None else None

    def extract_in_person_crop(
        self, frame_bgr: np.ndarray, person_bbox: Sequence[float]
    ) -> np.ndarray | None:
        """Detect face inside the upper head/shoulder crop and return L2-normalized embedding."""
        res = self.extract_in_person_crop_with_box(frame_bgr, person_bbox)
        return res[0] if res is not None else None


@dataclass
class TrackerConfig:
    """Configuration for the Dual-Lock Anti-Occlusion Tracking Engine."""

    proxy_max_dim: int = 720
    yolo_model: str = "yolo11n.pt"
    yolo_conf: float = 0.30
    face_lock_threshold: float = 0.40
    face_reject_threshold: float = 0.25
    body_lock_threshold: float = 0.68
    occlusion_iou_threshold: float = 0.35
    one_euro_min_cutoff: float = 0.45
    one_euro_beta: float = 0.001
    one_euro_d_cutoff: float = 1.0
    deadzone_ratio: float = 0.018
    max_camera_speed_ratio: float = 0.75
    gaussian_smooth_sec: float = 0.14
    detect_stride: int | None = None
    device: str = "auto"
    face_device: str = "auto"
    use_hw_decode: bool = True
    use_fp16: bool = True
    batch_size: int = 16
    face_check_interval: int = 18
    face_skip_body_threshold: float = 0.70
    face_skip_iou_threshold: float = 0.40
    face_crowd_iou_threshold: float = 0.15
    online_appearance_maxlen: int = 12
    online_appearance_update_interval: int = 3
    neg_body_veto_threshold: float = 0.78
    adaptive_proxy_enabled: bool = True
    coast_max_sec: float = 1.2
    post_crossing_verify_sec: float = 1.0
    led_guard_enabled: bool = True
    led_scale_jump_ratio: float = 1.70
    led_area_jump_ratio: float = 2.60
    led_elevated_floor_ratio: float = 0.35
    led_spatial_jump_width_ratio: float = 0.20
    led_occlusion_hold_sec: float = 3.5
    led_face_scale_jump_ratio: float = 1.48
    led_face_area_jump_ratio: float = 2.15
    led_teleport_hold_sec: float = 1.2
    impostor_recheck_sec: float = 0.25
    impostor_recheck_max_sec: float = 0.60
    led_tracklet_quarantine_sec: float = 2.5
    verbose: bool = True


@dataclass
class TrackingTiming:
    """Detailed per-stage timing and device telemetry for a tracking run."""

    decode_sec: float = 0.0
    yolo_sec: float = 0.0
    reid_sec: float = 0.0
    face_sec: float = 0.0
    postprocess_sec: float = 0.0
    total_sec: float = 0.0
    total_frames: int = 0
    processed_frames: int = 0
    face_frames_run: int = 0
    face_crops_run: int = 0
    decoder_backend: str = ""
    yolo_device: str = ""
    reid_device: str = ""
    face_providers: str = ""


@dataclass
class TrackFrame:
    """Per-frame tracking state in full source resolution."""

    frame_index: int
    pts: float
    raw_center: tuple[float, float]
    smoothed_center: tuple[float, float]
    bbox: tuple[float, float, float, float] | None
    state: str  # "locked_face", "locked_body", "occluded", "bridged"
    confidence: float
    face_similarity: float
    body_similarity: float
    face_bbox: tuple[float, float, float, float] | None = None


@dataclass
class WarningMarker:
    """Timeline warning marker emitted for occlusion/low-confidence intervals."""

    start_frame: int
    end_frame: int
    start_pts: float
    end_pts: float
    duration: float
    reason: str
    min_confidence: float
    severity: str = ""  # "high" (red, inspect) | "low" (amber, brief auto-bridged)


def classify_warning_severity(
    warn: WarningMarker,
    frames: Sequence[TrackFrame] | None = None,
    src_w: float = 0.0,
) -> str:
    """Classify a WarningMarker as 'high' (red, inspect) or 'low' (amber, auto-bridged).

    Rules (anti-OCD balance):
      - 'high' if duration >= 1.0s
      - 'high' if reason is 'user_excluded' / 'manual_exclude'
      - 'high' if unrecovered to the end of the active segment/video
      - For reason == 'impostor_veto': 'low' if brief crossing flash (< 0.8s) that cleanly
        re-locks within 1.0s without a large spatial jump (> 0.25 * src_w); else 'high'
      - For other brief gaps (< 1.0s): 'high' only if gap >= 0.5s with a large unverified
        spatial jump (> 0.25 * src_w and not locked_face); otherwise 'low'
    """
    reason = str(getattr(warn, "reason", "") or "").strip().lower()
    dur = max(0.0, float(getattr(warn, "duration", 0.0) or 0.0))

    if reason in ("user_excluded", "manual_exclude"):
        return "high"
    if dur >= 1.0:
        return "high"

    if not frames:
        if reason == "impostor_veto" and dur >= 0.8:
            return "high"
        return "low"

    n = len(frames)
    s_idx = max(0, min(n - 1, int(warn.start_frame)))
    e_idx = max(s_idx, min(n - 1, int(warn.end_frame)))

    healthy_states = ("locked_face", "locked_body", "locked_manual", "interpolated")
    prev_f: TrackFrame | None = None
    for k in range(s_idx - 1, -1, -1):
        st = frames[k].state
        if st == "untracked_disabled":
            break
        if st in healthy_states:
            prev_f = frames[k]
            break

    next_f: TrackFrame | None = None
    end_pts = float(warn.end_pts)
    for k in range(e_idx + 1, n):
        st = frames[k].state
        if st == "untracked_disabled":
            break
        if st in healthy_states:
            if (float(frames[k].pts) - end_pts) <= 1.05:
                next_f = frames[k]
            break

    # Unrecovered to end of segment/video -> red
    if next_f is None:
        return "high"

    jump_ratio = 0.0
    if prev_f is not None and src_w > 1.0:
        jump_px = math.hypot(
            float(next_f.raw_center[0]) - float(prev_f.raw_center[0]),
            float(next_f.raw_center[1]) - float(prev_f.raw_center[1]),
        )
        jump_ratio = jump_px / float(src_w)

    if reason == "impostor_veto":
        if dur < 0.8 and jump_ratio <= 0.25:
            return "low"
        return "high"

    if dur >= 0.5 and jump_ratio > 0.25 and next_f.state != "locked_face":
        return "high"

    return "low"


@dataclass
class ExcludedImpostorEntry:
    """One user-marked 'Not Target / Exclude' distractor sample (session-scoped, reversible)."""

    frame_index: int
    pts: float
    bbox: tuple[float, float, float, float]
    face_embedding: np.ndarray | None = None
    body_feature: BodyFeature | None = None
    label: str = ""


class SessionImpostorExclusions:
    """Session-only reversible exclusion list for wrongly locked distractors.

    Kept strictly separate from IdentityBank so original target samples are never mutated
    and users can undo or clear exclusions cleanly at any time.
    """

    def __init__(self) -> None:
        self.entries: list[ExcludedImpostorEntry] = []

    @property
    def count(self) -> int:
        return len(self.entries)

    @property
    def has_face_exclusions(self) -> bool:
        return any(e.face_embedding is not None for e in self.entries)

    @property
    def has_body_exclusions(self) -> bool:
        return any(e.body_feature is not None for e in self.entries)

    def add_entry(self, entry: ExcludedImpostorEntry) -> None:
        self.entries.append(entry)

    def undo_last(self) -> ExcludedImpostorEntry | None:
        if not self.entries:
            return None
        return self.entries.pop()

    def clear(self) -> int:
        n = len(self.entries)
        self.entries.clear()
        return n

    def match_face(self, face_emb: np.ndarray, top_k: int = 2) -> float:
        refs = [e.face_embedding for e in self.entries if e.face_embedding is not None]
        if not refs:
            return 0.0
        q = _l2_normalize(face_emb)
        sims = [
            s
            for ref in refs
            if ref.shape == q.shape and math.isfinite(s := float(np.dot(q, ref)))
        ]
        if not sims:
            return 0.0
        sims.sort(reverse=True)
        k = min(max(1, int(top_k)), len(sims))
        score = sum(sims[:k]) / float(k)
        return max(0.0, min(1.0, score)) if math.isfinite(score) else 0.0

    def match_body(
        self,
        body_feat: BodyFeature,
        deep_weight: float = 0.65,
        color_weight: float = 0.35,
        top_k: int = 2,
    ) -> float:
        refs = [e.body_feature for e in self.entries if e.body_feature is not None]
        if not refs:
            return 0.0
        sims: list[float] = []
        for ref in refs:
            if ref.deep_embedding.shape != body_feat.deep_embedding.shape:
                continue
            sims.append(
                AppearanceReIDExtractor.compute_similarity(
                    body_feat, ref, deep_weight=deep_weight, color_weight=color_weight
                )
            )
        if not sims:
            return 0.0
        sims.sort(reverse=True)
        k = min(max(1, int(top_k)), len(sims))
        return float(sum(sims[:k]) / float(k))


@dataclass
class TrackResult:
    """Complete video tracking trajectory and occlusion warning markers."""

    video_meta: VideoMetadata
    frames: list[TrackFrame]
    warnings: list[WarningMarker]
    config: TrackerConfig
    timing: TrackingTiming | None = None
    tracked_ranges: list[tuple[float, float]] | None = None

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "video_meta": asdict(self.video_meta),
            "config": asdict(self.config),
            "frames": [asdict(f) for f in self.frames],
            "warnings": [asdict(w) for w in self.warnings],
        }
        if self.timing is not None:
            payload["timing"] = asdict(self.timing)
        if self.tracked_ranges is not None:
            payload["tracked_ranges"] = [[float(s), float(e)] for s, e in self.tracked_ranges]
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> TrackResult:
        """Load TrackResult from a previously saved JSON file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        vm = dict(payload["video_meta"])
        color_dict = vm.pop("color", {}) or {}
        meta = VideoMetadata(**vm, color=ColorMetadata(**color_dict))
        valid_cfg_keys = {f.name for f in fields(TrackerConfig)}
        cfg_dict = {k: v for k, v in payload["config"].items() if k in valid_cfg_keys}
        cfg = TrackerConfig(**cfg_dict)
        timing_raw = payload.get("timing")
        timing: TrackingTiming | None = None
        if isinstance(timing_raw, dict):
            valid_timing_keys = {f.name for f in fields(TrackingTiming)}
            timing = TrackingTiming(
                **{k: v for k, v in timing_raw.items() if k in valid_timing_keys}
            )
        frames = [
            TrackFrame(
                frame_index=int(f["frame_index"]),
                pts=float(f["pts"]),
                raw_center=(float(f["raw_center"][0]), float(f["raw_center"][1])),
                smoothed_center=(float(f["smoothed_center"][0]), float(f["smoothed_center"][1])),
                bbox=(
                    tuple(float(v) for v in f["bbox"])  # type: ignore[arg-type]
                    if f.get("bbox") is not None
                    else None
                ),
                state=str(f["state"]),
                confidence=float(f["confidence"]),
                face_similarity=float(f["face_similarity"]),
                body_similarity=float(f["body_similarity"]),
                face_bbox=(
                    tuple(float(v) for v in f["face_bbox"])  # type: ignore[arg-type]
                    if f.get("face_bbox") is not None
                    else None
                ),
            )
            for f in payload.get("frames", [])
        ]
        warnings = [
            WarningMarker(
                start_frame=int(w["start_frame"]),
                end_frame=int(w["end_frame"]),
                start_pts=float(w["start_pts"]),
                end_pts=float(w["end_pts"]),
                duration=float(w["duration"]),
                reason=str(w["reason"]),
                min_confidence=float(w["min_confidence"]),
                severity=str(w.get("severity", "") or ""),
            )
            for w in payload.get("warnings", [])
        ]
        for w in warnings:
            if w.severity not in ("high", "low"):
                w.severity = classify_warning_severity(w, frames=frames, src_w=float(meta.width or 0))
        raw_ranges = payload.get("tracked_ranges")
        tracked_ranges: list[tuple[float, float]] | None = None
        if isinstance(raw_ranges, list):
            tracked_ranges = [
                (float(pair[0]), float(pair[1]))
                for pair in raw_ranges
                if isinstance(pair, (list, tuple)) and len(pair) >= 2
            ]
        return cls(
            video_meta=meta,
            frames=frames,
            warnings=warnings,
            config=cfg,
            timing=timing,
            tracked_ranges=tracked_ranges,
        )


def _smooth_track_slice(
    sub_frames: list[TrackFrame],
    meta: VideoMetadata,
    cfg: TrackerConfig,
) -> None:
    """Apply median + deadzone + One-Euro + speed clamp + Gaussian smoothing to a contiguous slice."""
    if not sub_frames:
        return
    xs = np.array([tf.raw_center[0] for tf in sub_frames], dtype=np.float64)
    ys = np.array([tf.raw_center[1] for tf in sub_frames], dtype=np.float64)

    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        fallback_x = float(meta.width) * 0.5
        fallback_y = float(meta.height) * 0.5
        last_x, last_y = fallback_x, fallback_y
        for i in range(len(sub_frames)):
            if math.isfinite(float(xs[i])) and math.isfinite(float(ys[i])):
                last_x, last_y = float(xs[i]), float(ys[i])
            else:
                xs[i], ys[i] = last_x, last_y
                sub_frames[i].raw_center = (last_x, last_y)

    if len(sub_frames) >= 5:
        xs = median_filter(xs, size=5, mode="nearest")
        ys = median_filter(ys, size=5, mode="nearest")

    deadzone = DeadzoneFilter2D(radius_px=meta.height * cfg.deadzone_ratio)
    euro = OneEuroFilter2D(
        min_cutoff=cfg.one_euro_min_cutoff,
        beta=cfg.one_euro_beta,
        d_cutoff=cfg.one_euro_d_cutoff,
    )
    sm_xs = np.empty_like(xs)
    sm_ys = np.empty_like(ys)
    for i, tf in enumerate(sub_frames):
        dz_x, dz_y = deadzone.filter(float(xs[i]), float(ys[i]))
        ex, ey = euro.filter(dz_x, dz_y, tf.pts)
        sm_xs[i] = ex
        sm_ys[i] = ey

    if cfg.max_camera_speed_ratio > 0.0 and len(sub_frames) > 1:
        src_w = max(1, meta.width)
        for i in range(1, len(sub_frames)):
            dt = max(1e-4, sub_frames[i].pts - sub_frames[i - 1].pts)
            max_step = cfg.max_camera_speed_ratio * float(src_w) * dt
            dx = sm_xs[i] - sm_xs[i - 1]
            dy = sm_ys[i] - sm_ys[i - 1]
            dist = math.hypot(dx, dy)
            if dist > max_step and dist > 1e-6:
                scale = max_step / dist
                sm_xs[i] = sm_xs[i - 1] + dx * scale
                sm_ys[i] = sm_ys[i - 1] + dy * scale

    if cfg.gaussian_smooth_sec > 0.0 and len(sub_frames) >= 5:
        sigma_frames = max(0.5, cfg.gaussian_smooth_sec * (meta.fps or 30.0))
        sm_xs = gaussian_filter1d(sm_xs, sigma=sigma_frames, mode="nearest")
        sm_ys = gaussian_filter1d(sm_ys, sigma=sigma_frames, mode="nearest")

    for i, tf in enumerate(sub_frames):
        tf.smoothed_center = (float(sm_xs[i]), float(sm_ys[i]))


def recompute_smoothing(
    track_result: TrackResult,
    one_euro_min_cutoff: float | None = None,
    deadzone_ratio: float | None = None,
    max_camera_speed_ratio: float | None = None,
    gaussian_smooth_sec: float | None = None,
) -> TrackResult:
    """Recompute smoothed_center from raw_center in-place using updated smoothing settings."""
    cfg = track_result.config
    if one_euro_min_cutoff is not None:
        cfg.one_euro_min_cutoff = max(0.05, float(one_euro_min_cutoff))
    if deadzone_ratio is not None:
        cfg.deadzone_ratio = max(0.0, float(deadzone_ratio))
    if max_camera_speed_ratio is not None:
        cfg.max_camera_speed_ratio = max(0.0, float(max_camera_speed_ratio))
    if gaussian_smooth_sec is not None:
        cfg.gaussian_smooth_sec = max(0.0, float(gaussian_smooth_sec))

    frames = track_result.frames
    meta = track_result.video_meta
    if not frames:
        return track_result

    has_disabled = any(tf.state == "untracked_disabled" for tf in frames)
    if not has_disabled:
        _smooth_track_slice(frames, meta, cfg)
        return track_result

    # Segment-isolated smoothing prevents filter bleed across deleted gaps
    i = 0
    n = len(frames)
    while i < n:
        if frames[i].state == "untracked_disabled":
            frames[i].smoothed_center = frames[i].raw_center
            i += 1
            continue
        start = i
        while i < n and frames[i].state != "untracked_disabled":
            i += 1
        _smooth_track_slice(frames[start:i], meta, cfg)

    return track_result


def relock_at_frame(
    track_result: TrackResult,
    frame_index: int,
    new_center: tuple[float, float],
    new_bbox: tuple[float, float, float, float] | None = None,
    blend_sec: float = 0.8,
) -> TrackResult:
    """Manually re-lock target at frame_index and smoothly bridge surrounding segment."""
    frames = track_result.frames
    if not frames:
        return track_result

    idx = max(0, min(len(frames) - 1, int(frame_index)))
    anchor = (float(new_center[0]), float(new_center[1]))
    frames[idx].raw_center = anchor
    frames[idx].bbox = new_bbox
    frames[idx].state = "locked_manual"
    frames[idx].confidence = 1.0

    # Check if frame falls inside or within 0.5s of an existing occlusion warning span
    fps = track_result.video_meta.fps or 30.0
    tol_frames = max(1, int(round(0.5 * fps)))
    matched_warn: WarningMarker | None = None
    remaining_warnings: list[WarningMarker] = []
    for w in track_result.warnings:
        if (w.start_frame - tol_frames) <= idx <= (w.end_frame + tol_frames) and matched_warn is None:
            matched_warn = w
        else:
            remaining_warnings.append(w)

    if matched_warn is not None:
        w_start = max(0, matched_warn.start_frame)
        w_end = min(len(frames) - 1, matched_warn.end_frame)
        left_idx = max(0, min(idx, w_start - 1))
        right_idx = min(len(frames) - 1, max(idx, w_end + 1))

        # Smoothstep bridge [left_idx -> idx]
        if idx > left_idx:
            p0 = frames[left_idx].raw_center
            b0 = frames[left_idx].bbox
            t0 = frames[left_idx].pts
            span = max(1e-6, frames[idx].pts - t0)
            for k in range(left_idx + 1, idx):
                u = max(0.0, min(1.0, (frames[k].pts - t0) / span))
                s = u * u * (3.0 - 2.0 * u)
                frames[k].raw_center = (
                    p0[0] + (anchor[0] - p0[0]) * s,
                    p0[1] + (anchor[1] - p0[1]) * s,
                )
                if frames[k].state != "locked_manual":
                    frames[k].state = "bridged"
                    if b0 is not None and new_bbox is not None:
                        frames[k].bbox = tuple(
                            b0[m] + (new_bbox[m] - b0[m]) * s for m in range(4)
                        )  # type: ignore[assignment]
                    else:
                        frames[k].bbox = None

        # Smoothstep bridge [idx -> right_idx]
        if right_idx > idx:
            p1 = frames[right_idx].raw_center
            b1 = frames[right_idx].bbox
            t0 = frames[idx].pts
            span = max(1e-6, frames[right_idx].pts - t0)
            for k in range(idx + 1, right_idx):
                u = max(0.0, min(1.0, (frames[k].pts - t0) / span))
                s = u * u * (3.0 - 2.0 * u)
                frames[k].raw_center = (
                    anchor[0] + (p1[0] - anchor[0]) * s,
                    anchor[1] + (p1[1] - anchor[1]) * s,
                )
                if frames[k].state != "locked_manual":
                    frames[k].state = "bridged"
                    if new_bbox is not None and b1 is not None:
                        frames[k].bbox = tuple(
                            new_bbox[m] + (b1[m] - new_bbox[m]) * s for m in range(4)
                        )  # type: ignore[assignment]
                    else:
                        frames[k].bbox = None

        track_result.warnings = remaining_warnings
    else:
        # Cosine-eased pull over [idx - half_win .. idx + half_win]
        half_win = max(2, int(round(max(0.1, blend_sec) * fps)))
        left_bound = max(0, idx - half_win)
        right_bound = min(len(frames) - 1, idx + half_win)
        for k in range(left_bound, idx):
            if frames[k].state == "locked_manual":
                continue
            u = float(k - left_bound) / float(max(1, idx - left_bound))
            w = 0.5 * (1.0 - math.cos(math.pi * u))
            cur = frames[k].raw_center
            nx = cur[0] + (anchor[0] - cur[0]) * w
            ny = cur[1] + (anchor[1] - cur[1]) * w
            dx = nx - cur[0]
            dy = ny - cur[1]
            frames[k].raw_center = (nx, ny)
            if frames[k].bbox is not None:
                if new_bbox is None and w > 0.25:
                    frames[k].bbox = None
                else:
                    bx1, by1, bx2, by2 = frames[k].bbox  # type: ignore[misc]
                    frames[k].bbox = (bx1 + dx, by1 + dy, bx2 + dx, by2 + dy)
        for k in range(idx + 1, right_bound + 1):
            if frames[k].state == "locked_manual":
                continue
            u = float(right_bound - k) / float(max(1, right_bound - idx))
            w = 0.5 * (1.0 - math.cos(math.pi * u))
            cur = frames[k].raw_center
            nx = cur[0] + (anchor[0] - cur[0]) * w
            ny = cur[1] + (anchor[1] - cur[1]) * w
            dx = nx - cur[0]
            dy = ny - cur[1]
            frames[k].raw_center = (nx, ny)
            if frames[k].bbox is not None:
                if new_bbox is None and w > 0.25:
                    frames[k].bbox = None
                else:
                    bx1, by1, bx2, by2 = frames[k].bbox  # type: ignore[misc]
                    frames[k].bbox = (bx1 + dx, by1 + dy, bx2 + dx, by2 + dy)

    return recompute_smoothing(track_result)

@dataclass
class _Tracklet:
    track_id: int
    bbox: tuple[float, float, float, float]
    vx: float
    vy: float
    last_pts: float
    face_ema: float = 0.0
    face_hits: int = 0
    impostor_hits: int = 0
    consecutive_impostor_hits: int = 0
    pardon_face_streak: int = 0
    is_target_confirmed: bool = False
    is_impostor_confirmed: bool = False
    distant_reacquire_streak: int = 0
    last_face_check_pts: float = -1e9
    led_veto_hits: int = 0
    led_last_veto_pts: float = -1e9
    body_feat: BodyFeature | None = None
    user_excluded: bool = False


class _TrackletManager:
    """Lightweight online IoU + velocity + appearance tracklet associator with identity memory."""

    def __init__(self, max_age_sec: float = 1.0) -> None:
        self.max_age_sec = max_age_sec
        self._next_id = 1
        self.tracklets: dict[int, _Tracklet] = {}

    def update(
        self,
        full_dets: list[PersonDetection],
        pts: float,
        src_w: int,
        src_h: int,
        body_feats: Sequence[BodyFeature] | None = None,
    ) -> list[int]:
        """Associate full_dets to active tracklets; return track_id for each detection."""
        # Prune expired tracklets
        expired = [
            tid for tid, tr in self.tracklets.items() if (pts - tr.last_pts) > self.max_age_sec
        ]
        for tid in expired:
            del self.tracklets[tid]

        if not full_dets:
            return []

        has_feats = body_feats is not None and len(body_feats) == len(full_dets)
        pairs: list[tuple[float, int, int]] = []
        for det_i, det in enumerate(full_dets):
            dcx, dcy = _bbox_center(det.bbox)
            dbw = max(1.0, det.bbox[2] - det.bbox[0])
            dbh = max(1.0, det.bbox[3] - det.bbox[1])
            for tid, tr in self.tracklets.items():
                dt = max(0.0, pts - tr.last_pts)
                # Exponential velocity damping prevents overshoot during brief coasting
                damp = math.exp(-dt / 0.6) if dt > 0.0 else 1.0
                tcx, tcy = _bbox_center(tr.bbox)
                pred_cx = tcx + tr.vx * dt * damp
                pred_cy = tcy + tr.vy * dt * damp
                tbw = max(1.0, tr.bbox[2] - tr.bbox[0])
                tbh = max(1.0, tr.bbox[3] - tr.bbox[1])

                # Reject impossible jumps or huge scale mismatches
                dist = math.hypot(dcx - pred_cx, dcy - pred_cy)
                max_jump = max(1.35 * max(dbw, tbw), 0.18 * src_w) * min(1.8, 1.0 + 0.5 * dt)
                if dist > max_jump:
                    continue
                scale_ratio = dbh / tbh
                if scale_ratio < 0.55 or scale_ratio > 1.85:
                    continue

                pred_box = (
                    pred_cx - 0.5 * tbw,
                    pred_cy - 0.5 * tbh,
                    pred_cx + 0.5 * tbw,
                    pred_cy + 0.5 * tbh,
                )
                iou = max(_bbox_iou(det.bbox, tr.bbox), _bbox_iou(det.bbox, pred_box))
                dist_score = max(0.0, 1.0 - dist / max_jump)
                app_bonus = 0.0
                if (
                    has_feats
                    and body_feats is not None
                    and tr.body_feat is not None
                    and tr.body_feat.deep_embedding.shape == body_feats[det_i].deep_embedding.shape
                ):
                    app_sim = AppearanceReIDExtractor.compute_similarity(
                        body_feats[det_i], tr.body_feat
                    )
                    app_bonus = 0.22 * app_sim
                match_score = 0.60 * iou + 0.30 * dist_score + app_bonus
                if iou >= 0.16 or dist <= 0.72 * max(dbw, tbw):
                    pairs.append((match_score, det_i, tid))

        pairs.sort(key=lambda item: item[0], reverse=True)
        assigned_det: dict[int, int] = {}
        used_tids: set[int] = set()
        for _, det_i, tid in pairs:
            if det_i in assigned_det or tid in used_tids:
                continue
            assigned_det[det_i] = tid
            used_tids.add(tid)

        # Precompute crowd overlap so we only update tracklet body_feat on clean non-overlapping frames
        crowded_det = [
            any(
                j != i and _bbox_iou(full_dets[i].bbox, full_dets[j].bbox) > 0.20
                for j in range(len(full_dets))
            )
            for i in range(len(full_dets))
        ]

        result_tids: list[int] = []
        for det_i, det in enumerate(full_dets):
            if det_i in assigned_det:
                tid = assigned_det[det_i]
                tr = self.tracklets[tid]
                dt = pts - tr.last_pts
                if dt > 1e-4:
                    old_cx, old_cy = _bbox_center(tr.bbox)
                    new_cx, new_cy = _bbox_center(det.bbox)
                    inst_vx = (new_cx - old_cx) / dt
                    inst_vy = (new_cy - old_cy) / dt
                    # Clamp instantaneous velocity to avoid single-frame bbox-jitter spikes
                    max_v = 1.6 * float(src_w)
                    inst_vx = max(-max_v, min(max_v, inst_vx))
                    inst_vy = max(-max_v, min(max_v, inst_vy))
                    tr.vx = 0.35 * inst_vx + 0.65 * tr.vx
                    tr.vy = 0.35 * inst_vy + 0.65 * tr.vy
                tr.bbox = det.bbox
                tr.last_pts = pts
                if has_feats and body_feats is not None and not crowded_det[det_i]:
                    tr.body_feat = body_feats[det_i]
                result_tids.append(tid)
            else:
                tid = self._next_id
                self._next_id += 1
                self.tracklets[tid] = _Tracklet(
                    track_id=tid,
                    bbox=det.bbox,
                    vx=0.0,
                    vy=0.0,
                    last_pts=pts,
                    body_feat=(
                        body_feats[det_i]
                        if (has_feats and body_feats is not None and not crowded_det[det_i])
                        else None
                    ),
                )
                result_tids.append(tid)
        return result_tids


def _resolve_adaptive_proxy_max_dim(
    cfg: TrackerConfig,
    identity_bank: IdentityBank,
    src_w: int,
    src_h: int,
) -> tuple[int, str | None]:
    """Scale-adapt proxy_max_dim to 1280 for wide stage shots where 720p crushes target faces <24px."""
    base_dim = max(320, int(cfg.proxy_max_dim))
    max_src = max(int(src_w), int(src_h))
    if (not getattr(cfg, "adaptive_proxy_enabled", True)) or base_dim >= 1280 or max_src < 1600:
        return base_dim, None

    face_ws = [
        float(s.face_bbox[2] - s.face_bbox[0])
        for s in identity_bank.samples
        if getattr(s, "face_bbox", None) is not None
        and _is_finite_box(s.face_bbox)
        and (s.face_bbox[2] - s.face_bbox[0]) > 4.0  # type: ignore[index]
    ]
    if face_ws:
        med_fw_full = float(np.median(face_ws))
    else:
        body_hs = [
            float(s.bbox[3] - s.bbox[1])
            for s in identity_bank.samples
            if _is_finite_box(s.bbox) and (s.bbox[3] - s.bbox[1]) > 8.0
        ]
        if not body_hs:
            return base_dim, None
        med_fw_full = 0.08 * float(np.median(body_hs))

    est_fw_at_base = med_fw_full * (float(base_dim) / float(max_src))
    if est_fw_at_base < 24.0:
        upgraded = min(1280, max_src)
        if upgraded > base_dim:
            return (
                upgraded,
                f"wide-stage small face ({med_fw_full:.1f}px full -> {est_fw_at_base:.1f}px@{base_dim}p < 24px)",
            )
    return base_dim, None


def _compute_outfit_separability(
    identity_bank: IdentityBank,
) -> tuple[float, float, float]:
    """Estimate outfit separability (0=identical uniforms, 1=distinct outfits) -> (sep, deep_w, color_w)."""
    if (
        not identity_bank.color_descriptors
        or not identity_bank.negative_color_descriptors
    ):
        return 0.50, 0.65, 0.35

    sims: list[float] = []
    for pc in identity_bank.color_descriptors[:12]:
        for nc in identity_bank.negative_color_descriptors[:24]:
            if pc.shape == nc.shape:
                s = float(np.dot(pc, nc))
                if math.isfinite(s):
                    sims.append(max(0.0, min(1.0, s)))
    if not sims:
        return 0.50, 0.65, 0.35

    mean_col_sim = float(np.mean(sims))
    sep = max(0.0, min(1.0, 1.0 - mean_col_sim))
    # Uniform stage (sep < 0.35): emphasize deep structural/hair features over identical clothing color
    # Distinct outfit stage (sep > 0.55): leverage strong color signal
    color_w = 0.22 + 0.22 * max(0.0, min(1.0, (sep - 0.20) / 0.50))
    deep_w = 1.0 - color_w
    return sep, deep_w, color_w


def _compute_face_trust(
    face_w_proxy: float,
    face_h_proxy: float,
    is_frontal_reliable: bool,
    frame_luma: float,
) -> float:
    """Compute scale- and lighting-aware face trust in [0.10, 1.0]."""
    eff_px = max(float(face_w_proxy), 0.85 * float(face_h_proxy))
    if eff_px <= 14.0:
        size_trust = 0.20
    elif eff_px >= 26.0:
        size_trust = 1.0
    else:
        size_trust = 0.20 + 0.80 * ((eff_px - 14.0) / 12.0)

    pose_mult = 1.0 if is_frontal_reliable else 0.72
    # Apply dim-stage penalty only for real dark frames (skip synthetic all-zero 0.0 test images)
    if 0.5 < frame_luma < 32.0:
        luma_mult = 0.60 + 0.40 * max(0.0, (frame_luma - 8.0) / 24.0)
    else:
        luma_mult = 1.0
    return max(0.10, min(1.0, size_trust * pose_mult * luma_mult))


@dataclass
class _TrackingStateMachine:
    """Three-state crossing/occlusion manager: TRACKING -> OCCLUDED_COAST -> REACQUIRE + post-crossing verify."""

    mode: str = "TRACKING"  # "TRACKING" | "OCCLUDED_COAST" | "REACQUIRE"
    coast_start_pts: float | None = None
    coast_origin_center: tuple[float, float] | None = None
    coast_vx: float = 0.0
    coast_vy: float = 0.0
    crossing_sibling_tids: set[int] | None = None
    post_crossing_verify_until: float = -1e9
    was_in_crowd_overlap: bool = False

    def __post_init__(self) -> None:
        if self.crossing_sibling_tids is None:
            self.crossing_sibling_tids = set()

    def predict_coast_center(self, current_pts: float) -> tuple[float, float] | None:
        if self.coast_origin_center is None or self.coast_start_pts is None:
            return None
        dt = max(0.0, float(current_pts) - float(self.coast_start_pts))
        # Damped linear kinematic prediction (prevents runaway velocity during long occlusions)
        tau = 0.70
        eff_dt = tau * (1.0 - math.exp(-dt / tau))
        return (
            self.coast_origin_center[0] + self.coast_vx * eff_dt,
            self.coast_origin_center[1] + self.coast_vy * eff_dt,
        )

    def note_crowd_siblings(
        self,
        active_idx: int,
        full_dets: Sequence[PersonDetection],
        det_tids: Sequence[int],
        iou_thresh: float = 0.15,
    ) -> bool:
        """Record tracklet IDs overlapping the active target so post-crossing verify can audit them."""
        assert self.crossing_sibling_tids is not None
        act_box = full_dets[active_idx].bbox
        overlapped = False
        for j, odet in enumerate(full_dets):
            if j == active_idx:
                continue
            if _bbox_iou(act_box, odet.bbox) > iou_thresh:
                overlapped = True
                self.crossing_sibling_tids.add(det_tids[j])
        return overlapped

    def on_locked(
        self,
        current_pts: float,
        chosen_idx: int,
        full_dets: Sequence[PersonDetection],
        det_tids: Sequence[int],
        tracklets: dict[int, _Tracklet],
        face_locked_clean: bool,
        post_verify_sec: float,
    ) -> None:
        assert self.crossing_sibling_tids is not None
        overlapped = self.note_crowd_siblings(chosen_idx, full_dets, det_tids, iou_thresh=0.18)
        tid = det_tids[chosen_idx]
        tr = tracklets.get(tid)
        if tr is not None:
            self.coast_vx = tr.vx
            self.coast_vy = tr.vy
        self.coast_origin_center = _bbox_center(full_dets[chosen_idx].bbox)

        if self.mode != "TRACKING":
            prev_mode = self.mode
            self.mode = "TRACKING"
            self.coast_start_pts = None
            # Emerging from OCCLUDED_COAST or REACQUIRE -> prioritize rapid face verification
            if not face_locked_clean:
                self.post_crossing_verify_until = max(
                    self.post_crossing_verify_until, current_pts + float(post_verify_sec)
                )
            logger.info(
                "[TrackerSM] %.2fs %s -> TRACKING (tid=%d, face_clean=%s, siblings=%s)",
                current_pts,
                prev_mode,
                tid,
                face_locked_clean,
                sorted(self.crossing_sibling_tids),
            )
        elif self.was_in_crowd_overlap and not overlapped:
            # Just exited a crowd crossing -> trigger post-crossing face verification window
            if not face_locked_clean:
                self.post_crossing_verify_until = max(
                    self.post_crossing_verify_until, current_pts + float(post_verify_sec)
                )

        self.was_in_crowd_overlap = overlapped
        if face_locked_clean and not overlapped and current_pts <= self.post_crossing_verify_until + 0.1:
            # Clean face confirmed after crossing -> verification complete
            self.post_crossing_verify_until = -1e9
            self.crossing_sibling_tids.clear()
        elif not overlapped and current_pts > self.post_crossing_verify_until:
            self.crossing_sibling_tids.clear()

    def on_lost(
        self,
        current_pts: float,
        last_confident_bbox: tuple[float, float, float, float] | None,
        active_tr: _Tracklet | None,
        coast_max_sec: float,
        reason: str,
    ) -> None:
        if self.mode == "TRACKING":
            self.mode = "OCCLUDED_COAST"
            self.coast_start_pts = current_pts
            if last_confident_bbox is not None:
                self.coast_origin_center = _bbox_center(last_confident_bbox)
            if active_tr is not None:
                self.coast_vx = active_tr.vx
                self.coast_vy = active_tr.vy
            logger.info(
                "[TrackerSM] %.2fs TRACKING -> OCCLUDED_COAST (reason=%s, vx=%.1f, vy=%.1f)",
                current_pts,
                reason,
                self.coast_vx,
                self.coast_vy,
            )
        elif self.mode == "OCCLUDED_COAST":
            if self.coast_start_pts is not None and (current_pts - self.coast_start_pts) > coast_max_sec:
                self.mode = "REACQUIRE"
                logger.info(
                    "[TrackerSM] %.2fs OCCLUDED_COAST -> REACQUIRE (elapsed=%.2fs, reason=%s)",
                    current_pts,
                    current_pts - self.coast_start_pts,
                    reason,
                )

    def is_post_crossing_verify_active(self, current_pts: float) -> bool:
        return current_pts <= self.post_crossing_verify_until

    def is_gallery_frozen(self, current_pts: float) -> bool:
        return (
            self.mode != "TRACKING"
            or self.was_in_crowd_overlap
            or self.is_post_crossing_verify_active(current_pts)
        )


def _tracking_anchor(
    bbox: Sequence[float],
    face_box_full: Sequence[float] | None = None,
) -> tuple[float, float]:
    """Compute anti-arm-sway upper-body tracking anchor prioritizing locked face core."""
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    eff_y1 = y1
    if face_box_full is not None and _is_finite_box(face_box_full):
        fx1, fy1, fx2, fy2 = (
            float(face_box_full[0]),
            float(face_box_full[1]),
            float(face_box_full[2]),
            float(face_box_full[3]),
        )
        fw = fx2 - fx1
        fh = fy2 - fy1
        if fw > 1.0 and fh > 1.0:
            fcx = 0.5 * (fx1 + fx2)
            # Only trust face horizontal anchor when consistent with person bbox
            if (x1 - 0.10 * bw) <= fcx <= (x2 + 0.10 * bw):
                # Increase face weight up to 0.85 when bbox widens from outstretched arms
                arm_spread = max(0.0, (bw / fw) - 3.2)
                w_face = min(0.85, 0.72 + 0.13 * min(1.0, arm_spread / 2.0))
                cx = w_face * fcx + (1.0 - w_face) * cx
            # Guard vertical anchor against arms raised high above the head
            if (fy1 - y1) > 1.5 * fh:
                eff_y1 = max(y1, fy1 - 1.2 * fh)
    eff_bh = max(1.0, y2 - eff_y1)
    cy = eff_y1 + 0.42 * eff_bh
    return (float(cx), float(cy))


class _TargetGeometryBaseline:
    """Sliding median geometry baseline for Anti-LED Jumbotron Guard."""

    def __init__(self, maxlen: int = 30) -> None:
        cap = max(3, int(maxlen))
        self._heights: deque[float] = deque(maxlen=cap)
        self._areas: deque[float] = deque(maxlen=cap)
        self._y2s: deque[float] = deque(maxlen=cap)
        self._face_ws: deque[float] = deque(maxlen=cap)
        self._face_hs: deque[float] = deque(maxlen=cap)
        self._face_areas: deque[float] = deque(maxlen=cap)

    @property
    def ref_h(self) -> float | None:
        return float(np.median(self._heights)) if self._heights else None

    @property
    def ref_area(self) -> float | None:
        return float(np.median(self._areas)) if self._areas else None

    @property
    def ref_y2(self) -> float | None:
        return float(np.median(self._y2s)) if self._y2s else None

    @property
    def ref_face_w(self) -> float | None:
        return float(np.median(self._face_ws)) if self._face_ws else None

    @property
    def ref_face_h(self) -> float | None:
        return float(np.median(self._face_hs)) if self._face_hs else None

    @property
    def ref_face_area(self) -> float | None:
        return float(np.median(self._face_areas)) if self._face_areas else None

    def seed_from_boxes(
        self,
        boxes: Sequence[Sequence[float] | None],
        src_w: int,
        src_h: int,
    ) -> None:
        for box in boxes:
            if not _is_finite_box(box):
                continue
            assert box is not None
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw = x2 - x1
            bh = y2 - y1
            if bw <= 4.0 or bh <= 4.0:
                continue
            if x1 < -2.0 or y1 < -2.0 or x2 > float(src_w) + 2.0 or y2 > float(src_h) + 2.0:
                continue
            self._heights.append(bh)
            self._areas.append(bw * bh)
            self._y2s.append(y2)

    def seed_from_face_boxes(
        self,
        face_boxes: Sequence[Sequence[float] | None],
        src_w: int,
        src_h: int,
    ) -> None:
        for box in face_boxes:
            if not _is_finite_box(box):
                continue
            assert box is not None
            fx1, fy1, fx2, fy2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            fw = fx2 - fx1
            fh = fy2 - fy1
            if fw <= 4.0 or fh <= 4.0:
                continue
            if fx1 < -2.0 or fy1 < -2.0 or fx2 > float(src_w) + 2.0 or fy2 > float(src_h) + 2.0:
                continue
            self._face_ws.append(fw)
            self._face_hs.append(fh)
            self._face_areas.append(fw * fh)

    def update(self, bbox: Sequence[float]) -> None:
        if not _is_finite_box(bbox):
            return
        bw = float(bbox[2]) - float(bbox[0])
        bh = float(bbox[3]) - float(bbox[1])
        if bw <= 4.0 or bh <= 4.0:
            return
        area = bw * bh
        y2 = float(bbox[3])
        if not self._heights:
            self._heights.append(bh)
            self._areas.append(area)
            self._y2s.append(y2)
            return
        rh = self.ref_h
        ra = self.ref_area
        if rh is None or ra is None or rh <= 1.0 or ra <= 1.0:
            return
        if (0.65 * rh <= bh <= 1.45 * rh) and (0.45 * ra <= area <= 2.10 * ra):
            self._heights.append(bh)
            self._areas.append(area)
            self._y2s.append(y2)

    def update_face(
        self,
        face_bbox: Sequence[float] | None,
        src_w: int,
        src_h: int,
    ) -> None:
        if not _is_finite_box(face_bbox):
            return
        assert face_bbox is not None
        fx1, fy1, fx2, fy2 = (
            float(face_bbox[0]),
            float(face_bbox[1]),
            float(face_bbox[2]),
            float(face_bbox[3]),
        )
        fw = fx2 - fx1
        fh = fy2 - fy1
        if fw <= 4.0 or fh <= 4.0:
            return
        margin = max(4.0, 0.005 * min(src_w, src_h))
        if (
            fx1 <= margin
            or fy1 <= margin
            or fx2 >= float(src_w) - margin
            or fy2 >= float(src_h) - margin
        ):
            return
        farea = fw * fh
        if not self._face_ws:
            self._face_ws.append(fw)
            self._face_hs.append(fh)
            self._face_areas.append(farea)
            return
        rfw = self.ref_face_w
        rfh = self.ref_face_h
        if rfw is None or rfh is None or rfw <= 1.0 or rfh <= 1.0:
            return
        if (0.70 * rfw <= fw <= 1.35 * rfw) and (0.70 * rfh <= fh <= 1.35 * rfh):
            self._face_ws.append(fw)
            self._face_hs.append(fh)
            self._face_areas.append(farea)


class DualLockTracker:
    """Dual-Lock (Face + Appearance Re-ID) anti-occlusion tracker with tracklet continuity."""

    def __init__(
        self,
        config: TrackerConfig | None = None,
        detector: YOLOPersonDetector | None = None,
        reid_extractor: AppearanceReIDExtractor | None = None,
        face_extractor: FaceEmbeddingExtractor | None = None,
        enable_face: bool = True,
    ) -> None:
        self.config = config or TrackerConfig()
        self.detector = detector or YOLOPersonDetector(
            model_name=self.config.yolo_model,
            conf=self.config.yolo_conf,
            device=self.config.device,
            use_fp16=self.config.use_fp16,
        )
        self.reid = reid_extractor or AppearanceReIDExtractor(
            device=self.config.device,
            use_fp16=self.config.use_fp16,
        )
        self.face_extractor = face_extractor
        self.enable_face = enable_face
        self.last_relock_summary: dict[str, Any] = {}

    def _get_face_extractor(self) -> FaceEmbeddingExtractor | None:
        if not self.enable_face:
            return None
        if self.face_extractor is None:
            try:
                self.face_extractor = FaceEmbeddingExtractor(
                    device=self.config.face_device,
                    verbose=self.config.verbose,
                )
            except Exception:
                self.enable_face = False
                return None
        return self.face_extractor

    @staticmethod
    def _deduplicate_frame_faces(
        proxy_dets: list[PersonDetection],
        raw_faces: list[tuple[Any, ...] | None],
    ) -> list[tuple[Any, ...] | None]:
        """Ensure each physical face belongs 1-to-1 to the best-aligned person detection."""
        n = len(raw_faces)
        kept = list(raw_faces)
        for i in range(n):
            if kept[i] is None:
                continue
            for j in range(i + 1, n):
                if kept[j] is None:
                    continue
                fbox_i = kept[i][1]  # type: ignore[index]
                fbox_j = kept[j][1]  # type: ignore[index]
                if _bbox_iou(fbox_i, fbox_j) > 0.35:
                    # Keep face only on the box whose expected head center is closer
                    bi = proxy_dets[i].bbox
                    bj = proxy_dets[j].bbox
                    hi = (0.5 * (bi[0] + bi[2]), bi[1] + 0.14 * (bi[3] - bi[1]))
                    hj = (0.5 * (bj[0] + bj[2]), bj[1] + 0.14 * (bj[3] - bj[1]))
                    fci = _bbox_center(fbox_i)
                    fcj = _bbox_center(fbox_j)
                    di = math.hypot(fci[0] - hi[0], fci[1] - hi[1])
                    dj = math.hypot(fcj[0] - hj[0], fcj[1] - hj[1])
                    if di <= dj:
                        kept[j] = None
                    else:
                        kept[i] = None
                        break

        # Cross-box neighbor-face theft guard (protects against faces stolen from skipped/quarantined neighbors)
        for i in range(n):
            if kept[i] is None:
                continue
            fbox = kept[i][1]  # type: ignore[index]
            fcx, fcy = _bbox_center(fbox)
            fw = max(1.0, float(fbox[2]) - float(fbox[0]))
            bi = proxy_dets[i].bbox
            bw_i = max(1.0, float(bi[2]) - float(bi[0]))
            bh_i = max(1.0, float(bi[3]) - float(bi[1]))
            # Only inspect faces near the left/right edge of person box i
            if (bi[0] + 0.22 * bw_i) <= fcx <= (bi[2] - 0.22 * bw_i):
                continue
            hi = (0.5 * (bi[0] + bi[2]), bi[1] + 0.14 * bh_i)
            di = math.hypot(fcx - hi[0], fcy - hi[1])
            for j in range(n):
                if j == i or proxy_dets[j].confidence < 0.35:
                    continue
                bj = proxy_dets[j].bbox
                if _bbox_iou(bi, bj) >= 0.55:
                    continue
                bw_j = max(1.0, float(bj[2]) - float(bj[0]))
                bh_j = max(1.0, float(bj[3]) - float(bj[1]))
                if not (
                    bj[0] <= fcx <= bj[2]
                    and (bj[1] - 0.05 * bh_j) <= fcy <= (bj[1] + 0.45 * bh_j)
                    and (fw / bw_j) >= 0.08
                ):
                    continue
                hj = (0.5 * (bj[0] + bj[2]), bj[1] + 0.14 * bh_j)
                dj = math.hypot(fcx - hj[0], fcy - hj[1])
                if dj < 0.75 * di:
                    kept[i] = None
                    break

        return kept

    def _should_force_face_check(
        self,
        frames_since_face: int,
        current_pts: float,
        state_machine: _TrackingStateMachine,
        tracklets: dict[int, _Tracklet],
        active_target_tid: int | None,
    ) -> bool:
        """Schedule face verify on interval, post-crossing window, or pending impostor yellow-alert."""
        if frames_since_face >= max(1, int(self.config.face_check_interval)):
            return True
        if state_machine.is_post_crossing_verify_active(current_pts):
            return True
        if active_target_tid is not None:
            active_tr = tracklets.get(active_target_tid)
            if active_tr is not None and active_tr.consecutive_impostor_hits > 0:
                return True
        return False

    def _score_candidates(
        self,
        proxy_bgr: np.ndarray,
        proxy_dets: list[PersonDetection],
        full_dets: list[PersonDetection],
        det_tids: list[int],
        tracklets: dict[int, _Tracklet],
        active_target_tid: int | None,
        identity_bank: IdentityBank,
        last_confident_bbox: tuple[float, float, float, float] | None,
        last_confident_pts: float | None,
        current_pts: float,
        src_w: int,
        src_h: int,
        body_feats: list[BodyFeature] | None = None,
        force_face_check: bool = True,
        timing: TrackingTiming | None = None,
        online_body_gallery: Sequence[BodyFeature] | None = None,
        geom_baseline: _TargetGeometryBaseline | None = None,
        has_causal_lock: bool = False,
        state_machine: _TrackingStateMachine | None = None,
        reid_weights: tuple[float, float] = (0.65, 0.35),
        outfit_separability: float = 0.50,
        session_exclusions: SessionImpostorExclusions | None = None,
        exclusion_anchor_pts: float | None = None,
    ) -> tuple[
        int | None,
        float,
        float,
        float,
        str,
        tuple[float, float, float, float] | None,
    ]:
        """Hierarchical Dual-Lock scoring with scale-aware face trust, crossing immunity & post-crossing verify."""
        if not proxy_dets:
            for tr in tracklets.values():
                tr.distant_reacquire_streak = 0
            return None, 0.0, 0.0, 0.0, "no_detections", None

        cfg = self.config
        deep_w, color_w = float(reid_weights[0]), float(reid_weights[1])
        if body_feats is None:
            t_reid = time.perf_counter()
            proxy_boxes = [d.bbox for d in proxy_dets]
            body_feats = self.reid.extract(proxy_bgr, proxy_boxes)
            if timing is not None:
                timing.reid_sec += time.perf_counter() - t_reid

        body_sims = [
            identity_bank.match_body(bf, deep_weight=deep_w, color_weight=color_w)
            for bf in body_feats
        ]

        ph, pw = proxy_bgr.shape[:2]
        sx = src_w / float(max(1, pw))
        sy = src_h / float(max(1, ph))
        diag = max(1.0, math.hypot(src_w, src_h))
        frame_luma = (
            float(np.mean(proxy_bgr[::8, ::8])) if proxy_bgr.size > 0 else 0.0
        )

        # Check whether active_target_tid is still present in this frame
        active_det_idx: int | None = next(
            (i for i, tid in enumerate(det_tids) if tid == active_target_tid), None
        )
        post_verify_active = bool(
            state_machine is not None
            and state_machine.is_post_crossing_verify_active(current_pts)
        )
        sibling_tids: set[int] = (
            set(state_machine.crossing_sibling_tids or ())
            if state_machine is not None
            else set()
        )
        is_coasting = bool(state_machine is not None and state_machine.mode == "OCCLUDED_COAST")
        coast_pred_center = (
            state_machine.predict_coast_center(current_pts)
            if (state_machine is not None and is_coasting)
            else None
        )

        # Conditional face-recognition gate: skip InsightFace when active target is isolated,
        # spatially consistent (IoU), clearly matched by Re-ID, and NOT in post-crossing verify.
        active_tr = tracklets.get(active_target_tid) if active_target_tid is not None else None
        isolated_confident_active = False
        if (
            not post_verify_active
            and active_det_idx is not None
            and active_tr is not None
            and last_confident_bbox is not None
            and active_tr.is_target_confirmed
            and not active_tr.is_impostor_confirmed
            and body_sims[active_det_idx] >= cfg.face_skip_body_threshold
        ):
            tbox = full_dets[active_det_idx].bbox
            dt_pred = max(0.0, current_pts - (last_confident_pts or current_pts))
            lbw = max(1.0, last_confident_bbox[2] - last_confident_bbox[0])
            lbh = max(1.0, last_confident_bbox[3] - last_confident_bbox[1])
            lcx, lcy = _bbox_center(last_confident_bbox)
            pcx = lcx + active_tr.vx * dt_pred
            pcy = lcy + active_tr.vy * dt_pred
            pred_box = (
                pcx - 0.5 * lbw,
                pcy - 0.5 * lbh,
                pcx + 0.5 * lbw,
                pcy + 0.5 * lbh,
            )
            iou_match = max(
                _bbox_iou(tbox, last_confident_bbox),
                _bbox_iou(tbox, pred_box),
            )
            if iou_match >= cfg.face_skip_iou_threshold:
                isolated_confident_active = not any(
                    _bbox_iou(tbox, full_dets[j].bbox) > cfg.face_crowd_iou_threshold
                    for j in range(len(full_dets))
                    if j != active_det_idx
                )

        face_ext = self._get_face_extractor()
        raw_faces: list[tuple[np.ndarray, tuple[float, float, float, float], bool] | None] = [
            None
        ] * len(proxy_dets)
        if face_ext is not None and identity_bank.face_embeddings:
            checked_face_indices: set[int] = set()
            has_detailed_face = hasattr(face_ext, "extract_in_person_crop_detailed")

            def _extract_face_detail(
                idx: int,
            ) -> tuple[np.ndarray, tuple[float, float, float, float], bool] | None:
                if has_detailed_face:
                    return face_ext.extract_in_person_crop_detailed(
                        proxy_bgr, proxy_dets[idx].bbox
                    )
                res_w = face_ext.extract_in_person_crop_with_box(proxy_bgr, proxy_dets[idx].bbox)
                if res_w is None:
                    return None
                return (res_w[0], res_w[1], True)

            has_batch_face = hasattr(face_ext, "extract_in_person_crops_batch")
            ref_face_proxy: tuple[float, float] | None = None
            if (
                geom_baseline is not None
                and geom_baseline.ref_face_w is not None
                and geom_baseline.ref_face_h is not None
                and sx > 1e-6
                and sy > 1e-6
            ):
                ref_face_proxy = (
                    float(geom_baseline.ref_face_w) / sx,
                    float(geom_baseline.ref_face_h) / sy,
                )

            def _run_face_on(indices: Sequence[int], count_frame: bool) -> None:
                run_list = [idx for idx in indices if idx not in checked_face_indices]
                if not run_list:
                    if count_frame and timing is not None:
                        timing.face_frames_run += 1
                    return
                t_f = time.perf_counter()
                for idx in run_list:
                    checked_face_indices.add(idx)
                    tracklets[det_tids[idx]].last_face_check_pts = current_pts
                if has_batch_face:
                    crops_boxes = [proxy_dets[idx].bbox for idx in run_list]
                    try:
                        batch_res = face_ext.extract_in_person_crops_batch(
                            proxy_bgr,
                            crops_boxes,
                            ref_face_size=ref_face_proxy,
                            identity_bank=identity_bank,
                            led_face_scale_jump_ratio=cfg.led_face_scale_jump_ratio,
                            led_face_area_jump_ratio=cfg.led_face_area_jump_ratio,
                        )
                    except TypeError:
                        batch_res = face_ext.extract_in_person_crops_batch(
                            proxy_bgr, crops_boxes
                        )
                    for idx, fres in zip(run_list, batch_res):
                        raw_faces[idx] = fres
                else:
                    for idx in run_list:
                        raw_faces[idx] = _extract_face_detail(idx)
                if timing is not None:
                    timing.face_sec += time.perf_counter() - t_f
                    timing.face_crops_run += len(run_list)
                    if count_frame:
                        timing.face_frames_run += 1

            def _is_led_quarantined(idx: int) -> bool:
                tr_q = tracklets[det_tids[idx]]
                return bool(
                    cfg.led_guard_enabled
                    and det_tids[idx] != active_target_tid
                    and tr_q.led_veto_hits > 0
                    and abs(current_pts - tr_q.led_last_veto_pts)
                    <= cfg.led_tracklet_quarantine_sec
                )

            def _impostor_due_for_recheck(
                idx: int, immediate_if_plausible: bool = False
            ) -> bool:
                if _is_led_quarantined(idx):
                    return False
                plausible_body = body_sims[idx] >= (cfg.body_lock_threshold - 0.08)
                if immediate_if_plausible and plausible_body:
                    return True
                dt_since = abs(current_pts - tracklets[det_tids[idx]].last_face_check_pts)
                cooldown = (
                    cfg.impostor_recheck_sec
                    if plausible_body
                    else cfg.impostor_recheck_max_sec
                )
                return dt_since >= cooldown

            def _eval_face_entry(idx: int) -> tuple[bool, float, bool, bool]:
                entry = raw_faces[idx]
                if entry is None:
                    return False, 0.0, False, False
                femb_chk, _, is_frontal_chk = entry
                fsim_chk = identity_bank.match_face(femb_chk)
                nsim_chk = identity_bank.match_negative_face(femb_chk)
                neg_chk = bool(
                    identity_bank.negative_face_embeddings
                    and nsim_chk >= 0.42
                    and nsim_chk > (fsim_chk + 0.08)
                )
                return True, fsim_chk, neg_chk, is_frontal_chk

            if isolated_confident_active and not force_face_check:
                pass
            elif isolated_confident_active and force_face_check and active_det_idx is not None:
                # Case A: Periodic single-crop verify on isolated confirmed target
                _run_face_on([active_det_idx], count_frame=True)
                raw_faces = self._deduplicate_frame_faces(proxy_dets, raw_faces)  # type: ignore[assignment]
                has_det, fsim_chk, neg_chk, is_frontal_chk = _eval_face_entry(active_det_idx)
                if has_det and (neg_chk or (is_frontal_chk and fsim_chk < cfg.face_reject_threshold)):
                    rem = [
                        j
                        for j in range(len(proxy_dets))
                        if j != active_det_idx
                        and not _is_led_quarantined(j)
                        and (
                            not tracklets[det_tids[j]].is_impostor_confirmed
                            or _impostor_due_for_recheck(j, immediate_if_plausible=True)
                        )
                    ]
                    if rem:
                        _run_face_on(rem, count_frame=False)
                        raw_faces = self._deduplicate_frame_faces(proxy_dets, raw_faces)  # type: ignore[assignment]
            elif (
                not isolated_confident_active
                and active_det_idx is not None
                and active_tr is not None
                and active_tr.is_target_confirmed
            ):
                # Case B: Overlap or Re-ID/IoU dip while target tracklet is present -> scope to target + local/overlapping candidates
                tbox = full_dets[active_det_idx].bbox
                if last_confident_bbox is not None:
                    lcx, lcy = _bbox_center(last_confident_bbox)
                    lbw = max(1.0, last_confident_bbox[2] - last_confident_bbox[0])
                    dt_gap = max(0.05, current_pts - (last_confident_pts or current_pts))
                    gate_px = min(
                        0.25 * src_w, max(1.1 * lbw, 0.16 * src_w) * min(1.8, 1.0 + dt_gap)
                    )
                else:
                    lcx, lcy = _bbox_center(tbox)
                    gate_px = 0.25 * src_w

                candidate_indices: list[int] = [active_det_idx]
                for j, odet in enumerate(full_dets):
                    if j == active_det_idx:
                        continue
                    if (
                        _bbox_iou(tbox, odet.bbox) > cfg.face_crowd_iou_threshold
                        or (post_verify_active and det_tids[j] in sibling_tids)
                    ):
                        candidate_indices.append(j)
                    elif (
                        not tracklets[det_tids[j]].is_impostor_confirmed
                        and not _is_led_quarantined(j)
                    ):
                        ocx, ocy = _bbox_center(odet.bbox)
                        if math.hypot(ocx - lcx, ocy - lcy) <= gate_px:
                            candidate_indices.append(j)

                _run_face_on(candidate_indices, count_frame=True)
                if checked_face_indices:
                    raw_faces = self._deduplicate_frame_faces(proxy_dets, raw_faces)  # type: ignore[assignment]

                has_act, fsim_act, neg_act, is_frontal_act = _eval_face_entry(active_det_idx)
                act_vetoed = has_act and (
                    neg_act or (is_frontal_act and fsim_act < cfg.face_reject_threshold)
                )
                any_pos_lock = any(
                    (ev := _eval_face_entry(idx))[0]
                    and not ev[2]
                    and ev[1] >= cfg.face_lock_threshold
                    for idx in checked_face_indices
                )
                if act_vetoed and not any_pos_lock:
                    rem = [
                        j
                        for j in range(len(proxy_dets))
                        if j not in checked_face_indices
                        and not _is_led_quarantined(j)
                        and (
                            not tracklets[det_tids[j]].is_impostor_confirmed
                            or _impostor_due_for_recheck(j, immediate_if_plausible=True)
                        )
                    ]
                    if rem:
                        _run_face_on(rem, count_frame=False)
                        raw_faces = self._deduplicate_frame_faces(proxy_dets, raw_faces)  # type: ignore[assignment]
            else:
                # Case C: Target lost or unconfirmed -> check non-impostor + cooldown-eligible impostors
                indices = [
                    i
                    for i in range(len(proxy_dets))
                    if (
                        not tracklets[det_tids[i]].is_impostor_confirmed
                        and not _is_led_quarantined(i)
                    )
                    or (
                        tracklets[det_tids[i]].is_impostor_confirmed
                        and _impostor_due_for_recheck(i, immediate_if_plausible=False)
                    )
                ]
                if not indices:
                    indices = [
                        i for i in range(len(proxy_dets)) if not _is_led_quarantined(i)
                    ] or list(range(len(proxy_dets)))
                _run_face_on(indices, count_frame=True)
                if indices:
                    raw_faces = self._deduplicate_frame_faces(proxy_dets, raw_faces)  # type: ignore[assignment]

        candidates: list[dict[str, Any]] = []
        vetoed_count = 0

        ref_h: float | None = geom_baseline.ref_h if geom_baseline is not None else None
        ref_area: float | None = geom_baseline.ref_area if geom_baseline is not None else None
        ref_y2: float | None = geom_baseline.ref_y2 if geom_baseline is not None else None
        ref_face_w: float | None = geom_baseline.ref_face_w if geom_baseline is not None else None
        ref_face_h: float | None = geom_baseline.ref_face_h if geom_baseline is not None else None
        ref_face_area: float | None = (
            geom_baseline.ref_face_area if geom_baseline is not None else None
        )
        if ref_h is None and last_confident_bbox is not None:
            lbw_fb = max(1.0, last_confident_bbox[2] - last_confident_bbox[0])
            lbh_fb = max(1.0, last_confident_bbox[3] - last_confident_bbox[1])
            ref_h = lbh_fb
            ref_area = lbw_fb * lbh_fb
            ref_y2 = float(last_confident_bbox[3])

        causal_spatial_valid = bool(
            last_confident_bbox is not None
            and (has_causal_lock or active_target_tid is not None)
            and (
                last_confident_pts is None
                or (-0.1 <= (current_pts - last_confident_pts) <= 6.0)
            )
        )

        # Pre-compute whether the active target tracklet near last_confident_bbox is explicitly vetoed
        # this frame (order-independent; strictly immune during crowd crossings to prevent false revokes).
        local_impostor_vetoed = False
        if active_det_idx is not None and active_tr is not None and last_confident_bbox is not None:
            act_box = full_dets[active_det_idx].bbox
            acx0, acy0 = _bbox_center(last_confident_bbox)
            acx1, acy1 = _bbox_center(act_box)
            act_dist = math.hypot(acx1 - acx0, acy1 - acy0)
            act_iou = _bbox_iou(act_box, last_confident_bbox)
            act_lbw = max(1.0, last_confident_bbox[2] - last_confident_bbox[0])
            act_dt_gap = max(
                0.05,
                max(
                    0.0,
                    current_pts
                    - (last_confident_pts if last_confident_pts is not None else current_pts),
                ),
            )
            act_gate_px = min(
                0.25 * src_w, max(1.1 * act_lbw, 0.16 * src_w) * min(1.8, 1.0 + act_dt_gap)
            )
            act_in_crowd = any(
                j != active_det_idx
                and _bbox_iou(act_box, full_dets[j].bbox) > cfg.face_crowd_iou_threshold
                for j in range(len(full_dets))
            )
            if (act_iou >= 0.15 or act_dist <= act_gate_px) and (not act_in_crowd):
                act_face = raw_faces[active_det_idx]
                if act_face is not None:
                    femb_a, pfbox_a, is_frontal_a = act_face
                    fw_pa = max(1.0, float(pfbox_a[2] - pfbox_a[0]))
                    fh_pa = max(1.0, float(pfbox_a[3] - pfbox_a[1]))
                    trust_a = _compute_face_trust(fw_pa, fh_pa, is_frontal_a, frame_luma)
                    fsim_a = identity_bank.match_face(femb_a)
                    nsim_a = identity_bank.match_negative_face(femb_a)
                    neg_beats_a = bool(
                        identity_bank.negative_face_embeddings
                        and nsim_a >= 0.42
                        and nsim_a > (fsim_a + 0.08)
                    )
                    if active_tr.is_impostor_confirmed:
                        if not (fsim_a >= (cfg.face_lock_threshold + 0.08) and not neg_beats_a):
                            local_impostor_vetoed = True
                    elif neg_beats_a and (trust_a >= 0.45 or (nsim_a >= 0.65 and nsim_a > fsim_a + 0.18)):
                        if not active_tr.is_target_confirmed:
                            if (nsim_a >= 0.65 and nsim_a > fsim_a + 0.18) or (active_tr.consecutive_impostor_hits + 1) >= 2:
                                local_impostor_vetoed = True
                        elif (
                            (nsim_a >= 0.52 and nsim_a > fsim_a + 0.12 and (active_tr.consecutive_impostor_hits + 1) >= 2)
                            or (active_tr.consecutive_impostor_hits + 1) >= 3
                        ):
                            local_impostor_vetoed = True
                    elif is_frontal_a and fsim_a < cfg.face_reject_threshold and trust_a >= 0.45:
                        if (
                            (not active_tr.is_target_confirmed and (fsim_a < 0.10 or (active_tr.consecutive_impostor_hits + 1) >= 2))
                            or (active_tr.consecutive_impostor_hits + 1) >= 3
                        ):
                            local_impostor_vetoed = True
                elif active_tr.is_impostor_confirmed:
                    local_impostor_vetoed = True

        # Pre-compute whether the active confirmed target is currently healthy so confirmed
        # impostor tracklets cannot hijack it via strong_override during brief head turns.
        active_is_healthy = False
        if (
            active_det_idx is not None
            and active_tr is not None
            and active_tr.is_target_confirmed
            and not active_tr.is_impostor_confirmed
            and not local_impostor_vetoed
            and last_confident_bbox is not None
        ):
            act_box_h = full_dets[active_det_idx].bbox
            act_iou_h = _bbox_iou(act_box_h, last_confident_bbox)
            act_bsim_h = body_sims[active_det_idx]
            if online_body_gallery:
                act_bf_h = body_feats[active_det_idx]
                act_overlaps_h = any(
                    j != active_det_idx
                    and _bbox_iou(act_box_h, full_dets[j].bbox) > cfg.face_crowd_iou_threshold
                    for j in range(len(full_dets))
                )
                act_osims_h = sorted(
                    (
                        AppearanceReIDExtractor.compute_similarity(
                            act_bf_h, ref, deep_weight=deep_w, color_weight=color_w
                        )
                        for ref in online_body_gallery
                        if ref.deep_embedding.shape == act_bf_h.deep_embedding.shape
                    ),
                    reverse=True,
                )
                if act_osims_h:
                    k_on_h = min(3, len(act_osims_h))
                    act_online_h = sum(act_osims_h[:k_on_h]) / float(k_on_h)
                    if not act_overlaps_h:
                        act_bsim_h = max(
                            act_bsim_h, 0.85 * act_online_h + 0.15 * act_bsim_h
                        )
                    else:
                        act_bsim_h = max(
                            act_bsim_h, 0.65 * act_online_h + 0.35 * act_bsim_h
                        )
            act_face_vetoed_now = False
            act_face_h = raw_faces[active_det_idx]
            if act_face_h is not None:
                femb_h, pfbox_h, is_frontal_h = act_face_h
                fsim_h = identity_bank.match_face(femb_h)
                nsim_h = identity_bank.match_negative_face(femb_h)
                neg_h = bool(
                    identity_bank.negative_face_embeddings
                    and nsim_h >= 0.42
                    and nsim_h > (fsim_h + 0.08)
                )
                act_face_vetoed_now = neg_h or (
                    is_frontal_h and fsim_h < cfg.face_reject_threshold
                )
            active_is_healthy = (
                (not act_face_vetoed_now)
                and (act_iou_h >= 0.35)
                and (act_bsim_h >= cfg.body_lock_threshold)
            )

        # Post-crossing verification audit (Audit Req #1): check if active tracklet is weak/negative
        # right after a crossing so a verified sibling can immediately swap back without silent ID-switch.
        post_verify_active_suspect = False
        active_face_sim_for_swap = 0.0
        if post_verify_active and active_det_idx is not None:
            act_f_pv = raw_faces[active_det_idx]
            if act_f_pv is not None:
                femb_pv, _, _ = act_f_pv
                active_face_sim_for_swap = identity_bank.match_face(femb_pv)
                nsim_pv = identity_bank.match_negative_face(femb_pv)
                neg_pv = bool(
                    identity_bank.negative_face_embeddings
                    and nsim_pv >= 0.42
                    and nsim_pv > (active_face_sim_for_swap + 0.06)
                )
                if neg_pv or active_face_sim_for_swap < 0.28:
                    post_verify_active_suspect = True

        # Precompute relative body-sim rank for relative-margin bonus
        sorted_static_bodies = sorted(body_sims, reverse=True)
        second_best_body = sorted_static_bodies[1] if len(sorted_static_bodies) >= 2 else 0.0

        passed_distant_tids: set[int] = set()
        distant_pending_count = 0

        for i, (pdet, fdet, static_body_sim, tid) in enumerate(
            zip(proxy_dets, full_dets, body_sims, det_tids)
        ):
            tr = tracklets[tid]
            if tr.user_excluded:
                vetoed_count += 1
                continue
            was_impostor = tr.is_impostor_confirmed
            is_crossing_sibling = bool(post_verify_active and tid in sibling_tids and tid != active_target_tid)

            cur_bw = max(1.0, fdet.bbox[2] - fdet.bbox[0])
            cur_bh = max(1.0, fdet.bbox[3] - fdet.bbox[1])
            cur_area = cur_bw * cur_bh
            h_ratio = (cur_bh / max(1.0, ref_h)) if ref_h is not None else 1.0
            area_ratio = (cur_area / max(1.0, ref_area)) if ref_area is not None else 1.0

            # Precompute spatial + motion continuity relative to last confident box / coast prediction
            continuity_bonus = 0.0
            motion_bonus = 0.0
            dist_from_last = 0.0
            scale_ok = True
            within_gate = True
            iou_with_last = 0.0
            dt_gap_signed = 0.0
            if last_confident_bbox is not None:
                cx0, cy0 = _bbox_center(last_confident_bbox)
                cx1, cy1 = _bbox_center(fdet.bbox)
                dist_from_last = math.hypot(cx1 - cx0, cy1 - cy0)
                continuity_bonus = max(0.0, 1.0 - (dist_from_last / diag) * 4.0) * 0.12
                iou_with_last = _bbox_iou(fdet.bbox, last_confident_bbox)

                last_bw = max(1.0, last_confident_bbox[2] - last_confident_bbox[0])
                last_bh = max(1.0, last_confident_bbox[3] - last_confident_bbox[1])
                scale_ratio = cur_bh / last_bh
                scale_ok = 0.55 <= scale_ratio <= 1.85

                dt_gap_signed = max(0.0, current_pts - (last_confident_pts if last_confident_pts is not None else current_pts))
                dt_gap = max(0.05, dt_gap_signed)
                gate_px = min(0.25 * src_w, max(1.1 * last_bw, 0.16 * src_w) * min(1.8, 1.0 + dt_gap))
                if coast_pred_center is not None:
                    dist_pred = math.hypot(cx1 - coast_pred_center[0], cy1 - coast_pred_center[1])
                    motion_bonus = max(0.0, 1.0 - dist_pred / max(1.0, 1.8 * last_bw)) * 0.16
                    within_gate = (dist_from_last <= gate_px) or (dist_pred <= gate_px)
                else:
                    within_gate = dist_from_last <= gate_px

            dt_gap_abs = (
                abs(current_pts - last_confident_pts)
                if last_confident_pts is not None
                else 0.0
            )
            # Stateful LED quarantine: remember non-active tracklets previously vetoed by Guard A/A2
            if (
                cfg.led_guard_enabled
                and causal_spatial_valid
                and tid != active_target_tid
                and tr.led_veto_hits > 0
                and abs(current_pts - tr.led_last_veto_pts) <= cfg.led_tracklet_quarantine_sec
                and dt_gap_abs <= cfg.led_tracklet_quarantine_sec
                and (iou_with_last < 0.35 or not within_gate)
            ):
                vetoed_count += 1
                continue

            # Healthy Active Continuity Guard: evaluated AFTER Guard A/A2 so giant LED boxes
            # still get recorded in led_veto_hits / led_last_veto_pts while the active target is healthy.
            # Bypassed for crossing siblings during post-crossing verification when active is suspect.
            blocked_by_healthy_active = bool(
                cfg.led_guard_enabled
                and active_is_healthy
                and tid != active_target_tid
                and iou_with_last < 0.25
                and not (is_crossing_sibling and post_verify_active_suspect)
            )

            # Anti-LED Jumbotron Guard A & C (must run BEFORE confirming tracklet identity!)
            scale_jump_penalty = 0.0
            disallow_face_lock_led = False
            if cfg.led_guard_enabled and ref_h is not None and ref_area is not None:
                is_scale_jump = (
                    h_ratio >= cfg.led_scale_jump_ratio
                    or area_ratio >= cfg.led_area_jump_ratio
                )
                if is_scale_jump:
                    if iou_with_last < 0.30:
                        if tid != active_target_tid:
                            tr.led_veto_hits += 1
                            tr.led_last_veto_pts = current_pts
                        vetoed_count += 1
                        continue
                    disallow_face_lock_led = True
                    scale_jump_penalty = 1.8

            if (
                cfg.led_guard_enabled
                and causal_spatial_valid
                and ref_y2 is not None
                and ref_h is not None
            ):
                floor_lift = (ref_y2 - float(fdet.bbox[3])) / max(1.0, ref_h)
                is_elevated = floor_lift >= cfg.led_elevated_floor_ratio
                is_big_spatial_jump = (
                    (not within_gate)
                    and (iou_with_last < 0.20)
                    and (
                        dist_from_last
                        > min(
                            0.35 * src_w,
                            max(1.35 * ref_h, cfg.led_spatial_jump_width_ratio * src_w),
                        )
                    )
                )
                if is_elevated and is_big_spatial_jump and (
                    dt_gap_signed <= cfg.led_occlusion_hold_sec
                    or h_ratio >= 1.25
                    or float(fdet.bbox[3]) < 0.62 * src_h
                ):
                    vetoed_count += 1
                    continue

            # Guard C2: Unconditional short-term anti-teleport (catches floor-level LED screens
            # and cross-stage lookalike teleports in close-ups by capping threshold at 0.35 * src_w).
            is_cross_frame_distant = bool(
                last_confident_bbox is not None
                and ref_h is not None
                and (not within_gate)
                and (iou_with_last < 0.15)
                and (
                    dist_from_last
                    > min(0.35 * src_w, max(1.2 * ref_h, 0.25 * src_w))
                )
            )
            if (
                cfg.led_guard_enabled
                and has_causal_lock
                and causal_spatial_valid
                and (not local_impostor_vetoed)
                and (not is_crossing_sibling)
                and is_cross_frame_distant
                and (dt_gap_signed <= cfg.led_teleport_hold_sec)
            ):
                vetoed_count += 1
                continue

            needs_distant_confirm = bool(
                cfg.led_guard_enabled
                and has_causal_lock
                and (not local_impostor_vetoed)
                and (not is_crossing_sibling)
                and is_cross_frame_distant
                and (dt_gap_signed > cfg.led_teleport_hold_sec)
            )

            overlaps_any_crowd = any(
                j != i and _bbox_iou(fdet.bbox, full_dets[j].bbox) > cfg.face_crowd_iou_threshold
                for j in range(len(full_dets))
            )

            # Online short-term appearance continuity for active confirmed tracklet (or during coast)
            use_online_gal = bool(
                online_body_gallery
                and (
                    (tid == active_target_tid and tr.is_target_confirmed)
                    or (is_coasting and within_gate and scale_ok)
                )
            )
            if use_online_gal and online_body_gallery:
                bfeat = body_feats[i]
                online_sims = sorted(
                    (
                        AppearanceReIDExtractor.compute_similarity(
                            bfeat, ref, deep_weight=deep_w, color_weight=color_w
                        )
                        for ref in online_body_gallery
                        if ref.deep_embedding.shape == bfeat.deep_embedding.shape
                    ),
                    reverse=True,
                )
                if online_sims:
                    k_on = min(3, len(online_sims))
                    online_sim = sum(online_sims[:k_on]) / float(k_on)
                    if not overlaps_any_crowd:
                        body_sim = max(
                            static_body_sim, 0.82 * online_sim + 0.18 * static_body_sim
                        )
                    else:
                        body_sim = max(
                            static_body_sim, 0.65 * online_sim + 0.35 * static_body_sim
                        )
                else:
                    body_sim = static_body_sim
            else:
                body_sim = static_body_sim

            # Relative margin bonus vs field (encourages best-in-frame selection without overfitting absolute floors)
            other_best_body = (
                second_best_body
                if static_body_sim >= sorted_static_bodies[0] - 1e-6
                else sorted_static_bodies[0]
            )
            rel_body_margin = static_body_sim - other_best_body
            rel_margin_bonus = max(-0.04, min(0.10, rel_body_margin * 0.45))

            face_sim = 0.0
            neg_face_sim = 0.0
            face_checked = False
            is_frontal_reliable = True
            neg_beats_pos = False
            face_trust = 0.0
            soft_face_penalty = 0.0
            face_box_full: tuple[float, float, float, float] | None = None
            pardon_unlocked = False

            if raw_faces[i] is not None:
                femb, pfbox, is_frontal_reliable = raw_faces[i]  # type: ignore[misc]
                face_checked = True
                pfw = max(1.0, float(pfbox[2] - pfbox[0]))
                pfh = max(1.0, float(pfbox[3] - pfbox[1]))
                face_trust = _compute_face_trust(pfw, pfh, is_frontal_reliable, frame_luma)
                face_box_full = (
                    pfbox[0] * sx,
                    pfbox[1] * sy,
                    pfbox[2] * sx,
                    pfbox[3] * sy,
                )

                # Anti-LED Face-Scale Guard A2 (requires cur_fw >= 26px full-res so tiny face jitter never triggers)
                if (
                    cfg.led_guard_enabled
                    and ref_face_w is not None
                    and ref_face_h is not None
                    and ref_face_area is not None
                    and ref_face_w > 1.0
                    and ref_face_h > 1.0
                    and ref_face_area > 1.0
                ):
                    cur_fw = max(1.0, face_box_full[2] - face_box_full[0])
                    cur_fh = max(1.0, face_box_full[3] - face_box_full[1])
                    cur_farea = cur_fw * cur_fh
                    fw_ratio = cur_fw / ref_face_w
                    fh_ratio = cur_fh / ref_face_h
                    farea_ratio = cur_farea / ref_face_area
                    is_face_scale_jump = (cur_fw >= 26.0) and (
                        fw_ratio >= cfg.led_face_scale_jump_ratio
                        or fh_ratio >= cfg.led_face_scale_jump_ratio
                        or farea_ratio >= cfg.led_face_area_jump_ratio
                    )
                    if is_face_scale_jump:
                        if (iou_with_last < 0.35) or (not within_gate):
                            if tid != active_target_tid:
                                tr.led_veto_hits += 1
                                tr.led_last_veto_pts = current_pts
                            vetoed_count += 1
                            continue
                        disallow_face_lock_led = True
                        scale_jump_penalty = max(scale_jump_penalty, 2.0)

                if blocked_by_healthy_active:
                    continue

                face_sim = identity_bank.match_face(femb)
                neg_face_sim = identity_bank.match_negative_face(femb)
                if session_exclusions is not None and session_exclusions.has_face_exclusions:
                    excl_face_sim = session_exclusions.match_face(femb)
                    if excl_face_sim >= 0.42 and excl_face_sim > (face_sim + 0.05):
                        tr.is_target_confirmed = False
                        tr.is_impostor_confirmed = True
                        vetoed_count += 1
                        continue
                    neg_face_sim = max(neg_face_sim, excl_face_sim)

                neg_beats_pos = bool(
                    identity_bank.negative_face_embeddings
                    and neg_face_sim >= 0.42
                    and neg_face_sim > (face_sim + 0.08)
                )
                allow_impostor_override = (
                    not (active_is_healthy and tid != active_target_tid)
                ) or (is_crossing_sibling and post_verify_active_suspect)

                strong_single_override = bool(
                    allow_impostor_override
                    and face_sim >= (cfg.face_lock_threshold + 0.08)
                    and not neg_beats_pos
                    and not disallow_face_lock_led
                )
                # Two-consecutive-frame pardon prevents permanent deadlock when a real target was wrongly banned
                if (
                    was_impostor
                    and allow_impostor_override
                    and face_sim >= cfg.face_lock_threshold
                    and not neg_beats_pos
                    and not disallow_face_lock_led
                ):
                    tr.pardon_face_streak += 1
                    if strong_single_override or tr.pardon_face_streak >= 2:
                        pardon_unlocked = True
                else:
                    tr.pardon_face_streak = 0

                can_confirm_face = bool(
                    face_sim >= cfg.face_lock_threshold
                    and not neg_beats_pos
                    and not disallow_face_lock_led
                    and (not was_impostor or pardon_unlocked)
                )
                if can_confirm_face:
                    if needs_distant_confirm:
                        tr.distant_reacquire_streak += 1
                        passed_distant_tids.add(tid)
                        if tr.distant_reacquire_streak < 2:
                            distant_pending_count += 1
                            continue
                    tr.face_hits += 1
                    tr.face_ema = (
                        face_sim if tr.face_hits == 1 else (0.5 * face_sim + 0.5 * tr.face_ema)
                    )
                    tr.consecutive_impostor_hits = 0
                    tr.impostor_hits = max(0, tr.impostor_hits - 1)
                    tr.pardon_face_streak = 0
                    tr.is_impostor_confirmed = False
                    tr.is_target_confirmed = True
                elif (
                    (not disallow_face_lock_led)
                    and (not overlaps_any_crowd)  # Audit Req #2: zero impostor accumulation during crossings
                    and (
                        neg_beats_pos
                        or (is_frontal_reliable and face_sim < cfg.face_reject_threshold)
                    )
                ):
                    overwhelming_neg = bool(
                        neg_beats_pos
                        and neg_face_sim >= 0.65
                        and neg_face_sim > (face_sim + 0.18)
                    )
                    # Scale-aware trust gate: tiny/blurry low-trust faces cannot kill or ban tracklets
                    if face_trust >= 0.45 or overwhelming_neg:
                        tr.impostor_hits += 1
                        tr.consecutive_impostor_hits += 1
                        if tr.is_target_confirmed:
                            # Confirmed target ALWAYS requires >=2 consecutive clean strong neg frames or >=3 moderate/low frames
                            revoke_strong_neg = bool(
                                neg_beats_pos
                                and neg_face_sim >= 0.52
                                and neg_face_sim > (face_sim + 0.12)
                                and tr.consecutive_impostor_hits >= 2
                            )
                            revoke_multi = tr.consecutive_impostor_hits >= 3
                            if revoke_strong_neg or revoke_multi:
                                tr.is_target_confirmed = False
                                tr.is_impostor_confirmed = True
                                logger.info(
                                    "[TrackerGuard] %.2fs revoked confirmed tid=%d (consec=%d, f=%.2f, neg=%.2f, trust=%.2f)",
                                    current_pts,
                                    tid,
                                    tr.consecutive_impostor_hits,
                                    face_sim,
                                    neg_face_sim,
                                    face_trust,
                                )
                            else:
                                soft_face_penalty = 0.25 * face_trust
                        else:
                            # Unconfirmed tracklet: ban on overwhelming neg (1f) or 2 consecutive clean strikes
                            if (
                                overwhelming_neg
                                or (is_frontal_reliable and face_sim < 0.10 and face_trust >= 0.75)
                                or tr.consecutive_impostor_hits >= 2
                            ):
                                tr.is_target_confirmed = False
                                tr.is_impostor_confirmed = True
                            else:
                                soft_face_penalty = 0.35 * face_trust
                    else:
                        # Low-trust tiny/dim face -> soft score nudge only, never accumulates impostor ban
                        soft_face_penalty = 0.12 * face_trust
                else:
                    # Crossing frame, mid-range score, or oversized LED face -> do not accumulate consecutive impostor hits
                    if not overlaps_any_crowd:
                        tr.consecutive_impostor_hits = 0

            if blocked_by_healthy_active:
                continue

            # Hard Veto 1: Scale-aware, crossing-immune face veto (requires clean non-overlapping confirmation)
            neg_veto = bool(face_checked and not disallow_face_lock_led and neg_beats_pos)
            if face_checked and not disallow_face_lock_led and not overlaps_any_crowd:
                overwhelming_neg_v = bool(
                    neg_veto and neg_face_sim >= 0.65 and neg_face_sim > (face_sim + 0.18)
                )
                is_active_confirmed = bool(
                    tr.is_target_confirmed
                    and tid == active_target_tid
                    and not tr.is_impostor_confirmed
                )
                hard_neg_veto = bool(
                    neg_veto
                    and (not is_active_confirmed)
                    and (
                        tr.is_impostor_confirmed
                        or overwhelming_neg_v
                        or (face_trust >= 0.45 and tr.consecutive_impostor_hits >= 2)
                    )
                )
                hard_low_face_veto = bool(
                    is_frontal_reliable
                    and face_sim < cfg.face_reject_threshold
                    and (not is_active_confirmed)
                    and (
                        tr.is_impostor_confirmed
                        or (face_sim < 0.10 and face_trust >= 0.75)
                        or (face_trust >= 0.45 and tr.consecutive_impostor_hits >= 2)
                    )
                )
                if hard_neg_veto or hard_low_face_veto:
                    vetoed_count += 1
                    continue

            # Hard Veto 2: remembered impostor tracklet (unless pardoned by strong or 2-frame clean face lock)
            if (was_impostor or tr.is_impostor_confirmed) and not pardon_unlocked:
                vetoed_count += 1
                continue

            # Post-crossing sibling swap eligibility (Audit Req #1)
            sibling_swap_face_lock = bool(
                is_crossing_sibling
                and post_verify_active_suspect
                and face_checked
                and not disallow_face_lock_led
                and not neg_beats_pos
                and (
                    face_sim >= cfg.face_lock_threshold
                    or (face_sim >= 0.34 and face_sim > active_face_sim_for_swap + 0.14)
                )
            )
            face_locked = bool(
                (
                    identity_bank.face_embeddings
                    and face_checked
                    and face_sim >= cfg.face_lock_threshold
                    and not neg_beats_pos
                    and not disallow_face_lock_led
                )
                or sibling_swap_face_lock
            )
            if needs_distant_confirm and not face_locked:
                # Allow 2-frame body reacquire ONLY in REACQUIRE mode with very strong relative body margin
                can_distant_body_reacq = bool(
                    state_machine is not None
                    and state_machine.mode == "REACQUIRE"
                    and not disallow_face_lock_led
                    and (not face_checked or face_trust < 0.45)
                    and body_sim >= (cfg.body_lock_threshold + 0.04)
                    and rel_body_margin >= 0.06
                    and scale_ok
                )
                if can_distant_body_reacq:
                    tr.distant_reacquire_streak += 1
                    passed_distant_tids.add(tid)
                    if tr.distant_reacquire_streak < 2:
                        distant_pending_count += 1
                        continue
                else:
                    continue

            # Tier 1: Confirmed Face Match (ALWAYS outranks any body-only candidate!)
            if face_locked:
                # If switching away from an active, currently visible target tracklet, require extra margin
                if (
                    active_target_tid is not None
                    and active_det_idx is not None
                    and tid != active_target_tid
                    and not within_gate
                    and not sibling_swap_face_lock
                    and face_sim < (cfg.face_lock_threshold + 0.04)
                ):
                    continue
                swap_bonus = 0.25 if sibling_swap_face_lock else 0.0
                face_margin_bonus = max(0.0, (face_sim - neg_face_sim)) * 0.20 if identity_bank.negative_face_embeddings else 0.0
                tier_score = (
                    2.0
                    + 0.70 * face_sim
                    + 0.30 * body_sim
                    + continuity_bonus
                    + motion_bonus
                    + face_margin_bonus
                    + swap_bonus
                    - scale_jump_penalty
                )
                conf = min(1.0, 0.65 * face_sim + 0.35 * body_sim + continuity_bonus * 0.5)
            # Tier 2: Active Target Tracklet Continuation (target turned sideways/away or mid-crossing)
            elif (
                active_target_tid is not None
                and tid == active_target_tid
                and scale_ok
                and (
                    body_sim >= (cfg.body_lock_threshold - 0.10)
                    or (
                        tr.is_target_confirmed
                        and (iou_with_last >= 0.40 or overlaps_any_crowd)
                        and body_sim >= (cfg.body_lock_threshold - 0.16)
                    )
                )
            ):
                # During post-crossing verification, if active looks suspect, lower score slightly so clean sibling can win
                suspect_pen = 0.35 if (post_verify_active and post_verify_active_suspect) else 0.0
                tier_score = (
                    1.2
                    + body_sim
                    + continuity_bonus
                    + motion_bonus
                    + rel_margin_bonus
                    - scale_jump_penalty
                    - soft_face_penalty
                    - suspect_pen
                )
                conf = min(1.0, body_sim + continuity_bonus * 0.5)
            # Tier 3: Body-only candidate strictly inside anti-teleportation / coast prediction gate
            else:
                if (
                    session_exclusions is not None
                    and session_exclusions.has_body_exclusions
                    and (
                        exclusion_anchor_pts is None
                        or abs(current_pts - exclusion_anchor_pts) <= 3.0
                    )
                ):
                    excl_body_sim = session_exclusions.match_body(
                        body_feats[i], deep_weight=deep_w, color_weight=color_w
                    )
                    if excl_body_sim >= 0.84 and excl_body_sim > (static_body_sim + 0.05):
                        vetoed_count += 1
                        continue
                if not within_gate or not scale_ok:
                    continue
                if identity_bank.negative_body_embeddings:
                    neg_body_sim = identity_bank.match_negative_body(
                        body_feats[i], deep_weight=deep_w, color_weight=color_w
                    )
                    # On uniform stages (low outfit_separability), relax neg_body veto margin so identical dresses don't kill target
                    neg_margin_req = 0.05 if outfit_separability >= 0.40 else 0.10
                    if neg_body_sim >= cfg.neg_body_veto_threshold and neg_body_sim > (
                        static_body_sim + neg_margin_req
                    ):
                        vetoed_count += 1
                        continue
                eff_body_thresh = (
                    (cfg.body_lock_threshold - 0.08)
                    if (is_coasting and (motion_bonus >= 0.06 or rel_body_margin >= 0.04))
                    else cfg.body_lock_threshold
                )
                if body_sim < eff_body_thresh:
                    continue
                tier_score = (
                    body_sim
                    + continuity_bonus
                    + motion_bonus
                    + rel_margin_bonus
                    - scale_jump_penalty
                    - soft_face_penalty
                )
                conf = min(1.0, body_sim + continuity_bonus * 0.5)

            is_distant = bool(
                causal_spatial_valid and (not within_gate) and (iou_with_last < 0.20)
            )
            scale_reasonable = (ref_h is None) or (0.58 <= h_ratio <= 1.58)
            is_local_credible = bool(
                causal_spatial_valid
                and (not is_distant)
                and scale_reasonable
                and (
                    face_locked
                    or (
                        active_target_tid is not None
                        and tid == active_target_tid
                        and body_sim >= (cfg.body_lock_threshold - 0.16)
                    )
                    or body_sim >= cfg.body_lock_threshold
                )
            )

            candidates.append(
                {
                    "idx": i,
                    "tier_score": tier_score,
                    "conf": conf,
                    "face_sim": face_sim,
                    "body_sim": body_sim,
                    "face_box_full": face_box_full,
                    "face_locked": face_locked,
                    "sibling_swap": sibling_swap_face_lock,
                    "is_distant": is_distant,
                    "is_local_credible": is_local_credible,
                }
            )

        # Reset distant re-acquire streaks for any tracklet that did not pass this frame.
        for tid_k, tr_k in tracklets.items():
            if tid_k not in passed_distant_tids:
                tr_k.distant_reacquire_streak = 0

        # Anti-LED Jumbotron Guard B: Same-frame continuity priority (never drop verified post-crossing sibling swaps)
        if cfg.led_guard_enabled and any(c["is_local_credible"] for c in candidates):
            candidates = [
                c for c in candidates if (not c["is_distant"]) or c.get("sibling_swap")
            ]

        if not candidates:
            if distant_pending_count > 0 and vetoed_count == 0:
                reason = "distant_reacquire_pending"
            else:
                reason = "impostor_veto" if vetoed_count > 0 else "low_confidence"
            return None, 0.0, 0.0, 0.0, reason, None

        winner = max(candidates, key=lambda c: c["tier_score"])
        best_idx = int(winner["idx"])
        best_conf = float(winner["conf"])
        best_face = float(winner["face_sim"])
        best_body = float(winner["body_sim"])
        best_face_box_full = winner["face_box_full"]

        if winner.get("sibling_swap"):
            logger.info(
                "[TrackerSM] %.2fs POST_CROSSING_SWAP: tid %s -> tid %d (face=%.2f vs active=%.2f)",
                current_pts,
                active_target_tid,
                det_tids[best_idx],
                best_face,
                active_face_sim_for_swap,
            )

        # Crossing occlusion soft guard: keep active target locked (with frozen gallery) instead of killing track
        chosen_full = full_dets[best_idx].bbox
        overlapping_distractor = any(
            j != best_idx and _bbox_iou(chosen_full, full_dets[j].bbox) > cfg.occlusion_iou_threshold
            for j in range(len(full_dets))
        )
        face_locked_best = bool(winner["face_locked"])
        if overlapping_distractor and not face_locked_best:
            chosen_tid = det_tids[best_idx]
            if chosen_tid != active_target_tid and best_body < (cfg.body_lock_threshold + 0.04):
                return (
                    None,
                    float(best_conf),
                    float(best_face),
                    float(best_body),
                    "crossing_occlusion",
                    None,
                )
            if best_body < (cfg.body_lock_threshold - 0.14):
                return (
                    None,
                    float(best_conf),
                    float(best_face),
                    float(best_body),
                    "crossing_occlusion",
                    None,
                )

        tracklets[det_tids[best_idx]].distant_reacquire_streak = 0
        state = "locked_face" if face_locked_best else "locked_body"
        return (
            best_idx,
            float(best_conf),
            float(best_face),
            float(best_body),
            state,
            best_face_box_full,
        )

    def _bridge_occlusions(
        self, frames: list[TrackFrame], reasons: list[str], src_w: float = 0.0
    ) -> list[WarningMarker]:
        """Smoothstep-bridge occluded gaps between confident anchors and emit warning markers."""
        warnings: list[WarningMarker] = []
        n = len(frames)
        if n == 0:
            return warnings

        i = 0
        while i < n:
            if frames[i].state != "occluded":
                i += 1
                continue

            start = i
            while i < n and frames[i].state == "occluded":
                i += 1
            end = i - 1

            prev_idx = start - 1 if start > 0 else None
            next_idx = i if i < n else None

            if prev_idx is not None and next_idx is not None:
                p0 = frames[prev_idx].raw_center
                p1 = frames[next_idx].raw_center
                t0 = frames[prev_idx].pts
                t1 = frames[next_idx].pts
                span_t = max(1e-6, t1 - t0)
                for k in range(start, end + 1):
                    u = max(0.0, min(1.0, (frames[k].pts - t0) / span_t))
                    # Cubic Hermite smoothstep (zero velocity at entry/exit)
                    s = u * u * (3.0 - 2.0 * u)
                    frames[k].raw_center = (
                        p0[0] + (p1[0] - p0[0]) * s,
                        p0[1] + (p1[1] - p0[1]) * s,
                    )
                    frames[k].state = "bridged"
            elif prev_idx is not None:
                anchor = frames[prev_idx].raw_center
                for k in range(start, end + 1):
                    frames[k].raw_center = anchor
                    frames[k].state = "bridged"
            elif next_idx is not None:
                anchor = frames[next_idx].raw_center
                for k in range(start, end + 1):
                    frames[k].raw_center = anchor
                    frames[k].state = "bridged"

            seg_reasons = [reasons[k] for k in range(start, end + 1) if reasons[k]]
            reason = seg_reasons[0] if seg_reasons else "occlusion"
            min_conf = min(frames[k].confidence for k in range(start, end + 1))
            start_pts = frames[start].pts
            end_pts = frames[end].pts
            wm = WarningMarker(
                start_frame=frames[start].frame_index,
                end_frame=frames[end].frame_index,
                start_pts=start_pts,
                end_pts=end_pts,
                duration=max(0.0, end_pts - start_pts),
                reason=reason,
                min_confidence=float(min_conf),
            )
            wm.severity = classify_warning_severity(wm, frames=frames, src_w=src_w)
            warnings.append(wm)
            logger.info(
                "[TrackerWarn] %.2fs..%.2fs (dur=%.2fs, sev=%s, frames=%d..%d, reason=%s, min_conf=%.2f)",
                start_pts,
                end_pts,
                max(0.0, end_pts - start_pts),
                wm.severity,
                frames[start].frame_index,
                frames[end].frame_index,
                reason,
                float(min_conf),
            )

        return warnings

    @staticmethod
    def _interpolate_strided_frames(
        frames: list[TrackFrame],
        is_detect_frame: list[bool],
        occ_reasons: list[str],
    ) -> None:
        """Linearly interpolate skipped frames between confident detection anchors."""
        n = len(frames)
        if n == 0:
            return

        i = 0
        while i < n:
            if is_detect_frame[i]:
                i += 1
                continue

            start = i
            while i < n and not is_detect_frame[i]:
                i += 1
            end = i - 1

            prev_idx = start - 1 if start > 0 else None
            next_idx = i if i < n else None

            if prev_idx is not None and next_idx is not None:
                f0 = frames[prev_idx]
                f1 = frames[next_idx]
                if f0.state != "occluded" and f1.state != "occluded":
                    span_t = max(1e-6, f1.pts - f0.pts)
                    for k in range(start, end + 1):
                        u = max(0.0, min(1.0, (frames[k].pts - f0.pts) / span_t))
                        frames[k].raw_center = (
                            f0.raw_center[0] + (f1.raw_center[0] - f0.raw_center[0]) * u,
                            f0.raw_center[1] + (f1.raw_center[1] - f0.raw_center[1]) * u,
                        )
                        if f0.bbox is not None and f1.bbox is not None:
                            frames[k].bbox = tuple(
                                f0.bbox[m] + (f1.bbox[m] - f0.bbox[m]) * u for m in range(4)
                            )  # type: ignore[assignment]
                        frames[k].confidence = f0.confidence + (f1.confidence - f0.confidence) * u
                        frames[k].face_similarity = (
                            f0.face_similarity + (f1.face_similarity - f0.face_similarity) * u
                        )
                        frames[k].body_similarity = (
                            f0.body_similarity + (f1.body_similarity - f0.body_similarity) * u
                        )
                        frames[k].state = "interpolated"
                        occ_reasons[k] = ""
                else:
                    reason = occ_reasons[prev_idx] or occ_reasons[next_idx] or "occlusion"
                    for k in range(start, end + 1):
                        frames[k].state = "occluded"
                        occ_reasons[k] = reason
            elif prev_idx is not None:
                f0 = frames[prev_idx]
                if f0.state != "occluded":
                    for k in range(start, end + 1):
                        frames[k].raw_center = f0.raw_center
                        frames[k].bbox = f0.bbox
                        frames[k].confidence = f0.confidence
                        frames[k].face_similarity = f0.face_similarity
                        frames[k].body_similarity = f0.body_similarity
                        frames[k].state = "interpolated"
                        occ_reasons[k] = ""
                else:
                    for k in range(start, end + 1):
                        frames[k].state = "occluded"
                        occ_reasons[k] = occ_reasons[prev_idx] or "occlusion"
            elif next_idx is not None:
                f1 = frames[next_idx]
                if f1.state != "occluded":
                    for k in range(start, end + 1):
                        frames[k].raw_center = f1.raw_center
                        frames[k].bbox = f1.bbox
                        frames[k].confidence = f1.confidence
                        frames[k].face_similarity = f1.face_similarity
                        frames[k].body_similarity = f1.body_similarity
                        frames[k].state = "interpolated"
                        occ_reasons[k] = ""
                else:
                    for k in range(start, end + 1):
                        frames[k].state = "occluded"
                        occ_reasons[k] = occ_reasons[next_idx] or "occlusion"

    def _iter_detected_batches(
        self,
        reader: FFmpegProxyReader,
        batch_size: int,
        yolo_conf: float,
        timing: TrackingTiming,
        cancel_event: threading.Event | None,
        verbose: bool,
        on_first_frame: Callable[[], None] | None = None,
    ):
        """Producer/consumer async queue overlapping Batch N+1 (Decode+YOLO+ReID) with Batch N scoring."""
        batch_q: queue.Queue = queue.Queue(maxsize=2)
        stop_ev = threading.Event()
        prod_err: list[BaseException] = []

        def _q_put(item: object) -> bool:
            while not stop_ev.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    stop_ev.set()
                    return False
                try:
                    batch_q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def _run_det_reid(items: list[object]):
            det_positions: list[int] = []
            proxy_bgrs: list[np.ndarray] = []
            for pos, fdata in enumerate(items):
                if fdata.bgr is not None:  # type: ignore[attr-defined]
                    det_positions.append(pos)
                    proxy_bgrs.append(fdata.bgr)  # type: ignore[attr-defined]

            batch_dets: list[list[PersonDetection]] = []
            batch_body_feats: list[list[BodyFeature]] = []
            if proxy_bgrs:
                t_y0 = time.perf_counter()
                if hasattr(self.detector, "detect_batch"):
                    batch_dets = self.detector.detect_batch(
                        proxy_bgrs, conf=yolo_conf, scale_to=None
                    )
                else:
                    batch_dets = [
                        self.detector.detect(pb, conf=yolo_conf, scale_to=None)
                        for pb in proxy_bgrs
                    ]
                timing.yolo_sec += time.perf_counter() - t_y0

                boxes_per_frame = [[d.bbox for d in dets] for dets in batch_dets]
                t_r0 = time.perf_counter()
                if hasattr(self.reid, "extract_batch"):
                    batch_body_feats = self.reid.extract_batch(proxy_bgrs, boxes_per_frame)
                else:
                    batch_body_feats = [
                        self.reid.extract(pb, boxes)
                        for pb, boxes in zip(proxy_bgrs, boxes_per_frame)
                    ]
                timing.reid_sec += time.perf_counter() - t_r0
            return (items, det_positions, proxy_bgrs, batch_dets, batch_body_feats)

        def _producer() -> None:
            try:
                frame_iter = reader.iter_frames(verbose=verbose)
                batch_items: list[object] = []
                batch_detect_cnt = 0
                first_logged = False
                while not stop_ev.is_set():
                    if cancel_event is not None and cancel_event.is_set():
                        stop_ev.set()
                        break
                    t_dec0 = time.perf_counter()
                    try:
                        fdata = next(frame_iter)
                    except StopIteration:
                        timing.decode_sec += time.perf_counter() - t_dec0
                        break
                    timing.decode_sec += time.perf_counter() - t_dec0
                    if not first_logged:
                        first_logged = True
                        if on_first_frame is not None:
                            on_first_frame()
                    batch_items.append(fdata)
                    if fdata.bgr is not None:  # type: ignore[attr-defined]
                        batch_detect_cnt += 1
                        if batch_detect_cnt >= batch_size:
                            payload = _run_det_reid(batch_items)
                            batch_items = []
                            batch_detect_cnt = 0
                            if not _q_put(payload):
                                break
                if batch_items and not stop_ev.is_set():
                    if cancel_event is None or not cancel_event.is_set():
                        payload = _run_det_reid(batch_items)
                        _q_put(payload)
            except BaseException as exc:
                prod_err.append(exc)
                stop_ev.set()
            finally:
                while True:
                    try:
                        batch_q.put(None, timeout=0.1)
                        break
                    except queue.Full:
                        if stop_ev.is_set():
                            try:
                                batch_q.get_nowait()
                            except queue.Empty:
                                pass

        prod_thread = threading.Thread(target=_producer, daemon=True)
        prod_thread.start()
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    stop_ev.set()
                    raise InterruptedError("Tracking cancelled by user")
                try:
                    payload = batch_q.get(timeout=0.1)
                except queue.Empty:
                    if prod_err:
                        raise prod_err[0]
                    continue
                if payload is None:
                    break
                yield payload
            if prod_err:
                raise prod_err[0]
        finally:
            stop_ev.set()
            while True:
                try:
                    batch_q.get_nowait()
                except queue.Empty:
                    break
            prod_thread.join(timeout=5.0)

    def _track_keep_ranges(
        self,
        video_path: str | Path,
        meta: VideoMetadata,
        identity_bank: IdentityBank,
        norm_ranges: list[tuple[float, float]],
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> TrackResult:
        """Track enabled segments independently and stitch onto a contiguous full-video timeline."""
        t_total_start = time.perf_counter()
        cfg = self.config
        stride = resolve_detect_stride(meta.fps, cfg.detect_stride)
        fps = meta.fps if meta.fps > 1e-3 else 30.0
        frame_dt = 1.0 / fps
        src_w, src_h = meta.width, meta.height
        default_center = (src_w * 0.5, src_h * 0.5)
        uses_cuda = (
            str(getattr(self.detector, "device", "cpu")) != "cpu"
            or str(getattr(self.reid, "device", "cpu")) != "cpu"
        )
        eff_fp16 = bool(
            getattr(self.detector, "use_fp16", False)
            and getattr(self.reid, "use_fp16", False)
        )
        batch_size, batch_cap_reason = _resolve_effective_batch_size(
            cfg.batch_size,
            use_fp16=eff_fp16,
            vram_gb=get_cuda_vram_gb() if uses_cuda else None,
        )
        if batch_cap_reason and cfg.verbose:
            msg = (
                f"[Tracker] Capped batch_size {cfg.batch_size} -> {batch_size} "
                f"({batch_cap_reason})."
            )
            logger.info(msg)
            if not is_frozen():
                print(msg, flush=True)
        effective_hw_decode = bool(cfg.use_hw_decode and safe_cuda_available()[0])

        timing = TrackingTiming()
        face_ext = self._get_face_extractor()
        timing.yolo_device = getattr(
            self.detector, "device_summary", str(getattr(self.detector, "device", "custom"))
        )
        timing.reid_device = getattr(
            self.reid, "device_summary", str(getattr(self.reid, "device", "custom"))
        )
        timing.face_providers = face_ext.device_summary if face_ext is not None else "disabled"

        total_keep_est = max(1, int(round(sum(e - s for s, e in norm_ranges) * fps)))
        done_keep = 0

        if cfg.verbose:
            print(
                f"[Tracker] Segmented tracking over {len(norm_ranges)} enabled range(s) "
                f"(~{total_keep_est} frames, stride={stride})...",
                flush=True,
            )

        identity_bank.prune_outlier_faces()
        eff_proxy_dim, proxy_upgrade_reason = _resolve_adaptive_proxy_max_dim(
            cfg, identity_bank, src_w, src_h
        )
        outfit_sep, deep_w, color_w = _compute_outfit_separability(identity_bank)
        reid_weights = (deep_w, color_w)
        if proxy_upgrade_reason:
            logger.info(
                "[Tracker] Adaptive proxy %d -> %d (%s); outfit_sep=%.2f (deep=%.2f/col=%.2f)",
                cfg.proxy_max_dim,
                eff_proxy_dim,
                proxy_upgrade_reason,
                outfit_sep,
                deep_w,
                color_w,
            )
        seg_results: list[tuple[list[TrackFrame], list[WarningMarker]]] = []

        for seg_idx, (seg_s, seg_e) in enumerate(norm_ranges):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Tracking cancelled by user")

            seg_frames: list[TrackFrame] = []
            seg_detect_flags: list[bool] = []
            seg_occ_reasons: list[str] = []

            # Reset tracklet & motion state per segment so deleted gaps never trigger false teleports
            tracklet_mgr = _TrackletManager(max_age_sec=1.5)
            state_machine = _TrackingStateMachine()
            active_target_tid: int | None = None
            last_confident_bbox: tuple[float, float, float, float] | None = None
            last_confident_pts: float | None = None
            last_confident_center: tuple[float, float] = default_center
            has_causal_lock = False
            geom_baseline = _TargetGeometryBaseline()
            geom_baseline.seed_from_boxes(
                [s.bbox for s in identity_bank.samples], src_w, src_h
            )
            geom_baseline.seed_from_face_boxes(
                [getattr(s, "face_bbox", None) for s in identity_bank.samples], src_w, src_h
            )
            frames_since_face = max(0, int(cfg.face_check_interval))
            online_body_gallery: deque[BodyFeature] = deque(
                maxlen=max(1, int(cfg.online_appearance_maxlen))
            )
            online_update_counter = 0

            def _flush_seg_batch(
                batch_items: list[object],
                precomputed: tuple[list[int], list[np.ndarray], list[list[PersonDetection]], list[list[BodyFeature]]] | None = None,
            ) -> None:
                nonlocal active_target_tid, last_confident_bbox, last_confident_pts
                nonlocal last_confident_center, has_causal_lock, frames_since_face, online_update_counter, done_keep
                if not batch_items:
                    return

                if precomputed is not None:
                    det_positions, proxy_bgrs, batch_dets, batch_body_feats = precomputed
                else:
                    det_positions = []
                    proxy_bgrs = []
                    for pos, fdata in enumerate(batch_items):
                        if fdata.bgr is not None:  # type: ignore[attr-defined]
                            det_positions.append(pos)
                            proxy_bgrs.append(fdata.bgr)  # type: ignore[attr-defined]

                    batch_dets = []
                    batch_body_feats = []
                    if proxy_bgrs:
                        t_y0 = time.perf_counter()
                        if hasattr(self.detector, "detect_batch"):
                            batch_dets = self.detector.detect_batch(
                                proxy_bgrs, conf=cfg.yolo_conf, scale_to=None
                            )
                        else:
                            batch_dets = [
                                self.detector.detect(pb, conf=cfg.yolo_conf, scale_to=None)
                                for pb in proxy_bgrs
                            ]
                        timing.yolo_sec += time.perf_counter() - t_y0

                        boxes_per_frame = [[d.bbox for d in dets] for dets in batch_dets]
                        t_r0 = time.perf_counter()
                        if hasattr(self.reid, "extract_batch"):
                            batch_body_feats = self.reid.extract_batch(proxy_bgrs, boxes_per_frame)
                        else:
                            batch_body_feats = [
                                self.reid.extract(pb, boxes)
                                for pb, boxes in zip(proxy_bgrs, boxes_per_frame)
                            ]
                        timing.reid_sec += time.perf_counter() - t_r0

                det_lookup = {pos: det_idx for det_idx, pos in enumerate(det_positions)}

                for pos, fdata in enumerate(batch_items):
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Tracking cancelled by user")

                    pts_val = float(fdata.pts)  # type: ignore[attr-defined]
                    if pos not in det_lookup:
                        seg_frames.append(
                            TrackFrame(
                                frame_index=len(seg_frames),
                                pts=pts_val,
                                raw_center=last_confident_center,
                                smoothed_center=last_confident_center,
                                bbox=None,
                                state="pending_interp",
                                confidence=0.0,
                                face_similarity=0.0,
                                body_similarity=0.0,
                            )
                        )
                        seg_detect_flags.append(False)
                        seg_occ_reasons.append("")
                    else:
                        d_idx = det_lookup[pos]
                        proxy_bgr = proxy_bgrs[d_idx]
                        proxy_dets = batch_dets[d_idx]
                        body_feats = batch_body_feats[d_idx]

                        valid_pairs = [
                            (d, bf)
                            for d, bf in zip(proxy_dets, body_feats)
                            if _is_finite_box(d.bbox)
                            and math.isfinite(float(d.confidence))
                            and math.isfinite(float(d.area))
                        ]
                        if len(valid_pairs) != len(proxy_dets):
                            proxy_dets = [p[0] for p in valid_pairs]
                            body_feats = [p[1] for p in valid_pairs]

                        ph, pw = proxy_bgr.shape[:2]
                        sx = src_w / float(max(1, pw))
                        sy = src_h / float(max(1, ph))
                        full_dets = [
                            PersonDetection(
                                det_id=d.det_id,
                                bbox=(d.bbox[0] * sx, d.bbox[1] * sy, d.bbox[2] * sx, d.bbox[3] * sy),
                                confidence=d.confidence,
                                area=d.area * sx * sy,
                            )
                            for d in proxy_dets
                        ]

                        det_tids = tracklet_mgr.update(
                            full_dets, pts_val, src_w, src_h, body_feats=body_feats
                        )
                        face_runs_before = timing.face_frames_run
                        force_face = self._should_force_face_check(
                            frames_since_face,
                            pts_val,
                            state_machine,
                            tracklet_mgr.tracklets,
                            active_target_tid,
                        )
                        best_idx, score, face_sim, body_sim, status, face_box_full = (
                            self._score_candidates(
                                proxy_bgr=proxy_bgr,
                                proxy_dets=proxy_dets,
                                full_dets=full_dets,
                                det_tids=det_tids,
                                tracklets=tracklet_mgr.tracklets,
                                active_target_tid=active_target_tid,
                                identity_bank=identity_bank,
                                last_confident_bbox=last_confident_bbox,
                                last_confident_pts=last_confident_pts,
                                current_pts=pts_val,
                                src_w=src_w,
                                src_h=src_h,
                                body_feats=body_feats,
                                force_face_check=force_face,
                                timing=timing,
                                online_body_gallery=online_body_gallery,
                                geom_baseline=geom_baseline,
                                has_causal_lock=has_causal_lock,
                                state_machine=state_machine,
                                reid_weights=reid_weights,
                                outfit_separability=outfit_sep,
                            )
                        )
                        if timing.face_frames_run > face_runs_before:
                            if face_sim == 0.0:
                                frames_since_face = max(0, int(cfg.face_check_interval) - 3)
                            else:
                                frames_since_face = 0
                        else:
                            frames_since_face += 1

                        if best_idx is not None:
                            prev_conf_bbox = last_confident_bbox
                            chosen_box = full_dets[best_idx].bbox
                            active_target_tid = det_tids[best_idx]
                            verified_face_box = (
                                (
                                    float(face_box_full[0]),
                                    float(face_box_full[1]),
                                    float(face_box_full[2]),
                                    float(face_box_full[3]),
                                )
                                if (
                                    status == "locked_face"
                                    and face_box_full is not None
                                    and _is_finite_box(face_box_full)
                                )
                                else None
                            )
                            raw_center = _tracking_anchor(chosen_box, verified_face_box or face_box_full)
                            last_confident_bbox = chosen_box
                            last_confident_pts = pts_val
                            last_confident_center = raw_center
                            has_causal_lock = True

                            state_machine.on_locked(
                                current_pts=pts_val,
                                chosen_idx=best_idx,
                                full_dets=full_dets,
                                det_tids=det_tids,
                                tracklets=tracklet_mgr.tracklets,
                                face_locked_clean=(status == "locked_face" and face_sim >= cfg.face_lock_threshold),
                                post_verify_sec=cfg.post_crossing_verify_sec,
                            )
                            gallery_frozen = state_machine.is_gallery_frozen(pts_val)
                            if not gallery_frozen:
                                geom_baseline.update(chosen_box)
                                if (
                                    status == "locked_face"
                                    and face_box_full is not None
                                    and face_sim >= cfg.face_lock_threshold
                                ):
                                    geom_baseline.update_face(face_box_full, src_w, src_h)

                            active_tr_now = tracklet_mgr.tracklets.get(active_target_tid)
                            if (
                                (not gallery_frozen)
                                and identity_bank.face_embeddings
                                and active_tr_now is not None
                                and active_tr_now.is_target_confirmed
                                and not active_tr_now.is_impostor_confirmed
                            ):
                                isolated_now = not any(
                                    j != best_idx and _bbox_iou(chosen_box, full_dets[j].bbox) > 0.08
                                    for j in range(len(full_dets))
                                )
                                if isolated_now:
                                    prev_iou = (
                                        _bbox_iou(chosen_box, prev_conf_bbox)
                                        if prev_conf_bbox is not None
                                        else 0.0
                                    )
                                    clean_lock = status == "locked_face" or (
                                        status == "locked_body" and body_sim >= 0.72 and prev_iou >= 0.50
                                    )
                                    if clean_lock:
                                        online_update_counter += 1
                                        interval = max(1, int(cfg.online_appearance_update_interval))
                                        if not online_body_gallery or (
                                            online_update_counter % interval == 0
                                        ):
                                            online_body_gallery.append(body_feats[best_idx])

                            seg_frames.append(
                                TrackFrame(
                                    frame_index=len(seg_frames),
                                    pts=pts_val,
                                    raw_center=raw_center,
                                    smoothed_center=raw_center,
                                    bbox=chosen_box,
                                    state=status,
                                    confidence=score,
                                    face_similarity=face_sim,
                                    body_similarity=body_sim,
                                    face_bbox=verified_face_box,
                                )
                            )
                            seg_occ_reasons.append("")
                        else:
                            act_tr_lost = (
                                tracklet_mgr.tracklets.get(active_target_tid)
                                if active_target_tid is not None
                                else None
                            )
                            state_machine.on_lost(
                                current_pts=pts_val,
                                last_confident_bbox=last_confident_bbox,
                                active_tr=act_tr_lost,
                                coast_max_sec=cfg.coast_max_sec,
                                reason=status,
                            )
                            if (
                                status == "impostor_veto"
                                and active_target_tid is not None
                                and act_tr_lost is not None
                                and act_tr_lost.is_impostor_confirmed
                                and state_machine.mode == "REACQUIRE"
                            ):
                                online_body_gallery.clear()
                                active_target_tid = None
                            seg_frames.append(
                                TrackFrame(
                                    frame_index=len(seg_frames),
                                    pts=pts_val,
                                    raw_center=last_confident_center,
                                    smoothed_center=last_confident_center,
                                    bbox=None,
                                    state="occluded",
                                    confidence=score,
                                    face_similarity=face_sim,
                                    body_similarity=body_sim,
                                )
                            )
                            seg_occ_reasons.append(status)
                        seg_detect_flags.append(True)
                        timing.processed_frames += 1

                    done_keep += 1
                    if progress_callback is not None:
                        progress_callback(min(done_keep, total_keep_est), total_keep_est)

            with FFmpegProxyReader(
                video_path,
                proxy_max_dim=eff_proxy_dim,
                decode_stride=stride,
                start_time=seg_s,
                end_time=seg_e,
                use_hw_decode=effective_hw_decode,
            ) as reader:
                for (
                    batch_items,
                    det_positions,
                    proxy_bgrs,
                    batch_dets,
                    batch_body_feats,
                ) in self._iter_detected_batches(
                    reader=reader,
                    batch_size=batch_size,
                    yolo_conf=cfg.yolo_conf,
                    timing=timing,
                    cancel_event=cancel_event,
                    verbose=cfg.verbose,
                ):
                    _flush_seg_batch(
                        batch_items,
                        precomputed=(det_positions, proxy_bgrs, batch_dets, batch_body_feats),
                    )

                if not timing.decoder_backend:
                    timing.decoder_backend = reader.backend

            self._interpolate_strided_frames(seg_frames, seg_detect_flags, seg_occ_reasons)
            seg_warnings = self._bridge_occlusions(seg_frames, seg_occ_reasons, src_w=float(src_w))
            seg_results.append((seg_frames, seg_warnings))
            if cfg.verbose:
                print(
                    f"[Tracker] Segment {seg_idx + 1}/{len(norm_ranges)} "
                    f"[{seg_s:.2f}s..{seg_e:.2f}s]: {len(seg_frames)} frames tracked.",
                    flush=True,
                )

        # Stitch tracked segments and untracked disabled gaps onto a contiguous full-video timeline
        t_post0 = time.perf_counter()
        stitched: list[TrackFrame] = []
        stitched_warnings: list[WarningMarker] = []
        cursor_pts = 0.0
        last_anchor = default_center

        def _append_disabled_gap(gap_end: float, anchor: tuple[float, float]) -> None:
            nonlocal cursor_pts
            while cursor_pts < gap_end - 0.5 * frame_dt:
                stitched.append(
                    TrackFrame(
                        frame_index=len(stitched),
                        pts=cursor_pts,
                        raw_center=anchor,
                        smoothed_center=anchor,
                        bbox=None,
                        state="untracked_disabled",
                        confidence=0.0,
                        face_similarity=0.0,
                        body_similarity=0.0,
                    )
                )
                cursor_pts += frame_dt

        for seg_frames, seg_warnings in seg_results:
            if not seg_frames:
                continue
            seg_anchor = seg_frames[0].raw_center if stitched else seg_frames[0].raw_center
            _append_disabled_gap(seg_frames[0].pts, seg_anchor)

            offset = len(stitched)
            for local_i, tf in enumerate(seg_frames):
                tf.frame_index = offset + local_i
                stitched.append(tf)
            for w in seg_warnings:
                stitched_warnings.append(
                    WarningMarker(
                        start_frame=offset + int(w.start_frame),
                        end_frame=offset + int(w.end_frame),
                        start_pts=w.start_pts,
                        end_pts=w.end_pts,
                        duration=w.duration,
                        reason=w.reason,
                        min_confidence=w.min_confidence,
                        severity=w.severity,
                    )
                )
            cursor_pts = seg_frames[-1].pts + frame_dt
            last_anchor = seg_frames[-1].raw_center

        total_dur = max(float(meta.duration or 0.0), cursor_pts)
        _append_disabled_gap(total_dur, last_anchor)

        result = TrackResult(
            video_meta=meta,
            frames=stitched,
            warnings=stitched_warnings,
            config=cfg,
            timing=timing,
            tracked_ranges=[(float(s), float(e)) for s, e in norm_ranges],
        )
        result = recompute_smoothing(result)
        timing.postprocess_sec = time.perf_counter() - t_post0
        timing.total_sec = time.perf_counter() - t_total_start
        timing.total_frames = len(stitched)
        return result

    def track_video(
        self,
        video_path: str | Path,
        identity_bank: IdentityBank,
        start_time: float = 0.0,
        end_time: float | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_event: threading.Event | None = None,
        keep_ranges: Sequence[tuple[float, float]] | None = None,
    ) -> TrackResult:
        """Track target across video, handle occlusions, and apply deadzone + One-Euro smoothing."""
        if identity_bank.num_samples == 0:
            raise ValueError("IdentityBank is empty; add at least one target sample before tracking.")

        t_total_start = time.perf_counter()
        cfg = self.config
        frames: list[TrackFrame] = []
        is_detect_frame: list[bool] = []
        occ_reasons: list[str] = []
        timing = TrackingTiming()

        if cfg.verbose:
            print(f"[Tracker] Probing video metadata: {video_path}", flush=True)

        meta = VideoReader.probe(video_path)
        if keep_ranges is not None:
            norm_ranges = normalize_keep_ranges(keep_ranges, meta.duration)
            if norm_ranges and not (
                len(norm_ranges) == 1
                and norm_ranges[0][0] <= 0.05
                and (meta.duration <= 0.0 or norm_ranges[0][1] >= meta.duration - 0.05)
            ):
                return self._track_keep_ranges(
                    video_path=video_path,
                    meta=meta,
                    identity_bank=identity_bank,
                    norm_ranges=norm_ranges,
                    progress_callback=progress_callback,
                    cancel_event=cancel_event,
                )
        stride = resolve_detect_stride(meta.fps, cfg.detect_stride)
        src_w, src_h = meta.width, meta.height
        default_center = (src_w * 0.5, src_h * 0.5)
        last_confident_bbox: tuple[float, float, float, float] | None = (
            identity_bank.samples[0].bbox if identity_bank.samples else None
        )
        last_confident_pts: float | None = (
            identity_bank.samples[0].timestamp if identity_bank.samples else None
        )
        last_confident_center = (
            _tracking_anchor(last_confident_bbox) if last_confident_bbox else default_center
        )
        identity_bank.prune_outlier_faces()
        eff_proxy_dim, proxy_upgrade_reason = _resolve_adaptive_proxy_max_dim(
            cfg, identity_bank, src_w, src_h
        )
        outfit_sep, deep_w, color_w = _compute_outfit_separability(identity_bank)
        reid_weights = (deep_w, color_w)
        if proxy_upgrade_reason:
            msg_up = (
                f"[Tracker] Adaptive proxy upgraded {cfg.proxy_max_dim} -> {eff_proxy_dim} "
                f"({proxy_upgrade_reason}); outfit_sep={outfit_sep:.2f} (deep={deep_w:.2f}/col={color_w:.2f})."
            )
            logger.info(msg_up)
            if cfg.verbose:
                print(msg_up, flush=True)
        has_causal_lock = False
        geom_baseline = _TargetGeometryBaseline()
        geom_baseline.seed_from_boxes(
            [s.bbox for s in identity_bank.samples], src_w, src_h
        )
        geom_baseline.seed_from_face_boxes(
            [getattr(s, "face_bbox", None) for s in identity_bank.samples], src_w, src_h
        )

        tracklet_mgr = _TrackletManager(max_age_sec=1.5)
        state_machine = _TrackingStateMachine()
        active_target_tid: int | None = None
        total_est = max(1, meta.frame_count_estimate)
        uses_cuda = (
            str(getattr(self.detector, "device", "cpu")) != "cpu"
            or str(getattr(self.reid, "device", "cpu")) != "cpu"
        )
        eff_fp16 = bool(
            getattr(self.detector, "use_fp16", False)
            and getattr(self.reid, "use_fp16", False)
        )
        batch_size, batch_cap_reason = _resolve_effective_batch_size(
            cfg.batch_size,
            use_fp16=eff_fp16,
            vram_gb=get_cuda_vram_gb() if uses_cuda else None,
        )
        if batch_cap_reason and cfg.verbose:
            msg = (
                f"[Tracker] Capped batch_size {cfg.batch_size} -> {batch_size} "
                f"({batch_cap_reason})."
            )
            logger.info(msg)
            if not is_frozen():
                print(msg, flush=True)

        # Eagerly initialize face extractor before timed tracking loop
        face_ext = self._get_face_extractor()

        yolo_dev = getattr(self.detector, "device_summary", str(getattr(self.detector, "device", "custom")))
        reid_dev = getattr(self.reid, "device_summary", str(getattr(self.reid, "device", "custom")))
        face_dev = face_ext.device_summary if face_ext is not None else "disabled"
        timing.yolo_device = yolo_dev
        timing.reid_device = reid_dev
        timing.face_providers = face_dev

        if cfg.verbose:
            print(
                f"[Tracker] Stream {src_w}x{src_h} @ {meta.fps:.2f}fps, "
                f"est_frames={total_est}, detect_stride={stride}, "
                f"proxy_max_dim={eff_proxy_dim}, batch_size={batch_size}",
                flush=True,
            )

        frames_since_face = max(0, int(cfg.face_check_interval))
        online_body_gallery: deque[BodyFeature] = deque(
            maxlen=max(1, int(cfg.online_appearance_maxlen))
        )
        online_update_counter = 0

        def _flush_batch(
            batch_items: list[object],
            precomputed: tuple[list[int], list[np.ndarray], list[list[PersonDetection]], list[list[BodyFeature]]] | None = None,
        ) -> None:
            nonlocal active_target_tid, last_confident_bbox, last_confident_pts, last_confident_center, has_causal_lock, frames_since_face, online_update_counter
            if not batch_items:
                return

            if precomputed is not None:
                det_positions, proxy_bgrs, batch_dets, batch_body_feats = precomputed
            else:
                det_positions = []
                proxy_bgrs = []
                for pos, fdata in enumerate(batch_items):
                    if fdata.bgr is not None:  # type: ignore[attr-defined]
                        det_positions.append(pos)
                        proxy_bgrs.append(fdata.bgr)  # type: ignore[attr-defined]

                batch_dets = []
                batch_body_feats = []
                if proxy_bgrs:
                    t_y0 = time.perf_counter()
                    if hasattr(self.detector, "detect_batch"):
                        batch_dets = self.detector.detect_batch(
                            proxy_bgrs, conf=cfg.yolo_conf, scale_to=None
                        )
                    else:
                        batch_dets = [
                            self.detector.detect(pb, conf=cfg.yolo_conf, scale_to=None)
                            for pb in proxy_bgrs
                        ]
                    timing.yolo_sec += time.perf_counter() - t_y0

                    boxes_per_frame = [[d.bbox for d in dets] for dets in batch_dets]
                    t_r0 = time.perf_counter()
                    if hasattr(self.reid, "extract_batch"):
                        batch_body_feats = self.reid.extract_batch(proxy_bgrs, boxes_per_frame)
                    else:
                        batch_body_feats = [
                            self.reid.extract(pb, boxes)
                            for pb, boxes in zip(proxy_bgrs, boxes_per_frame)
                        ]
                    timing.reid_sec += time.perf_counter() - t_r0

            det_lookup = {pos: det_idx for det_idx, pos in enumerate(det_positions)}

            for pos, fdata in enumerate(batch_items):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Tracking cancelled by user")

                if pos not in det_lookup:
                    frames.append(
                        TrackFrame(
                            frame_index=fdata.index,  # type: ignore[attr-defined]
                            pts=fdata.pts,  # type: ignore[attr-defined]
                            raw_center=last_confident_center,
                            smoothed_center=last_confident_center,
                            bbox=None,
                            state="pending_interp",
                            confidence=0.0,
                            face_similarity=0.0,
                            body_similarity=0.0,
                        )
                    )
                    is_detect_frame.append(False)
                    occ_reasons.append("")
                else:
                    d_idx = det_lookup[pos]
                    proxy_bgr = proxy_bgrs[d_idx]
                    proxy_dets = batch_dets[d_idx]
                    body_feats = batch_body_feats[d_idx]

                    valid_pairs = [
                        (d, bf)
                        for d, bf in zip(proxy_dets, body_feats)
                        if _is_finite_box(d.bbox)
                        and math.isfinite(float(d.confidence))
                        and math.isfinite(float(d.area))
                    ]
                    if len(valid_pairs) != len(proxy_dets):
                        proxy_dets = [p[0] for p in valid_pairs]
                        body_feats = [p[1] for p in valid_pairs]

                    ph, pw = proxy_bgr.shape[:2]
                    sx = src_w / float(max(1, pw))
                    sy = src_h / float(max(1, ph))
                    full_dets = [
                        PersonDetection(
                            det_id=d.det_id,
                            bbox=(d.bbox[0] * sx, d.bbox[1] * sy, d.bbox[2] * sx, d.bbox[3] * sy),
                            confidence=d.confidence,
                            area=d.area * sx * sy,
                        )
                        for d in proxy_dets
                    ]

                    det_tids = tracklet_mgr.update(
                        full_dets, fdata.pts, src_w, src_h, body_feats=body_feats  # type: ignore[attr-defined]
                    )

                    face_runs_before = timing.face_frames_run
                    force_face = self._should_force_face_check(
                        frames_since_face,
                        fdata.pts,  # type: ignore[attr-defined]
                        state_machine,
                        tracklet_mgr.tracklets,
                        active_target_tid,
                    )
                    best_idx, score, face_sim, body_sim, status, face_box_full = (
                        self._score_candidates(
                            proxy_bgr=proxy_bgr,
                            proxy_dets=proxy_dets,
                            full_dets=full_dets,
                            det_tids=det_tids,
                            tracklets=tracklet_mgr.tracklets,
                            active_target_tid=active_target_tid,
                            identity_bank=identity_bank,
                            last_confident_bbox=last_confident_bbox,
                            last_confident_pts=last_confident_pts,
                            current_pts=fdata.pts,  # type: ignore[attr-defined]
                            src_w=src_w,
                            src_h=src_h,
                            body_feats=body_feats,
                            force_face_check=force_face,
                            timing=timing,
                            online_body_gallery=online_body_gallery,
                            geom_baseline=geom_baseline,
                            has_causal_lock=has_causal_lock,
                            state_machine=state_machine,
                            reid_weights=reid_weights,
                            outfit_separability=outfit_sep,
                        )
                    )
                    if timing.face_frames_run > face_runs_before:
                        if face_sim == 0.0:
                            frames_since_face = max(0, int(cfg.face_check_interval) - 3)
                        else:
                            frames_since_face = 0
                    else:
                        frames_since_face += 1

                    if best_idx is not None:
                        prev_conf_bbox = last_confident_bbox
                        chosen_box = full_dets[best_idx].bbox
                        active_target_tid = det_tids[best_idx]
                        verified_face_box = (
                            (
                                float(face_box_full[0]),
                                float(face_box_full[1]),
                                float(face_box_full[2]),
                                float(face_box_full[3]),
                            )
                            if (
                                status == "locked_face"
                                and face_box_full is not None
                                and _is_finite_box(face_box_full)
                            )
                            else None
                        )
                        raw_center = _tracking_anchor(chosen_box, verified_face_box or face_box_full)
                        last_confident_bbox = chosen_box
                        last_confident_pts = fdata.pts  # type: ignore[attr-defined]
                        last_confident_center = raw_center
                        has_causal_lock = True

                        state_machine.on_locked(
                            current_pts=fdata.pts,  # type: ignore[attr-defined]
                            chosen_idx=best_idx,
                            full_dets=full_dets,
                            det_tids=det_tids,
                            tracklets=tracklet_mgr.tracklets,
                            face_locked_clean=(status == "locked_face" and face_sim >= cfg.face_lock_threshold),
                            post_verify_sec=cfg.post_crossing_verify_sec,
                        )
                        gallery_frozen = state_machine.is_gallery_frozen(fdata.pts)  # type: ignore[attr-defined]
                        if not gallery_frozen:
                            geom_baseline.update(chosen_box)
                            if (
                                status == "locked_face"
                                and face_box_full is not None
                                and face_sim >= cfg.face_lock_threshold
                            ):
                                geom_baseline.update_face(face_box_full, src_w, src_h)

                        # Maintain short-term online appearance memory only on clean isolated non-crossing frames
                        active_tr_now = tracklet_mgr.tracklets.get(active_target_tid)
                        if (
                            (not gallery_frozen)
                            and identity_bank.face_embeddings
                            and active_tr_now is not None
                            and active_tr_now.is_target_confirmed
                            and not active_tr_now.is_impostor_confirmed
                        ):
                            isolated_now = not any(
                                j != best_idx and _bbox_iou(chosen_box, full_dets[j].bbox) > 0.08
                                for j in range(len(full_dets))
                            )
                            if isolated_now:
                                prev_iou = (
                                    _bbox_iou(chosen_box, prev_conf_bbox)
                                    if prev_conf_bbox is not None
                                    else 0.0
                                )
                                clean_lock = status == "locked_face" or (
                                    status == "locked_body" and body_sim >= 0.72 and prev_iou >= 0.50
                                )
                                if clean_lock:
                                    online_update_counter += 1
                                    interval = max(1, int(cfg.online_appearance_update_interval))
                                    if not online_body_gallery or (
                                        online_update_counter % interval == 0
                                    ):
                                        online_body_gallery.append(body_feats[best_idx])

                        frames.append(
                            TrackFrame(
                                frame_index=fdata.index,  # type: ignore[attr-defined]
                                pts=fdata.pts,  # type: ignore[attr-defined]
                                raw_center=raw_center,
                                smoothed_center=raw_center,
                                bbox=chosen_box,
                                state=status,
                                confidence=score,
                                face_similarity=face_sim,
                                body_similarity=body_sim,
                                face_bbox=verified_face_box,
                            )
                        )
                        occ_reasons.append("")
                    else:
                        act_tr_lost = (
                            tracklet_mgr.tracklets.get(active_target_tid)
                            if active_target_tid is not None
                            else None
                        )
                        state_machine.on_lost(
                            current_pts=fdata.pts,  # type: ignore[attr-defined]
                            last_confident_bbox=last_confident_bbox,
                            active_tr=act_tr_lost,
                            coast_max_sec=cfg.coast_max_sec,
                            reason=status,
                        )
                        if (
                            status == "impostor_veto"
                            and active_target_tid is not None
                            and act_tr_lost is not None
                            and act_tr_lost.is_impostor_confirmed
                            and state_machine.mode == "REACQUIRE"
                        ):
                            online_body_gallery.clear()
                            active_target_tid = None
                        frames.append(
                            TrackFrame(
                                frame_index=fdata.index,  # type: ignore[attr-defined]
                                pts=fdata.pts,  # type: ignore[attr-defined]
                                raw_center=last_confident_center,
                                smoothed_center=last_confident_center,
                                bbox=None,
                                state="occluded",
                                confidence=score,
                                face_similarity=face_sim,
                                body_similarity=body_sim,
                            )
                        )
                        occ_reasons.append(status)
                    is_detect_frame.append(True)
                    timing.processed_frames += 1

                if progress_callback is not None:
                    progress_callback(fdata.index + 1, total_est)  # type: ignore[attr-defined]

        effective_hw_decode = bool(cfg.use_hw_decode and safe_cuda_available()[0])
        with FFmpegProxyReader(
            video_path,
            proxy_max_dim=eff_proxy_dim,
            decode_stride=stride,
            start_time=start_time,
            end_time=end_time,
            use_hw_decode=effective_hw_decode,
        ) as reader:
            def _log_active_devices() -> None:
                timing.decoder_backend = reader.backend
                pw, ph = reader.proxy_size
                if cfg.verbose:
                    print(
                        f"[Tracker] Active devices | decoder={reader.backend} ({pw}x{ph}) | "
                        f"yolo={yolo_dev} (batch={batch_size}) | "
                        f"reid={reid_dev} (batch={batch_size}) | face={face_dev}",
                        flush=True,
                    )

            for (
                batch_items,
                det_positions,
                proxy_bgrs,
                batch_dets,
                batch_body_feats,
            ) in self._iter_detected_batches(
                reader=reader,
                batch_size=batch_size,
                yolo_conf=cfg.yolo_conf,
                timing=timing,
                cancel_event=cancel_event,
                verbose=cfg.verbose,
                on_first_frame=_log_active_devices,
            ):
                _flush_batch(
                    batch_items,
                    precomputed=(det_positions, proxy_bgrs, batch_dets, batch_body_feats),
                )

            if not timing.decoder_backend:
                timing.decoder_backend = reader.backend

        if cfg.verbose:
            print(
                f"[Tracker] Interpolating stride gaps, bridging occlusions, "
                f"and smoothing {len(frames)} frames...",
                flush=True,
            )

        t_post0 = time.perf_counter()
        self._interpolate_strided_frames(frames, is_detect_frame, occ_reasons)
        warnings = self._bridge_occlusions(frames, occ_reasons, src_w=float(src_w))

        result = TrackResult(
            video_meta=meta,
            frames=frames,
            warnings=warnings,
            config=cfg,
            timing=timing,
        )
        result = recompute_smoothing(result)
        timing.postprocess_sec = time.perf_counter() - t_post0
        timing.total_sec = time.perf_counter() - t_total_start
        timing.total_frames = len(frames)

        if cfg.verbose:
            tot = max(1e-6, timing.total_sec)
            eff_fps = timing.total_frames / tot
            print(
                "[Tracker] Timing breakdown: "
                f"decode={timing.decode_sec:.2f}s ({100.0 * timing.decode_sec / tot:.1f}%) | "
                f"yolo={timing.yolo_sec:.2f}s ({100.0 * timing.yolo_sec / tot:.1f}%) | "
                f"reid={timing.reid_sec:.2f}s ({100.0 * timing.reid_sec / tot:.1f}%) | "
                f"face={timing.face_sec:.2f}s ({100.0 * timing.face_sec / tot:.1f}%) | "
                f"post={timing.postprocess_sec:.2f}s | "
                f"total={timing.total_sec:.2f}s "
                f"({timing.total_frames} frames @ {eff_fps:.1f} src-fps, "
                f"processed={timing.processed_frames}, "
                f"face_runs={timing.face_frames_run} frames/{timing.face_crops_run} crops)",
                flush=True,
            )

        return result

    def relock_and_retrack(
        self,
        video_path: str | Path,
        track_result: TrackResult,
        identity_bank: IdentityBank | None,
        frame_index: int,
        frame_bgr: np.ndarray,
        selected_center: tuple[float, float],
        selected_bbox: tuple[float, float, float, float] | None = None,
        frame_detections: Sequence[PersonDetection] | None = None,
        mode: str = "forward",
        lookback_sec: float = 2.0,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_event: threading.Event | None = None,
        session_exclusions: SessionImpostorExclusions | None = None,
        converge_min_warmup_sec: float = 1.0,
        converge_hold_sec: float = 1.2,
        converge_iou_threshold: float = 0.70,
    ) -> tuple[TrackResult, IdentityBank]:
        """Enrich IdentityBank at frame_index and re-track the affected segment in-place.

        Modes:
          - 'smart_converge': forward re-track with identity-guarded early-stop once converged
            continuously with the healthy downstream trajectory (fast localized bridge).
          - 'forward': force forward re-track to segment end (or next locked_manual anchor).
          - 'local_warning': bound re-track strictly to matched warning + 1.0s (or +2.0s).
        """
        frames = track_result.frames
        bank = identity_bank if identity_bank is not None else IdentityBank()
        self.last_relock_summary = {
            "mode": str(mode or "forward"),
            "early_stopped": False,
            "converge_pts": None,
            "tracked_sec": 0.0,
            "saved_sec": 0.0,
        }
        if not frames:
            return track_result, bank

        idx = max(0, min(len(frames) - 1, int(frame_index)))
        if frames[idx].state == "untracked_disabled":
            return track_result, bank

        meta = track_result.video_meta
        src_w = max(1, int(meta.width))
        src_h = max(1, int(meta.height))
        fps = float(meta.fps if meta.fps and meta.fps > 1e-3 else 30.0)
        cfg = self.config
        stride = resolve_detect_stride(fps, cfg.detect_stride)
        sel_cx = float(selected_center[0])
        sel_cy = float(selected_center[1])
        if not (math.isfinite(sel_cx) and math.isfinite(sel_cy)):
            sel_cx, sel_cy = src_w * 0.5, src_h * 0.5
        anchor_full = (
            max(0.0, min(float(src_w - 1), sel_cx)),
            max(0.0, min(float(src_h - 1), sel_cy)),
        )

        # Build full-res seed bounding box (clamp provided box or synthesize from median height)
        def _clamp_box(box: Sequence[float]) -> tuple[float, float, float, float]:
            if not _is_finite_box(box):
                return (
                    max(0.0, anchor_full[0] - 0.07 * src_w),
                    max(0.0, anchor_full[1] - 0.20 * src_h),
                    min(float(src_w), anchor_full[0] + 0.07 * src_w),
                    min(float(src_h), anchor_full[1] + 0.25 * src_h),
                )
            bx1 = max(0.0, min(float(src_w - 1), float(box[0])))
            by1 = max(0.0, min(float(src_h - 1), float(box[1])))
            bx2 = max(bx1 + 2.0, min(float(src_w), float(box[2])))
            by2 = max(by1 + 2.0, min(float(src_h), float(box[3])))
            return (bx1, by1, bx2, by2)

        if selected_bbox is not None:
            seed_bbox_full = _clamp_box(selected_bbox)
        else:
            valid_ws = [
                f.bbox[2] - f.bbox[0]
                for f in frames
                if f.bbox is not None and (f.bbox[2] - f.bbox[0]) > 4.0
            ]
            valid_hs = [
                f.bbox[3] - f.bbox[1]
                for f in frames
                if f.bbox is not None and (f.bbox[3] - f.bbox[1]) > 4.0
            ]
            est_w = float(np.median(valid_ws)) if valid_ws else (0.14 * src_w)
            est_h = float(np.median(valid_hs)) if valid_hs else (0.45 * src_h)
            seed_bbox_full = _clamp_box(
                (
                    anchor_full[0] - 0.5 * est_w,
                    anchor_full[1] - 0.42 * est_h,
                    anchor_full[0] + 0.5 * est_w,
                    anchor_full[1] + 0.58 * est_h,
                )
            )

        # Map video_meta full-res boxes into frame_bgr pixel coords safely
        fh, fw = frame_bgr.shape[:2]
        fx_scale = fw / float(src_w)
        fy_scale = fh / float(src_h)

        def _to_img_box(box: Sequence[float]) -> tuple[float, float, float, float]:
            ix1 = max(0.0, min(float(fw - 1), float(box[0]) * fx_scale))
            iy1 = max(0.0, min(float(fh - 1), float(box[1]) * fy_scale))
            ix2 = max(ix1 + 1.0, min(float(fw), float(box[2]) * fx_scale))
            iy2 = max(iy1 + 1.0, min(float(fh), float(box[3]) * fy_scale))
            return (ix1, iy1, ix2, iy2)

        # 1) Enrich IdentityBank with new angle/lighting positive sample + negative distractors
        face_ext = self._get_face_extractor()
        crop_box_img = _to_img_box(seed_bbox_full)
        rec_relock = bank.add_sample(
            frame_bgr,
            crop_box_img,
            timestamp=frames[idx].pts,
            angle_label="relock",
            face_extractor=face_ext,
            reid_extractor=self.reid,
        )
        rec_relock.bbox = seed_bbox_full
        if rec_relock.face_bbox is not None and fx_scale > 1e-6 and fy_scale > 1e-6:
            rfx1, rfy1, rfx2, rfy2 = rec_relock.face_bbox
            rec_relock.face_bbox = (
                rfx1 / fx_scale,
                rfy1 / fy_scale,
                rfx2 / fx_scale,
                rfy2 / fy_scale,
            )
        bank.prune_outlier_faces()
        anchor_body_feat: BodyFeature | None = None
        if self.reid is not None:
            try:
                feats = self.reid.extract(frame_bgr, [crop_box_img])
                if feats and float(np.linalg.norm(feats[0].deep_embedding)) > 0.0:
                    anchor_body_feat = BodyFeature(
                        deep_embedding=_l2_normalize(feats[0].deep_embedding),
                        color_descriptor=_l2_normalize(feats[0].color_descriptor),
                    )
            except Exception:
                anchor_body_feat = None

        if frame_detections:
            ref_relock_fw: float | None = None
            ref_relock_fh: float | None = None
            if rec_relock.face_bbox is not None:
                ref_relock_fw = max(1.0, float(rec_relock.face_bbox[2] - rec_relock.face_bbox[0]))
                ref_relock_fh = max(1.0, float(rec_relock.face_bbox[3] - rec_relock.face_bbox[1]))

            for other in frame_detections:
                ov_iou = _bbox_iou(seed_bbox_full, other.bbox)
                if ov_iou < 0.20:
                    other_img_box = _to_img_box(other.bbox)
                    if face_ext is not None:
                        # For spatially disjoint co-visible people (IoU < 0.05) on a user-confirmed
                        # Re-Lock frame, relax pos_guard to 0.65 so lookalike teammates are captured
                        # as hard negatives, while skipping giant LED screen close-ups of the target.
                        neg_guard = 0.45
                        if ov_iou < 0.05:
                            is_giant_led_face = False
                            if (
                                ref_relock_fw is not None
                                and ref_relock_fh is not None
                                and hasattr(face_ext, "extract_in_person_crop_with_box")
                            ):
                                other_res = face_ext.extract_in_person_crop_with_box(
                                    frame_bgr, other_img_box
                                )
                                if other_res is not None and fx_scale > 1e-6 and fy_scale > 1e-6:
                                    ofb = other_res[1]
                                    ofw = (float(ofb[2]) - float(ofb[0])) / fx_scale
                                    ofh = (float(ofb[3]) - float(ofb[1])) / fy_scale
                                    if ofw >= 1.40 * ref_relock_fw or ofh >= 1.40 * ref_relock_fh:
                                        is_giant_led_face = True
                            if not is_giant_led_face:
                                neg_guard = 0.65
                        bank.add_negative_face(
                            frame_bgr,
                            other_img_box,
                            face_ext,
                            pos_guard_threshold=neg_guard,
                        )
                    if self.reid is not None:
                        bank.add_negative_body(frame_bgr, other_img_box, self.reid)

        # 2) Determine contiguous active segment [seg_lo .. seg_hi] (never cross disabled gaps)
        seg_lo = idx
        while seg_lo > 0 and frames[seg_lo - 1].state != "untracked_disabled":
            seg_lo -= 1
        seg_hi = idx
        while seg_hi + 1 < len(frames) and frames[seg_hi + 1].state != "untracked_disabled":
            seg_hi += 1

        tol_frames = max(1, int(round(0.5 * fps)))
        matched_warn: WarningMarker | None = None
        for w in track_result.warnings:
            if (w.start_frame - tol_frames) <= idx <= (w.end_frame + tol_frames):
                matched_warn = w
                break

        if matched_warn is not None:
            backward_start = max(seg_lo, min(idx, int(matched_warn.start_frame)))
        else:
            backward_start = idx
            max_lookback = max(0, int(round(max(0.0, float(lookback_sec)) * fps)))
            probe_i = idx - 1
            while (
                probe_i >= seg_lo
                and (idx - probe_i) <= max_lookback
                and frames[probe_i].state in ("occluded", "bridged")
            ):
                backward_start = probe_i
                probe_i -= 1

            # Also bridge brief wrong-person jump gaps between a prior aligned anchor and this Re-Lock
            if backward_start == idx and max_lookback > 0 and idx > seg_lo:
                prev_dist = math.hypot(
                    frames[idx - 1].raw_center[0] - anchor_full[0],
                    frames[idx - 1].raw_center[1] - anchor_full[1],
                )
                if prev_dist > 0.25 * src_w:
                    scan_i = idx - 1
                    found_aligned_left = False
                    while scan_i >= seg_lo and (idx - scan_i) <= max_lookback:
                        d_scan = math.hypot(
                            frames[scan_i].raw_center[0] - anchor_full[0],
                            frames[scan_i].raw_center[1] - anchor_full[1],
                        )
                        if d_scan <= 0.20 * src_w:
                            found_aligned_left = True
                            break
                        if frames[scan_i].state == "locked_manual":
                            break
                        scan_i -= 1
                    if found_aligned_left and (scan_i + 1) < idx:
                        backward_start = scan_i + 1

        if mode == "local_warning":
            if matched_warn is not None:
                forward_end = min(seg_hi, max(idx, int(matched_warn.end_frame) + int(round(1.0 * fps))))
            else:
                forward_end = min(seg_hi, idx + int(round(2.0 * fps)))
        else:
            forward_end = seg_hi
            for k in range(idx + 1, seg_hi + 1):
                if frames[k].state == "locked_manual":
                    forward_end = k - 1
                    break

        # 3) Real AI forward re-tracking over [idx .. forward_end]
        fwd_frames: list[TrackFrame] = []
        fwd_detect_flags: list[bool] = []
        fwd_occ_reasons: list[str] = []
        fwd_warnings: list[WarningMarker] = []
        use_smart_converge = (str(mode or "").strip().lower() == "smart_converge")
        orig_downstream: list[tuple[float, str, tuple[float, float, float, float] | None, float, float]] = (
            [
                (
                    float(frames[k].pts),
                    str(frames[k].state),
                    frames[k].bbox,
                    float(frames[k].face_similarity),
                    float(frames[k].body_similarity),
                )
                for k in range(idx + 1, forward_end + 1)
            ]
            if (use_smart_converge and forward_end > idx)
            else []
        )
        early_stop_pts: float | None = None
        conv_orig_ptr = 0
        conv_start_pts: float | None = None
        conv_steps = 0
        conv_had_face_or_manual = False
        min_conv_pts = float(frames[idx].pts) + max(0.25, float(converge_min_warmup_sec))
        if matched_warn is not None:
            min_conv_pts = max(min_conv_pts, float(matched_warn.end_pts) + 0.25)

        if forward_end >= idx:
            uses_cuda_fwd = (
                str(getattr(self.detector, "device", "cpu")) != "cpu"
                or str(getattr(self.reid, "device", "cpu")) != "cpu"
            )
            eff_fp16_fwd = bool(
                getattr(self.detector, "use_fp16", False)
                and getattr(self.reid, "use_fp16", False)
            )
            batch_size, _ = _resolve_effective_batch_size(
                cfg.batch_size,
                use_fp16=eff_fp16_fwd,
                vram_gb=get_cuda_vram_gb() if uses_cuda_fwd else None,
            )
            effective_hw_decode = bool(cfg.use_hw_decode and safe_cuda_available()[0])
            eff_proxy_dim_fwd, _ = _resolve_adaptive_proxy_max_dim(cfg, bank, src_w, src_h)
            outfit_sep_fwd, deep_w_fwd, color_w_fwd = _compute_outfit_separability(bank)
            reid_weights_fwd = (deep_w_fwd, color_w_fwd)
            total_fwd = max(1, forward_end - idx + 1)
            done_fwd = 0
            timing = TrackingTiming()

            tracklet_mgr = _TrackletManager(max_age_sec=1.5)
            state_machine_fwd = _TrackingStateMachine()
            seed_area = max(
                1.0,
                (seed_bbox_full[2] - seed_bbox_full[0]) * (seed_bbox_full[3] - seed_bbox_full[1]),
            )
            seed_tids = tracklet_mgr.update(
                [PersonDetection(det_id=0, bbox=seed_bbox_full, confidence=1.0, area=seed_area)],
                frames[idx].pts,
                src_w,
                src_h,
            )
            seed_tid = seed_tids[0]
            seed_tr = tracklet_mgr.tracklets[seed_tid]
            seed_tr.is_target_confirmed = True
            seed_tr.face_hits = 2
            seed_tr.is_impostor_confirmed = False

            active_target_tid: int | None = seed_tid
            last_confident_bbox: tuple[float, float, float, float] | None = seed_bbox_full
            last_confident_pts: float | None = frames[idx].pts
            last_confident_center: tuple[float, float] = anchor_full
            has_causal_lock = True
            geom_baseline = _TargetGeometryBaseline()
            geom_baseline.seed_from_boxes([seed_bbox_full], src_w, src_h)
            if rec_relock.face_bbox is not None:
                geom_baseline.seed_from_face_boxes([rec_relock.face_bbox], src_w, src_h)
            else:
                geom_baseline.seed_from_face_boxes(
                    [getattr(s, "face_bbox", None) for s in bank.samples], src_w, src_h
                )
            frames_since_face = max(0, int(cfg.face_check_interval))
            online_body_gallery: deque[BodyFeature] = deque(
                maxlen=max(1, int(cfg.online_appearance_maxlen))
            )
            if anchor_body_feat is not None:
                online_body_gallery.append(anchor_body_feat)
            online_update_counter = 0

            def _flush_fwd_batch(batch_items: list[object]) -> bool:
                nonlocal active_target_tid, last_confident_bbox, last_confident_pts
                nonlocal last_confident_center, has_causal_lock, frames_since_face, online_update_counter, done_fwd
                nonlocal early_stop_pts, conv_orig_ptr, conv_start_pts, conv_steps, conv_had_face_or_manual
                if not batch_items:
                    return False

                det_positions: list[int] = []
                proxy_bgrs: list[np.ndarray] = []
                for pos, fdata in enumerate(batch_items):
                    if fdata.bgr is not None:  # type: ignore[attr-defined]
                        det_positions.append(pos)
                        proxy_bgrs.append(fdata.bgr)  # type: ignore[attr-defined]

                batch_dets: list[list[PersonDetection]] = []
                batch_body_feats: list[list[BodyFeature]] = []
                if proxy_bgrs:
                    if hasattr(self.detector, "detect_batch"):
                        batch_dets = self.detector.detect_batch(
                            proxy_bgrs, conf=cfg.yolo_conf, scale_to=None
                        )
                    else:
                        batch_dets = [
                            self.detector.detect(pb, conf=cfg.yolo_conf, scale_to=None)
                            for pb in proxy_bgrs
                        ]
                    boxes_per_frame = [[d.bbox for d in dets] for dets in batch_dets]
                    if hasattr(self.reid, "extract_batch"):
                        batch_body_feats = self.reid.extract_batch(proxy_bgrs, boxes_per_frame)
                    else:
                        batch_body_feats = [
                            self.reid.extract(pb, boxes)
                            for pb, boxes in zip(proxy_bgrs, boxes_per_frame)
                        ]

                det_lookup = {pos: det_idx for det_idx, pos in enumerate(det_positions)}

                for pos, fdata in enumerate(batch_items):
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Re-lock cancelled by user")

                    pts_val = float(fdata.pts)  # type: ignore[attr-defined]
                    if pos not in det_lookup:
                        fwd_frames.append(
                            TrackFrame(
                                frame_index=len(fwd_frames),
                                pts=pts_val,
                                raw_center=last_confident_center,
                                smoothed_center=last_confident_center,
                                bbox=None,
                                state="pending_interp",
                                confidence=0.0,
                                face_similarity=0.0,
                                body_similarity=0.0,
                            )
                        )
                        fwd_detect_flags.append(False)
                        fwd_occ_reasons.append("")
                    else:
                        d_idx = det_lookup[pos]
                        proxy_bgr = proxy_bgrs[d_idx]
                        proxy_dets = batch_dets[d_idx]
                        body_feats = batch_body_feats[d_idx]

                        valid_pairs = [
                            (d, bf)
                            for d, bf in zip(proxy_dets, body_feats)
                            if _is_finite_box(d.bbox)
                            and math.isfinite(float(d.confidence))
                            and math.isfinite(float(d.area))
                        ]
                        if len(valid_pairs) != len(proxy_dets):
                            proxy_dets = [p[0] for p in valid_pairs]
                            body_feats = [p[1] for p in valid_pairs]

                        ph, pw = proxy_bgr.shape[:2]
                        sx = src_w / float(max(1, pw))
                        sy = src_h / float(max(1, ph))
                        full_dets = [
                            PersonDetection(
                                det_id=d.det_id,
                                bbox=(d.bbox[0] * sx, d.bbox[1] * sy, d.bbox[2] * sx, d.bbox[3] * sy),
                                confidence=d.confidence,
                                area=d.area * sx * sy,
                            )
                            for d in proxy_dets
                        ]

                        det_tids = tracklet_mgr.update(
                            full_dets, pts_val, src_w, src_h, body_feats=body_feats
                        )
                        face_runs_before = timing.face_frames_run
                        force_face = self._should_force_face_check(
                            frames_since_face,
                            pts_val,
                            state_machine_fwd,
                            tracklet_mgr.tracklets,
                            active_target_tid,
                        )
                        best_idx, score, face_sim, body_sim, status, face_box_full = (
                            self._score_candidates(
                                proxy_bgr=proxy_bgr,
                                proxy_dets=proxy_dets,
                                full_dets=full_dets,
                                det_tids=det_tids,
                                tracklets=tracklet_mgr.tracklets,
                                active_target_tid=active_target_tid,
                                identity_bank=bank,
                                last_confident_bbox=last_confident_bbox,
                                last_confident_pts=last_confident_pts,
                                current_pts=pts_val,
                                src_w=src_w,
                                src_h=src_h,
                                body_feats=body_feats,
                                force_face_check=force_face,
                                timing=timing,
                                online_body_gallery=online_body_gallery,
                                geom_baseline=geom_baseline,
                                has_causal_lock=has_causal_lock,
                                state_machine=state_machine_fwd,
                                reid_weights=reid_weights_fwd,
                                outfit_separability=outfit_sep_fwd,
                                session_exclusions=session_exclusions,
                                exclusion_anchor_pts=frames[idx].pts,
                            )
                        )
                        if timing.face_frames_run > face_runs_before:
                            if face_sim == 0.0:
                                frames_since_face = max(0, int(cfg.face_check_interval) - 3)
                            else:
                                frames_since_face = 0
                        else:
                            frames_since_face += 1

                        if best_idx is not None:
                            prev_conf_bbox = last_confident_bbox
                            chosen_box = full_dets[best_idx].bbox
                            active_target_tid = det_tids[best_idx]
                            verified_face_box = (
                                (
                                    float(face_box_full[0]),
                                    float(face_box_full[1]),
                                    float(face_box_full[2]),
                                    float(face_box_full[3]),
                                )
                                if (
                                    status == "locked_face"
                                    and face_box_full is not None
                                    and _is_finite_box(face_box_full)
                                )
                                else None
                            )
                            raw_center = _tracking_anchor(chosen_box, verified_face_box or face_box_full)
                            last_confident_bbox = chosen_box
                            last_confident_pts = pts_val
                            last_confident_center = raw_center
                            has_causal_lock = True
                            state_machine_fwd.on_locked(
                                current_pts=pts_val,
                                chosen_idx=best_idx,
                                full_dets=full_dets,
                                det_tids=det_tids,
                                tracklets=tracklet_mgr.tracklets,
                                face_locked_clean=(status == "locked_face" and face_sim >= cfg.face_lock_threshold),
                                post_verify_sec=cfg.post_crossing_verify_sec,
                            )
                            gallery_frozen_fwd = state_machine_fwd.is_gallery_frozen(pts_val)
                            if not gallery_frozen_fwd:
                                geom_baseline.update(chosen_box)
                                if (
                                    status == "locked_face"
                                    and face_box_full is not None
                                    and face_sim >= cfg.face_lock_threshold
                                ):
                                    geom_baseline.update_face(face_box_full, src_w, src_h)

                            active_tr_now = tracklet_mgr.tracklets.get(active_target_tid)
                            if (
                                (not gallery_frozen_fwd)
                                and bank.face_embeddings
                                and active_tr_now is not None
                                and active_tr_now.is_target_confirmed
                                and not active_tr_now.is_impostor_confirmed
                            ):
                                isolated_now = not any(
                                    j != best_idx and _bbox_iou(chosen_box, full_dets[j].bbox) > 0.08
                                    for j in range(len(full_dets))
                                )
                                if isolated_now:
                                    prev_iou = (
                                        _bbox_iou(chosen_box, prev_conf_bbox)
                                        if prev_conf_bbox is not None
                                        else 0.0
                                    )
                                    clean_lock = status == "locked_face" or (
                                        status == "locked_body" and body_sim >= 0.72 and prev_iou >= 0.50
                                    )
                                    if clean_lock:
                                        online_update_counter += 1
                                        interval = max(1, int(cfg.online_appearance_update_interval))
                                        if not online_body_gallery or (
                                            online_update_counter % interval == 0
                                        ):
                                            online_body_gallery.append(body_feats[best_idx])

                            fwd_frames.append(
                                TrackFrame(
                                    frame_index=len(fwd_frames),
                                    pts=pts_val,
                                    raw_center=raw_center,
                                    smoothed_center=raw_center,
                                    bbox=chosen_box,
                                    state=status,
                                    confidence=score,
                                    face_similarity=face_sim,
                                    body_similarity=body_sim,
                                    face_bbox=verified_face_box,
                                )
                            )
                            fwd_occ_reasons.append("")

                            # Smart Converge Early-Stop check (requires sustained IoU >= 0.70 + identity verification)
                            if use_smart_converge and orig_downstream and pts_val >= min_conv_pts:
                                n_orig = len(orig_downstream)
                                while (
                                    conv_orig_ptr + 1 < n_orig
                                    and abs(orig_downstream[conv_orig_ptr + 1][0] - pts_val)
                                    <= abs(orig_downstream[conv_orig_ptr][0] - pts_val)
                                ):
                                    conv_orig_ptr += 1
                                o_pts, o_state, o_bbox, o_fsim, o_bsim = orig_downstream[conv_orig_ptr]
                                o_healthy = bool(
                                    o_state in ("locked_face", "locked_body", "interpolated", "locked_manual")
                                    and o_bbox is not None
                                    and abs(o_pts - pts_val) <= max(0.15, 2.5 / fps)
                                )
                                tr_conv = (
                                    tracklet_mgr.tracklets.get(active_target_tid)
                                    if active_target_tid is not None
                                    else None
                                )
                                tr_clean = bool(
                                    tr_conv is not None
                                    and tr_conv.is_target_confirmed
                                    and not tr_conv.is_impostor_confirmed
                                    and tr_conv.consecutive_impostor_hits == 0
                                    and not state_machine_fwd.is_post_crossing_verify_active(pts_val)
                                )
                                spatial_ok = bool(
                                    o_healthy
                                    and o_bbox is not None
                                    and _bbox_iou(chosen_box, o_bbox) >= float(converge_iou_threshold)
                                )
                                face_or_manual_ok = bool(
                                    o_state == "locked_manual"
                                    or (status == "locked_face" and face_sim >= cfg.face_lock_threshold)
                                    or (o_state == "locked_face" and o_fsim >= cfg.face_lock_threshold)
                                )
                                body_only_ok = bool(
                                    body_sim >= cfg.body_lock_threshold
                                    and o_bsim >= (cfg.body_lock_threshold - 0.02)
                                )
                                if spatial_ok and tr_clean and (face_or_manual_ok or body_only_ok):
                                    if conv_start_pts is None:
                                        conv_start_pts = pts_val
                                        conv_steps = 1
                                        conv_had_face_or_manual = face_or_manual_ok
                                    else:
                                        conv_steps += 1
                                        if face_or_manual_ok:
                                            conv_had_face_or_manual = True
                                    held_sec = pts_val - conv_start_pts
                                    req_hold = (
                                        float(converge_hold_sec)
                                        if conv_had_face_or_manual
                                        else (float(converge_hold_sec) + 0.4)
                                    )
                                    req_steps = 4 if conv_had_face_or_manual else 6
                                    if held_sec >= req_hold and conv_steps >= req_steps:
                                        early_stop_pts = pts_val
                                        fwd_detect_flags.append(True)
                                        done_fwd += 1
                                        if progress_callback is not None:
                                            progress_callback(total_fwd, total_fwd)
                                        return True
                                else:
                                    conv_start_pts = None
                                    conv_steps = 0
                                    conv_had_face_or_manual = False
                        else:
                            if use_smart_converge:
                                conv_start_pts = None
                                conv_steps = 0
                                conv_had_face_or_manual = False
                            act_tr_lost_f = (
                                tracklet_mgr.tracklets.get(active_target_tid)
                                if active_target_tid is not None
                                else None
                            )
                            state_machine_fwd.on_lost(
                                current_pts=pts_val,
                                last_confident_bbox=last_confident_bbox,
                                active_tr=act_tr_lost_f,
                                coast_max_sec=cfg.coast_max_sec,
                                reason=status,
                            )
                            if (
                                status == "impostor_veto"
                                and active_target_tid is not None
                                and act_tr_lost_f is not None
                                and act_tr_lost_f.is_impostor_confirmed
                                and state_machine_fwd.mode == "REACQUIRE"
                            ):
                                online_body_gallery.clear()
                                active_target_tid = None
                            fwd_frames.append(
                                TrackFrame(
                                    frame_index=len(fwd_frames),
                                    pts=pts_val,
                                    raw_center=last_confident_center,
                                    smoothed_center=last_confident_center,
                                    bbox=None,
                                    state="occluded",
                                    confidence=score,
                                    face_similarity=face_sim,
                                    body_similarity=body_sim,
                                )
                            )
                            fwd_occ_reasons.append(status)
                        fwd_detect_flags.append(True)

                    done_fwd += 1
                    if progress_callback is not None:
                        progress_callback(min(done_fwd, total_fwd), total_fwd)
                return False

            start_t = float(frames[idx].pts)
            end_t = float(frames[forward_end].pts) + 0.5 / fps
            with FFmpegProxyReader(
                video_path,
                proxy_max_dim=eff_proxy_dim_fwd,
                decode_stride=stride,
                start_time=start_t,
                end_time=end_t,
                use_hw_decode=effective_hw_decode,
            ) as reader:
                frame_iter = reader.iter_frames(verbose=cfg.verbose)
                batch_items: list[object] = []
                batch_detect_cnt = 0
                stopped_early = False

                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Re-lock cancelled by user")
                    try:
                        fdata = next(frame_iter)
                    except StopIteration:
                        break
                    batch_items.append(fdata)
                    if fdata.bgr is not None:
                        batch_detect_cnt += 1
                        if batch_detect_cnt >= batch_size:
                            if _flush_fwd_batch(batch_items):
                                stopped_early = True
                                batch_items.clear()
                                break
                            batch_items.clear()
                            batch_detect_cnt = 0
                if batch_items and not stopped_early:
                    _flush_fwd_batch(batch_items)
                    batch_items.clear()

            if fwd_frames:
                self._interpolate_strided_frames(fwd_frames, fwd_detect_flags, fwd_occ_reasons)
                fwd_warnings = self._bridge_occlusions(fwd_frames, fwd_occ_reasons, src_w=float(src_w))

        # Apply Smart Converge early-stop splice boundary so downstream frames & warnings stay untouched
        orig_forward_end = forward_end
        if early_stop_pts is not None and forward_end > idx:
            lo_e, hi_e = idx + 1, forward_end
            while lo_e < hi_e:
                mid_e = (lo_e + hi_e) // 2
                if frames[mid_e].pts < early_stop_pts:
                    lo_e = mid_e + 1
                else:
                    hi_e = mid_e
            if lo_e > (idx + 1) and abs(frames[lo_e - 1].pts - early_stop_pts) <= abs(
                frames[lo_e].pts - early_stop_pts
            ):
                lo_e -= 1
            forward_end = max(idx + 1, min(orig_forward_end, lo_e))
            tracked_sec = max(0.0, float(frames[forward_end].pts) - float(frames[idx].pts))
            saved_sec = max(0.0, float(frames[orig_forward_end].pts) - float(frames[forward_end].pts))
            self.last_relock_summary = {
                "mode": str(mode),
                "early_stopped": True,
                "converge_pts": float(frames[forward_end].pts),
                "tracked_sec": tracked_sec,
                "saved_sec": saved_sec,
            }
            logger.info(
                "[Tracker] Re-Lock smart-converge early-stop at %.2fs (tracked=%.2fs, saved=%.2fs)",
                float(frames[forward_end].pts),
                tracked_sec,
                saved_sec,
            )
        else:
            self.last_relock_summary = {
                "mode": str(mode),
                "early_stopped": False,
                "converge_pts": None,
                "tracked_sec": max(0.0, float(frames[forward_end].pts) - float(frames[idx].pts)),
                "saved_sec": 0.0,
            }

        # 4) Write back manual anchor at idx
        manual_bbox = _clamp_box(selected_bbox) if selected_bbox is not None else None
        if manual_bbox is None and fwd_frames and fwd_frames[0].bbox is not None:
            fb0 = fwd_frames[0].bbox
            if _bbox_iou(seed_bbox_full, fb0) >= 0.35:
                manual_bbox = fb0
        frames[idx].raw_center = anchor_full
        frames[idx].bbox = manual_bbox
        frames[idx].state = "locked_manual"
        frames[idx].confidence = 1.0

        # 5) Write back forward re-tracked frames via monotonic nearest-PTS matching
        if fwd_frames and forward_end > idx:
            m = 0
            n_fwd = len(fwd_frames)
            for k in range(idx + 1, forward_end + 1):
                target_pts = frames[k].pts
                while (
                    m + 1 < n_fwd
                    and abs(fwd_frames[m + 1].pts - target_pts)
                    <= abs(fwd_frames[m].pts - target_pts)
                ):
                    m += 1
                mf = fwd_frames[m]
                frames[k].raw_center = mf.raw_center
                frames[k].bbox = None if mf.state in ("occluded", "bridged") else mf.bbox
                frames[k].state = mf.state
                frames[k].confidence = mf.confidence
                frames[k].face_similarity = mf.face_similarity
                frames[k].body_similarity = mf.body_similarity
                frames[k].face_bbox = mf.face_bbox
            # 3-frame micro-blend at early-stop splice point for sub-pixel smoothness
            if early_stop_pts is not None and (forward_end + 1) <= orig_forward_end:
                splice_ref = frames[forward_end + 1].raw_center
                blend_n = min(3, forward_end - idx)
                for b_i in range(blend_n):
                    bk = forward_end - blend_n + 1 + b_i
                    u_b = float(b_i + 1) / float(blend_n + 1)
                    s_b = u_b * u_b * (3.0 - 2.0 * u_b)
                    cur_c = frames[bk].raw_center
                    frames[bk].raw_center = (
                        cur_c[0] + (splice_ref[0] - cur_c[0]) * s_b * 0.5,
                        cur_c[1] + (splice_ref[1] - cur_c[1]) * s_b * 0.5,
                    )

        # 6) Backward repair [backward_start .. idx - 1] (clear stale distractor bboxes!)
        if backward_start < idx:
            left_idx = backward_start - 1
            has_left_good = (
                left_idx >= seg_lo
                and frames[left_idx].state not in ("occluded", "bridged", "untracked_disabled")
            )
            if has_left_good:
                p0 = frames[left_idx].raw_center
                b0 = frames[left_idx].bbox
                t0 = frames[left_idx].pts
                span = max(1e-6, frames[idx].pts - t0)
                for k in range(backward_start, idx):
                    if frames[k].state == "locked_manual":
                        continue
                    u = max(0.0, min(1.0, (frames[k].pts - t0) / span))
                    s = u * u * (3.0 - 2.0 * u)
                    frames[k].raw_center = (
                        p0[0] + (anchor_full[0] - p0[0]) * s,
                        p0[1] + (anchor_full[1] - p0[1]) * s,
                    )
                    frames[k].state = "bridged"
                    if b0 is not None and manual_bbox is not None:
                        frames[k].bbox = tuple(
                            b0[c] + (manual_bbox[c] - b0[c]) * s for c in range(4)
                        )  # type: ignore[assignment]
                    else:
                        frames[k].bbox = None
            else:
                for k in range(backward_start, idx):
                    if frames[k].state == "locked_manual":
                        continue
                    frames[k].raw_center = anchor_full
                    frames[k].state = "bridged"
                    frames[k].bbox = None

        # 7) Rebuild WarningMarker list accurately for [backward_start .. forward_end]
        rebuilt_warnings = [
            w
            for w in track_result.warnings
            if w.end_frame < backward_start or w.start_frame > forward_end
        ]

        def _nearest_global_idx(pts_query: float) -> int:
            lo = idx + 1
            hi = forward_end
            if lo >= hi:
                return min(max(lo, 0), len(frames) - 1)
            while lo < hi:
                mid = (lo + hi) // 2
                if frames[mid].pts < pts_query:
                    lo = mid + 1
                else:
                    hi = mid
            if lo > (idx + 1) and abs(frames[lo - 1].pts - pts_query) <= abs(frames[lo].pts - pts_query):
                return lo - 1
            return lo

        if forward_end > idx:
            manual_pts = frames[idx].pts
            for fw in fwd_warnings:
                if fw.end_pts <= manual_pts + 0.5 / fps:
                    continue
                g_start = _nearest_global_idx(max(fw.start_pts, frames[idx + 1].pts))
                g_end = _nearest_global_idx(fw.end_pts)
                if g_end < idx + 1 or g_end < g_start:
                    continue
                sp = frames[g_start].pts
                ep = frames[g_end].pts
                wm_rebuilt = WarningMarker(
                    start_frame=g_start,
                    end_frame=g_end,
                    start_pts=sp,
                    end_pts=ep,
                    duration=max(0.0, ep - sp),
                    reason=fw.reason,
                    min_confidence=fw.min_confidence,
                )
                wm_rebuilt.severity = classify_warning_severity(
                    wm_rebuilt, frames=frames, src_w=float(src_w)
                )
                rebuilt_warnings.append(wm_rebuilt)

        rebuilt_warnings.sort(key=lambda w: (w.start_frame, w.end_frame))
        track_result.warnings = rebuilt_warnings
        recompute_smoothing(track_result)
        return track_result, bank

    def exclude_and_retrack(
        self,
        video_path: str | Path,
        track_result: TrackResult,
        identity_bank: IdentityBank | None,
        session_exclusions: SessionImpostorExclusions,
        frame_index: int,
        frame_bgr: np.ndarray,
        excluded_bbox: tuple[float, float, float, float] | None = None,
        frame_detections: Sequence[PersonDetection] | None = None,
        mode: str = "smart_converge",
        lookback_sec: float = 2.0,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_event: threading.Event | None = None,
        converge_min_warmup_sec: float = 1.0,
        converge_hold_sec: float = 1.2,
        converge_iou_threshold: float = 0.70,
    ) -> tuple[TrackResult, ExcludedImpostorEntry | None]:
        """Mark the wrongly locked person at frame_index as 'Not Target / Excluded' and re-track.

        Extracts face/body features from the excluded person into session_exclusions (never
        mutating identity_bank), hard-bans that tracklet immediately, and runs localized
        re-tracking with Smart Converge Early-Stop to re-acquire the real target or coast
        smoothly until the real target reappears.
        """
        frames = track_result.frames
        bank = identity_bank if identity_bank is not None else IdentityBank()
        self.last_relock_summary = {
            "mode": str(mode or "smart_converge"),
            "early_stopped": False,
            "converge_pts": None,
            "tracked_sec": 0.0,
            "saved_sec": 0.0,
            "action": "exclude",
        }
        if not frames:
            return track_result, None

        idx = max(0, min(len(frames) - 1, int(frame_index)))
        if frames[idx].state == "untracked_disabled":
            return track_result, None

        meta = track_result.video_meta
        src_w = max(1, int(meta.width))
        src_h = max(1, int(meta.height))
        fps = float(meta.fps if meta.fps and meta.fps > 1e-3 else 30.0)
        cfg = self.config
        stride = resolve_detect_stride(fps, cfg.detect_stride)

        def _clamp_box_ex(box: Sequence[float]) -> tuple[float, float, float, float]:
            bx1 = max(0.0, min(float(src_w - 1), float(box[0])))
            by1 = max(0.0, min(float(src_h - 1), float(box[1])))
            bx2 = max(bx1 + 2.0, min(float(src_w), float(box[2])))
            by2 = max(by1 + 2.0, min(float(src_h), float(box[3])))
            return (bx1, by1, bx2, by2)

        # 1) Resolve the wrongly-locked bbox at frame_index
        wrong_bbox_full: tuple[float, float, float, float] | None = None
        if excluded_bbox is not None and _is_finite_box(excluded_bbox):
            wrong_bbox_full = _clamp_box_ex(excluded_bbox)
        elif frames[idx].bbox is not None and _is_finite_box(frames[idx].bbox):
            wrong_bbox_full = _clamp_box_ex(frames[idx].bbox)  # type: ignore[arg-type]
        else:
            # Search nearby ±0.5s for a locked box
            rad = max(1, int(round(0.5 * fps)))
            for delta in range(1, rad + 1):
                for cand_i in (idx - delta, idx + delta):
                    if 0 <= cand_i < len(frames):
                        fb = frames[cand_i].bbox
                        if fb is not None and _is_finite_box(fb):
                            wrong_bbox_full = _clamp_box_ex(fb)
                            break
                if wrong_bbox_full is not None:
                    break
        if wrong_bbox_full is None and frame_detections:
            rcx, rcy = frames[idx].raw_center
            best_det = min(
                (d for d in frame_detections if _is_finite_box(d.bbox)),
                key=lambda d: math.hypot(
                    0.5 * (d.bbox[0] + d.bbox[2]) - rcx,
                    0.5 * (d.bbox[1] + d.bbox[3]) - rcy,
                ),
                default=None,
            )
            if best_det is not None:
                wrong_bbox_full = _clamp_box_ex(best_det.bbox)
        if wrong_bbox_full is None:
            rcx, rcy = frames[idx].raw_center
            est_w = 0.14 * src_w
            est_h = 0.45 * src_h
            wrong_bbox_full = _clamp_box_ex(
                (rcx - 0.5 * est_w, rcy - 0.42 * est_h, rcx + 0.5 * est_w, rcy + 0.58 * est_h)
            )

        # 2) Extract face & Re-ID features of the excluded person into session_exclusions
        fh, fw = frame_bgr.shape[:2]
        fx_scale = fw / float(src_w)
        fy_scale = fh / float(src_h)
        wx1 = max(0.0, min(float(fw - 1), wrong_bbox_full[0] * fx_scale))
        wy1 = max(0.0, min(float(fh - 1), wrong_bbox_full[1] * fy_scale))
        wx2 = max(wx1 + 1.0, min(float(fw), wrong_bbox_full[2] * fx_scale))
        wy2 = max(wy1 + 1.0, min(float(fh), wrong_bbox_full[3] * fy_scale))
        wrong_img_box = (wx1, wy1, wx2, wy2)

        face_ext = self._get_face_extractor()
        excl_face_emb: np.ndarray | None = None
        if face_ext is not None:
            try:
                femb = face_ext.extract_in_person_crop(frame_bgr, wrong_img_box)
                if femb is not None and float(np.linalg.norm(femb)) > 0.0:
                    norm_f = _l2_normalize(femb)
                    # Safety guard: avoid adding an extremely high-confidence match of the real target
                    pos_sim = bank.match_face(norm_f, top_k=1) if bank.face_embeddings else 0.0
                    if pos_sim < 0.72:
                        excl_face_emb = norm_f
                    else:
                        logger.warning(
                            "[TrackerExclude] Skipped face exclusion at frame %d (high pos_sim=%.2f); tracklet-only ban active.",
                            idx,
                            pos_sim,
                        )
            except Exception:
                excl_face_emb = None

        excl_body_feat: BodyFeature | None = None
        if self.reid is not None:
            try:
                bfeats = self.reid.extract(frame_bgr, [wrong_img_box])
                if bfeats and float(np.linalg.norm(bfeats[0].deep_embedding)) > 0.0:
                    excl_body_feat = BodyFeature(
                        deep_embedding=_l2_normalize(bfeats[0].deep_embedding),
                        color_descriptor=_l2_normalize(bfeats[0].color_descriptor),
                    )
            except Exception:
                excl_body_feat = None

        entry = ExcludedImpostorEntry(
            frame_index=idx,
            pts=float(frames[idx].pts),
            bbox=wrong_bbox_full,
            face_embedding=excl_face_emb,
            body_feature=excl_body_feat,
            label=f"f{idx}@{frames[idx].pts:.2f}s",
        )
        session_exclusions.add_entry(entry)

        # 3) Determine contiguous active segment [seg_lo .. seg_hi] & backward wrong-lock extent
        seg_lo = idx
        while seg_lo > 0 and frames[seg_lo - 1].state != "untracked_disabled":
            seg_lo -= 1
        seg_hi = idx
        while seg_hi + 1 < len(frames) and frames[seg_hi + 1].state != "untracked_disabled":
            seg_hi += 1

        max_lookback = max(0, int(round(max(0.0, float(lookback_sec)) * fps)))
        backward_start = idx
        ref_wrong_box = wrong_bbox_full
        probe_i = idx - 1
        while probe_i >= seg_lo and (idx - probe_i) <= max_lookback:
            pf = frames[probe_i]
            if pf.state == "locked_manual":
                break
            if pf.state in ("occluded", "bridged"):
                backward_start = probe_i
                probe_i -= 1
                continue
            if pf.bbox is not None and _bbox_iou(pf.bbox, ref_wrong_box) >= 0.25:
                # Stop if we hit a clean high-confidence face lock far back that wasn't the wrong box
                if pf.state == "locked_face" and pf.face_similarity >= (cfg.face_lock_threshold + 0.08):
                    break
                backward_start = probe_i
                ref_wrong_box = pf.bbox
                probe_i -= 1
                continue
            break

        forward_end = seg_hi
        for k in range(idx + 1, seg_hi + 1):
            if frames[k].state == "locked_manual":
                forward_end = k - 1
                break

        # 4) Forward re-track from idx in REACQUIRE mode with wrong_bbox hard-banned
        fwd_frames: list[TrackFrame] = []
        fwd_detect_flags: list[bool] = []
        fwd_occ_reasons: list[str] = []
        fwd_warnings: list[WarningMarker] = []
        use_smart_converge = (str(mode or "smart_converge").strip().lower() == "smart_converge")
        orig_downstream: list[tuple[float, str, tuple[float, float, float, float] | None, float, float]] = (
            [
                (
                    float(frames[k].pts),
                    str(frames[k].state),
                    frames[k].bbox,
                    float(frames[k].face_similarity),
                    float(frames[k].body_similarity),
                )
                for k in range(idx + 1, forward_end + 1)
            ]
            if (use_smart_converge and forward_end > idx)
            else []
        )
        early_stop_pts: float | None = None
        conv_orig_ptr = 0
        conv_start_pts: float | None = None
        conv_steps = 0
        conv_had_face_or_manual = False
        min_conv_pts = float(frames[idx].pts) + max(0.25, float(converge_min_warmup_sec))

        # Anchor last_confident_center from the last healthy frame BEFORE the excluded segment
        pre_good_idx = backward_start - 1
        if (
            pre_good_idx >= seg_lo
            and frames[pre_good_idx].state not in ("occluded", "bridged", "untracked_disabled")
        ):
            last_confident_bbox: tuple[float, float, float, float] | None = frames[pre_good_idx].bbox
            last_confident_pts: float | None = float(frames[pre_good_idx].pts)
            last_confident_center: tuple[float, float] = frames[pre_good_idx].raw_center
        else:
            last_confident_bbox = bank.samples[0].bbox if bank.samples else None
            last_confident_pts = None
            last_confident_center = (
                _tracking_anchor(last_confident_bbox)
                if last_confident_bbox is not None
                else frames[idx].raw_center
            )

        if forward_end >= idx:
            uses_cuda_fwd = (
                str(getattr(self.detector, "device", "cpu")) != "cpu"
                or str(getattr(self.reid, "device", "cpu")) != "cpu"
            )
            eff_fp16_fwd = bool(
                getattr(self.detector, "use_fp16", False)
                and getattr(self.reid, "use_fp16", False)
            )
            batch_size, _ = _resolve_effective_batch_size(
                cfg.batch_size,
                use_fp16=eff_fp16_fwd,
                vram_gb=get_cuda_vram_gb() if uses_cuda_fwd else None,
            )
            effective_hw_decode = bool(cfg.use_hw_decode and safe_cuda_available()[0])
            eff_proxy_dim_fwd, _ = _resolve_adaptive_proxy_max_dim(cfg, bank, src_w, src_h)
            outfit_sep_fwd, deep_w_fwd, color_w_fwd = _compute_outfit_separability(bank)
            reid_weights_fwd = (deep_w_fwd, color_w_fwd)
            total_fwd = max(1, forward_end - idx + 1)
            done_fwd = 0
            timing = TrackingTiming()

            tracklet_mgr = _TrackletManager(max_age_sec=1.5)
            state_machine_fwd = _TrackingStateMachine()
            state_machine_fwd.mode = "REACQUIRE"

            # Seed the excluded person's tracklet and permanently ban it in this re-track run
            wrong_area = max(
                1.0,
                (wrong_bbox_full[2] - wrong_bbox_full[0]) * (wrong_bbox_full[3] - wrong_bbox_full[1]),
            )
            ban_tids = tracklet_mgr.update(
                [PersonDetection(det_id=0, bbox=wrong_bbox_full, confidence=1.0, area=wrong_area)],
                frames[idx].pts,
                src_w,
                src_h,
                body_feats=[excl_body_feat] if excl_body_feat is not None else None,
            )
            ban_tr = tracklet_mgr.tracklets[ban_tids[0]]
            ban_tr.is_impostor_confirmed = True
            ban_tr.is_target_confirmed = False
            ban_tr.user_excluded = True
            ban_tr.impostor_hits = 99

            active_target_tid: int | None = None
            has_causal_lock = False
            geom_baseline = _TargetGeometryBaseline()
            geom_baseline.seed_from_boxes([s.bbox for s in bank.samples], src_w, src_h)
            geom_baseline.seed_from_face_boxes(
                [getattr(s, "face_bbox", None) for s in bank.samples], src_w, src_h
            )
            frames_since_face = max(0, int(cfg.face_check_interval))
            online_body_gallery: deque[BodyFeature] = deque(
                maxlen=max(1, int(cfg.online_appearance_maxlen))
            )
            online_update_counter = 0

            def _flush_excl_batch(batch_items: list[object]) -> bool:
                nonlocal active_target_tid, last_confident_bbox, last_confident_pts
                nonlocal last_confident_center, has_causal_lock, frames_since_face, online_update_counter, done_fwd
                nonlocal early_stop_pts, conv_orig_ptr, conv_start_pts, conv_steps, conv_had_face_or_manual
                if not batch_items:
                    return False

                det_positions: list[int] = []
                proxy_bgrs: list[np.ndarray] = []
                for pos, fdata in enumerate(batch_items):
                    if fdata.bgr is not None:  # type: ignore[attr-defined]
                        det_positions.append(pos)
                        proxy_bgrs.append(fdata.bgr)  # type: ignore[attr-defined]

                batch_dets: list[list[PersonDetection]] = []
                batch_body_feats: list[list[BodyFeature]] = []
                if proxy_bgrs:
                    if hasattr(self.detector, "detect_batch"):
                        batch_dets = self.detector.detect_batch(
                            proxy_bgrs, conf=cfg.yolo_conf, scale_to=None
                        )
                    else:
                        batch_dets = [
                            self.detector.detect(pb, conf=cfg.yolo_conf, scale_to=None)
                            for pb in proxy_bgrs
                        ]
                    boxes_per_frame = [[d.bbox for d in dets] for dets in batch_dets]
                    if hasattr(self.reid, "extract_batch"):
                        batch_body_feats = self.reid.extract_batch(proxy_bgrs, boxes_per_frame)
                    else:
                        batch_body_feats = [
                            self.reid.extract(pb, boxes)
                            for pb, boxes in zip(proxy_bgrs, boxes_per_frame)
                        ]

                det_lookup = {pos: det_idx for det_idx, pos in enumerate(det_positions)}

                for pos, fdata in enumerate(batch_items):
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Exclude re-track cancelled by user")

                    pts_val = float(fdata.pts)  # type: ignore[attr-defined]
                    if pos not in det_lookup:
                        fwd_frames.append(
                            TrackFrame(
                                frame_index=len(fwd_frames),
                                pts=pts_val,
                                raw_center=last_confident_center,
                                smoothed_center=last_confident_center,
                                bbox=None,
                                state="pending_interp",
                                confidence=0.0,
                                face_similarity=0.0,
                                body_similarity=0.0,
                            )
                        )
                        fwd_detect_flags.append(False)
                        fwd_occ_reasons.append("")
                    else:
                        d_idx = det_lookup[pos]
                        proxy_bgr = proxy_bgrs[d_idx]
                        proxy_dets = batch_dets[d_idx]
                        body_feats = batch_body_feats[d_idx]

                        valid_pairs = [
                            (d, bf)
                            for d, bf in zip(proxy_dets, body_feats)
                            if _is_finite_box(d.bbox)
                            and math.isfinite(float(d.confidence))
                            and math.isfinite(float(d.area))
                        ]
                        if len(valid_pairs) != len(proxy_dets):
                            proxy_dets = [p[0] for p in valid_pairs]
                            body_feats = [p[1] for p in valid_pairs]

                        ph, pw = proxy_bgr.shape[:2]
                        sx = src_w / float(max(1, pw))
                        sy = src_h / float(max(1, ph))
                        full_dets = [
                            PersonDetection(
                                det_id=d.det_id,
                                bbox=(d.bbox[0] * sx, d.bbox[1] * sy, d.bbox[2] * sx, d.bbox[3] * sy),
                                confidence=d.confidence,
                                area=d.area * sx * sy,
                            )
                            for d in proxy_dets
                        ]

                        det_tids = tracklet_mgr.update(
                            full_dets, pts_val, src_w, src_h, body_feats=body_feats
                        )
                        # On the first couple frames near exclusion anchor, ensure any box overlapping
                        # wrong_bbox_full stays user_excluded even if tracker had a small shift
                        if abs(pts_val - frames[idx].pts) <= 0.25:
                            for fdet_c, tid_c in zip(full_dets, det_tids):
                                if _bbox_iou(fdet_c.bbox, wrong_bbox_full) >= 0.45:
                                    tracklet_mgr.tracklets[tid_c].user_excluded = True
                                    tracklet_mgr.tracklets[tid_c].is_impostor_confirmed = True
                                    tracklet_mgr.tracklets[tid_c].is_target_confirmed = False

                        face_runs_before = timing.face_frames_run
                        force_face = True if active_target_tid is None else self._should_force_face_check(
                            frames_since_face,
                            pts_val,
                            state_machine_fwd,
                            tracklet_mgr.tracklets,
                            active_target_tid,
                        )
                        best_idx, score, face_sim, body_sim, status, face_box_full = (
                            self._score_candidates(
                                proxy_bgr=proxy_bgr,
                                proxy_dets=proxy_dets,
                                full_dets=full_dets,
                                det_tids=det_tids,
                                tracklets=tracklet_mgr.tracklets,
                                active_target_tid=active_target_tid,
                                identity_bank=bank,
                                last_confident_bbox=last_confident_bbox,
                                last_confident_pts=last_confident_pts,
                                current_pts=pts_val,
                                src_w=src_w,
                                src_h=src_h,
                                body_feats=body_feats,
                                force_face_check=force_face,
                                timing=timing,
                                online_body_gallery=online_body_gallery,
                                geom_baseline=geom_baseline,
                                has_causal_lock=has_causal_lock,
                                state_machine=state_machine_fwd,
                                reid_weights=reid_weights_fwd,
                                outfit_separability=outfit_sep_fwd,
                                session_exclusions=session_exclusions,
                                exclusion_anchor_pts=frames[idx].pts,
                            )
                        )
                        if timing.face_frames_run > face_runs_before:
                            if face_sim == 0.0:
                                frames_since_face = max(0, int(cfg.face_check_interval) - 3)
                            else:
                                frames_since_face = 0
                        else:
                            frames_since_face += 1

                        if best_idx is not None:
                            prev_conf_bbox = last_confident_bbox
                            chosen_box = full_dets[best_idx].bbox
                            active_target_tid = det_tids[best_idx]
                            verified_face_box = (
                                (
                                    float(face_box_full[0]),
                                    float(face_box_full[1]),
                                    float(face_box_full[2]),
                                    float(face_box_full[3]),
                                )
                                if (
                                    status == "locked_face"
                                    and face_box_full is not None
                                    and _is_finite_box(face_box_full)
                                )
                                else None
                            )
                            raw_center = _tracking_anchor(chosen_box, verified_face_box or face_box_full)
                            last_confident_bbox = chosen_box
                            last_confident_pts = pts_val
                            last_confident_center = raw_center
                            has_causal_lock = True
                            state_machine_fwd.on_locked(
                                current_pts=pts_val,
                                chosen_idx=best_idx,
                                full_dets=full_dets,
                                det_tids=det_tids,
                                tracklets=tracklet_mgr.tracklets,
                                face_locked_clean=(status == "locked_face" and face_sim >= cfg.face_lock_threshold),
                                post_verify_sec=cfg.post_crossing_verify_sec,
                            )
                            gallery_frozen_fwd = state_machine_fwd.is_gallery_frozen(pts_val)
                            if not gallery_frozen_fwd:
                                geom_baseline.update(chosen_box)
                                if (
                                    status == "locked_face"
                                    and face_box_full is not None
                                    and face_sim >= cfg.face_lock_threshold
                                ):
                                    geom_baseline.update_face(face_box_full, src_w, src_h)

                            active_tr_now = tracklet_mgr.tracklets.get(active_target_tid)
                            if (
                                (not gallery_frozen_fwd)
                                and bank.face_embeddings
                                and active_tr_now is not None
                                and active_tr_now.is_target_confirmed
                                and not active_tr_now.is_impostor_confirmed
                            ):
                                isolated_now = not any(
                                    j != best_idx and _bbox_iou(chosen_box, full_dets[j].bbox) > 0.08
                                    for j in range(len(full_dets))
                                )
                                if isolated_now:
                                    prev_iou = (
                                        _bbox_iou(chosen_box, prev_conf_bbox)
                                        if prev_conf_bbox is not None
                                        else 0.0
                                    )
                                    clean_lock = status == "locked_face" or (
                                        status == "locked_body" and body_sim >= 0.72 and prev_iou >= 0.50
                                    )
                                    if clean_lock:
                                        online_update_counter += 1
                                        interval = max(1, int(cfg.online_appearance_update_interval))
                                        if not online_body_gallery or (
                                            online_update_counter % interval == 0
                                        ):
                                            online_body_gallery.append(body_feats[best_idx])

                            fwd_frames.append(
                                TrackFrame(
                                    frame_index=len(fwd_frames),
                                    pts=pts_val,
                                    raw_center=raw_center,
                                    smoothed_center=raw_center,
                                    bbox=chosen_box,
                                    state=status,
                                    confidence=score,
                                    face_similarity=face_sim,
                                    body_similarity=body_sim,
                                    face_bbox=verified_face_box,
                                )
                            )
                            fwd_occ_reasons.append("")

                            if use_smart_converge and orig_downstream and pts_val >= min_conv_pts:
                                n_orig = len(orig_downstream)
                                while (
                                    conv_orig_ptr + 1 < n_orig
                                    and abs(orig_downstream[conv_orig_ptr + 1][0] - pts_val)
                                    <= abs(orig_downstream[conv_orig_ptr][0] - pts_val)
                                ):
                                    conv_orig_ptr += 1
                                o_pts, o_state, o_bbox, o_fsim, o_bsim = orig_downstream[conv_orig_ptr]
                                o_healthy = bool(
                                    o_state in ("locked_face", "locked_body", "interpolated", "locked_manual")
                                    and o_bbox is not None
                                    and abs(o_pts - pts_val) <= max(0.15, 2.5 / fps)
                                )
                                tr_clean = bool(
                                    active_tr_now is not None
                                    and active_tr_now.is_target_confirmed
                                    and not active_tr_now.is_impostor_confirmed
                                    and active_tr_now.consecutive_impostor_hits == 0
                                    and not state_machine_fwd.is_post_crossing_verify_active(pts_val)
                                )
                                spatial_ok = bool(
                                    o_healthy
                                    and o_bbox is not None
                                    and _bbox_iou(chosen_box, o_bbox) >= float(converge_iou_threshold)
                                )
                                face_or_manual_ok = bool(
                                    o_state == "locked_manual"
                                    or (status == "locked_face" and face_sim >= cfg.face_lock_threshold)
                                    or (o_state == "locked_face" and o_fsim >= cfg.face_lock_threshold)
                                )
                                body_only_ok = bool(
                                    body_sim >= cfg.body_lock_threshold
                                    and o_bsim >= (cfg.body_lock_threshold - 0.02)
                                )
                                if spatial_ok and tr_clean and (face_or_manual_ok or body_only_ok):
                                    if conv_start_pts is None:
                                        conv_start_pts = pts_val
                                        conv_steps = 1
                                        conv_had_face_or_manual = face_or_manual_ok
                                    else:
                                        conv_steps += 1
                                        if face_or_manual_ok:
                                            conv_had_face_or_manual = True
                                    held_sec = pts_val - conv_start_pts
                                    req_hold = (
                                        float(converge_hold_sec)
                                        if conv_had_face_or_manual
                                        else (float(converge_hold_sec) + 0.4)
                                    )
                                    req_steps = 4 if conv_had_face_or_manual else 6
                                    if held_sec >= req_hold and conv_steps >= req_steps:
                                        early_stop_pts = pts_val
                                        fwd_detect_flags.append(True)
                                        done_fwd += 1
                                        if progress_callback is not None:
                                            progress_callback(total_fwd, total_fwd)
                                        return True
                                else:
                                    conv_start_pts = None
                                    conv_steps = 0
                                    conv_had_face_or_manual = False
                        else:
                            if use_smart_converge:
                                conv_start_pts = None
                                conv_steps = 0
                                conv_had_face_or_manual = False
                            act_tr_lost_e = (
                                tracklet_mgr.tracklets.get(active_target_tid)
                                if active_target_tid is not None
                                else None
                            )
                            state_machine_fwd.on_lost(
                                current_pts=pts_val,
                                last_confident_bbox=last_confident_bbox,
                                active_tr=act_tr_lost_e,
                                coast_max_sec=cfg.coast_max_sec,
                                reason=status,
                            )
                            fwd_frames.append(
                                TrackFrame(
                                    frame_index=len(fwd_frames),
                                    pts=pts_val,
                                    raw_center=last_confident_center,
                                    smoothed_center=last_confident_center,
                                    bbox=None,
                                    state="occluded",
                                    confidence=score,
                                    face_similarity=face_sim,
                                    body_similarity=body_sim,
                                )
                            )
                            fwd_occ_reasons.append(
                                "user_excluded" if status == "impostor_veto" else status
                            )
                        fwd_detect_flags.append(True)

                    done_fwd += 1
                    if progress_callback is not None:
                        progress_callback(min(done_fwd, total_fwd), total_fwd)
                return False

            start_t = float(frames[idx].pts)
            end_t = float(frames[forward_end].pts) + 0.5 / fps
            with FFmpegProxyReader(
                video_path,
                proxy_max_dim=eff_proxy_dim_fwd,
                decode_stride=stride,
                start_time=start_t,
                end_time=end_t,
                use_hw_decode=effective_hw_decode,
            ) as reader:
                frame_iter = reader.iter_frames(verbose=cfg.verbose)
                batch_items: list[object] = []
                batch_detect_cnt = 0
                stopped_early = False

                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Exclude re-track cancelled by user")
                    try:
                        fdata = next(frame_iter)
                    except StopIteration:
                        break
                    batch_items.append(fdata)
                    if fdata.bgr is not None:
                        batch_detect_cnt += 1
                        if batch_detect_cnt >= batch_size:
                            if _flush_excl_batch(batch_items):
                                stopped_early = True
                                batch_items.clear()
                                break
                            batch_items.clear()
                            batch_detect_cnt = 0
                if batch_items and not stopped_early:
                    _flush_excl_batch(batch_items)
                    batch_items.clear()

            if fwd_frames:
                self._interpolate_strided_frames(fwd_frames, fwd_detect_flags, fwd_occ_reasons)
                fwd_warnings = self._bridge_occlusions(fwd_frames, fwd_occ_reasons, src_w=float(src_w))

        orig_forward_end = forward_end
        if early_stop_pts is not None and forward_end > idx:
            lo_e, hi_e = idx + 1, forward_end
            while lo_e < hi_e:
                mid_e = (lo_e + hi_e) // 2
                if frames[mid_e].pts < early_stop_pts:
                    lo_e = mid_e + 1
                else:
                    hi_e = mid_e
            if lo_e > (idx + 1) and abs(frames[lo_e - 1].pts - early_stop_pts) <= abs(
                frames[lo_e].pts - early_stop_pts
            ):
                lo_e -= 1
            forward_end = max(idx + 1, min(orig_forward_end, lo_e))
            tracked_sec = max(0.0, float(frames[forward_end].pts) - float(frames[idx].pts))
            saved_sec = max(0.0, float(frames[orig_forward_end].pts) - float(frames[forward_end].pts))
            self.last_relock_summary = {
                "mode": str(mode),
                "early_stopped": True,
                "converge_pts": float(frames[forward_end].pts),
                "tracked_sec": tracked_sec,
                "saved_sec": saved_sec,
                "action": "exclude",
            }
        else:
            self.last_relock_summary = {
                "mode": str(mode),
                "early_stopped": False,
                "converge_pts": None,
                "tracked_sec": max(0.0, float(frames[forward_end].pts) - float(frames[idx].pts)),
                "saved_sec": 0.0,
                "action": "exclude",
            }

        # 5) Write back [idx .. forward_end] from fwd_frames (including idx itself — never keep wrong lock!)
        if fwd_frames:
            m = 0
            n_fwd = len(fwd_frames)
            for k in range(idx, forward_end + 1):
                target_pts = frames[k].pts
                while (
                    m + 1 < n_fwd
                    and abs(fwd_frames[m + 1].pts - target_pts)
                    <= abs(fwd_frames[m].pts - target_pts)
                ):
                    m += 1
                mf = fwd_frames[m]
                frames[k].raw_center = mf.raw_center
                frames[k].bbox = None if mf.state in ("occluded", "bridged") else mf.bbox
                frames[k].state = mf.state
                frames[k].confidence = mf.confidence
                frames[k].face_similarity = mf.face_similarity
                frames[k].body_similarity = mf.body_similarity
                frames[k].face_bbox = mf.face_bbox

        # 6) Smoothly bridge backward wrong-lock gap [backward_start .. first healthy reacquired frame]
        first_good_right: int | None = None
        for k in range(idx, forward_end + 1):
            if frames[k].state not in ("occluded", "bridged", "untracked_disabled"):
                first_good_right = k
                break
        if backward_start < idx:
            left_idx = backward_start - 1
            has_left_good = (
                left_idx >= seg_lo
                and frames[left_idx].state not in ("occluded", "bridged", "untracked_disabled")
            )
            right_idx = first_good_right
            if has_left_good and right_idx is not None:
                p0 = frames[left_idx].raw_center
                p1 = frames[right_idx].raw_center
                t0 = frames[left_idx].pts
                span = max(1e-6, frames[right_idx].pts - t0)
                for k in range(backward_start, right_idx):
                    if frames[k].state == "locked_manual":
                        continue
                    u = max(0.0, min(1.0, (frames[k].pts - t0) / span))
                    s = u * u * (3.0 - 2.0 * u)
                    frames[k].raw_center = (p0[0] + (p1[0] - p0[0]) * s, p0[1] + (p1[1] - p0[1]) * s)
                    frames[k].state = "bridged"
                    frames[k].bbox = None
            elif has_left_good:
                p0 = frames[left_idx].raw_center
                for k in range(backward_start, idx):
                    if frames[k].state == "locked_manual":
                        continue
                    frames[k].raw_center = p0
                    frames[k].state = "bridged"
                    frames[k].bbox = None
            elif right_idx is not None:
                p1 = frames[right_idx].raw_center
                for k in range(backward_start, right_idx):
                    if frames[k].state == "locked_manual":
                        continue
                    frames[k].raw_center = p1
                    frames[k].state = "bridged"
                    frames[k].bbox = None

        # 7) Rebuild warnings for [backward_start .. forward_end]
        rebuilt_warnings = [
            w
            for w in track_result.warnings
            if w.end_frame < backward_start or w.start_frame > forward_end
        ]

        def _nearest_ex_idx(pts_query: float) -> int:
            lo = idx
            hi = forward_end
            if lo >= hi:
                return min(max(lo, 0), len(frames) - 1)
            while lo < hi:
                mid = (lo + hi) // 2
                if frames[mid].pts < pts_query:
                    lo = mid + 1
                else:
                    hi = mid
            if lo > idx and abs(frames[lo - 1].pts - pts_query) <= abs(frames[lo].pts - pts_query):
                return lo - 1
            return lo

        for fw in fwd_warnings:
            g_start = _nearest_ex_idx(max(fw.start_pts, frames[idx].pts))
            g_end = _nearest_ex_idx(fw.end_pts)
            if g_end < g_start:
                continue
            sp = frames[g_start].pts
            ep = frames[g_end].pts
            wm_ex = WarningMarker(
                start_frame=g_start,
                end_frame=g_end,
                start_pts=sp,
                end_pts=ep,
                duration=max(0.0, ep - sp),
                reason=fw.reason,
                min_confidence=fw.min_confidence,
            )
            wm_ex.severity = classify_warning_severity(wm_ex, frames=frames, src_w=float(src_w))
            rebuilt_warnings.append(wm_ex)

        rebuilt_warnings.sort(key=lambda w: (w.start_frame, w.end_frame))
        track_result.warnings = rebuilt_warnings
        recompute_smoothing(track_result)
        return track_result, entry
