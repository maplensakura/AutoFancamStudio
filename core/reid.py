"""Appearance Re-ID module: OSNet architecture + MobileNetV3/OSNet deep features + 3-stripe clothing color descriptor."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .paths import is_frozen, resolve_reid_mobilenet_weights, safe_cuda_available, safe_fp16_available

logger = logging.getLogger("autofancam.reid")


def _l2_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return np.zeros_like(arr, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if (not math.isfinite(norm)) or norm < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32)


class _ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int, s: int = 1, p: int = 0) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, stride=s, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class _LightConv3x3(nn.Module):
    def __init__(self, in_c: int, out_c: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, groups=out_c, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        return self.relu(self.bn(x))


class _ChannelGate(nn.Module):
    def __init__(self, in_c: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(4, in_c // reduction)
        self.fc1 = nn.Conv2d(in_c, mid, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, in_c, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = self.relu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class _OSBlock(nn.Module):
    """Multi-scale omni-scale residual block."""

    def __init__(self, in_c: int, out_c: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, out_c // reduction)
        self.conv1 = _ConvBlock(in_c, mid, 1)
        self.conv2a = _LightConv3x3(mid, mid)
        self.conv2b = nn.Sequential(_LightConv3x3(mid, mid), _LightConv3x3(mid, mid))
        self.conv2c = nn.Sequential(
            _LightConv3x3(mid, mid), _LightConv3x3(mid, mid), _LightConv3x3(mid, mid)
        )
        self.conv2d = nn.Sequential(
            _LightConv3x3(mid, mid),
            _LightConv3x3(mid, mid),
            _LightConv3x3(mid, mid),
            _LightConv3x3(mid, mid),
        )
        self.gate = _ChannelGate(mid)
        self.conv3 = nn.Sequential(
            nn.Conv2d(mid, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c),
        )
        self.downsample = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, bias=False), nn.BatchNorm2d(out_c))
            if in_c != out_c
            else nn.Identity()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.downsample(x)
        x1 = self.conv1(x)
        y = (
            self.gate(self.conv2a(x1))
            + self.gate(self.conv2b(x1))
            + self.gate(self.conv2c(x1))
            + self.gate(self.conv2d(x1))
        )
        y = self.conv3(y)
        return self.relu(y + res)


class OSNet(nn.Module):
    """Self-contained OSNet backbone producing L2-normalized 512-D person embeddings."""

    def __init__(self, channels: tuple[int, int, int, int] = (64, 256, 384, 512), feat_dim: int = 512) -> None:
        super().__init__()
        self.conv1 = _ConvBlock(3, channels[0], 7, s=2, p=3)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = nn.Sequential(
            _OSBlock(channels[0], channels[1]),
            _OSBlock(channels[1], channels[1]),
            _ConvBlock(channels[1], channels[1], 1),
            nn.AvgPool2d(2, stride=2),
        )
        self.conv3 = nn.Sequential(
            _OSBlock(channels[1], channels[2]),
            _OSBlock(channels[2], channels[2]),
            _ConvBlock(channels[2], channels[2], 1),
            nn.AvgPool2d(2, stride=2),
        )
        self.conv4 = nn.Sequential(
            _OSBlock(channels[2], channels[3]),
            _OSBlock(channels[3], channels[3]),
        )
        self.conv5 = _ConvBlock(channels[3], channels[3], 1)
        self.fc = nn.Sequential(
            nn.Linear(channels[3], feat_dim),
            nn.BatchNorm1d(feat_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.conv1(x))
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        v = F.adaptive_avg_pool2d(x, 1).flatten(1)
        feat = self.fc(v)
        return F.normalize(feat, p=2, dim=1)


def osnet_x0_25() -> OSNet:
    return OSNet(channels=(16, 64, 96, 128), feat_dim=512)


def osnet_x1_0() -> OSNet:
    return OSNet(channels=(64, 256, 384, 512), feat_dim=512)


@dataclass
class BodyFeature:
    """Combined deep appearance embedding and 3-stripe spatial clothing color descriptor."""

    deep_embedding: np.ndarray  # L2-normalized float32
    color_descriptor: np.ndarray  # L2-normalized float32


_CLOTHING_STRIPES: tuple[tuple[int, int], ...] = (
    (0, int(128 * 0.20)),
    (int(128 * 0.20), int(128 * 0.48)),
    (int(128 * 0.48), int(128 * 0.72)),
    (int(128 * 0.72), int(128 * 0.95)),
)


def extract_clothing_color_descriptor(crop_bgr: np.ndarray) -> np.ndarray:
    """Compute L2-normalized 4-stripe (hair/torso/waist/legs) HSV + Lab descriptor."""
    if crop_bgr.size == 0 or crop_bgr.shape[0] < 8 or crop_bgr.shape[1] < 8:
        return np.zeros(176, dtype=np.float32)

    resized = cv2.resize(crop_bgr, (64, 128), interpolation=cv2.INTER_AREA)
    # Center 70% width reduces background bleed on person edges
    center = resized[:, 9:54]

    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(center, cv2.COLOR_BGR2LAB)

    out = np.empty(176, dtype=np.float32)
    for k, (y0, y1) in enumerate(_CLOTHING_STRIPES):
        hsv_s = hsv[y0:y1, :]
        lab_s = lab[y0:y1, :]
        off = k * 44
        out[off : off + 16] = cv2.calcHist([hsv_s], [0], None, [16], [0, 180]).ravel()
        out[off + 16 : off + 24] = cv2.calcHist([hsv_s], [1], None, [8], [0, 256]).ravel()
        out[off + 24 : off + 34] = cv2.calcHist([lab_s], [1], None, [10], [0, 256]).ravel()
        out[off + 34 : off + 44] = cv2.calcHist([lab_s], [2], None, [10], [0, 256]).ravel()
        seg = out[off : off + 44]
        n = float(np.linalg.norm(seg))
        if n > 1e-8:
            seg *= 1.0 / n

    return _l2_normalize(out)


class AppearanceReIDExtractor:
    """Batched person appearance Re-ID extractor with FP16 support and CUDA->CPU OOM fallback."""

    def __init__(
        self,
        device: str = "auto",
        weights_path: str | Path | None = None,
        osnet_variant: str = "x1_0",
        input_size: tuple[int, int] = (256, 128),  # (H, W)
        use_fp16: bool = True,
        max_crops_per_forward: int = 64,
    ) -> None:
        self.input_size = input_size
        self.max_crops_per_forward = max(1, int(max_crops_per_forward))
        cuda_ok, _ = safe_cuda_available()
        if device == "auto":
            self.device = torch.device("cuda" if cuda_ok else "cpu")
        else:
            self.device = torch.device(device)

        if bool(use_fp16 and self.device.type == "cuda" and cuda_ok):
            fp16_ok, fp16_reason = safe_fp16_available()
            self.use_fp16 = bool(fp16_ok)
            if not fp16_ok:
                msg = f"[ReID] Auto-disabled FP16 ({fp16_reason}); using FP32."
                logger.info(msg)
                if not is_frozen():
                    print(msg, flush=True)
        else:
            self.use_fp16 = False
        self._dtype = torch.float16 if self.use_fp16 else torch.float32

        self._use_osnet = weights_path is not None and Path(weights_path).is_file()
        self.model = self._build_model(weights_path, osnet_variant).to(self.device).eval()
        if self.use_fp16:
            self.model = self.model.half()

        self._mean = torch.tensor(
            [0.485, 0.456, 0.406], dtype=self._dtype, device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.229, 0.224, 0.225], dtype=self._dtype, device=self.device
        ).view(1, 3, 1, 1)

    @property
    def device_summary(self) -> str:
        """Human-readable active device and precision label."""
        try:
            actual_dev = str(next(self.model.parameters()).device)
        except StopIteration:
            actual_dev = str(self.device)
        prec = "FP16" if self.use_fp16 else "FP32"
        return f"{actual_dev} ({prec})"

    def _fallback_to_fp32(self, reason: str) -> None:
        self.use_fp16 = False
        self._dtype = torch.float32
        self.model = self.model.float().to(self.device)
        self._mean = self._mean.float().to(self.device)
        self._std = self._std.float().to(self.device)
        msg = f"[ReID] {reason}; switching to FP32 permanently."
        logger.warning(msg)
        if not is_frozen():
            print(msg, flush=True)

    def _fallback_to_cpu(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.device = torch.device("cpu")
        self.use_fp16 = False
        self._dtype = torch.float32
        self.model = self.model.float().to(self.device)
        self._mean = self._mean.float().to(self.device)
        self._std = self._std.float().to(self.device)

    def _build_model(self, weights_path: str | Path | None, osnet_variant: str) -> nn.Module:
        if weights_path is not None and Path(weights_path).is_file():
            net = osnet_x0_25() if osnet_variant == "x0_25" else osnet_x1_0()
            state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            net.load_state_dict(state, strict=False)
            return net

        # Use pretrained MobileNetV3-Large backbone for discriminative out-of-the-box Re-ID
        from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

        bundled_weights = resolve_reid_mobilenet_weights()
        if bundled_weights is not None:
            backbone = mobilenet_v3_large(weights=None)
            state = torch.load(str(bundled_weights), map_location="cpu", weights_only=True)
            backbone.load_state_dict(state, strict=True)
        else:
            try:
                backbone = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
            except Exception:
                backbone = mobilenet_v3_large(weights=None)

        class _MobileNetReID(nn.Module):
            def __init__(self, base: nn.Module) -> None:
                super().__init__()
                self.features = base.features
                self.avgpool = base.avgpool

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = self.features(x)
                x = self.avgpool(x).flatten(1)
                return F.normalize(x, p=2, dim=1)

        return _MobileNetReID(backbone)

    def _resize_crop_rgb_uint8(self, crop_bgr: np.ndarray) -> np.ndarray:
        h, w = self.input_size
        resized = cv2.resize(crop_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    def _forward_uint8_batch_async(self, crops_rgb_u8: list[np.ndarray]) -> torch.Tensor:
        """Launch batched GPU Re-ID forward without synchronizing CPU, chunked to cap VRAM."""
        arr = np.ascontiguousarray(np.stack(crops_rgb_u8, axis=0))
        cpu_t = torch.from_numpy(arr)
        chunk = self.max_crops_per_forward

        def _run() -> torch.Tensor:
            n_crops = int(cpu_t.shape[0])
            with torch.inference_mode():
                if n_crops <= chunk:
                    dev_t = cpu_t.to(self.device, non_blocking=(self.device.type == "cuda"))
                    x = dev_t.permute(0, 3, 1, 2).to(dtype=self._dtype).mul_(1.0 / 255.0)
                    x = (x - self._mean) / self._std
                    return self.model(x).float()

                outs: list[torch.Tensor] = []
                for start in range(0, n_crops, chunk):
                    sub = cpu_t[start : start + chunk].to(
                        self.device, non_blocking=(self.device.type == "cuda")
                    )
                    x = sub.permute(0, 3, 1, 2).to(dtype=self._dtype).mul_(1.0 / 255.0)
                    x = (x - self._mean) / self._std
                    outs.append(self.model(x).float())
                return torch.cat(outs, dim=0)

        try:
            return _run()
        except torch.cuda.OutOfMemoryError:
            self._fallback_to_cpu()
            return _run()
        except RuntimeError as exc:
            if "CUDA" in str(exc).upper() and self.device.type == "cuda":
                self._fallback_to_cpu()
                return _run()
            raise

    def _forward_uint8_batch(self, crops_rgb_u8: list[np.ndarray]) -> np.ndarray:
        feats_t = self._forward_uint8_batch_async(crops_rgb_u8)
        return feats_t.detach().cpu().numpy().astype(np.float32)

    def extract_batch(
        self,
        frames_bgr: Sequence[np.ndarray],
        bboxes_per_frame: Sequence[Sequence[Sequence[float]]],
    ) -> list[list[BodyFeature]]:
        """Extract deep Re-ID + 4-stripe clothing color features, overlapping GPU forward with CPU color."""
        if not frames_bgr:
            return []

        deep_dim = 512 if self._use_osnet else 960
        crops_all: list[tuple[int, np.ndarray]] = []
        all_crops_u8: list[np.ndarray] = []
        valid_coords: list[tuple[int, int]] = []
        per_frame_deep: list[list[np.ndarray]] = []

        for f_idx, (frame_bgr, bboxes) in enumerate(zip(frames_bgr, bboxes_per_frame)):
            h_img, w_img = frame_bgr.shape[:2]
            frame_deep = [np.zeros(deep_dim, dtype=np.float32) for _ in bboxes]
            for d_idx, box in enumerate(bboxes):
                if len(box) < 4 or not all(math.isfinite(float(v)) for v in box[:4]):
                    crops_all.append((f_idx, frame_bgr[0:0, 0:0]))
                    continue
                x1 = max(0, min(w_img - 1, int(round(box[0]))))
                y1 = max(0, min(h_img - 1, int(round(box[1]))))
                x2 = max(x1 + 1, min(w_img, int(round(box[2]))))
                y2 = max(y1 + 1, min(h_img, int(round(box[3]))))
                crop = frame_bgr[y1:y2, x1:x2]
                crops_all.append((f_idx, crop))
                if crop.size > 0 and crop.shape[0] >= 4 and crop.shape[1] >= 4:
                    all_crops_u8.append(self._resize_crop_rgb_uint8(crop))
                    valid_coords.append((f_idx, d_idx))
            per_frame_deep.append(frame_deep)

        # Launch async GPU forward FIRST so CPU clothing color runs concurrently with CUDA Re-ID
        feats_gpu: torch.Tensor | None = None
        if all_crops_u8:
            feats_gpu = self._forward_uint8_batch_async(all_crops_u8)

        per_frame_colors: list[list[np.ndarray]] = [[] for _ in range(len(frames_bgr))]
        for f_idx, crop in crops_all:
            per_frame_colors[f_idx].append(extract_clothing_color_descriptor(crop))

        if feats_gpu is not None:
            out = feats_gpu.detach().cpu().numpy().astype(np.float32)
            if self.use_fp16 and not np.all(np.isfinite(out)):
                self._fallback_to_fp32(
                    f"Non-finite (NaN/Inf) Re-ID embeddings detected under FP16 on {self.device}"
                )
                out = self._forward_uint8_batch(all_crops_u8)
            for pos, (f_idx, d_idx) in enumerate(valid_coords):
                per_frame_deep[f_idx][d_idx] = _l2_normalize(out[pos])

        return [
            [
                BodyFeature(deep_embedding=per_frame_deep[f_idx][i], color_descriptor=per_frame_colors[f_idx][i])
                for i in range(len(per_frame_colors[f_idx]))
            ]
            for f_idx in range(len(frames_bgr))
        ]

    def extract(
        self, frame_bgr: np.ndarray, bboxes: Sequence[Sequence[float]]
    ) -> list[BodyFeature]:
        """Extract deep Re-ID + 4-stripe clothing color features for each [x1, y1, x2, y2] box."""
        if not bboxes:
            return []
        return self.extract_batch([frame_bgr], [bboxes])[0]

    @staticmethod
    def compute_similarity(
        feat_a: BodyFeature,
        feat_b: BodyFeature,
        deep_weight: float = 0.65,
        color_weight: float = 0.35,
    ) -> float:
        """Compute weighted cosine similarity in [0, 1] between two body features."""
        deep_sim = float(np.dot(feat_a.deep_embedding, feat_b.deep_embedding))
        color_sim = float(np.dot(feat_a.color_descriptor, feat_b.color_descriptor))
        if not math.isfinite(deep_sim):
            deep_sim = 0.0
        if not math.isfinite(color_sim):
            color_sim = 0.0
        # Clamp negatives to 0 for intuitive similarity score
        deep_sim = max(0.0, min(1.0, deep_sim))
        color_sim = max(0.0, min(1.0, color_sim))
        return float(deep_weight * deep_sim + color_weight * color_sim)
