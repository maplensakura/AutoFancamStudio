"""PNG alpha logo and custom text watermark compositor with JSON preset support."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


_VALID_POSITIONS = {"top-left", "top-right", "bottom-left", "bottom-right", "custom"}
_VALID_MODES = {"none", "image", "text", "both"}


@dataclass
class WatermarkConfig:
    """Watermark styling, layout, and JSON preset configuration."""

    enabled: bool = False
    mode: str = "none"  # "none", "image", "text", "both"
    image_path: str | None = None
    image_scale: float = 0.15  # Fraction of output frame width
    text: str = ""
    font_path: str | None = None
    font_size_ratio: float = 0.035  # Fraction of output frame height
    text_color: tuple[int, int, int] = (255, 255, 255)  # RGB
    shadow_enabled: bool = True
    shadow_opacity: float = 0.65
    opacity: float = 0.85  # Master opacity [0.0, 1.0]
    position: str = "bottom-right"
    margin_ratio: float = 0.03
    custom_x: float = 0.5  # Normalized center X in [0.0, 1.0] when position == "custom"
    custom_y: float = 0.9  # Normalized center Y in [0.0, 1.0] when position == "custom"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["text_color"] = list(self.text_color)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WatermarkConfig:
        color = data.get("text_color", [255, 255, 255])
        return cls(
            enabled=bool(data.get("enabled", False)),
            mode=str(data.get("mode", "none")),
            image_path=data.get("image_path"),
            image_scale=float(data.get("image_scale", 0.15)),
            text=str(data.get("text", "")),
            font_path=data.get("font_path"),
            font_size_ratio=float(data.get("font_size_ratio", 0.035)),
            text_color=(int(color[0]), int(color[1]), int(color[2])),
            shadow_enabled=bool(data.get("shadow_enabled", True)),
            shadow_opacity=float(data.get("shadow_opacity", 0.65)),
            opacity=float(data.get("opacity", 0.85)),
            position=str(data.get("position", "bottom-right")),
            margin_ratio=float(data.get("margin_ratio", 0.03)),
            custom_x=float(data.get("custom_x", 0.5)),
            custom_y=float(data.get("custom_y", 0.9)),
        )

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> WatermarkConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


def _find_font(font_path: str | None, size_px: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates: list[str] = []
    if font_path:
        candidates.append(font_path)
    win_dir = os.environ.get("WINDIR", r"C:\Windows")
    candidates.extend(
        [
            str(Path(win_dir) / "Fonts" / "segoeuib.ttf"),
            str(Path(win_dir) / "Fonts" / "segoeui.ttf"),
            str(Path(win_dir) / "Fonts" / "arialbd.ttf"),
            str(Path(win_dir) / "Fonts" / "arial.ttf"),
        ]
    )
    for cand in candidates:
        if cand and Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size=max(10, size_px))
            except Exception:
                continue
    return ImageFont.load_default()


class WatermarkRenderer:
    """Caches rendered RGBA watermark overlays and alpha-blends quickly onto BGR frames."""

    def __init__(self) -> None:
        self._cache_key: tuple[Any, ...] | None = None
        self._cached_overlay_bgra: np.ndarray | None = None
        self._cached_pos: tuple[int, int] = (0, 0)

    def _build_overlay(
        self, frame_w: int, frame_h: int, cfg: WatermarkConfig
    ) -> tuple[np.ndarray | None, tuple[int, int]]:
        if not cfg.enabled or cfg.mode == "none" or cfg.opacity <= 0.0:
            return None, (0, 0)

        mode = cfg.mode if cfg.mode in _VALID_MODES else "none"
        want_image = mode in ("image", "both") and bool(cfg.image_path)
        want_text = mode in ("text", "both") and bool(cfg.text.strip())

        img_rgba: Image.Image | None = None
        if want_image and cfg.image_path and Path(cfg.image_path).is_file():
            src_img = Image.open(cfg.image_path).convert("RGBA")
            target_w = max(8, int(round(frame_w * max(0.02, cfg.image_scale))))
            aspect = src_img.height / float(max(1, src_img.width))
            target_h = max(8, int(round(target_w * aspect)))
            img_rgba = src_img.resize((target_w, target_h), Image.Resampling.LANCZOS)

        txt_rgba: Image.Image | None = None
        if want_text:
            font_px = max(12, int(round(frame_h * max(0.01, cfg.font_size_ratio))))
            font = _find_font(cfg.font_path, font_px)
            dummy = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
            draw = ImageDraw.Draw(dummy)
            bbox = draw.textbbox((0, 0), cfg.text, font=font)
            tw = max(1, bbox[2] - bbox[0])
            th = max(1, bbox[3] - bbox[1])
            pad = max(4, int(round(font_px * 0.2)))
            txt_rgba = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
            tdraw = ImageDraw.Draw(txt_rgba)
            ox = pad - bbox[0]
            oy = pad - bbox[1]
            if cfg.shadow_enabled and cfg.shadow_opacity > 0.0:
                soff = max(1, int(round(font_px * 0.07)))
                sa = int(round(255.0 * max(0.0, min(1.0, cfg.shadow_opacity))))
                tdraw.text((ox + soff, oy + soff), cfg.text, font=font, fill=(0, 0, 0, sa))
            r, g, b = [max(0, min(255, int(c))) for c in cfg.text_color]
            tdraw.text((ox, oy), cfg.text, font=font, fill=(r, g, b, 255))

        if img_rgba is None and txt_rgba is None:
            return None, (0, 0)

        if img_rgba is not None and txt_rgba is not None:
            gap = max(6, int(round(frame_h * 0.01)))
            cw = max(img_rgba.width, txt_rgba.width)
            ch = img_rgba.height + gap + txt_rgba.height
            combined = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            combined.alpha_composite(img_rgba, ((cw - img_rgba.width) // 2, 0))
            combined.alpha_composite(
                txt_rgba, ((cw - txt_rgba.width) // 2, img_rgba.height + gap)
            )
        elif img_rgba is not None:
            combined = img_rgba
        else:
            assert txt_rgba is not None
            combined = txt_rgba

        # Apply master opacity to alpha channel
        rgba_np = np.asarray(combined, dtype=np.uint8).copy()
        master_opacity = max(0.0, min(1.0, float(cfg.opacity)))
        rgba_np[:, :, 3] = np.clip(
            np.rint(rgba_np[:, :, 3].astype(np.float32) * master_opacity), 0.0, 255.0
        ).astype(np.uint8)

        # Convert RGBA -> BGRA for direct blending into OpenCV BGR frames
        bgra = rgba_np[:, :, [2, 1, 0, 3]]
        oh, ow = bgra.shape[:2]

        margin_x = int(round(frame_w * max(0.0, cfg.margin_ratio)))
        margin_y = int(round(frame_h * max(0.0, cfg.margin_ratio)))
        pos = cfg.position if cfg.position in _VALID_POSITIONS else "bottom-right"

        if pos == "top-left":
            px, py = margin_x, margin_y
        elif pos == "top-right":
            px, py = frame_w - ow - margin_x, margin_y
        elif pos == "bottom-left":
            px, py = margin_x, frame_h - oh - margin_y
        elif pos == "bottom-right":
            px, py = frame_w - ow - margin_x, frame_h - oh - margin_y
        else:
            px = int(round(cfg.custom_x * frame_w - ow * 0.5))
            py = int(round(cfg.custom_y * frame_h - oh * 0.5))

        return np.ascontiguousarray(bgra), (px, py)

    def get_overlay_roi(
        self, frame_w: int, frame_h: int, cfg: WatermarkConfig
    ) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
        """Build/fetch cached BGRA overlay clipped to frame bounds: (roi_bgra, (x0, y0, x1, y1))."""
        if not cfg.enabled or cfg.mode == "none" or cfg.opacity <= 0.0:
            return None

        key = (
            frame_w,
            frame_h,
            cfg.enabled,
            cfg.mode,
            cfg.image_path,
            round(cfg.image_scale, 4),
            cfg.text,
            cfg.font_path,
            round(cfg.font_size_ratio, 4),
            tuple(cfg.text_color),
            cfg.shadow_enabled,
            round(cfg.shadow_opacity, 4),
            round(cfg.opacity, 4),
            cfg.position,
            round(cfg.margin_ratio, 4),
            round(cfg.custom_x, 4),
            round(cfg.custom_y, 4),
        )

        if self._cache_key != key:
            self._cached_overlay_bgra, self._cached_pos = self._build_overlay(
                frame_w, frame_h, cfg
            )
            self._cache_key = key

        if self._cached_overlay_bgra is None:
            return None

        ov = self._cached_overlay_bgra
        oh, ow = ov.shape[:2]
        px, py = self._cached_pos

        x0 = max(0, px)
        y0 = max(0, py)
        x1 = min(frame_w, px + ow)
        y1 = min(frame_h, py + oh)
        if x1 <= x0 or y1 <= y0:
            return None

        ox0 = x0 - px
        oy0 = y0 - py
        ox1 = ox0 + (x1 - x0)
        oy1 = oy0 + (y1 - y0)
        return np.ascontiguousarray(ov[oy0:oy1, ox0:ox1]), (x0, y0, x1, y1)

    def apply(self, frame_bgr: np.ndarray, cfg: WatermarkConfig) -> np.ndarray:
        """Composite the configured watermark onto frame_bgr and return BGR result."""
        frame_h, frame_w = frame_bgr.shape[:2]
        roi_info = self.get_overlay_roi(frame_w, frame_h, cfg)
        if roi_info is None:
            return frame_bgr

        roi_ov, (x0, y0, x1, y1) = roi_info
        out = frame_bgr.copy()
        roi_bg = out[y0:y1, x0:x1].astype(np.float32)
        alpha = roi_ov[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
        fg = roi_ov[:, :, :3].astype(np.float32)

        blended = fg * alpha + roi_bg * (1.0 - alpha)
        out[y0:y1, x0:x1] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
        return out
