"""JSON Preset serialization for Framing, Color Grading, Watermark, and Output settings."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from core.color_grade import ColorGradeParams
from core.exporter import ExportPreset
from core.transform import ANCHOR_BBOX_CENTER, ANCHOR_SMART_CORE
from core.watermark import WatermarkConfig


@dataclass
class StudioPreset:
    """Complete studio preset saved/loaded as a single JSON file."""

    aspect_ratio: str = "9:16"
    output_width: int = 1080
    output_height: int = 1920
    zoom: float = 1.0
    rotation_deg: float = 0.0
    headroom_x: float = 0.0
    headroom_y: float = 0.08
    one_euro_min_cutoff: float = 0.45
    deadzone_ratio: float = 0.018
    # Phase 1 stabilization controls (all OFF by default for 100% v1 preset compatibility)
    stationary_lock_enabled: bool = False
    stationary_deadzone_width: float = 0.10
    anchor_mode: str = ANCHOR_SMART_CORE
    vertical_lock_enabled: bool = False
    color: ColorGradeParams = field(default_factory=ColorGradeParams)
    watermark: WatermarkConfig = field(default_factory=WatermarkConfig)
    export_preset: str = ExportPreset.HEVC_NEAR_LOSSLESS.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "aspect_ratio": str(self.aspect_ratio),
            "output_width": int(self.output_width),
            "output_height": int(self.output_height),
            "zoom": float(self.zoom),
            "rotation_deg": float(self.rotation_deg),
            "headroom_x": float(self.headroom_x),
            "headroom_y": float(self.headroom_y),
            "one_euro_min_cutoff": float(self.one_euro_min_cutoff),
            "deadzone_ratio": float(self.deadzone_ratio),
            "stationary_lock_enabled": bool(self.stationary_lock_enabled),
            "stationary_deadzone_width": float(self.stationary_deadzone_width),
            "anchor_mode": str(self.anchor_mode),
            "vertical_lock_enabled": bool(self.vertical_lock_enabled),
            "color": self.color.to_dict(),
            "watermark": self.watermark.to_dict(),
            "export_preset": str(self.export_preset),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StudioPreset:
        color = ColorGradeParams.from_dict(data.get("color", {}) or {})
        watermark = WatermarkConfig.from_dict(data.get("watermark", {}) or {})
        raw_anchor = str(data.get("anchor_mode", ANCHOR_SMART_CORE))
        anchor_mode = (
            raw_anchor
            if raw_anchor in (ANCHOR_SMART_CORE, ANCHOR_BBOX_CENTER)
            else ANCHOR_SMART_CORE
        )
        dz_w = max(0.04, min(0.20, float(data.get("stationary_deadzone_width", 0.10))))
        return cls(
            aspect_ratio=str(data.get("aspect_ratio", "9:16")),
            output_width=int(data.get("output_width", 1080)),
            output_height=int(data.get("output_height", 1920)),
            zoom=float(data.get("zoom", 1.0)),
            rotation_deg=float(data.get("rotation_deg", 0.0)),
            headroom_x=float(data.get("headroom_x", 0.0)),
            headroom_y=float(data.get("headroom_y", 0.08)),
            one_euro_min_cutoff=float(data.get("one_euro_min_cutoff", 0.45)),
            deadzone_ratio=float(data.get("deadzone_ratio", 0.018)),
            stationary_lock_enabled=bool(data.get("stationary_lock_enabled", False)),
            stationary_deadzone_width=dz_w,
            anchor_mode=anchor_mode,
            vertical_lock_enabled=bool(data.get("vertical_lock_enabled", False)),
            color=color,
            watermark=watermark,
            export_preset=str(
                data.get("export_preset", ExportPreset.HEVC_NEAR_LOSSLESS.value)
            ),
        )

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> StudioPreset:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
