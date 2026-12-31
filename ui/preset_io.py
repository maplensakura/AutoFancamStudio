"""JSON Preset serialization for Framing, Color Grading, Watermark, and Output settings."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.color_grade import ColorGradeParams
from core.paths import get_color_profiles_dir
from core.exporter import (
    AutoMatchStrategy,
    CQTier,
    ExportCodec,
    ExportConfig,
    ExportPreset,
    RateControlMode,
    codec_to_legacy_preset,
    preset_to_codec,
)
from core.transform import (
    ANCHOR_BBOX_CENTER,
    ANCHOR_SMART_CORE,
    RESOLUTION_PRESETS,
    snap_even_dimension,
)
from core.watermark import WatermarkConfig


def _safe_enum_value(enum_cls, raw: Any, default_member):
    try:
        return enum_cls(str(raw)).value
    except Exception:
        return default_member.value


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
    # v3.2 Dynamic Auto Zoom controls (OFF by default for 100% v1/v2 parity)
    auto_zoom_enabled: bool = False
    auto_zoom_target_height: float = 0.65
    auto_zoom_max_zoom: float = 2.20
    auto_zoom_deadzone: float = 0.08
    auto_zoom_damping: float = 1.00
    # v3.1.0 Vertical Stabilize Mode for handheld 9:16 footage (OFF by default)
    vertical_stabilize_enabled: bool = False
    color: ColorGradeParams = field(default_factory=ColorGradeParams)
    watermark: WatermarkConfig = field(default_factory=WatermarkConfig)
    # Legacy v1 export preset key (kept for 100% v1 preset compatibility)
    export_preset: str = ExportPreset.HEVC_NEAR_LOSSLESS.value
    # Phase 2 advanced export settings (defaults match v1 behavior: HEVC 8-bit CQ 15)
    export_codec: str = ExportCodec.HEVC_8BIT.value
    rate_control_mode: str = RateControlMode.CONSTANT_QUALITY.value
    auto_match_strategy: str = AutoMatchStrategy.SMART_CROP_SCALED.value
    target_bitrate_mbps: float = 50.0
    cq_tier: str = CQTier.NEAR_LOSSLESS.value
    cq_value: int = 15
    preserve_color_metadata: bool = True
    hdr_to_sdr: bool = True
    copy_audio: bool = True
    # v3.3.0 independent post-watermark Intro / Outro master fades (OFF by default)
    intro_fade_enabled: bool = False
    intro_fade_sec: float = 0.50
    outro_fade_enabled: bool = False
    outro_fade_sec: float = 0.50

    def to_export_config(self) -> ExportConfig:
        """Convert preset export settings into an ExportConfig instance."""
        try:
            codec = ExportCodec(self.export_codec)
        except Exception:
            codec = preset_to_codec(self.export_preset)
        try:
            rc = RateControlMode(self.rate_control_mode)
        except Exception:
            rc = RateControlMode.CONSTANT_QUALITY
        try:
            am = AutoMatchStrategy(self.auto_match_strategy)
        except Exception:
            am = AutoMatchStrategy.SMART_CROP_SCALED
        cq = max(1, min(51, int(self.cq_value)))
        return ExportConfig(
            preset=codec_to_legacy_preset(codec),
            codec=codec,
            rate_control=rc,
            auto_match_strategy=am,
            target_bitrate_mbps=max(10.0, min(300.0, float(self.target_bitrate_mbps))),
            cq_value=cq,
            hevc_cq=cq,
            h264_cq=cq,
            preserve_color_metadata=bool(self.preserve_color_metadata),
            hdr_to_sdr=bool(self.hdr_to_sdr),
            copy_audio=bool(self.copy_audio),
        )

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
            "auto_zoom_enabled": bool(self.auto_zoom_enabled),
            "auto_zoom_target_height": float(self.auto_zoom_target_height),
            "auto_zoom_max_zoom": float(self.auto_zoom_max_zoom),
            "auto_zoom_deadzone": float(self.auto_zoom_deadzone),
            "auto_zoom_damping": float(self.auto_zoom_damping),
            "vertical_stabilize_enabled": bool(self.vertical_stabilize_enabled),
            "color": self.color.to_dict(),
            "watermark": self.watermark.to_dict(),
            "export_preset": str(self.export_preset),
            "export_codec": str(self.export_codec),
            "rate_control_mode": str(self.rate_control_mode),
            "auto_match_strategy": str(self.auto_match_strategy),
            "target_bitrate_mbps": float(self.target_bitrate_mbps),
            "cq_tier": str(self.cq_tier),
            "cq_value": int(self.cq_value),
            "preserve_color_metadata": bool(self.preserve_color_metadata),
            "hdr_to_sdr": bool(self.hdr_to_sdr),
            "copy_audio": bool(self.copy_audio),
            "intro_fade_enabled": bool(self.intro_fade_enabled),
            "intro_fade_sec": float(self.intro_fade_sec),
            "outro_fade_enabled": bool(self.outro_fade_enabled),
            "outro_fade_sec": float(self.outro_fade_sec),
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
        raw_exp_preset = str(
            data.get("export_preset", ExportPreset.HEVC_NEAR_LOSSLESS.value)
        )
        # Backward compatibility: legacy v1 presets have only export_preset, no export_codec
        if "export_codec" in data and data.get("export_codec"):
            export_codec = _safe_enum_value(
                ExportCodec, data.get("export_codec"), preset_to_codec(raw_exp_preset)
            )
        else:
            export_codec = preset_to_codec(raw_exp_preset).value

        rate_control_mode = _safe_enum_value(
            RateControlMode,
            data.get("rate_control_mode", RateControlMode.CONSTANT_QUALITY.value),
            RateControlMode.CONSTANT_QUALITY,
        )
        auto_match_strategy = _safe_enum_value(
            AutoMatchStrategy,
            data.get("auto_match_strategy", AutoMatchStrategy.SMART_CROP_SCALED.value),
            AutoMatchStrategy.SMART_CROP_SCALED,
        )
        cq_tier = _safe_enum_value(
            CQTier,
            data.get("cq_tier", CQTier.NEAR_LOSSLESS.value),
            CQTier.NEAR_LOSSLESS,
        )
        target_mbps = max(10.0, min(300.0, float(data.get("target_bitrate_mbps", 50.0))))
        cq_val = max(1, min(51, int(data.get("cq_value", 15))))

        raw_ar = str(data.get("aspect_ratio", "9:16"))
        aspect_ratio = raw_ar if (raw_ar == "Custom" or raw_ar in RESOLUTION_PRESETS) else "Custom"
        out_w = snap_even_dimension(data.get("output_width", 1080), minimum=64, maximum=4320)
        out_h = snap_even_dimension(data.get("output_height", 1920), minimum=64, maximum=4320)

        az_target = max(0.50, min(0.85, float(data.get("auto_zoom_target_height", 0.65))))
        az_max = max(1.20, min(3.00, float(data.get("auto_zoom_max_zoom", 2.20))))
        az_dz = max(0.04, min(0.15, float(data.get("auto_zoom_deadzone", 0.08))))
        az_damp = max(0.50, min(2.00, float(data.get("auto_zoom_damping", 1.00))))

        return cls(
            aspect_ratio=aspect_ratio,
            output_width=out_w,
            output_height=out_h,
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
            auto_zoom_enabled=bool(data.get("auto_zoom_enabled", False)),
            auto_zoom_target_height=az_target,
            auto_zoom_max_zoom=az_max,
            auto_zoom_deadzone=az_dz,
            auto_zoom_damping=az_damp,
            vertical_stabilize_enabled=bool(data.get("vertical_stabilize_enabled", False)),
            color=color,
            watermark=watermark,
            export_preset=raw_exp_preset,
            export_codec=export_codec,
            rate_control_mode=rate_control_mode,
            auto_match_strategy=auto_match_strategy,
            target_bitrate_mbps=target_mbps,
            cq_tier=cq_tier,
            cq_value=cq_val,
            preserve_color_metadata=bool(data.get("preserve_color_metadata", True)),
            hdr_to_sdr=bool(data.get("hdr_to_sdr", True)),
            copy_audio=bool(data.get("copy_audio", True)),
            intro_fade_enabled=bool(data.get("intro_fade_enabled", False)),
            intro_fade_sec=max(0.10, min(5.00, float(data.get("intro_fade_sec", 0.50)))),
            outro_fade_enabled=bool(data.get("outro_fade_enabled", False)),
            outro_fade_sec=max(0.10, min(5.00, float(data.get("outro_fade_sec", 0.50)))),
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


_COLOR_PROFILE_TYPE = "autofancam_color_profile"
_INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def _sanitize_profile_name(name: str) -> str:
    cleaned = _INVALID_FILENAME_RE.sub("_", str(name or "").strip())
    cleaned = cleaned.rstrip(". ").strip()
    if not cleaned:
        raise ValueError("Color profile name cannot be empty.")
    return cleaned


@dataclass
class ColorProfile:
    """Standalone color grading preset storing only ColorGradeParams."""

    name: str
    color: ColorGradeParams = field(default_factory=ColorGradeParams)
    version: str = "1.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": _COLOR_PROFILE_TYPE,
            "version": str(self.version),
            "name": str(self.name),
            "color": self.color.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], fallback_name: str = "") -> ColorProfile:
        raw_color = data.get("color", data) if isinstance(data, dict) else {}
        if not isinstance(raw_color, dict):
            raw_color = {}
        name = str(data.get("name", "") if isinstance(data, dict) else "").strip() or fallback_name
        ver = str(data.get("version", "1.0") if isinstance(data, dict) else "1.0")
        return cls(
            name=name or "Untitled",
            color=ColorGradeParams.from_dict(raw_color),
            version=ver,
        )

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> ColorProfile:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data, fallback_name=p.stem)


def list_color_profiles(profiles_dir: Path | None = None) -> list[tuple[str, Path]]:
    """List saved color profile JSON files as (display_name, path) sorted by name."""
    root = Path(profiles_dir) if profiles_dir is not None else get_color_profiles_dir()
    if not root.is_dir():
        return []
    items: list[tuple[str, Path]] = []
    for cand in root.glob("*.json"):
        if not cand.is_file():
            continue
        try:
            profile = ColorProfile.load_json(cand)
            items.append((profile.name, cand.resolve()))
        except Exception:
            continue
    items.sort(key=lambda pair: pair[0].lower())
    return items


def save_color_profile(
    name: str,
    color: ColorGradeParams,
    profiles_dir: Path | None = None,
) -> Path:
    """Save ColorGradeParams as a standalone JSON profile in presets/color/."""
    safe_stem = _sanitize_profile_name(name)
    root = Path(profiles_dir) if profiles_dir is not None else get_color_profiles_dir()
    root.mkdir(parents=True, exist_ok=True)
    out = root / f"{safe_stem}.json"
    ColorProfile(name=str(name).strip(), color=color).save_json(out)
    return out.resolve()


def load_color_profile(path: str | Path) -> ColorProfile:
    """Load a standalone ColorProfile JSON file."""
    return ColorProfile.load_json(path)


def delete_color_profile(path: str | Path) -> bool:
    """Delete a saved ColorProfile JSON file if it exists."""
    p = Path(path)
    if p.is_file():
        p.unlink()
        return True
    return False
