"""AutoFancam Studio — Core Engine (PEP 562 lazy exports to keep cold startup fast)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # paths
    "APP_NAME": ("paths", "APP_NAME"),
    "APP_VERSION": ("paths", "APP_VERSION"),
    "cleanup_input_cache": ("paths", "cleanup_input_cache"),
    "collect_system_info": ("paths", "collect_system_info"),
    "get_app_dir": ("paths", "get_app_dir"),
    "get_bundle_dir": ("paths", "get_bundle_dir"),
    "get_cache_dir": ("paths", "get_cache_dir"),
    "get_log_file": ("paths", "get_log_file"),
    "get_logs_dir": ("paths", "get_logs_dir"),
    "get_presets_dir": ("paths", "get_presets_dir"),
    "install_exception_hooks": ("paths", "install_exception_hooks"),
    "is_force_cpu": ("paths", "is_force_cpu"),
    "is_frozen": ("paths", "is_frozen"),
    "release_cuda_cache": ("paths", "release_cuda_cache"),
    "resolve_asset": ("paths", "resolve_asset"),
    "resolve_bundled_binary": ("paths", "resolve_bundled_binary"),
    "resolve_insightface_model_dir": ("paths", "resolve_insightface_model_dir"),
    "resolve_reid_mobilenet_weights": ("paths", "resolve_reid_mobilenet_weights"),
    "resolve_yolo_model_path": ("paths", "resolve_yolo_model_path"),
    "safe_cuda_available": ("paths", "safe_cuda_available"),
    "set_force_cpu": ("paths", "set_force_cpu"),
    "setup_logging": ("paths", "setup_logging"),
    "subprocess_no_window_kwargs": ("paths", "subprocess_no_window_kwargs"),
    # env_check
    "ffmpeg_supports_encoder": ("env_check", "ffmpeg_supports_encoder"),
    "find_ffmpeg": ("env_check", "find_ffmpeg"),
    "find_ffprobe": ("env_check", "find_ffprobe"),
    "get_environment_report": ("env_check", "get_environment_report"),
    "print_environment_report": ("env_check", "print_environment_report"),
    "probe_export_capabilities": ("env_check", "probe_export_capabilities"),
    # video_io
    "ColorMetadata": ("video_io", "ColorMetadata"),
    "FFmpegProxyReader": ("video_io", "FFmpegProxyReader"),
    "VideoFrameData": ("video_io", "VideoFrameData"),
    "VideoMetadata": ("video_io", "VideoMetadata"),
    "VideoReader": ("video_io", "VideoReader"),
    "compute_proxy_size": ("video_io", "compute_proxy_size"),
    # reid
    "AppearanceReIDExtractor": ("reid", "AppearanceReIDExtractor"),
    "BodyFeature": ("reid", "BodyFeature"),
    "OSNet": ("reid", "OSNet"),
    "osnet_x0_25": ("reid", "osnet_x0_25"),
    "osnet_x1_0": ("reid", "osnet_x1_0"),
    # sampler
    "IdentityBank": ("sampler", "IdentityBank"),
    "PersonDetection": ("sampler", "PersonDetection"),
    "SampledKeyframe": ("sampler", "SampledKeyframe"),
    "YOLOPersonDetector": ("sampler", "YOLOPersonDetector"),
    "draw_keyframe_detections": ("sampler", "draw_keyframe_detections"),
    "extract_keyframes": ("sampler", "extract_keyframes"),
    "save_contact_sheet": ("sampler", "save_contact_sheet"),
    # tracker
    "DeadzoneFilter2D": ("tracker", "DeadzoneFilter2D"),
    "DualLockTracker": ("tracker", "DualLockTracker"),
    "FaceEmbeddingExtractor": ("tracker", "FaceEmbeddingExtractor"),
    "OneEuroFilter1D": ("tracker", "OneEuroFilter1D"),
    "OneEuroFilter2D": ("tracker", "OneEuroFilter2D"),
    "TrackFrame": ("tracker", "TrackFrame"),
    "TrackResult": ("tracker", "TrackResult"),
    "TrackerConfig": ("tracker", "TrackerConfig"),
    "TrackingTiming": ("tracker", "TrackingTiming"),
    "WarningMarker": ("tracker", "WarningMarker"),
    "recompute_smoothing": ("tracker", "recompute_smoothing"),
    "relock_at_frame": ("tracker", "relock_at_frame"),
    "resolve_detect_stride": ("tracker", "resolve_detect_stride"),
    # transform
    "ASPECT_PRESETS": ("transform", "ASPECT_PRESETS"),
    "RESOLUTION_PRESETS": ("transform", "RESOLUTION_PRESETS"),
    "TransformParams": ("transform", "TransformParams"),
    "affine_to_torch_theta": ("transform", "affine_to_torch_theta"),
    "compute_clamped_affine": ("transform", "compute_clamped_affine"),
    "transform_frame": ("transform", "transform_frame"),
    # color_grade
    "ColorGradeParams": ("color_grade", "ColorGradeParams"),
    "WhiteBalancePickResult": ("color_grade", "WhiteBalancePickResult"),
    "apply_grade": ("color_grade", "apply_grade"),
    "apply_grade_tensor": ("color_grade", "apply_grade_tensor"),
    "pick_white_balance": ("color_grade", "pick_white_balance"),
    "rgb_gains_to_temp_tint": ("color_grade", "rgb_gains_to_temp_tint"),
    "temp_tint_to_rgb_gains": ("color_grade", "temp_tint_to_rgb_gains"),
    # watermark
    "WatermarkConfig": ("watermark", "WatermarkConfig"),
    "WatermarkRenderer": ("watermark", "WatermarkRenderer"),
    # exporter
    "ExportConfig": ("exporter", "ExportConfig"),
    "ExportPreset": ("exporter", "ExportPreset"),
    "ExportResult": ("exporter", "ExportResult"),
    "ExportTiming": ("exporter", "ExportTiming"),
    "GPUFrameRenderer": ("exporter", "GPUFrameRenderer"),
    "VideoExporter": ("exporter", "VideoExporter"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(f".{mod_name}", __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
