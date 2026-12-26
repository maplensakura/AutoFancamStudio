"""Single desktop entry point for AutoFancam Studio (PySide6 Dark-Mode GUI)."""

from __future__ import annotations

import argparse
import os
import sys

from core.paths import (
    APP_NAME,
    APP_VERSION,
    SingleInstanceGuard,
    cleanup_input_cache,
    collect_system_info,
    get_app_dir,
    install_exception_hooks,
    is_frozen,
    resolve_asset,
    safe_cuda_available,
    set_force_cpu,
    setup_logging,
    should_bypass_single_instance,
)


def _update_splash(message: str) -> None:
    """Update PyInstaller native splash screen loading text when available."""
    try:
        import pyi_splash  # type: ignore[import-not-found]

        if pyi_splash.is_alive():
            pyi_splash.update_text(str(message))
    except Exception:
        pass


def _close_splash() -> None:
    """Close PyInstaller native splash screen safely if still alive."""
    try:
        import pyi_splash  # type: ignore[import-not-found]

        if pyi_splash.is_alive():
            pyi_splash.close()
    except Exception:
        pass


def _run_ort_cuda_probe(model_arg: str, det_size_str: str) -> int:
    """Isolated CUDA probe invoked by frozen builds instead of `python -c`."""
    try:
        parts = det_size_str.lower().split("x", 1)
        det_size = (int(parts[0]), int(parts[1])) if len(parts) == 2 else (320, 320)
    except Exception:
        det_size = (320, 320)

    try:
        import numpy as np
        import torch
        from insightface.app import FaceAnalysis

        if torch.cuda.is_available():
            a = torch.ones((16, 16), device="cuda")
            _ = (a @ a).sum().item()
            torch.cuda.synchronize()

        opts = {
            "cudnn_conv_algo_search": "HEURISTIC",
            "arena_extend_strategy": "kSameAsRequested",
            "gpu_mem_limit": 512 * 1024 * 1024,
        }
        app = FaceAnalysis(
            name=model_arg,
            allowed_modules=["detection", "recognition"],
            providers=[("CUDAExecutionProvider", opts), "CPUExecutionProvider"],
        )
        app.prepare(ctx_id=0, det_size=det_size)
        provs = [p for m in app.models.values() for p in m.session.get_providers()]
        assert "TensorrtExecutionProvider" not in provs, "TRT forbidden"
        assert "CUDAExecutionProvider" in provs, "CUDA not active"
        _ = app.get(np.zeros((240, 240, 3), dtype=np.uint8))
        _ = app.models["recognition"].get_feat(np.zeros((112, 112, 3), dtype=np.uint8))
        return 0
    except Exception as exc:
        if sys.stderr is not None:
            sys.stderr.write(f"{type(exc).__name__}: {exc}\n")
        return 1


def _run_smoke_test(logger) -> int:
    """Verify bundled binaries, AI models, hardware mode, and MainWindow launch cleanly."""
    from PySide6.QtWidgets import QApplication
    from core.env_check import find_ffmpeg, find_ffprobe
    from core.exporter import ExportConfig, ExportPreset, VideoExporter
    from core.reid import AppearanceReIDExtractor
    from core.sampler import YOLOPersonDetector
    from core.tracker import FaceEmbeddingExtractor
    from ui.main_window import MainWindow

    cuda_ok, mode_label = safe_cuda_available()
    ff = find_ffmpeg()
    fp = find_ffprobe(ff)
    assert ff is not None, "FFmpeg missing"
    assert fp is not None, "FFprobe missing"

    det = YOLOPersonDetector(model_name="yolo11n.pt", device="auto")
    reid = AppearanceReIDExtractor(device="auto")
    face = FaceEmbeddingExtractor(device="auto", verbose=True)
    exporter = VideoExporter(ffmpeg_path=ff)
    hevc_enc, _ = exporter.resolve_encoder(ExportConfig(preset=ExportPreset.HEVC_NEAR_LOSSLESS))
    h264_enc, _ = exporter.resolve_encoder(ExportConfig(preset=ExportPreset.H264_HIGH_QUALITY))

    win = MainWindow()
    win.show()
    QApplication.processEvents()
    win.close()
    QApplication.processEvents()
    cleanup_input_cache()

    summary = (
        f"SMOKE_TEST_OK | mode={mode_label} (cuda_ok={cuda_ok}) | "
        f"ffmpeg={ff} | ffprobe={fp} | "
        f"yolo={det.model_name} ({det.device_summary}) | "
        f"reid={reid.device_summary} | "
        f"face={face.device_summary} | "
        f"encoders=({hevc_enc}, {h264_enc})"
    )
    logger.info(summary)
    print(summary, flush=True)
    return 0


_LAUNCH_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts", ".mts"}
_LAUNCH_PROJECT_EXT = ".afproj"


def resolve_launch_targets(
    video_arg: str | None,
    project_arg: str | None,
    extra_args: list[str],
) -> tuple[str | None, str | None, list[str]]:
    """Resolve --video / --project / positional double-click file args, keeping Qt flags intact."""
    video_path = video_arg or None
    project_path = project_arg or None
    remaining_qt_args: list[str] = []

    for tok in extra_args:
        if tok and not tok.startswith("-"):
            low = tok.lower()
            if low.endswith(_LAUNCH_PROJECT_EXT) and project_path is None:
                project_path = tok
                continue
            if any(low.endswith(ext) for ext in _LAUNCH_VIDEO_EXTS) and video_path is None:
                video_path = tok
                continue
        remaining_qt_args.append(tok)

    # Project file takes precedence when both are supplied
    if project_path is not None:
        video_path = None
    return video_path, project_path, remaining_qt_args


def main() -> int:
    parser = argparse.ArgumentParser(description=f"{APP_NAME} v{APP_VERSION} Desktop GUI")
    parser.add_argument("--video", type=str, default=None, help="Optional video to open on launch")
    parser.add_argument(
        "--project", type=str, default=None, help="Optional .afproj project to open on launch"
    )
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU fallback mode")
    parser.add_argument("--smoke-test", action="store_true", help="Verify bundled runtime and exit")
    parser.add_argument(
        "--allow-multi-instance",
        action="store_true",
        help="Allow launching multiple simultaneous instances",
    )
    parser.add_argument("--probe-ort-cuda", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", type=str, default="buffalo_l", help=argparse.SUPPRESS)
    parser.add_argument("--det-size", type=str, default="320x320", help=argparse.SUPPRESS)
    args, raw_qt_args = parser.parse_known_args()
    launch_video, launch_project, qt_args = resolve_launch_targets(
        args.video, args.project, raw_qt_args
    )

    if args.probe_ort_cuda:
        _close_splash()
        return _run_ort_cuda_probe(args.model, args.det_size)

    _update_splash("Initializing environment...")

    instance_guard: SingleInstanceGuard | None = None
    if not should_bypass_single_instance(sys.argv[1:]):
        guard = SingleInstanceGuard()
        if not guard.acquire():
            _close_splash()
            guard.focus_existing_window(APP_NAME)
            return 0
        instance_guard = guard

    try:
        # Keep AI libraries strictly offline in portable builds
        os.environ.setdefault("ULTRALYTICS_AUTOINSTALL", "false")
        os.environ.setdefault("YOLO_OFFLINE", "true")
        if is_frozen() or (get_app_dir() / "models" / "torch").is_dir():
            os.environ.setdefault("TORCH_HOME", str(get_app_dir() / "models" / "torch"))

        if args.force_cpu:
            set_force_cpu(True)

        logger = setup_logging()
        install_exception_hooks()
        logger.info("Starting %s v%s\n%s", APP_NAME, APP_VERSION, collect_system_info())

        _update_splash("Loading Studio UI...")
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QIcon
        from PySide6.QtWidgets import QApplication
        from ui.main_window import MainWindow
        from ui.theme import apply_dark_theme

        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
        app = QApplication([sys.argv[0], *qt_args])
        app.setApplicationName(APP_NAME)
        app.setApplicationVersion(APP_VERSION)
        app.setOrganizationName("AutoFancam")
        apply_dark_theme(app)
        if icon_path := resolve_asset("app_icon.ico"):
            app.setWindowIcon(QIcon(str(icon_path)))

        if args.smoke_test:
            _close_splash()
            return _run_smoke_test(logger)

        _update_splash("Preparing workspace...")
        win = MainWindow(initial_video=launch_video, initial_project=launch_project)
        win.show()
        app.processEvents()
        _close_splash()
        return app.exec()
    finally:
        _close_splash()
        if instance_guard is not None:
            instance_guard.release()


if __name__ == "__main__":
    sys.exit(main())
