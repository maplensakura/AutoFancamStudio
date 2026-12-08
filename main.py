"""Single desktop entry point for AutoFancam Studio (PySide6 Dark-Mode GUI)."""

from __future__ import annotations

import argparse
import os
import sys

from core.paths import (
    APP_NAME,
    APP_VERSION,
    cleanup_input_cache,
    collect_system_info,
    get_app_dir,
    install_exception_hooks,
    is_frozen,
    resolve_asset,
    safe_cuda_available,
    set_force_cpu,
    setup_logging,
)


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


def main() -> int:
    parser = argparse.ArgumentParser(description=f"{APP_NAME} v{APP_VERSION} Desktop GUI")
    parser.add_argument("--video", type=str, default=None, help="Optional video to open on launch")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU fallback mode")
    parser.add_argument("--smoke-test", action="store_true", help="Verify bundled runtime and exit")
    parser.add_argument("--probe-ort-cuda", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", type=str, default="buffalo_l", help=argparse.SUPPRESS)
    parser.add_argument("--det-size", type=str, default="320x320", help=argparse.SUPPRESS)
    args, qt_args = parser.parse_known_args()

    if args.probe_ort_cuda:
        return _run_ort_cuda_probe(args.model, args.det_size)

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

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow
    from ui.theme import DARK_STUDIO_QSS

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName("AutoFancam")
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STUDIO_QSS)
    if icon_path := resolve_asset("app_icon.ico"):
        app.setWindowIcon(QIcon(str(icon_path)))

    if args.smoke_test:
        return _run_smoke_test(logger)

    win = MainWindow(initial_video=args.video)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
