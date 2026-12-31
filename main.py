"""Single desktop entry point for AutoFancam Studio (PySide6 Dark-Mode GUI)."""

from __future__ import annotations

import argparse
import os
import sys

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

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


def _run_frozen_e2e_verify(logger) -> int:
    """Empirical end-to-end verification inside the frozen executable.

    Exercises real YOLO11n CUDA, MobileNetV3-Large Re-ID CUDA, InsightFace buffalo_l CUDA,
    PyAV proxy generation + pyav_proxy playback + QAudioSink WASAPI warmup/start/stop,
    and GPU CUDA + NVENC H.264/HEVC export.
    """
    import subprocess
    import tempfile
    import time
    from pathlib import Path
    import numpy as np
    from PySide6.QtWidgets import QApplication
    from core.color_grade import ColorGradeParams
    from core.env_check import find_ffmpeg, find_ffprobe
    from core.exporter import ExportConfig, ExportPreset, VideoExporter
    from core.preview_player import (
        PreparedAudioPipe,
        PreviewAudioPlayer,
        PreviewVideoStream,
        clear_proxy_reader_pool,
        generate_segmented_preview_proxy,
    )
    from core.reid import AppearanceReIDExtractor
    from core.sampler import YOLOPersonDetector
    from core.tracker import FaceEmbeddingExtractor, TrackFrame, TrackResult, TrackerConfig
    from core.transform import TransformParams
    from core.video_io import VideoReader

    cuda_ok, mode_label = safe_cuda_available()
    ff = find_ffmpeg()
    fp = find_ffprobe(ff)
    assert ff is not None and fp is not None, "Bundled FFmpeg/FFprobe missing"
    assert cuda_ok, f"Expected CUDA runtime in frozen E2E test, got mode={mode_label}"

    # 1) Real YOLO11n CUDA inference
    det = YOLOPersonDetector(model_name="yolo11n.pt", device="auto")
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[60:320, 220:420] = (180, 140, 120)
    dets = det.detect(img, conf=0.25)
    assert isinstance(dets, list), "YOLO detect must return list"

    # 2) Real MobileNetV3-Large Re-ID CUDA inference
    reid = AppearanceReIDExtractor(device="auto")
    feats = reid.extract(img, [(220.0, 60.0, 420.0, 320.0)])
    assert len(feats) == 1 and np.all(np.isfinite(feats[0].deep_embedding))

    # 3) Real InsightFace buffalo_l CUDAExecutionProvider inference
    face = FaceEmbeddingExtractor(device="auto", verbose=True)
    assert "CUDAExecutionProvider" in face.active_providers, (
        f"InsightFace CUDA provider missing: {face.active_providers}"
    )
    _ = face._app.get(np.zeros((240, 240, 3), dtype=np.uint8))
    feat_f = face._app.models["recognition"].get_feat(np.zeros((112, 112, 3), dtype=np.uint8))
    assert np.all(np.isfinite(feat_f))

    # 4) Synthetic MP4 -> PyAV proxy + audio (WASAPI QAudioSink) + 5) GPU NVENC export
    with tempfile.TemporaryDirectory(prefix="af_frozen_e2e_") as td:
        td_path = Path(td)
        src_mp4 = td_path / "src_2s.mp4"
        r = subprocess.run(
            [
                ff, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=2.0",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2.0",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k",
                str(src_mp4),
            ],
            capture_output=True,
            check=False,
        )
        assert r.returncode == 0 and src_mp4.is_file(), f"Failed to synthesize E2E clip: {r.stderr}"
        meta = VideoReader.probe(src_mp4)
        assert meta.has_audio

        pmap = generate_segmented_preview_proxy(
            source_path=src_mp4,
            meta=meta,
            target_ranges=[(0.0, 2.0)],
            proxy_max_dim=320,
            prefer_nvenc=True,
            hdr_tonemap=False,
            low_priority=False,
            include_audio=True,
        )
        try:
            assert pmap.spans and pmap.spans[0].has_audio
            t0 = time.perf_counter()
            pvs = PreviewVideoStream(
                path=pmap.spans[0].proxy_path,
                meta=meta,
                start_time=0.0,
                proxy_max_dim=320,
                source_rotation_override=0,
                source_start_offset=0.0,
                hdr_tonemap=False,
                is_proxy_stream=True,
                proxy_spans=pmap.spans,
            )
            assert pvs.start() is True and pvs.backend == "pyav_proxy"
            play_ms = (time.perf_counter() - t0) * 1000.0
            pvs.close()

            a_pipe = PreparedAudioPipe.start_pyav(spans=pmap.spans, start_time=0.0, prebuffer_timeout=0.5)
            assert a_pipe is not None and a_pipe.backend == "pyav_proxy"

            ap = PreviewAudioPlayer()
            assert ap.backend_available, "PreviewAudioPlayer backend unavailable in frozen build"
            assert ap.warmup_sink() is True, "PreviewAudioPlayer WASAPI warmup_sink failed"
            assert ap.attach_prepared(a_pipe) is True, "PreviewAudioPlayer attach_prepared failed"
            QApplication.processEvents()
            time.sleep(0.10)
            ap.pump()
            QApplication.processEvents()
            elapsed_a = ap.elapsed_sec()
            assert ap.is_active, "PreviewAudioPlayer must be active during WASAPI playback"
            ap.stop()
            ap.close()
        finally:
            pmap.cleanup()
            clear_proxy_reader_pool()

        # Real GPU CUDA + NVENC H.264 & HEVC export
        n_f = max(1, int(round(meta.duration * meta.fps)))
        frames = [
            TrackFrame(
                frame_index=i,
                pts=i / float(meta.fps),
                raw_center=(320.0, 180.0),
                smoothed_center=(320.0, 180.0),
                bbox=(220.0, 60.0, 420.0, 320.0),
                state="locked_body",
                confidence=0.95,
                face_similarity=0.0,
                body_similarity=0.95,
            )
            for i in range(n_f)
        ]
        tr = TrackResult(video_meta=meta, frames=frames, warnings=[], config=TrackerConfig())
        tp = TransformParams(output_width=360, output_height=640)
        exporter = VideoExporter(ffmpeg_path=ff)
        out_h264 = td_path / "out_h264.mp4"
        res_h264 = exporter.export(
            source_video=src_mp4,
            output_path=out_h264,
            track_result=tr,
            transform_params=tp,
            grade_params=ColorGradeParams(),
            export_config=ExportConfig(preset=ExportPreset.H264_HIGH_QUALITY, use_gpu_grade=True),
        )
        assert out_h264.is_file() and out_h264.stat().st_size > 1024
        pm_h264 = VideoReader.probe(out_h264)
        assert pm_h264.width == 360 and pm_h264.height == 640

        out_hevc = td_path / "out_hevc.mp4"
        res_hevc = exporter.export(
            source_video=src_mp4,
            output_path=out_hevc,
            track_result=tr,
            transform_params=tp,
            grade_params=ColorGradeParams(),
            export_config=ExportConfig(preset=ExportPreset.HEVC_NEAR_LOSSLESS, use_gpu_grade=True),
        )
        assert out_hevc.is_file() and out_hevc.stat().st_size > 1024
        pm_hevc = VideoReader.probe(out_hevc)
        assert pm_hevc.width == 360 and pm_hevc.height == 640

    cleanup_input_cache()
    summary = (
        f"FROZEN_E2E_OK | mode={mode_label} | yolo={det.device_summary} | "
        f"reid={reid.device_summary} | face={face.device_summary} | "
        f"pyav_start={play_ms:.1f}ms | h264={res_h264.encoder_used} | hevc={res_hevc.encoder_used}"
    )
    logger.info(summary)
    print(summary, flush=True)
    return 0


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
    parser.add_argument("--verify-frozen-e2e", action="store_true", help=argparse.SUPPRESS)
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
        return _run_ort_cuda_probe(args.model, args.det_size)

    instance_guard: SingleInstanceGuard | None = None
    if not should_bypass_single_instance(sys.argv[1:]):
        guard = SingleInstanceGuard()
        if not guard.acquire():
            guard.focus_existing_window(APP_NAME)
            return 0
        instance_guard = guard

    splash = None
    try:
        # Keep AI libraries strictly offline in portable builds
        os.environ.setdefault("ULTRALYTICS_AUTOINSTALL", "false")
        os.environ.setdefault("YOLO_OFFLINE", "true")
        if is_frozen() or (get_app_dir() / "models" / "torch").is_dir():
            os.environ.setdefault("TORCH_HOME", str(get_app_dir() / "models" / "torch"))

        if args.force_cpu:
            set_force_cpu(True)

        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
        app = QApplication([sys.argv[0], *qt_args])
        app.setApplicationName(APP_NAME)
        app.setApplicationVersion(APP_VERSION)
        app.setOrganizationName("AutoFancam")
        icon_path = resolve_asset("app_icon.ico")
        if icon_path:
            app.setWindowIcon(QIcon(str(icon_path)))

        if args.smoke_test:
            logger = setup_logging()
            install_exception_hooks()
            logger.info("Starting %s v%s\n%s", APP_NAME, APP_VERSION, collect_system_info())
            from ui.theme import apply_dark_theme

            apply_dark_theme(app)
            return _run_smoke_test(logger)

        if args.verify_frozen_e2e:
            logger = setup_logging()
            install_exception_hooks()
            logger.info("Starting %s v%s\n%s", APP_NAME, APP_VERSION, collect_system_info())
            from ui.theme import apply_dark_theme

            apply_dark_theme(app)
            return _run_frozen_e2e_verify(logger)

        from ui.splash_screen import SplashScreen

        splash = SplashScreen(
            app_name=APP_NAME,
            app_version=APP_VERSION,
            icon_path=icon_path,
        )
        splash.show()
        splash.set_progress(0, f"Starting {APP_NAME}...")

        state: dict[str, object] = {
            "logger": None,
            "main_window_cls": None,
            "win": None,
            "exit_code": 0,
        }

        def _handle_startup_error(exc: BaseException) -> None:
            if splash is not None:
                splash.hide()
                splash.close()
            logger_obj = state.get("logger")
            if logger_obj is not None:
                logger_obj.exception("Fatal startup error: %s", exc)
            else:
                try:
                    setup_logging().exception("Fatal startup error: %s", exc)
                except Exception:
                    pass
            try:
                from PySide6.QtWidgets import QMessageBox

                QMessageBox.critical(
                    None,
                    f"{APP_NAME} — Startup Error",
                    f"Failed to start {APP_NAME}:\n\n{type(exc).__name__}: {exc}",
                )
            except Exception:
                pass
            state["exit_code"] = 1
            app.exit(1)

        def _stage_environment() -> None:
            try:
                splash.set_progress(15, "Initializing environment...")
                logger = setup_logging()
                install_exception_hooks()
                logger.info("Starting %s v%s\n%s", APP_NAME, APP_VERSION, collect_system_info())
                state["logger"] = logger
                QTimer.singleShot(15, _stage_theme_and_i18n)
            except BaseException as exc:
                _handle_startup_error(exc)

        def _stage_theme_and_i18n() -> None:
            try:
                splash.set_progress(35, "Loading theme & language...")
                import ui.i18n  # noqa: F401
                from ui.theme import apply_dark_theme

                apply_dark_theme(app)
                QTimer.singleShot(15, _stage_core_and_window_class)
            except BaseException as exc:
                _handle_startup_error(exc)

        def _stage_core_and_window_class() -> None:
            try:
                splash.set_progress(58, "Loading core modules & workspace...")
                from ui.main_window import MainWindow

                state["main_window_cls"] = MainWindow
                QTimer.singleShot(15, _stage_init_ui)
            except BaseException as exc:
                _handle_startup_error(exc)

        def _stage_init_ui() -> None:
            try:
                splash.set_progress(82, "Initializing UI & media engine...")
                main_window_cls = state["main_window_cls"]
                win = main_window_cls(initial_video=launch_video, initial_project=launch_project)
                state["win"] = win
                QTimer.singleShot(15, _stage_finish)
            except BaseException as exc:
                _handle_startup_error(exc)

        def _stage_finish() -> None:
            try:
                splash.set_progress(100, "Ready")
                win = state["win"]
                win.show()
                win.raise_()
                win.activateWindow()
                app.processEvents()
                splash.finish(win, fade_ms=180)
            except BaseException as exc:
                _handle_startup_error(exc)

        QTimer.singleShot(15, _stage_environment)
        exec_code = app.exec()
        return int(state["exit_code"] or exec_code)
    finally:
        if splash is not None:
            try:
                splash.close()
            except Exception:
                pass
        if instance_guard is not None:
            instance_guard.release()


if __name__ == "__main__":
    sys.exit(main())
