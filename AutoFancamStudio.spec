# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir --windowed spec for AutoFancam Studio (dynamic APP_VERSION)."""

from pathlib import Path
import sys
from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

ROOT = Path(SPECPATH).resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.paths import APP_NAME, APP_VERSION

binaries = []
datas = [
    (str(ROOT / "assets" / "app_icon.ico"), "assets"),
]
hiddenimports = [
    "core",
    "core.paths",
    "core.project_io",
    "core.update_checker",
    "core.env_check",
    "core.model_downloader",
    "core.video_io",
    "core.sampler",
    "core.reid",
    "core.tracker",
    "core.tracklet_stitcher",
    "core.face_db",
    "core.transform",
    "core.color_grade",
    "core.hdr_tonemap",
    "core.scopes",
    "core.segments",
    "core.smart_cut",
    "core.waveform",
    "core.watermark",
    "core.exporter",
    "core.preview_player",
    "ui",
    "ui.i18n",
    "ui.theme",
    "ui.splash_screen",
    "ui.preset_io",
    "ui.undo_manager",
    "ui.preview_canvas",
    "ui.inspector_panel",
    "ui.timeline_bar",
    "ui.tutorial_overlay",
    "ui.model_setup_dialog",
    "ui.target_picker_dialog",
    "ui.relock_dialog",
    "ui.face_library_dialog",
    "ui.workers",
    "ui.main_window",
    "PySide6.QtMultimedia",
]

for pkg in ("av", "cv2", "PIL"):
    b, d, h = collect_all(pkg)
    binaries += b
    datas += d
    hiddenimports += h

# ONNXRuntime: collect CUDA + CPU providers while stripping TensorRT & unused toolkits
_ORT_SKIP = ("tensorrt", "transformers", "quantization", "tools", "datasets")
ort_b, ort_d, ort_h = collect_all("onnxruntime")
binaries += [item for item in ort_b if not any(k in str(item[0]).lower() for k in _ORT_SKIP)]
datas += [item for item in ort_d if not any(k in str(item[0]).lower() for k in _ORT_SKIP)]
hiddenimports += [m for m in ort_h if not any(k in m.lower() for k in _ORT_SKIP)]

# PyTorch + torchvision (collect_all ensures _C_stable.pyd / image_stable.pyd are bundled)
binaries += collect_dynamic_libs("torch")
tv_b, tv_d, tv_h = collect_all("torchvision")
binaries += tv_b
datas += tv_d
hiddenimports += tv_h

# Certifi Mozilla CA bundle for HTTPS model downloads & update checks
datas += collect_data_files("certifi")
hiddenimports += ["certifi"]

# Ultralytics + InsightFace + SciPy + minimal scikit-image (transform only; skip skimage/data)
datas += collect_data_files("ultralytics")
hiddenimports += collect_submodules("ultralytics")
datas += collect_data_files("insightface")
hiddenimports += collect_submodules("insightface")
datas += [item for item in collect_data_files("skimage") if "skimage/data" not in str(item[1]).replace("\\", "/").lower() and "skimage/data" not in str(item[0]).replace("\\", "/").lower()]
hiddenimports += ["skimage.transform", "skimage.transform._geometric", "skimage._shared"]
hiddenimports += collect_submodules("scipy.ndimage")

excludes = [
    # Unused Qt6 modules
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtDesigner",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtWebSockets",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtStateMachine",
    "PySide6.QtTextToSpeech",
    "PySide6.QtVirtualKeyboard",
    "PySide6.QtWebChannel",
    # Unused stdlib / heavy transitive bloat
    "tkinter",
    "_tkinter",
    "tcl",
    "tk",
    "matplotlib",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "sphinx",
    "polars",
    "_polars_runtime_32",
    "imageio_ffmpeg",
    "tzdata",
    "pandas",
    # Unused ONNXRuntime subpackages
    "onnxruntime.transformers",
    "onnxruntime.quantization",
    "onnxruntime.tools",
    "onnxruntime.datasets",
    # Unused SciPy subpackages (keep ndimage + linalg/sparse/spatial/special used by insightface/skimage)
    "scipy.optimize",
    "scipy.stats",
    "scipy.io",
    "scipy.fft",
    "scipy.interpolate",
    "scipy.signal",
    "scipy.integrate",
    "scipy.cluster",
    "scipy.odr",
    "scipy.datasets",
    # Unused scikit-image subpackages (keep transform + _shared)
    "skimage.data",
    "skimage.filters",
    "skimage.feature",
    "skimage.morphology",
    "skimage.restoration",
    "skimage.measure",
    "skimage.draw",
    "skimage.segmentation",
    "skimage.graph",
    "skimage.color",
    "skimage.exposure",
    "skimage.io",
    "skimage.metrics",
    "skimage.registration",
]

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

# Tier 1 guaranteed-safe binary/data pruning.
# Strictly KEEP: nvJitLink_130_0.dll, cudnn_engines_runtime_compiled64_9.dll, curand64_10.dll,
# and all torch_cuda.dll PE hard-linked imports (cublas*, cufft*, cusparse*, cusolver64_12, nvrtc64_130_0, cudnn64_9, torch_cpu, c10*, libiomp5md).
_DROP_EXACT_NAMES = {
    # OpenCV embedded FFmpeg (app uses PyAV + bin/ffmpeg.exe)
    "opencv_videoio_ffmpeg510_64.dll",
    # Unused Qt6 software GL & plugin-pulled QML/Quick/PDF libraries
    "opengl32sw.dll",
    "qtvirtualkeyboardplugin.dll",
    "qpdf.dll",
    "qt6quick.dll",
    "qt6qml.dll",
    "qt6qmlmodels.dll",
    "qt6pdf.dll",
    "qt6opengl.dll",
    # Tier 2A (empirically verified via frozen --verify-frozen-e2e)
    "cusolvermg64_12.dll",
    "nvperf_host.dll",
    "cudnn_adv64_9.dll",
    "nvrtc64_130_0.alt.dll",
    # Tier 2B (PySide6 private FFmpeg plugin -> windowsmediaplugin.dll; verified via WASAPI QAudioSink)
    "ffmpegmediaplugin.dll",
}
_DROP_PYSIDE_FFMPEG_DLLS = {
    "avcodec-63.dll",
    "avformat-63.dll",
    "avutil-61.dll",
    "swscale-10.dll",
    "swresample-7.dll",
}
_DROP_DIR_SUBSTRS = (
    "/pyside6/translations/",
    "/_polars_runtime",
    "/imageio_ffmpeg/",
    "/tzdata/",
    "/skimage/data/",
    "/onnxruntime/transformers/",
    "/onnxruntime/quantization/",
    "/onnxruntime/tools/",
    "/onnxruntime/datasets/",
    "/tests/",
    "/test/",
)
_DROP_SUFFIXES = (".h", ".hpp", ".cuh", ".lib", ".pdb")


def _keep_toc_entry(entry) -> bool:
    dest = str(entry[0]).replace("\\", "/").lower()
    src = str(entry[1]).replace("\\", "/").lower() if len(entry) > 1 else ""
    name = dest.rsplit("/", 1)[-1]
    if name in _DROP_EXACT_NAMES:
        return False
    if name.startswith("opencv_videoio_ffmpeg") and name.endswith(".dll"):
        return False
    if name in _DROP_PYSIDE_FFMPEG_DLLS and ("pyside6/" in dest or "pyside6/" in src):
        return False
    if name.endswith(_DROP_SUFFIXES):
        return False
    padded_dest = f"/{dest}"
    padded_src = f"/{src}"
    for sub in _DROP_DIR_SUBSTRS:
        if sub in padded_dest or sub in padded_src:
            return False
    return True


a.binaries = [e for e in a.binaries if _keep_toc_entry(e)]
a.datas = [e for e in a.datas if _keep_toc_entry(e)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AutoFancamStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "assets" / "app_icon.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=f"AutoFancamStudio_v{APP_VERSION}",
)
