# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir --windowed spec for AutoFancam Studio v3.4.0."""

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
from scripts.generate_splash import SPLASH_TEXT_POS, generate_splash_image

SPLASH_PNG = ROOT / "assets" / "splash.png"
generate_splash_image(
    output_path=SPLASH_PNG,
    app_name=APP_NAME,
    version=APP_VERSION,
    icon_path=ROOT / "assets" / "app_icon.ico",
)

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
    "ui.preset_io",
    "ui.undo_manager",
    "ui.preview_canvas",
    "ui.inspector_panel",
    "ui.timeline_bar",
    "ui.tutorial_overlay",
    "ui.model_setup_dialog",
    "ui.target_picker_dialog",
    "ui.relock_dialog",
    "ui.workers",
    "ui.main_window",
    "PySide6.QtMultimedia",
]

for pkg in ("av", "cv2", "PIL"):
    b, d, h = collect_all(pkg)
    binaries += b
    datas += d
    hiddenimports += h

# ONNXRuntime: collect CUDA + CPU providers while stripping TensorRT binaries
ort_b, ort_d, ort_h = collect_all("onnxruntime")
binaries += [item for item in ort_b if "tensorrt" not in str(item[0]).lower()]
datas += [item for item in ort_d if "tensorrt" not in str(item[0]).lower()]
hiddenimports += [m for m in ort_h if "tensorrt" not in m.lower()]

# PyTorch + torchvision (collect_all ensures _C_stable.pyd / image_stable.pyd are bundled)
binaries += collect_dynamic_libs("torch")
tv_b, tv_d, tv_h = collect_all("torchvision")
binaries += tv_b
datas += tv_d
hiddenimports += tv_h

# Ultralytics + InsightFace + SciPy + scikit-image
datas += collect_data_files("ultralytics")
hiddenimports += collect_submodules("ultralytics")
datas += collect_data_files("insightface")
hiddenimports += collect_submodules("insightface")
datas += collect_data_files("skimage")
hiddenimports += collect_submodules("skimage.transform")
hiddenimports += collect_submodules("scipy.ndimage")

excludes = [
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
    "tkinter",
    "matplotlib",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "sphinx",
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

pyz = PYZ(a.pure)

splash = Splash(
    str(SPLASH_PNG),
    binaries=a.binaries,
    datas=a.datas,
    text_pos=SPLASH_TEXT_POS,
    text_size=10,
    text_font="Segoe UI",
    text_color="#CBD5E1",
    text_default=f"Starting {APP_NAME}...",
    always_on_top=True,
)

exe = EXE(
    pyz,
    a.scripts,
    splash,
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
    splash.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="AutoFancamStudio_v3.4.0",
)
