# AutoFancam Studio (Desktop GUI + Core Engine)

Local Windows/Desktop Python application for automated AI subject-tracking, reframing, color-grading, watermarking, and high-quality video export — converting horizontal videos (e.g., 16:9) into vertical or custom aspect-ratio fancams (9:16, 4:5, 1:1, 3:4).

---

## Launching the Desktop GUI (`main.py`)

```powershell
.\.venv\Scripts\python.exe main.py
```
Optionally open a video immediately on launch:
```powershell
.\.venv\Scripts\python.exe main.py --video "path\to\input.mp4"
```

### GUI Features (`ui/`)
- `ui/main_window.py`: Top bar (Drag-and-drop / Open Video, Aspect Ratio + `1080p`/`Native 4K Crop`/`2K`/`4K UHD`/Custom resolutions, Save/Load JSON Preset, Export with progress & ETA), proxy scrubbing/playback, keyboard shortcuts (`Space`, `Left`/`Right`).
- `ui/target_picker_dialog.py`: Step-guided multi-frame target picker (`QThread` extraction + tracking, click-to-select green highlight, auto negative face mining).
- `ui/preview_canvas.py`: Real-time proxy preview (`core.transform` + `core.color_grade` + `core.watermark`), Rule-of-Thirds & Safe Zone overlays, interactive White Balance Eyedropper (samples ungraded frame with >245 clipping toast), press-and-hold Before/After compare, and direct watermark dragging.
- `ui/inspector_panel.py`: Tabbed Framing (Zoom, -15°..+15° Rotation, Headroom, One-Euro smoothness, Deadzone), Color (WB Eyedropper + Temperature/Tint/Exposure/Contrast/Highlights/Shadows/Saturation/Vibrance), and Watermark (PNG alpha logo, custom text, scale, opacity, 4-corner alignment).
- `ui/timeline_bar.py` & `ui/relock_dialog.py`: Scrubbable timeline with red occlusion markers (`Prev Issue` / `Next Issue`) and `Re-Lock Target Here` segment repair.

---

## Architecture (`core/`)

- `core/env_check.py`: Environment discovery for FFmpeg/FFprobe (PATH, WinGet `Gyan.FFmpeg`, `imageio-ffmpeg` fallback), NVENC hardware probe, CUDA PyTorch, and ONNXRuntime providers.
- `core/video_io.py`: VFR-safe video decoding via **PyAV** with accurate float PTS timestamps, display rotation handling, and source color metadata extraction (`primaries`, `trc`, `colorspace`, `color_range`).
- `core/reid.py`: Appearance Re-ID engine combining a self-contained **OSNet** backbone / pretrained `MobileNetV3-Large` deep feature extractor with a 3-stripe anatomical clothing color descriptor (HSV + Lab histograms).
- `core/sampler.py`: Extracts `N` evenly spaced keyframes (default 12, configurable 5–20) with **YOLO** person detection and builds a multi-angle `IdentityBank` (front, side, back) + visual contact sheet export.
- `core/tracker.py`: **Dual-Lock Anti-Occlusion Tracking Engine**:
  - Downscaled proxy AI analysis mapped back to full source resolution.
  - Fuses **InsightFace (ArcFace)** + **YOLO** + **Appearance Re-ID** with impostor vetoing.
  - Occlusion handling (`occluded` flagging, smoothstep/Hermite bridging across occlusion gaps without snapping to crossing distractors, and `WarningMarker` timestamps for UI review).
  - Radial deadzone + PTS-aware **One-Euro Filter** camera smoothing.
- `core/transform.py`: Single-pass sub-pixel `cv2.warpAffine` transform combining tracking center, headroom offset, zoom, rotation, and output resolution with dynamic edge protection (zero black corners).
- `core/color_grade.py`: Unified `float32` color grading engine shared by preview and export, featuring a luminance-preserving 5x5 **White Balance Eyedropper** (with `>245` clipping warning) mapped to Temperature/Tint sliders, plus Exposure, Contrast, Highlights, Shadows, Saturation, and Vibrance (NumPy + optional PyTorch CUDA acceleration).
- `core/watermark.py`: PNG alpha logo & TrueType text watermark compositor with scale, opacity, corner/custom positioning, and JSON preset save/load.
- `core/exporter.py`: FFmpeg subprocess pipe exporter (`yuv420p` H.265 via `hevc_nvenc` CQ 15 with `libx265` CRF 15 fallback, and `prores_ks` ProRes 422), lossless original audio muxing (`-c:a copy`), source color metadata preservation, and VFR-to-CFR timestamp alignment.

---

## Environment Setup (Windows)

Verified on **Windows x64** with **Python 3.14.2**, **NVIDIA RTX 3060**, and **Gyan.FFmpeg 9.1**.

1. **Install FFmpeg** (includes `hevc_nvenc`, `libx265`, `prores_ks`):
   ```powershell
   winget install --id Gyan.FFmpeg --exact --source winget --accept-source-agreements --accept-package-agreements
   ```
   *(Open a new terminal or let `core/env_check.py` auto-locate the WinGet package binary.)*

2. **Create `.venv` and install CUDA dependencies**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pip uninstall -y onnxruntime
   .\.venv\Scripts\python.exe -m pip install onnxruntime-gpu
   ```

---

## Running `test_pipeline.py`

### 1. Automated End-to-End Self-Test (Synthetic 16:9 Video + Audio)
```powershell
.\.venv\Scripts\python.exe test_pipeline.py --self-test
```

### 2. Run on a Real Video
Interactive target selection (extracts keyframes, saves a contact sheet, and prompts for `sample_idx:det_id` pairs):
```powershell
.\.venv\Scripts\python.exe test_pipeline.py --video "path\to\input.mp4" --output "output_9x16.mp4" --aspect 9:16
```

Non-interactive selection with grading, rotation, white-balance eyedropper, and watermark:
```powershell
.\.venv\Scripts\python.exe test_pipeline.py `
  --video "path\to\input.mp4" `
  --output "output_9x16.mp4" `
  --samples 12 `
  --select "0:0,4:0,9:1" `
  --aspect 9:16 `
  --zoom 1.15 `
  --rotate 3.5 `
  --headroom-y 0.12 `
  --wb-pick 960,540 `
  --exposure 0.25 `
  --contrast 10 `
  --vibrance 15 `
  --watermark-text "@AutoFancam" `
  --detect-stride 3 `
  --face-device auto `
  --preset hevc_near_lossless
```
