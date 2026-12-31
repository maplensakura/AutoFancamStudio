# AutoFancam Studio v1.0.0

[![Version](https://img.shields.io/badge/version-v1.0.0-3B82F6?style=flat-square)](https://github.com/maplensakura/AutoFancamStudio/releases)
[![License: AGPL-3.0](https://img.shields.io/badge/license-GNU%20AGPL--3.0-10B981?style=flat-square)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-6366F1?style=flat-square)](#system-requirements)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support-FFDD00?style=flat-square&logo=buy-me-a-coffee&logoColor=000000)](https://buymeacoffee.com/maplensakura)
[![Creator X](https://img.shields.io/badge/X-@maplensakura-000000?style=flat-square&logo=x&logoColor=white)](https://x.com/maplensakura)

**100% free, open-source (`GNU AGPL-3.0`) local Windows AI desktop studio for K-pop concert and stage fancam production.** Turn wide 4K60 / 10-bit / HDR10 / HLG / VFR footage into steady vertical or custom-aspect fancams completely offline — with Dual-Lock AI tracking, pure-CPU offline bidirectional tracklet stitching, optional offline Face DB, Vulkan `libplacebo` HDR→SDR preview proxies, DaVinci-style color scopes, and NVIDIA NVENC hardware export.

## Key Features

- **100% Free, Open-Source & Offline Portable (`Windows x64`)**: Standalone no-install portable package (`--onedir`). First launch automatically downloads AI model weights from official upstream releases with dual-fallback HTTPS verification (`certifi` Mozilla CA bundle with automatic OS certificate-store fallback). Zero cloud uploads — runs fully offline after setup.
- **K-Pop Stage AI Tracking Pipeline**: Combines **YOLO11n** person detection, **MobileNetV3-Large** + **4-Stripe Lab-L Luminance / HSV / Lab-ab** clothing Re-ID (resilient to harsh stage color washes), and **InsightFace ArcFace** face recognition. Includes adaptive 1280p wide-stage proxy tracking, three-state crossing state machine (`TRACKING / OCCLUDED_COAST / REACQUIRE`), post-crossing verification & Sibling Swap, and Anti-LED jumbotron rejection.
- **Pure-CPU Offline Bidirectional Tracklet Stitching**: Runs strictly in RAM after Pass 1 AI inference (`core/tracklet_stitcher.py`, **zero extra GPU calls / zero extra VRAM**). Splits raw tracklets at crossing/scale boundaries, propagates verified appearance bidirectionally, and solves a global DAG/Viterbi path to eliminate one-way drift and bridge occlusions.
- **Timeline Confidence Ribbon, `?` Badges & Bidirectional Local Re-Lock**: Visualizes high-confidence locks with a green timeline ribbon and surfaces uncertain spans as clickable **`?`** badges (`Alt+Left` / `Alt+Right` quick jump). Perform bidirectional local Re-Lock from any frame to fix swaps without re-running full-video tracking (`ManualAnchor` persisted in `.afproj`).
- **Optional Offline Face DB (`core/face_db.py`)**: Completely optional (zero-pick auto-start supported; default workflow needs zero setup). Drag and drop `.jpg / .jpeg / .jfif / .png / .webp / .bmp` photos to register members with `<10%` background-face filtering and same-group teammate **Impostor Margin** rejection. Strictly dual-track isolated from Body/Clothing Re-ID to prevent outfit-change contamination. Stores **only 512-d float32 embeddings and 128×128 avatar thumbnails** — never original full-resolution photos.
- **Cinema-Grade Stabilization & Non-Destructive Editing**: Smooth **One-Euro** filtering, **Stationary Lock** kinematic clamping, **Vertical Stabilize Mode** (`rotate=90/270` supported), Smart Core anti-arm-sway damping, and anti-breathing Dynamic Auto Zoom. Non-destructive multi-segment trimming (`I / O / S / Del`), segment-aware target picking, background waveform, 1×–20× zoom/pan, Smart Cut Advisor, and 4 live transitions.
- **`<70 ms` PyAV Playback & Vulkan `libplacebo` HDR→SDR Proxy**: Resident PyAV container pool + pre-warmed `QAudioSink` (`<70 ms` hot start, `±10 ms` WASAPI A/V sync, ~0 ms stop tail). Supports **4K60 10-bit HDR10 (PQ) & HLG** with **`3×–4×` faster** Vulkan `libplacebo` GPU tone-mapped preview proxies (static-peak Hable parity across Preview, Proxy, Tracking, and Export). Instant **`[ Source | Output ]`** (`F3`) toggle, RGB/Luma Histogram, Rec.709 Vectorscope with draggable Skin ROI, 7-Vector Color Slice, `33³` `.cube` LUT grading, PNG/custom-font watermarks, real-time audio scrubbing (`🎧`), and post-watermark Intro/Outro A/V black fades.
- **`.afproj` Fast Project Save/Load & Hardware Export**: Atomic gzip JSON archives (`schema_version=1`, zero `pickle`, zero Qt, **`<0.1 s` reopen** for 18k frames) preserve trajectories, `IdentityBank`, `ManualAnchor`, trims, grading, watermarks, and UI state. Hardware **NVIDIA NVENC** export (H.265 10-bit / H.264, plus ProRes 422, DNxHR, AV1 — 10 codecs total) with automatic **GTX 16xx / Pascal FP32 & NaN fallback** and lossless `-c:a copy` when compatible.
- **Native Dark Polish & 4-Language UI**: Custom **`0.4 s` native PySide6 dark splash screen** (`ui/splash_screen.py`), Windows single-instance mutex, 5-column Menu Bar (`File / Edit / View / Tools / Help`), 6 persistent View toggles, 60-step global Undo/Redo, background GitHub update checker, and full **4-language parity** (`670` UI strings, `166` tooltips across **繁體中文 / English / 日本語 / 한국어**).

## System Requirements

| Component | Recommended | Minimum (CPU Fallback) |
| :--- | :--- | :--- |
| **OS** | Windows 10 / 11 (64-bit) | Windows 10 (64-bit) |
| **GPU** | NVIDIA RTX 3060 12GB+ (FP16; GTX 16xx / Pascal supported in safe FP32 mode) | Any CPU (automatic CPU fallback) |
| **RAM** | 16 GB+ (for 4K60 footage) | 8 GB |
| **Storage** | ~500 MB for AI models + export workspace | ~500 MB |

## Quick Start

> **Early Public Release Notice / 早期公開版本提示**
>
> `v1.0.0` is the first public release and has so far been tested on a limited set of Windows + NVIDIA hardware configurations. Please keep a backup of your original footage before processing. If you encounter any bugs or compatibility issues, please report them via [GitHub Issues](https://github.com/maplensakura/AutoFancamStudio/issues).
>
> `v1.0.0` 為首個公開版本，目前僅在少數 Windows + NVIDIA 硬體環境完成實測，建議處理前保留原片備份；若遇到任何錯誤或相容性問題，歡迎透過 [GitHub Issues](https://github.com/maplensakura/AutoFancamStudio/issues) 回報。

### Option A: Windows Portable Release

1. Download `AutoFancamStudio_v1.0.0_Public` from [GitHub Releases](https://github.com/maplensakura/AutoFancamStudio/releases).
2. Extract the entire archive before running (do not launch inside ZIP preview).
3. Run `AutoFancamStudio.exe`. If SmartScreen appears, click **More info** → **Run anyway**.
4. Complete the first-launch AI model download prompt (downloads weights directly from official upstream releases into `models/`).

### Option B: Run from Source

```powershell
git clone https://github.com/maplensakura/AutoFancamStudio.git
cd AutoFancamStudio
python -m venv .venv
.\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Developer commands:

```powershell
.\.venv\Scripts\python.exe scripts/verify.py         # Offline suites (24/24)
.\.venv\Scripts\python.exe scripts/verify.py --full  # Offline suites + E2E self-test
.\.venv\Scripts\python.exe build_v1_portable.py --public-release
.\.venv\Scripts\python.exe main.py --force-cpu
```

## Licensing & AI Models

- **Source Code**: **GNU Affero General Public License v3.0 (GNU AGPL-3.0)** — see [LICENSE](LICENSE).
- **Third-Party Notices**: See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for Ultralytics YOLO (AGPL-3.0), FFmpeg (GPL), PySide6 (LGPL-3.0), PyTorch/TorchVision (BSD-3-Clause), OpenCV (Apache-2.0), PyAV (BSD-3-Clause), and ONNX Runtime (MIT).
- **InsightFace `buffalo_l` Models**: Pretrained weights (`det_10g.onnx`, `w600k_r50.onnx`) are licensed **strictly for non-commercial research purposes**. They are never stored in this repository or bundled in public releases; end-users download them directly from official InsightFace releases after explicit confirmation in the first-launch dialog.

## Support

Built and maintained by [@maplensakura](https://x.com/maplensakura). If this tool helps your fancams, please support **Sakura** and **LE SSERAFIM**.

[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-maplensakura-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=000000)](https://buymeacoffee.com/maplensakura)

## Disclaimer / 免責聲明

- **Independent Open-Source Tool**: AutoFancam Studio is an independent open-source project. It is not affiliated with, endorsed by, or sponsored by any artist, group, or entertainment agency, and it does not include any copyrighted video or image assets.
  - 本工具為獨立開源工具，不隸屬任何藝人、團體或經紀公司，亦不附帶任何受版權保護的影片或圖片素材。
- **User Responsibility**: Users are solely responsible for all videos, photos, and optional Face DB reference materials processed with this tool, including compliance with applicable copyright laws, venue recording policies, portrait rights, and local privacy or biometric data regulations.
  - 用戶須自行承擔使用本工具處理的影片、相片及 Face DB 參考資料之責任，包括遵守版權法、場地拍攝規定、肖像權及當地私隱／生物特徵相關法規。
- **No Warranty (AS IS)**: In accordance with the **GNU AGPL-3.0** license, this software is provided **"AS IS"**, without warranty of any kind, express or implied. See [LICENSE](LICENSE) for full terms.
  - 依 **GNU AGPL-3.0** 條款按「現狀（AS IS）」提供，不附任何明示或默示擔保。完整條款請參閱 [LICENSE](LICENSE)。
