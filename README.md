# AutoFancam Studio v3.2.0

[![Version](https://img.shields.io/badge/version-v3.2.0-3B82F6?style=flat-square)](https://github.com/maplensakura/AutoFancamStudio/releases)
[![License: AGPL-3.0](https://img.shields.io/badge/license-GNU%20AGPL--3.0-10B981?style=flat-square)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-6366F1?style=flat-square)](#system-requirements)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support-FFDD00?style=flat-square&logo=buy-me-a-coffee&logoColor=000000)](https://buymeacoffee.com/maplensakura)
[![Creator X](https://img.shields.io/badge/X-@maplensakura-000000?style=flat-square&logo=x&logoColor=white)](https://x.com/maplensakura)

**AI-powered local Windows desktop studio for concert & stage fancam production** — turning wide horizontal footage (4K60 / 10-bit / VFR) into rock-steady vertical or custom-aspect fancams with Dual-Lock AI tracking, Anti-LED Jumbotron protection, multi-segment waveform trimming, DaVinci-style color scopes & 33³ LUT grading, and ultra-fast GPU export.

> 🇹🇼/🇭🇰 [跳至繁體中文簡介](#繁體中文簡介)

---

## Preview / Screenshots

<!-- Replace the placeholders below with actual screenshots in docs/screenshots/ -->
| Main Studio Workspace & Timeline Pro | DaVinci Color Scopes & 33³ LUT Grading |
| :---: | :---: |
| *Screenshot Placeholder — Main Workspace (`docs/screenshots/workspace.png`)* | *Screenshot Placeholder — Vectorscope & Color Slice (`docs/screenshots/color_scopes.png`)* |

---

## v3.2.0 Key Highlights

- **🚀 32× Faster 4K60 Timeline Scrubbing & Full-GPU Short-GOP Preview Proxy**
  - **4-Tier Hardware Proxy Pipeline** (`NVDEC → scale_cuda → h264_nvenc` with short-GOP `-g 15 -bf 0` and safe CPU fallbacks) accelerates 4K60 720p proxy generation by **3.2×**.
  - **Background Coalescing `AsyncFrameScrubber` & RAM-Adaptive Frame LRU Cache** (256 MB / 512 MB / 1024 MB auto-sized) eliminate UI-thread seek stalls and slash 4K60 random scrub latency by **32×** (`~18 ms` uncached, `0 ms` cached).
  - **Zoom-Aware High-Res Settle**: Scrubbing while zoomed (`>1.5×`) stays silky smooth on the 720p short-GOP proxy and automatically fetches a crisp full-resolution source frame `150 ms` after release (WB eyedropper, Re-Lock, and export always use the full-resolution source).

- **🎯 Smart Converge Re-Lock, Two-Tier Warnings & Wide-Stage 1280p Tracking**
  - Combines **YOLO11n**, **InsightFace ArcFace**, and **MobileNetV3-Large + adaptive outfit-weighted Re-ID** with multi-angle selection and automatic negative-face mining.
  - **Adaptive 1280p Proxy Tracking & Three-State Crossing State Machine (`TRACKING / OCCLUDED_COAST / REACQUIRE`)**: Automatically upgrades wide-stage small-face footage to 1280p inference, protects confirmed targets during crossings, and runs post-crossing rapid face verification, Sibling Swap, and immediate yellow-alert impostor rechecks.
  - **Smart Converge Local-Bridge Re-Lock**: Re-tracking automatically early-stops and blends seamlessly as soon as it re-aligns (`IoU ≥ 0.70` + identity check) with healthy downstream tracking (with an optional force-to-end toggle).
  - **Right-Click Session Impostor Exclusion**: Exclude a mis-locked performer directly inside the Re-Lock dialog without corrupting the original `IdentityBank`, with reversible exclusion management.
  - **Two-Tier Yellow / Red Timeline Warnings**: Separates harmless auto-recovered micro-gaps (subtle yellow) from high-risk long gaps or impostor vetoes (bright red), with one-click Prev/Next Red marker navigation.

- **⚡ 126 fps 2K60 GPU Export & Smart Auto Export**
  - End-to-end CUDA rendering + NVENC hardware encoding (`H.264 8-bit`, `H.265 8-bit & 10-bit main10`, `ProRes 422 Proxy/LT/Standard`, `DNxHR SQ/HQ/HQX`, `AV1`).
  - Smart Auto Export analyzes source resolution, bit depth, and bitrate: 8-bit footage defaults to **2K QHD (`1440×2560`) H.264** for 100% X / Instagram / YouTube Shorts compatibility; 10-bit footage automatically selects **H.265 10-bit** to prevent stage lighting banding.
  - Preserves source color metadata (`Rec.709`, range, transfer) and uses lossless `-c:a copy` passthrough whenever compatible.

- **🛡️ Built-in Anti-LED Jumbotron Guard**
  - Automatically rejects false locks onto giant concert LED background screens via rolling geometry baselines (height/area jump rejection), same-frame dual-hit performer anchoring, and airborne elevation thresholds.

- **✂️ Timeline Pro, Audio Waveform & Smart Cut Advisor**
  - Background FFmpeg low-rate audio waveform overlay on the timeline for effortless beat/MC cut alignment.
  - DaVinci-style **1×–20× zoom & pan** (`Ctrl+Wheel`, `Middle-Drag` / `Shift+Wheel`, `Shift+Z`), direct segment-edge drag fine-tuning, `±0.10s` nudge controls, and `[I] / [O] / [S] / [Del]` shortcuts.
  - **Smart Cut Advisor** detects long target absences and suggests non-destructive splits.
  - 4 live-previewed transitions (**Hard Cut** with 20 ms anti-click micro-fade, **Cross Dissolve**, **Dip to Black**, **Dip to White**) plus **Merge** or **Batch Split** export modes.

- **🎨 DaVinci-Style Color Scopes, 7-Vector Color Slice & Unified 33³ LUT**
  - Live **RGB/Luma Histogram** and **Rec.709 YCbCr Vectorscope** (75%/100% rings, 6 primary targets, 123° Skin Tone I-Line) with draggable **Face Skin Scope ROI**.
  - Basic grading (with Whites/Blacks + 3×3/5×5 median WB eyedropper), **7-Vector Color Slice** (including neutral-guarded Skin Tone), `.cube` 3D LUT (`17³`/`33³`/`65³`) with intensity slider, and standalone **Color Profiles** (`presets/color/`).
  - Unified `33³` float32 LUT baking guarantees visual parity across Preview (NumPy/CUDA), GPU Export, and CPU FFmpeg `lut3d` — always graded before watermark compositing.

- **🎥 Kinematic Anti-Arm-Sway Stabilization, Vertical Stabilize Mode & Instant-Mute A/V Preview**
  - Upgraded **Smart Core** (continuous asymmetric arm-wave damping + face-dropout offset hold) and **Stationary Lock** with zero-phase velocity/acceleration kinematic clamping to eliminate sudden arm-wave and short-gap camera whips.
  - Dedicated **Vertical Stabilize Mode** (with full `rotate=90/270` Display Matrix support for smartphone vertical clips at Zoom `1.15×–1.25×`), **Vertical Lock**, and anti-breathing **Dynamic Auto Zoom** with zero-black-corner protection.
  - Low-latency 80 ms audio buffer with instant pause silence, plus one-click **720p Smooth Preview Proxy** for heavy 4K 10-bit 4:2:2 footage (while paused zoom, WB picking, and final export always use the full-resolution source).
  - **60-Step Global Undo/Redo** (`Ctrl+Z` / `Ctrl+Y`), PNG & custom font watermarks with ±1.5% center snap guides, **9:16 / 2:3 / 3:2 / 4:5 / 3:4 / 1:1 / 16:9 / Custom (Mod-2)** aspect ratios.

- **🌍 6-Step Interactive Spotlight Tour & 4-Language UI**
  - Built-in interactive onboarding walkthrough plus instant switching between **English**, **繁體中文**, **日本語**, and **한국어** with automatic OS locale detection on first launch.

---

## System Requirements

| Requirement | Recommended | Minimum (CPU Fallback) |
| :--- | :--- | :--- |
| **OS** | Windows 10 / 11 (64-bit) | Windows 10 (64-bit) |
| **GPU** | NVIDIA RTX 3060 or higher (FP16 acceleration; older GTX 16xx / Pascal GPUs supported in safe FP32 mode) | Any CPU (automatic safe CPU fallback) |
| **RAM** | 16 GB or higher (for 4K60 footage) | 8 GB |
| **Storage** | ~500 MB for AI models + workspace for exported videos | ~500 MB |

---

## Quick Start

### Option A: Windows Portable Release (Recommended for Users)

1. Download the latest `AutoFancamStudio_v3.2.0_Public` archive (`.zip` or `.7z.001/002`) from [GitHub Releases](https://github.com/maplensakura/AutoFancamStudio/releases).
2. **Extract the entire ZIP folder** before running (do not launch inside the Windows ZIP preview).
3. Double-click `AutoFancamStudio.exe`.
   - If Windows Defender SmartScreen appears on first launch, click **More info** → **Run anyway**.
4. **First-Launch AI Model Setup**: The built-in downloader automatically fetches required AI weights directly from their official upstream releases into the local `models/` folder (~310 MB total).

### Option B: Run from Source (Developers)

```powershell
# 1. Clone the repository
git clone https://github.com/maplensakura/AutoFancamStudio.git
cd AutoFancamStudio

# 2. Create a Python virtual environment (Python 3.11–3.14 recommended)
python -m venv .venv

# 3. Install PyTorch with CUDA (adjust index URL for your CUDA version)
.\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 4. Install dependencies
.\.venv\Scripts\pip.exe install -r requirements.txt

# 5. Launch AutoFancam Studio
.\.venv\Scripts\python.exe main.py
```

#### Useful Developer Commands
```powershell
# Run offline verification suites
.\.venv\Scripts\python.exe scripts/verify.py

# Run full end-to-end verification (including synthetic video & FFmpeg self-test)
.\.venv\Scripts\python.exe scripts/verify.py --full

# Build license-compliant public portable release (excludes models/)
.\.venv\Scripts\python.exe build_v1_portable.py --public-release

# Force CPU-only fallback mode
.\.venv\Scripts\python.exe main.py --force-cpu
```

---

## AI Models & Licensing

- **Source Code**: Licensed under the **GNU Affero General Public License v3.0 (GNU AGPL-3.0)** — see [LICENSE](LICENSE).
- **Third-Party Libraries & Models**: See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for complete notices covering Ultralytics YOLO (AGPL-3.0), FFmpeg (GPL), PySide6 (LGPL-3.0), PyTorch/TorchVision (BSD-3-Clause), OpenCV (Apache-2.0), PyAV (BSD-3-Clause), and ONNX Runtime (MIT).
- **InsightFace `buffalo_l` Notice**: The pretrained InsightFace models (`det_10g.onnx`, `w600k_r50.onnx`) are licensed by InsightFace **strictly for non-commercial research purposes**. They are never stored in this repository or bundled in public release packages; end-users download them directly from official InsightFace releases after explicit confirmation in the first-launch setup dialog.

---

## Support the Project

AutoFancam Studio is built and maintained independently by [@maplensakura](https://x.com/maplensakura).
If you enjoy this tool and it helps you with your fancams, please show lots of love and support to **Sakura** and **LE SSERAFIM**! 🌸✨

[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-maplensakura-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=000000)](https://buymeacoffee.com/maplensakura)

---

## 繁體中文簡介

**AutoFancam Studio v3.2.0** 是一款專為 Windows 打造的本機端 AI 自動直拍（Fancam）製作工作站，將 4K60／10-bit 橫向舞台錄影自動轉化為穩定流暢的直式或自訂比例影片，無需上傳雲端即可在本機完成剪輯、追蹤、調色、浮水印與高畫質匯出。

### 核心亮點
- **32× 4K60 非同步極速拖軸 ＋ 全 GPU 4 級硬體短 GOP 預覽代理**：4 級硬體管線（`NVDEC → scale_cuda → h264_nvenc`、`−g 15 −bf 0`）令 4K60 預覽代理生成提速 **3.2×**；結合背景非同步合併解碼器與 RAM 自適應 LRU 快取（256/512/1024 MB），4K60 時間軸拖曳延遲暴降 **32×**，放大檢視（`>1.5×`）拖動保持流暢並於放手 `150 ms` 後自動回讀高清原片。
- **Smart Converge 局部橋接重鎖 ＋ 右鍵非目標排斥 ＋ 兩級黃／紅警告分級**：Re-Lock 預設自動偵測與後方健康軌跡重疊（`IoU ≥ 0.70` 且身份一致）即早停無縫拼接（亦可勾選強制重追至段尾）；支援於重鎖畫布右鍵排斥錯鎖人物（可隨時清除還原，不污染原始樣本庫）；時間軸以低調淺黃／鮮紅區分無害短暫微縫隙與高風險紅位，並提供一鍵跳轉紅位。
- **遠近鏡自適應 1280p 追蹤 ＋ 三態交錯狀態機 ＋ 防 LED 誤鎖**：整合 YOLO11n、ArcFace 人臉辨識與自適應服裝權重 Re-ID；偵測到全景遠鏡小臉時自動升級至 1280p 推論，搭配 `TRACKING / OCCLUDED_COAST / REACQUIRE` 三態交錯保護、交錯後快速複核＆Sibling Swap、黃燈即時複核排程與 **Anti-LED 大螢幕防誤鎖**。
- **防揮手抽動物理限幅 ＋ 直片防手震模式 ＋ 預覽聲畫同步**：升級 Smart Core 單邊揮手抑制與 Stationary Lock 零相位速度／加速度物理限幅，根治大幅揮手及短縫隙鏡頭抽動；內建原生直片與手機 `rotate=90/270` 直片防手震模式、動態 Auto Zoom 及 80ms 低延遲即時靜音預覽。
- **126 fps 2K60 GPU 極速匯出與智慧推薦**：支援 H.264 / H.265（8-bit 及 10-bit `main10`）、ProRes 422、DNxHR 與 AV1；自動依原片位深推薦 2K H.264（8-bit 社群通用）或 H.265 10-bit（防止舞台燈光色帶），保留色彩中繼資料並支援無損音訊直通（`-c:a copy`）。
- **Timeline Pro 音訊聲浪剪輯與智能分段**：提供 1×–20× DaVinci 風格時間軸縮放平移、背景聲浪圖、段落邊界拖拉微調、Smart Cut 長離場剪輯建議、4 種實時轉場及合併／批次獨立匯出。
- **DaVinci 等級調色示波器與統一 33³ 3D LUT**：具備 RGB 直方圖、Rec.709 矢量示波器、臉部局部 Skin ROI、7 向量分色、`.cube` 3D LUT 與獨立調色預設集，確保預覽與匯出色彩一致。
- **建議硬體與自動降級**：建議使用 **NVIDIA RTX 3060 或以上**顯示卡以獲得完整 FP16 加速；完整相容 GTX 16xx 等舊顯示卡（自動啟用 FP32 安全模式），無獨顯亦可自動回退 CPU 安全執行。
- **6 步互動聚光燈教學與四語介面**：首次啟動自動偵測系統語系，支援繁體中文、English、日本語與 한국어即時切換；內建 720p 流暢預覽代理與 60 步全域復原／重做。

### 快速開始
1. **免安裝公開版（推薦）**：前往 Releases 下載 `AutoFancamStudio_v3.2.0_Public` 壓縮檔，**完整解壓縮**後執行 `AutoFancamStudio.exe`。首次啟動時內建下載視窗將引導您從官方上游直接下載必要 AI 模型至 `models/` 資料夾。
2. **源碼執行**：建立 Python 虛擬環境、安裝對應 CUDA 版本 PyTorch 與 `requirements.txt` 後，執行 `.\.venv\Scripts\python.exe main.py`。

### 授權與聲明
本專案採用 **GNU AGPL-3.0** 開源授權；InsightFace `buffalo_l` 預訓練模型僅限非商業研究用途，不隨公開版本打包。詳見 [LICENSE](LICENSE) 與 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。

### 支持與致謝

AutoFancam Studio 由 [@maplensakura](https://x.com/maplensakura) 獨立開發與維護。
如果你也喜歡這個工具、覺得它幫到你的話，就請多多支持 **Sakura（宮脇咲良）** 和 **LE SSERAFIM** 吧！🌸✨

[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-maplensakura-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=000000)](https://buymeacoffee.com/maplensakura)
