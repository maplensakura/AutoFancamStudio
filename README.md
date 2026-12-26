# AutoFancam Studio v3.4.0

[![Version](https://img.shields.io/badge/version-v3.4.0-3B82F6?style=flat-square)](https://github.com/maplensakura/AutoFancamStudio/releases)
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

## v3.4.0 Key Highlights

- **💾 `.afproj` Project Save / Load & 0-Second Reopen (Zero Re-Tracking)**
  - Save and reopen your complete studio workspace (`Ctrl+O` / `Ctrl+S` / `Ctrl+Shift+S`, Recent 10 Projects menu, drag-and-drop, or double-click `.afproj`) in a compact, atomically written gzip JSON archive (zero `pickle`).
  - Preserves source video fingerprints, full per-frame tracking trajectories, float32 `IdentityBank` & session impostor exclusions (ready for instant Re-Lock with **0-second re-tracking**), multi-segment trims, HDR→SDR, color grading, watermarks, export presets, and UI state.
  - Includes automatic relative-path resolution & **Relink** dialog (with resolution/duration mismatch protection), title-bar dirty `*` indicator, and unsaved-changes guard on close or switch.

- **🖥️ Standard 5-Column Menu Bar, 6 View Toggles, One-Click Output Reveal, Auto Update Check & Native Splash**
  - Clean desktop **File / Edit / View / Tools / Help** menu bar with decluttered Top Bar & Preview Toolbar, `F1` Keyboard Shortcuts overview, and **6 persistent checkable View toggles** (Right Inspector `F2`, Color Scopes, Tracking Status & Crop Overlay, Rule of Thirds `Ctrl+G`, Social Safe Area, and Timeline Waveform).
  - **One-Click Open Output Folder**: Instantly reveal exported files in Windows Explorer from the Top Bar button next to Export, completion dialog, status bar link, File menu, or the `[Export]` tab's Recent Output card.
  - **GitHub Update Checker**: Non-blocking background check on startup (plus `Help → Check for Updates...` and clickable status-bar version badge) with release notes preview and a reminder to keep your `models/` folder when upgrading.
  - **0.2 s Native PyInstaller Splash Screen & Single-Instance Lock**: Instant dark-studio splash with live loading status and Windows Named Mutex protection that focuses the existing window on accidental double-launch.

- **👁️ Smart Source ↔ Output Preview Toggle (`F3`)**
  - Segmented `[ Source | Output ]` switch in the Preview Toolbar (synced with `View → Full-Frame Source Preview` and `F3`): defaults to full-frame **Source** on video load, automatically switches to **Output** once tracking finishes or framing/stabilization parameters are adjusted.
  - Source mode keeps full HDR→SDR, `33³` LUT grading, Before/After compare, accurate full-frame WB eyedropper, zoom/pan, transitions, and Intro/Outro fades, while cleanly overlaying the rotated output crop frame & target tracking box via vector QPainter.

- **⚡ `<70 ms` Resident PyAV Instant Playback, 3×–4× Vulkan `libplacebo` HDR Proxy & 15 s Chunked Pause-Without-Reset**
  - **Resident PyAV Proxy Playback (`<70 ms` hot play)**: Proxy `.mp4` files now mux lightweight AAC audio (`-c:a copy` when compatible) and stream through a resident PyAV container pool + pre-warmed reusable `QAudioSink`, slashing play latency by **20×–40×** (`36.5–68.9 ms` hot start) while maintaining **`±10 ms` WASAPI A/V sync**, smooth 60 fps playback across chunk boundaries, and **`0.0 ms` zero-tail** instant pause.
  - **Vulkan `libplacebo` 3×–4× HDR Proxy Acceleration**: 10-bit PQ/HLG proxy generation upgrades to multi-threaded CPU decode + Vulkan `libplacebo` GPU scaling & static-peak Hable GLSL shader → `h264_nvenc` (`3.1×–4.0×` faster with **7.8× better HLG color accuracy**, matching final GPU export).
  - **15 s Chunked Proxies & Zero-Reset True Pause**: Long segments (`>20 s`) auto-split into `~15 s` chunks (2-way parallel on Vulkan + 8+ core CPUs) so the first chunk becomes playable in ~25 s; pressing Play freezes background encoding in **`<1 ms`** via Windows `NtSuspendProcess` without losing progress and resumes seamlessly `800 ms` after pause.

- **🌈 Auto HDR → SDR (BT.709) Tone-Mapping Across All 4 Paths**
  - Automatically detects **10-bit HDR10 (PQ)** and **HLG** smartphone/camera fancam footage and applies flicker-free, static-peak Hable tone-mapping (`1D-Shaper → BT.2020→BT.709 → Hable → BT.1886`) with CUDA/CPU parity across **Preview**, **720p Proxy**, **AI Tracking**, and **Final Export** (tagged cleanly as `bt709`), while keeping standard SDR sources at 0% overhead.
  - One-click **`HDR → SDR`** toggle badge in the Preview toolbar (auto-hidden on SDR clips) synced with Export, proxy bypass, and 60-step Undo/Redo.

- **🎬 Independent Intro / Outro Fade-In & Fade-Out (Post-Watermark A/V Master Fade)**
  - Dedicated Intro Fade-In and Outro Fade-Out controls (`0.10–5.00 s` with `0.5s` / `1.0s` quick presets) fade **video, watermark, and audio together** cleanly to/from pure black — fully independent from inter-segment transitions, working seamlessly on single clips, Merge mode, and per-clip Batch Split (preserving lossless `-c:a copy` when off).

- **⚡ Zero-Freeze Cold Start, Async Playback & ±10 ms A/V Sync**
  - Background PTS pre-demuxing and 6-frame cold-start warmup (instantly preempted by user scrubbing) plus non-blocking async playback start (`<1 ms` UI thread return) and async stop cleanup (`<10 ms` stop latency, zero audio tail).
  - Fixed PySide6 6.12 `QtAudio.State` audio-master tracking with WASAPI output latency compensation for **`±10 ms` A/V sync accuracy** across both direct and proxy playback, paired with CUDA-scaled HDR preview streaming to prevent 4K60 HDR slow-mo.

- **🎞️ Segment-Aware Smart Auto Background Proxy (±2.5 s Buffer)**
  - Automatic silent 720p short-GOP background proxy generation for heavy footage (**4K60**, **>80 Mbps**, **4K 10-bit 4:2:2**, and **4K 10-bit HDR**), toggleable via right-click menu with `QSettings` persistence.
  - When trimmed (`<80%` duration), automatically builds **kept-segment range proxies** (`±2.5 s` padding per kept segment) at low background priority, yielding immediately during playback, AI Tracking, or Export and resuming smoothly when paused.

- **✂️ Non-Destructive Segment Delete, Keep-Range 12-Frame Picking, `▶ Start`/`▶ End` & Audio Scrubbing**
  - Each segment card in the Trim tab includes a non-destructive delete button (`✕`, disabled on the last/only enabled segment) with full `Ctrl+Z` Undo/Redo and one-click Reset to Full Video.
  - 12-frame Pick Target extraction, per-tile `↻` Refresh, and AI Tracking strictly stay within active kept segment boundaries (proportional across multiple kept segments, skipping deleted/disabled spans).
  - **Real-Time Audio Scrubbing** (`🎧` toolbar toggle, persistent) plays anti-pop micro-audio snippets during timeline/edge drags and directional `±0.1s` start/end nudges; **`▶ Start` / `▶ End` 2.5 s preview buttons** audition segment boundaries with live Intro/Outro A/V fades.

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
  - `±10 ms` A/V-synced low-latency audio playback with instant zero-tail pause silence, plus one-click **720p Smooth Preview Proxy** for heavy 4K 10-bit 4:2:2 / HDR footage (while paused zoom, WB picking, and final export always use the full-resolution source).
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

1. Download the latest `AutoFancamStudio_v3.4.0_Public` archive (`.zip` or `.7z.001/002`) from [GitHub Releases](https://github.com/maplensakura/AutoFancamStudio/releases).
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

**AutoFancam Studio v3.4.0** 是一款專為 Windows 打造的本機端 AI 自動直拍（Fancam）製作工作站，將 4K60／10-bit HDR 橫向舞台錄影自動轉化為穩定流暢的直式或自訂比例影片，無需上傳雲端即可在本機完成專案存取、剪輯、追蹤、HDR→SDR 映射、調色、浮水印與高畫質匯出。

### 核心亮點
- **`.afproj` 專案檔儲存與載入（0 秒免重追）**：支援 `Ctrl+O` / `Ctrl+S` / `Ctrl+Shift+S`、最近 10 筆專案、拖放與雙擊開啟；以原子寫入壓縮 JSON 完整保存原片路徑指紋、追蹤軌跡、float32 `IdentityBank` 與非目標排斥清單（重開 0 秒免重追且立即可 Re-Lock）、多段剪輯、調色、HDR→SDR、浮水印、匯出與介面狀態；內建原片移位 Relink 防錯片核對、標題列未儲存 `*` 標記與防誤關提醒。
- **標準 5 欄 Menu Bar、6 項檢視開關、一鍵開輸出資料夾與 GitHub 檢查更新**：新增 `檔案 / 編輯 / 檢視 / 工具 / 說明` 5 欄選單列與去重精簡工具列，支援 `F1` 快捷鍵表與 6 項可記憶檢視開關（右側面板 `F2`、示波器、追蹤框、九宮格 `Ctrl+G`、安全區、聲浪圖）；匯出完成後可於 Top Bar、彈窗、狀態列、`檔案` 選單及 `[匯出設定]` 卡片一鍵反白開啟成品；支援背景與手動檢查 GitHub 最新版本（提醒保留 `models/`）。
- **預覽「原片 ↔ 成片」智能切換（`F3`）與 0.2 秒原生 Splash 啟動畫面**：工具列 `[ 原片 | 成片 ]` 切換載入預設原片、追蹤完成或調整構圖自動切至成片；原片模式完整保留 HDR→SDR、33³ LUT 調色、B/A 對比與白平衡滴管並向量疊加成片裁切框與追蹤框；新增 0.2 秒 PyInstaller 原生啟動畫面與 Windows 防雙開單實例鎖。
- **`<70 ms` 常駐 PyAV 秒播 ＋ Vulkan `libplacebo` 3×–4× HDR Proxy ＋ 15s 分塊暫停不歸零**：Proxy 內封 AAC 音訊並以常駐 PyAV 容器池＋預熱 `QAudioSink` 實現 **`<70 ms` 熱態秒播（提速 20×–40×）**、跨塊 60 fps、`±10 ms` 聲畫同步與 `0.0 ms` 零尾音；HDR Proxy 升級 Vulkan `libplacebo` GPU 縮放與靜態峰值 Hable GLSL Shader 提速 **3×–4×** 且 HLG 色準提升 **7.8×**；長段自動切 `~15 s` 短塊 2 路並行並以 Windows `NtSuspendProcess`（`<1 ms`）在播片時凍結進度絕不歸零、停片 `800 ms` 後無縫續跑。
- **自動 HDR → SDR（BT.709）四路徑一致色調映射**：自動偵測 10-bit HDR10（PQ）與 HLG 飯拍片源，以靜態峰值 Hable 色調映射（CUDA/CPU 一致、無動態亮度呼吸）貫通即時預覽、720p 代理、AI 追蹤與最終匯出（寫入標準 BT.709 標籤），普通 SDR 零開銷；預覽工具列附可點按 `HDR → SDR` 徽章並支援 Undo/Redo。
- **獨立片頭淡入 / 片尾淡出（Post-Watermark 影音黑場淡入淡出）**：獨立於段落過渡效果，提供 `0.10–5.00s` 及 `0.5s` / `1.0s` 快捷設定，於浮水印合成後將畫面、浮水印與音訊同步淡入／淡出純黑（支援單段、Merge 合併與 Batch Split 逐段獨立套用；關閉時維持無損 `-c:a copy`）。
- **0 Freeze 冷啟動、非同步播片與 ±10 ms 精準聲畫同步**：載入影片後背景預解 PTS 時間表與首 6 幀畫面、按播放非同步啟動零阻塞（`<1 ms` UI 返回）、按停非同步回收免卡頓且零尾音；修復 PySide6 6.12 `QtAudio.State` 音訊主時鐘並補償 WASAPI 輸出緩衝延遲，實現全片與代理實測 **`±10 ms` 精準聲畫同步**，並以顯存縮放與過期跳幀杜絕 4K60 HDR 直播慢動作。
- **保留段落區間 Proxy（±2.5s 緩衝）與重型片源 Auto Proxy**：針對 4K60、>80 Mbps、4K 10-bit 4:2:2 與 4K 10-bit HDR 自動背景生成 720p 短 GOP 代理；剪段覆蓋率 `<80%` 時自動僅為保留段落（前後各加 `±2.5 s` 緩衝）建立區間代理，並以低優先權執行、播片／追蹤／匯出自動讓路、暫停後自動續轉（右鍵可隨時切換與重建）。
- **非破壞性段落刪除、保留區間 12 格選角、`▶ 頭`/`▶ 尾` 2.5s 試播與 Audio Scrubbing 拖軸聽聲**：`[ 剪輯 ]` 分頁段落卡提供 `✕` 非破壞性刪除按鈕（支援 `Ctrl+Z` 復原與重設全片，自動保護至少保留 1 個啟用段）；Pick Target 12 格選角、單格 `↻` 重抽與 AI 追蹤均嚴格限於保留段落區間內；支援時間軸／邊界拖曳與起止微調即時 **Audio Scrubbing 拖軸聽聲**（工具列 `🎧` 開關）及 **`▶ 頭` / `▶ 尾` 2.5 秒邊界試播**（同步預覽 Intro/Outro 黑場與音量淡出）。
- **32× 4K60 非同步極速拖軸 ＋ 全 GPU 4 級硬體短 GOP 預覽代理**：4 級硬體管線（`NVDEC → scale_cuda → h264_nvenc`、`−g 15 −bf 0`）令 4K60 預覽代理生成提速 **3.2×**；結合背景非同步合併解碼器與 RAM 自適應 LRU 快取（256/512/1024 MB），4K60 時間軸拖曳延遲暴降 **32×**，放大檢視（`>1.5×`）拖動保持流暢並於放手 `150 ms` 後自動回讀高清原片。
- **Smart Converge 局部橋接重鎖 ＋ 右鍵非目標排斥 ＋ 兩級黃／紅警告分級**：Re-Lock 預設自動偵測與後方健康軌跡重疊（`IoU ≥ 0.70` 且身份一致）即早停無縫拼接（亦可勾選強制重追至段尾）；支援於重鎖畫布右鍵排斥錯鎖人物（可隨時清除還原，不污染原始樣本庫）；時間軸以低調淺黃／鮮紅區分無害短暫微縫隙與高風險紅位，並提供一鍵跳轉紅位。
- **遠近鏡自適應 1280p 追蹤 ＋ 三態交錯狀態機 ＋ 防 LED 誤鎖**：整合 YOLO11n、ArcFace 人臉辨識與自適應服裝權重 Re-ID；偵測到全景遠鏡小臉時自動升級至 1280p 推論，搭配 `TRACKING / OCCLUDED_COAST / REACQUIRE` 三態交錯保護、交錯後快速複核＆Sibling Swap、黃燈即時複核排程與 **Anti-LED 大螢幕防誤鎖**。
- **防揮手抽動物理限幅 ＋ 直片防手震模式 ＋ ±10 ms 聲畫同步預覽**：升級 Smart Core 單邊揮手抑制與 Stationary Lock 零相位速度／加速度物理限幅，根治大幅揮手及短縫隙鏡頭抽動；內建原生直片與手機 `rotate=90/270` 直片防手震模式、動態 Auto Zoom 及 `±10 ms` 精準聲畫同步零尾音預覽。
- **126 fps 2K60 GPU 極速匯出與智慧推薦**：支援 H.264 / H.265（8-bit 及 10-bit `main10`）、ProRes 422、DNxHR 與 AV1；自動依原片位深推薦 2K H.264（8-bit 社群通用）或 H.265 10-bit（防止舞台燈光色帶），保留色彩中繼資料並支援無損音訊直通（`-c:a copy`）。
- **Timeline Pro 音訊聲浪剪輯與智能分段**：提供 1×–20× DaVinci 風格時間軸縮放平移、背景聲浪圖、段落邊界拖拉微調、Smart Cut 長離場剪輯建議、4 種實時轉場及合併／批次獨立匯出。
- **DaVinci 等級調色示波器與統一 33³ 3D LUT**：具備 RGB 直方圖、Rec.709 矢量示波器、臉部局部 Skin ROI、7 向量分色、`.cube` 3D LUT 與獨立調色預設集，確保預覽與匯出色彩一致。
- **建議硬體與自動降級**：建議使用 **NVIDIA RTX 3060 或以上**顯示卡以獲得完整 FP16 加速；完整相容 GTX 16xx 等舊顯示卡（自動啟用 FP32 安全模式），無獨顯亦可自動回退 CPU 安全執行。
- **6 步互動聚光燈教學與四語介面**：首次啟動自動偵測系統語系，支援繁體中文、English、日本語與 한국어即時切換；內建 720p 流暢預覽代理與 60 步全域復原／重做。

### 快速開始
1. **免安裝公開版（推薦）**：前往 Releases 下載 `AutoFancamStudio_v3.4.0_Public` 壓縮檔，**完整解壓縮**後執行 `AutoFancamStudio.exe`。首次啟動時內建下載視窗將引導您從官方上游直接下載必要 AI 模型至 `models/` 資料夾。
2. **源碼執行**：建立 Python 虛擬環境、安裝對應 CUDA 版本 PyTorch 與 `requirements.txt` 後，執行 `.\.venv\Scripts\python.exe main.py`。

### 授權與聲明
本專案採用 **GNU AGPL-3.0** 開源授權；InsightFace `buffalo_l` 預訓練模型僅限非商業研究用途，不隨公開版本打包。詳見 [LICENSE](LICENSE) 與 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。

### 支持與致謝

AutoFancam Studio 由 [@maplensakura](https://x.com/maplensakura) 獨立開發與維護。
如果你也喜歡這個工具、覺得它幫到你的話，就請多多支持 **Sakura（宮脇咲良）** 和 **LE SSERAFIM** 吧！🌸✨

[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-maplensakura-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=000000)](https://buymeacoffee.com/maplensakura)
