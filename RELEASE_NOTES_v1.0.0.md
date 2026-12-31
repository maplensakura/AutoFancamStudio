# AutoFancam Studio v1.0.0

[English](#english) · [繁體中文](#繁體中文)

---

## English

> 🎉 **AutoFancam Studio `v1.0.0`** is the first public milestone release!
>
> **Early Public Release Notice:** `v1.0.0` has so far been tested on a limited set of Windows + NVIDIA hardware configurations. Please keep a backup of your original footage before processing. If you encounter any bugs or compatibility issues, please report them via [GitHub Issues](https://github.com/maplensakura/AutoFancamStudio/issues).

### Highlights

- **100% Free, Open-Source & Offline Portable (Windows x64)**
  - Licensed under **GNU AGPL-3.0**, shipped as a standalone no-install Windows portable archive.
  - First launch automatically downloads official AI model weights into `models/` with **dual-fallback HTTPS verification (`certifi` Mozilla CA bundle + automatic OS certificate-store fallback)** for corporate proxies and older Windows environments.
  - Runs completely offline after setup — zero cloud uploads.

- **K-Pop Stage AI Tracking Pipeline**
  - Combines **YOLO11n** person detection, **MobileNetV3-Large + 4-Stripe Lab-L luminance & HSV / Lab-ab clothing Re-ID** (robust against harsh stage lighting washes), and **InsightFace ArcFace** face recognition.
  - Features adaptive 1280p wide-stage tracking, a three-state crossing state machine (`TRACKING / OCCLUDED_COAST / REACQUIRE`), post-crossing verification & Sibling Swap, and **Anti-LED jumbotron protection**.

- **Pure-CPU Offline Bidirectional Tracklet Stitching**
  - Runs entirely in RAM after Pass 1 AI inference (`core/tracklet_stitcher.py`) with **zero extra VRAM and zero extra GPU inference**.
  - Splits raw tracklets at crossing, scale, or identity boundaries, propagates verified appearance bidirectionally, and solves a global DAG/Viterbi path to eliminate one-way drift and bridge occluded gaps.

- **Timeline Confidence Ribbon, `?` Badges & Bidirectional Local Re-Lock**
  - Displays a **high-confidence green ribbon** alongside clickable **`?` low-confidence badges** (`Alt + Left / Right` quick jump).
  - Fix brief target swaps via **bidirectional local Re-Lock** from any frame **without re-running the entire video**; `ManualAnchor` edits persist in `.afproj`.

- **Optional Offline Face DB**
  - **100% optional with zero mandatory steps** (0-pick auto-start supported).
  - Drag and drop **`.jpg / .jpeg / .jfif / .png / .webp / .bmp`** photos (automatically ignores `<10%` background faces and rejects group shots) with same-group teammate **Impostor Margin** rejection.
  - **Strict dual-track isolation**: Face DB acts purely as a face referee and never contaminates session Body/Clothing Re-ID across outfit changes.
  - **Privacy-first storage**: Saves **only 512-d float32 embeddings and 128×128 avatar thumbnails** — never original full-resolution photos.

- **Cinema-Grade Stabilization & Non-Destructive Editing**
  - **One-Euro** adaptive filtering, **Stationary Lock**, **Vertical Lock** (`rotate=90/270` supported), anti-arm-sway damping, smooth face-anchored head-top guard & 2-frame spike protection (prevents overhead arm-raise Y-axis jerks without clipping real jumps), and anti-breathing Dynamic Auto Zoom.
  - Non-destructive multi-segment trimming (`I / O / S / Del`), **segment-aware target picking**, background waveform, 1×–20× timeline zoom/pan, Smart Cut Advisor, and 4 live transitions.

- **`<70 ms` PyAV Playback, Vulkan `libplacebo` HDR→SDR Proxy & Color Scopes**
  - Resident PyAV container pool + pre-warmed `QAudioSink` delivers **`<70 ms` hot start**, `±10 ms` WASAPI A/V sync, and ~0 ms stop tail.
  - Supports **4K60 10-bit HDR10 (PQ) / HLG** with **`3×–4×` faster** Vulkan `libplacebo` GPU tone-mapped preview proxies (static-peak Hable parity across Preview, Proxy, Tracking, and Export).
  - Instant **`[ Source | Output ]` (`F3`)** toggle, RGB/Luma Histogram, Rec.709 Vectorscope with draggable Skin ROI, 7-Vector Color Slice, `33³` `.cube` LUT grading, PNG/custom-font watermarks, real-time audio scrubbing (`🎧`), and Intro/Outro A/V black fades.

- **`.afproj` Fast Reopen, NVENC Export & Native Dark Splash**
  - Atomic gzip JSON **`.afproj`** project archives (`schema_version=1`, zero `pickle`, zero Qt) reopen 18k-frame projects in **`<0.1 s`**.
  - **NVIDIA NVENC** hardware export (**H.265 10-bit / H.264**, plus ProRes 422, DNxHR, AV1 — 10 codecs total) with **GTX 16xx / Pascal FP32 & NaN fallback** and lossless `-c:a copy` when compatible.
  - Custom **`0.4 s` native PySide6 dark splash screen** and Windows single-instance mutex.

- **Full 4-Language UI**
  - Exact parity across **English / 繁體中文 / 日本語 / 한국어** (`670` UI strings, `166` tooltips).

### System Requirements

| Component | Recommended | Minimum (CPU Fallback) |
| :--- | :--- | :--- |
| **OS** | Windows 10 / 11 (64-bit) | Windows 10 (64-bit) |
| **GPU** | NVIDIA **RTX 3060 12GB+** (FP16; GTX 16xx / Pascal safe FP32 mode) | Any CPU (automatic fallback) |
| **RAM** | 16 GB+ (for 4K60 footage) | 8 GB |
| **Storage** | ~500 MB for AI models + export workspace | ~500 MB |

### Quick Start

1. Download `AutoFancamStudio_v1.0.0_Public` and **extract the entire archive** to a regular folder (avoid `C:\Program Files` and do not launch inside an archive preview).
2. Launch `AutoFancamStudio.exe` (if Windows SmartScreen appears, click **More info** → **Run anyway**).
3. Confirm the first-launch AI model download dialog to fetch official upstream weights into `models/`.

### Licensing & Disclaimer

- **Source Code**: **GNU Affero General Public License v3.0 (GNU AGPL-3.0)** — see [LICENSE](https://www.google.com/search?q=LICENSE).
- **Third-Party Notices**: See [THIRD\_PARTY\_LICENSES.md](https://www.google.com/search?q=THIRD_PARTY_LICENSES.md) (including bundled Gyan.dev FFmpeg 9.1 under GNU GPL v3+).
- **InsightFace `buffalo_l` Weights**: Licensed **strictly for non-commercial research purposes** and never bundled in public releases; downloaded directly from official InsightFace releases after user confirmation on first launch.
- **Disclaimer**: AutoFancam Studio is an independent open-source tool not affiliated with any artist, group, or entertainment agency, and includes no copyrighted assets. Users are solely responsible for all processed media and Face DB data (copyright, venue policies, portrait rights, and local privacy/biometric laws). Provided **"AS IS"** without warranty under GNU AGPL-3.0.

### Support

Built and maintained by [@maplensakura](https://x.com/maplensakura).
[](https://buymeacoffee.com/maplensakura)

---

## 繁體中文

> 🎉 **AutoFancam Studio `v1.0.0`** 是首個公開正式里程碑版本！
>
> **早期公開版本提示：** `v1.0.0` 目前僅在少數 Windows + NVIDIA 硬體環境完成實測，建議處理前先保留原片備份。若遇到任何錯誤或相容性問題，歡迎透過 [GitHub Issues](https://github.com/maplensakura/AutoFancamStudio/issues) 回報。

### 核心亮點

- **100% 免費開源・免安裝可攜・零網路離線運行**
  - 採用 **GNU AGPL-3.0** 完整開源授權，提供 Windows 獨立免安裝可攜版（解壓即用）。
  - 首次啟動自動從官方上游下載 AI 模型至 `models/`，內建 **`certifi` Mozilla CA 憑證 + 系統憑證庫雙重防錯機制**，解決企業／代理網路或舊版 Windows SSL 驗證失敗問題。
  - 模型下載完成後全程離線本地運算，影片與相片絕不上傳任何雲端。

- **專為 K-pop 舞台設計的 AI 追蹤管線**
  - 結合 **YOLO11n** 人體偵測、**MobileNetV3-Large + 4-Stripe Lab-L 明度與 HSV / Lab-ab 色彩 Re-ID**（強化舞台強光／染色燈下的明暗與服裝辨識力）及 **InsightFace ArcFace** 人臉辨識。
  - 內建自適應 1280p 寬舞台追蹤、三態交錯狀態機（`TRACKING / OCCLUDED_COAST / REACQUIRE`）、交錯後驗證與同團防誤認（Sibling Swap），以及 **Anti-LED 巨幕背景防誤鎖**。

- **純 CPU 離線雙向軌跡連結（Offline Bidirectional Tracklet Stitching）**
  - Pass 1 AI 推理完成後，全程於 RAM 純 CPU 執行（`core/tracklet_stitcher.py`），**零額外 VRAM、零額外 GPU 推理**。
  - 自動於交錯、尺度劇變或身分邊界切分純淨軌跡段，雙向傳播已驗證的外觀特徵並透過全域 DAG / Viterbi 求解，大幅消除單向追蹤漂移並修補遮擋空窗。

- **時間軸信心綠帶、`?` 低信心標記與雙向局部 Re-Lock**
  - 時間軸直接顯示**高信心綠帶**與可點擊的 **`?` 低信心標記**，支援 **`Alt + Left / Right`** 快速跳檢可疑區段。
  - 發現目標短暫偏移時，只需在該影格執行**雙向局部 Re-Lock** 即可即時重新橋接，**無需重跑整段影片**；手動錨點（`ManualAnchor`）完整寫入 `.afproj` 存檔。

- **可選式「離線人物臉部資料庫（Face DB）」**
  - **100% 可選、零強制步驟**（支援 0-pick 自動開跑，不建立 Face DB 亦可正常使用）。
  - 支援直接拖放 **`.jpg / .jpeg / .jfif / .png / .webp / .bmp`** 參考相片（自動忽略 `<10%` 背景小臉並過濾多人合照），並支援同團成員 **Impostor Margin** 排除誤鎖。
  - **嚴格雙軌隔離**：Face DB 僅作人臉裁判，與當次影片的 Body / 服裝 Re-ID 完全隔離，避免跨場次換衫污染。
  - **隱私優先**：僅保存 **512 維 float32 特徵向量與 128×128 縮圖**，絕不保存原始高解析相片。

- **電影級平滑運鏡與非破壞性剪輯**
  - 支援 **One-Euro** 自適應平滑濾波、**定點鎖定（Stationary Lock）**、**垂直防震模式（Vertical Lock，支援 `rotate=90/270`）**、防手臂擺動阻尼、Y 軸防舉手抽動與單雙幀尖峰保護（不裁切真實跳躍），以及防呼吸感動態自動縮放（Dynamic Auto Zoom）。
  - 支援 **`I / O / S / Del`** 非破壞性多段剪輯、**指定片段選目標（Segment-Aware Target Picking）**、背景波形圖、1×–20× 時間軸縮放、Smart Cut Advisor 與 4 種即時轉場效果。

- **`<70ms` 即時播放・Vulkan `libplacebo` 3×–4× HDR→SDR 預覽代理・調色示波器**
  - 常駐 PyAV 容器池＋預熱 `QAudioSink` 達致 **`<70 ms` 熱啟動**、`±10 ms` WASAPI 影音同步及 ~0 ms 停播尾音。
  - 支援 **4K60 10-bit HDR10 (PQ) / HLG**，透過 **Vulkan `libplacebo`** GPU 加速產生 HDR→SDR 預覽代理（速度提升 **3×–4×**，靜態峰值 Hable 色調映射於預覽、代理、追蹤、匯出保持一致）。
  - 內建 **`[ 原片 | 成片 ]`（`F3`）** 即時切換、RGB/Luma 直方圖、Rec.709 矢量示波器（可拖曳膚色 ROI）、7 向量調色、33³ `.cube` LUT、自訂 PNG/字體浮水印、即時音訊拖曳試聽（🎧）及片頭片尾淡入淡出。

- **`.afproj` 輕量秒開專案・NVENC 硬體匯出・原生深色啟動畫面**
  - **`.afproj`** 採用原子寫入 gzip JSON（`schema_version=1`，零 `pickle`、零 Qt），18,000 幀專案 **`<0.1s` 秒開續剪**。
  - 支援 **NVIDIA NVENC** 硬體匯出（**H.265 10-bit / H.264**，連同 ProRes 422、DNxHR、AV1 共 10 種編碼），保留 **GTX 16xx / Pascal 安全 FP32 與 NaN fallback** 並於相容時無損複製音軌（`-c:a copy`）。
  - 全新 **PySide6 `0.4s` 原生深色啟動畫面**與 Windows 單一實例鎖定。

- **完整四語系介面**
  - 100% 同步對齊 **English / 繁體中文 / 日本語 / 한국어**（`670` 條介面文字、`166` 條提示說明）。

### 系統建議配置

| 項目 | 建議配置 | 最低配置（CPU 模式） |
| :--- | :--- | :--- |
| **作業系統** | Windows 10 / 11 (64-bit) | Windows 10 (64-bit) |
| **顯示卡 (GPU)** | NVIDIA **RTX 3060 12GB+**（FP16 加速；相容 GTX 16xx / Pascal FP32 安全模式） | 任意 CPU（自動 fallback） |
| **記憶體 (RAM)** | 16 GB+（剪輯 4K60 建議） | 8 GB |
| **磁碟空間** | ~500 MB（AI 模型）＋影片輸出空間 | ~500 MB |

### 快速開始

1. 下載 `AutoFancamStudio_v1.0.0_Public` 壓縮檔並**完整解壓縮**至一般資料夾（建議避開 `C:\Program Files`，且切勿於壓縮檔預覽內直接執行）。
2. 執行 `AutoFancamStudio.exe`（若出現 Windows SmartScreen，請按「其他資訊」→「仍要執行」）。
3. 首次啟動確認下載官方 AI 模型即可離線使用。

### 授權與免責聲明

- **原始碼**：**GNU Affero General Public License v3.0 (GNU AGPL-3.0)**（見 [LICENSE](https://www.google.com/search?q=LICENSE)）。
- **第三方套件聲明**：見 [THIRD\_PARTY\_LICENSES.md](https://www.google.com/search?q=THIRD_PARTY_LICENSES.md)（包含隨附之 Gyan.dev FFmpeg 9.1，依 GNU GPL v3+ 授權）。
- **InsightFace `buffalo_l` 預訓練權重**：**僅限非商業研究用途**，本專案及公開發佈包絕不包含或重新分發該權重；用戶於首次啟動確認後直接從 InsightFace 官方發佈頁下載。
- **免責聲明**：本工具為獨立開源軟件，不隸屬任何藝人、團體或經紀公司，亦不附帶任何受版權保護素材。用戶須自行承擔所處理影片、相片及 Face DB 參考資料之責任（包括版權法、場地規定、肖像權及當地私隱／生物特徵法規）。本軟件依 GNU AGPL-3.0 按「現狀（AS IS）」提供，不附任何擔保。

### 贊助與聯絡

由 [@maplensakura](https://x.com/maplensakura) 開發維護。
[](https://buymeacoffee.com/maplensakura)
