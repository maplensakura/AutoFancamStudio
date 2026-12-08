# AutoFancam Studio — 開發進度與交接清單

## 🟢 v1 已完成且不可破壞的核心功能

- **環境與可攜架構**：`core/paths.py`、`core/env_check.py` 支援開發與 PyInstaller `--onedir` 離線環境，自動探測 FFmpeg、NVENC、CUDA 與 ONNXRuntime 並具 CPU 安全回退。
- **VFR 安全影像解碼**：`core/video_io.py` 基於 PyAV 精確讀取浮點 PTS、自動套用影片旋轉資訊並保留原始色彩中繼資料。
- **多角度目標建檔與抗遮擋追蹤**：`core/sampler.py` + `core/reid.py` + `core/tracker.py` 融合 YOLO、InsightFace ArcFace 與 OSNet/MobileNetV3 + 服裝色彩 Re-ID，支援冒名者否決、遮擋橋接、警示標記、死區與 One-Euro 平滑。
- **單次亞像素構圖變換**：`core/transform.py` 整合中心追蹤、縮放、旋轉（-15°~+15°）與留白偏移，確保動態邊界保護無黑角。
- **統一調色與白平衡滴管**：`core/color_grade.py` 提供預覽/匯出一致的 `float32` 調色（CPU/CUDA）與 5x5 保亮度白平衡滴管（含 >245 過曝提示）。
- **浮水印與預設存取**：`core/watermark.py` + `ui/preset_io.py` 支援 PNG Alpha Logo、自訂文字、四角/自由拖曳定位與 `StudioPreset` JSON 讀寫。
- **完整深色桌面 GUI 流程**：`ui/` 全套模組（主視窗、目標選取對話框、即時預覽畫布、右側屬性面板、含遮擋警示與 Re-Lock 的時間軸、`QThread` 背景執行緒）。
- **高畫質匯出與打包自測**：`core/exporter.py`（H.265 NVENC / libx265 / ProRes 422、無損音訊 `-c:a copy`、VFR-to-CFR 同步）、`test_pipeline.py --self-test` 與 `build_v1_portable.py` 離線打包腳本。

---

## 🟡 進行中 / 已完成（v2 Upgrade）

- [x] **Phase 1：Stationary Lock 與 Y 軸阻尼**（已完成並通過 `--test-phase1`、UI 冒煙與 `--self-test` 全套驗證）
  - `core/transform.py`：新增非因果離線雙狀態求解器（`LOCKED` / `FOLLOWING`、`0.8s–1.2s` 滑動視窗、`0.42s` quintic S-curve 過渡、10% 安全邊界即時解鎖、Smart Core 寬度夾限抗揮手錨點、`Vertical Lock / Heavy Y-Damping` 並保留每幀狀態陣列 `stabilization_states` 供 Phase 3 使用）。
  - `ui/inspector_panel.py` + `ui/preset_io.py` + `ui/main_window.py`：新增預設關閉的 Stationary Lock / Lock Deadzone Width（4%–20% 附 Tight/Normal/Tripod 標籤）/ Anchor Mode / Vertical Lock 控制項與向後相容 JSON Preset 讀寫；沿用現有 `Headroom / Vertical` 滑桿並清楚區分 `One-Euro Micro-Deadzone` 與 `Lock Deadzone Width`。
  - `test_pipeline.py`：新增 Phase 1 單元與回歸測試（`--test-phase1` 與 `--self-test`）。
- [x] **Phase 2：進階 Codec、自訂 Bitrate/CQ、色彩 Metadata 與音訊直通**（已完成並通過 `--test-phase2`、PySide6 UI 冒煙與 `--self-test` 全套驗證）
  - `core/env_check.py`：擴充執行期硬體探測（支援 `hevc_nvenc` 10-bit `main10`/`p010le` 與 `av1_nvenc` 安全 runtime probe，並新增快取函式 `probe_export_capabilities()`）。
  - `core/video_io.py`：整合 `ffprobe` 偵測來源視訊/音訊 bitrate 及 `color_space`/`color_transfer`/`color_primaries`/`color_range`，`VideoMetadata` 新增選填碼率欄位保持向下相容。
  - `core/exporter.py`：擴充 10 種 Codec（H.264 8-bit、H.265 8-bit/10-bit main10、ProRes 422 Proxy/LT/Standard、DNxHR SQ/HQ/HQX 10-bit、AV1 預設 `libsvtav1` 與 `av1_nvenc` runtime 確認）、3 種碼率控制（Auto-Match Source 100%/Smart Crop-Scaled 含解析度下限、Custom VBR 10–300M、CQ/CRF 並確保 NVENC 帶 `-rc vbr -cq Q -b:v 0`、SVT-AV1 VBR 採 `-svtav1-params rc=1`）、容器相容音訊直通 `-c:a copy` / 不相容 fallback `aac 320k`、即時碼率與檔案大小估算及 3 組一鍵 Preset。
  - `ui/inspector_panel.py` + `ui/workers.py` + `ui/preset_io.py` + `ui/main_window.py`：新增 `Export` 分頁（含一鍵 Preset、硬體後端標註、ProRes/DNxHR 自動停用手動碼率控制與說明、色彩/音訊狀態及即時預估卡片）、背景 `EncoderProbeWorker`、Top Bar 同步與 100% v1 舊 Preset 向下相容。
  - `test_pipeline.py`：新增 Phase 2 完整單元與實編測試（`--test-phase2` 並納入 `--self-test`）。
- [x] **多語言切換（四語）與專業術語 Tooltips**（已完成並通過 `--test-i18n` 與 `--self-test` 全套驗證）
  - `ui/i18n.py`：內建四語字典（`zh_TW` 預設、`en`、`ja`、`ko`，201 組 UI 字串與 69 組白話專業術語 Tooltips）直接封裝於模組內確保 PyInstaller 零漏檔，支援英文 fallback、`QSettings` 持久化記憶與自動換行富文字格式。
  - `ui/theme.py`：新增高對比深色 `QToolTip` 樣式與 Windows 繁中／日／韓清晰字型回退。
  - `ui/main_window.py` + `ui/inspector_panel.py` + `ui/timeline_bar.py` + `ui/target_picker_dialog.py` + `ui/relock_dialog.py`：於 Top Bar 左側 `About` 旁加入四語切換選單，實作各元件 `retranslate_ui()` 即時刷新，確保所有 `QComboBox` 與狀態皆維持內部固定 Key，並同時於標籤與控制元件掛載完整 Tracking / Stabilization、Export / Codec、Color / Watermark / Relock 白話 Tooltips。
  - `test_pipeline.py`：新增 `--test-i18n`（並納入 `--self-test`），驗證四語字典完整性與切換語言對 Preset／內部 Key 零影響。

---

## ⚪ 待辦事項

- [ ] 規劃並實作 v2 後續階段（如 Phase 3 預覽框依 `LOCKED`/`FOLLOWING` 變色、及未來支援逐格動態縮放的 Auto-Zoom）。

---

## 📝 交接備註

- **2026-12-08（基準線）**：建立精簡版 AI 協作文件（`README.md`、`TODO.md`、`AGENTS.md`），確認 v1.0.0 基準線結構完整。
- **2026-12-08（Phase 1 完成）**：完成 Phase 1 Stationary Lock 與 Y 軸阻尼升級，嚴格維持僅修改 `core/transform.py`、`ui/inspector_panel.py`、`ui/preset_io.py`、`ui/main_window.py` 與 `test_pipeline.py`，未更動任何 v1 追蹤/調色/浮水印/匯出核心。已驗證關閉開關與舊 v1 Preset 行為與 v1 誤差為 `0.0`，Auto-Zoom 依確認留待後續階段實作；`track_result.stabilization_states` 與 `MainWindow.stabilization_states` 已預留每幀 `LOCKED`/`FOLLOWING` 狀態供 Phase 3 直接取用。
- **2026-12-08（Phase 2 完成）**：完成 Phase 2 進階 Codec、自訂 Bitrate/CQ、色彩 Metadata 與音訊直通升級，嚴格限制於 `core/env_check.py`、`core/video_io.py`、`core/exporter.py`、`ui/inspector_panel.py`、`ui/preset_io.py`、`ui/workers.py`、`ui/main_window.py` 與 `test_pipeline.py`（完全未碰觸 `core/transform.py`、`core/tracker.py`、`core/reid.py`、`core/color_grade.py`、`core/watermark.py`）。實機 RTX 3060 + FFmpeg 9.1 驗證結果：`hevc_nvenc` 10-bit (`p010le`) 可用、`av1_nvenc` 探測為 `False` 並安全回退至 `libsvtav1`（且針對 SVT-AV1 v4.3 VBR 模式自動避開不支援的 `-maxrate`，改用 `-svtav1-params rc=1`）、ProRes LT / DNxHR HQX / PCM→MP4 AAC 320k fallback / 色彩 metadata 與 v1 舊 Preset 全數通過 `--test-phase2`、UI 冒煙測試與 `--self-test`。
- **2026-12-09（多語言切換與專業術語 Tooltips 完成）**：新增 `ui/i18n.py`（繁體中文預設 / English / 日本語 / 한국어），更新 `ui/theme.py`、`ui/main_window.py`、`ui/inspector_panel.py`、`ui/timeline_bar.py`、`ui/target_picker_dialog.py`、`ui/relock_dialog.py` 與 `test_pipeline.py`（完全未更動任何 `core/*.py` 與 `ui/preset_io.py`）。語言切換選單置於 Top Bar 左側 `About` 旁並以 `QSettings` 持久化，支援免重啟即時刷新所有介面與 Tooltips，已通過 `--test-i18n`（201 組字串、69 組 Tooltips、四語切換參數 Key 零變動）與完整 `--self-test`。
- **2026-12-09（4K60 匯出 Pipe 錯誤診斷與 SVT-AV1 碼率上限修復）**：修正 `core/exporter.py`（改為 4 MB 分塊寫入與 `bufsize=4<<20`、攔截 Windows `(BrokenPipeError, OSError)` 並於報錯與 log 輸出完整 FFmpeg 指令與 `stderr` 最後 20 行、`libsvtav1` VBR 碼率上限夾為 `100M`、Windows 輸出檔名非法字元清理）與 `core/video_io.py`（`ColorMetadata._resolved_tags` 於 YUV 輸出時將 `colorspace="rgb"` 安全正規化為 `"bt709"`）；於 `test_pipeline.py` 新增回歸測試，並通過 `--test-phase2`、1 秒 `3840x2160 @ 59.94fps (333 Mbps, pcm_s24le, color_range=pc) -> 2160x3840 MP4`（`hevc_nvenc` 10-bit 與 `libsvtav1`）實測及完整 `--self-test`。
- **重要提醒**：後續任何 v2 開發請嚴格遵守 `AGENTS.md`，動手前先提出修改計畫與 v1 影響評估，每次小功能驗證後即時更新本檔。
