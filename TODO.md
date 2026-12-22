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
- [x] **Phase A：Framing 通用手持防震預設、直覺垂直偏移/頭頂留白與 About 署名**（已完成並通過 `scripts/verify.py` 與 `--self-test`）
  - `core/transform.py`：新增 `default_handheld_stabilization_config()`（`Stationary Lock=ON`、`Lock Deadzone=8.0%`、`smart_core`、`Vertical Lock=ON`），下調 `y_head_top_base_ratio` 至 `0.10` 並喺用家主動拉高頭部（`headroom_y < 0`）時放寬 `top_guard`；`compute_clamped_affine()` 回傳 `hit_top_clamp` / `hit_bottom_clamp` / `vertical_slack` 邊界診斷；保留 dataclass 預設關閉確保 v1 100% 相容。
  - `ui/inspector_panel.py` + `ui/main_window.py`：套用新通用手持預設（`0.30 Hz` / `2.5%` / `Stationary Lock ON 8%` / `Vertical Lock ON`），將垂直滑桿改為直覺百分比方向（`+%` 拉高頭部、`-%` 增加留白，內部映射 `headroom_y = -ui_pct / 100.0`），加入方向與邊界夾限提示、`_traj_timer`（40ms）軌跡重算防抖（匯出與套用 Preset 前同步 flush），以及 About 視窗 `@maplensakura` 可點擊 X 連結（`https://x.com/maplensakura`）。
- [x] **Phase B：Pick Target 單格獨立 Refresh ＋ Preview 縮放平移與 WB 中位數精準吸色**（已完成並通過 `scripts/verify.py` 與 `--self-test`）
  - `core/sampler.py` + `ui/workers.py` + `ui/target_picker_dialog.py`：新增 `resample_single_keyframe()`、`SingleKeyframeResampleWorker(QThread)` 與 FIFO 序列排程器（嚴格單一背景執行緒保護 YOLO/CUDA 安全，關閉/重抽/開始追蹤前安全取消並 `wait()`）；每格縮圖右上角加 `↻` 按鈕循環試 `+1.5s / -1.5s / +3.0s / -3.0s / 0.0s`（邊界夾限），更新縮圖與 timestamp，並將面板平滑預設傳入 `TrackerConfig`。
  - `core/color_grade.py` + `ui/preview_canvas.py` + `ui/main_window.py`：`pick_white_balance()` 升級為通道中位數取樣（支援 `3×3 / 5×5`，預設 `3×3`）與即時游標 RGB 讀數 `sample_patch_rgb()`；`PreviewCanvas` 新增游標中心滾輪縮放（1x–8x）、拖曳平移（Eyedropper 支援中鍵／右鍵／左鍵 >5px 拖曳閥值 Pan）、`[-]/[100%]/[+]` 按鈕、`>= 3x` 最近鄰銳利顯示，以及開啟 Eyedropper 或 `zoom > 1.5x` 暫停檢視時**同步將顯示畫面與取樣緩衝升級至 1080px**；全面中英日韓 i18n 化。
  - `ui/i18n.py` + `test_pipeline.py` + `scripts/verify.py`：四語字典擴充至 219 組字串 / 74 組 Tooltips；新增 `--test-phase-ab` 與輕量一鍵離線驗證入口 `scripts/verify.py`。

- [x] **Phase C：專業調色引擎、7-Vector Color Slice、`.cube` 3D LUT 與統一 33³ 烘焙**（已完成並通過 `scripts/verify.py` 與 `--self-test`）
  - `core/color_grade.py`：擴充 `ColorGradeParams`（`whites`、`blacks`、7 向量 `ColorSliceAdjustment`、`lut_path`、`lut_intensity`），支援標準 Adobe `.cube` 3D LUT 解析與寫入（17³/33³/65³、`DOMAIN_MIN/MAX`、bounded LRU 快取）及 `round_bias_8bit=True`（+0.5/255 補償 FFmpeg `lut3d` 8-bit 截斷量化誤差）。實作 6 主色平滑 Raised-Cosine 權重窗＋獨立 `Skin Tone`（~20°）低飽和／高亮門控保護純灰與純白背景。所有調色（含 `.cube` × Intensity）統一烘焙為快取的 `33³` float32 LUT（`is_identity()` 時 0 ms 旁路），並對齊 NumPy、PyTorch 5D `F.grid_sample`（`(1,3,D=B,H=G,W=R)` BGR）與 FFmpeg `lut3d` 軸序。
  - `core/exporter.py`：`GPUFrameRenderer` 預烘焙並上傳單一 `33³` GPU LUT，於浮水印合成前套用調色；CPU 匯出無浮水印時自動生成暫存 `.cube` 並經 FFmpeg `lut3d=file='...':interp=trilinear`（置於 `scale=out_color_matrix=...` 之前，Windows 路徑安全跳脫，結束/取消自動刪除）；有浮水印時先用同一份 NumPy `33³` LUT 調色再疊加 Logo。
  - `ui/inspector_panel.py` + `ui/preview_canvas.py` + `ui/main_window.py`：新增頂部常駐 68px 即時 RGB/Luma `MiniHistogramWidget`（取自浮水印合成前畫面）、精簡工具列 `[WB] [3×3/5×5] [B/A] [Reset]`（雙向同步 PreviewCanvas），並重整為 3 顆分段子分頁：**Basic**（WB / 6 軸 Tone / Vibrance & Saturation）、**Color Slice**（7 顆帶色點與改動標記 `●` 按鈕、3 條滑桿與重設按鈕）、**3D LUT**（載入/清除/檔名尺寸/Intensity）。
- [x] **Phase D：Smart Auto Export 智慧推薦 ＋ 四語 i18n 總收尾**（已完成並通過 `scripts/verify.py` 與 `--self-test`）
  - `core/video_io.py` + `core/transform.py` + `core/exporter.py`：`VideoMetadata` 補充 `video_codec` 與 `is_10bit_source()`（避開 `yuv410p` 誤判）；`RESOLUTION_PRESETS["9:16"]` 新增 `720x1280 (HD)`（啟動預設維持 `1080x1920`）；`compute_auto_match_bitrate_mbps()` 加上 `1.25×` 原片碼率上限防止低清低碼率爆檔案；新增 `recommend_export_profile()` 按 9:16 有效裁切解析度、10-bit 與原片碼率自動推薦（4K 橫片→`1216×2160`、4K 直片→`2160×3840`、1080p/1440p→`1080×1920`、≤720p→`720×1280`）。
  - `ui/inspector_panel.py` + `ui/main_window.py`：Export 分頁頂部加入「原片分析與智慧推薦」卡片（原片規格、推薦原因、預設勾選自動套用、重新套用按鈕），手動修改任何輸出參數即切為「自訂設定中」且不被背景硬體探測覆寫；同時補強 `_on_encoder_probe_done()` 防止誤釋放執行中 `QThread`。
  - `ui/i18n.py` + `test_pipeline.py` + `scripts/verify.py`：四語字典擴充至 270 組 UI 字串 / 89 組 Tooltips 並維持 100% 鍵值對齊；新增 `--test-phase-cd`（納入 `scripts/verify.py` 與 `--self-test`），完成非對稱色卡三路徑一致性驗證（NumPy↔PyTorch(CUDA) `max=0/mean=0.000`、對 FFmpeg `lut3d` `max=1/mean=0.000`）、浮水印隔離、`.cube` 17³/33³/65³、4 種 Smart Auto Export 情境及無頭 UI 冒煙測試。
- [x] **Phase E：新增 `2:3`、`3:2` 與 `Custom` 自訂輸出比例／解像度支援**（已完成並通過 `scripts/verify.py` 與 `--self-test`）
  - `core/transform.py`：`ASPECT_PRESETS` 與 `RESOLUTION_PRESETS` 新增 `2:3`（`720x1080` / `1080x1620` / `1440x2160` / `2160x3240`）與 `3:2`（`1080x720` / `1620x1080` / `1920x1280` / `2160x1440` / `3240x2160`）；新增 `snap_even_dimension()`（強制 mod-2 偶數安全夾限）、`format_aspect_ratio_label()` 與 `compute_native_resolution_for_ratio()`。
  - `core/exporter.py`：`recommend_export_profile()` 擴充支援 `2:3`、`3:2`（按有效裁切面積避免升頻）與 `Custom`（尊重用家自訂 mod-2 寬高並依像素量推薦合適 Codec 與碼率）。
  - `ui/inspector_panel.py` + `ui/main_window.py` + `ui/preset_io.py`：Aspect Ratio 下拉選單加入 `2:3` / `3:2` / `Custom`（維持啟動預設 `9:16` / `1080x1920`）；`Custom` 模式下於 Top Bar 與 Framing 分頁頂部同步顯示偶數防呆寬高框（320–4320 px）、即時簡化比例顯示、按比例套用（`Fit to Source`）、橫直互換 `⇄` 與對齊原片解析度按鈕，即時刷新 Preview 構圖與軌跡邊界；`StudioPreset` 完整支援並自動修正單數尺寸為 mod-2。
  - `ui/i18n.py` + `test_pipeline.py` + `scripts/verify.py`：四語字典擴充至 279 組 UI 字串 / 93 組 Tooltips；新增 `--test-phase-e`（納入 `scripts/verify.py` 與 `--self-test`），完成 `2:3` / `3:2` / `Custom` 無黑角、Smart Auto Export、Preset 往返、實編 FFmpeg 匯出（`720x1080` 與 `960x1200`）及無頭 UI 冒煙測試。
- [x] **v3.1：實時 4K60 聲畫同步預覽播放 ＋ 全域 60 步 Undo / Redo**（已完成並通過 `scripts/verify.py` 與 `--self-test`）
  - `core/preview_player.py`：新增 `PlaybackClock`（優先跟隨音訊時鐘、無聲或中斷時平滑回退單調時鐘 ＋ 跳幀追時鐘消除 Slow-mo）、`PreviewVideoStream`（背景執行緒 960px FFmpeg 硬解代理＋24 幀 Ring Buffer、快取模式與 1.5s 首幀超時保護 10-bit HEVC 毫秒級自動降級 `cuda_gpu_scale → cuda_cpu_scale → ffmpeg_cpu → pyav_cpu`、混合精準 `-ss` Seek）及 `PreviewAudioPlayer`（FFmpeg PCM S16LE 48kHz 立體聲 ＋ `QAudioSink`、主執行緒安全餵音、無音軌／`offscreen` 安全降級）；所有 FFmpeg 子行程強制加上 `subprocess_no_window_kwargs()` 隱藏 Windows 黑窗。
  - `ui/undo_manager.py`：新增獨立 `StudioUndoManager`（上限 60 步不可變快照、浮點容差去重、分支清除 Redo 及 `needs_trajectory_recompute()` 智能判斷）。
  - `ui/preview_canvas.py` + `ui/inspector_panel.py` + `ui/main_window.py`：Preview 工具列新增靜音按鈕（`🔊`/`🔇`）與音量滑桿（0–100%）；採用全解析度像素空間仿射轉換映射至代理座標確保 `960/1280/1920` 無跳位無閃動（實測 `960/1280=0.19`、`1280/1920=0.26`）；啟用 `Format_BGR888` 免反轉渲染並將播放期間 `MiniHistogramWidget` 節流至 ~11fps（90ms）。Top Bar 加入 `↶`/`↷` 按鈕及 `Ctrl+Z` / `Ctrl+Y` / `Ctrl+Shift+Z` 快捷鍵（輸入文字框保留原生文字 Undo）；`PrecisionSliderRow` 追蹤拖曳狀態，拖動放開計為 1 步，SpinBox／鍵盤／浮水印拖曳採 350ms 防抖合併，完整支援 Reset / Preset 一鍵救回。
  - `ui/i18n.py` + `AutoFancamStudio.spec` + `test_pipeline.py` + `scripts/verify.py`：四語字典擴充至 284 組 UI 字串 / 98 組 Tooltips；將 `PySide6.QtMultimedia` 從 `AutoFancamStudio.spec` 的 `excludes` 移除並補加新模組至 `hiddenimports`；新增 `--test-v31` 並納入 `scripts/verify.py`（7 套件）與 `--self-test`。

---

## ⚪ 待辦事項

- [ ] 規劃並實作 v2 後續階段（如預覽框依 `LOCKED`/`FOLLOWING` 變色、及未來支援逐格動態縮放的 Auto-Zoom）。

---

## 📝 交接備註

- **2026-12-08（基準線）**：建立精簡版 AI 協作文件（`README.md`、`TODO.md`、`AGENTS.md`），確認 v1.0.0 基準線結構完整。
- **2026-12-08（Phase 1 完成）**：完成 Phase 1 Stationary Lock 與 Y 軸阻尼升級，嚴格維持僅修改 `core/transform.py`、`ui/inspector_panel.py`、`ui/preset_io.py`、`ui/main_window.py` 與 `test_pipeline.py`，未更動任何 v1 追蹤/調色/浮水印/匯出核心。已驗證關閉開關與舊 v1 Preset 行為與 v1 誤差為 `0.0`，Auto-Zoom 依確認留待後續階段實作；`track_result.stabilization_states` 與 `MainWindow.stabilization_states` 已預留每幀 `LOCKED`/`FOLLOWING` 狀態供 Phase 3 直接取用。
- **2026-12-08（Phase 2 完成）**：完成 Phase 2 進階 Codec、自訂 Bitrate/CQ、色彩 Metadata 與音訊直通升級，嚴格限制於 `core/env_check.py`、`core/video_io.py`、`core/exporter.py`、`ui/inspector_panel.py`、`ui/preset_io.py`、`ui/workers.py`、`ui/main_window.py` 與 `test_pipeline.py`（完全未碰觸 `core/transform.py`、`core/tracker.py`、`core/reid.py`、`core/color_grade.py`、`core/watermark.py`）。實機 RTX 3060 + FFmpeg 9.1 驗證結果：`hevc_nvenc` 10-bit (`p010le`) 可用、`av1_nvenc` 探測為 `False` 並安全回退至 `libsvtav1`（且針對 SVT-AV1 v4.3 VBR 模式自動避開不支援的 `-maxrate`，改用 `-svtav1-params rc=1`）、ProRes LT / DNxHR HQX / PCM→MP4 AAC 320k fallback / 色彩 metadata 與 v1 舊 Preset 全數通過 `--test-phase2`、UI 冒煙測試與 `--self-test`。
- **2026-12-09（多語言切換與專業術語 Tooltips 完成）**：新增 `ui/i18n.py`（繁體中文預設 / English / 日本語 / 한국어），更新 `ui/theme.py`、`ui/main_window.py`、`ui/inspector_panel.py`、`ui/timeline_bar.py`、`ui/target_picker_dialog.py`、`ui/relock_dialog.py` 與 `test_pipeline.py`（完全未更動任何 `core/*.py` 與 `ui/preset_io.py`）。語言切換選單置於 Top Bar 左側 `About` 旁並以 `QSettings` 持久化，支援免重啟即時刷新所有介面與 Tooltips，已通過 `--test-i18n`（201 組字串、69 組 Tooltips、四語切換參數 Key 零變動）與完整 `--self-test`。
- **2026-12-09（4K60 匯出 Pipe 錯誤診斷與 SVT-AV1 碼率上限修復）**：修正 `core/exporter.py`（改為 4 MB 分塊寫入與 `bufsize=4<<20`、攔截 Windows `(BrokenPipeError, OSError)` 並於報錯與 log 輸出完整 FFmpeg 指令與 `stderr` 最後 20 行、`libsvtav1` VBR 碼率上限夾為 `100M`、Windows 輸出檔名非法字元清理）與 `core/video_io.py`（`ColorMetadata._resolved_tags` 於 YUV 輸出時將 `colorspace="rgb"` 安全正規化為 `"bt709"`）；於 `test_pipeline.py` 新增回歸測試，並通過 `--test-phase2`、1 秒 `3840x2160 @ 59.94fps (333 Mbps, pcm_s24le, color_range=pc) -> 2160x3840 MP4`（`hevc_nvenc` 10-bit 與 `libsvtav1`）實測及完整 `--self-test`。
- **2026-12-22（Phase A + Phase B 完成）**：完成通用手持防震 Framing 預設（`0.30 Hz` / `2.5%` / `Stationary Lock ON 8%` / `Vertical Lock ON`）、直覺垂直偏移控制（`+` 拉高頭部、`0% ≈ 10%` 頭頂留白、`+8%` 實測可壓低至 `2.0%`、附邊界夾限提示與 40ms 軌跡防抖）、About `@maplensakura` 可點擊連結、Pick Target 單格 `↻` Refresh（FIFO 單 worker 安全生命週期 + 循環位移）、Preview 1x–8x 游標中心縮放平移與 1080px 同步顯示/取樣、WB `3×3/5×5` 中位數取樣與即時 RGB HUD，以及四語 i18n（219 組字串 / 74 組 Tooltips）同步更新。新增 `scripts/verify.py` 並擴充 `test_pipeline.py --test-phase-ab`，已全數通過 `scripts/verify.py`（Phase 1 / Phase 2 / i18n / Phase A+B）與完整 `test_pipeline.py --self-test`（GPU Parity `0.118/255`、HEVC/H264/ProRes422 全數通過）。尚未進入 Phase C / Phase D。
- **2026-12-22（Phase C + Phase D 完成）**：完成專業調色引擎（Whites/Blacks、7-Vector Color Slice 含 Skin Tone 中性背景保護、`.cube` 17³/33³/65³ + Intensity、統一 `33³` 3D LUT 烘焙快取與 `is_identity()` 0ms 旁路）、三路徑 100% 一致輸出（Preview NumPy / CUDA `F.grid_sample` / CPU FFmpeg `lut3d` + `round_bias_8bit=True` 補償 FFmpeg 截斷誤差，實測 NumPy↔PyTorch(CUDA) `max=0/mean=0.000`、對 FFmpeg `lut3d` `max=1/mean=0.00001` 且全部於浮水印合成前調色）、Color 分頁重整（68px RGB/Luma Histogram + 精簡工具列 + Basic / Color Slice / 3D LUT 3 子分頁）、Smart Auto Export（`video_codec`/`is_10bit_source()`、`720x1280` 預設、`1.25×` 碼率上限、推薦卡片與手動覆寫保護），以及四語 i18n（270 組字串 / 89 組 Tooltips）。全套 `scripts/verify.py`（5 套件）與完整 `test_pipeline.py --self-test`（GPU Parity `0.118/255`、HEVC 90.0fps / H264 91.9fps / ProRes422 85.1fps）全數 exit 0 通過。
- **2026-12-22（Phase E 完成）**：完成 `2:3`、`3:2` 與 `Custom` 自訂比例／解像度支援（含 `snap_even_dimension` mod-2 防呆、即時簡化比例顯示、按比例套用原生偶數解像度、橫直互換 `⇄` 與對齊原片解析度按鈕），同步擴充 `recommend_export_profile()`、`StudioPreset` mod-2 序列化與四語 i18n（279 組字串 / 93 組 Tooltips），新增 `--test-phase-e` 並納入 `scripts/verify.py` 與 `--self-test`。全套 `scripts/verify.py`（6 套件）與完整 `test_pipeline.py --self-test`（含 `720x1080` 與 `960x1200` 實編 FFmpeg 匯出、HEVC 91.7fps / H264 89.0fps / ProRes422 85.9fps）全數 exit 0 通過。
- **2026-12-22（v2.0.0 Windows Portable 打包完成）**：升級 `core/paths.py` `APP_VERSION = "2.0.0"`、更新 `AutoFancamStudio.spec` 輸出目錄為 `AutoFancamStudio_v2.0.0`、`build_v1_portable.py` 說明文件及 `.gitignore`（補加 `deploy/`）。使用 `.venv` PyInstaller 6.22.3 完成離線 `--onedir --windowed` 打包至 `dist\AutoFancamStudio_v2.0.0\`（4,997 檔案 / 4.34 GB / `AutoFancamStudio.exe` 58.5 MB），大型權重全數維持外置於 `models/`；`AutoFancamStudio.exe --smoke-test` 實測 `ExitCode=0`（`SMOKE_TEST_OK`，RTX 3060 GPU、InsightFace `CUDAExecutionProvider`、`hevc_nvenc`/`h264_nvenc` 全數正常，測試 log 已清理）。
- **2026-12-22（v3.1 實時聲畫同步預覽 ＋ 全域 60 步 Undo/Redo 完成）**：新增 `core/preview_player.py`（`PlaybackClock` 音訊主時鐘＋跳幀、`PreviewVideoStream` 960px 硬解代理＋Ring Buffer＋10-bit HEVC 快速降級與模式快取、`PreviewAudioPlayer` FFmpeg PCM + `QAudioSink` 無頭安全降級，全部子行程套用 `subprocess_no_window_kwargs()` 隱藏黑窗）與 `ui/undo_manager.py`（60 步快照堆疊＋去重＋軌跡重算差異判斷）。更新 `ui/preview_canvas.py`（工具列靜音/音量、全解析度像素空間仿射對齊、`Format_BGR888` 免反轉顯示）、`ui/inspector_panel.py`（滑桿拖放追蹤與 `edit_committed`/`edit_debounced` 合併訊號）、`ui/main_window.py`（`PreciseTimer` 8ms 排程、直方圖 ~11fps 節流、Top Bar `↶`/`↷` 及 `Ctrl+Z`/`Ctrl+Y`/`Ctrl+Shift+Z`）、`ui/i18n.py`（284 字串 / 98 Tooltips）、`AutoFancamStudio.spec`（啟用 `PySide6.QtMultimedia`）及 `test_pipeline.py`/`scripts/verify.py`（新增 `--test-v31`）。全數通過 `scripts/verify.py`（7 套件）與完整 `--self-test`（`clock/frame-drop dropped=35, last_pts=0.90s`、`proxy align 960/1280=0.19, 1280/1920=0.26`、GPU Parity `0.118/255`、HEVC `75.8fps` / H264 `73.8fps` / ProRes422 `75.5fps`）。
- **重要提醒**：後續任何 v2 開發請嚴格遵守 `AGENTS.md`，動手前先提出修改計畫與 v1 影響評估，每次小功能驗證後即時更新本檔。
