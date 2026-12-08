# AutoFancam Studio (v1.0.0)

本機端 Windows 桌面 AI 自動直拍（Fancam）製作工具：將橫向影片（如 16:9）自動執行目標鎖定追蹤、抗遮擋修復、平滑構圖裁切、專業調色與浮水印合成，輸出高畫質直式或自訂比例影片（9:16、4:5、1:1、3:4）。

## 主要技術棧

- **執行環境**：Python 3.14.2（Windows 10/11 x64，已驗證 CUDA 13.0 + NVIDIA RTX 3060）
- **桌面 GUI**：PySide6 (`>=6.8.0`，深色 Studio 主題與 `QThread` 非同步背景運算)
- **AI 偵測與追蹤**：Ultralytics YOLO (`>=8.3.0`)、InsightFace ArcFace (`>=0.7.3`)、PyTorch + torchvision (`>=2.9.0`，OSNet / MobileNetV3-Large Re-ID)、ONNXRuntime-GPU (`>=1.24.0`)
- **影像與轉碼**：PyAV (`av>=14.0.0`)、OpenCV (`>=4.10.0`)、NumPy / SciPy / Pillow、FFmpeg（`hevc_nvenc` / `libx265` / `prores_ks`，含 `imageio-ffmpeg` 後備）
- **打包發佈**：PyInstaller (`--onedir --windowed`，透過 `AutoFancamStudio.spec` 與 `build_v1_portable.py`)

---

## 核心檔案地圖

### 根目錄與設定檔
- `main.py`：桌面 GUI 主入口，處理啟動參數、日誌初始化、CUDA 探測與啟動 `MainWindow`。
- `test_pipeline.py`：CLI 端對端驗證與 `--self-test` 合成影片自動測試腳本。
- `build_v1_portable.py`：一鍵建置離線可攜版（呼叫 PyInstaller 並複製 `bin/`、`assets/`、`models/` 與說明檔）。
- `AutoFancamStudio.spec`：PyInstaller `--onedir --windowed` 打包設定，定義隱藏匯入、動態庫收集與排除清單。
- `requirements.txt`：專案核心 Python 套件相依清單與 CUDA / ONNXRuntime-GPU 安裝註記。

### 核心引擎 (`core/`)
- `core/paths.py`：可攜版/開發版路徑解析、硬體模式回退、日誌與崩潰回報管理。
- `core/env_check.py`：偵測 FFmpeg/FFprobe、NVENC 硬體編碼能力、PyTorch CUDA 與 ONNXRuntime 執行後端。
- `core/video_io.py`：基於 PyAV 的 VFR 安全解碼器，提取精確浮點 PTS、旋轉資訊與色彩中繼資料。
- `core/sampler.py`：等距抽取關鍵影格、執行 YOLO 人物偵測並建立多角度 `IdentityBank` 與聯絡表。
- `core/reid.py`：外觀重辨識模組，整合 OSNet / MobileNetV3-Large 深度特徵與三段式服裝色彩直方圖。
- `core/tracker.py`：雙鎖定抗遮擋追蹤引擎，融合人臉/人體/Re-ID、遮擋插值橋接、警示標記、死區與 One-Euro 平滑濾波。
- `core/transform.py`：單次亞像素仿射變換（縮放、旋轉、留白偏移）與無黑角動態邊界裁切保護。
- `core/color_grade.py`：預覽與匯出共用的 `float32` 調色引擎（CPU/CUDA）及保亮度白平衡滴管（含過曝警示）。
- `core/watermark.py`：PNG 透明 Logo 與 TrueType 文字浮水印合成器，支援位置對齊與 JSON 預設存取。
- `core/exporter.py`：GPU 加速渲染與 FFmpeg 管線匯出（H.265 NVENC/x265、ProRes 422）、無損音訊複製與 VFR 轉 CFR 對齊。

### 使用者介面 (`ui/`)
- `ui/main_window.py`：主視窗框架，串聯頂部工具列、拖放載入、比例/解析度設定、預設存取、匯出進度與快捷鍵。
- `ui/target_picker_dialog.py`：步驟導引式多影格目標選取對話框，點選目標並自動挖掘負樣本人臉。
- `ui/preview_canvas.py`：即時代理預覽畫布，支援三分線/安全框、白平衡滴管取樣、按住對比前後與拖曳浮水印。
- `ui/inspector_panel.py`：右側分頁屬性面板，控制構圖（縮放/旋轉/留白/平滑）、調色參數與浮水印樣式。
- `ui/timeline_bar.py`：可拖曳時間軸，顯示紅色遮擋警示標記、逐格微調與快速重鎖入口。
- `ui/relock_dialog.py`：局部修復對話框，於原始影格點選人物或手動標點以重鎖該段追蹤軌跡。
- `ui/preset_io.py`：構圖、調色、浮水印與輸出設定的 `StudioPreset` JSON 序列化/反序列化。
- `ui/workers.py`：`QThread` 背景工作執行緒，封裝關鍵影格抽取、AI 追蹤、單格偵測與影片匯出。
- `ui/theme.py`：類 DaVinci Resolve / CapCut 風格的深色 QSS 介面樣式表。

---

## 常用指令

### 1. 本地開發啟動
```powershell
# 啟動桌面 GUI
.\.venv\Scripts\python.exe main.py

# 啟動時直接載入指定影片
.\.venv\Scripts\python.exe main.py --video "path\to\input.mp4"

# 執行端對端自動化核心自測（不需外部影片）
.\.venv\Scripts\python.exe test_pipeline.py --self-test
```

### 2. PyInstaller 打包指令
```powershell
# 完整建置 v1 離線可攜版（輸出至 dist\AutoFancamStudio_v1.0.0\）
.\.venv\Scripts\python.exe build_v1_portable.py

# 或僅單獨執行 PyInstaller spec 編譯
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean AutoFancamStudio.spec
```

---

## v1 核心功能驗證清單

- [ ] **環境與啟動**：`main.py` 正常開啟深色 GUI，無缺檔或 CUDA/ONNXRuntime 初始化崩潰。
- [ ] **影片匯入與解碼**：支援按鈕與拖放匯入橫向影片（含 VFR / 旋轉 metadata），時間軸與預覽可流暢拖曳與空白鍵播放。
- [ ] **多影格目標鎖定**：`TargetPickerDialog` 可正常抽幀、框選人物建立 `IdentityBank` 並執行背景追蹤。
- [ ] **抗遮擋追蹤與重鎖**：追蹤完成後時間軸正確標示紅色遮擋警示（`Prev/Next Issue`），並可透過 `Re-Lock` 修復區段。
- [ ] **即時構圖與預覽輔助**：縮放、旋轉（-15°~+15°）、頭頂留白、One-Euro 平滑與死區無黑角，三分線/安全框/前後對比正常。
- [ ] **調色與白平衡滴管**：白平衡滴管從未調色畫面正確取樣（過曝 >245 跳出提示），各調色滑桿與預覽/匯出結果一致。
- [ ] **浮水印與 JSON 預設**：PNG Logo / 文字浮水印支援縮放、透明度、四角對齊與畫布拖曳；Save/Load Preset 正常還原全部參數。
- [ ] **高畫質匯出與自測**：匯出（H.265 NVENC 或 libx265 後備 / ProRes）具進度與 ETA，保留原音軌與色彩資訊；`test_pipeline.py --self-test` 全數通過。
