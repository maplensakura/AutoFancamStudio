"""Build portable offline Windows --onedir distribution for AutoFancam Studio v3.0.0."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from core.env_check import find_ffmpeg, find_ffprobe
from core.paths import APP_NAME, APP_VERSION

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "AutoFancamStudio.spec"
DIST_DIR = ROOT / "dist" / f"AutoFancamStudio_v{APP_VERSION}"

README_TEXT = f"""========================================================================
  {APP_NAME} v{APP_VERSION} (Windows Portable 免安裝版)
========================================================================

【重要提醒 / Important Before Running】
1. 請先「完整解壓縮」整個資料夾，切勿在 ZIP 壓縮檔預覽內直接雙擊執行！
   Unzip the entire folder first before running. Do NOT launch inside a ZIP preview window.

2. Windows Defender SmartScreen 提示繞過方法 / Windows SmartScreen Bypass:
   第一次執行 AutoFancamStudio.exe 時，如出現「Windows 已保護您的電腦」藍色視窗：
   -> 點擊「其他資訊 (More info)」-> 再點擊「仍要執行 (Run anyway)」。
   If Windows SmartScreen appears on first launch:
   -> Click "More info" -> Click "Run anyway".

------------------------------------------------------------------------
【核心流程與 v3.0.0 重點功能 / Workflow & v3.0.0 Highlights】
------------------------------------------------------------------------
1. 開啟影片與起手分流 (Open Video: Trim First or Pick Target):
   點擊「開啟影片」或直接將舞台直拍／橫拍影片拖曳入視窗；載入後可選擇：
   - ✂️ 先剪輯片段：先於時間軸或 [剪輯] 分頁切段、停用無關片段（只針對啟用段抽樣與追蹤）。
   - 🎯 直接全片選取目標：跳轉至 Pick Target 多影格鎖定目標人物。

2. 多段專業時間軸剪輯 (Timeline Pro & Smart Cut):
   - 音訊聲浪圖覆蓋層（自動低採樣抽音，無音軌安全略過），方便對準靜音與講話起落點。
   - DaVinci 風格時間軸縮放與平移（1x–20x）：Ctrl+滾輪 / Ctrl+= / Ctrl+- 縮放、中鍵拖曳或 Shift+滾輪平移、Shift+Z 一鍵還原全覽、播放自動跟隨捲動。
   - 段落邊界 Fine-Tune：直接拖拉啟用段左右邊緣（即時預覽邊界幀，放手計 1 步 Undo），或於 [剪輯] 分頁用 ±0.10s 微調掣與 SpinBox 精準設定起止時間。
   - 快捷鍵：I / O / S / Delete（停用段），具文字輸入框防誤觸保護。
   - 追蹤完成後提供 Smart Cut Advisor 智能剪輯建議（非破壞式預覽與套用）。

3. 目標追蹤、防誤鎖與實時修復 (Anti-LED Guard & Quick Re-Lock):
   - 內建舞台 LED 大螢幕防誤鎖（Anti-LED Jumbotron Guard）：體型突變過濾、同幀雙重命中留守真人與懸空門檻保護。
   - 每格縮圖右上角「↻」可獨立重抽附近時間點；偏差處可按「Re-Lock」執行真正前向／局部區段重追並強化 IdentityBank。

4. 實時 4K60 聲畫同步預覽與 60 步 Undo/Redo:
   - 支援 720p 流暢預覽代理（一鍵建置／切換／關閉自動清理）、GPU 33^3 LUT 快取、實時 4 種轉場預覽（Hard Cut / Cross Dissolve / Dip to Black / Dip to White）、右上角 LOCKED / FOLLOWING / LOST 狀態膠囊與全域 60 步 Undo/Redo（Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z）。

5. 構圖、專業調色與浮水印 (Framing / Color / Watermark):
   - 通用手持防震預設（Stationary Lock + Vertical Lock）及動態 Auto Zoom（防呼吸死區＋零黑角保護）。
   - 支援 9:16、2:3、3:2、4:5、3:4、1:1、16:9 及 Custom 自訂比例／解像度（mod-2 偶數防呆）。
   - Color 分頁提供 Histogram / Rec.709 Vectorscope 同位切換、臉部局部 Skin ROI 取樣、獨立 Color Profile（presets/color/）、Basic（含 Whites/Blacks）、7-Vector Color Slice 及 .cube 3D LUT（統一 33^3 烘焙，NumPy/CUDA/FFmpeg 一致）。
   - 浮水印支援掃描 Windows 系統字型與匯入自訂字型至 fonts/，拖曳時具 ±1.5% 水平／垂直中線磁吸輔助線。
   - Top Bar 左側提供四語即時切換（繁體中文 / English / 日本語 / 한국어）。

6. 智慧推薦與多段匯出 (Smart Auto Export / Merge & Batch Split):
   - [匯出設定] 分頁自動分析原片並推薦解像度、10-bit Codec 與碼率；支援 10 種 Codec（H.264 / H.265 8-bit & 10-bit main10 / ProRes 422 Proxy/LT/Std / DNxHR SQ/HQ/HQX / AV1）。
   - 多段剪輯支援 Merge 合併（4 種轉場＋Hard Cut 20ms 防爆音微淡入出／Cross Dissolve 交疊混音）或 Batch Split 逐段獨立輸出（自動清理檔名與取消無殘檔）；單段未剪輯維持無損 -c:a copy 直通。

------------------------------------------------------------------------
【硬體加速與自動降級 / Hardware & CPU Fallback】
------------------------------------------------------------------------
- 視窗右下角狀態列會顯示目前運行模式：
  - Mode: GPU (...) -> 自動啟用 NVIDIA CUDA 加速追蹤、調色及 NVENC 編碼。
  - Mode: CPU Fallback -> 若電腦無 NVIDIA 顯示卡或顯存不足，程式會自動安全切換至 CPU 模式，不會閃退。
- 亦可用指令列強制測試 CPU 模式：AutoFancamStudio.exe --force-cpu

------------------------------------------------------------------------
【問題回報 / Troubleshooting & Crash Logs】
------------------------------------------------------------------------
如遇到任何異常或閃退，請將資料夾內的診斷紀錄檔傳回給開發者：
If anything goes wrong, please send back the log file at:
  logs/autofancam.log
"""


def _ensure_icon(icon_path: Path) -> None:
    if icon_path.is_file():
        return
    from PIL import Image, ImageDraw

    icon_path.parent.mkdir(parents=True, exist_ok=True)
    sz = 256
    img = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(
        (8, 8, sz - 8, sz - 8),
        radius=48,
        fill=(24, 24, 27, 255),
        outline=(99, 102, 241, 255),
        width=6,
    )
    d.rounded_rectangle(
        (18, 18, sz - 18, sz - 18),
        radius=40,
        outline=(168, 85, 247, 110),
        width=3,
    )
    fw, fh = 104, 176
    fx0, fy0 = (sz - fw) // 2, (sz - fh) // 2
    fx1, fy1 = fx0 + fw, fy0 + fh
    d.rounded_rectangle(
        (fx0, fy0, fx1, fy1),
        radius=14,
        fill=(39, 39, 46, 200),
        outline=(129, 140, 248, 255),
        width=5,
    )
    b = 22
    col_b = (56, 189, 248, 255)
    for cx, cy, sx, sy in (
        (fx0 - 12, fy0 - 10, 1, 1),
        (fx1 + 12, fy0 - 10, -1, 1),
        (fx0 - 12, fy1 + 10, 1, -1),
        (fx1 + 12, fy1 + 10, -1, -1),
    ):
        d.line([(cx, cy), (cx + sx * b, cy)], fill=col_b, width=6)
        d.line([(cx, cy), (cx, cy + sy * b)], fill=col_b, width=6)
    d.ellipse((sz // 2 - 26, sz // 2 - 26, sz // 2 + 26, sz // 2 + 26), outline=(236, 72, 153, 255), width=6)
    d.ellipse((sz // 2 - 10, sz // 2 - 10, sz // 2 + 10, sz // 2 + 10), fill=(244, 114, 182, 255))
    img.save(
        str(icon_path),
        format="ICO",
        sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)],
    )


def _locate_mobilenet_weights() -> Path:
    ckpt_dir = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
    matches = sorted(ckpt_dir.glob("mobilenet_v3_large*.pth")) if ckpt_dir.is_dir() else []
    if matches:
        return matches[0]
    from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

    _ = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
    matches = sorted(ckpt_dir.glob("mobilenet_v3_large*.pth"))
    if not matches:
        raise FileNotFoundError("Failed to locate or download MobileNetV3-Large Re-ID checkpoint.")
    return matches[0]


def main() -> int:
    icon_path = ROOT / "assets" / "app_icon.ico"
    _ensure_icon(icon_path)

    ffmpeg_exe = find_ffmpeg()
    ffprobe_exe = find_ffprobe(ffmpeg_exe)
    if not ffmpeg_exe or not ffprobe_exe:
        raise FileNotFoundError(f"FFmpeg/FFprobe not found: ffmpeg={ffmpeg_exe}, ffprobe={ffprobe_exe}")

    yolo_weights = ROOT / "yolo11n.pt"
    if not yolo_weights.is_file():
        raise FileNotFoundError(f"YOLO weights missing: {yolo_weights}")

    buffalo_dir = Path.home() / ".insightface" / "models" / "buffalo_l"
    det_onnx = buffalo_dir / "det_10g.onnx"
    rec_onnx = buffalo_dir / "w600k_r50.onnx"
    if not det_onnx.is_file() or not rec_onnx.is_file():
        raise FileNotFoundError(
            f"InsightFace buffalo_l models missing under {buffalo_dir} "
            f"(det={det_onnx.is_file()}, rec={rec_onnx.is_file()})"
        )

    reid_weights = _locate_mobilenet_weights()

    if DIST_DIR.exists():
        print(f"[Build] Removing previous dist folder: {DIST_DIR}", flush=True)
        shutil.rmtree(DIST_DIR)

    print(f"[Build] Running PyInstaller on {SPEC_PATH}...", flush=True)
    proc = subprocess.run(
        [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", str(SPEC_PATH)],
        cwd=str(ROOT),
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"PyInstaller failed with exit code {proc.returncode}")

    if not (DIST_DIR / "AutoFancamStudio.exe").is_file():
        raise RuntimeError(f"Expected executable not found in {DIST_DIR}")

    # Copy bundled binaries, assets, and offline AI models into portable folder
    bin_dir = DIST_DIR / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ffmpeg_exe, bin_dir / "ffmpeg.exe")
    shutil.copy2(ffprobe_exe, bin_dir / "ffprobe.exe")

    assets_dir = DIST_DIR / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(icon_path, assets_dir / "app_icon.ico")

    models_dir = DIST_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(yolo_weights, models_dir / yolo_weights.name)

    ins_out = models_dir / "insightface" / "models" / "buffalo_l"
    ins_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(det_onnx, ins_out / det_onnx.name)
    shutil.copy2(rec_onnx, ins_out / rec_onnx.name)

    reid_out = models_dir / "reid"
    reid_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(reid_weights, reid_out / reid_weights.name)

    (DIST_DIR / "presets" / "color").mkdir(parents=True, exist_ok=True)
    (DIST_DIR / "fonts").mkdir(parents=True, exist_ok=True)
    (DIST_DIR / "logs").mkdir(parents=True, exist_ok=True)

    readme_path = DIST_DIR / "使用說明_README.txt"
    readme_path.write_text(README_TEXT, encoding="utf-8-sig")

    all_files = [p for p in DIST_DIR.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in all_files)
    print(
        f"[Build] Portable package ready: {DIST_DIR}\n"
        f"        Files: {len(all_files)} | Total size: {total_bytes / (1024**3):.2f} GB "
        f"({total_bytes / (1024**2):.1f} MB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
