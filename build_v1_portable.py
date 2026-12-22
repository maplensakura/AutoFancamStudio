"""Build portable offline Windows --onedir distribution for AutoFancam Studio v2.0.0."""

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
【4 步快速操作流程 / Quick 4-Step Workflow】
------------------------------------------------------------------------
1. 開啟影片 (Open Video):
   點擊「Open Video」或直接將舞台直拍/橫拍影片拖曳入視窗。
   Click "Open Video" or drag & drop your source video into the window.

2. 揀選追蹤目標 (Pick Target):
   點擊「Pick Target」，喺多張關鍵格上點擊要追蹤嘅目標人物（建議選 4-8 張唔同正面/側面/轉身角度）。
   每格縮圖右上角提供「↻」按鈕，可獨立重新抽取附近時間點嘅清晰畫面。
   Click "Pick Target", select the subject across 4-8 keyframes (front/side/back), then click "Start Auto-Tracking".
   Use the "↻" button on any thumbnail to resample a clearer frame independently.
   * 若個別轉身/遮擋位有偏差，可在下方 Timeline 按「Quick Re-Lock」快速微調。

3. 調整構圖、調色與水印 (Framing / Color / Watermark):
   - 支援通用手持防震預設（Stationary Lock + Vertical Lock）及直覺頭頂留白調整。
   - 支援 9:16、4:5、1:1、3:4、2:3、3:2 及 Custom 自訂比例／解像度（自動 mod-2 偶數安全夾限）。
   - Color 分頁提供即時 RGB/Luma 直方圖、Basic（含 Whites/Blacks）、7-Vector Color Slice 及 .cube 3D LUT（統一 33^3 烘焙）。
   - 預覽畫布支援滾輪 1x–8x 縮放平移與 WB 3x3 / 5x5 中位數精準吸色；支援 PNG/文字水印。
   - Top Bar 左側提供四語切換（繁體中文 / English / 日本語 / 한국어）。
   - Save / Load Preset 會預設儲存於本資料夾的 presets/ 目錄內。

4. 智慧推薦與匯出成品 (Smart Auto Export):
   切換至「Export」分頁即可查看原片分析與智慧推薦設定，或自訂 10 種 Codec 與碼率控制：
   - H.264 / H.265（8-bit / 10-bit main10）: 支援 Auto-Match Source、Custom VBR 與 CQ/CRF。
   - ProRes 422（Proxy / LT / Standard）、DNxHR（SQ / HQ / HQX 10-bit）、AV1（libsvtav1 / av1_nvenc）。
   - 自動保留原片無損音訊（-c:a copy，容器不相容時自動轉為 AAC 320k）與色彩中繼資料。
   然後點擊「Export」即可匯出成品。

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

    (DIST_DIR / "presets").mkdir(parents=True, exist_ok=True)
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
