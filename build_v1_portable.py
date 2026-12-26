"""Build portable offline Windows --onedir distribution for AutoFancam Studio v3.4.0."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from core.env_check import find_ffmpeg, find_ffprobe
from core.paths import APP_NAME, APP_VERSION
from scripts.generate_splash import generate_splash_image

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "AutoFancamStudio.spec"
DIST_DIR = ROOT / "dist" / f"AutoFancamStudio_v{APP_VERSION}"
PUBLIC_DIST_DIR = ROOT / "dist" / f"AutoFancamStudio_v{APP_VERSION}_Public"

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
【核心流程與 v{APP_VERSION} 重點功能 / Workflow & v{APP_VERSION} Highlights】
------------------------------------------------------------------------
1. .afproj 專案檔存取與 0 秒免重追 (Project Save/Load & Instant Reopen):
   - 支援「檔案 → 開啟專案 (Ctrl+O) / 儲存專案 (Ctrl+S) / 另存新檔 (Ctrl+Shift+S)」及最近 10 筆專案清單，亦可直接拖放或雙擊 .afproj 檔案開啟。
   - 單檔壓縮保存原片路徑指紋、完整追蹤軌跡、IdentityBank 人臉/外觀樣本與非目標排斥清單、多段剪輯、調色、HDR→SDR、浮水印、匯出與介面狀態；重開專案 0 秒免重追且可隨時直接 Re-Lock。
   - 原片移動位置時提供 Relink 重新連結並核對解析度／時長防誤連；視窗標題顯示未儲存 * 標記，關閉或切換前自動提醒。

2. 標準 5 欄選單列、6 項檢視開關、原片↔成片切換與 0.2 秒原生啟動畫面 (5-Menu Bar, View Toggles, Source/Output Preview & Native Splash):
   - 頂部升級為標準 5 欄選單列（檔案 / 編輯 / 檢視 / 工具 / 說明）並精簡工具列去重，內建 F1 快捷鍵一覽表與 6 項可記憶檢視開關（右側屬性面板 F2、調色示波器、追蹤狀態與裁切框、九宮格 Ctrl+G、社群安全區、時間軸音訊聲浪圖）。
   - 預覽工具列最左新增「原片 ↔ 成片」分段切換按鈕（快捷鍵 F3），載入影片預設原片全畫面、追蹤完成自動切至成片；原片模式完整保留 HDR→SDR、33^3 LUT 調色、B/A 對比與白平衡滴管，已追蹤時以向量疊加顯示裁切框與追蹤框。
   - 0.2 秒原生 Splash 啟動畫面即時顯示載入狀態，內建 Windows 防雙開單實例鎖（重複點擊自動喚醒既有視窗）。
   - 匯出完成後於 Top Bar 匯出鈕旁、完成彈窗、左下狀態列、檔案選單及 [匯出設定] 最近輸出卡片提供一鍵「開啟輸出資料夾」並反白成品。
   - 支援「說明 → 檢查更新...」及右下角版本徽章自動查詢 GitHub 最新版本（離線靜默不報錯，提醒保留 models/ 資料夾）。

3. 開啟影片與起手分流 (Open Video: Trim First or Pick Target):
   點擊「開啟影片」或直接將舞台直拍／橫拍影片拖曳入視窗；載入後可選擇：
   - ✂️ 先剪輯片段：先於時間軸或 [剪輯] 分頁切段、停用或刪除無關片段（12 格 Pick Target 抽幀、單格 ↻ 重抽與 AI 追蹤均嚴格限於保留段落內）。
   - 🎯 直接全片選取目標：跳轉至 Pick Target 多影格鎖定目標人物。

4. 多段專業時間軸剪輯、拖軸聽聲、2.5s 邊界試播與片頭／片尾淡入淡出 (Timeline Pro, Audio Scrubbing, Boundary Preview & Intro/Outro Fade):
   - 音訊聲浪圖覆蓋層（自動低採樣抽音，無音軌安全略過），方便對準靜音與講話起落點。
   - 即時音訊拖軸預覽（Audio Scrubbing）：拖曳時間軸、調整段落白線邊界或點擊起止 ±0.1s 微調時即時播放防爆音短音訊片段（工具列 🎧 按鈕可隨時開關並自動記憶），輕鬆聽聲對準節拍與斷句。
   - DaVinci 風格時間軸縮放與平移（1x–20x）：Ctrl+滾輪 / Ctrl+= / Ctrl+- 縮放、中鍵拖曳或 Shift+滾輪平移、Shift+Z 一鍵還原全覽、播放自動跟隨捲動。
   - 段落邊界 Fine-Tune、▶ 頭 / ▶ 尾 2.5s 試播與非破壞性刪除：直接拖拉啟用段左右邊緣、於 [剪輯] 分頁用 ±0.10s 即時微調起止時間、點擊「▶ 頭」或「▶ 尾」試播 2.5 秒邊界（同步預覽 Intro/Outro 黑場與聲音淡出並自動停定於邊界格），或點擊段落卡 ✕ 非破壞性刪除段落（支援 Ctrl+Z 復原與一鍵重設全片，至少保留 1 個啟用段）。
   - 獨立片頭淡入 / 片尾淡出（Intro / Outro Master Fade）：獨立於段落過渡，於浮水印合成後將畫面、浮水印與音訊同步淡入／淡出純黑（0.10–5.00s，具 0.5s / 1.0s 快捷鍵；批次匯出時各段獨立套用）。
   - 快捷鍵：I / O / S / Delete（停用段），具文字輸入框防誤觸保護。
   - 追蹤完成後提供 Smart Cut Advisor 智能剪輯建議（非破壞式預覽與套用）。

5. 自動 HDR → SDR（BT.709）色調映射與 Vulkan libplacebo 3x–4x 加速 (Auto HDR → SDR & Vulkan Proxy Acceleration):
   - 自動偵測 10-bit HDR10 (PQ) 與 HLG 飯拍原片，透過 1D-Shaper + BT.2020→BT.709 + 靜態峰值 Hable 色調映射（CUDA / CPU 一致），在即時預覽、720p 代理、AI 追蹤與最終匯出四處保持色彩自然一致並輸出標準 BT.709 標籤，徹底杜絕灰白發霧與亮度呼吸閃爍；普通 SDR 片源 0% 額外開銷。
   - HDR 720p 預覽代理升級採用 Vulkan libplacebo GPU 縮放與靜態峰值 Hable GLSL Shader，速度提升 3x–4x 且 HLG 色準提升 7.8x，與最終 GPU 匯出高度一致。
   - 預覽工具列自動顯示可點按的「HDR → SDR」徽章，支援一鍵切換並納入 Undo/Redo。

6. 目標追蹤、防誤鎖、局部橋接重鎖與兩級警告 (Adaptive 1280p Tracking, Smart Converge Re-Lock & Two-Tier Warnings):
   - 遠近鏡自適應 1280p 追蹤代理：偵測到全景遠鏡小臉時自動升級至 1280p 推論並結合服裝分離度加權，大幅減少制服群舞場掉軌。
   - 三態交錯滑行狀態機（TRACKING / OCCLUDED_COAST / REACQUIRE）＋ 交錯後快速複核＆Sibling Swap ＋ 黃燈即時複核排程，嚴防交錯誤殺與靜默換人。
   - 內建舞台 LED 大螢幕防誤鎖（Anti-LED Jumbotron Guard）：體型突變過濾、同幀雙重命中留守真人與懸空門檻保護。
   - 兩級黃／紅時間軸警告分級：自動區分已平滑接回的短暫黃色提示與需人工檢視的高風險紅色警告，支援一鍵跳轉紅位。
   - 每格縮圖右上角「↻」可於所屬保留段落內獨立重抽附近時間點；「Re-Lock」預設啟用 Smart Converge 局部橋接早停（自動與後方健康軌跡無縫拼接，亦可勾選強制重追蹤至段落結尾），並支援於畫布右鍵排斥非目標人物（可隨時清除還原，不污染原始 IdentityBank）。

7. <70ms 常駐 PyAV 秒播、15s 分塊暫停不歸零、±10ms 聲畫同步與 60 步 Undo/Redo:
   - 有 Proxy 時改用常駐 PyAV 影音解碼容器池（Proxy 同步封裝 AAC 音訊）與常駐預熱 QAudioSink，實測按播放熱態回應 <70ms（提速 20x–40x），跨 15s 分塊邊界流暢 60fps、±10ms 精準聲畫同步、按停 <12ms 且 0.0ms 零尾音。
   - 15s 短塊切分 ＋ 2 路並行 ＋ 真正暫停不歸零：長於 20s 的單段自動切分為 ~15s 連續短塊，首塊完成即時入帳可用；播片期間以 Windows NtSuspendProcess（<1ms）凍結背景轉碼進度絕不歸零，停片 800ms 後無縫續跑，取消或重任務時安全回收零殭屍行程。
   - 載入影片後背景自動預讀 PTS 時間表與首 6 幀畫面（用戶拖軸即搶佔），按下播放於背景非同步啟動視訊與音訊管線（主介面 <1ms 阻塞），並以顯存縮放與過期跳幀杜絕 4K60 HDR 直播慢動作。
   - 保留段落區間 Proxy 與智能 Auto Proxy：針對 4K60、>80 Mbps 高碼率、4K 10-bit 4:2:2 及 4K 10-bit HDR 重型片源自動於背景低優先權生成 720p 短 GOP 代理；剪段覆蓋率低於 80% 時自動僅為保留段落（前後各加 ±2.5s 緩衝）建立區間代理，右鍵可隨時切換或重建。
   - 支援預覽同步 Intro/Outro 音量淡入淡出、GPU 33^3 LUT 快取、實時 4 種轉場預覽（Hard Cut / Cross Dissolve / Dip to Black / Dip to White）、右上角 LOCKED / FOLLOWING / LOST 狀態膠囊與全域 60 步 Undo/Redo（Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z）。

8. 構圖、防揮手抽動物理限幅、專業調色與浮水印 (Framing / Color / Watermark):
   - 升級版 Smart Core（單邊揮手不對稱抑制＋掉臉偏移保持）與 Stationary Lock 零相位速度／加速度物理限幅，有效消除大幅揮手與短縫隙鏡頭抽動。
   - 內建直片防手震模式（Vertical Stabilize Mode，支援原生直片與手機 rotate=90/270 Display Matrix）及動態 Auto Zoom（防舉手呼吸死區＋零黑角保護）。
   - 支援 9:16、2:3、3:2、4:5、3:4、1:1、16:9 及 Custom 自訂比例／解像度（mod-2 偶數防呆）。
   - Color 分頁提供 Histogram / Rec.709 Vectorscope 同位切換、臉部局部 Skin ROI 取樣、獨立 Color Profile（presets/color/）、Basic（含 Whites/Blacks）、7-Vector Color Slice 及 .cube 3D LUT（統一 33^3 烘焙，NumPy/CUDA/FFmpeg 一致）。
   - 浮水印支援掃描 Windows 系統字型與匯入自訂字型至 fonts/，拖曳時具 ±1.5% 水平／垂直中線磁吸輔助線。
   - 選單列提供四語即時切換（繁體中文 / English / 日本語 / 한국어）。

9. 智慧推薦與多段匯出 (Smart Auto Export / Merge & Batch Split):
   - [匯出設定] 分頁自動分析原片並推薦解像度、10-bit Codec 與碼率；支援 10 種 Codec（H.264 / H.265 8-bit & 10-bit main10 / ProRes 422 Proxy/LT/Std / DNxHR SQ/HQ/HQX / AV1）。
   - 多段剪輯支援 Merge 合併（4 種轉場＋Hard Cut 20ms 防爆音微淡入出／Cross Dissolve 交疊混音）或 Batch Split 逐段獨立輸出（自動清理檔名與取消無殘檔）；單段未剪輯且未開啟 Intro/Outro 淡入淡出時維持無損 -c:a copy 直通。

------------------------------------------------------------------------
【硬體加速與自動降級 / Hardware & CPU Fallback】
------------------------------------------------------------------------
- 建議硬體：NVIDIA RTX 3060（或以上，支援 FP16 加速）；亦完整相容 GTX 16xx 等舊顯示卡（自動啟用 FP32 安全模式防 NaN）。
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


PUBLIC_MODELS_NOTE = """
------------------------------------------------------------------------
【首次啟動 AI 模型自動下載 / First-Launch AI Model Download】
------------------------------------------------------------------------
本公開發佈套件基於開源授權合規考量，未預先內含 AI 模型權重檔。
首次啟動 AutoFancamStudio.exe 時，內建下載視窗會引導您直接從各官方上游來源下載必要模型至本機 models/ 資料夾：
- Ultralytics YOLO11n (yolo11n.pt) — GNU AGPL-3.0
- TorchVision MobileNetV3-Large (reid/mobilenet_v3_large-5c1a4163.pth) — BSD-3-Clause
- InsightFace buffalo_l (det_10g.onnx, w600k_r50.onnx) — 僅限非商業研究用途

This public release package does not pre-bundle AI model weights for license compliance.
On first launch, AutoFancamStudio.exe will guide you to download required models directly
from official upstream releases into the local models/ directory.
"""


def build_readme_text(public_release: bool = False) -> str:
    """Return portable README text, appending first-launch model download notes for public builds."""
    if public_release:
        return README_TEXT.rstrip() + "\n" + PUBLIC_MODELS_NOTE.lstrip("\n")
    return README_TEXT


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Build Windows Portable --onedir distribution for {APP_NAME} v{APP_VERSION}."
    )
    parser.add_argument(
        "--public-release",
        "--no-models",
        action="store_true",
        dest="public_release",
        help=(
            "Build a license-compliant public release without bundling models/ weights "
            f"(outputs to dist/AutoFancamStudio_v{APP_VERSION}_Public/)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    public_release = bool(args.public_release)
    target_dir = PUBLIC_DIST_DIR if public_release else DIST_DIR

    icon_path = ROOT / "assets" / "app_icon.ico"
    _ensure_icon(icon_path)
    splash_path = ROOT / "assets" / "splash.png"
    generate_splash_image(
        output_path=splash_path,
        app_name=APP_NAME,
        version=APP_VERSION,
        icon_path=icon_path,
    )
    print(f"[Build] Refreshed splash image: {splash_path} (v{APP_VERSION})", flush=True)

    ffmpeg_exe = find_ffmpeg()
    ffprobe_exe = find_ffprobe(ffmpeg_exe)
    if not ffmpeg_exe or not ffprobe_exe:
        raise FileNotFoundError(f"FFmpeg/FFprobe not found: ffmpeg={ffmpeg_exe}, ffprobe={ffprobe_exe}")

    yolo_weights: Path | None = None
    det_onnx: Path | None = None
    rec_onnx: Path | None = None
    reid_weights: Path | None = None

    if not public_release:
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
        print(f"[Build] Removing previous PyInstaller staging folder: {DIST_DIR}", flush=True)
        shutil.rmtree(DIST_DIR)
    if public_release and target_dir.exists():
        print(f"[Build] Removing previous public release folder: {target_dir}", flush=True)
        shutil.rmtree(target_dir)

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

    if public_release:
        shutil.move(str(DIST_DIR), str(target_dir))

    # Copy bundled binaries and assets into portable folder
    bin_dir = target_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ffmpeg_exe, bin_dir / "ffmpeg.exe")
    shutil.copy2(ffprobe_exe, bin_dir / "ffprobe.exe")

    assets_dir = target_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(icon_path, assets_dir / "app_icon.ico")

    models_dir = target_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    if not public_release:
        assert yolo_weights is not None and det_onnx is not None and rec_onnx is not None and reid_weights is not None
        shutil.copy2(yolo_weights, models_dir / yolo_weights.name)

        ins_out = models_dir / "insightface" / "models" / "buffalo_l"
        ins_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(det_onnx, ins_out / det_onnx.name)
        shutil.copy2(rec_onnx, ins_out / rec_onnx.name)

        reid_out = models_dir / "reid"
        reid_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(reid_weights, reid_out / reid_weights.name)

    for doc_name in ("LICENSE", "THIRD_PARTY_LICENSES.md"):
        doc_src = ROOT / doc_name
        if doc_src.is_file():
            shutil.copy2(doc_src, target_dir / doc_name)

    (target_dir / "presets" / "color").mkdir(parents=True, exist_ok=True)
    (target_dir / "fonts").mkdir(parents=True, exist_ok=True)
    (target_dir / "logs").mkdir(parents=True, exist_ok=True)

    readme_path = target_dir / "使用說明_README.txt"
    readme_path.write_text(build_readme_text(public_release=public_release), encoding="utf-8-sig")

    all_files = [p for p in target_dir.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in all_files)
    mode_tag = "Public Release (no models)" if public_release else "Full Offline Backup (with models)"
    print(
        f"[Build] Portable package ready [{mode_tag}]: {target_dir}\n"
        f"        Files: {len(all_files)} | Total size: {total_bytes / (1024**3):.2f} GB "
        f"({total_bytes / (1024**2):.1f} MB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
