"""Build portable offline Windows --onedir distribution for AutoFancam Studio v1.0.0."""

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
  {APP_NAME} v{APP_VERSION} (Windows Portable Edition / Windows 免安裝可攜版)
========================================================================

[Important Before Running / 重要提醒]
1. Extract the entire folder before running. Do NOT launch inside a ZIP preview window.
   請先「完整解壓縮」整個資料夾至一般目錄，切勿於 ZIP 壓縮檔預覽視窗內直接雙擊執行。
   (Avoid C:\\Program Files so the app can save logs, presets, and optional local data.)
   （建議避開 C:\\Program Files，以便正常寫入設定、紀錄與可選的本機資料。）

2. Windows Defender SmartScreen Bypass / SmartScreen 提示處理方式:
   If Windows SmartScreen appears on first launch ("Windows protected your PC"):
   -> Click "More info" -> Click "Run anyway".
   首次執行 AutoFancamStudio.exe 時，若出現「Windows 已保護您的電腦」藍色視窗：
   -> 點擊「其他資訊 (More info)」-> 再點擊「仍要執行 (Run anyway)」。

------------------------------------------------------------------------
[Workflow & v{APP_VERSION} Highlights / 核心流程與 v{APP_VERSION} 重點功能]
------------------------------------------------------------------------

1. 100% Free, Open-Source & Offline Portable (Windows x64)
   - Licensed under GNU AGPL-3.0, standalone no-install Windows portable archive.
   - First launch downloads official AI model weights into models/ with dual-fallback HTTPS
     verification (certifi Mozilla CA bundle + automatic OS certificate-store fallback).
   - Runs completely offline after setup — zero cloud uploads of videos or photos.
   - 採用 GNU AGPL-3.0 授權，提供 Windows 獨立免安裝可攜版；首次啟動自動從官方上游下載
     AI 模型（內建 certifi + 系統憑證庫雙重 SSL 防錯），下載後全程離線運算、絕不上傳雲端。

2. K-Pop Stage AI Tracking Pipeline
   - Combines YOLO11n person detection, MobileNetV3-Large + 4-Stripe Lab-L luminance &
     HSV / Lab-ab clothing Re-ID (robust under harsh stage lighting washes), and
     InsightFace ArcFace face recognition.
   - Includes adaptive 1280p wide-stage proxy tracking, three-state crossing state machine
     (TRACKING / OCCLUDED_COAST / REACQUIRE), post-crossing verification & Sibling Swap,
     and Anti-LED jumbotron rejection.
   - 結合 YOLO11n、MobileNetV3-Large + 4-Stripe Lab-L 明度與 HSV / Lab-ab 服裝 Re-ID
     及 InsightFace ArcFace；內建自適應 1280p 寬舞台追蹤、三態交錯狀態機、交錯後驗證與
     同團防誤認（Sibling Swap），以及 Anti-LED 大螢幕防誤鎖。

3. Pure-CPU Offline Bidirectional Tracklet Stitching
   - Runs strictly in RAM after Pass 1 AI inference (zero extra VRAM / zero extra GPU calls).
   - Splits raw tracklets at crossing, scale, or identity boundaries, propagates verified
     appearance bidirectionally, and solves a global DAG/Viterbi path to eliminate one-way
     drift and bridge occluded gaps.
   - Pass 1 推理完成後全程於 RAM 純 CPU 執行（零額外 VRAM 與 GPU 推理），自動切分純淨
     軌跡段並雙向傳播特徵、全域 DAG/Viterbi 求解，消除單向漂移並修補遮擋空窗。

4. Timeline Confidence Ribbon, "?" Badges & Bidirectional Local Re-Lock
   - High-confidence green timeline ribbon + clickable "?" low-confidence badges
     (Alt+Left / Alt+Right quick jump).
   - Fix brief target swaps via bidirectional local Re-Lock from any frame without
     re-running the entire video (Smart Converge local bridge by default, optional full
     re-track to segment end). Right-click canvas to exclude non-target people.
     ManualAnchor edits persist in .afproj.
   - 時間軸顯示高信心綠帶與可點擊的「?」低信心標記（支援 Alt+Left / Alt+Right 跳轉）；
     於任一影格執行雙向局部 Re-Lock 即可重新橋接、無需重跑整片；可於畫布右鍵排斥非目標
     人物，手動錨點（ManualAnchor）完整寫入 .afproj。

5. Optional Offline Face DB (100% Optional, Privacy-First)
   - Completely optional with zero mandatory steps (0-pick auto-start supported).
   - Drag and drop .jpg / .jpeg / .jfif / .png / .webp / .bmp photos (ignores <10%
     background faces, rejects group shots) with same-group teammate Impostor Margin.
   - Strict dual-track isolation from session Body/Clothing Re-ID to avoid outfit-change
     contamination. Saves only 512-d float32 embeddings and 128x128 avatar thumbnails —
     never original full-resolution photos.
   - 100% 可選、零強制步驟（支援 0-pick 自動開跑）。支援拖放 .jpg/.jpeg/.jfif/.png/
     .webp/.bmp 參考相片（自動忽略 <10% 背景小臉並排除多人合照），具備同團 Impostor Margin
     防誤鎖與 Body Re-ID 嚴格雙軌隔離；僅儲存 512 維 float32 特徵與 128x128 縮圖，絕不保留原圖。

6. Cinema-Grade Stabilization & Non-Destructive Multi-Segment Editing
   - One-Euro adaptive filtering, Stationary Lock kinematic clamping, Vertical Stabilize Mode
     (native portrait & rotate=90/270 Display Matrix), Smart Core anti-arm-sway damping,
     smooth face-anchored head-top guard & 2-frame spike protection (prevents overhead arm
     raise Y-axis jerks without clipping real jumps), and anti-breathing Dynamic Auto Zoom.
   - Open Video offers "Trim First" or "Pick Target" (12-frame picker & per-tile refresh stay
     within enabled segments). Non-destructive timeline editing (I / O / S / Del), background
     audio waveform, real-time audio scrubbing (headphones toggle), 1x-20x zoom/pan
     (Ctrl+Wheel / Shift+Wheel / Shift+Z), edge fine-tune (+-0.10s), 2.5s head/tail boundary
     preview, Smart Cut Advisor, 4 live transitions, and post-watermark Intro/Outro black fades.
   - 支援 One-Euro 平滑濾波、Stationary Lock 定點鎖定、Vertical Lock 直片防手震（含
     rotate=90/270）、Smart Core 防手臂擺動、Y 軸防舉手抽動與單雙幀尖峰保護（不裁切真實跳躍），
     以及防呼吸感動態自動縮放。支援 I/O/S/Del 非破壞性多段剪輯、指定片段選目標、波形圖、
     拖軸聽聲、1x-20x 縮放平移、邊界微調與 2.5 秒試播、Smart Cut Advisor、4 種轉場及
     浮水印後片頭／片尾同步黑場淡入淡出。

7. <70ms PyAV Playback, Vulkan libplacebo HDR->SDR Proxy & Color Scopes
   - Resident PyAV container pool + pre-warmed QAudioSink delivers <70ms hot start,
     +-10ms WASAPI A/V sync, and ~0ms stop tail.
   - Background 15s chunked 720p proxy encoding with 2-way parallelism and Windows
     NtSuspendProcess zero-reset pause/resume during playback; auto-proxy triggers on heavy
     4K60 / >80Mbps / 10-bit 4:2:2 / HDR footage.
   - Auto HDR10 (PQ) & HLG -> SDR (BT.709) tone mapping with Vulkan libplacebo GPU proxies
     (3x-4x faster, static-peak Hable parity across Preview, Proxy, Tracking, and Export).
   - Instant [ Source | Output ] toggle (F3), RGB/Luma Histogram, Rec.709 Vectorscope with
     draggable Skin ROI, 7-Vector Color Slice, 33^3 .cube LUT grading, system/custom fonts
     (fonts/) & PNG watermarks with +-1.5% center snap guides, 9:16 / 2:3 / 3:2 / 4:5 / 3:4 /
     1:1 / 16:9 / Custom mod-2 aspects, and 60-step global Undo/Redo.
   - 常駐 PyAV 容器池與預熱 QAudioSink 實現 <70ms 秒播、+-10ms 聲畫同步與零尾音；15s 短塊
     代理支援真正暫停不歸零。支援 4K60 10-bit HDR10 (PQ) / HLG 自動轉 BT.709 SDR（Vulkan
     libplacebo 3x-4x 加速，靜態峰值 Hable 四端一致）。內建 F3 原片／成片切換、直方圖與
     Rec.709 矢量示波器、7 向量調色、33^3 .cube LUT、自訂字型／PNG 浮水印（含中線磁吸）、
     多種輸出比例與 60 步全域復原／重做。

8. .afproj Fast Project Save/Load & Hardware NVENC Export
   - Atomic gzip JSON .afproj archives (schema_version=1, zero pickle, zero Qt) reopen
     18k-frame projects in <0.1s while keeping trajectories, IdentityBank, ManualAnchor,
     trims, grading, watermarks, and UI state. Includes Relink verification for moved videos,
     recent 10 projects, and drag-and-drop / Ctrl+O / Ctrl+S / Ctrl+Shift+S.
   - Smart Auto Export recommends resolution, codec, and bitrate; 10 codecs supported
     (H.264, H.265 8-bit/10-bit main10, ProRes 422 Proxy/LT/Std, DNxHR SQ/HQ/HQX, AV1).
     Merge (4 transitions + 20ms anti-pop micro-fade) or Batch Split export; lossless
     -c:a copy when untrimmed without Intro/Outro fades. One-click "Open Output Folder".
   - .afproj 原子寫入 gzip JSON（schema_version=1，無 pickle／無 Qt），18,000 幀專案 <0.1s
     秒開續剪，支援原片移動 Relink 檢查與最近專案清單。匯出支援 10 種編碼、智慧推薦參數、
     合併／批次分割輸出、無損 -c:a copy 及一鍵開啟輸出資料夾。

9. Native Dark Splash, 5-Menu Bar & 4-Language UI
   - Custom 0.4s native PySide6 dark splash screen, Windows single-instance mutex,
     5-column Menu Bar (File / Edit / View / Tools / Help), 6 persistent View toggles
     (Inspector F2, Scopes, Tracking Overlay, Rule-of-Thirds Ctrl+G, Safe Zone, Waveform),
     F1 shortcut guide, and background GitHub Update Checker (silent when offline).
   - Exact 4-language parity: English / 繁體中文 / 日本語 / 한국어 (670 UI strings, 166 tooltips).
   - 全新 0.4 秒 PySide6 原生深色啟動畫面與單一實例防雙開鎖；5 欄選單列、6 項可記憶檢視開關、
     F1 快捷鍵表、背景更新檢查，以及完整四語同步介面（670 條文字、166 條提示說明）。

------------------------------------------------------------------------
[System Requirements & Hardware Fallback / 系統需求與硬體降級]
------------------------------------------------------------------------
- OS: Windows 10 / 11 (64-bit)
- Recommended GPU: NVIDIA RTX 3060 12GB+ (FP16 acceleration).
  GTX 16xx / Pascal GPUs are supported in automatic safe FP32 mode (NaN protection).
- RAM: 16 GB+ recommended for 4K60 footage (8 GB minimum).
- Automatic CPU Fallback: If no NVIDIA GPU is detected or VRAM is insufficient, the app
  automatically switches to CPU mode ("Mode: CPU Fallback" in bottom-right status bar).
- Manual CPU test flag: AutoFancamStudio.exe --force-cpu
- 建議配置：Windows 10/11 (64-bit)、NVIDIA RTX 3060 12GB+（FP16 加速；GTX 16xx / Pascal
  自動啟用 FP32 安全模式）、16 GB+ RAM。若無 NVIDIA 顯示卡或顯存不足，右下角會顯示
  Mode: CPU Fallback 並自動安全降級至 CPU 模式，亦可加 --force-cpu 參數強制測試。

------------------------------------------------------------------------
[Licensing & Model Notices / 授權與模型聲明]
------------------------------------------------------------------------
- Source Code: GNU Affero General Public License v3.0 (GNU AGPL-3.0) — see LICENSE.
- Third-Party Notices: see THIRD_PARTY_LICENSES.md.
- InsightFace buffalo_l pretrained weights (det_10g.onnx, w600k_r50.onnx) are licensed
  strictly for non-commercial research purposes and are never bundled in public releases.
- 原始碼採用 GNU AGPL-3.0 授權（見 LICENSE）；第三方聲明見 THIRD_PARTY_LICENSES.md。
  InsightFace buffalo_l 權重僅限非商業研究用途，本公開發佈包絕不包含或重新分發該權重。

------------------------------------------------------------------------
[Troubleshooting & Support / 問題回報與聯絡]
------------------------------------------------------------------------
If anything goes wrong, please send back the diagnostic log file generated at:
如遇到異常或閃退，請將執行後產生的診斷紀錄檔傳回給開發者：
  logs/autofancam.log

GitHub:  https://github.com/maplensakura/AutoFancamStudio
Creator: https://x.com/maplensakura
Support: https://buymeacoffee.com/maplensakura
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
[First-Launch AI Model Download / 首次啟動 AI 模型自動下載]
------------------------------------------------------------------------
This public release package does not pre-bundle AI model weights for license compliance.
On first launch, AutoFancamStudio.exe guides you to download required models directly
from official upstream releases into the local models/ directory (with certifi + OS CA
store dual-fallback HTTPS verification):
- Ultralytics YOLO11n (yolo11n.pt) — GNU AGPL-3.0
- TorchVision MobileNetV3-Large (reid/mobilenet_v3_large-5c1a4163.pth) — BSD-3-Clause
- InsightFace buffalo_l (det_10g.onnx, w600k_r50.onnx) — Non-commercial research only

本公開發佈套件基於開源授權合規考量，未預先內含 AI 模型權重檔。
首次啟動 AutoFancamStudio.exe 時，內建下載視窗會引導您直接從官方上游來源下載必要模型至
本機 models/ 資料夾（內建 certifi + 系統憑證庫雙重 HTTPS 驗證機制）：
- Ultralytics YOLO11n (yolo11n.pt) — GNU AGPL-3.0
- TorchVision MobileNetV3-Large (reid/mobilenet_v3_large-5c1a4163.pth) — BSD-3-Clause
- InsightFace buffalo_l (det_10g.onnx, w600k_r50.onnx) — 僅限非商業研究用途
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

    if not public_release:
        models_dir = target_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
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
    if not public_release:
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
