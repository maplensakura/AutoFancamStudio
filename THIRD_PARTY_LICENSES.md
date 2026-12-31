# Third-Party Licenses & Model Notices

AutoFancam Studio is licensed under the **GNU Affero General Public License v3.0 (GNU AGPL-3.0)** (see [LICENSE](LICENSE)).

This project integrates or interacts with the following third-party open-source software libraries, binaries, and pretrained AI models. Each component remains subject to its respective license terms.

---

## Summary Table

| Component | Purpose | License | Upstream Project |
| :--- | :--- | :--- | :--- |
| **Ultralytics YOLO (`yolo11n.pt`)** | Person detection & tracking backbone | GNU AGPL-3.0 | https://github.com/ultralytics/ultralytics |
| **FFmpeg / FFprobe** (`9.1-full_build-www.gyan.dev`) | Hardware/software video decoding, filtering, encoding & audio muxing | GNU GPL v3+ (`--enable-gpl --enable-version3`) | https://ffmpeg.org/ / https://www.gyan.dev/ffmpeg/builds/ |
| **PySide6 (Qt for Python)** | Cross-platform desktop GUI framework | GNU LGPL-3.0 | https://wiki.qt.io/Qt_for_Python |
| **PyTorch & TorchVision (`mobilenet_v3_large`)** | GPU tensor acceleration & appearance Re-ID backbone | BSD-3-Clause | https://github.com/pytorch/pytorch |
| **OpenCV (`opencv-python`)** | Image processing & computer vision utilities | Apache-2.0 | https://github.com/opencv/opencv |
| **PyAV (`av`)** | Pythonic FFmpeg bindings for VFR-safe decoding | BSD-3-Clause | https://github.com/PyAV-Org/PyAV |
| **ONNX Runtime (`onnxruntime-gpu` / `onnxruntime`)** | ONNX inference engine for face models | MIT | https://github.com/microsoft/onnxruntime |
| **NumPy** | Numerical array computing | BSD-3-Clause | https://github.com/numpy/numpy |
| **SciPy** | Signal processing & filtering | BSD-3-Clause | https://github.com/scipy/scipy |
| **scikit-image** | Image transformation utilities | BSD-3-Clause | https://github.com/scikit-image/scikit-image |
| **Pillow (PIL)** | Watermark & icon rendering | HPND / MIT-CMU | https://github.com/python-pillow/Pillow |
| **InsightFace (Python library)** | Face analysis wrapper code | MIT | https://github.com/deepinsight/insightface |
| **InsightFace Pretrained Models (`buffalo_l`)** | ArcFace face detection & recognition (`det_10g.onnx`, `w600k_r50.onnx`) | **Non-Commercial Research Purposes Only** | https://github.com/deepinsight/insightface |

---

## Important Notices

### 1. InsightFace Pretrained Models (`buffalo_l`) — Non-Commercial Research Only
- While the InsightFace Python package source code is MIT-licensed, the pretrained **`buffalo_l`** model weights (`det_10g.onnx`, `w600k_r50.onnx`) are made available by InsightFace **strictly for non-commercial research purposes**.
- Accordingly, **AutoFancam Studio's public GitHub repository and public release packages (`--public-release`) do NOT include or redistribute InsightFace model weights**.
- On first launch, the built-in AI Model Setup dialog explicitly notifies users of this restriction and downloads the weights directly from the official InsightFace GitHub release (`https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip`) only after user confirmation.
- If you intend to use AutoFancam Studio in a commercial workflow, you must disable InsightFace (`Face: Off (Body Re-ID Only)`) or obtain an appropriate commercial license directly from InsightFace.

### 2. Ultralytics YOLO (`GNU AGPL-3.0`)
- AutoFancam Studio uses `ultralytics` and YOLO11n (`yolo11n.pt`), distributed under the **GNU AGPL-3.0** license. AutoFancam Studio is therefore also distributed under **GNU AGPL-3.0**.

### 3. FFmpeg / FFprobe (`GNU GPL v3+`)
- Portable Windows builds bundle static `bin/ffmpeg.exe` and `bin/ffprobe.exe` copied directly from the developer's packaging environment via `build_v1_portable.py` (`core.env_check.find_ffmpeg()` / `find_ffprobe()`).
- **Bundled Version**: `ffmpeg version 9.1-full_build-www.gyan.dev` and `ffprobe version 9.1-full_build-www.gyan.dev` (built with `gcc 16.2.0 (Rev6, Built by MSYS2 project)`).
- **Key Build Flags**: `--enable-gpl --enable-version3 --enable-static` (including `libx264`, `libx265`, `libplacebo`, `vulkan`, `nvenc`, `nvdec`, etc.). Because GPL v3 and version-3 libraries are enabled, the bundled binaries are distributed under the **GNU General Public License v3 or later (GPLv3+)**.
- **Upstream Build Source**: Gyan.dev FFmpeg Builds (`ffmpeg-9.1-full_build`, WinGet package `Gyan.FFmpeg`) — https://www.gyan.dev/ffmpeg/builds/ (GitHub mirror: https://github.com/GyanD/codexffmpeg/releases).
- **Corresponding Official Source Code**: Official FFmpeg `9.1` source code is available at https://ffmpeg.org/download.html#get-sources and https://git.ffmpeg.org/ffmpeg.git (tag `n9.1`). Build scripts and third-party library source details for Gyan.dev releases are published on https://www.gyan.dev/ffmpeg/builds/.

### 4. PySide6 / Qt (`GNU LGPL-3.0`)
- PySide6 and Qt libraries are dynamically linked under the **GNU LGPL-3.0** license. Users may replace the Qt/PySide6 shared libraries in `--onedir` portable distributions in accordance with LGPL-3.0 terms.
