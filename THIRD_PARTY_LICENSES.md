# Third-Party Licenses & Model Notices

AutoFancam Studio is licensed under the **GNU Affero General Public License v3.0 (GNU AGPL-3.0)** (see [LICENSE](LICENSE)).

This project integrates or interacts with the following third-party open-source software libraries, binaries, and pretrained AI models. Each component remains subject to its respective license terms.

---

## Summary Table

| Component | Purpose | License | Upstream Project |
| :--- | :--- | :--- | :--- |
| **Ultralytics YOLO (`yolo11n.pt`)** | Person detection & tracking backbone | GNU AGPL-3.0 | https://github.com/ultralytics/ultralytics |
| **FFmpeg / FFprobe** | Hardware/software video decoding, filtering, encoding & audio muxing | GNU GPL v2 / v3 (build-dependent) | https://ffmpeg.org/ |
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

### 3. FFmpeg / FFprobe (`GNU GPL`)
- Portable Windows builds bundle FFmpeg/FFprobe binaries. Depending on the FFmpeg build flags (such as `libx264`, `libx265`), FFmpeg binaries are distributed under the **GNU GPL v2/v3**. Full FFmpeg source code and build information are available at https://ffmpeg.org/.

### 4. PySide6 / Qt (`GNU LGPL-3.0`)
- PySide6 and Qt libraries are dynamically linked under the **GNU LGPL-3.0** license. Users may replace the Qt/PySide6 shared libraries in `--onedir` portable distributions in accordance with LGPL-3.0 terms.
