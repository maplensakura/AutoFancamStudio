"""Quick Re-Lock Fix Dialog: click target person (or manual point) on the source frame."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.sampler import PersonDetection, YOLOPersonDetector
from ui.i18n import tip, tr
from ui.workers import SingleFrameDetectWorker


class _ReLockCanvas(QWidget):
    """Displays source frame + YOLO boxes and captures click-to-relock."""

    def __init__(self, frame_bgr: np.ndarray, parent=None) -> None:
        super().__init__(parent)
        self.frame_bgr = frame_bgr
        h, w = frame_bgr.shape[:2]
        self.src_w = w
        self.src_h = h
        self.detections: list[PersonDetection] = []
        self.selected_det: PersonDetection | None = None
        self.manual_center: tuple[float, float] | None = None

        max_w, max_h = 980, 560
        self._scale = min(max_w / float(max(1, w)), max_h / float(max(1, h)), 1.0)
        disp_w = max(2, int(round(w * self._scale)))
        disp_h = max(2, int(round(h * self._scale)))
        resized = cv2.resize(frame_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, disp_w, disp_h, disp_w * 3, QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self.setFixedSize(disp_w, disp_h)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_detections(self, dets: list[PersonDetection]) -> None:
        self.detections = dets
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        sx = event.position().x() / max(1e-6, self._scale)
        sy = event.position().y() / max(1e-6, self._scale)

        hits = [
            d
            for d in self.detections
            if d.bbox[0] <= sx <= d.bbox[2] and d.bbox[1] <= sy <= d.bbox[3]
        ]
        if hits:
            chosen = min(hits, key=lambda d: d.area)
            self.selected_det = chosen
            bx1, by1, bx2, by2 = chosen.bbox
            self.manual_center = (0.5 * (bx1 + bx2), by1 + 0.42 * (by2 - by1))
        else:
            self.selected_det = None
            self.manual_center = (
                max(0.0, min(float(self.src_w - 1), sx)),
                max(0.0, min(float(self.src_h - 1), sy)),
            )
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.drawPixmap(0, 0, self._pixmap)
        p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))

        for d in self.detections:
            x1 = d.bbox[0] * self._scale
            y1 = d.bbox[1] * self._scale
            x2 = d.bbox[2] * self._scale
            y2 = d.bbox[3] * self._scale
            is_sel = self.selected_det is not None and d.det_id == self.selected_det.det_id
            color = QColor("#22C55E") if is_sel else QColor("#F59E0B")
            p.setPen(QPen(color, 2.8 if is_sel else 1.6))
            p.setBrush(QColor(34, 197, 94, 45) if is_sel else Qt.BrushStyle.NoBrush)
            p.drawRect(int(x1), int(y1), int(max(4.0, x2 - x1)), int(max(4.0, y2 - y1)))
            p.drawText(int(x1 + 4), int(max(14.0, y1 - 4)), f"[{d.det_id}]")

        if self.manual_center is not None:
            mx = self.manual_center[0] * self._scale
            my = self.manual_center[1] * self._scale
            p.setPen(QPen(QColor("#22C55E"), 2.5))
            p.setBrush(QColor("#22C55E"))
            p.drawEllipse(int(mx - 6), int(my - 6), 12, 12)


class ReLockDialog(QDialog):
    """Lets the user click the right person on the uncropped frame to fix a segment."""

    def __init__(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        pts: float,
        detector: YOLOPersonDetector | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._frame_index = int(frame_index)
        self._pts = float(pts)
        self._worker: SingleFrameDetectWorker | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        self.lbl_info = QLabel()
        self.lbl_info.setObjectName("MutedLabel")
        self.lbl_info.setWordWrap(True)
        root.addWidget(self.lbl_info)

        self.canvas = _ReLockCanvas(frame_bgr)
        root.addWidget(self.canvas, 0, Qt.AlignmentFlag.AlignCenter)

        bottom = QHBoxLayout()
        self.lbl_status = QLabel()
        self.lbl_status.setObjectName("MutedLabel")
        bottom.addWidget(self.lbl_status, 1)

        self.btn_cancel = QPushButton()
        self.btn_cancel.clicked.connect(self.reject)
        bottom.addWidget(self.btn_cancel)

        self.btn_apply = QPushButton()
        self.btn_apply.setObjectName("SuccessButton")
        self.btn_apply.clicked.connect(self._on_apply)
        bottom.addWidget(self.btn_apply)
        root.addLayout(bottom)

        self.retranslate_ui()
        self.lbl_status.setText(tr("relock.detecting"))

        self._worker = SingleFrameDetectWorker(frame_bgr, detector=detector, parent=self)
        self._worker.finished_ok.connect(self._on_dets_ready)
        self._worker.failed.connect(
            lambda err: self.lbl_status.setText(tr("relock.yolo_unavailable", err=err))
        )
        self._worker.start()

    def retranslate_ui(self) -> None:
        self.setWindowTitle(
            tr("relock.window_title", frame=self._frame_index, pts=self._pts)
        )
        self.lbl_info.setText(tr("relock.info", frame=self._frame_index, pts=self._pts))
        self.btn_cancel.setText(tr("relock.cancel"))
        self.btn_apply.setText(tr("relock.apply"))
        self.btn_apply.setToolTip(tip("relock.apply"))

    def _on_dets_ready(self, dets: list[PersonDetection]) -> None:
        self._worker = None
        self.canvas.set_detections(dets)
        self.lbl_status.setText(tr("relock.detected", n=len(dets)))

    def _on_apply(self) -> None:
        if self.canvas.manual_center is None:
            self.lbl_status.setText(tr("relock.click_first"))
            return
        self.accept()

    @property
    def selected_center(self) -> tuple[float, float] | None:
        return self.canvas.manual_center

    @property
    def selected_bbox(self) -> tuple[float, float, float, float] | None:
        return self.canvas.selected_det.bbox if self.canvas.selected_det is not None else None

    def closeEvent(self, event) -> None:
        if self._worker is not None:
            self._worker.wait()
        super().closeEvent(event)
