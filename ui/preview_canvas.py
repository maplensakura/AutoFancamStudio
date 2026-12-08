"""Center Live Preview Canvas with Rule-of-Thirds, Safe Zone, WB Eyedropper, Before/After, and Watermark Drag."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRect, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.color_grade import (
    ColorGradeParams,
    WhiteBalancePickResult,
    apply_grade,
    pick_white_balance,
)
from core.transform import TransformParams, transform_frame
from core.watermark import WatermarkConfig, WatermarkRenderer


class _CanvasDisplay(QWidget):
    """Paints the proxy preview pixmap + Rule-of-Thirds + Safe Zone + interactive mouse modes."""

    eyedropper_clicked = Signal(int, int)  # pixel coords in ungraded proxy preview
    watermark_dragged = Signal(float, float)  # normalized (custom_x, custom_y)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self._draw_rect = QRect()
        self._preview_w = 0
        self._preview_h = 0
        self.show_thirds = False
        self.show_safe_zone = False
        self.eyedropper_active = False
        self.watermark_draggable = False
        self._dragging_wm = False
        self.setMinimumSize(360, 420)
        self.setMouseTracking(True)

    def set_preview_image(self, rgb_img: np.ndarray) -> None:
        h, w = rgb_img.shape[:2]
        self._preview_w = w
        self._preview_h = h
        qimg = QImage(rgb_img.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self.update()

    def clear_preview(self) -> None:
        self._pixmap = None
        self._preview_w = 0
        self._preview_h = 0
        self.update()

    def set_eyedropper_active(self, active: bool) -> None:
        self.eyedropper_active = active
        if active:
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif self.watermark_draggable:
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def set_watermark_draggable(self, draggable: bool) -> None:
        self.watermark_draggable = draggable
        if not self.eyedropper_active:
            self.setCursor(
                Qt.CursorShape.SizeAllCursor if draggable else Qt.CursorShape.ArrowCursor
            )

    def _compute_draw_rect(self) -> QRect:
        if self._pixmap is None or self._pixmap.isNull():
            return QRect()
        pw = self._pixmap.width()
        ph = self._pixmap.height()
        aw = max(1, self.width() - 16)
        ah = max(1, self.height() - 16)
        scale = min(aw / float(pw), ah / float(ph))
        dw = max(2, int(round(pw * scale)))
        dh = max(2, int(round(ph * scale)))
        dx = (self.width() - dw) // 2
        dy = (self.height() - dh) // 2
        return QRect(dx, dy, dw, dh)

    def _widget_to_preview_norm(self, x: float, y: float) -> tuple[float, float] | None:
        r = self._draw_rect
        if r.isNull() or r.width() <= 0 or r.height() <= 0:
            return None
        if not r.contains(int(round(x)), int(round(y))):
            return None
        nx = max(0.0, min(1.0, (x - r.left()) / float(r.width())))
        ny = max(0.0, min(1.0, (y - r.top()) / float(r.height())))
        return (nx, ny)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        norm = self._widget_to_preview_norm(event.position().x(), event.position().y())
        if norm is None:
            return
        if self.eyedropper_active:
            px = min(self._preview_w - 1, max(0, int(round(norm[0] * (self._preview_w - 1)))))
            py = min(self._preview_h - 1, max(0, int(round(norm[1] * (self._preview_h - 1)))))
            self.eyedropper_clicked.emit(px, py)
            return
        if self.watermark_draggable:
            self._dragging_wm = True
            self.watermark_dragged.emit(norm[0], norm[1])

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._dragging_wm:
            return
        r = self._draw_rect
        if r.isNull() or r.width() <= 0 or r.height() <= 0:
            return
        nx = max(0.02, min(0.98, (event.position().x() - r.left()) / float(r.width())))
        ny = max(0.02, min(0.98, (event.position().y() - r.top()) / float(r.height())))
        self.watermark_dragged.emit(nx, ny)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging_wm = False

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#121215"))

        if self._pixmap is None or self._pixmap.isNull():
            p.setPen(QColor("#71717A"))
            p.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Drop a video here or click 'Open Video' to start",
            )
            return

        r = self._compute_draw_rect()
        self._draw_rect = r
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawPixmap(r, self._pixmap)

        # Frame border
        p.setPen(QPen(QColor("#34343C"), 1))
        p.drawRect(r)

        if self.show_thirds:
            p.setPen(QPen(QColor(255, 255, 255, 110), 1, Qt.PenStyle.DashLine))
            for k in (1, 2):
                vx = int(round(r.left() + r.width() * (k / 3.0)))
                hy = int(round(r.top() + r.height() * (k / 3.0)))
                p.drawLine(vx, r.top(), vx, r.bottom())
                p.drawLine(r.left(), hy, r.right(), hy)

        if self.show_safe_zone:
            # Outer action-safe (5%) + inner title/social-safe (10% / bottom UI margin)
            p.setPen(QPen(QColor(59, 130, 246, 175), 1.4, Qt.PenStyle.DashDotLine))
            mx5 = int(round(r.width() * 0.05))
            my5 = int(round(r.height() * 0.05))
            p.drawRect(r.adjusted(mx5, my5, -mx5, -my5))

            p.setPen(QPen(QColor(34, 197, 94, 165), 1.2, Qt.PenStyle.DotLine))
            mx10 = int(round(r.width() * 0.10))
            my12 = int(round(r.height() * 0.12))
            my_bot = int(round(r.height() * 0.18))
            p.drawRect(r.adjusted(mx10, my12, -mx10, -my_bot))


class PreviewCanvas(QWidget):
    """Live proxy preview panel integrating core.transform, core.color_grade, and core.watermark."""

    white_balance_picked = Signal(object)  # WhiteBalancePickResult
    eyedropper_mode_changed = Signal(bool)
    watermark_dragged = Signal(float, float)  # normalized custom_x, custom_y
    compare_changed = Signal(bool)

    def __init__(self, proxy_max_dim: int = 720, parent=None) -> None:
        super().__init__(parent)
        self.proxy_max_dim = proxy_max_dim
        self._wm_renderer = WatermarkRenderer()
        self._last_ungraded_bgr: np.ndarray | None = None
        self._compare_hold = False
        self._compare_toggle = False

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._hide_toast)

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        bar = QFrame()
        bar.setObjectName("PanelCard")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(10, 6, 10, 6)
        bl.setSpacing(8)

        self.btn_thirds = QPushButton("Rule of Thirds")
        self.btn_thirds.setCheckable(True)
        self.btn_thirds.toggled.connect(self._on_thirds_toggled)
        bl.addWidget(self.btn_thirds)

        self.btn_safe = QPushButton("Safe Zone")
        self.btn_safe.setCheckable(True)
        self.btn_safe.toggled.connect(self._on_safe_toggled)
        bl.addWidget(self.btn_safe)

        self.btn_eyedropper = QPushButton("WB Eyedropper")
        self.btn_eyedropper.setCheckable(True)
        self.btn_eyedropper.toggled.connect(self.set_eyedropper_mode)
        bl.addWidget(self.btn_eyedropper)

        self.btn_compare = QPushButton("Before / After (Hold)")
        self.btn_compare.setCheckable(True)
        self.btn_compare.pressed.connect(self._on_compare_pressed)
        self.btn_compare.released.connect(self._on_compare_released)
        self.btn_compare.toggled.connect(self._on_compare_toggled)
        bl.addWidget(self.btn_compare)

        bl.addStretch(1)

        self.lbl_badge = QLabel("ORIGINAL")
        self.lbl_badge.setObjectName("OriginalBadge")
        self.lbl_badge.hide()
        bl.addWidget(self.lbl_badge)

        self.lbl_info = QLabel("No video loaded")
        self.lbl_info.setObjectName("MutedLabel")
        bl.addWidget(self.lbl_info)
        root.addWidget(bar)

        self.display = _CanvasDisplay()
        self.display.eyedropper_clicked.connect(self._on_canvas_eyedropper_click)
        self.display.watermark_dragged.connect(self.watermark_dragged)
        root.addWidget(self.display, 1)

        self.lbl_toast = QLabel("")
        self.lbl_toast.setObjectName("ToastWarning")
        self.lbl_toast.setWordWrap(True)
        self.lbl_toast.hide()
        root.addWidget(self.lbl_toast)

    def _on_thirds_toggled(self, checked: bool) -> None:
        self.display.show_thirds = checked
        self.display.update()

    def _on_safe_toggled(self, checked: bool) -> None:
        self.display.show_safe_zone = checked
        self.display.update()

    def set_eyedropper_mode(self, active: bool) -> None:
        if self.btn_eyedropper.isChecked() != active:
            self.btn_eyedropper.blockSignals(True)
            self.btn_eyedropper.setChecked(active)
            self.btn_eyedropper.blockSignals(False)
        self.display.set_eyedropper_active(active)
        self.eyedropper_mode_changed.emit(active)

    def _on_compare_pressed(self) -> None:
        self._compare_hold = True
        self._update_compare_badge()

    def _on_compare_released(self) -> None:
        self._compare_hold = False
        self._update_compare_badge()

    def _on_compare_toggled(self, checked: bool) -> None:
        self._compare_toggle = checked
        self._update_compare_badge()

    def _update_compare_badge(self) -> None:
        bypass = self._compare_hold or self._compare_toggle
        self.lbl_badge.setVisible(bypass)
        self.compare_changed.emit(bypass)

    @property
    def bypass_grade(self) -> bool:
        return self._compare_hold or self._compare_toggle

    def show_warning_toast(self, message: str, duration_ms: int = 4500) -> None:
        self.lbl_toast.setText(message)
        self.lbl_toast.show()
        self._toast_timer.start(duration_ms)

    def _hide_toast(self) -> None:
        self.lbl_toast.hide()

    def _on_canvas_eyedropper_click(self, px: int, py: int) -> None:
        if self._last_ungraded_bgr is None:
            return
        res: WhiteBalancePickResult = pick_white_balance(self._last_ungraded_bgr, px, py)
        if res.clipped_warning and res.warning_message:
            self.show_warning_toast(res.warning_message)
        self.set_eyedropper_mode(False)
        self.white_balance_picked.emit(res)

    def render_frame(
        self,
        source_bgr: np.ndarray,
        src_full_w: int,
        src_full_h: int,
        center_full_xy: tuple[float, float],
        transform_params: TransformParams,
        grade_params: ColorGradeParams,
        watermark_cfg: WatermarkConfig,
        frame_state: str = "",
    ) -> None:
        """Render proxy preview using exact core transform, grade, and watermark pipelines."""
        sh, sw = source_bgr.shape[:2]
        sx = sw / float(max(1, src_full_w))
        sy = sh / float(max(1, src_full_h))
        proxy_center = (center_full_xy[0] * sx, center_full_xy[1] * sy)

        # Scale output dims to fast ~720p preview proxy while keeping exact aspect ratio
        out_w = max(2, int(transform_params.output_width))
        out_h = max(2, int(transform_params.output_height))
        max_dim = max(out_w, out_h)
        if max_dim > self.proxy_max_dim:
            p_scale = self.proxy_max_dim / float(max_dim)
            prev_w = max(2, int(round(out_w * p_scale)))
            prev_h = max(2, int(round(out_h * p_scale)))
        else:
            prev_w, prev_h = out_w, out_h

        proxy_tp = TransformParams(
            output_width=prev_w,
            output_height=prev_h,
            zoom=transform_params.zoom,
            rotation_deg=transform_params.rotation_deg,
            headroom_x=transform_params.headroom_x,
            headroom_y=transform_params.headroom_y,
            interpolation=transform_params.interpolation,
        )
        ungraded = transform_frame(source_bgr, proxy_center, proxy_tp)
        self._last_ungraded_bgr = ungraded

        if self.bypass_grade:
            graded = ungraded
        else:
            graded = apply_grade(ungraded, grade_params, use_gpu=False)

        self.display.set_watermark_draggable(
            bool(watermark_cfg.enabled and watermark_cfg.mode != "none")
        )
        if watermark_cfg.enabled:
            graded = self._wm_renderer.apply(graded, watermark_cfg)

        rgb = np.ascontiguousarray(graded[:, :, ::-1])
        self.display.set_preview_image(rgb)
        state_txt = f" | {frame_state}" if frame_state else ""
        self.lbl_info.setText(
            f"Export: {out_w}x{out_h}  |  Preview: {prev_w}x{prev_h}{state_txt}"
        )
