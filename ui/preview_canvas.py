"""Center Live Preview Canvas with Zoom/Pan, Rule-of-Thirds, Safe Zone, WB Eyedropper, Before/After, and Watermark Drag."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, QTimer, Qt, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSlider,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from core.color_grade import (
    ColorGradeParams,
    WhiteBalancePickResult,
    apply_grade,
    pick_white_balance,
    sample_patch_rgb,
)
from core.scopes import make_click_skin_roi, normalize_roi
from core.segments import (
    ExportMode,
    SegmentPlan,
    TransitionType,
    clamp_transition_duration,
)
from core.transform import TransformParams, compute_clamped_affine
from core.watermark import WatermarkConfig, WatermarkRenderer
from ui.i18n import tip, tr

_HAS_BGR888 = hasattr(QImage.Format, "Format_BGR888")


@dataclass
class PreviewTransitionEffect:
    """Lightweight real-time preview transition overlay applied post-LUT and pre-watermark."""

    kind: str = "none"  # "none" | "dip_black" | "dip_white" | "cross_dissolve"
    alpha: float = 0.0  # dip opacity (0..1) OR cross-dissolve progress toward incoming frame (0..1)


def evaluate_preview_dip(plan: SegmentPlan | None, pts: float) -> PreviewTransitionEffect:
    """Evaluate symmetric Dip to Black / Dip to White opacity at timestamp pts."""
    if plan is None or plan.export_mode != ExportMode.MERGE:
        return PreviewTransitionEffect()
    if plan.transition_type not in (TransitionType.DIP_BLACK, TransitionType.DIP_WHITE):
        return PreviewTransitionEffect()
    enabled = plan.enabled_segments()
    if len(enabled) < 2:
        return PreviewTransitionEffect()

    t = float(pts)
    tol = 0.02
    active_i = -1
    for i, seg in enumerate(enabled):
        if (seg.start_sec - tol) <= t <= (seg.end_sec + tol):
            active_i = i
            break
    if active_i < 0:
        return PreviewTransitionEffect()

    seg = enabled[active_i]
    alpha_out = 0.0
    alpha_in = 0.0

    # Tail fade out toward next enabled segment
    if active_i + 1 < len(enabled):
        nxt = enabled[active_i + 1]
        d_out = clamp_transition_duration(
            plan.transition_duration_sec, seg.duration_sec, nxt.duration_sec
        )
        half_out = 0.5 * d_out
        if half_out > 1e-4:
            rem = seg.end_sec - t
            if rem <= half_out:
                alpha_out = max(0.0, min(1.0, 1.0 - max(0.0, rem) / half_out))

    # Head fade in from previous enabled segment
    if active_i > 0:
        prev = enabled[active_i - 1]
        d_in = clamp_transition_duration(
            plan.transition_duration_sec, prev.duration_sec, seg.duration_sec
        )
        half_in = 0.5 * d_in
        if half_in > 1e-4:
            elapsed = t - seg.start_sec
            if elapsed <= half_in:
                alpha_in = max(0.0, min(1.0, 1.0 - max(0.0, elapsed) / half_in))

    alpha = max(alpha_out, alpha_in)
    if alpha <= 1e-4:
        return PreviewTransitionEffect()
    return PreviewTransitionEffect(kind=plan.transition_type.value, alpha=alpha)


def apply_preview_transition(
    graded_bgr: np.ndarray,
    effect: PreviewTransitionEffect | None,
    dissolve_from_bgr: np.ndarray | None = None,
) -> np.ndarray:
    """Apply real-time preview transition to a post-LUT, pre-watermark uint8 BGR frame."""
    if effect is None or effect.kind in ("none", "hard_cut"):
        return graded_bgr
    a = max(0.0, min(1.0, float(effect.alpha)))
    if effect.kind == "dip_black":
        if a <= 1e-4:
            return graded_bgr
        return cv2.convertScaleAbs(graded_bgr, alpha=max(0.0, 1.0 - a), beta=0.0)
    if effect.kind == "dip_white":
        if a <= 1e-4:
            return graded_bgr
        return cv2.convertScaleAbs(graded_bgr, alpha=max(0.0, 1.0 - a), beta=255.0 * a)
    if effect.kind == "cross_dissolve" and dissolve_from_bgr is not None and a < 0.999:
        if dissolve_from_bgr.shape[:2] != graded_bgr.shape[:2]:
            src_old = cv2.resize(
                dissolve_from_bgr,
                (graded_bgr.shape[1], graded_bgr.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            src_old = dissolve_from_bgr
        return cv2.addWeighted(src_old, 1.0 - a, graded_bgr, a, 0.0)
    return graded_bgr


def apply_master_fade(rendered_bgr: np.ndarray, gain: float) -> np.ndarray:
    """Stage 5: Apply post-watermark master fade (fades video + watermark together to pure black)."""
    g = max(0.0, min(1.0, float(gain)))
    if g >= 0.9999:
        return rendered_bgr
    return cv2.convertScaleAbs(rendered_bgr, alpha=g, beta=0.0)


def snap_watermark_position(
    nx: float,
    ny: float,
    threshold: float = 0.015,
) -> tuple[float, float, bool, bool]:
    """Snap normalized watermark coordinates to vertical/horizontal centerlines within threshold."""
    x = max(0.02, min(0.98, float(nx)))
    y = max(0.02, min(0.98, float(ny)))
    snap_x = abs(x - 0.5) <= float(threshold)
    snap_y = abs(y - 0.5) <= float(threshold)
    if snap_x:
        x = 0.5
    if snap_y:
        y = 0.5
    return (x, y, snap_x, snap_y)


def compute_source_crop_quad_norm(
    src_full_w: int,
    src_full_h: int,
    center_full_xy: tuple[float, float],
    transform_params: TransformParams,
) -> list[tuple[float, float]]:
    """Project the output frame corners back into normalized [0, 1] full-source coordinates."""
    fw = max(3, int(src_full_w))
    fh = max(3, int(src_full_h))
    out_w = max(2, int(transform_params.output_width))
    out_h = max(2, int(transform_params.output_height))
    m_full, _ = compute_clamped_affine(fw, fh, center_full_xy, transform_params)
    m_inv = cv2.invertAffineTransform(m_full)
    corners = np.array(
        [
            [0.0, 0.0, 1.0],
            [float(out_w - 1), 0.0, 1.0],
            [float(out_w - 1), float(out_h - 1), 1.0],
            [0.0, float(out_h - 1), 1.0],
        ],
        dtype=np.float64,
    )
    src_pts = corners @ m_inv.T
    return [
        (float(pt[0]) / float(fw), float(pt[1]) / float(fh))
        for pt in src_pts
    ]


class _CanvasDisplay(QWidget):
    """Paints the proxy preview pixmap with cursor-centered zoom, pan, guides, and mouse modes."""

    eyedropper_clicked = Signal(int, int)  # pixel coords in ungraded proxy preview
    eyedropper_hovered = Signal(int, int)  # pixel coords while hovering in eyedropper mode
    skin_roi_selected = Signal(object)  # normalized (x, y, w, h) ROI box
    watermark_dragged = Signal(float, float)  # normalized (custom_x, custom_y)
    watermark_drag_finished = Signal()
    zoom_changed = Signal(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self._draw_rect = QRectF()
        self._preview_w = 0
        self._preview_h = 0
        self.show_thirds = False
        self.show_safe_zone = False
        self.show_tracking_overlay = True
        self.eyedropper_active = False
        self.skin_roi_active = False
        self.watermark_draggable = False
        self._dragging_wm = False
        self._wm_snap_x = False
        self._wm_snap_y = False

        self._skin_roi_norm: tuple[float, float, float, float] | None = None
        self._skin_roi_visible: bool = False
        self._roi_press_pos: QPointF | None = None
        self._roi_start_norm: tuple[float, float] | None = None
        self._roi_cur_norm: tuple[float, float] | None = None
        self._roi_dragging: bool = False

        self._view_zoom: float = 1.0
        self._view_pan_x: float = 0.0
        self._view_pan_y: float = 0.0
        self._panning: bool = False
        self._pan_start = QPointF()
        self._pan_origin: tuple[float, float] = (0.0, 0.0)
        self._ey_press_pos: QPointF | None = None
        self._ey_dragged: bool = False

        self._hover_img_xy: tuple[int, int] | None = None
        self._hover_rgb: tuple[float, float, float] | None = None
        self._wb_patch_size: int = 3
        self._tracking_status: str = ""  # "" | "locked" | "following" | "lost"
        self._status_pill_rect = QRectF()
        self._preview_mode: str = "output"  # "source" | "output"
        self._crop_quad_norm: list[tuple[float, float]] | None = None
        self._target_bbox_norm: tuple[float, float, float, float] | None = None

        self.setMinimumSize(360, 420)
        self.setMouseTracking(True)

    def set_preview_mode(self, mode: str) -> None:
        norm = "source" if str(mode).lower() == "source" else "output"
        if norm != self._preview_mode:
            self._preview_mode = norm
            if norm == "source":
                self._dragging_wm = False
                self._wm_snap_x = False
                self._wm_snap_y = False
                self._roi_press_pos = None
                self._roi_start_norm = None
                self._roi_cur_norm = None
                self._roi_dragging = False
            else:
                self._crop_quad_norm = None
                self._target_bbox_norm = None
            self._update_cursor()
            self.update()

    def set_source_overlays(
        self,
        crop_quad_norm: list[tuple[float, float]] | None,
        target_bbox_norm: tuple[float, float, float, float] | None,
    ) -> None:
        self._crop_quad_norm = crop_quad_norm
        self._target_bbox_norm = target_bbox_norm
        self.update()

    def set_tracking_status(self, status: str) -> None:
        norm = status if status in ("locked", "following", "lost") else ""
        if norm != self._tracking_status:
            self._tracking_status = norm
            if not norm:
                self._status_pill_rect = QRectF()
            self.update()

    def event(self, evt: QEvent) -> bool:
        if (
            evt.type() == QEvent.Type.ToolTip
            and self.show_tracking_overlay
            and self._tracking_status
            and not self._status_pill_rect.isNull()
        ):
            pos = evt.pos()  # type: ignore[attr-defined]
            if self._status_pill_rect.contains(QPointF(pos)):
                QToolTip.showText(evt.globalPos(), tip("preview.status_pill"), self)  # type: ignore[attr-defined]
                return True
            QToolTip.hideText()
        return super().event(evt)

    @property
    def view_zoom(self) -> float:
        return self._view_zoom

    def set_wb_patch_size(self, patch_size: int) -> None:
        self._wb_patch_size = 5 if int(patch_size) >= 5 else 3
        self.update()

    def set_hover_sample(
        self, img_xy: tuple[int, int] | None, rgb: tuple[float, float, float] | None
    ) -> None:
        self._hover_img_xy = img_xy
        self._hover_rgb = rgb
        self.update()

    def set_preview_bgr(self, bgr_img: np.ndarray) -> None:
        """Display BGR uint8 frame directly via Format_BGR888 to avoid channel-swap copies."""
        bgr_c = bgr_img if bgr_img.flags["C_CONTIGUOUS"] else np.ascontiguousarray(bgr_img)
        h, w = bgr_c.shape[:2]
        self._preview_w = w
        self._preview_h = h
        if _HAS_BGR888:
            qimg = QImage(bgr_c.data, w, h, w * 3, QImage.Format.Format_BGR888).copy()
        else:
            rgb = np.ascontiguousarray(bgr_c[:, :, ::-1])
            qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self._draw_rect = self._compute_draw_rect()
        self.update()

    def _update_cursor(self) -> None:
        if self._panning:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self.eyedropper_active or self.skin_roi_active:
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif self.watermark_draggable:
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        elif self._view_zoom > 1.01:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def set_eyedropper_active(self, active: bool) -> None:
        self.eyedropper_active = active
        if not active:
            self._hover_img_xy = None
            self._hover_rgb = None
            self._ey_press_pos = None
            self._ey_dragged = False
        self._update_cursor()
        self.update()

    def set_skin_roi_active(self, active: bool) -> None:
        self.skin_roi_active = bool(active)
        if not self.skin_roi_active:
            self._roi_press_pos = None
            self._roi_start_norm = None
            self._roi_cur_norm = None
            self._roi_dragging = False
        self._update_cursor()
        self.update()

    def set_skin_roi(self, roi: tuple[float, float, float, float] | None) -> None:
        self._skin_roi_norm = normalize_roi(roi)
        self.update()

    def set_skin_roi_visible(self, visible: bool) -> None:
        self._skin_roi_visible = bool(visible)
        self.update()

    def set_watermark_draggable(self, draggable: bool) -> None:
        self.watermark_draggable = draggable
        self._update_cursor()

    def _compute_base_fit_rect(self) -> QRectF:
        if self._pixmap is None or self._pixmap.isNull():
            return QRectF()
        pw = float(self._pixmap.width())
        ph = float(self._pixmap.height())
        aw = max(1.0, float(self.width() - 16))
        ah = max(1.0, float(self.height() - 16))
        scale = min(aw / max(1.0, pw), ah / max(1.0, ph))
        dw = max(2.0, pw * scale)
        dh = max(2.0, ph * scale)
        dx = (float(self.width()) - dw) * 0.5
        dy = (float(self.height()) - dh) * 0.5
        return QRectF(dx, dy, dw, dh)

    def _clamp_pan(self, pan_x: float, pan_y: float, zoom: float) -> tuple[float, float]:
        base = self._compute_base_fit_rect()
        if base.isNull() or zoom <= 1.001:
            return (0.0, 0.0)
        zw = base.width() * zoom
        zh = base.height() * zoom
        max_px = max(0.0, (zw - float(self.width())) * 0.5 + 8.0)
        max_py = max(0.0, (zh - float(self.height())) * 0.5 + 8.0)
        # Allow gentle panning even before the zoomed image completely exceeds widget bounds
        if max_px <= 8.0:
            max_px = max(0.0, (zw - base.width()) * 0.5)
        if max_py <= 8.0:
            max_py = max(0.0, (zh - base.height()) * 0.5)
        return (
            max(-max_px, min(max_px, float(pan_x))),
            max(-max_py, min(max_py, float(pan_y))),
        )

    def _compute_draw_rect(self) -> QRectF:
        base = self._compute_base_fit_rect()
        if base.isNull():
            return QRectF()
        zw = base.width() * self._view_zoom
        zh = base.height() * self._view_zoom
        cx = float(self.width()) * 0.5 + self._view_pan_x
        cy = float(self.height()) * 0.5 + self._view_pan_y
        return QRectF(cx - zw * 0.5, cy - zh * 0.5, zw, zh)

    def set_view_zoom(self, zoom: float, anchor_widget_pos: QPointF | None = None) -> None:
        new_z = max(1.0, min(8.0, float(zoom)))
        if new_z <= 1.01:
            changed = (abs(self._view_zoom - 1.0) > 1e-4) or (abs(self._view_pan_x) > 1e-3) or (abs(self._view_pan_y) > 1e-3)
            self._view_zoom = 1.0
            self._view_pan_x = 0.0
            self._view_pan_y = 0.0
            self._draw_rect = self._compute_draw_rect()
            self._update_cursor()
            self.update()
            if changed:
                self.zoom_changed.emit(1.0)
            return

        base = self._compute_base_fit_rect()
        if base.isNull():
            return

        old_rect = self._compute_draw_rect()
        if anchor_widget_pos is None:
            anchor = QPointF(float(self.width()) * 0.5, float(self.height()) * 0.5)
        else:
            anchor = anchor_widget_pos

        if old_rect.width() > 1e-3 and old_rect.height() > 1e-3:
            nx = (anchor.x() - old_rect.left()) / old_rect.width()
            ny = (anchor.y() - old_rect.top()) / old_rect.height()
        else:
            nx, ny = 0.5, 0.5

        new_w = base.width() * new_z
        new_h = base.height() * new_z
        new_left = anchor.x() - nx * new_w
        new_top = anchor.y() - ny * new_h
        new_cx = new_left + new_w * 0.5
        new_cy = new_top + new_h * 0.5
        pan_x = new_cx - float(self.width()) * 0.5
        pan_y = new_cy - float(self.height()) * 0.5
        self._view_zoom = new_z
        self._view_pan_x, self._view_pan_y = self._clamp_pan(pan_x, pan_y, new_z)
        self._draw_rect = self._compute_draw_rect()
        self._update_cursor()
        self.update()
        self.zoom_changed.emit(self._view_zoom)

    def reset_view(self) -> None:
        self.set_view_zoom(1.0)

    def _widget_to_preview_norm(self, x: float, y: float) -> tuple[float, float] | None:
        r = self._compute_draw_rect()
        self._draw_rect = r
        if r.isNull() or r.width() <= 0.0 or r.height() <= 0.0:
            return None
        if not r.contains(QPointF(x, y)):
            return None
        nx = max(0.0, min(1.0, (x - r.left()) / r.width()))
        ny = max(0.0, min(1.0, (y - r.top()) / r.height()))
        return (nx, ny)

    def _norm_to_preview_px(self, norm: tuple[float, float]) -> tuple[int, int]:
        px = min(max(0, self._preview_w - 1), max(0, int(round(norm[0] * max(0, self._preview_w - 1)))))
        py = min(max(0, self._preview_h - 1), max(0, int(round(norm[1] * max(0, self._preview_h - 1)))))
        return (px, py)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.18 ** (delta / 120.0)
        self.set_view_zoom(self._view_zoom * factor, anchor_widget_pos=event.position())
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self.reset_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        btn = event.button()
        pos = event.position()

        # Middle/Right drag always pans when zoomed (even inside WB Eyedropper mode)
        if btn in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton) and self._view_zoom > 1.01:
            self._panning = True
            self._pan_start = pos
            self._pan_origin = (self._view_pan_x, self._view_pan_y)
            self._update_cursor()
            event.accept()
            return

        if btn != Qt.MouseButton.LeftButton:
            return

        if self.eyedropper_active:
            self._ey_press_pos = pos
            self._ey_dragged = False
            self._pan_start = pos
            self._pan_origin = (self._view_pan_x, self._view_pan_y)
            return

        norm = self._widget_to_preview_norm(pos.x(), pos.y())
        if self._preview_mode == "output" and self.skin_roi_active and norm is not None:
            self._roi_press_pos = pos
            self._roi_start_norm = norm
            self._roi_cur_norm = norm
            self._roi_dragging = False
            return

        if self._preview_mode == "output" and self.watermark_draggable and norm is not None:
            self._dragging_wm = True
            sx, sy, self._wm_snap_x, self._wm_snap_y = snap_watermark_position(norm[0], norm[1])
            self.watermark_dragged.emit(sx, sy)
            self.update()
            return

        if self._view_zoom > 1.01:
            self._panning = True
            self._pan_start = pos
            self._pan_origin = (self._view_pan_x, self._view_pan_y)
            self._update_cursor()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()

        # Trackpad-friendly pan threshold inside Eyedropper mode
        if self.eyedropper_active and self._ey_press_pos is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            dist = math.hypot(pos.x() - self._ey_press_pos.x(), pos.y() - self._ey_press_pos.y())
            if not self._ey_dragged and dist > 5.0 and self._view_zoom > 1.01:
                self._ey_dragged = True
                self._panning = True
                self._update_cursor()

        if self._panning:
            dx = pos.x() - self._pan_start.x()
            dy = pos.y() - self._pan_start.y()
            self._view_pan_x, self._view_pan_y = self._clamp_pan(
                self._pan_origin[0] + dx, self._pan_origin[1] + dy, self._view_zoom
            )
            self._draw_rect = self._compute_draw_rect()
            self.update()
            return

        if self.skin_roi_active and self._roi_press_pos is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            r = self._compute_draw_rect()
            self._draw_rect = r
            if r.isNull() or r.width() <= 0.0 or r.height() <= 0.0:
                return
            nx = max(0.0, min(1.0, (pos.x() - r.left()) / r.width()))
            ny = max(0.0, min(1.0, (pos.y() - r.top()) / r.height()))
            dist = math.hypot(pos.x() - self._roi_press_pos.x(), pos.y() - self._roi_press_pos.y())
            if dist > 4.0:
                self._roi_dragging = True
            self._roi_cur_norm = (nx, ny)
            self.update()
            return

        if self._dragging_wm:
            r = self._compute_draw_rect()
            self._draw_rect = r
            if r.isNull() or r.width() <= 0.0 or r.height() <= 0.0:
                return
            nx = (pos.x() - r.left()) / r.width()
            ny = (pos.y() - r.top()) / r.height()
            sx, sy, self._wm_snap_x, self._wm_snap_y = snap_watermark_position(nx, ny)
            self.watermark_dragged.emit(sx, sy)
            self.update()
            return

        if self.eyedropper_active and self._preview_w > 0 and self._preview_h > 0:
            norm = self._widget_to_preview_norm(pos.x(), pos.y())
            if norm is not None:
                px, py = self._norm_to_preview_px(norm)
                self.eyedropper_hovered.emit(px, py)
            elif self._hover_img_xy is not None:
                self.set_hover_sample(None, None)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            self._panning = False
            self._update_cursor()

        if self.eyedropper_active and event.button() == Qt.MouseButton.LeftButton:
            was_drag = self._ey_dragged
            self._ey_press_pos = None
            self._ey_dragged = False
            if not was_drag and self._preview_w > 0 and self._preview_h > 0:
                norm = self._widget_to_preview_norm(event.position().x(), event.position().y())
                if norm is not None:
                    px, py = self._norm_to_preview_px(norm)
                    self.eyedropper_clicked.emit(px, py)
            return

        if self.skin_roi_active and event.button() == Qt.MouseButton.LeftButton and self._roi_start_norm is not None:
            sx, sy = self._roi_start_norm
            cx, cy = self._roi_cur_norm if self._roi_cur_norm is not None else (sx, sy)
            was_drag = self._roi_dragging
            self._roi_press_pos = None
            self._roi_start_norm = None
            self._roi_cur_norm = None
            self._roi_dragging = False
            if was_drag:
                x0 = min(sx, cx)
                y0 = min(sy, cy)
                rw = max(0.02, abs(cx - sx))
                rh = max(0.02, abs(cy - sy))
                roi = normalize_roi((x0, y0, rw, rh))
            else:
                roi = make_click_skin_roi(sx, sy, box_size=0.08)
            if roi is not None:
                self._skin_roi_norm = roi
                self._skin_roi_visible = True
                self.update()
                self.skin_roi_selected.emit(roi)
            return

        if self._dragging_wm:
            self._dragging_wm = False
            self._wm_snap_x = False
            self._wm_snap_y = False
            self.update()
            self.watermark_drag_finished.emit()

    def leaveEvent(self, event) -> None:
        if self.eyedropper_active and self._hover_img_xy is not None:
            self.set_hover_sample(None, None)
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0E1015"))

        if self._pixmap is None or self._pixmap.isNull():
            p.setPen(QColor("#64748B"))
            p.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                tr("preview.placeholder"),
            )
            return

        r = self._compute_draw_rect()
        self._draw_rect = r
        # Switch to crisp nearest-neighbor display at >= 3x zoom for fine sclera/WB targeting
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._view_zoom < 3.0)
        p.setClipRect(self.rect())
        p.drawPixmap(r.toRect(), self._pixmap)

        # Frame border (subtly tinted by live tracking / stabilization state)
        status_border_map = {
            "locked": QColor(34, 197, 94, 150),
            "following": QColor(56, 189, 248, 150),
            "lost": QColor(239, 68, 68, 190),
        }
        active_status = self._tracking_status if self.show_tracking_overlay else ""
        border_col = status_border_map.get(active_status, QColor("#293040"))
        p.setPen(QPen(border_col, 1.2 if active_status else 1.0))
        p.drawRect(r)

        if self._preview_mode == "source" and self.show_tracking_overlay:
            # Source full-frame overlay: projected output crop quad + target tracking bounding box
            if self._crop_quad_norm and len(self._crop_quad_norm) == 4:
                poly = QPolygonF(
                    [
                        QPointF(r.left() + nx * r.width(), r.top() + ny * r.height())
                        for nx, ny in self._crop_quad_norm
                    ]
                )
                p.save()
                p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                # Gently dim area outside the projected output crop region
                outer_path = QPainterPath()
                outer_path.addRect(r)
                inner_path = QPainterPath()
                inner_path.addPolygon(poly)
                inner_path.closeSubpath()
                dim_path = outer_path.subtracted(inner_path)
                p.fillPath(dim_path, QColor(0, 0, 0, 72))

                crop_color_map = {
                    "locked": QColor("#22C55E"),
                    "following": QColor("#38BDF8"),
                    "lost": QColor("#EF4444"),
                }
                crop_col = crop_color_map.get(self._tracking_status, QColor("#38BDF8"))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor(0, 0, 0, 175), 3.2))
                p.drawPolygon(poly)
                p.setPen(QPen(crop_col, 1.8))
                p.drawPolygon(poly)
                p.restore()

            if self._target_bbox_norm is not None:
                bx, by, bw, bh = self._target_bbox_norm
                bbox_rect = QRectF(
                    r.left() + bx * r.width(),
                    r.top() + by * r.height(),
                    bw * r.width(),
                    bh * r.height(),
                )
                p.save()
                p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor(0, 0, 0, 165), 2.8, Qt.PenStyle.DashLine))
                p.drawRect(bbox_rect)
                p.setPen(QPen(QColor("#FACC15"), 1.5, Qt.PenStyle.DashLine))
                p.drawRect(bbox_rect)
                p.restore()

        if self._preview_mode == "output" and self.show_thirds:
            p.setPen(QPen(QColor(255, 255, 255, 110), 1, Qt.PenStyle.DashLine))
            for k in (1, 2):
                vx = r.left() + r.width() * (k / 3.0)
                hy = r.top() + r.height() * (k / 3.0)
                p.drawLine(QPointF(vx, r.top()), QPointF(vx, r.bottom()))
                p.drawLine(QPointF(r.left(), hy), QPointF(r.right(), hy))

        if self._preview_mode == "output" and self.show_safe_zone:
            p.setPen(QPen(QColor(59, 130, 246, 175), 1.4, Qt.PenStyle.DashDotLine))
            mx5 = r.width() * 0.05
            my5 = r.height() * 0.05
            p.drawRect(r.adjusted(mx5, my5, -mx5, -my5))

            p.setPen(QPen(QColor(34, 197, 94, 165), 1.2, Qt.PenStyle.DotLine))
            mx10 = r.width() * 0.10
            my12 = r.height() * 0.12
            my_bot = r.height() * 0.18
            p.drawRect(r.adjusted(mx10, my12, -mx10, -my_bot))

        # Smart Snap centerlines shown only while dragging watermark in Output mode
        if self._preview_mode == "output" and self._dragging_wm:
            cx_line = r.left() + r.width() * 0.5
            cy_line = r.top() + r.height() * 0.5
            if self._wm_snap_x:
                p.setPen(QPen(QColor("#F43F5E"), 1.8, Qt.PenStyle.SolidLine))
            else:
                p.setPen(QPen(QColor(255, 255, 255, 115), 1.0, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(cx_line, r.top()), QPointF(cx_line, r.bottom()))

            if self._wm_snap_y:
                p.setPen(QPen(QColor("#F43F5E"), 1.8, Qt.PenStyle.SolidLine))
            else:
                p.setPen(QPen(QColor(255, 255, 255, 115), 1.0, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(r.left(), cy_line), QPointF(r.right(), cy_line))

        # Skin Scope ROI dashed sampling box (Output mode only; active while dragging or in Vectorscope mode)
        roi_to_draw: tuple[float, float, float, float] | None = None
        if self._preview_mode == "output":
            if self._roi_dragging and self._roi_start_norm is not None and self._roi_cur_norm is not None:
                sx, sy = self._roi_start_norm
                cx, cy = self._roi_cur_norm
                roi_to_draw = (min(sx, cx), min(sy, cy), max(0.005, abs(cx - sx)), max(0.005, abs(cy - sy)))
            elif self._skin_roi_visible and self._skin_roi_norm is not None:
                roi_to_draw = self._skin_roi_norm
        if roi_to_draw is not None:
            rx, ry, rw, rh = roi_to_draw
            roi_rect = QRectF(
                r.left() + rx * r.width(),
                r.top() + ry * r.height(),
                rw * r.width(),
                rh * r.height(),
            )
            p.setBrush(QColor(245, 158, 11, 26))
            p.setPen(QPen(QColor(0, 0, 0, 160), 2.8, Qt.PenStyle.DashLine))
            p.drawRect(roi_rect)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#F59E0B"), 1.6, Qt.PenStyle.DashLine))
            p.drawRect(roi_rect)

        # Eyedropper target patch square & live RGB readout HUD
        if self.eyedropper_active and self._hover_img_xy is not None and self._hover_rgb is not None:
            hx, hy = self._hover_img_xy
            rr, gg, bb = self._hover_rgb
            if self._preview_w > 0 and self._preview_h > 0:
                px_w = r.width() / float(self._preview_w)
                px_h = r.height() / float(self._preview_h)
                box_w = max(6.0, px_w * self._wb_patch_size)
                box_h = max(6.0, px_h * self._wb_patch_size)
                cx_w = r.left() + (float(hx) + 0.5) * px_w
                cy_w = r.top() + (float(hy) + 0.5) * px_h
                p.setPen(QPen(QColor("#FACC15"), 1.5))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(QRectF(cx_w - box_w * 0.5, cy_w - box_h * 0.5, box_w, box_h))

            hud_txt = tr(
                "preview.wb_hover_hud", sz=self._wb_patch_size, r=rr, g=gg, b=bb
            )
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(hud_txt) + 34
            th = fm.height() + 10
            hud_rect = QRectF(10, 10, tw, th)
            p.setPen(QPen(QColor("#3F3F46"), 1))
            p.setBrush(QColor(18, 18, 21, 225))
            p.drawRoundedRect(hud_rect, 5, 5)
            # Color swatch
            swatch = QRectF(17, 10 + (th - 14) * 0.5, 14, 14)
            p.setPen(QPen(QColor("#FFFFFF"), 1))
            p.setBrush(QColor(int(round(rr)), int(round(gg)), int(round(bb))))
            p.drawRect(swatch)
            p.setPen(QColor("#F4F4F5"))
            p.drawText(QRectF(36, 10, tw - 38, th), Qt.AlignmentFlag.AlignVCenter, hud_txt)

        # Minimal tracking status pill in top-right corner of preview frame
        if self.show_tracking_overlay and self._tracking_status in ("locked", "following", "lost"):
            pill_styles = {
                "locked": (tr("preview.status_locked"), QColor("#22C55E"), QColor(34, 197, 94, 135), QColor("#DCFCE7")),
                "following": (tr("preview.status_following"), QColor("#38BDF8"), QColor(56, 189, 248, 135), QColor("#E0F2FE")),
                "lost": (tr("preview.status_lost"), QColor("#EF4444"), QColor(239, 68, 68, 165), QColor("#FEE2E2")),
            }
            label_txt, dot_col, edge_col, text_col = pill_styles[self._tracking_status]
            p.save()
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            pf = QFont(p.font())
            pf.setPointSize(8)
            pf.setBold(True)
            pf.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.5)
            p.setFont(pf)
            fm_p = p.fontMetrics()
            pw = float(fm_p.horizontalAdvance(label_txt) + 24)
            ph = float(max(20, fm_p.height() + 6))
            bounds = self.rect().adjusted(8, 8, -8, -8)
            px = min(float(bounds.right()) - pw, r.right() - pw - 8.0)
            px = max(float(bounds.left()), px)
            py = max(float(bounds.top()), r.top() + 8.0)
            py = min(float(bounds.bottom()) - ph, py)
            pill_rect = QRectF(px, py, pw, ph)
            self._status_pill_rect = pill_rect
            p.setPen(QPen(edge_col, 1.0))
            p.setBrush(QColor(14, 16, 21, 212))
            p.drawRoundedRect(pill_rect, ph * 0.5, ph * 0.5)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(dot_col)
            p.drawEllipse(QPointF(px + 10.0, py + ph * 0.5), 3.0, 3.0)
            p.setPen(text_col)
            p.drawText(
                QRectF(px + 17.0, py, pw - 23.0, ph),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                label_txt,
            )
            p.restore()
        else:
            self._status_pill_rect = QRectF()


class PreviewCanvas(QWidget):
    """Live proxy preview panel integrating core.transform, core.color_grade, and core.watermark."""

    white_balance_picked = Signal(object)  # WhiteBalancePickResult
    eyedropper_mode_changed = Signal(bool)
    skin_roi_mode_changed = Signal(bool)
    skin_roi_changed = Signal(object)  # normalized (x, y, w, h) or None
    watermark_dragged = Signal(float, float)  # normalized custom_x, custom_y
    watermark_drag_finished = Signal()
    compare_changed = Signal(bool)
    wb_patch_size_changed = Signal(int)
    high_res_needed_changed = Signal(bool)
    mute_toggled = Signal(bool)
    volume_changed = Signal(float)  # normalized 0.0 .. 1.0
    audio_scrub_toggled = Signal(bool)
    proxy_button_clicked = Signal()
    proxy_rebuild_segments_requested = Signal()
    auto_proxy_toggled = Signal(bool)
    hdr_tonemap_toggled = Signal(bool)
    preview_mode_changed = Signal(str)  # "source" | "output"

    def __init__(self, proxy_max_dim: int = 720, parent=None) -> None:
        super().__init__(parent)
        self.proxy_max_dim = proxy_max_dim
        self._wm_renderer = WatermarkRenderer()
        self._last_ungraded_bgr: np.ndarray | None = None
        self._last_clean_graded_bgr: np.ndarray | None = None
        self._last_graded_bgr: np.ndarray | None = None
        self._last_rendered_bgr: np.ndarray | None = None
        self._preview_mode: str = "source"
        self._compare_hold = False
        self._compare_toggle = False
        self._last_high_res_needed = False
        self._audio_available = True
        self._audio_scrub_enabled: bool = True
        self._last_wm_draggable: bool | None = None
        self._last_info_text: str = ""
        self._proxy_state: str = "disabled"
        self._proxy_progress: int = 0
        self._proxy_is_segmented: bool = False
        self._has_trimmed_segments: bool = False
        self._auto_proxy_enabled: bool = True
        self._is_hdr_source: bool = False
        self._hdr_format: str | None = None
        self._hdr_tonemap_enabled: bool = True
        self._wb_patch_size: int = 3

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._hide_toast)

        self._build_ui()
        self.retranslate_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        bar = QFrame()
        bar.setObjectName("PreviewToolbar")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(10, 6, 10, 6)
        bl.setSpacing(6)

        # Leftmost segmented toggle: [ Source | Output ]
        self.mode_switch_frame = QFrame()
        self.mode_switch_frame.setObjectName("PreviewModeSwitch")
        msl = QHBoxLayout(self.mode_switch_frame)
        msl.setContentsMargins(2, 2, 2, 2)
        msl.setSpacing(2)

        self.btn_mode_source = QPushButton()
        self.btn_mode_source.setCheckable(True)
        self.btn_mode_source.setChecked(self._preview_mode == "source")
        self.btn_mode_source.clicked.connect(lambda: self._on_mode_btn_clicked("source"))
        msl.addWidget(self.btn_mode_source)

        self.btn_mode_output = QPushButton()
        self.btn_mode_output.setCheckable(True)
        self.btn_mode_output.setChecked(self._preview_mode == "output")
        self.btn_mode_output.clicked.connect(lambda: self._on_mode_btn_clicked("output"))
        msl.addWidget(self.btn_mode_output)

        self._mode_btn_group = QButtonGroup(self)
        self._mode_btn_group.setExclusive(True)
        self._mode_btn_group.addButton(self.btn_mode_source)
        self._mode_btn_group.addButton(self.btn_mode_output)
        bl.addWidget(self.mode_switch_frame)

        mode_div = QFrame()
        mode_div.setObjectName("TopBarDivider")
        mode_div.setFixedSize(1, 18)
        bl.addWidget(mode_div)

        self.btn_compare = QPushButton()
        self.btn_compare.setCheckable(True)
        self.btn_compare.pressed.connect(self._on_compare_pressed)
        self.btn_compare.released.connect(self._on_compare_released)
        self.btn_compare.toggled.connect(self._on_compare_toggled)
        bl.addWidget(self.btn_compare)

        # Zoom controls: [-] [100%] [+]
        self.btn_zoom_out = QPushButton("-")
        self.btn_zoom_out.setFixedWidth(26)
        self.btn_zoom_out.clicked.connect(lambda: self.display.set_view_zoom(self.display.view_zoom / 1.25))
        bl.addWidget(self.btn_zoom_out)

        self.btn_zoom_reset = QPushButton("100%")
        self.btn_zoom_reset.setFixedWidth(54)
        self.btn_zoom_reset.clicked.connect(self.reset_view)
        bl.addWidget(self.btn_zoom_reset)

        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_in.setFixedWidth(26)
        self.btn_zoom_in.clicked.connect(lambda: self.display.set_view_zoom(self.display.view_zoom * 1.25))
        bl.addWidget(self.btn_zoom_in)

        # Compact preview audio controls: mute toggle + volume slider
        self.btn_mute = QPushButton("🔊")
        self.btn_mute.setCheckable(True)
        self.btn_mute.setFixedWidth(32)
        self.btn_mute.toggled.connect(self._on_mute_toggled)
        bl.addWidget(self.btn_mute)

        self.sl_volume = QSlider(Qt.Orientation.Horizontal)
        self.sl_volume.setRange(0, 100)
        self.sl_volume.setValue(100)
        self.sl_volume.setFixedWidth(64)
        self.sl_volume.valueChanged.connect(self._on_volume_slider_changed)
        bl.addWidget(self.sl_volume)

        self.btn_audio_scrub = QPushButton("🎧")
        self.btn_audio_scrub.setCheckable(True)
        self.btn_audio_scrub.setChecked(True)
        self.btn_audio_scrub.setFixedWidth(30)
        self.btn_audio_scrub.toggled.connect(self._on_audio_scrub_toggled)
        bl.addWidget(self.btn_audio_scrub)

        self.btn_proxy = QPushButton()
        self.btn_proxy.setEnabled(False)
        self.btn_proxy.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.btn_proxy.clicked.connect(self.proxy_button_clicked)
        self.btn_proxy.customContextMenuRequested.connect(self._on_proxy_context_menu)
        bl.addWidget(self.btn_proxy)

        self.btn_hdr_sdr = QPushButton()
        self.btn_hdr_sdr.setCheckable(True)
        self.btn_hdr_sdr.setChecked(True)
        self.btn_hdr_sdr.toggled.connect(self._on_hdr_sdr_toggled)
        self.btn_hdr_sdr.hide()
        bl.addWidget(self.btn_hdr_sdr)

        bl.addStretch(1)

        self.lbl_badge = QLabel()
        self.lbl_badge.setObjectName("OriginalBadge")
        self.lbl_badge.hide()
        bl.addWidget(self.lbl_badge)

        self.lbl_info = QLabel()
        self.lbl_info.setObjectName("MutedLabel")
        bl.addWidget(self.lbl_info)
        root.addWidget(bar)

        self.display = _CanvasDisplay()
        self.display.eyedropper_clicked.connect(self._on_canvas_eyedropper_click)
        self.display.eyedropper_hovered.connect(self._on_canvas_eyedropper_hover)
        self.display.skin_roi_selected.connect(self._on_canvas_skin_roi_selected)
        self.display.watermark_dragged.connect(self.watermark_dragged)
        self.display.watermark_drag_finished.connect(self.watermark_drag_finished)
        self.display.zoom_changed.connect(self._on_display_zoom_changed)
        root.addWidget(self.display, 1)

        self.lbl_toast = QLabel("")
        self.lbl_toast.setObjectName("ToastWarning")
        self.lbl_toast.setWordWrap(True)
        self.lbl_toast.hide()
        root.addWidget(self.lbl_toast)

    def retranslate_ui(self) -> None:
        self.btn_mode_source.setText(tr("preview.mode_source"))
        self.btn_mode_source.setToolTip(tip("preview.mode_source"))
        self.btn_mode_output.setText(tr("preview.mode_output"))
        self.btn_mode_output.setToolTip(tip("preview.mode_output"))
        self.btn_compare.setText(tr("preview.compare"))
        self.btn_zoom_out.setToolTip(tip("preview.zoom_out"))
        self.btn_zoom_reset.setToolTip(tip("preview.zoom_reset"))
        self.btn_zoom_in.setToolTip(tip("preview.zoom_in"))
        self._refresh_audio_controls_ui()
        self.set_proxy_state(self._proxy_state, self._proxy_progress)
        self._refresh_hdr_badge_ui()
        self.lbl_badge.setText(tr("preview.original_badge"))
        if self._last_ungraded_bgr is None:
            self._last_info_text = tr("preview.no_video")
            self.lbl_info.setText(self._last_info_text)
        self._update_zoom_label(self.display.view_zoom)
        self.display.update()

    def _on_mute_toggled(self, checked: bool) -> None:
        self._refresh_audio_controls_ui()
        self.mute_toggled.emit(bool(checked))

    def _on_volume_slider_changed(self, value: int) -> None:
        self.volume_changed.emit(max(0.0, min(1.0, float(value) / 100.0)))

    def _on_audio_scrub_toggled(self, checked: bool) -> None:
        self._audio_scrub_enabled = bool(checked)
        self._refresh_audio_controls_ui()
        self.audio_scrub_toggled.emit(self._audio_scrub_enabled)

    def set_audio_scrub_enabled(self, enabled: bool, emit: bool = False) -> None:
        val = bool(enabled)
        self._audio_scrub_enabled = val
        if self.btn_audio_scrub.isChecked() != val:
            self.btn_audio_scrub.blockSignals(True)
            self.btn_audio_scrub.setChecked(val)
            self.btn_audio_scrub.blockSignals(False)
        self._refresh_audio_controls_ui()
        if emit:
            self.audio_scrub_toggled.emit(val)

    def _refresh_audio_controls_ui(self) -> None:
        self.btn_audio_scrub.setText(tr("preview.audio_scrub"))
        if not self._audio_available:
            self.btn_mute.setText("🔇")
            self.btn_mute.setToolTip(tip("preview.audio_none"))
            self.sl_volume.setToolTip(tip("preview.audio_none"))
            self.btn_audio_scrub.setToolTip(tip("preview.audio_none"))
            self.btn_audio_scrub.setStyleSheet("")
            return
        muted = self.btn_mute.isChecked()
        self.btn_mute.setText("🔇" if muted else "🔊")
        self.btn_mute.setToolTip(tip("preview.audio_mute"))
        self.sl_volume.setToolTip(tip("preview.audio_volume"))
        self.btn_audio_scrub.setToolTip(tip("preview.audio_scrub"))
        if self._audio_scrub_enabled and not muted:
            self.btn_audio_scrub.setStyleSheet(
                "QPushButton { background: rgba(59, 130, 246, 0.22); border: 1px solid #3B82F6; "
                "color: #DBEAFE; border-radius: 5px; }"
            )
        else:
            self.btn_audio_scrub.setStyleSheet(
                "QPushButton { background: rgba(148, 163, 184, 0.10); border: 1px solid #3A4254; "
                "color: #94A3B8; border-radius: 5px; }"
            )

    def set_proxy_state(
        self, state: str, progress: int = 0, is_segmented: bool | None = None
    ) -> None:
        """Update smooth preview proxy button label, enabled state, and color feedback."""
        self._proxy_state = str(state)
        self._proxy_progress = int(max(0, min(100, progress)))
        if is_segmented is not None:
            self._proxy_is_segmented = bool(is_segmented)
        elif state in ("disabled", "idle"):
            self._proxy_is_segmented = False
        self.btn_proxy.setToolTip(tip("preview.proxy"))
        if state == "disabled":
            self.btn_proxy.setEnabled(False)
            self.btn_proxy.setText(tr("preview.proxy_build"))
            self.btn_proxy.setStyleSheet("")
        elif state == "building":
            self.btn_proxy.setEnabled(True)
            self.btn_proxy.setText(tr("preview.proxy_building", pct=self._proxy_progress))
            self.btn_proxy.setStyleSheet(
                "QPushButton { background: rgba(245, 158, 11, 0.20); border: 1px solid #F59E0B; color: #FEF3C7; font-weight: 600; }"
            )
        elif state == "active":
            self.btn_proxy.setEnabled(True)
            self.btn_proxy.setText(
                tr("preview.proxy_ready_segments" if self._proxy_is_segmented else "preview.proxy_ready")
            )
            self.btn_proxy.setStyleSheet(
                "QPushButton { background: rgba(34, 197, 94, 0.18); border: 1px solid #22C55E; color: #DCFCE7; font-weight: 600; }"
            )
        elif state == "bypassed":
            self.btn_proxy.setEnabled(True)
            self.btn_proxy.setText(tr("preview.proxy_off"))
            self.btn_proxy.setStyleSheet(
                "QPushButton { background: rgba(148, 163, 184, 0.10); border: 1px solid #3A4254; color: #94A3B8; }"
            )
        else:
            self.btn_proxy.setEnabled(True)
            self.btn_proxy.setText(tr("preview.proxy_build"))
            self.btn_proxy.setStyleSheet("")

    def set_auto_proxy_enabled(self, enabled: bool) -> None:
        self._auto_proxy_enabled = bool(enabled)

    def set_has_trimmed_segments(self, has_trim: bool) -> None:
        self._has_trimmed_segments = bool(has_trim)

    def _on_proxy_context_menu(self, pos) -> None:
        menu = QMenu(self.btn_proxy)
        act = QAction(tr("preview.auto_proxy_action"), menu)
        act.setCheckable(True)
        act.setChecked(self._auto_proxy_enabled)
        act.triggered.connect(self._on_auto_proxy_action_triggered)
        menu.addAction(act)
        if self._proxy_state != "disabled":
            menu.addSeparator()
            act_seg = QAction(tr("preview.proxy_rebuild_segments"), menu)
            act_seg.setEnabled(self._has_trimmed_segments and self._proxy_state != "building")
            act_seg.triggered.connect(self.proxy_rebuild_segments_requested.emit)
            menu.addAction(act_seg)
        menu.exec(self.btn_proxy.mapToGlobal(pos))

    def _on_auto_proxy_action_triggered(self, checked: bool) -> None:
        self._auto_proxy_enabled = bool(checked)
        self.auto_proxy_toggled.emit(self._auto_proxy_enabled)

    def set_hdr_source(
        self, is_hdr: bool, hdr_format: str | None = None, enabled: bool = True
    ) -> None:
        """Show compact clickable HDR -> SDR badge strictly on HDR (PQ/HLG) footage."""
        self._is_hdr_source = bool(is_hdr)
        self._hdr_format = str(hdr_format).upper() if hdr_format else None
        self._hdr_tonemap_enabled = bool(enabled)
        self.btn_hdr_sdr.blockSignals(True)
        self.btn_hdr_sdr.setChecked(self._hdr_tonemap_enabled)
        self.btn_hdr_sdr.blockSignals(False)
        self.btn_hdr_sdr.setVisible(self._is_hdr_source)
        self._refresh_hdr_badge_ui()

    def set_hdr_tonemap_enabled(self, enabled: bool, emit: bool = False) -> None:
        val = bool(enabled)
        self._hdr_tonemap_enabled = val
        if self.btn_hdr_sdr.isChecked() != val:
            self.btn_hdr_sdr.blockSignals(True)
            self.btn_hdr_sdr.setChecked(val)
            self.btn_hdr_sdr.blockSignals(False)
        self._refresh_hdr_badge_ui()
        if emit:
            self.hdr_tonemap_toggled.emit(val)

    def _on_hdr_sdr_toggled(self, checked: bool) -> None:
        self._hdr_tonemap_enabled = bool(checked)
        self._refresh_hdr_badge_ui()
        self.hdr_tonemap_toggled.emit(self._hdr_tonemap_enabled)

    def _refresh_hdr_badge_ui(self) -> None:
        self.btn_hdr_sdr.setToolTip(tip("preview.hdr_sdr"))
        if self._hdr_tonemap_enabled:
            self.btn_hdr_sdr.setText(tr("preview.hdr_sdr_on"))
            self.btn_hdr_sdr.setStyleSheet(
                "QPushButton { background: rgba(56, 189, 248, 0.20); border: 1px solid #38BDF8; "
                "color: #E0F2FE; font-weight: 700; padding: 3px 8px; border-radius: 5px; }"
            )
        else:
            self.btn_hdr_sdr.setText(tr("preview.hdr_sdr_off"))
            self.btn_hdr_sdr.setStyleSheet(
                "QPushButton { background: rgba(148, 163, 184, 0.12); border: 1px solid #475569; "
                "color: #CBD5E1; font-weight: 600; padding: 3px 8px; border-radius: 5px; }"
            )

    def set_audio_available(self, has_audio: bool) -> None:
        self._audio_available = bool(has_audio)
        self.btn_mute.setEnabled(self._audio_available)
        self.sl_volume.setEnabled(self._audio_available)
        self.btn_audio_scrub.setEnabled(self._audio_available)
        self._refresh_audio_controls_ui()

    def set_muted(self, muted: bool) -> None:
        m = bool(muted)
        if self.btn_mute.isChecked() != m:
            self.btn_mute.blockSignals(True)
            self.btn_mute.setChecked(m)
            self.btn_mute.blockSignals(False)
        self._refresh_audio_controls_ui()

    def set_volume(self, volume: float) -> None:
        v = int(round(max(0.0, min(1.0, float(volume))) * 100.0))
        if self.sl_volume.value() != v:
            self.sl_volume.blockSignals(True)
            self.sl_volume.setValue(v)
            self.sl_volume.blockSignals(False)

    def needs_high_res_preview(self) -> bool:
        """True when zoom > 1.5x or WB Eyedropper is active."""
        return bool(self.display.eyedropper_active or self.display.view_zoom > 1.5)

    def _emit_high_res_if_changed(self) -> None:
        need = self.needs_high_res_preview()
        if need != self._last_high_res_needed:
            self._last_high_res_needed = need
            self.high_res_needed_changed.emit(need)

    def _update_zoom_label(self, zoom: float) -> None:
        self.btn_zoom_reset.setText(tr("preview.zoom_reset", pct=int(round(zoom * 100.0))))

    def _on_display_zoom_changed(self, zoom: float) -> None:
        self._update_zoom_label(zoom)
        self._emit_high_res_if_changed()

    def reset_view(self) -> None:
        self.display.reset_view()

    @property
    def wb_patch_size(self) -> int:
        return self._wb_patch_size

    def set_wb_patch_size(self, patch_size: int) -> None:
        sz = 5 if int(patch_size) >= 5 else 3
        self._wb_patch_size = sz
        self.display.set_wb_patch_size(sz)

    def set_compare_toggle(self, active: bool) -> None:
        active_b = bool(active)
        if self.btn_compare.isChecked() != active_b:
            self.btn_compare.blockSignals(True)
            self.btn_compare.setChecked(active_b)
            self.btn_compare.blockSignals(False)
        self._compare_toggle = active_b
        self._update_compare_badge()

    @property
    def last_graded_bgr(self) -> np.ndarray | None:
        return self._last_graded_bgr

    @property
    def last_clean_graded_bgr(self) -> np.ndarray | None:
        return self._last_clean_graded_bgr

    @property
    def last_rendered_bgr(self) -> np.ndarray | None:
        return self._last_rendered_bgr

    @property
    def preview_mode(self) -> str:
        return self._preview_mode

    def _on_mode_btn_clicked(self, mode: str) -> None:
        self.set_preview_mode(mode, emit=True)

    def set_preview_mode(self, mode: str, emit: bool = False) -> None:
        """Switch segmented toolbar toggle & display mode between 'source' and 'output'."""
        norm = "source" if str(mode).lower() == "source" else "output"
        changed = norm != self._preview_mode
        self._preview_mode = norm
        self.btn_mode_source.blockSignals(True)
        self.btn_mode_output.blockSignals(True)
        self.btn_mode_source.setChecked(norm == "source")
        self.btn_mode_output.setChecked(norm == "output")
        self.btn_mode_source.blockSignals(False)
        self.btn_mode_output.blockSignals(False)
        self.display.set_preview_mode(norm)
        if changed:
            self.reset_view()
            if norm == "source":
                self._last_wm_draggable = False
                self.display.set_watermark_draggable(False)
                if self.display.skin_roi_active:
                    self.set_skin_roi_mode(False)
                self.display.set_skin_roi_visible(False)
            if emit:
                self.preview_mode_changed.emit(norm)

    def clear_cached_frames(self) -> None:
        """Release retained preview numpy frame buffers when switching videos."""
        self._last_ungraded_bgr = None
        self._last_clean_graded_bgr = None
        self._last_graded_bgr = None
        self._last_rendered_bgr = None
        self.display.set_source_overlays(None, None)
        self.display.set_tracking_status("")

    def set_thirds_visible(self, visible: bool) -> None:
        self.display.show_thirds = bool(visible)
        self.display.update()

    def is_thirds_visible(self) -> bool:
        return bool(self.display.show_thirds)

    def set_safe_zone_visible(self, visible: bool) -> None:
        self.display.show_safe_zone = bool(visible)
        self.display.update()

    def is_safe_zone_visible(self) -> bool:
        return bool(self.display.show_safe_zone)

    def set_tracking_overlay_visible(self, visible: bool) -> None:
        self.display.show_tracking_overlay = bool(visible)
        self.display.update()

    def is_tracking_overlay_visible(self) -> bool:
        return bool(self.display.show_tracking_overlay)

    def set_eyedropper_mode(self, active: bool) -> None:
        active_b = bool(active)
        if active_b and self.display.skin_roi_active:
            self.set_skin_roi_mode(False)
        self.display.set_eyedropper_active(active_b)
        self.eyedropper_mode_changed.emit(active_b)
        self._emit_high_res_if_changed()

    def set_skin_roi_mode(self, active: bool) -> None:
        active_b = bool(active)
        if active_b and self.display.eyedropper_active:
            self.set_eyedropper_mode(False)
        self.display.set_skin_roi_active(active_b)
        if active_b:
            self.display.set_skin_roi_visible(True)
        self.skin_roi_mode_changed.emit(active_b)

    @property
    def skin_roi(self) -> tuple[float, float, float, float] | None:
        return self.display._skin_roi_norm

    def set_skin_roi(
        self, roi: tuple[float, float, float, float] | None, emit: bool = False
    ) -> None:
        norm = normalize_roi(roi)
        self.display.set_skin_roi(norm)
        self.display.set_skin_roi_visible(norm is not None)
        if emit:
            self.skin_roi_changed.emit(norm)

    def set_skin_roi_visible(self, visible: bool) -> None:
        self.display.set_skin_roi_visible(visible)

    def clear_skin_roi(self, emit: bool = True) -> None:
        self.display.set_skin_roi(None)
        self.display.set_skin_roi_visible(False)
        if emit:
            self.skin_roi_changed.emit(None)

    def _on_canvas_skin_roi_selected(self, roi: object) -> None:
        self.skin_roi_changed.emit(roi)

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

    def _on_canvas_eyedropper_hover(self, px: int, py: int) -> None:
        if self._last_ungraded_bgr is None:
            return
        patch_size = int(self._wb_patch_size or 3)
        rgb = sample_patch_rgb(
            self._last_ungraded_bgr, px, py, patch_size=patch_size, method="median"
        )
        self.display.set_hover_sample((px, py), rgb)

    def _on_canvas_eyedropper_click(self, px: int, py: int) -> None:
        if self._last_ungraded_bgr is None:
            return
        patch_size = int(self._wb_patch_size or 3)
        res: WhiteBalancePickResult = pick_white_balance(
            self._last_ungraded_bgr, px, py, patch_size=patch_size, method="median"
        )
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
        proxy_max_dim_override: int | None = None,
        is_playing: bool = False,
        transition_effect: PreviewTransitionEffect | None = None,
        dissolve_from_bgr: np.ndarray | None = None,
        tracking_status: str = "",
        master_fade_gain: float = 1.0,
        preview_mode: str = "output",
        target_bbox: tuple[float, float, float, float] | None = None,
        has_track: bool = False,
    ) -> None:
        """Render proxy preview in 'output' (cropped/stabilized) or 'source' (full-frame) mode."""
        sh, sw = source_bgr.shape[:2]
        mode = "source" if str(preview_mode).lower() == "source" else "output"
        eff_max_dim = (
            int(proxy_max_dim_override)
            if proxy_max_dim_override is not None
            else self.proxy_max_dim
        )
        full_w = max(2, int(src_full_w))
        full_h = max(2, int(src_full_h))
        out_w = max(2, int(transform_params.output_width))
        out_h = max(2, int(transform_params.output_height))

        if self.display._preview_mode != mode:
            self.display.set_preview_mode(mode)

        if mode == "source":
            # Full-frame Source preview preserving exact original aspect ratio
            src_max = max(full_w, full_h)
            if src_max > eff_max_dim:
                s_scale = eff_max_dim / float(src_max)
                prev_w = max(2, int(round(full_w * s_scale)))
                prev_h = max(2, int(round(full_h * s_scale)))
            else:
                prev_w, prev_h = full_w, full_h

            # Avoid upscaling beyond already-decoded proxy resolution when aspect matches
            if max(sw, sh) <= eff_max_dim and abs((sw / float(max(1, sh))) - (full_w / float(full_h))) < 0.02:
                prev_w, prev_h = sw, sh
                ungraded = source_bgr
            elif sw == prev_w and sh == prev_h:
                ungraded = source_bgr
            else:
                interp = (
                    cv2.INTER_LINEAR
                    if is_playing
                    else (cv2.INTER_AREA if (prev_w < sw or prev_h < sh) else cv2.INTER_CUBIC)
                )
                ungraded = cv2.resize(source_bgr, (prev_w, prev_h), interpolation=interp)

            self._last_ungraded_bgr = ungraded
            if self.bypass_grade:
                graded = ungraded
            else:
                graded = apply_grade(ungraded, grade_params, use_gpu=True)
            self._last_clean_graded_bgr = graded
            self._last_graded_bgr = graded

            # Real-time segment transitions still work in Source mode
            display_bgr = apply_preview_transition(graded, transition_effect, dissolve_from_bgr)

            # Hide & lock output watermark in Source mode to prevent accidental drag in wrong space
            if self._last_wm_draggable is not False:
                self._last_wm_draggable = False
                self.display.set_watermark_draggable(False)

            # Stage 5: Intro/Outro master fade to black
            display_bgr = apply_master_fade(display_bgr, master_fade_gain)

            # Compute inverse-mapped output crop quad & target bbox overlays when tracked
            crop_quad: list[tuple[float, float]] | None = None
            bbox_norm: tuple[float, float, float, float] | None = None
            if has_track and frame_state != "untracked_disabled":
                try:
                    crop_quad = compute_source_crop_quad_norm(
                        full_w, full_h, center_full_xy, transform_params
                    )
                except Exception:
                    crop_quad = None
                if target_bbox is not None and len(target_bbox) == 4:
                    x1, y1, x2, y2 = [float(v) for v in target_bbox]
                    nx1 = max(0.0, min(1.0, x1 / float(full_w)))
                    ny1 = max(0.0, min(1.0, y1 / float(full_h)))
                    nx2 = max(nx1, min(1.0, x2 / float(full_w)))
                    ny2 = max(ny1, min(1.0, y2 / float(full_h)))
                    if (nx2 - nx1) > 1e-4 and (ny2 - ny1) > 1e-4:
                        bbox_norm = (nx1, ny1, nx2 - nx1, ny2 - ny1)

            self._last_rendered_bgr = display_bgr
            self.display.set_source_overlays(crop_quad, bbox_norm)
            self.display.set_tracking_status(tracking_status)
            self.display.set_preview_bgr(display_bgr)
            state_txt = f" | {frame_state}" if frame_state else ""
            info_txt = f"Source: {full_w}x{full_h}  |  Preview: {prev_w}x{prev_h}{state_txt}"
            if info_txt != self._last_info_text:
                self._last_info_text = info_txt
                self.lbl_info.setText(info_txt)
            return

        # Output mode: exact full-space affine geometry for zero-jump proxy switching
        max_dim = max(out_w, out_h)
        if max_dim > eff_max_dim:
            p_scale = eff_max_dim / float(max_dim)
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
        # Compute affine in full-source pixel space and map exact pixel centers into proxy space
        # so 960px playback / 1280px pause / 1920px hi-res proxies align with zero jump or flicker.
        m_full, _ = compute_clamped_affine(
            int(max(3, src_full_w)), int(max(3, src_full_h)), center_full_xy, proxy_tp
        )
        rx = float(src_full_w) / float(max(1, sw))
        ry = float(src_full_h) / float(max(1, sh))
        m_proxy = m_full.copy()
        m_proxy[:, 0] *= rx
        m_proxy[:, 1] *= ry
        m_proxy[:, 2] += m_full[:, 0] * (0.5 * (rx - 1.0)) + m_full[:, 1] * (0.5 * (ry - 1.0))

        interp = cv2.INTER_LINEAR if is_playing else proxy_tp.interpolation
        ungraded = cv2.warpAffine(
            source_bgr,
            m_proxy,
            (prev_w, prev_h),
            flags=interp,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        self._last_ungraded_bgr = ungraded

        if self.bypass_grade:
            graded = ungraded
        else:
            graded = apply_grade(ungraded, grade_params, use_gpu=True)
        # Cache pre-transition, pre-watermark graded frame for histogram & cross-dissolve tail snapshots
        self._last_clean_graded_bgr = graded
        self._last_graded_bgr = graded

        # Apply real-time preview transition strictly AFTER 33^3 LUT and BEFORE watermark
        display_bgr = apply_preview_transition(graded, transition_effect, dissolve_from_bgr)

        wm_drag = bool(watermark_cfg.enabled and watermark_cfg.mode != "none")
        if self._last_wm_draggable is not wm_drag:
            self._last_wm_draggable = wm_drag
            self.display.set_watermark_draggable(wm_drag)
        if watermark_cfg.enabled:
            display_bgr = self._wm_renderer.apply(display_bgr, watermark_cfg)

        # Stage 5: Post-watermark master fade (fades video + watermark together to pure black)
        display_bgr = apply_master_fade(display_bgr, master_fade_gain)

        self._last_rendered_bgr = display_bgr
        self.display.set_source_overlays(None, None)
        self.display.set_tracking_status(tracking_status)
        self.display.set_preview_bgr(display_bgr)
        state_txt = f" | {frame_state}" if frame_state else ""
        info_txt = f"Export: {out_w}x{out_h}  |  Preview: {prev_w}x{prev_h}{state_txt}"
        if info_txt != self._last_info_text:
            self._last_info_text = info_txt
            self.lbl_info.setText(info_txt)
