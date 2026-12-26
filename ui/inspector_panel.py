"""Right Inspector Panel with Trim, Framing, Color, Watermark, and Export tabs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.color_grade import (
    COLOR_SLICE_ORDER,
    ColorGradeParams,
    ColorSliceAdjustment,
    default_color_slices,
    load_cube_lut,
)
from core.exporter import (
    CQ_TIER_VALUES,
    QUICK_EXPORT_PRESETS,
    AutoMatchStrategy,
    CQTier,
    ExportCodec,
    ExportConfig,
    ExportRecommendation,
    RateControlMode,
    codec_container_extension,
    codec_to_legacy_preset,
    estimate_export_size,
    is_audio_copy_compatible,
    is_mezzanine_codec,
)
from core.transform import (
    ANCHOR_BBOX_CENTER,
    ANCHOR_SMART_CORE,
    VERTICAL_STABILIZE_DEFAULT_ZOOM,
    TrajectoryStabilizationConfig,
    default_handheld_stabilization_config,
    format_aspect_ratio_label,
    snap_even_dimension,
)
from core.video_io import VideoMetadata
from core.segments import (
    DEFAULT_MASTER_FADE_SEC,
    DEFAULT_TRANSITION_DURATION_SEC,
    MAX_MASTER_FADE_SEC,
    MAX_TRANSITION_DURATION_SEC,
    MIN_MASTER_FADE_SEC,
    MIN_TRANSITION_DURATION_SEC,
    ExportMode,
    SegmentPlan,
    TransitionType,
    build_segment_output_filename,
    is_range_covered_by,
)
from core.smart_cut import (
    DEFAULT_SMART_CUT_MIN_CLIP_SEC,
    DEFAULT_SMART_CUT_MIN_GAP_SEC,
    DEFAULT_SMART_CUT_PADDING_SEC,
    CutAdvisorParams,
    SmartCutSuggestion,
)
from core.scopes import (
    SKIN_TONE_ANGLE_DEG,
    VectorscopeResult,
    compute_vectorscope,
    get_rec709_targets_75,
)
from core.watermark import WatermarkConfig, import_custom_font, list_system_fonts
from ui.i18n import format_rich_tooltip, tip, tr
from ui.preset_io import (
    delete_color_profile,
    list_color_profiles,
    load_color_profile,
    save_color_profile,
)


_CODEC_TIP_KEYS: dict[ExportCodec, str] = {
    ExportCodec.H264_8BIT: "export.codec_h264_8bit",
    ExportCodec.HEVC_8BIT: "export.codec_hevc_8bit",
    ExportCodec.HEVC_10BIT: "export.codec_hevc_10bit",
    ExportCodec.PRORES_422_PROXY: "export.codec_prores_422_proxy",
    ExportCodec.PRORES_422_LT: "export.codec_prores_422_lt",
    ExportCodec.PRORES_422_STANDARD: "export.codec_prores_422_standard",
    ExportCodec.DNXHR_SQ: "export.codec_dnxhr_sq",
    ExportCodec.DNXHR_HQ: "export.codec_dnxhr_hq",
    ExportCodec.DNXHR_HQX: "export.codec_dnxhr_hqx",
    ExportCodec.AV1: "export.codec_av1",
}

_WM_CORNER_TR_KEYS: dict[str, str] = {
    "top-left": "wm.pos_top_left",
    "top-right": "wm.pos_top_right",
    "bottom-left": "wm.pos_bottom_left",
    "bottom-right": "wm.pos_bottom_right",
}

_SLICE_SWATCH_HEX: dict[str, str] = {
    "red": "#EF4444",
    "yellow": "#EAB308",
    "green": "#22C55E",
    "cyan": "#06B6D4",
    "blue": "#3B82F6",
    "magenta": "#D946EF",
    "skin": "#F2B694",
}


class MiniHistogramWidget(QWidget):
    """Compact realtime RGB + Rec.709 Luma histogram for the Color tab."""

    _BINS = 64

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(68)
        self.setMinimumWidth(180)
        self._r: np.ndarray | None = None
        self._g: np.ndarray | None = None
        self._b: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self._empty_text: str = "Histogram"

    def set_empty_text(self, text: str) -> None:
        self._empty_text = text
        if self._y is None:
            self.update()

    def clear(self) -> None:
        self._r = self._g = self._b = self._y = None
        self.update()

    def update_from_bgr(self, frame_bgr: np.ndarray | None) -> None:
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
            self.clear()
            return
        # Stride down large previews so histogram update stays sub-millisecond
        step = max(1, int(max(frame_bgr.shape[0], frame_bgr.shape[1]) // 240))
        sub = frame_bgr[::step, ::step]
        b_ch = sub[:, :, 0]
        g_ch = sub[:, :, 1]
        r_ch = sub[:, :, 2]
        y_ch = np.clip(
            0.0722 * b_ch.astype(np.float32)
            + 0.7152 * g_ch.astype(np.float32)
            + 0.2126 * r_ch.astype(np.float32),
            0.0,
            255.0,
        ).astype(np.uint8)

        hb, _ = np.histogram(b_ch, bins=self._BINS, range=(0, 256))
        hg, _ = np.histogram(g_ch, bins=self._BINS, range=(0, 256))
        hr, _ = np.histogram(r_ch, bins=self._BINS, range=(0, 256))
        hy, _ = np.histogram(y_ch, bins=self._BINS, range=(0, 256))

        peak = float(max(hr.max(), hg.max(), hb.max(), hy.max(), 1))
        self._r = (hr.astype(np.float32) / peak).clip(0.0, 1.0)
        self._g = (hg.astype(np.float32) / peak).clip(0.0, 1.0)
        self._b = (hb.astype(np.float32) / peak).clip(0.0, 1.0)
        self._y = (hy.astype(np.float32) / peak).clip(0.0, 1.0)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, float(self.width() - 1), float(self.height() - 1))
        p.setPen(QPen(QColor("#293040"), 1))
        p.setBrush(QColor("#0E1015"))
        p.drawRoundedRect(rect, 8, 8)

        inner = rect.adjusted(4, 5, -4, -4)
        # Subtle vertical grid lines at 25% / 50% / 75%
        p.setPen(QPen(QColor(255, 255, 255, 20), 1))
        for frac in (0.25, 0.5, 0.75):
            gx = inner.left() + inner.width() * frac
            p.drawLine(QPointF(gx, inner.top()), QPointF(gx, inner.bottom()))

        if self._y is None or self._r is None or self._g is None or self._b is None:
            p.setPen(QColor("#71717A"))
            p.drawText(inner, Qt.AlignmentFlag.AlignCenter, self._empty_text)
            return

        def _poly(vals: np.ndarray, closed: bool) -> QPolygonF:
            n = len(vals)
            pts: list[QPointF] = []
            if closed:
                pts.append(QPointF(inner.left(), inner.bottom()))
            for i, v in enumerate(vals):
                fx = i / float(max(1, n - 1))
                px = inner.left() + fx * inner.width()
                py = inner.bottom() - float(v) * inner.height()
                pts.append(QPointF(px, py))
            if closed:
                pts.append(QPointF(inner.right(), inner.bottom()))
            return QPolygonF(pts)

        # Clip channels inside rounded histogram frame
        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect.adjusted(1, 1, -1, -1), 5, 5)
        p.setClipPath(clip_path)

        for vals, fill_rgba, stroke_rgba in (
            (self._r, QColor(239, 68, 68, 80), QColor(239, 68, 68, 175)),
            (self._g, QColor(34, 197, 94, 80), QColor(34, 197, 94, 175)),
            (self._b, QColor(59, 130, 246, 85), QColor(59, 130, 246, 185)),
        ):
            p.setPen(QPen(stroke_rgba, 1.0))
            p.setBrush(fill_rgba)
            p.drawPolygon(_poly(vals, closed=True))

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(244, 244, 245, 225), 1.3))
        p.drawPolyline(_poly(self._y, closed=False))


class VectorscopeWidget(QWidget):
    """Rec.709 YCbCr circular vectorscope with 75%/100% rings, 6 targets, and 123 deg Skin Tone Line."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(156)
        self.setMinimumWidth(180)
        self._result: VectorscopeResult | None = None
        self._pixmap: QPixmap | None = None
        self._roi: tuple[float, float, float, float] | None = None
        self._empty_text: str = "Vectorscope (Rec.709)"
        self._roi_badge_text: str = "ROI"

    def set_texts(self, empty_text: str, roi_badge_text: str) -> None:
        self._empty_text = empty_text
        self._roi_badge_text = roi_badge_text
        self.update()

    def clear(self) -> None:
        self._result = None
        self._pixmap = None
        self.update()

    def set_roi(self, roi: tuple[float, float, float, float] | None) -> None:
        self._roi = roi
        self.update()

    def update_from_bgr(
        self,
        frame_bgr: np.ndarray | None,
        roi: tuple[float, float, float, float] | None = None,
    ) -> None:
        self._roi = roi
        res = compute_vectorscope(frame_bgr, roi=roi, grid_size=128)
        if res is None:
            self.clear()
            return
        self._result = res
        gs = res.rgba.shape[0]
        qimg = QImage(res.rgba.data, gs, gs, gs * 4, QImage.Format.Format_RGBA8888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = QRectF(0.5, 0.5, float(self.width() - 1), float(self.height() - 1))
        p.setPen(QPen(QColor("#293040"), 1))
        p.setBrush(QColor("#0E1015"))
        p.drawRoundedRect(rect, 8, 8)

        inner = rect.adjusted(4, 4, -4, -4)
        cx = inner.center().x()
        cy = inner.center().y()
        radius = max(24.0, min(inner.width(), inner.height()) * 0.5 - 10.0)

        # Dark circular scope disk
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#08090D"))
        p.drawEllipse(QPointF(cx, cy), radius, radius)

        # Subtle crosshair axes (X = +Cb right, Y = +Cr up)
        p.setPen(QPen(QColor(255, 255, 255, 24), 1.0))
        p.drawLine(QPointF(cx - radius, cy), QPointF(cx + radius, cy))
        p.drawLine(QPointF(cx, cy - radius), QPointF(cx, cy + radius))

        # 75% dashed reference ring and 100% outer ring
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 38), 1.0, Qt.PenStyle.DashLine))
        p.drawEllipse(QPointF(cx, cy), radius * 0.75, radius * 0.75)
        p.setPen(QPen(QColor(255, 255, 255, 58), 1.0))
        p.drawEllipse(QPointF(cx, cy), radius, radius)

        # 123 deg Skin Tone Line (I-Line)
        rad_i = math.radians(SKIN_TONE_ANGLE_DEG)
        ix = cx + math.cos(rad_i) * radius
        iy = cy - math.sin(rad_i) * radius
        p.setPen(QPen(QColor(245, 186, 138, 200), 1.3, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(cx, cy), QPointF(ix, iy))

        # Density trace inside circular clip
        if self._pixmap is not None:
            p.save()
            circ = QPainterPath()
            circ.addEllipse(QPointF(cx, cy), radius, radius)
            p.setClipPath(circ)
            dst = QRectF(cx - radius, cy - radius, radius * 2.0, radius * 2.0)
            p.drawPixmap(dst, self._pixmap, QRectF(self._pixmap.rect()))
            p.restore()
        else:
            p.setPen(QColor("#71717A"))
            p.drawText(inner, Qt.AlignmentFlag.AlignCenter, self._empty_text)

        # 6 Rec.709 75% target markers & crisp labels
        font = QFont(p.font())
        font.setPointSize(7)
        font.setBold(True)
        p.setFont(font)
        fm = p.fontMetrics()
        for t in get_rec709_targets_75():
            tx = cx + t.u * radius
            ty = cy - t.v * radius
            col = QColor(t.color_hex)
            col.setAlpha(210)
            p.setPen(QPen(col, 1.1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(tx - 3.0, ty - 3.0, 6.0, 6.0))
            norm_len = max(1e-4, math.hypot(t.u, t.v))
            lx = tx + (t.u / norm_len) * 10.0
            ly = ty - (t.v / norm_len) * 10.0
            tw = fm.horizontalAdvance(t.code)
            th = fm.height()
            p.setPen(col)
            p.drawText(
                QRectF(lx - tw * 0.5 - 1.0, ly - th * 0.5, tw + 2.0, th),
                Qt.AlignmentFlag.AlignCenter,
                t.code,
            )

        # Compact ROI indicator pill in top-left corner when Skin Scope ROI is active
        if self._roi is not None:
            badge_font = QFont(p.font())
            badge_font.setPointSize(8)
            badge_font.setBold(True)
            p.setFont(badge_font)
            bfm = p.fontMetrics()
            bw = bfm.horizontalAdvance(self._roi_badge_text) + 12
            bh = bfm.height() + 4
            pill = QRectF(inner.left() + 2, inner.top() + 2, bw, bh)
            p.setPen(QPen(QColor("#F59E0B"), 1.0))
            p.setBrush(QColor(120, 53, 15, 200))
            p.drawRoundedRect(pill, 4, 4)
            p.setPen(QColor("#FEF3C7"))
            p.drawText(pill, Qt.AlignmentFlag.AlignCenter, self._roi_badge_text)


class ColorScopeWidget(QWidget):
    """In-place toggleable scope container: Histogram (68px) or Rec.709 Vectorscope (156px)."""

    mode_changed = Signal(str)  # "histogram" | "vectorscope"
    skin_roi_toggled = Signal(bool)
    skin_roi_cleared = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._mode: str = "histogram"
        self._skin_roi: tuple[float, float, float, float] | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        hdr = QWidget()
        hdr.setFixedHeight(22)
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(4)

        btn_style = (
            "QPushButton { padding: 1px 8px; border: 1px solid #293040; border-radius: 5px; "
            "background: #151820; color: #94A3B8; font-size: 11px; font-weight: 600; } "
            "QPushButton:checked { background: rgba(59, 130, 246, 0.24); border-color: #60A5FA; color: #EFF6FF; }"
        )
        roi_style = (
            "QPushButton { padding: 1px 7px; border: 1px solid #293040; border-radius: 5px; "
            "background: #151820; color: #CBD5E1; font-size: 11px; font-weight: 600; } "
            "QPushButton:checked { background: rgba(245, 158, 11, 0.24); border-color: #F59E0B; color: #FEF3C7; }"
        )

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self.btn_mode_hist = QPushButton()
        self.btn_mode_hist.setCheckable(True)
        self.btn_mode_hist.setChecked(True)
        self.btn_mode_hist.setFixedHeight(22)
        self.btn_mode_hist.setStyleSheet(btn_style)
        self._mode_group.addButton(self.btn_mode_hist, 0)
        hl.addWidget(self.btn_mode_hist)

        self.btn_mode_vec = QPushButton()
        self.btn_mode_vec.setCheckable(True)
        self.btn_mode_vec.setFixedHeight(22)
        self.btn_mode_vec.setStyleSheet(btn_style)
        self._mode_group.addButton(self.btn_mode_vec, 1)
        hl.addWidget(self.btn_mode_vec)

        hl.addStretch(1)

        self.btn_skin_roi = QPushButton()
        self.btn_skin_roi.setCheckable(True)
        self.btn_skin_roi.setFixedHeight(22)
        self.btn_skin_roi.setStyleSheet(roi_style)
        self.btn_skin_roi.hide()
        self.btn_skin_roi.toggled.connect(self.skin_roi_toggled)
        hl.addWidget(self.btn_skin_roi)

        self.btn_clear_roi = QPushButton("×")
        self.btn_clear_roi.setFixedSize(22, 22)
        self.btn_clear_roi.setStyleSheet(
            "QPushButton { padding: 0; border: 1px solid #52525B; border-radius: 4px; "
            "background: #27272A; color: #F4F4F5; font-size: 12px; font-weight: 700; } "
            "QPushButton:hover { background: #3F3F46; }"
        )
        self.btn_clear_roi.hide()
        self.btn_clear_roi.clicked.connect(self._on_clear_roi_clicked)
        hl.addWidget(self.btn_clear_roi)

        root.addWidget(hdr)

        # Direct siblings (no QStackedWidget) so Histogram stays compact at 68px
        self.histogram = MiniHistogramWidget()
        self.vectorscope = VectorscopeWidget()
        self.vectorscope.hide()
        root.addWidget(self.histogram)
        root.addWidget(self.vectorscope)

        self._mode_group.idClicked.connect(
            lambda idx: self.set_mode("vectorscope" if idx == 1 else "histogram", emit=True)
        )

    def mode(self) -> str:
        return self._mode

    def _sync_roi_button_visibility(self) -> None:
        is_vec = self._mode == "vectorscope"
        self.btn_skin_roi.setVisible(is_vec)
        self.btn_clear_roi.setVisible(is_vec and self._skin_roi is not None)

    def set_mode(self, mode: str, emit: bool = True) -> None:
        target = "vectorscope" if str(mode) == "vectorscope" else "histogram"
        changed = target != self._mode
        self._mode = target

        self.btn_mode_hist.blockSignals(True)
        self.btn_mode_vec.blockSignals(True)
        self.btn_mode_hist.setChecked(target == "histogram")
        self.btn_mode_vec.setChecked(target == "vectorscope")
        self.btn_mode_hist.blockSignals(False)
        self.btn_mode_vec.blockSignals(False)

        is_vec = target == "vectorscope"
        self.histogram.setVisible(not is_vec)
        self.vectorscope.setVisible(is_vec)
        if not is_vec and self.btn_skin_roi.isChecked():
            self.btn_skin_roi.blockSignals(True)
            self.btn_skin_roi.setChecked(False)
            self.btn_skin_roi.blockSignals(False)
            self.skin_roi_toggled.emit(False)
        self._sync_roi_button_visibility()
        if emit and changed:
            self.mode_changed.emit(target)

    def set_skin_roi_checked(self, active: bool) -> None:
        active_b = bool(active)
        if self.btn_skin_roi.isChecked() != active_b:
            self.btn_skin_roi.blockSignals(True)
            self.btn_skin_roi.setChecked(active_b)
            self.btn_skin_roi.blockSignals(False)

    def set_skin_roi(self, roi: tuple[float, float, float, float] | None) -> None:
        self._skin_roi = roi
        self.vectorscope.set_roi(roi)
        self._sync_roi_button_visibility()

    def _on_clear_roi_clicked(self) -> None:
        self.set_skin_roi(None)
        self.set_skin_roi_checked(False)
        self.skin_roi_cleared.emit()

    def update_from_bgr(self, frame_bgr: np.ndarray | None) -> None:
        if self._mode == "vectorscope":
            self.vectorscope.update_from_bgr(frame_bgr, roi=self._skin_roi)
        else:
            self.histogram.update_from_bgr(frame_bgr)

    def retranslate_ui(self) -> None:
        self.btn_mode_hist.setText(tr("color.scope_histogram"))
        self.btn_mode_vec.setText(tr("color.scope_vectorscope"))
        self.btn_skin_roi.setText(tr("color.skin_roi_btn"))
        self.btn_skin_roi.setToolTip(tip("color.skin_roi"))
        self.btn_clear_roi.setText(tr("color.skin_roi_clear"))
        self.btn_clear_roi.setToolTip(tip("color.skin_roi_clear"))
        self.histogram.set_empty_text(tr("color.histogram_empty"))
        self.histogram.setToolTip(tip("color.histogram"))
        self.vectorscope.set_texts(tr("color.vectorscope_empty"), tr("color.skin_roi_badge"))
        self.vectorscope.setToolTip(tip("color.vectorscope"))


class PrecisionSliderRow(QWidget):
    """Synchronized label + horizontal QSlider + QDoubleSpinBox with double-click reset."""

    value_changed = Signal(float)
    editing_finished = Signal()

    def __init__(
        self,
        title: str,
        minimum: float,
        maximum: float,
        default: float,
        step: float = 0.01,
        decimals: int = 2,
        suffix: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.default = float(default)
        self.step = float(step)
        self._scale = int(round(1.0 / max(1e-6, self.step)))
        self._is_dragging = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(3)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self.lbl = QLabel(title)
        self.lbl.setToolTip(format_rich_tooltip(tr("slider.double_click_reset")))
        self.lbl.mouseDoubleClickEvent = lambda _e: self._on_label_double_click()  # type: ignore[method-assign]
        top.addWidget(self.lbl, 1)

        self.spin = QDoubleSpinBox()
        self.spin.setRange(self.minimum, self.maximum)
        self.spin.setSingleStep(self.step)
        self.spin.setDecimals(decimals)
        if suffix:
            self.spin.setSuffix(suffix)
        self.spin.setFixedWidth(82)
        self.spin.setValue(self.default)
        top.addWidget(self.spin)
        layout.addLayout(top)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(
            int(round(self.minimum * self._scale)),
            int(round(self.maximum * self._scale)),
        )
        self.slider.setValue(int(round(self.default * self._scale)))
        layout.addWidget(self.slider)

        self.slider.valueChanged.connect(self._on_slider_changed)
        self.slider.sliderPressed.connect(self._on_slider_pressed)
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.spin.valueChanged.connect(self._on_spin_changed)
        self.spin.editingFinished.connect(self.editing_finished)

    def _on_label_double_click(self) -> None:
        self.set_value(self.default, emit=True)
        self.editing_finished.emit()

    def _on_slider_pressed(self) -> None:
        self._is_dragging = True

    def _on_slider_released(self) -> None:
        self._is_dragging = False
        self.editing_finished.emit()

    def is_dragging(self) -> bool:
        return self._is_dragging

    def _on_slider_changed(self, iv: int) -> None:
        val = iv / float(self._scale)
        self.spin.blockSignals(True)
        self.spin.setValue(val)
        self.spin.blockSignals(False)
        self.value_changed.emit(val)

    def _on_spin_changed(self, val: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(val * self._scale)))
        self.slider.blockSignals(False)
        self.value_changed.emit(float(val))

    def set_title(self, title: str) -> None:
        self.lbl.setText(title)

    def set_tooltip_key(self, tooltip_key: str) -> None:
        """Attach localized explanation tooltip to both label and input controls."""
        ctrl_tip = tip(tooltip_key)
        lbl_tip = tip(tooltip_key, footnote_key="slider.double_click_reset")
        if not lbl_tip:
            lbl_tip = format_rich_tooltip(tr("slider.double_click_reset"))
        self.setToolTip(ctrl_tip)
        self.lbl.setToolTip(lbl_tip)
        self.slider.setToolTip(ctrl_tip)
        self.spin.setToolTip(ctrl_tip)

    def value(self) -> float:
        return float(self.spin.value())

    def set_value(self, val: float, emit: bool = False) -> None:
        clamped = max(self.minimum, min(self.maximum, float(val)))
        self.spin.blockSignals(True)
        self.slider.blockSignals(True)
        self.spin.setValue(clamped)
        self.slider.setValue(int(round(clamped * self._scale)))
        self.spin.blockSignals(False)
        self.slider.blockSignals(False)
        if emit:
            self.value_changed.emit(clamped)


class InspectorPanel(QFrame):
    """Tabbed right inspector: Trim | Framing | Color | Watermark | Export."""

    segment_enable_toggled = Signal(int, bool)
    segment_delete_requested = Signal(str)  # seg_id
    segment_label_changed = Signal(int, str)
    segment_bounds_changed = Signal(str, str, float, bool)  # seg_id, "start"|"end", new_sec, commit_undo
    segment_preview_edge_requested = Signal(str, str)  # seg_id, "head"|"tail"
    segment_jump_requested = Signal(float)
    segment_reset_requested = Signal()
    transition_changed = Signal(str, float)
    master_fade_changed = Signal(bool, float, bool, float)  # intro_en, intro_sec, outro_en, outro_sec
    pick_target_from_trim_requested = Signal()
    export_mode_changed = Signal(str)
    smart_cut_params_changed = Signal()
    smart_cut_apply_requested = Signal()

    framing_changed = Signal()
    smoothing_changed = Signal()
    color_changed = Signal()
    watermark_changed = Signal()
    eyedropper_toggled = Signal(bool)
    scope_mode_changed = Signal(str)
    skin_roi_toggled = Signal(bool)
    skin_roi_cleared = Signal()
    color_profile_feedback = Signal(str)
    wb_patch_size_changed = Signal(int)
    compare_toggled = Signal(bool)
    export_changed = Signal()
    export_resolution_requested = Signal(str, int, int)  # aspect, width, height
    reapply_recommendation_requested = Signal()
    open_last_export_requested = Signal()
    custom_resolution_changed = Signal(int, int)
    custom_ratio_apply_requested = Signal(float, float)
    custom_match_source_requested = Signal()
    edit_committed = Signal(str)
    edit_debounced = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("InspectorPanel")
        self.setMinimumWidth(360)
        self.setMaximumWidth(396)
        self._text_color: tuple[int, int, int] = (255, 255, 255)
        self._image_path: str | None = None
        self._wm_font_path: str | None = None
        self._wm_position: str = "bottom-right"
        self._wm_custom_x: float = 0.5
        self._wm_custom_y: float = 0.9
        self._color_slices: dict[str, ColorSliceAdjustment] = default_color_slices()
        self._active_slice_key: str = "red"
        self._slice_buttons: dict[str, QPushButton] = {}
        self._lut_path: str | None = None
        self._lut_size: int | None = None
        self._color_profiles_dir: Path | None = None
        self._export_video_meta: VideoMetadata | None = None
        self._export_effective_dur: float | None = None
        self._export_out_w: int = 1080
        self._export_out_h: int = 1920
        self._trim_plan: SegmentPlan | None = None
        self._trim_tracked_ranges: list[tuple[float, float]] | None = None
        self._trim_has_video: bool = False
        self._trim_has_track: bool = False
        self._trim_active_pts: float = 0.0
        self._trim_row_sig: tuple | None = None
        self._trim_rows: list[dict[str, object]] = []
        self._smart_cut_suggestion: SmartCutSuggestion | None = None
        self._smart_cut_has_track: bool = False
        self._export_source_stem: str = "video"
        self._encoder_caps: dict[str, bool] | None = None
        self._smart_rec: ExportRecommendation | None = None
        self._export_user_customized: bool = False
        self._applying_recommendation: bool = False
        self._scope_visible: bool = True
        self._last_export_path: str | None = None
        self._last_export_summary: str = ""
        self._hdr_to_sdr_enabled: bool = True
        self._quick_preset_buttons: dict[str, QPushButton] = {}
        self._all_sliders: list[PrecisionSliderRow] = []

        self._build_ui()
        self._wire_undo_signals()
        self.retranslate_ui()

    def _wire_undo_signals(self) -> None:
        excluded = {
            self.sl_sc_min_gap,
            self.sl_sc_min_clip,
            self.sl_sc_padding,
        }
        self._all_sliders = [
            s for s in self.findChildren(PrecisionSliderRow) if s not in excluded
        ]
        for sl in self._all_sliders:
            sl.editing_finished.connect(lambda: self.edit_committed.emit("slider"))
            sl.value_changed.connect(self._on_any_slider_value_changed)

    def _on_any_slider_value_changed(self, _v: float) -> None:
        if not self.has_active_slider_drag():
            self.edit_debounced.emit("slider")

    def has_active_slider_drag(self) -> bool:
        return any(s.is_dragging() for s in self._all_sliders)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("InspectorTabs")
        tb = self.tabs.tabBar()
        tb.setUsesScrollButtons(False)
        tb.setExpanding(True)
        tb.setElideMode(Qt.TextElideMode.ElideNone)
        root.addWidget(self.tabs)

        self.tabs.addTab(self._wrap_scroll(self._build_trim_tab()), "")
        self.tabs.addTab(self._wrap_scroll(self._build_framing_tab()), "")
        self.tabs.addTab(self._wrap_scroll(self._build_color_tab()), "")
        self.tabs.addTab(self._wrap_scroll(self._build_watermark_tab()), "")
        self.tabs.addTab(self._wrap_scroll(self._build_export_tab()), "")

    @staticmethod
    def _fmt_seg_time(sec: float) -> str:
        s = max(0.0, float(sec))
        m = int(s // 60)
        rem = s - m * 60
        return f"{m:02d}:{rem:05.2f}"

    def _build_trim_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        # 1) Summary card
        self.gb_trim_summary = QGroupBox()
        sum_lay = QVBoxLayout(self.gb_trim_summary)
        sum_lay.setSpacing(4)
        self.lbl_trim_summary = QLabel()
        self.lbl_trim_summary.setWordWrap(True)
        self.lbl_trim_summary.setStyleSheet("font-weight: 600;")
        sum_lay.addWidget(self.lbl_trim_summary)

        self.lbl_trim_shortcut_hint = QLabel()
        self.lbl_trim_shortcut_hint.setObjectName("MutedLabel")
        self.lbl_trim_shortcut_hint.setWordWrap(True)
        sum_lay.addWidget(self.lbl_trim_shortcut_hint)

        self.lbl_trim_untracked_warn = QLabel()
        self.lbl_trim_untracked_warn.setWordWrap(True)
        self.lbl_trim_untracked_warn.setStyleSheet(
            "color: #F59E0B; font-size: 11px; font-weight: 600;"
        )
        self.lbl_trim_untracked_warn.hide()
        sum_lay.addWidget(self.lbl_trim_untracked_warn)
        lay.addWidget(self.gb_trim_summary)

        # 1.5) Smart Cut Advisor card (shown after tracking completes; non-destructive)
        self.gb_smart_cut = QGroupBox()
        sc_lay = QVBoxLayout(self.gb_smart_cut)
        sc_lay.setContentsMargins(8, 8, 8, 8)
        sc_lay.setSpacing(6)

        self.lbl_smart_cut_summary = QLabel()
        self.lbl_smart_cut_summary.setWordWrap(True)
        self.lbl_smart_cut_summary.setStyleSheet("font-size: 11px; font-weight: 600; color: #93C5FD;")
        sc_lay.addWidget(self.lbl_smart_cut_summary)

        self.sl_sc_min_gap = PrecisionSliderRow(
            "", 4.0, 30.0, DEFAULT_SMART_CUT_MIN_GAP_SEC, step=0.5, decimals=1, suffix=" s"
        )
        self.sl_sc_min_clip = PrecisionSliderRow(
            "", 1.0, 10.0, DEFAULT_SMART_CUT_MIN_CLIP_SEC, step=0.5, decimals=1, suffix=" s"
        )
        self.sl_sc_padding = PrecisionSliderRow(
            "", 0.0, 2.0, DEFAULT_SMART_CUT_PADDING_SEC, step=0.1, decimals=1, suffix=" s"
        )
        for sl in (self.sl_sc_min_gap, self.sl_sc_min_clip, self.sl_sc_padding):
            sl.value_changed.connect(lambda _v: self.smart_cut_params_changed.emit())
            sc_lay.addWidget(sl)

        self.btn_apply_smart_cut = QPushButton()
        self.btn_apply_smart_cut.setObjectName("PrimaryButton")
        self.btn_apply_smart_cut.setEnabled(False)
        self.btn_apply_smart_cut.clicked.connect(self.smart_cut_apply_requested)
        sc_lay.addWidget(self.btn_apply_smart_cut)

        self.gb_smart_cut.hide()
        lay.addWidget(self.gb_smart_cut)

        # 2) Segments list card
        self.gb_trim_segments = QGroupBox()
        self.trim_segments_layout = QVBoxLayout(self.gb_trim_segments)
        self.trim_segments_layout.setContentsMargins(8, 8, 8, 8)
        self.trim_segments_layout.setSpacing(6)
        self.lbl_trim_empty = QLabel()
        self.lbl_trim_empty.setObjectName("MutedLabel")
        self.lbl_trim_empty.setWordWrap(True)
        self.trim_segments_layout.addWidget(self.lbl_trim_empty)
        lay.addWidget(self.gb_trim_segments)

        # 2.5) Independent Intro / Outro Master Fade card (post-watermark A/V fade to/from black)
        self.gb_master_fade = QGroupBox()
        mf_lay = QVBoxLayout(self.gb_master_fade)
        mf_lay.setContentsMargins(8, 8, 8, 8)
        mf_lay.setSpacing(6)

        mf_btn_ss = (
            "QPushButton { padding: 1px 6px; border: 1px solid #293040; border-radius: 4px; "
            "background: #1C202B; color: #CBD5E1; font-size: 10px; font-weight: 600; } "
            "QPushButton:hover { background: #263044; border-color: #60A5FA; color: #EFF6FF; }"
        )

        # Intro fade-in row
        in_row = QHBoxLayout()
        in_row.setContentsMargins(0, 0, 0, 0)
        in_row.setSpacing(4)
        self.chk_intro_fade = QCheckBox()
        self.chk_intro_fade.setChecked(False)
        self.chk_intro_fade.toggled.connect(lambda _c: self._on_master_fade_ui_changed(commit=True))
        in_row.addWidget(self.chk_intro_fade, 1)

        self.btn_intro_05 = QPushButton("0.5s")
        self.btn_intro_05.setFixedHeight(22)
        self.btn_intro_05.setStyleSheet(mf_btn_ss)
        self.btn_intro_05.clicked.connect(lambda: self._apply_master_fade_quick("intro", 0.50))
        in_row.addWidget(self.btn_intro_05)

        self.btn_intro_10 = QPushButton("1.0s")
        self.btn_intro_10.setFixedHeight(22)
        self.btn_intro_10.setStyleSheet(mf_btn_ss)
        self.btn_intro_10.clicked.connect(lambda: self._apply_master_fade_quick("intro", 1.00))
        in_row.addWidget(self.btn_intro_10)

        self.spin_intro_fade = QDoubleSpinBox()
        self.spin_intro_fade.setRange(MIN_MASTER_FADE_SEC, MAX_MASTER_FADE_SEC)
        self.spin_intro_fade.setSingleStep(0.10)
        self.spin_intro_fade.setDecimals(2)
        self.spin_intro_fade.setSuffix(" s")
        self.spin_intro_fade.setFixedWidth(74)
        self.spin_intro_fade.setValue(DEFAULT_MASTER_FADE_SEC)
        self.spin_intro_fade.setEnabled(False)
        self.spin_intro_fade.valueChanged.connect(lambda _v: self._on_master_fade_ui_changed(commit=False))
        self.spin_intro_fade.editingFinished.connect(lambda: self._on_master_fade_ui_changed(commit=True))
        in_row.addWidget(self.spin_intro_fade)
        mf_lay.addLayout(in_row)

        # Outro fade-out row
        out_row = QHBoxLayout()
        out_row.setContentsMargins(0, 0, 0, 0)
        out_row.setSpacing(4)
        self.chk_outro_fade = QCheckBox()
        self.chk_outro_fade.setChecked(False)
        self.chk_outro_fade.toggled.connect(lambda _c: self._on_master_fade_ui_changed(commit=True))
        out_row.addWidget(self.chk_outro_fade, 1)

        self.btn_outro_05 = QPushButton("0.5s")
        self.btn_outro_05.setFixedHeight(22)
        self.btn_outro_05.setStyleSheet(mf_btn_ss)
        self.btn_outro_05.clicked.connect(lambda: self._apply_master_fade_quick("outro", 0.50))
        out_row.addWidget(self.btn_outro_05)

        self.btn_outro_10 = QPushButton("1.0s")
        self.btn_outro_10.setFixedHeight(22)
        self.btn_outro_10.setStyleSheet(mf_btn_ss)
        self.btn_outro_10.clicked.connect(lambda: self._apply_master_fade_quick("outro", 1.00))
        out_row.addWidget(self.btn_outro_10)

        self.spin_outro_fade = QDoubleSpinBox()
        self.spin_outro_fade.setRange(MIN_MASTER_FADE_SEC, MAX_MASTER_FADE_SEC)
        self.spin_outro_fade.setSingleStep(0.10)
        self.spin_outro_fade.setDecimals(2)
        self.spin_outro_fade.setSuffix(" s")
        self.spin_outro_fade.setFixedWidth(74)
        self.spin_outro_fade.setValue(DEFAULT_MASTER_FADE_SEC)
        self.spin_outro_fade.setEnabled(False)
        self.spin_outro_fade.valueChanged.connect(lambda _v: self._on_master_fade_ui_changed(commit=False))
        self.spin_outro_fade.editingFinished.connect(lambda: self._on_master_fade_ui_changed(commit=True))
        out_row.addWidget(self.spin_outro_fade)
        mf_lay.addLayout(out_row)

        self.lbl_master_fade_hint = QLabel()
        self.lbl_master_fade_hint.setObjectName("MutedLabel")
        self.lbl_master_fade_hint.setWordWrap(True)
        mf_lay.addWidget(self.lbl_master_fade_hint)
        lay.addWidget(self.gb_master_fade)

        # 3) Transitions card (for Merge mode when >1 enabled segments)
        self.gb_trim_transition = QGroupBox()
        tr_lay = QVBoxLayout(self.gb_trim_transition)
        tr_lay.setSpacing(6)

        self.combo_transition = QComboBox()
        self.combo_transition.addItem("", TransitionType.HARD_CUT.value)
        self.combo_transition.addItem("", TransitionType.CROSS_DISSOLVE.value)
        self.combo_transition.addItem("", TransitionType.DIP_BLACK.value)
        self.combo_transition.addItem("", TransitionType.DIP_WHITE.value)
        self.combo_transition.currentIndexChanged.connect(self._on_trim_transition_ui_changed)
        tr_lay.addWidget(self.combo_transition)

        self.sl_transition_dur = PrecisionSliderRow(
            "",
            MIN_TRANSITION_DURATION_SEC,
            MAX_TRANSITION_DURATION_SEC,
            DEFAULT_TRANSITION_DURATION_SEC,
            step=0.05,
            decimals=2,
            suffix=" s",
        )
        self.sl_transition_dur.value_changed.connect(
            lambda _v: self._on_trim_transition_ui_changed()
        )
        tr_lay.addWidget(self.sl_transition_dur)

        self.lbl_transition_hint = QLabel()
        self.lbl_transition_hint.setObjectName("MutedLabel")
        self.lbl_transition_hint.setWordWrap(True)
        tr_lay.addWidget(self.lbl_transition_hint)
        lay.addWidget(self.gb_trim_transition)

        # 4) Action buttons
        self.btn_trim_reset = QPushButton()
        self.btn_trim_reset.clicked.connect(self.segment_reset_requested)
        self.btn_trim_reset.setEnabled(False)
        lay.addWidget(self.btn_trim_reset)

        self.btn_trim_next_track = QPushButton()
        self.btn_trim_next_track.setObjectName("SuccessButton")
        self.btn_trim_next_track.setMinimumHeight(36)
        self.btn_trim_next_track.clicked.connect(self.pick_target_from_trim_requested)
        self.btn_trim_next_track.setEnabled(False)
        lay.addWidget(self.btn_trim_next_track)

        lay.addStretch(1)
        return w

    def _apply_master_fade_quick(self, which: str, sec: float) -> None:
        val = max(MIN_MASTER_FADE_SEC, min(MAX_MASTER_FADE_SEC, float(sec)))
        if which == "intro":
            self.chk_intro_fade.blockSignals(True)
            self.spin_intro_fade.blockSignals(True)
            self.chk_intro_fade.setChecked(True)
            self.spin_intro_fade.setValue(val)
            self.chk_intro_fade.blockSignals(False)
            self.spin_intro_fade.blockSignals(False)
        else:
            self.chk_outro_fade.blockSignals(True)
            self.spin_outro_fade.blockSignals(True)
            self.chk_outro_fade.setChecked(True)
            self.spin_outro_fade.setValue(val)
            self.chk_outro_fade.blockSignals(False)
            self.spin_outro_fade.blockSignals(False)
        self._on_master_fade_ui_changed(commit=True)

    def _sync_master_fade_enabled_state(self) -> None:
        in_on = self.chk_intro_fade.isChecked()
        out_on = self.chk_outro_fade.isChecked()
        self.spin_intro_fade.setEnabled(in_on)
        self.spin_outro_fade.setEnabled(out_on)

    def _on_master_fade_ui_changed(self, commit: bool = False) -> None:
        self._sync_master_fade_enabled_state()
        self.master_fade_changed.emit(
            bool(self.chk_intro_fade.isChecked()),
            float(self.spin_intro_fade.value()),
            bool(self.chk_outro_fade.isChecked()),
            float(self.spin_outro_fade.value()),
        )
        if commit:
            self.edit_committed.emit("master_fade")
        else:
            self.edit_debounced.emit("master_fade")

    def get_master_fade_settings(self) -> tuple[bool, float, bool, float]:
        """Return (intro_enabled, intro_sec, outro_enabled, outro_sec)."""
        return (
            bool(self.chk_intro_fade.isChecked()),
            float(self.spin_intro_fade.value()),
            bool(self.chk_outro_fade.isChecked()),
            float(self.spin_outro_fade.value()),
        )

    def set_master_fade_settings(
        self,
        intro_enabled: bool,
        intro_sec: float,
        outro_enabled: bool,
        outro_sec: float,
        emit: bool = False,
    ) -> None:
        """Update Intro/Outro fade widgets without triggering spurious signals."""
        for wd in (
            self.chk_intro_fade,
            self.spin_intro_fade,
            self.chk_outro_fade,
            self.spin_outro_fade,
        ):
            wd.blockSignals(True)
        self.chk_intro_fade.setChecked(bool(intro_enabled))
        if not self.spin_intro_fade.hasFocus():
            self.spin_intro_fade.setValue(
                max(MIN_MASTER_FADE_SEC, min(MAX_MASTER_FADE_SEC, float(intro_sec)))
            )
        self.chk_outro_fade.setChecked(bool(outro_enabled))
        if not self.spin_outro_fade.hasFocus():
            self.spin_outro_fade.setValue(
                max(MIN_MASTER_FADE_SEC, min(MAX_MASTER_FADE_SEC, float(outro_sec)))
            )
        for wd in (
            self.chk_intro_fade,
            self.spin_intro_fade,
            self.chk_outro_fade,
            self.spin_outro_fade,
        ):
            wd.blockSignals(False)
        self._sync_master_fade_enabled_state()
        if emit:
            self._on_master_fade_ui_changed(commit=False)

    def _on_trim_transition_ui_changed(self) -> None:
        t_type = str(self.combo_transition.currentData() or TransitionType.HARD_CUT.value)
        dur = float(self.sl_transition_dur.value())
        self._sync_transition_enabled_state()
        self.refresh_export_mode_preview()
        self.transition_changed.emit(t_type, dur)

    def _sync_transition_enabled_state(self) -> None:
        n_en = len(self._trim_plan.enabled_segments()) if self._trim_plan is not None else 0
        multi = n_en > 1
        t_type = str(self.combo_transition.currentData() or TransitionType.HARD_CUT.value)
        self.combo_transition.setEnabled(multi)
        self.sl_transition_dur.setEnabled(multi and t_type != TransitionType.HARD_CUT.value)
        self.lbl_transition_hint.setText(
            tr("trim.trans_multi_hint") if multi else tr("trim.trans_single_hint")
        )

    def _clear_trim_rows(self) -> None:
        for row in self._trim_rows:
            holder = row.get("widget")
            if isinstance(holder, QWidget):
                self.trim_segments_layout.removeWidget(holder)
                holder.deleteLater()
        self._trim_rows.clear()
        self._trim_row_sig = None

    def set_segment_plan(
        self,
        plan: SegmentPlan | None,
        active_pts: float = 0.0,
        has_video: bool = False,
        has_track: bool = False,
        tracked_ranges: list[tuple[float, float]] | None = None,
    ) -> None:
        """Update Trim tab UI without rebuilding rows during label typing."""
        self._trim_plan = plan
        self._trim_active_pts = float(active_pts)
        self._trim_has_video = bool(has_video)
        self._trim_has_track = bool(has_track)
        self._trim_tracked_ranges = list(tracked_ranges) if tracked_ranges is not None else None

        self.btn_trim_next_track.setEnabled(self._trim_has_video)
        self.btn_trim_next_track.setText(
            tr("trim.retrack") if self._trim_has_track else tr("trim.next_track")
        )

        if plan is None or not self._trim_has_video:
            self._clear_trim_rows()
            self.lbl_trim_empty.show()
            self.lbl_trim_summary.setText(tr("trim.no_video"))
            self.lbl_trim_untracked_warn.hide()
            self.btn_trim_reset.setEnabled(False)
            self._sync_transition_enabled_state()
            self.refresh_export_mode_preview()
            return

        self.lbl_trim_empty.hide()
        enabled = plan.enabled_segments()
        eff_dur = plan.effective_duration_sec()
        self.lbl_trim_summary.setText(
            tr(
                "trim.summary_text",
                en=len(enabled),
                tot=len(plan.segments),
                eff=self._fmt_seg_time(eff_dur),
                full=self._fmt_seg_time(plan.duration_sec),
            )
        )
        self.btn_trim_reset.setEnabled(not plan.is_full_single_segment())

        # Warn gently if user re-enabled a segment outside previously tracked ranges
        untracked_exists = False
        if self._trim_has_track and self._trim_tracked_ranges is not None:
            for seg in enabled:
                if not is_range_covered_by(seg.start_sec, seg.end_sec, self._trim_tracked_ranges):
                    untracked_exists = True
                    break
        self.lbl_trim_untracked_warn.setVisible(untracked_exists)

        # Sync independent Intro/Outro master fade widgets without re-emitting signals
        self.set_master_fade_settings(
            plan.intro_fade_enabled,
            plan.intro_fade_sec,
            plan.outro_fade_enabled,
            plan.outro_fade_sec,
            emit=False,
        )

        # Sync transition widgets without re-emitting signals
        self.combo_transition.blockSignals(True)
        idx_t = self.combo_transition.findData(plan.transition_type.value)
        if idx_t >= 0:
            self.combo_transition.setCurrentIndex(idx_t)
        self.combo_transition.blockSignals(False)
        if not self.sl_transition_dur.is_dragging():
            self.sl_transition_dur.set_value(plan.transition_duration_sec, emit=False)
        self._sync_transition_enabled_state()
        self.refresh_export_mode_preview()

        # Rebuild row widgets only when structural identity/enabled state changes (preserves focus!)
        new_sig = tuple(
            (s.seg_id, bool(s.enabled))
            for s in plan.segments
        )
        if new_sig != self._trim_row_sig:
            self._clear_trim_rows()
            self._trim_row_sig = new_sig
            for i, seg in enumerate(plan.segments):
                row_w = QWidget()
                rl = QVBoxLayout(row_w)
                rl.setContentsMargins(6, 5, 6, 5)
                rl.setSpacing(4)

                top_l = QHBoxLayout()
                top_l.setContentsMargins(0, 0, 0, 0)
                top_l.setSpacing(6)

                chk = QCheckBox()
                chk.setChecked(seg.enabled)
                chk.setToolTip(tip("trim.segment_toggle"))
                chk.toggled.connect(
                    lambda checked, idx=i: self.segment_enable_toggled.emit(idx, bool(checked))
                )
                top_l.addWidget(chk)

                sid = seg.seg_id
                btn_jump = QPushButton(
                    f"#{i + 1}  {self._fmt_seg_time(seg.start_sec)}–{self._fmt_seg_time(seg.end_sec)} "
                    f"({seg.duration_sec:.1f}s)"
                )
                btn_jump.setStyleSheet(
                    "text-align: left; border: none; background: transparent; padding: 2px 4px; "
                    "font-family: Consolas, monospace; font-size: 11px;"
                )
                btn_jump.setCursor(Qt.CursorShape.PointingHandCursor)
                btn_jump.setToolTip(tip("trim.segment_jump"))
                btn_jump.clicked.connect(
                    lambda _c=False, _sid=sid: self._emit_segment_jump_by_id(_sid)
                )
                top_l.addWidget(btn_jump, 1)

                btn_del = QPushButton("✕")
                btn_del.setObjectName("SegDeleteBtn")
                btn_del.setFixedSize(22, 22)
                btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
                btn_del.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                btn_del.setStyleSheet(
                    "QPushButton#SegDeleteBtn {"
                    "  background: transparent; color: #94A3B8; border: 1px solid transparent;"
                    "  border-radius: 4px; font-size: 11px; font-weight: 700; padding: 0px;"
                    "}"
                    "QPushButton#SegDeleteBtn:hover {"
                    "  background: rgba(239, 68, 68, 45); color: #FCA5A5; border-color: #EF4444;"
                    "}"
                    "QPushButton#SegDeleteBtn:disabled {"
                    "  background: transparent; color: #3F4452; border-color: transparent;"
                    "}"
                )
                btn_del.clicked.connect(
                    lambda _c=False, _sid=sid: self.segment_delete_requested.emit(_sid)
                )
                top_l.addWidget(btn_del)
                rl.addLayout(top_l)

                bounds_row: dict[str, object] = {}
                if seg.enabled:
                    nudge_btn_ss = (
                        "QPushButton { padding: 1px 3px; border: 1px solid #293040; border-radius: 4px; "
                        "background: #1C202B; color: #CBD5E1; font-size: 10px; font-weight: 600; } "
                        "QPushButton:hover { background: #263044; border-color: #60A5FA; color: #EFF6FF; }"
                    )
                    preview_btn_ss = (
                        "QPushButton { padding: 1px 5px; border: 1px solid #2A3C58; border-radius: 4px; "
                        "background: rgba(59, 130, 246, 0.16); color: #93C5FD; font-size: 10px; font-weight: 700; } "
                        "QPushButton:hover { background: rgba(59, 130, 246, 0.34); border-color: #60A5FA; color: #EFF6FF; }"
                    )
                    spin_ss = (
                        "QDoubleSpinBox { background: #0E1015; border: 1px solid #293040; border-radius: 4px; "
                        "padding: 1px 4px; font-family: Consolas, monospace; font-size: 11px; color: #F4F4F5; }"
                    )
                    for edge_key, lbl_key, tip_key, prev_kind, prev_lbl_key, prev_tip_key, init_val in (
                        ("start", "trim.seg_start_short", "trim.seg_start", "head", "trim.preview_head_short", "trim.preview_head", seg.start_sec),
                        ("end", "trim.seg_end_short", "trim.seg_end", "tail", "trim.preview_tail_short", "trim.preview_tail", seg.end_sec),
                    ):
                        bl = QHBoxLayout()
                        bl.setContentsMargins(0, 0, 0, 0)
                        bl.setSpacing(3)

                        lbl_b = QLabel(tr(lbl_key))
                        lbl_b.setFixedWidth(26)
                        lbl_b.setStyleSheet("color: #94A3B8; font-size: 10px; font-weight: 600; border: none; background: transparent;")
                        lbl_b.setToolTip(tip(tip_key))
                        bl.addWidget(lbl_b)

                        btn_dec = QPushButton("-0.1")
                        btn_dec.setFixedSize(34, 22)
                        btn_dec.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                        btn_dec.setStyleSheet(nudge_btn_ss)
                        btn_dec.setToolTip(tip("trim.seg_nudge"))
                        bl.addWidget(btn_dec)

                        spin_b = QDoubleSpinBox()
                        spin_b.setDecimals(2)
                        spin_b.setSingleStep(0.10)
                        spin_b.setSuffix(" s")
                        spin_b.setMinimumWidth(68)
                        spin_b.setFixedHeight(22)
                        spin_b.setStyleSheet(spin_ss)
                        spin_b.setRange(0.0, max(0.0, float(plan.duration_sec)))
                        spin_b.setValue(float(init_val))
                        spin_b.setToolTip(tip(tip_key))
                        bl.addWidget(spin_b, 1)

                        btn_inc = QPushButton("+0.1")
                        btn_inc.setFixedSize(34, 22)
                        btn_inc.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                        btn_inc.setStyleSheet(nudge_btn_ss)
                        btn_inc.setToolTip(tip("trim.seg_nudge"))
                        bl.addWidget(btn_inc)

                        btn_prev = QPushButton(tr(prev_lbl_key))
                        btn_prev.setFixedSize(46, 22)
                        btn_prev.setCursor(Qt.CursorShape.PointingHandCursor)
                        btn_prev.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                        btn_prev.setStyleSheet(preview_btn_ss)
                        btn_prev.setToolTip(tip(prev_tip_key))
                        bl.addWidget(btn_prev)

                        btn_dec.clicked.connect(
                            lambda _c=False, _sid=sid, _e=edge_key: self._emit_segment_nudge(_sid, _e, -0.10)
                        )
                        btn_inc.clicked.connect(
                            lambda _c=False, _sid=sid, _e=edge_key: self._emit_segment_nudge(_sid, _e, +0.10)
                        )
                        btn_prev.clicked.connect(
                            lambda _c=False, _sid=sid, _pk=prev_kind: self.segment_preview_edge_requested.emit(_sid, _pk)
                        )
                        spin_b.valueChanged.connect(
                            lambda val, _sid=sid, _e=edge_key: self.segment_bounds_changed.emit(
                                _sid, _e, float(val), False
                            )
                        )
                        spin_b.editingFinished.connect(
                            lambda _sid=sid, _e=edge_key, _sp=spin_b: self.segment_bounds_changed.emit(
                                _sid, _e, float(_sp.value()), True
                            )
                        )

                        rl.addLayout(bl)
                        prefix = "s" if edge_key == "start" else "e"
                        bounds_row[f"lbl_{prefix}"] = lbl_b
                        bounds_row[f"btn_{prefix}_dec"] = btn_dec
                        bounds_row[f"spin_{prefix}"] = spin_b
                        bounds_row[f"btn_{prefix}_inc"] = btn_inc
                        bounds_row[f"btn_{prefix}_prev"] = btn_prev

                edit_lbl = QLineEdit()
                edit_lbl.setPlaceholderText(tr("trim.label_placeholder"))
                edit_lbl.setText(seg.label)
                edit_lbl.setToolTip(tip("trim.label_input"))
                edit_lbl.textEdited.connect(
                    lambda txt, idx=i: self.segment_label_changed.emit(idx, txt)
                )
                rl.addWidget(edit_lbl)

                self.trim_segments_layout.addWidget(row_w)
                self._trim_rows.append(
                    {
                        "widget": row_w,
                        "seg_id": sid,
                        "chk": chk,
                        "btn_jump": btn_jump,
                        "btn_del": btn_del,
                        "edit": edit_lbl,
                        **bounds_row,
                    }
                )

        # In-place active highlight, time header, bounds & label sync (never steals focus)
        active_idx = plan.find_segment_index_at(self._trim_active_pts, strict=True)
        for i, (seg, row) in enumerate(zip(plan.segments, self._trim_rows)):
            row_w = row["widget"]
            chk = row["chk"]
            btn_jump = row["btn_jump"]
            btn_del = row.get("btn_del")
            edit_lbl = row["edit"]
            assert isinstance(row_w, QWidget)
            assert isinstance(chk, QCheckBox)
            assert isinstance(btn_jump, QPushButton)
            assert isinstance(edit_lbl, QLineEdit)

            btn_jump.setText(
                f"#{i + 1}  {self._fmt_seg_time(seg.start_sec)}–{self._fmt_seg_time(seg.end_sec)} "
                f"({seg.duration_sec:.1f}s)"
            )
            if isinstance(btn_del, QPushButton):
                can_del = plan.can_delete_segment(seg.seg_id)
                btn_del.setEnabled(can_del)
                btn_del.setToolTip(
                    tip("trim.segment_delete") if can_del else tip("trim.segment_delete_disabled")
                )
            if i == active_idx:
                border = "#3B82F6" if seg.enabled else "#71717A"
                bg = "#17253B" if seg.enabled else "#26262E"
            else:
                border = "#2E2E36"
                bg = "#18181B" if seg.enabled else "#141417"
            row_w.setStyleSheet(
                f"QWidget {{ background-color: {bg}; border: 1px solid {border}; border-radius: 5px; }}"
                "QCheckBox, QPushButton { border: none; background: transparent; }"
            )
            text_color = "#F4F4F5" if seg.enabled else "#71717A"
            btn_jump.setStyleSheet(
                f"text-align: left; border: none; background: transparent; padding: 2px 4px; "
                f"font-family: Consolas, monospace; font-size: 11px; color: {text_color};"
            )
            if seg.enabled:
                for edge_key, prefix in (("start", "s"), ("end", "e")):
                    spin_b = row.get(f"spin_{prefix}")
                    if isinstance(spin_b, QDoubleSpinBox):
                        lo, hi = plan.segment_bound_limits(seg.seg_id, edge_key)
                        val = seg.start_sec if edge_key == "start" else seg.end_sec
                        spin_b.blockSignals(True)
                        spin_b.setRange(float(lo), float(hi))
                        if not spin_b.hasFocus():
                            spin_b.setValue(float(val))
                        spin_b.blockSignals(False)
            if not edit_lbl.hasFocus() and edit_lbl.text() != seg.label:
                edit_lbl.blockSignals(True)
                edit_lbl.setText(seg.label)
                edit_lbl.blockSignals(False)
            if chk.isChecked() != seg.enabled:
                chk.blockSignals(True)
                chk.setChecked(seg.enabled)
                chk.blockSignals(False)

    def _emit_segment_nudge(self, seg_id: str, edge: str, delta_sec: float) -> None:
        if self._trim_plan is None:
            return
        idx = self._trim_plan.segment_index_by_id(seg_id)
        if idx < 0:
            return
        seg = self._trim_plan.segments[idx]
        base = seg.start_sec if edge == "start" else seg.end_sec
        self.segment_bounds_changed.emit(seg_id, edge, round(float(base) + float(delta_sec), 3), True)

    def _emit_segment_jump_by_id(self, seg_id: str) -> None:
        if self._trim_plan is None:
            return
        idx = self._trim_plan.segment_index_by_id(seg_id)
        if idx >= 0:
            self.segment_jump_requested.emit(float(self._trim_plan.segments[idx].start_sec))

    def get_smart_cut_params(self) -> CutAdvisorParams:
        """Return current anti-fragmentation thresholds from Smart Cut Advisor sliders."""
        return CutAdvisorParams(
            min_missing_gap_sec=float(self.sl_sc_min_gap.value()),
            min_clip_duration_sec=float(self.sl_sc_min_clip.value()),
            padding_sec=float(self.sl_sc_padding.value()),
        )

    def set_smart_cut_suggestion(
        self, suggestion: SmartCutSuggestion | None, has_track: bool
    ) -> None:
        """Display Smart Cut Advisor suggestion card without modifying SegmentPlan."""
        self._smart_cut_suggestion = suggestion
        self._smart_cut_has_track = bool(has_track)
        self.gb_smart_cut.setVisible(self._smart_cut_has_track)
        if not self._smart_cut_has_track or suggestion is None:
            self.lbl_smart_cut_summary.setText(tr("trim.smart_cut_none"))
            self.btn_apply_smart_cut.setEnabled(False)
            return
        if suggestion.has_suggestion:
            self.lbl_smart_cut_summary.setText(
                tr(
                    "trim.smart_cut_summary",
                    gaps=len(suggestion.missing_ranges),
                    missing=self._fmt_seg_time(suggestion.total_missing_sec),
                    keep=len(suggestion.keep_ranges),
                )
            )
            self.lbl_smart_cut_summary.setStyleSheet(
                "font-size: 11px; font-weight: 600; color: #93C5FD;"
            )
            self.btn_apply_smart_cut.setEnabled(True)
        else:
            self.lbl_smart_cut_summary.setText(tr("trim.smart_cut_none"))
            self.lbl_smart_cut_summary.setStyleSheet(
                "font-size: 11px; font-weight: 500; color: #A1A1AA;"
            )
            self.btn_apply_smart_cut.setEnabled(False)

    def refresh_trim_active_playhead(self, active_pts: float) -> None:
        """Lightweight playhead highlight update without touching segment rows."""
        if self._trim_plan is None or not self._trim_rows:
            return
        self._trim_active_pts = float(active_pts)
        active_idx = self._trim_plan.find_segment_index_at(self._trim_active_pts, strict=True)
        for i, (seg, row) in enumerate(zip(self._trim_plan.segments, self._trim_rows)):
            row_w = row["widget"]
            assert isinstance(row_w, QWidget)
            if i == active_idx:
                border = "#3B82F6" if seg.enabled else "#71717A"
                bg = "#17253B" if seg.enabled else "#26262E"
            else:
                border = "#2E2E36"
                bg = "#18181B" if seg.enabled else "#141417"
            row_w.setStyleSheet(
                f"QWidget {{ background-color: {bg}; border: 1px solid {border}; border-radius: 5px; }}"
                "QCheckBox, QPushButton { border: none; background: transparent; }"
            )

    @staticmethod
    def _wrap_scroll(widget: QWidget) -> QScrollArea:
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setWidget(widget)
        return sa

    def _build_framing_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        # Collapsible Custom Aspect Ratio / Resolution Card (shown in Custom mode)
        self.gb_custom_res = QGroupBox()
        c_lay = QVBoxLayout(self.gb_custom_res)
        c_lay.setSpacing(6)

        wh_row = QHBoxLayout()
        wh_row.setSpacing(4)
        self.lbl_custom_w = QLabel()
        self.spin_custom_w = QSpinBox()
        self.spin_custom_w.setRange(320, 4320)
        self.spin_custom_w.setSingleStep(2)
        self.spin_custom_w.setValue(1080)
        self.spin_custom_w.valueChanged.connect(self._on_custom_dim_changed)

        self.lbl_custom_x = QLabel("×")
        self.lbl_custom_h = QLabel()
        self.spin_custom_h = QSpinBox()
        self.spin_custom_h.setRange(320, 4320)
        self.spin_custom_h.setSingleStep(2)
        self.spin_custom_h.setValue(1920)
        self.spin_custom_h.valueChanged.connect(self._on_custom_dim_changed)

        wh_row.addWidget(self.lbl_custom_w)
        wh_row.addWidget(self.spin_custom_w, 1)
        wh_row.addWidget(self.lbl_custom_x)
        wh_row.addWidget(self.lbl_custom_h)
        wh_row.addWidget(self.spin_custom_h, 1)
        c_lay.addLayout(wh_row)

        self.lbl_custom_ratio = QLabel()
        self.lbl_custom_ratio.setStyleSheet("color: #60A5FA; font-size: 11px; font-weight: 600;")
        c_lay.addWidget(self.lbl_custom_ratio)

        ratio_row = QHBoxLayout()
        ratio_row.setSpacing(4)
        self.lbl_ratio_calc = QLabel()
        self.spin_ratio_w = QDoubleSpinBox()
        self.spin_ratio_w.setRange(1.0, 50.0)
        self.spin_ratio_w.setSingleStep(0.5)
        self.spin_ratio_w.setDecimals(1)
        self.spin_ratio_w.setValue(4.0)
        self.spin_ratio_w.setFixedWidth(58)
        self.spin_ratio_h = QDoubleSpinBox()
        self.spin_ratio_h.setRange(1.0, 50.0)
        self.spin_ratio_h.setSingleStep(0.5)
        self.spin_ratio_h.setDecimals(1)
        self.spin_ratio_h.setValue(3.0)
        self.spin_ratio_h.setFixedWidth(58)
        self.btn_apply_ratio = QPushButton()
        self.btn_apply_ratio.clicked.connect(
            lambda: self.custom_ratio_apply_requested.emit(
                float(self.spin_ratio_w.value()), float(self.spin_ratio_h.value())
            )
        )
        ratio_row.addWidget(self.lbl_ratio_calc)
        ratio_row.addWidget(self.spin_ratio_w)
        ratio_row.addWidget(QLabel(":"))
        ratio_row.addWidget(self.spin_ratio_h)
        ratio_row.addWidget(self.btn_apply_ratio, 1)
        c_lay.addLayout(ratio_row)

        act_row = QHBoxLayout()
        act_row.setSpacing(6)
        self.btn_swap_wh = QPushButton()
        self.btn_swap_wh.clicked.connect(self._on_swap_wh)
        self.btn_match_source = QPushButton()
        self.btn_match_source.clicked.connect(self.custom_match_source_requested)
        act_row.addWidget(self.btn_swap_wh, 1)
        act_row.addWidget(self.btn_match_source, 1)
        c_lay.addLayout(act_row)

        self.gb_custom_res.hide()
        lay.addWidget(self.gb_custom_res)

        self.gb_cam = QGroupBox()
        cl = QVBoxLayout(self.gb_cam)
        self.sl_zoom = PrecisionSliderRow("", 1.00, 3.00, 1.00, step=0.01, decimals=2, suffix="x")
        self.sl_rotate = PrecisionSliderRow("", -15.0, 15.0, 0.0, step=0.1, decimals=1, suffix="°")
        # Intuitive UI sign: + raises subject head (less headroom), - lowers subject (more headroom)
        self.sl_headroom_y = PrecisionSliderRow("", -40.0, 40.0, 0.0, step=0.5, decimals=1, suffix="%")
        self.sl_headroom_x = PrecisionSliderRow("", -0.40, 0.40, 0.00, step=0.01, decimals=2)
        for s in (self.sl_zoom, self.sl_rotate, self.sl_headroom_y):
            s.value_changed.connect(lambda _v: self.framing_changed.emit())
            cl.addWidget(s)
        self.lbl_vertical_dir_hint = QLabel()
        self.lbl_vertical_dir_hint.setObjectName("MutedLabel")
        self.lbl_vertical_dir_hint.setStyleSheet("font-size: 11px;")
        cl.addWidget(self.lbl_vertical_dir_hint)
        self.lbl_vertical_clamp_hint = QLabel()
        self.lbl_vertical_clamp_hint.setWordWrap(True)
        self.lbl_vertical_clamp_hint.setStyleSheet("color: #F59E0B; font-size: 11px;")
        self.lbl_vertical_clamp_hint.hide()
        cl.addWidget(self.lbl_vertical_clamp_hint)
        self.sl_headroom_x.value_changed.connect(lambda _v: self.framing_changed.emit())
        cl.addWidget(self.sl_headroom_x)
        lay.addWidget(self.gb_cam)

        self.gb_sm = QGroupBox()
        sl = QVBoxLayout(self.gb_sm)
        self.sl_smooth_cutoff = PrecisionSliderRow(
            "", 0.10, 3.00, 0.30, step=0.05, decimals=2, suffix=" Hz"
        )
        self.sl_deadzone = PrecisionSliderRow(
            "", 0.0, 8.0, 2.5, step=0.1, decimals=1, suffix="%"
        )
        self.sl_smooth_cutoff.value_changed.connect(lambda _v: self.smoothing_changed.emit())
        self.sl_deadzone.value_changed.connect(lambda _v: self.smoothing_changed.emit())
        sl.addWidget(self.sl_smooth_cutoff)
        sl.addWidget(self.sl_deadzone)
        lay.addWidget(self.gb_sm)

        self.gb_lock = QGroupBox()
        ll = QVBoxLayout(self.gb_lock)
        self._source_is_vertical = False
        self.chk_vertical_stabilize = QCheckBox()
        self.chk_vertical_stabilize.setChecked(False)
        self.chk_vertical_stabilize.toggled.connect(self._on_vertical_stabilize_toggled)
        ll.addWidget(self.chk_vertical_stabilize)

        self.lbl_vstab_hint = QLabel()
        self.lbl_vstab_hint.setWordWrap(True)
        self.lbl_vstab_hint.setStyleSheet("color: #60A5FA; font-size: 11px;")
        self.lbl_vstab_hint.hide()
        ll.addWidget(self.lbl_vstab_hint)

        self.chk_stationary_lock = QCheckBox()
        self.chk_stationary_lock.setChecked(True)
        self.chk_stationary_lock.toggled.connect(self._on_stabilization_toggled)
        ll.addWidget(self.chk_stationary_lock)

        self.sl_lock_deadzone = PrecisionSliderRow(
            "", 4.0, 20.0, 8.0, step=0.5, decimals=1, suffix="%"
        )
        self.sl_lock_deadzone.value_changed.connect(self._on_lock_deadzone_changed)
        ll.addWidget(self.sl_lock_deadzone)

        self.lbl_lock_deadzone_tag = QLabel()
        self.lbl_lock_deadzone_tag.setObjectName("MutedLabel")
        self.lbl_lock_deadzone_tag.setWordWrap(True)
        ll.addWidget(self.lbl_lock_deadzone_tag)

        anchor_row = QHBoxLayout()
        anchor_row.setContentsMargins(0, 2, 0, 2)
        self.lbl_anchor_mode = QLabel()
        self.combo_anchor_mode = QComboBox()
        self.combo_anchor_mode.addItem("", ANCHOR_SMART_CORE)
        self.combo_anchor_mode.addItem("", ANCHOR_BBOX_CENTER)
        self.combo_anchor_mode.currentIndexChanged.connect(lambda _i: self.smoothing_changed.emit())
        anchor_row.addWidget(self.lbl_anchor_mode)
        self.combo_anchor_mode.currentIndexChanged.connect(
            lambda _i: self.edit_committed.emit("anchor_mode")
        )
        anchor_row.addWidget(self.combo_anchor_mode, 1)
        ll.addLayout(anchor_row)

        self.chk_vertical_lock = QCheckBox()
        self.chk_vertical_lock.setChecked(True)
        self.chk_vertical_lock.toggled.connect(self._on_stabilization_toggled)
        ll.addWidget(self.chk_vertical_lock)

        self.lbl_vlock_hint = QLabel()
        self.lbl_vlock_hint.setObjectName("MutedLabel")
        self.lbl_vlock_hint.setWordWrap(True)
        ll.addWidget(self.lbl_vlock_hint)

        self._update_lock_deadzone_tag(8.0)
        lay.addWidget(self.gb_lock)

        # v3.2 Dynamic Auto Zoom controls (OFF by default for 100% v1/v2 parity)
        self.gb_auto_zoom = QGroupBox()
        azl = QVBoxLayout(self.gb_auto_zoom)
        self.chk_auto_zoom = QCheckBox()
        self.chk_auto_zoom.setChecked(False)
        self.chk_auto_zoom.toggled.connect(self._on_stabilization_toggled)
        azl.addWidget(self.chk_auto_zoom)

        self.sl_auto_zoom_target = PrecisionSliderRow(
            "", 50.0, 85.0, 65.0, step=1.0, decimals=0, suffix="%"
        )
        self.sl_auto_zoom_max = PrecisionSliderRow(
            "", 1.20, 3.00, 2.20, step=0.05, decimals=2, suffix="x"
        )
        self.sl_auto_zoom_deadzone = PrecisionSliderRow(
            "", 4.0, 15.0, 8.0, step=0.5, decimals=1, suffix="%"
        )
        self.sl_auto_zoom_damping = PrecisionSliderRow(
            "", 0.50, 2.00, 1.00, step=0.10, decimals=2, suffix="x"
        )
        for s in (
            self.sl_auto_zoom_target,
            self.sl_auto_zoom_max,
            self.sl_auto_zoom_deadzone,
            self.sl_auto_zoom_damping,
        ):
            s.value_changed.connect(lambda _v: self.smoothing_changed.emit())
            azl.addWidget(s)
        lay.addWidget(self.gb_auto_zoom)

        self._sync_stabilization_enabled()

        self.btn_reset_framing = QPushButton()
        self.btn_reset_framing.clicked.connect(self.reset_framing)
        lay.addWidget(self.btn_reset_framing)
        lay.addStretch(1)
        return w

    def _build_color_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        # Standalone Color Profile bar (only ColorGradeParams)
        prof_row = QHBoxLayout()
        prof_row.setContentsMargins(0, 0, 0, 0)
        prof_row.setSpacing(4)
        self.combo_color_profile = QComboBox()
        self.combo_color_profile.setMinimumWidth(120)
        self.combo_color_profile.currentIndexChanged.connect(self._on_color_profile_selected)
        prof_row.addWidget(self.combo_color_profile, 1)

        self.btn_save_color_profile = QPushButton()
        self.btn_save_color_profile.clicked.connect(self._on_save_color_profile)
        prof_row.addWidget(self.btn_save_color_profile)

        self.btn_delete_color_profile = QPushButton()
        self.btn_delete_color_profile.setEnabled(False)
        self.btn_delete_color_profile.clicked.connect(self._on_delete_color_profile)
        prof_row.addWidget(self.btn_delete_color_profile)
        lay.addLayout(prof_row)

        # Pinned top area: In-place toggleable Histogram / Rec.709 Vectorscope + compact toolbar
        self.color_scope = ColorScopeWidget()
        self.histogram = self.color_scope.histogram
        self.color_scope.mode_changed.connect(self.scope_mode_changed)
        self.color_scope.skin_roi_toggled.connect(self.skin_roi_toggled)
        self.color_scope.skin_roi_cleared.connect(self.skin_roi_cleared)
        lay.addWidget(self.color_scope)

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(4)

        self.btn_wb_eyedropper = QPushButton()
        self.btn_wb_eyedropper.setCheckable(True)
        self.btn_wb_eyedropper.toggled.connect(self.eyedropper_toggled)
        bar.addWidget(self.btn_wb_eyedropper, 1)

        self.combo_wb_patch = QComboBox()
        self.combo_wb_patch.setFixedWidth(56)
        self.combo_wb_patch.addItem("3×3", 3)
        self.combo_wb_patch.addItem("5×5", 5)
        self.combo_wb_patch.currentIndexChanged.connect(self._on_inspector_wb_patch_changed)
        bar.addWidget(self.combo_wb_patch)

        self.btn_color_compare = QPushButton()
        self.btn_color_compare.setCheckable(True)
        self.btn_color_compare.toggled.connect(self.compare_toggled)
        bar.addWidget(self.btn_color_compare, 1)

        self.btn_reset_color = QPushButton()
        self.btn_reset_color.clicked.connect(self.reset_color)
        bar.addWidget(self.btn_reset_color)
        lay.addLayout(bar)

        seg_row = QHBoxLayout()
        seg_row.setContentsMargins(0, 2, 0, 2)
        seg_row.setSpacing(4)
        self._color_sub_group = QButtonGroup(self)
        self._color_sub_group.setExclusive(True)
        seg_style = (
            "QPushButton { padding: 5px 6px; border: 1px solid #34343C; border-radius: 5px; "
            "background: #1C1C22; color: #A1A1AA; font-weight: 600; font-size: 12px; } "
            "QPushButton:checked { background: #2563EB; border-color: #3B82F6; color: #FFFFFF; }"
        )
        self.btn_color_sub_basic = QPushButton()
        self.btn_color_sub_slice = QPushButton()
        self.btn_color_sub_lut = QPushButton()
        for idx, btn in enumerate(
            (self.btn_color_sub_basic, self.btn_color_sub_slice, self.btn_color_sub_lut)
        ):
            btn.setCheckable(True)
            btn.setStyleSheet(seg_style)
            self._color_sub_group.addButton(btn, idx)
            seg_row.addWidget(btn, 1)
        self.btn_color_sub_basic.setChecked(True)
        self._color_sub_group.idClicked.connect(lambda i: self.color_sub_stack.setCurrentIndex(i))
        lay.addLayout(seg_row)

        self.color_sub_stack = QStackedWidget()
        lay.addWidget(self.color_sub_stack)

        # --- Sub-tab 0: Basic (WB + 6-Axis Tone + Vibrance & Saturation) ---
        page_basic = QWidget()
        bl = QVBoxLayout(page_basic)
        bl.setContentsMargins(0, 2, 0, 0)
        bl.setSpacing(8)

        self.gb_wb = QGroupBox()
        wbl = QVBoxLayout(self.gb_wb)
        self.sl_temp = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=0.5, decimals=1)
        self.sl_tint = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=0.5, decimals=1)
        for s in (self.sl_temp, self.sl_tint):
            s.value_changed.connect(lambda _v: self.color_changed.emit())
            wbl.addWidget(s)
        bl.addWidget(self.gb_wb)

        self.gb_tone = QGroupBox()
        tl = QVBoxLayout(self.gb_tone)
        self.sl_exposure = PrecisionSliderRow("", -3.0, 3.0, 0.0, step=0.05, decimals=2, suffix=" EV")
        self.sl_contrast = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        self.sl_highlights = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        self.sl_shadows = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        self.sl_whites = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        self.sl_blacks = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        self.sl_vibrance = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        self.sl_saturation = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        for s in (
            self.sl_exposure,
            self.sl_contrast,
            self.sl_highlights,
            self.sl_shadows,
            self.sl_whites,
            self.sl_blacks,
            self.sl_vibrance,
            self.sl_saturation,
        ):
            s.value_changed.connect(lambda _v: self.color_changed.emit())
            tl.addWidget(s)
        bl.addWidget(self.gb_tone)
        bl.addStretch(1)
        self.color_sub_stack.addWidget(page_basic)

        # --- Sub-tab 1: Color Slice (7 vectors: 6 primaries + Skin Tone) ---
        page_slice = QWidget()
        sl_lay = QVBoxLayout(page_slice)
        sl_lay.setContentsMargins(0, 2, 0, 0)
        sl_lay.setSpacing(8)

        self.gb_slices = QGroupBox()
        scl = QVBoxLayout(self.gb_slices)
        scl.setSpacing(6)

        slice_grid = QGridLayout()
        slice_grid.setSpacing(4)
        self._slice_btn_group = QButtonGroup(self)
        self._slice_btn_group.setExclusive(True)
        for i, key in enumerate(COLOR_SLICE_ORDER):
            btn = QPushButton()
            btn.setCheckable(True)
            btn.clicked.connect(lambda _chk=False, k=key: self._select_color_slice(k))
            self._slice_btn_group.addButton(btn)
            self._slice_buttons[key] = btn
            row, col = (0, i) if i < 4 else (1, i - 4)
            col_span = 2 if key == "skin" else 1
            slice_grid.addWidget(btn, row, col, 1, col_span)
        self._slice_buttons[self._active_slice_key].setChecked(True)
        scl.addLayout(slice_grid)

        self.lbl_active_slice = QLabel()
        self.lbl_active_slice.setStyleSheet("font-weight: 600; padding-top: 2px;")
        scl.addWidget(self.lbl_active_slice)

        self.sl_slice_hue = PrecisionSliderRow("", -30.0, 30.0, 0.0, step=0.5, decimals=1, suffix="°")
        self.sl_slice_sat = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        self.sl_slice_lum = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        for s in (self.sl_slice_hue, self.sl_slice_sat, self.sl_slice_lum):
            s.value_changed.connect(self._on_slice_slider_changed)
            scl.addWidget(s)

        slice_btn_row = QHBoxLayout()
        slice_btn_row.setSpacing(6)
        self.btn_reset_slice = QPushButton()
        self.btn_reset_slice.clicked.connect(self._reset_active_slice)
        self.btn_reset_all_slices = QPushButton()
        self.btn_reset_all_slices.clicked.connect(self._reset_all_slices)
        slice_btn_row.addWidget(self.btn_reset_slice, 1)
        slice_btn_row.addWidget(self.btn_reset_all_slices, 1)
        scl.addLayout(slice_btn_row)

        sl_lay.addWidget(self.gb_slices)
        sl_lay.addStretch(1)
        self.color_sub_stack.addWidget(page_slice)

        # --- Sub-tab 2: 3D LUT (.cube + Intensity) ---
        page_lut = QWidget()
        ll = QVBoxLayout(page_lut)
        ll.setContentsMargins(0, 2, 0, 0)
        ll.setSpacing(8)

        self.gb_lut = QGroupBox()
        lul = QVBoxLayout(self.gb_lut)
        lul.setSpacing(6)

        lut_btns = QHBoxLayout()
        self.btn_load_lut = QPushButton()
        self.btn_load_lut.clicked.connect(self._on_load_lut)
        self.btn_clear_lut = QPushButton()
        self.btn_clear_lut.clicked.connect(self._on_clear_lut)
        lut_btns.addWidget(self.btn_load_lut, 1)
        lut_btns.addWidget(self.btn_clear_lut)
        lul.addLayout(lut_btns)

        self.lbl_lut_info = QLabel()
        self.lbl_lut_info.setObjectName("MutedLabel")
        self.lbl_lut_info.setWordWrap(True)
        lul.addWidget(self.lbl_lut_info)

        self.sl_lut_intensity = PrecisionSliderRow("", 0.0, 100.0, 100.0, step=1.0, decimals=0, suffix="%")
        self.sl_lut_intensity.value_changed.connect(lambda _v: self.color_changed.emit())
        lul.addWidget(self.sl_lut_intensity)

        self.lbl_lut_hint = QLabel()
        self.lbl_lut_hint.setObjectName("MutedLabel")
        self.lbl_lut_hint.setWordWrap(True)
        self.lbl_lut_hint.setStyleSheet("font-size: 11px;")
        lul.addWidget(self.lbl_lut_hint)

        ll.addWidget(self.gb_lut)
        ll.addStretch(1)
        self.color_sub_stack.addWidget(page_lut)

        self._refresh_slice_buttons()
        self._load_active_slice_sliders()
        self._refresh_lut_info()
        self.refresh_color_profiles()
        lay.addStretch(1)
        return w

    def _build_watermark_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        self.chk_wm_enabled = QCheckBox()
        self.chk_wm_enabled.toggled.connect(lambda _c: self.watermark_changed.emit())
        self.chk_wm_enabled.toggled.connect(lambda _c: self.edit_committed.emit("wm_enabled"))
        lay.addWidget(self.chk_wm_enabled)

        self.gb_logo = QGroupBox()
        ll = QVBoxLayout(self.gb_logo)
        btn_row = QHBoxLayout()
        self.btn_load_png = QPushButton()
        self.btn_load_png.clicked.connect(self._on_load_png)
        self.btn_clear_png = QPushButton()
        self.btn_clear_png.clicked.connect(self._on_clear_png)
        btn_row.addWidget(self.btn_load_png, 1)
        btn_row.addWidget(self.btn_clear_png)
        ll.addLayout(btn_row)
        self.lbl_png_path = QLabel()
        self.lbl_png_path.setObjectName("MutedLabel")
        self.lbl_png_path.setWordWrap(True)
        ll.addWidget(self.lbl_png_path)
        self.sl_wm_scale = PrecisionSliderRow("", 0.03, 0.50, 0.15, step=0.01, decimals=2)
        self.sl_wm_scale.value_changed.connect(lambda _v: self.watermark_changed.emit())
        ll.addWidget(self.sl_wm_scale)
        lay.addWidget(self.gb_logo)

        self.gb_txt = QGroupBox()
        txl = QVBoxLayout(self.gb_txt)
        self.edit_wm_text = QLineEdit()
        self.edit_wm_text.textChanged.connect(self._on_text_changed)
        txl.addWidget(self.edit_wm_text)

        font_row = QHBoxLayout()
        font_row.setSpacing(4)
        self.lbl_wm_font = QLabel()
        self.combo_wm_font = QComboBox()
        self.combo_wm_font.setMinimumWidth(140)
        self.combo_wm_font.currentIndexChanged.connect(self._on_wm_font_changed)
        self.btn_import_font = QPushButton()
        self.btn_import_font.clicked.connect(self._on_import_font)
        font_row.addWidget(self.lbl_wm_font)
        font_row.addWidget(self.combo_wm_font, 1)
        font_row.addWidget(self.btn_import_font)
        txl.addLayout(font_row)
        self._populate_wm_fonts()

        color_row = QHBoxLayout()
        self.btn_wm_color = QPushButton()
        self.btn_wm_color.clicked.connect(self._on_pick_text_color)
        self.chk_wm_shadow = QCheckBox()
        self.chk_wm_shadow.setChecked(True)
        self.chk_wm_shadow.toggled.connect(lambda _c: self.watermark_changed.emit())
        self.chk_wm_shadow.toggled.connect(lambda _c: self.edit_committed.emit("wm_shadow"))
        color_row.addWidget(self.btn_wm_color)
        color_row.addWidget(self.chk_wm_shadow)
        txl.addLayout(color_row)

        self.sl_wm_text_size = PrecisionSliderRow("", 0.015, 0.100, 0.035, step=0.005, decimals=3)
        self.sl_wm_text_size.value_changed.connect(lambda _v: self.watermark_changed.emit())
        txl.addWidget(self.sl_wm_text_size)
        lay.addWidget(self.gb_txt)

        self.gb_pos = QGroupBox()
        pl = QVBoxLayout(self.gb_pos)
        self.sl_wm_opacity = PrecisionSliderRow("", 0.0, 1.0, 0.85, step=0.05, decimals=2)
        self.sl_wm_opacity.value_changed.connect(lambda _v: self.watermark_changed.emit())
        pl.addWidget(self.sl_wm_opacity)

        align_row = QHBoxLayout()
        align_row.setSpacing(6)
        self.btn_wm_center_x = QPushButton()
        self.btn_wm_center_x.clicked.connect(self._align_wm_center_x)
        self.btn_wm_bottom_center = QPushButton()
        self.btn_wm_bottom_center.clicked.connect(self._align_wm_bottom_center)
        align_row.addWidget(self.btn_wm_center_x, 1)
        align_row.addWidget(self.btn_wm_bottom_center, 1)
        pl.addLayout(align_row)

        xy_row = QHBoxLayout()
        xy_row.setSpacing(6)
        self.lbl_wm_x = QLabel("X:")
        self.spin_wm_x = QDoubleSpinBox()
        self.spin_wm_x.setRange(0.0, 100.0)
        self.spin_wm_x.setSingleStep(0.5)
        self.spin_wm_x.setDecimals(1)
        self.spin_wm_x.setSuffix("%")
        self.spin_wm_x.setValue(self._wm_custom_x * 100.0)
        self.spin_wm_x.valueChanged.connect(self._on_wm_xy_spin_changed)

        self.lbl_wm_y = QLabel("Y:")
        self.spin_wm_y = QDoubleSpinBox()
        self.spin_wm_y.setRange(0.0, 100.0)
        self.spin_wm_y.setSingleStep(0.5)
        self.spin_wm_y.setDecimals(1)
        self.spin_wm_y.setSuffix("%")
        self.spin_wm_y.setValue(self._wm_custom_y * 100.0)
        self.spin_wm_y.valueChanged.connect(self._on_wm_xy_spin_changed)

        xy_row.addWidget(self.lbl_wm_x)
        xy_row.addWidget(self.spin_wm_x, 1)
        xy_row.addWidget(self.lbl_wm_y)
        xy_row.addWidget(self.spin_wm_y, 1)
        pl.addLayout(xy_row)

        self.lbl_wm_pos = QLabel()
        self.lbl_wm_pos.setObjectName("MutedLabel")
        self.lbl_wm_pos.setWordWrap(True)
        pl.addWidget(self.lbl_wm_pos)
        lay.addWidget(self.gb_pos)

        lay.addStretch(1)
        return w

    def _codec_display_label(self, codec: ExportCodec) -> str:
        caps = self._encoder_caps
        if codec == ExportCodec.H264_8BIT:
            tag = (
                "NVENC"
                if (caps and caps.get("h264_nvenc"))
                else ("CPU libx264" if caps is not None else "NVENC / CPU")
            )
            return f"H.264 (MP4, 8-bit) [{tag}]"
        if codec == ExportCodec.HEVC_8BIT:
            tag = (
                "NVENC"
                if (caps and caps.get("hevc_nvenc"))
                else ("CPU libx265" if caps is not None else "NVENC / CPU")
            )
            return f"H.265 / HEVC (MP4, 8-bit) [{tag}]"
        if codec == ExportCodec.HEVC_10BIT:
            tag = (
                "NVENC 10-bit"
                if (caps and caps.get("hevc_nvenc_10bit"))
                else ("CPU libx265 10-bit" if caps is not None else "NVENC / CPU")
            )
            return f"H.265 / HEVC 10-bit (MP4, main10) [{tag}]"
        if codec == ExportCodec.PRORES_422_PROXY:
            return "ProRes 422 Proxy (MOV)"
        if codec == ExportCodec.PRORES_422_LT:
            return "ProRes 422 LT (MOV)"
        if codec == ExportCodec.PRORES_422_STANDARD:
            return "ProRes 422 Standard (MOV)"
        if codec == ExportCodec.DNXHR_SQ:
            return "DNxHR SQ (MOV, 8-bit)"
        if codec == ExportCodec.DNXHR_HQ:
            return "DNxHR HQ (MOV, 8-bit)"
        if codec == ExportCodec.DNXHR_HQX:
            return "DNxHR HQX 10-bit (MOV)"
        # AV1: explicitly label CPU libsvtav1 unless runtime probe confirms GPU av1_nvenc
        if caps and caps.get("av1_nvenc"):
            return "AV1 (MP4) [NVENC GPU]"
        return "AV1 (MP4) [CPU libsvtav1]"

    def _build_export_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        # 0) Smart Auto Export Recommendation Card
        self.gb_smart_rec = QGroupBox()
        srl = QVBoxLayout(self.gb_smart_rec)
        srl.setSpacing(5)

        self.lbl_rec_source = QLabel()
        self.lbl_rec_source.setObjectName("MutedLabel")
        self.lbl_rec_source.setWordWrap(True)
        srl.addWidget(self.lbl_rec_source)

        self.lbl_rec_summary = QLabel()
        self.lbl_rec_summary.setWordWrap(True)
        self.lbl_rec_summary.setStyleSheet("font-size: 12px;")
        srl.addWidget(self.lbl_rec_summary)

        self.lbl_rec_status = QLabel()
        self.lbl_rec_status.setWordWrap(True)
        srl.addWidget(self.lbl_rec_status)

        self.chk_auto_apply_rec = QCheckBox()
        self.chk_auto_apply_rec.setChecked(True)
        srl.addWidget(self.chk_auto_apply_rec)

        self.btn_reapply_rec = QPushButton()
        self.btn_reapply_rec.setEnabled(False)
        self.btn_reapply_rec.clicked.connect(self.reapply_recommendation_requested)
        srl.addWidget(self.btn_reapply_rec)
        lay.addWidget(self.gb_smart_rec)

        # 1) One-Click Export Presets
        self.gb_quick = QGroupBox()
        ql = QVBoxLayout(self.gb_quick)
        ql.setSpacing(5)
        for key in ("social_2k", "youtube_4k60_master", "social_media", "editing_mezzanine"):
            btn = QPushButton()
            btn.clicked.connect(lambda _chk=False, k=key: self.apply_quick_export_preset(k))
            self._quick_preset_buttons[key] = btn
            ql.addWidget(btn)
        lay.addWidget(self.gb_quick)

        # 2) Codec & Container
        self.gb_codec = QGroupBox()
        cl = QVBoxLayout(self.gb_codec)
        self.combo_codec = QComboBox()
        for codec in ExportCodec:
            self.combo_codec.addItem(self._codec_display_label(codec), codec.value)
        # Default to HEVC 8-bit to match v1 default
        hevc_idx = self.combo_codec.findData(ExportCodec.HEVC_8BIT.value)
        if hevc_idx >= 0:
            self.combo_codec.setCurrentIndex(hevc_idx)
        self.combo_codec.currentIndexChanged.connect(self._on_export_control_changed)
        cl.addWidget(self.combo_codec)

        self.lbl_codec_hw_note = QLabel()
        self.lbl_codec_hw_note.setObjectName("MutedLabel")
        self.lbl_codec_hw_note.setWordWrap(True)
        cl.addWidget(self.lbl_codec_hw_note)
        lay.addWidget(self.gb_codec)

        # 3) Bitrate / Quality Control
        self.gb_rc = QGroupBox()
        rl = QVBoxLayout(self.gb_rc)

        self.lbl_mezzanine_note = QLabel()
        self.lbl_mezzanine_note.setObjectName("MutedLabel")
        self.lbl_mezzanine_note.setWordWrap(True)
        self.lbl_mezzanine_note.hide()
        rl.addWidget(self.lbl_mezzanine_note)

        self.combo_rate_control = QComboBox()
        self.combo_rate_control.addItem("", RateControlMode.AUTO_MATCH_SOURCE.value)
        self.combo_rate_control.addItem("", RateControlMode.CUSTOM_VBR.value)
        self.combo_rate_control.addItem("", RateControlMode.CONSTANT_QUALITY.value)
        # Default to Constant Quality (CQ 15) to match v1 default
        cq_mode_idx = self.combo_rate_control.findData(RateControlMode.CONSTANT_QUALITY.value)
        if cq_mode_idx >= 0:
            self.combo_rate_control.setCurrentIndex(cq_mode_idx)
        self.combo_rate_control.currentIndexChanged.connect(self._on_export_control_changed)
        rl.addWidget(self.combo_rate_control)

        # Mode A — Auto-Match Source
        self.w_mode_auto = QWidget()
        al = QVBoxLayout(self.w_mode_auto)
        al.setContentsMargins(0, 4, 0, 0)
        al.setSpacing(4)
        self.combo_auto_match = QComboBox()
        self.combo_auto_match.addItem("", AutoMatchStrategy.SMART_CROP_SCALED.value)
        self.combo_auto_match.addItem("", AutoMatchStrategy.MATCH_SOURCE.value)
        self.combo_auto_match.currentIndexChanged.connect(self._on_export_control_changed)
        al.addWidget(self.combo_auto_match)
        self.lbl_auto_match_detail = QLabel()
        self.lbl_auto_match_detail.setObjectName("MutedLabel")
        self.lbl_auto_match_detail.setWordWrap(True)
        al.addWidget(self.lbl_auto_match_detail)
        rl.addWidget(self.w_mode_auto)

        # Mode B — Custom Target Bitrate (VBR)
        self.w_mode_vbr = QWidget()
        vl = QVBoxLayout(self.w_mode_vbr)
        vl.setContentsMargins(0, 4, 0, 0)
        vl.setSpacing(4)
        self.sl_target_bitrate = PrecisionSliderRow(
            "", 10.0, 300.0, 50.0, step=1.0, decimals=0, suffix=" Mbps"
        )
        self.sl_target_bitrate.value_changed.connect(lambda _v: self._on_export_control_changed())
        vl.addWidget(self.sl_target_bitrate)
        self.lbl_vbr_detail = QLabel()
        self.lbl_vbr_detail.setObjectName("MutedLabel")
        self.lbl_vbr_detail.setWordWrap(True)
        vl.addWidget(self.lbl_vbr_detail)
        rl.addWidget(self.w_mode_vbr)

        # Mode C — Constant Quality (CQ / CRF)
        self.w_mode_cq = QWidget()
        cql = QVBoxLayout(self.w_mode_cq)
        cql.setContentsMargins(0, 4, 0, 0)
        cql.setSpacing(4)
        self.combo_cq_tier = QComboBox()
        self.combo_cq_tier.addItem("", CQTier.NEAR_LOSSLESS.value)
        self.combo_cq_tier.addItem("", CQTier.HIGH.value)
        self.combo_cq_tier.addItem("", CQTier.BALANCED.value)
        self.combo_cq_tier.addItem("", CQTier.CUSTOM.value)
        self.combo_cq_tier.currentIndexChanged.connect(self._on_cq_tier_changed)
        cql.addWidget(self.combo_cq_tier)

        cq_row = QHBoxLayout()
        cq_row.setContentsMargins(0, 0, 0, 0)
        self.lbl_cq_value = QLabel()
        cq_row.addWidget(self.lbl_cq_value)
        self.spin_cq_custom = QSpinBox()
        self.spin_cq_custom.setRange(1, 51)
        self.spin_cq_custom.setValue(15)
        self.spin_cq_custom.setEnabled(False)
        self.spin_cq_custom.valueChanged.connect(lambda _v: self._on_export_control_changed())
        cq_row.addWidget(self.spin_cq_custom)
        cql.addLayout(cq_row)

        self.lbl_cq_note = QLabel()
        self.lbl_cq_note.setObjectName("MutedLabel")
        self.lbl_cq_note.setWordWrap(True)
        cql.addWidget(self.lbl_cq_note)
        rl.addWidget(self.w_mode_cq)

        lay.addWidget(self.gb_rc)

        # 4) Color Metadata & Audio Passthrough
        self.gb_fid = QGroupBox()
        fl = QVBoxLayout(self.gb_fid)
        self.chk_preserve_color = QCheckBox()
        self.chk_preserve_color.setChecked(True)
        self.chk_preserve_color.toggled.connect(lambda _c: self._on_export_control_changed())
        fl.addWidget(self.chk_preserve_color)
        self.lbl_color_meta = QLabel()
        self.lbl_color_meta.setObjectName("MutedLabel")
        self.lbl_color_meta.setWordWrap(True)
        fl.addWidget(self.lbl_color_meta)

        self.chk_copy_audio = QCheckBox()
        self.chk_copy_audio.setChecked(True)
        self.chk_copy_audio.toggled.connect(lambda _c: self._on_export_control_changed())
        fl.addWidget(self.chk_copy_audio)
        self.lbl_audio_meta = QLabel()
        self.lbl_audio_meta.setObjectName("MutedLabel")
        self.lbl_audio_meta.setWordWrap(True)
        fl.addWidget(self.lbl_audio_meta)
        lay.addWidget(self.gb_fid)

        # 4.5) Multi-Segment Export Mode (shown when trimmed / multiple segments)
        self.gb_export_mode = QGroupBox()
        eml = QVBoxLayout(self.gb_export_mode)
        eml.setSpacing(5)
        self.combo_export_mode = QComboBox()
        self.combo_export_mode.addItem("", ExportMode.MERGE.value)
        self.combo_export_mode.addItem("", ExportMode.BATCH_SPLIT.value)
        self.combo_export_mode.currentIndexChanged.connect(self._on_export_mode_ui_changed)
        eml.addWidget(self.combo_export_mode)

        self.lbl_export_mode_summary = QLabel()
        self.lbl_export_mode_summary.setObjectName("MutedLabel")
        self.lbl_export_mode_summary.setWordWrap(True)
        eml.addWidget(self.lbl_export_mode_summary)

        self.lbl_export_filename_preview_title = QLabel()
        self.lbl_export_filename_preview_title.setObjectName("MutedLabel")
        eml.addWidget(self.lbl_export_filename_preview_title)

        self.lbl_export_filename_preview = QLabel()
        self.lbl_export_filename_preview.setObjectName("MutedLabel")
        self.lbl_export_filename_preview.setWordWrap(True)
        self.lbl_export_filename_preview.setStyleSheet("font-size: 11px;")
        eml.addWidget(self.lbl_export_filename_preview)
        self.gb_export_mode.hide()
        lay.addWidget(self.gb_export_mode)

        # 5) Realtime Bitrate & File Size Estimate
        self.gb_est = QGroupBox()
        el = QVBoxLayout(self.gb_est)
        self.lbl_est_encoder = QLabel()
        self.lbl_est_encoder.setWordWrap(True)
        self.lbl_est_bitrate = QLabel()
        self.lbl_est_filesize = QLabel()
        self.lbl_est_note = QLabel("")
        self.lbl_est_note.setObjectName("MutedLabel")
        self.lbl_est_note.setWordWrap(True)
        el.addWidget(self.lbl_est_encoder)
        el.addWidget(self.lbl_est_bitrate)
        el.addWidget(self.lbl_est_filesize)
        el.addWidget(self.lbl_est_note)
        lay.addWidget(self.gb_est)

        # 6) Recent Export Completion shortcut card (placed ONLY in Export tab, never Color tab)
        self.gb_last_export = QGroupBox()
        self.gb_last_export.setStyleSheet(
            "QGroupBox { border: 1px solid rgba(34, 197, 94, 0.55); background-color: #16221C; }"
            "QGroupBox::title { color: #4ADE80; }"
        )
        lel = QVBoxLayout(self.gb_last_export)
        lel.setSpacing(6)
        self.lbl_last_export_file = QLabel("")
        self.lbl_last_export_file.setWordWrap(True)
        self.lbl_last_export_file.setStyleSheet("color: #E2E8F0; font-size: 11px;")
        lel.addWidget(self.lbl_last_export_file)
        self.btn_export_open_folder = QPushButton()
        self.btn_export_open_folder.setObjectName("OutputFolderButton")
        self.btn_export_open_folder.clicked.connect(self.open_last_export_requested)
        lel.addWidget(self.btn_export_open_folder)
        self.gb_last_export.hide()
        lay.addWidget(self.gb_last_export)

        self._refresh_export_ui()
        lay.addStretch(1)
        return w

    def _on_text_changed(self, text: str) -> None:
        if text.strip() and not self.chk_wm_enabled.isChecked():
            self.chk_wm_enabled.blockSignals(True)
            self.chk_wm_enabled.setChecked(True)
            self.chk_wm_enabled.blockSignals(False)
        self.watermark_changed.emit()
        self.edit_debounced.emit("wm_text")

    def _on_load_png(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("wm.dialog_png_title"), "", tr("wm.dialog_png_filter")
        )
        if not path:
            return
        self._image_path = path
        self.lbl_png_path.setText(Path(path).name)
        self.chk_wm_enabled.blockSignals(True)
        self.chk_wm_enabled.setChecked(True)
        self.chk_wm_enabled.blockSignals(False)
        self.watermark_changed.emit()
        self.edit_committed.emit("wm_load_png")

    def _on_clear_png(self) -> None:
        self._image_path = None
        self.lbl_png_path.setText(tr("wm.no_png"))
        self.watermark_changed.emit()
        self.edit_committed.emit("wm_clear_png")

    def _on_pick_text_color(self) -> None:
        r, g, b = self._text_color
        col = QColorDialog.getColor(QColor(r, g, b), self, tr("wm.dialog_color_title"))
        if col.isValid():
            self._text_color = (col.red(), col.green(), col.blue())
            self.watermark_changed.emit()
            self.edit_committed.emit("wm_text_color")

    def _populate_wm_fonts(
        self, select_path: str | None = None, force_refresh: bool = False
    ) -> None:
        self.combo_wm_font.blockSignals(True)
        self.combo_wm_font.clear()
        self.combo_wm_font.addItem(tr("wm.font_default"), None)
        for label, fpath in list_system_fonts(force_refresh=force_refresh):
            self.combo_wm_font.addItem(label, fpath)
        target = select_path if select_path is not None else self._wm_font_path
        if target:
            idx = self.combo_wm_font.findData(target)
            if idx < 0:
                norm_t = str(target).lower()
                for i in range(1, self.combo_wm_font.count()):
                    data = self.combo_wm_font.itemData(i)
                    if data and str(data).lower() == norm_t:
                        idx = i
                        break
            if idx < 0:
                self.combo_wm_font.addItem(Path(target).name, target)
                idx = self.combo_wm_font.count() - 1
            self.combo_wm_font.setCurrentIndex(idx)
        else:
            self.combo_wm_font.setCurrentIndex(0)
        self.combo_wm_font.blockSignals(False)

    def _on_wm_font_changed(self) -> None:
        data = self.combo_wm_font.currentData()
        self._wm_font_path = str(data) if data else None
        self.watermark_changed.emit()
        self.edit_committed.emit("wm_font")

    def _on_import_font(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("wm.dialog_font_title"), "", tr("wm.dialog_font_filter")
        )
        if not path:
            return
        try:
            _name, dest_path = import_custom_font(path)
        except Exception as exc:
            QMessageBox.critical(
                self,
                tr("wm.font_error_title"),
                tr("wm.font_error_body", err=exc),
            )
            return
        self._wm_font_path = dest_path
        self._populate_wm_fonts(select_path=dest_path, force_refresh=True)
        self.watermark_changed.emit()
        self.edit_committed.emit("wm_import_font")

    def _sync_wm_xy_spinboxes(self) -> None:
        self.spin_wm_x.blockSignals(True)
        self.spin_wm_y.blockSignals(True)
        self.spin_wm_x.setValue(max(0.0, min(100.0, self._wm_custom_x * 100.0)))
        self.spin_wm_y.setValue(max(0.0, min(100.0, self._wm_custom_y * 100.0)))
        self.spin_wm_x.blockSignals(False)
        self.spin_wm_y.blockSignals(False)

    def _on_wm_xy_spin_changed(self) -> None:
        self._wm_position = "custom"
        self._wm_custom_x = max(0.0, min(1.0, float(self.spin_wm_x.value()) / 100.0))
        self._wm_custom_y = max(0.0, min(1.0, float(self.spin_wm_y.value()) / 100.0))
        self._update_wm_pos_label()
        self.watermark_changed.emit()
        self.edit_debounced.emit("wm_xy")

    def _align_wm_center_x(self) -> None:
        if self._wm_position in ("top-left", "top-right"):
            self._wm_custom_y = 0.10
        elif self._wm_position in ("bottom-left", "bottom-right"):
            self._wm_custom_y = 0.90
        self._wm_position = "custom"
        self._wm_custom_x = 0.5
        self._sync_wm_xy_spinboxes()
        self._update_wm_pos_label()
        self.watermark_changed.emit()
        self.edit_committed.emit("wm_align_center_x")

    def _align_wm_bottom_center(self) -> None:
        self._wm_position = "custom"
        self._wm_custom_x = 0.5
        self._wm_custom_y = 0.90
        self._sync_wm_xy_spinboxes()
        self._update_wm_pos_label()
        self.watermark_changed.emit()
        self.edit_committed.emit("wm_align_bottom_center")

    def _update_wm_pos_label(self) -> None:
        if self._wm_position == "custom":
            self.lbl_wm_pos.setText(
                tr("wm.pos_label_custom", x=self._wm_custom_x, y=self._wm_custom_y)
            )
        else:
            pos_tr_key = _WM_CORNER_TR_KEYS.get(self._wm_position)
            pos_disp = tr(pos_tr_key) if pos_tr_key else self._wm_position
            self.lbl_wm_pos.setText(tr("wm.pos_label_corner", pos=pos_disp))

    def set_custom_watermark_pos(self, nx: float, ny: float) -> None:
        self._wm_position = "custom"
        self._wm_custom_x = max(0.0, min(1.0, float(nx)))
        self._wm_custom_y = max(0.0, min(1.0, float(ny)))
        self._sync_wm_xy_spinboxes()
        self._update_wm_pos_label()
        self.watermark_changed.emit()

    def set_eyedropper_checked(self, active: bool) -> None:
        if self.btn_wb_eyedropper.isChecked() != active:
            self.btn_wb_eyedropper.blockSignals(True)
            self.btn_wb_eyedropper.setChecked(active)
            self.btn_wb_eyedropper.blockSignals(False)

    def _on_inspector_wb_patch_changed(self) -> None:
        sz = 5 if int(self.combo_wb_patch.currentData() or 3) >= 5 else 3
        self.wb_patch_size_changed.emit(sz)

    def set_wb_patch_size(self, patch_size: int) -> None:
        sz = 5 if int(patch_size) >= 5 else 3
        idx = self.combo_wb_patch.findData(sz)
        if idx >= 0 and self.combo_wb_patch.currentIndex() != idx:
            self.combo_wb_patch.blockSignals(True)
            self.combo_wb_patch.setCurrentIndex(idx)
            self.combo_wb_patch.blockSignals(False)

    def set_compare_checked(self, active: bool) -> None:
        active_b = bool(active)
        if self.btn_color_compare.isChecked() != active_b:
            self.btn_color_compare.blockSignals(True)
            self.btn_color_compare.setChecked(active_b)
            self.btn_color_compare.blockSignals(False)

    def set_scope_visible(self, visible: bool) -> None:
        self._scope_visible = bool(visible)
        self.color_scope.setVisible(self._scope_visible)

    def is_scope_visible(self) -> bool:
        return bool(self._scope_visible)

    def set_last_export_info(self, path: str | None, summary: str = "") -> None:
        """Show or hide the compact recent-export folder shortcut inside the Export tab."""
        self._last_export_path = str(path) if path else None
        self._last_export_summary = str(summary or "")
        if not self._last_export_path:
            self.gb_last_export.hide()
            return
        name = Path(self._last_export_path).name or self._last_export_path
        detail = f"{name}\n{self._last_export_summary}" if self._last_export_summary else name
        self.lbl_last_export_file.setText(detail)
        self.gb_last_export.show()

    def update_histogram(self, frame_bgr) -> None:
        if not self._scope_visible:
            return
        self.color_scope.update_from_bgr(frame_bgr)

    def update_scope(self, frame_bgr) -> None:
        if not self._scope_visible:
            return
        self.color_scope.update_from_bgr(frame_bgr)

    # ------------------------------------------------------------------
    # Standalone Color Profile (presets/color/*.json)
    # ------------------------------------------------------------------

    def refresh_color_profiles(self, select_path: str | Path | None = None) -> None:
        target = str(Path(select_path).resolve()) if select_path else None
        self.combo_color_profile.blockSignals(True)
        self.combo_color_profile.clear()
        self.combo_color_profile.addItem(tr("color.profile_placeholder"), None)
        sel_idx = 0
        for name, path in list_color_profiles(self._color_profiles_dir):
            p_str = str(path.resolve())
            self.combo_color_profile.addItem(name, p_str)
            if target is not None and p_str == target:
                sel_idx = self.combo_color_profile.count() - 1
        self.combo_color_profile.setCurrentIndex(sel_idx)
        self.combo_color_profile.blockSignals(False)
        self.btn_delete_color_profile.setEnabled(sel_idx > 0)

    def apply_color_profile_path(self, path: str | Path, commit_undo: bool = True) -> bool:
        try:
            profile = load_color_profile(path)
        except Exception as exc:
            QMessageBox.critical(
                self,
                tr("color.profile_error_title"),
                str(exc),
            )
            return False
        self.set_color_params(profile.color)
        if commit_undo:
            self.edit_committed.emit("apply_color_profile")
        self.color_profile_feedback.emit(tr("color.profile_applied_toast", name=profile.name))
        return True

    def _on_color_profile_selected(self) -> None:
        raw = self.combo_color_profile.currentData()
        has_sel = bool(raw)
        self.btn_delete_color_profile.setEnabled(has_sel)
        if has_sel:
            self.apply_color_profile_path(str(raw), commit_undo=True)

    def _on_save_color_profile(self) -> None:
        name, ok = QInputDialog.getText(
            self,
            tr("color.profile_save_title"),
            tr("color.profile_save_prompt"),
        )
        if not ok or not str(name).strip():
            return
        clean = str(name).strip()
        existing = {
            disp.lower(): path
            for disp, path in list_color_profiles(self._color_profiles_dir)
        }
        if clean.lower() in existing:
            reply = QMessageBox.question(
                self,
                tr("color.profile_overwrite_title"),
                tr("color.profile_overwrite_body", name=clean),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        try:
            out_path = save_color_profile(
                clean, self.get_color_params(), profiles_dir=self._color_profiles_dir
            )
        except Exception as exc:
            QMessageBox.critical(self, tr("color.profile_error_title"), str(exc))
            return
        self.refresh_color_profiles(select_path=out_path)
        self.color_profile_feedback.emit(tr("color.profile_saved_toast", name=clean))

    def _on_delete_color_profile(self) -> None:
        raw = self.combo_color_profile.currentData()
        if not raw:
            return
        disp = self.combo_color_profile.currentText()
        reply = QMessageBox.question(
            self,
            tr("color.profile_delete_title"),
            tr("color.profile_delete_body", name=disp),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        delete_color_profile(str(raw))
        self.refresh_color_profiles(select_path=None)
        self.color_profile_feedback.emit(tr("color.profile_deleted_toast", name=disp))

    def _refresh_slice_buttons(self) -> None:
        for key, btn in self._slice_buttons.items():
            adj = self._color_slices.get(key, ColorSliceAdjustment())
            modified = not adj.is_identity()
            swatch = _SLICE_SWATCH_HEX.get(key, "#A1A1AA")
            label = tr(f"color.slice_{key}")
            dot = "● " if modified else "○ "
            btn.setText(f"{dot}{label}")
            border = "#3B82F6" if key == self._active_slice_key else (swatch if modified else "#34343C")
            bg = "#272732" if key == self._active_slice_key else "#18181D"
            btn.setStyleSheet(
                f"QPushButton {{ padding: 4px 4px; border: 1.5px solid {border}; border-radius: 5px; "
                f"background: {bg}; color: {'#FFFFFF' if (key == self._active_slice_key or modified) else '#D4D4D8'}; "
                f"font-size: 11px; font-weight: {'700' if modified else '500'}; text-align: left; }}"
                f"QPushButton:checked {{ border-color: {swatch}; background: #262634; color: #FFFFFF; }}"
            )
            btn.setToolTip(tip("color.slice_skin" if key == "skin" else "color.slice_panel"))
        active_label = tr(f"color.slice_{self._active_slice_key}")
        active_swatch = _SLICE_SWATCH_HEX.get(self._active_slice_key, "#FFFFFF")
        self.lbl_active_slice.setText(
            f"<span style='color:{active_swatch};'>●</span> {tr('color.slice_editing', name=active_label)}"
        )

    def _load_active_slice_sliders(self) -> None:
        adj = self._color_slices.get(self._active_slice_key, ColorSliceAdjustment())
        self.sl_slice_hue.set_value(adj.hue, emit=False)
        self.sl_slice_sat.set_value(adj.saturation, emit=False)
        self.sl_slice_lum.set_value(adj.luminance, emit=False)

    def _select_color_slice(self, key: str) -> None:
        if key not in COLOR_SLICE_ORDER:
            return
        self._active_slice_key = key
        self._refresh_slice_buttons()
        self._load_active_slice_sliders()

    def _on_slice_slider_changed(self, _v: float) -> None:
        self._color_slices[self._active_slice_key] = ColorSliceAdjustment(
            hue=self.sl_slice_hue.value(),
            saturation=self.sl_slice_sat.value(),
            luminance=self.sl_slice_lum.value(),
        )
        self._refresh_slice_buttons()
        self.color_changed.emit()

    def _reset_active_slice(self) -> None:
        self._color_slices[self._active_slice_key] = ColorSliceAdjustment()
        self._load_active_slice_sliders()
        self._refresh_slice_buttons()
        self.color_changed.emit()
        self.edit_committed.emit("reset_slice")

    def _reset_all_slices(self) -> None:
        self._color_slices = default_color_slices()
        self._load_active_slice_sliders()
        self._refresh_slice_buttons()
        self.color_changed.emit()
        self.edit_committed.emit("reset_all_slices")

    def _refresh_lut_info(self) -> None:
        if self._lut_path:
            name = Path(self._lut_path).name
            if self._lut_size:
                self.lbl_lut_info.setText(
                    tr("color.lut_loaded", name=name, size=self._lut_size)
                )
            else:
                self.lbl_lut_info.setText(tr("color.lut_missing", name=name))
            self.btn_clear_lut.setEnabled(True)
            self.sl_lut_intensity.setEnabled(True)
        else:
            self.lbl_lut_info.setText(tr("color.lut_none"))
            self.btn_clear_lut.setEnabled(False)
            self.sl_lut_intensity.setEnabled(False)

    def _on_load_lut(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("color.dialog_lut_title"), "", tr("color.dialog_lut_filter")
        )
        if not path:
            return
        try:
            cube = load_cube_lut(path)
        except Exception as exc:
            QMessageBox.critical(
                self,
                tr("color.lut_error_title"),
                tr("color.lut_error_body", err=exc),
            )
            return
        self._lut_path = cube.path or str(Path(path).resolve())
        self._lut_size = int(cube.size)
        self._refresh_lut_info()
        self.color_changed.emit()
        self.edit_committed.emit("load_lut")

    def _on_clear_lut(self) -> None:
        self._lut_path = None
        self._lut_size = None
        self._refresh_lut_info()
        self.color_changed.emit()
        self.edit_committed.emit("clear_lut")

    def _update_lock_deadzone_tag(self, pct: float) -> None:
        if pct <= 8.0:
            zone = tr("framing.zone_tight")
        elif pct <= 13.5:
            zone = tr("framing.zone_normal")
        else:
            zone = tr("framing.zone_tripod")
        self.lbl_lock_deadzone_tag.setText(
            tr(
                "framing.deadzone_tag",
                zone=zone,
                pct=pct,
                tight=tr("framing.zone_tight"),
                normal=tr("framing.zone_normal"),
                tripod=tr("framing.zone_tripod"),
            )
        )

    def _sync_stabilization_enabled(self) -> None:
        vstab_on = self.chk_vertical_stabilize.isChecked()
        lock_on = self.chk_stationary_lock.isChecked()
        vlock_on = self.chk_vertical_lock.isChecked()
        az_on = self.chk_auto_zoom.isChecked()
        self.chk_stationary_lock.setEnabled(not vstab_on)
        self.chk_vertical_lock.setEnabled(not vstab_on)
        self.sl_lock_deadzone.setEnabled(vstab_on or lock_on)
        self.lbl_lock_deadzone_tag.setEnabled(vstab_on or lock_on)
        self.lbl_anchor_mode.setEnabled(vstab_on or lock_on or vlock_on)
        self.combo_anchor_mode.setEnabled(vstab_on or lock_on or vlock_on)
        self.lbl_vlock_hint.setEnabled((not vstab_on) and vlock_on)
        self.sl_auto_zoom_target.setEnabled(az_on)
        self.sl_auto_zoom_max.setEnabled(az_on)
        self.sl_auto_zoom_deadzone.setEnabled(az_on)
        self.sl_auto_zoom_damping.setEnabled(az_on)
        self.refresh_vertical_stabilize_hint()

    def set_source_is_vertical(self, is_vertical: bool) -> None:
        self._source_is_vertical = bool(is_vertical)
        self.refresh_vertical_stabilize_hint()

    def refresh_vertical_stabilize_hint(self) -> None:
        vstab_on = self.chk_vertical_stabilize.isChecked()
        zoom = float(self.sl_zoom.value())
        if vstab_on:
            if zoom < 1.05:
                self.lbl_vstab_hint.setStyleSheet("color: #F59E0B; font-size: 11px;")
                self.lbl_vstab_hint.setText(tr("framing.vstab_hint_low_zoom", zoom=zoom))
            else:
                self.lbl_vstab_hint.setStyleSheet("color: #60A5FA; font-size: 11px;")
                self.lbl_vstab_hint.setText(tr("framing.vstab_hint_active", zoom=zoom))
            self.lbl_vstab_hint.show()
        elif self._source_is_vertical:
            self.lbl_vstab_hint.setStyleSheet("color: #93C5FD; font-size: 11px;")
            self.lbl_vstab_hint.setText(tr("framing.vstab_hint_detected"))
            self.lbl_vstab_hint.show()
        else:
            self.lbl_vstab_hint.hide()

    def _on_vertical_stabilize_toggled(self, checked: bool) -> None:
        if checked and self.sl_zoom.value() < 1.15:
            self.sl_zoom.set_value(VERTICAL_STABILIZE_DEFAULT_ZOOM, emit=False)
            self.framing_changed.emit()
        self._sync_stabilization_enabled()
        self.smoothing_changed.emit()
        self.edit_committed.emit("vertical_stabilize_toggle")

    def _on_stabilization_toggled(self, _checked: bool) -> None:
        self._sync_stabilization_enabled()
        self.smoothing_changed.emit()
        self.edit_committed.emit("stabilization_toggle")

    def _on_lock_deadzone_changed(self, val: float) -> None:
        self._update_lock_deadzone_tag(val)
        self.smoothing_changed.emit()

    def get_stabilization_config(self) -> TrajectoryStabilizationConfig:
        anchor = str(self.combo_anchor_mode.currentData() or ANCHOR_SMART_CORE)
        return TrajectoryStabilizationConfig(
            stationary_lock=self.chk_stationary_lock.isChecked(),
            deadzone_width_ratio=self.sl_lock_deadzone.value() / 100.0,
            anchor_mode=anchor,
            vertical_lock=self.chk_vertical_lock.isChecked(),
            auto_zoom=self.chk_auto_zoom.isChecked(),
            auto_zoom_target_height=self.sl_auto_zoom_target.value() / 100.0,
            auto_zoom_max_zoom=self.sl_auto_zoom_max.value(),
            auto_zoom_deadzone=self.sl_auto_zoom_deadzone.value() / 100.0,
            auto_zoom_damping=self.sl_auto_zoom_damping.value(),
            vertical_stabilize=self.chk_vertical_stabilize.isChecked(),
        )

    def set_stabilization_config(
        self, cfg: TrajectoryStabilizationConfig, emit: bool = False
    ) -> None:
        self.chk_vertical_stabilize.blockSignals(True)
        self.chk_stationary_lock.blockSignals(True)
        self.chk_vertical_lock.blockSignals(True)
        self.combo_anchor_mode.blockSignals(True)
        self.chk_auto_zoom.blockSignals(True)

        self.chk_vertical_stabilize.setChecked(bool(cfg.vertical_stabilize))
        self.chk_stationary_lock.setChecked(bool(cfg.stationary_lock))
        dz_pct = max(4.0, min(20.0, float(cfg.deadzone_width_ratio) * 100.0))
        self.sl_lock_deadzone.set_value(dz_pct, emit=False)
        self._update_lock_deadzone_tag(dz_pct)
        idx = self.combo_anchor_mode.findData(cfg.anchor_mode)
        self.combo_anchor_mode.setCurrentIndex(idx if idx >= 0 else 0)
        self.chk_vertical_lock.setChecked(bool(cfg.vertical_lock))

        self.chk_auto_zoom.setChecked(bool(cfg.auto_zoom))
        self.sl_auto_zoom_target.set_value(
            max(50.0, min(85.0, float(cfg.auto_zoom_target_height) * 100.0)), emit=False
        )
        self.sl_auto_zoom_max.set_value(
            max(1.20, min(3.00, float(cfg.auto_zoom_max_zoom))), emit=False
        )
        self.sl_auto_zoom_deadzone.set_value(
            max(4.0, min(15.0, float(cfg.auto_zoom_deadzone) * 100.0)), emit=False
        )
        self.sl_auto_zoom_damping.set_value(
            max(0.50, min(2.00, float(cfg.auto_zoom_damping))), emit=False
        )

        self.chk_vertical_stabilize.blockSignals(False)
        self.chk_stationary_lock.blockSignals(False)
        self.chk_vertical_lock.blockSignals(False)
        self.combo_anchor_mode.blockSignals(False)
        self.chk_auto_zoom.blockSignals(False)
        self._sync_stabilization_enabled()
        if emit:
            self.smoothing_changed.emit()

    def get_headroom_y(self) -> float:
        """Convert intuitive UI Vertical Offset (+ raises head) to TransformParams.headroom_y."""
        return -self.sl_headroom_y.value() / 100.0

    def set_headroom_y(self, headroom_y: float, emit: bool = False) -> None:
        """Set UI Vertical Offset slider from internal headroom_y."""
        self.sl_headroom_y.set_value(-float(headroom_y) * 100.0, emit=emit)

    def set_custom_resolution_visible(self, visible: bool) -> None:
        self.gb_custom_res.setVisible(bool(visible))

    def _update_custom_ratio_label(self, width: int, height: int) -> None:
        ratio = format_aspect_ratio_label(width, height)
        self.lbl_custom_ratio.setText(tr("framing.custom_ratio_label", ratio=ratio))

    def set_custom_resolution(self, width: int, height: int, emit: bool = False) -> None:
        ew = snap_even_dimension(width, minimum=320, maximum=4320)
        eh = snap_even_dimension(height, minimum=320, maximum=4320)
        self.spin_custom_w.blockSignals(True)
        self.spin_custom_h.blockSignals(True)
        self.spin_custom_w.setValue(ew)
        self.spin_custom_h.setValue(eh)
        self.spin_custom_w.blockSignals(False)
        self.spin_custom_h.blockSignals(False)
        self._update_custom_ratio_label(ew, eh)
        if emit:
            self.custom_resolution_changed.emit(ew, eh)

    def _on_custom_dim_changed(self) -> None:
        ew = snap_even_dimension(self.spin_custom_w.value(), minimum=320, maximum=4320)
        eh = snap_even_dimension(self.spin_custom_h.value(), minimum=320, maximum=4320)
        if self.spin_custom_w.value() != ew or self.spin_custom_h.value() != eh:
            self.spin_custom_w.blockSignals(True)
            self.spin_custom_h.blockSignals(True)
            self.spin_custom_w.setValue(ew)
            self.spin_custom_h.setValue(eh)
            self.spin_custom_w.blockSignals(False)
            self.spin_custom_h.blockSignals(False)
        self._update_custom_ratio_label(ew, eh)
        self.custom_resolution_changed.emit(ew, eh)

    def _on_swap_wh(self) -> None:
        self.set_custom_resolution(self.spin_custom_h.value(), self.spin_custom_w.value(), emit=True)
        self.edit_committed.emit("swap_wh")

    def set_vertical_clamp_hint(
        self,
        hit_bottom: bool,
        hit_top: bool,
        vertical_slack: float,
        zoom: float,
    ) -> None:
        """Display non-intrusive guidance when vertical offset hits source frame boundaries."""
        ui_val = self.sl_headroom_y.value()
        if vertical_slack <= 1.0 and abs(ui_val) >= 0.5 and zoom <= 1.02:
            self.lbl_vertical_clamp_hint.setText(tr("framing.vertical_clamp_zoom1"))
            self.lbl_vertical_clamp_hint.show()
        elif hit_bottom:
            self.lbl_vertical_clamp_hint.setText(tr("framing.vertical_clamp_bottom"))
            self.lbl_vertical_clamp_hint.show()
        elif hit_top:
            self.lbl_vertical_clamp_hint.setText(tr("framing.vertical_clamp_top"))
            self.lbl_vertical_clamp_hint.show()
        else:
            self.lbl_vertical_clamp_hint.hide()

    def reset_framing(self) -> None:
        self.sl_zoom.set_value(1.00, emit=False)
        self.sl_rotate.set_value(0.0, emit=False)
        self.set_headroom_y(0.0, emit=False)
        self.sl_headroom_x.set_value(0.00, emit=False)
        self.sl_smooth_cutoff.set_value(0.30, emit=False)
        self.sl_deadzone.set_value(2.5, emit=False)
        self.lbl_vertical_clamp_hint.hide()
        self.set_stabilization_config(default_handheld_stabilization_config(), emit=False)
        self.framing_changed.emit()
        self.smoothing_changed.emit()
        self.edit_committed.emit("reset_framing")

    def reset_color(self) -> None:
        for sl in (
            self.sl_temp,
            self.sl_tint,
            self.sl_exposure,
            self.sl_contrast,
            self.sl_highlights,
            self.sl_shadows,
            self.sl_whites,
            self.sl_blacks,
            self.sl_vibrance,
            self.sl_saturation,
        ):
            sl.set_value(0.0, emit=False)
        self._color_slices = default_color_slices()
        self._load_active_slice_sliders()
        self._refresh_slice_buttons()
        self._lut_path = None
        self._lut_size = None
        self.sl_lut_intensity.set_value(100.0, emit=False)
        self._refresh_lut_info()
        self.color_changed.emit()
        self.edit_committed.emit("reset_color")

    def set_white_balance(self, temperature: float, tint: float) -> None:
        self.sl_temp.set_value(temperature, emit=False)
        self.sl_tint.set_value(tint, emit=False)
        self.color_changed.emit()
        self.edit_committed.emit("wb_pick")

    def get_color_params(self) -> ColorGradeParams:
        return ColorGradeParams(
            temperature=self.sl_temp.value(),
            tint=self.sl_tint.value(),
            exposure=self.sl_exposure.value(),
            contrast=self.sl_contrast.value(),
            highlights=self.sl_highlights.value(),
            shadows=self.sl_shadows.value(),
            whites=self.sl_whites.value(),
            blacks=self.sl_blacks.value(),
            saturation=self.sl_saturation.value(),
            vibrance=self.sl_vibrance.value(),
            slices={
                k: ColorSliceAdjustment(
                    hue=adj.hue,
                    saturation=adj.saturation,
                    luminance=adj.luminance,
                )
                for k, adj in self._color_slices.items()
            },
            lut_path=self._lut_path,
            lut_intensity=self.sl_lut_intensity.value() / 100.0,
        )

    def set_color_params(self, p: ColorGradeParams) -> None:
        self.sl_temp.set_value(p.temperature, emit=False)
        self.sl_tint.set_value(p.tint, emit=False)
        self.sl_exposure.set_value(p.exposure, emit=False)
        self.sl_contrast.set_value(p.contrast, emit=False)
        self.sl_highlights.set_value(p.highlights, emit=False)
        self.sl_shadows.set_value(p.shadows, emit=False)
        self.sl_whites.set_value(p.whites, emit=False)
        self.sl_blacks.set_value(p.blacks, emit=False)
        self.sl_saturation.set_value(p.saturation, emit=False)
        self.sl_vibrance.set_value(p.vibrance, emit=False)

        self._color_slices = default_color_slices()
        for k in COLOR_SLICE_ORDER:
            if k in p.slices:
                adj = p.slices[k]
                self._color_slices[k] = ColorSliceAdjustment(
                    hue=adj.hue, saturation=adj.saturation, luminance=adj.luminance
                )
        self._load_active_slice_sliders()
        self._refresh_slice_buttons()

        self._lut_path = p.lut_path
        self._lut_size = None
        if self._lut_path:
            try:
                self._lut_size = int(load_cube_lut(self._lut_path).size)
            except Exception:
                self._lut_size = None
        self.sl_lut_intensity.set_value(float(p.lut_intensity) * 100.0, emit=False)
        self._refresh_lut_info()
        self.color_changed.emit()

    def get_watermark_config(self) -> WatermarkConfig:
        has_img = bool(self._image_path)
        has_txt = bool(self.edit_wm_text.text().strip())
        if not self.chk_wm_enabled.isChecked() or (not has_img and not has_txt):
            mode = "none"
        elif has_img and has_txt:
            mode = "both"
        elif has_img:
            mode = "image"
        else:
            mode = "text"

        return WatermarkConfig(
            enabled=self.chk_wm_enabled.isChecked() and mode != "none",
            mode=mode,
            image_path=self._image_path,
            image_scale=self.sl_wm_scale.value(),
            text=self.edit_wm_text.text(),
            font_path=self._wm_font_path,
            font_size_ratio=self.sl_wm_text_size.value(),
            text_color=self._text_color,
            shadow_enabled=self.chk_wm_shadow.isChecked(),
            opacity=self.sl_wm_opacity.value(),
            position=self._wm_position,
            custom_x=self._wm_custom_x,
            custom_y=self._wm_custom_y,
        )

    def set_watermark_config(self, cfg: WatermarkConfig) -> None:
        self.chk_wm_enabled.blockSignals(True)
        self.edit_wm_text.blockSignals(True)
        self.chk_wm_shadow.blockSignals(True)

        self.chk_wm_enabled.setChecked(cfg.enabled)
        self._image_path = cfg.image_path
        self.lbl_png_path.setText(Path(cfg.image_path).name if cfg.image_path else tr("wm.no_png"))
        self.sl_wm_scale.set_value(cfg.image_scale, emit=False)
        self.edit_wm_text.setText(cfg.text)
        self._wm_font_path = cfg.font_path
        self._populate_wm_fonts(select_path=cfg.font_path, force_refresh=False)
        self.sl_wm_text_size.set_value(cfg.font_size_ratio, emit=False)
        self._text_color = tuple(int(c) for c in cfg.text_color)  # type: ignore[assignment]
        self.chk_wm_shadow.setChecked(cfg.shadow_enabled)
        self.sl_wm_opacity.set_value(cfg.opacity, emit=False)
        self._wm_position = cfg.position
        self._wm_custom_x = cfg.custom_x
        self._wm_custom_y = cfg.custom_y
        self._sync_wm_xy_spinboxes()
        self._update_wm_pos_label()

        self.chk_wm_enabled.blockSignals(False)
        self.edit_wm_text.blockSignals(False)
        self.chk_wm_shadow.blockSignals(False)
        self.watermark_changed.emit()

    # ------------------------------------------------------------------
    # Phase 2 Export Tab Controls & Live Estimator
    # ------------------------------------------------------------------

    def _on_cq_tier_changed(self) -> None:
        tier = CQTier(str(self.combo_cq_tier.currentData() or CQTier.NEAR_LOSSLESS.value))
        if tier in CQ_TIER_VALUES:
            self.spin_cq_custom.blockSignals(True)
            self.spin_cq_custom.setValue(CQ_TIER_VALUES[tier])
            self.spin_cq_custom.blockSignals(False)
        self._on_export_control_changed()

    def _on_export_control_changed(self) -> None:
        if not self._applying_recommendation:
            self._export_user_customized = True
        self._refresh_export_ui()
        self.export_changed.emit()
        if not self._applying_recommendation and not self.has_active_slider_drag():
            self.edit_debounced.emit("export")

    def mark_export_customized(self, customized: bool = True) -> None:
        """Flag export profile as user-customized so auto recommendations won't overwrite it."""
        if self._applying_recommendation:
            return
        self._export_user_customized = bool(customized)
        self._refresh_smart_rec_card()

    def set_smart_recommendation(
        self, rec: ExportRecommendation | None, apply_now: bool = False
    ) -> None:
        """Store Smart Auto Export recommendation and optionally apply it immediately."""
        self._smart_rec = rec
        self.btn_reapply_rec.setEnabled(rec is not None)
        if apply_now and rec is not None:
            self.apply_smart_recommendation()
        else:
            self._refresh_smart_rec_card()

    def apply_smart_recommendation(self) -> None:
        """Apply the active Smart Auto Export recommendation cleanly without marking customized."""
        rec = self._smart_rec
        if rec is None:
            return
        self._applying_recommendation = True
        try:
            self.set_export_settings(
                codec=rec.codec,
                rate_control=rec.rate_control,
                auto_match_strategy=rec.auto_match_strategy,
                target_bitrate_mbps=max(10.0, min(300.0, rec.target_bitrate_mbps)),
                cq_tier=rec.cq_tier,
                cq_value=rec.cq_value,
                preserve_color_metadata=rec.preserve_color_metadata,
                copy_audio=rec.copy_audio,
                emit=False,
            )
            self.export_resolution_requested.emit(
                rec.aspect_ratio, rec.output_width, rec.output_height
            )
            self._export_user_customized = False
            self._refresh_export_ui()
            self.export_changed.emit()
        finally:
            self._applying_recommendation = False

    def _refresh_smart_rec_card(self) -> None:
        meta = self._export_video_meta
        rec = self._smart_rec
        if meta is None or rec is None:
            self.lbl_rec_source.setText(tr("export.rec_no_video"))
            self.lbl_rec_summary.setText("")
            self.lbl_rec_summary.hide()
            self.lbl_rec_status.hide()
            self.btn_reapply_rec.setEnabled(False)
            return

        bits = "10-bit" if rec.is_10bit_source else "8-bit"
        vcodec = meta.video_codec or "video"
        br_txt = (
            f"{rec.source_bitrate_mbps:.1f} Mbps"
            if rec.source_bitrate_mbps is not None
            else "N/A"
        )
        self.lbl_rec_source.setText(
            tr(
                "export.rec_source_line",
                w=meta.width,
                h=meta.height,
                fps=meta.fps,
                bits=bits,
                codec=vcodec,
                br=br_txt,
                crop_w=rec.effective_crop_width,
                crop_h=rec.effective_crop_height,
            )
        )
        res_reason = tr(f"export.rec_reason_{rec.res_reason_key}")
        codec_reason = tr(f"export.rec_reason_{rec.codec_reason_key}")
        rc_label = (
            f"Auto-Match {rec.target_bitrate_mbps:.1f} Mbps"
            if rec.rate_control == RateControlMode.AUTO_MATCH_SOURCE
            else f"CQ {rec.cq_value}"
        )
        rc_reason = tr(f"export.rec_reason_{rec.rc_reason_key}")
        codec_lbl = self._codec_display_label(rec.codec)
        self.lbl_rec_summary.setText(
            tr(
                "export.rec_summary_line",
                out_w=rec.output_width,
                out_h=rec.output_height,
                codec=codec_lbl,
                rc=rc_label,
                res_reason=res_reason,
                codec_reason=codec_reason,
                rc_reason=rc_reason,
            )
        )
        self.lbl_rec_summary.show()
        self.lbl_rec_status.show()
        if self._export_user_customized:
            self.lbl_rec_status.setText(tr("export.rec_status_custom"))
            self.lbl_rec_status.setStyleSheet(
                "color: #F59E0B; font-size: 11px; font-weight: 600;"
            )
        else:
            self.lbl_rec_status.setText(tr("export.rec_status_active"))
            self.lbl_rec_status.setStyleSheet(
                "color: #22C55E; font-size: 11px; font-weight: 600;"
            )
        self.btn_reapply_rec.setEnabled(True)

    def set_encoder_capabilities(self, caps: dict[str, bool]) -> None:
        """Update codec labels with runtime hardware probe results."""
        self._encoder_caps = dict(caps)
        self.combo_codec.blockSignals(True)
        for i in range(self.combo_codec.count()):
            raw = self.combo_codec.itemData(i)
            try:
                codec = ExportCodec(str(raw))
                self.combo_codec.setItemText(i, self._codec_display_label(codec))
            except Exception:
                pass
        self.combo_codec.blockSignals(False)
        self._refresh_export_ui()

    def _on_export_mode_ui_changed(self) -> None:
        mode = str(self.combo_export_mode.currentData() or ExportMode.MERGE.value)
        self.export_mode_changed.emit(mode)

    def refresh_export_mode_preview(self) -> None:
        if not hasattr(self, "gb_export_mode"):
            return
        plan = self._trim_plan
        show = bool(
            self._trim_has_video and plan is not None and not plan.is_full_single_segment()
        )
        self.gb_export_mode.setVisible(show)
        if not show or plan is None:
            return

        self.combo_export_mode.blockSignals(True)
        idx_m = self.combo_export_mode.findData(plan.export_mode.value)
        if idx_m >= 0:
            self.combo_export_mode.setCurrentIndex(idx_m)
        self.combo_export_mode.blockSignals(False)

        ext = codec_container_extension(self.get_export_codec())
        stem = self._export_source_stem or "video"
        enabled = plan.enabled_segments()
        eff = plan.effective_duration_sec()

        if plan.export_mode == ExportMode.BATCH_SPLIT:
            self.lbl_export_mode_summary.setText(
                tr("export.mode_batch_summary", n=len(enabled), eff=eff)
            )
            lines = [
                build_segment_output_filename(stem, i + 1, len(enabled), seg.label, ext)
                for i, seg in enumerate(enabled[:3])
            ]
            if len(enabled) > 3:
                lines.append(tr("export.filename_preview_more", n=len(enabled) - 3))
            self.lbl_export_filename_preview.setText("\n".join(lines))
        else:
            if len(enabled) > 1:
                trans_lbl = tr(f"trim.trans_{plan.transition_type.value}")
                self.lbl_export_mode_summary.setText(
                    tr(
                        "export.mode_merge_summary",
                        n=len(enabled),
                        trans=trans_lbl,
                        dur=plan.transition_duration_sec,
                        eff=eff,
                    )
                )
            else:
                self.lbl_export_mode_summary.setText(
                    tr("export.mode_merge_single_summary", eff=eff)
                )
            self.lbl_export_filename_preview.setText(f"{stem}_fancam{ext}")

    def set_export_context(
        self,
        video_meta: VideoMetadata | None,
        out_w: int,
        out_h: int,
        effective_duration_sec: float | None = None,
        source_stem: str | None = None,
    ) -> None:
        """Sync loaded source video metadata and output resolution for live estimation."""
        self._export_video_meta = video_meta
        self._export_out_w = max(2, int(out_w))
        self._export_out_h = max(2, int(out_h))
        self._export_effective_dur = (
            float(effective_duration_sec) if effective_duration_sec is not None else None
        )
        if source_stem is not None:
            self._export_source_stem = str(source_stem).strip() or "video"
        self._refresh_export_ui()

    def set_export_codec(self, codec: ExportCodec, emit: bool = False) -> None:
        idx = self.combo_codec.findData(codec.value)
        if idx >= 0:
            self.combo_codec.blockSignals(True)
            self.combo_codec.setCurrentIndex(idx)
            self.combo_codec.blockSignals(False)
        self._refresh_export_ui()
        if emit:
            self.export_changed.emit()

    def apply_quick_export_preset(self, key: str) -> None:
        """Apply one of the Phase 2 one-click export presets."""
        spec = QUICK_EXPORT_PRESETS.get(key)
        if spec is None:
            return
        if not self._applying_recommendation:
            self._export_user_customized = True
        self.set_export_settings(
            codec=spec.codec,
            rate_control=spec.rate_control,
            target_bitrate_mbps=spec.target_bitrate_mbps,
            cq_tier=spec.cq_tier,
            cq_value=spec.cq_value,
            preserve_color_metadata=True,
            copy_audio=True,
            emit=False,
        )
        if spec.target_aspect and spec.target_resolution:
            w, h = spec.target_resolution
            self.export_resolution_requested.emit(spec.target_aspect, w, h)
        self._refresh_export_ui()
        self.export_changed.emit()
        if not self._applying_recommendation:
            self.edit_committed.emit("quick_export_preset")

    def get_export_codec(self) -> ExportCodec:
        try:
            return ExportCodec(str(self.combo_codec.currentData()))
        except Exception:
            return ExportCodec.HEVC_8BIT

    def get_cq_tier(self) -> CQTier:
        try:
            return CQTier(str(self.combo_cq_tier.currentData()))
        except Exception:
            return CQTier.NEAR_LOSSLESS

    def set_hdr_to_sdr_enabled(self, enabled: bool) -> None:
        """Toggle HDR -> SDR BT.709 export tone-mapping (GUI default True)."""
        self._hdr_to_sdr_enabled = bool(enabled)
        self._refresh_export_ui()

    def get_export_config(self) -> ExportConfig:
        codec = self.get_export_codec()
        try:
            rc = RateControlMode(str(self.combo_rate_control.currentData()))
        except Exception:
            rc = RateControlMode.CONSTANT_QUALITY
        try:
            am = AutoMatchStrategy(str(self.combo_auto_match.currentData()))
        except Exception:
            am = AutoMatchStrategy.SMART_CROP_SCALED
        cq = int(self.spin_cq_custom.value())
        return ExportConfig(
            preset=codec_to_legacy_preset(codec),
            codec=codec,
            rate_control=rc,
            auto_match_strategy=am,
            target_bitrate_mbps=float(self.sl_target_bitrate.value()),
            cq_value=cq,
            hevc_cq=cq,
            h264_cq=cq,
            preserve_color_metadata=self.chk_preserve_color.isChecked(),
            hdr_to_sdr=self._hdr_to_sdr_enabled,
            copy_audio=self.chk_copy_audio.isChecked(),
        )

    def set_export_settings(
        self,
        codec: ExportCodec,
        rate_control: RateControlMode = RateControlMode.CONSTANT_QUALITY,
        auto_match_strategy: AutoMatchStrategy = AutoMatchStrategy.SMART_CROP_SCALED,
        target_bitrate_mbps: float = 50.0,
        cq_tier: CQTier = CQTier.NEAR_LOSSLESS,
        cq_value: int = 15,
        preserve_color_metadata: bool = True,
        copy_audio: bool = True,
        emit: bool = False,
        hdr_to_sdr: bool | None = None,
    ) -> None:
        widgets = (
            self.combo_codec,
            self.combo_rate_control,
            self.combo_auto_match,
            self.combo_cq_tier,
            self.spin_cq_custom,
            self.chk_preserve_color,
            self.chk_copy_audio,
        )
        for wd in widgets:
            wd.blockSignals(True)

        idx = self.combo_codec.findData(codec.value)
        if idx >= 0:
            self.combo_codec.setCurrentIndex(idx)

        rc_idx = self.combo_rate_control.findData(rate_control.value)
        if rc_idx >= 0:
            self.combo_rate_control.setCurrentIndex(rc_idx)

        am_idx = self.combo_auto_match.findData(auto_match_strategy.value)
        if am_idx >= 0:
            self.combo_auto_match.setCurrentIndex(am_idx)

        self.sl_target_bitrate.set_value(max(10.0, min(300.0, float(target_bitrate_mbps))), emit=False)

        tier_idx = self.combo_cq_tier.findData(cq_tier.value)
        if tier_idx >= 0:
            self.combo_cq_tier.setCurrentIndex(tier_idx)
        self.spin_cq_custom.setValue(max(1, min(51, int(cq_value))))
        self.chk_preserve_color.setChecked(bool(preserve_color_metadata))
        self.chk_copy_audio.setChecked(bool(copy_audio))
        if hdr_to_sdr is not None:
            self._hdr_to_sdr_enabled = bool(hdr_to_sdr)

        for wd in widgets:
            wd.blockSignals(False)
        self._refresh_export_ui()
        if emit:
            self.export_changed.emit()

    def _refresh_export_ui(self) -> None:
        cfg = self.get_export_config()
        codec = cfg.effective_codec()
        mezzanine = is_mezzanine_codec(codec)
        caps = self._encoder_caps

        # Hardware / backend guidance note
        if codec == ExportCodec.AV1:
            if caps and caps.get("av1_nvenc"):
                hw_note = tr("export.hw_av1_nvenc")
            else:
                hw_note = tr("export.hw_av1_cpu")
        elif codec == ExportCodec.HEVC_10BIT:
            if caps is None:
                hw_note = tr("export.hw_hevc10_probe")
            elif caps.get("hevc_nvenc_10bit"):
                hw_note = tr("export.hw_hevc10_nvenc")
            else:
                hw_note = tr("export.hw_hevc10_cpu")
        elif codec == ExportCodec.HEVC_8BIT:
            if caps is None:
                hw_note = tr("export.hw_hevc8_probe")
            elif caps.get("hevc_nvenc"):
                hw_note = tr("export.hw_hevc8_nvenc")
            else:
                hw_note = tr("export.hw_hevc8_cpu")
        elif codec == ExportCodec.H264_8BIT:
            if caps is None:
                hw_note = tr("export.hw_h264_probe")
            elif caps.get("h264_nvenc"):
                hw_note = tr("export.hw_h264_nvenc")
            else:
                hw_note = tr("export.hw_h264_cpu")
        elif codec in (
            ExportCodec.PRORES_422_PROXY,
            ExportCodec.PRORES_422_LT,
            ExportCodec.PRORES_422_STANDARD,
        ):
            hw_note = tr("export.hw_prores")
        else:
            pix = "10-bit 4:2:2" if codec == ExportCodec.DNXHR_HQX else "8-bit 4:2:2"
            hw_note = tr("export.hw_dnxhr", pix=pix)
        self.lbl_codec_hw_note.setText(hw_note)
        codec_tip_key = _CODEC_TIP_KEYS.get(codec, "export.codec")
        self.lbl_codec_hw_note.setToolTip(tip(codec_tip_key))

        # Toggle mezzanine vs bitrate/CQ controls
        self.lbl_mezzanine_note.setVisible(mezzanine)
        self.combo_rate_control.setEnabled(not mezzanine)
        rc = cfg.rate_control
        self.w_mode_auto.setVisible((not mezzanine) and rc == RateControlMode.AUTO_MATCH_SOURCE)
        self.w_mode_vbr.setVisible((not mezzanine) and rc == RateControlMode.CUSTOM_VBR)
        self.w_mode_cq.setVisible((not mezzanine) and rc == RateControlMode.CONSTANT_QUALITY)
        self.w_mode_auto.setEnabled(not mezzanine)
        self.w_mode_vbr.setEnabled(not mezzanine)
        self.w_mode_cq.setEnabled(not mezzanine)

        tier = self.get_cq_tier()
        self.spin_cq_custom.setEnabled((not mezzanine) and tier == CQTier.CUSTOM)

        vbr_mbps = float(self.sl_target_bitrate.value())
        self.lbl_vbr_detail.setText(
            tr(
                "export.vbr_detail",
                target=vbr_mbps,
                maxr=vbr_mbps * 1.5,
                buf=vbr_mbps * 2.0,
            )
        )

        # Color metadata status
        meta = self._export_video_meta
        if meta is not None:
            c = meta.color
            self.lbl_color_meta.setText(
                tr(
                    "export.color_meta_detected",
                    cs=c.colorspace or "bt709*",
                    trc=c.trc or "bt709*",
                    prim=c.primaries or "bt709*",
                    rng=c.color_range or "tv*",
                )
            )
        else:
            self.lbl_color_meta.setText(tr("export.color_meta_default"))

        # Audio passthrough status
        ext = codec_container_extension(codec)
        if meta is None:
            self.lbl_audio_meta.setText(tr("export.audio_none_loaded"))
        elif not meta.has_audio:
            self.lbl_audio_meta.setText(tr("export.audio_no_stream"))
        elif not cfg.copy_audio:
            self.lbl_audio_meta.setText(tr("export.audio_disabled"))
        else:
            if self._trim_plan is not None and (
                not self._trim_plan.is_full_single_segment()
                or self._trim_plan.has_master_fade()
            ):
                self.lbl_audio_meta.setText(
                    tr("export.audio_edited_pcm" if ext == ".mov" else "export.audio_edited_aac")
                )
            else:
                ac = meta.audio_codec or "unknown"
                if is_audio_copy_compatible(meta.audio_codec, ext):
                    self.lbl_audio_meta.setText(tr("export.audio_copy_ok", codec=ac, ext=ext))
                else:
                    self.lbl_audio_meta.setText(tr("export.audio_fallback", codec=ac, ext=ext))

        # Live bitrate & file size estimate
        fps = (meta.fps if meta and meta.fps > 1e-3 else 30.0)
        if self._export_effective_dur is not None and self._export_effective_dur >= 0.0:
            dur = float(self._export_effective_dur)
        else:
            dur = (meta.duration if meta and meta.duration > 0.0 else 0.0)
        est = estimate_export_size(
            config=cfg,
            out_w=self._export_out_w,
            out_h=self._export_out_h,
            target_fps=fps,
            duration_sec=dur,
            src_meta=meta,
        )
        if rc == RateControlMode.AUTO_MATCH_SOURCE and not mezzanine:
            self.lbl_auto_match_detail.setText(
                est.note if meta is not None else tr("export.am_load_video")
            )
        prefix = "~" if est.is_approximate else ""
        self.lbl_est_encoder.setText(
            tr(
                "export.est_output",
                fmt=ext.upper().lstrip("."),
                w=self._export_out_w,
                h=self._export_out_h,
                fps=fps,
            )
        )
        self.lbl_est_bitrate.setText(
            tr("export.est_bitrate", prefix=prefix, mbps=est.video_mbps)
        )
        if dur > 0.0:
            self.lbl_est_filesize.setText(
                tr("export.est_filesize_dur", prefix=prefix, size=est.format_size(), dur=dur)
            )
        else:
            self.lbl_est_filesize.setText(tr("export.est_filesize_none"))
        self.lbl_est_note.setText(est.note)
        self.refresh_export_mode_preview()

    def retranslate_ui(self) -> None:
        """Refresh all localized labels, combo box display texts, and hover tooltips live."""
        # Tab titles (order: Trim -> Framing -> Color -> Watermark -> Export)
        self.tabs.setTabText(0, tr("tab.trim"))
        self.tabs.setTabText(1, tr("tab.framing"))
        self.tabs.setTabText(2, tr("tab.color"))
        self.tabs.setTabText(3, tr("tab.watermark"))
        self.tabs.setTabText(4, tr("tab.export"))

        # --- Trim Tab ---
        self.gb_trim_summary.setTitle(tr("trim.group_summary"))
        self.lbl_trim_shortcut_hint.setText(tr("trim.shortcut_hint"))
        self.lbl_trim_untracked_warn.setText(tr("trim.untracked_warn"))
        self.gb_smart_cut.setTitle(tr("trim.smart_cut_group"))
        self.sl_sc_min_gap.set_title(tr("trim.smart_cut_min_gap"))
        self.sl_sc_min_gap.set_tooltip_key("trim.smart_cut_min_gap")
        self.sl_sc_min_clip.set_title(tr("trim.smart_cut_min_clip"))
        self.sl_sc_min_clip.set_tooltip_key("trim.smart_cut_min_clip")
        self.sl_sc_padding.set_title(tr("trim.smart_cut_padding"))
        self.sl_sc_padding.set_tooltip_key("trim.smart_cut_padding")
        self.btn_apply_smart_cut.setText(tr("trim.smart_cut_apply"))
        self.btn_apply_smart_cut.setToolTip(tip("trim.smart_cut_apply"))
        self.set_smart_cut_suggestion(self._smart_cut_suggestion, self._smart_cut_has_track)
        self.gb_trim_segments.setTitle(tr("trim.group_segments"))
        self.lbl_trim_empty.setText(tr("trim.no_video"))
        self.gb_master_fade.setTitle(tr("trim.group_master_fade"))
        self.gb_master_fade.setToolTip(tip("trim.master_fade"))
        self.chk_intro_fade.setText(tr("trim.intro_fade"))
        self.chk_intro_fade.setToolTip(tip("trim.intro_fade"))
        self.spin_intro_fade.setToolTip(tip("trim.intro_fade"))
        self.btn_intro_05.setToolTip(tip("trim.intro_fade"))
        self.btn_intro_10.setToolTip(tip("trim.intro_fade"))
        self.chk_outro_fade.setText(tr("trim.outro_fade"))
        self.chk_outro_fade.setToolTip(tip("trim.outro_fade"))
        self.spin_outro_fade.setToolTip(tip("trim.outro_fade"))
        self.btn_outro_05.setToolTip(tip("trim.outro_fade"))
        self.btn_outro_10.setToolTip(tip("trim.outro_fade"))
        self.lbl_master_fade_hint.setText(tr("trim.master_fade_hint"))
        self.gb_trim_transition.setTitle(tr("trim.group_transition"))
        self.gb_trim_transition.setToolTip(tip("trim.transition"))
        self.combo_transition.setToolTip(tip("trim.transition"))
        trans_map = {
            TransitionType.HARD_CUT.value: ("trim.trans_hard_cut", "trim.trans_hard_cut"),
            TransitionType.CROSS_DISSOLVE.value: (
                "trim.trans_cross_dissolve",
                "trim.trans_cross_dissolve",
            ),
            TransitionType.DIP_BLACK.value: ("trim.trans_dip_black", "trim.trans_dip_black"),
            TransitionType.DIP_WHITE.value: ("trim.trans_dip_white", "trim.trans_dip_white"),
        }
        self.combo_transition.blockSignals(True)
        for i in range(self.combo_transition.count()):
            val = str(self.combo_transition.itemData(i))
            if val in trans_map:
                lbl_k, tip_k = trans_map[val]
                self.combo_transition.setItemText(i, tr(lbl_k))
                self.combo_transition.setItemData(i, tip(tip_k), Qt.ItemDataRole.ToolTipRole)
        self.combo_transition.blockSignals(False)
        self.sl_transition_dur.set_title(tr("trim.trans_duration"))
        self.sl_transition_dur.set_tooltip_key("trim.trans_duration")
        self.btn_trim_reset.setText(tr("trim.reset_full"))
        self.btn_trim_reset.setToolTip(tip("trim.reset_full"))
        self.btn_trim_next_track.setToolTip(tip("trim.next_track"))
        for row in self._trim_rows:
            edit_lbl = row.get("edit")
            chk = row.get("chk")
            btn_jump = row.get("btn_jump")
            btn_del = row.get("btn_del")
            if isinstance(edit_lbl, QLineEdit):
                edit_lbl.setPlaceholderText(tr("trim.label_placeholder"))
                edit_lbl.setToolTip(tip("trim.label_input"))
            if isinstance(chk, QCheckBox):
                chk.setToolTip(tip("trim.segment_toggle"))
            if isinstance(btn_jump, QPushButton):
                btn_jump.setToolTip(tip("trim.segment_jump"))
            if isinstance(btn_del, QPushButton):
                btn_del.setToolTip(
                    tip("trim.segment_delete")
                    if btn_del.isEnabled()
                    else tip("trim.segment_delete_disabled")
                )
            for prefix, lbl_key, tip_key in (
                ("s", "trim.seg_start_short", "trim.seg_start"),
                ("e", "trim.seg_end_short", "trim.seg_end"),
            ):
                lbl_b = row.get(f"lbl_{prefix}")
                spin_b = row.get(f"spin_{prefix}")
                btn_dec = row.get(f"btn_{prefix}_dec")
                btn_inc = row.get(f"btn_{prefix}_inc")
                if isinstance(lbl_b, QLabel):
                    lbl_b.setText(tr(lbl_key))
                    lbl_b.setToolTip(tip(tip_key))
                if isinstance(spin_b, QDoubleSpinBox):
                    spin_b.setToolTip(tip(tip_key))
                if isinstance(btn_dec, QPushButton):
                    btn_dec.setToolTip(tip("trim.seg_nudge"))
                if isinstance(btn_inc, QPushButton):
                    btn_inc.setToolTip(tip("trim.seg_nudge"))
                btn_prev = row.get(f"btn_{prefix}_prev")
                if isinstance(btn_prev, QPushButton):
                    btn_prev.setText(
                        tr("trim.preview_head_short" if prefix == "s" else "trim.preview_tail_short")
                    )
                    btn_prev.setToolTip(
                        tip("trim.preview_head" if prefix == "s" else "trim.preview_tail")
                    )
        self.set_segment_plan(
            self._trim_plan,
            active_pts=self._trim_active_pts,
            has_video=self._trim_has_video,
            has_track=self._trim_has_track,
            tracked_ranges=self._trim_tracked_ranges,
        )

        # --- Framing Tab ---
        self.gb_custom_res.setTitle(tr("framing.group_custom_res"))
        self.gb_custom_res.setToolTip(tip("framing.custom_res"))
        self.lbl_custom_w.setText(tr("framing.custom_width"))
        self.lbl_custom_h.setText(tr("framing.custom_height"))
        self.spin_custom_w.setToolTip(tip("framing.custom_res"))
        self.spin_custom_h.setToolTip(tip("framing.custom_res"))
        self._update_custom_ratio_label(self.spin_custom_w.value(), self.spin_custom_h.value())
        self.lbl_ratio_calc.setText(tr("framing.custom_ratio_calc"))
        self.btn_apply_ratio.setText(tr("framing.custom_apply_ratio"))
        self.btn_apply_ratio.setToolTip(tip("framing.custom_apply_ratio"))
        self.btn_swap_wh.setText(tr("framing.custom_swap_wh"))
        self.btn_swap_wh.setToolTip(tip("framing.custom_swap_wh"))
        self.btn_match_source.setText(tr("framing.custom_match_source"))
        self.btn_match_source.setToolTip(tip("framing.custom_match_source"))

        self.gb_cam.setTitle(tr("framing.group_reframe"))
        self.sl_zoom.set_title(tr("framing.zoom"))
        self.sl_zoom.set_tooltip_key("framing.zoom")
        self.sl_rotate.set_title(tr("framing.rotation"))
        self.sl_rotate.set_tooltip_key("framing.rotation")
        self.sl_headroom_y.set_title(tr("framing.headroom_y"))
        self.sl_headroom_y.set_tooltip_key("framing.headroom_y")
        self.lbl_vertical_dir_hint.setText(tr("framing.vertical_dir_hint"))
        self.sl_headroom_x.set_title(tr("framing.headroom_x"))
        self.sl_headroom_x.set_tooltip_key("framing.headroom_x")

        self.gb_sm.setTitle(tr("framing.group_smoothing"))
        self.sl_smooth_cutoff.set_title(tr("framing.smooth_cutoff"))
        self.sl_smooth_cutoff.set_tooltip_key("framing.smooth_cutoff")
        self.sl_deadzone.set_title(tr("framing.micro_deadzone"))
        self.sl_deadzone.set_tooltip_key("framing.micro_deadzone")

        self.gb_lock.setTitle(tr("framing.group_lock"))
        self.chk_vertical_stabilize.setText(tr("framing.vertical_stabilize"))
        self.chk_vertical_stabilize.setToolTip(tip("framing.vertical_stabilize"))
        self.lbl_vstab_hint.setToolTip(tip("framing.vertical_stabilize"))
        self.refresh_vertical_stabilize_hint()
        self.chk_stationary_lock.setText(tr("framing.stationary_lock"))
        self.chk_stationary_lock.setToolTip(tip("framing.stationary_lock"))
        self.sl_lock_deadzone.set_title(tr("framing.lock_deadzone"))
        self.sl_lock_deadzone.set_tooltip_key("framing.lock_deadzone")
        self.lbl_lock_deadzone_tag.setToolTip(tip("framing.lock_deadzone"))
        self._update_lock_deadzone_tag(self.sl_lock_deadzone.value())

        self.lbl_anchor_mode.setText(tr("framing.anchor_mode"))
        self.lbl_anchor_mode.setToolTip(tip("framing.anchor_mode"))
        self.combo_anchor_mode.setToolTip(tip("framing.anchor_mode"))
        self.combo_anchor_mode.blockSignals(True)
        for i in range(self.combo_anchor_mode.count()):
            data = self.combo_anchor_mode.itemData(i)
            if data == ANCHOR_SMART_CORE:
                self.combo_anchor_mode.setItemText(i, tr("framing.anchor_smart_core"))
                self.combo_anchor_mode.setItemData(
                    i, tip("framing.anchor_smart_core"), Qt.ItemDataRole.ToolTipRole
                )
            elif data == ANCHOR_BBOX_CENTER:
                self.combo_anchor_mode.setItemText(i, tr("framing.anchor_bbox_center"))
                self.combo_anchor_mode.setItemData(
                    i, tip("framing.anchor_bbox_center"), Qt.ItemDataRole.ToolTipRole
                )
        self.combo_anchor_mode.blockSignals(False)

        self.chk_vertical_lock.setText(tr("framing.vertical_lock"))
        self.chk_vertical_lock.setToolTip(tip("framing.vertical_lock"))
        self.lbl_vlock_hint.setText(tr("framing.vlock_hint"))
        self.lbl_vlock_hint.setToolTip(tip("framing.vertical_lock"))

        self.gb_auto_zoom.setTitle(tr("framing.group_auto_zoom"))
        self.chk_auto_zoom.setText(tr("framing.auto_zoom"))
        self.chk_auto_zoom.setToolTip(tip("framing.auto_zoom"))
        self.sl_auto_zoom_target.set_title(tr("framing.auto_zoom_target"))
        self.sl_auto_zoom_target.set_tooltip_key("framing.auto_zoom_target")
        self.sl_auto_zoom_max.set_title(tr("framing.auto_zoom_max"))
        self.sl_auto_zoom_max.set_tooltip_key("framing.auto_zoom_max")
        self.sl_auto_zoom_deadzone.set_title(tr("framing.auto_zoom_deadzone"))
        self.sl_auto_zoom_deadzone.set_tooltip_key("framing.auto_zoom_deadzone")
        self.sl_auto_zoom_damping.set_title(tr("framing.auto_zoom_damping"))
        self.sl_auto_zoom_damping.set_tooltip_key("framing.auto_zoom_damping")

        self.btn_reset_framing.setText(tr("framing.reset"))

        # --- Color Tab ---
        self.combo_color_profile.blockSignals(True)
        if self.combo_color_profile.count() > 0:
            self.combo_color_profile.setItemText(0, tr("color.profile_placeholder"))
        self.combo_color_profile.blockSignals(False)
        self.combo_color_profile.setToolTip(tip("color.profile_select"))
        self.btn_save_color_profile.setText(tr("color.profile_save"))
        self.btn_save_color_profile.setToolTip(tip("color.profile_save"))
        self.btn_delete_color_profile.setText(tr("color.profile_delete"))
        self.btn_delete_color_profile.setToolTip(tip("color.profile_delete"))

        self.color_scope.retranslate_ui()
        self.btn_wb_eyedropper.setText(tr("color.wb_short"))
        self.btn_wb_eyedropper.setToolTip(tip("color.wb_eyedropper"))
        self.combo_wb_patch.setToolTip(tip("preview.wb_patch"))
        self.combo_wb_patch.blockSignals(True)
        for i in range(self.combo_wb_patch.count()):
            sz = int(self.combo_wb_patch.itemData(i) or 3)
            self.combo_wb_patch.setItemText(
                i, tr("preview.wb_patch_5" if sz >= 5 else "preview.wb_patch_3")
            )
        self.combo_wb_patch.blockSignals(False)
        self.btn_color_compare.setText(tr("color.compare_short"))
        self.btn_color_compare.setToolTip(tip("color.compare"))
        self.btn_reset_color.setText(tr("color.reset_short"))
        self.btn_reset_color.setToolTip(tip("color.reset"))

        self.btn_color_sub_basic.setText(tr("color.sub_basic"))
        self.btn_color_sub_slice.setText(tr("color.sub_slice"))
        self.btn_color_sub_lut.setText(tr("color.sub_lut"))

        self.gb_wb.setTitle(tr("color.group_wb"))
        self.sl_temp.set_title(tr("color.temp"))
        self.sl_temp.set_tooltip_key("color.temp")
        self.sl_tint.set_title(tr("color.tint"))
        self.sl_tint.set_tooltip_key("color.tint")

        self.gb_tone.setTitle(tr("color.group_tone"))
        self.sl_exposure.set_title(tr("color.exposure"))
        self.sl_exposure.set_tooltip_key("color.exposure")
        self.sl_contrast.set_title(tr("color.contrast"))
        self.sl_contrast.set_tooltip_key("color.contrast")
        self.sl_highlights.set_title(tr("color.highlights"))
        self.sl_highlights.set_tooltip_key("color.highlights")
        self.sl_shadows.set_title(tr("color.shadows"))
        self.sl_shadows.set_tooltip_key("color.shadows")
        self.sl_whites.set_title(tr("color.whites"))
        self.sl_whites.set_tooltip_key("color.whites")
        self.sl_blacks.set_title(tr("color.blacks"))
        self.sl_blacks.set_tooltip_key("color.blacks")
        self.sl_vibrance.set_title(tr("color.vibrance"))
        self.sl_vibrance.set_tooltip_key("color.vibrance")
        self.sl_saturation.set_title(tr("color.saturation"))
        self.sl_saturation.set_tooltip_key("color.saturation")

        self.gb_slices.setTitle(tr("color.group_slices"))
        self.gb_slices.setToolTip(tip("color.slice_panel"))
        self._refresh_slice_buttons()
        self.sl_slice_hue.set_title(tr("color.slice_hue"))
        self.sl_slice_hue.set_tooltip_key("color.slice_hue")
        self.sl_slice_sat.set_title(tr("color.slice_sat"))
        self.sl_slice_sat.set_tooltip_key("color.slice_sat")
        self.sl_slice_lum.set_title(tr("color.slice_lum"))
        self.sl_slice_lum.set_tooltip_key("color.slice_lum")
        self.btn_reset_slice.setText(tr("color.reset_slice"))
        self.btn_reset_all_slices.setText(tr("color.reset_all_slices"))

        self.gb_lut.setTitle(tr("color.group_lut"))
        self.gb_lut.setToolTip(tip("color.lut_panel"))
        self.btn_load_lut.setText(tr("color.lut_load"))
        self.btn_load_lut.setToolTip(tip("color.lut_panel"))
        self.btn_clear_lut.setText(tr("color.lut_clear"))
        self.sl_lut_intensity.set_title(tr("color.lut_intensity"))
        self.sl_lut_intensity.set_tooltip_key("color.lut_intensity")
        self.lbl_lut_hint.setText(tr("color.lut_hint"))
        self._refresh_lut_info()

        # --- Watermark Tab ---
        self.chk_wm_enabled.setText(tr("wm.enable"))
        self.chk_wm_enabled.setToolTip(tip("wm.enable"))
        self.gb_logo.setTitle(tr("wm.group_logo"))
        self.btn_load_png.setText(tr("wm.load_png"))
        self.btn_load_png.setToolTip(tip("wm.logo"))
        self.btn_clear_png.setText(tr("wm.clear"))
        if not self._image_path:
            self.lbl_png_path.setText(tr("wm.no_png"))
        self.lbl_png_path.setToolTip(tip("wm.logo"))
        self.sl_wm_scale.set_title(tr("wm.logo_scale"))
        self.sl_wm_scale.set_tooltip_key("wm.logo_scale")

        self.gb_txt.setTitle(tr("wm.group_text"))
        self.edit_wm_text.setPlaceholderText(tr("wm.text_placeholder"))
        self.edit_wm_text.setToolTip(tip("wm.text"))
        self.lbl_wm_font.setText(tr("wm.font_label"))
        self.lbl_wm_font.setToolTip(tip("wm.font"))
        self.combo_wm_font.setToolTip(tip("wm.font"))
        if self.combo_wm_font.count() > 0:
            self.combo_wm_font.setItemText(0, tr("wm.font_default"))
        self.btn_import_font.setText(tr("wm.import_font"))
        self.btn_import_font.setToolTip(tip("wm.import_font"))
        self.btn_wm_color.setText(tr("wm.text_color"))
        self.btn_wm_color.setToolTip(tip("wm.text_color"))
        self.chk_wm_shadow.setText(tr("wm.drop_shadow"))
        self.chk_wm_shadow.setToolTip(tip("wm.drop_shadow"))
        self.sl_wm_text_size.set_title(tr("wm.text_size"))
        self.sl_wm_text_size.set_tooltip_key("wm.text_size")

        self.gb_pos.setTitle(tr("wm.group_pos"))
        self.sl_wm_opacity.set_title(tr("wm.opacity"))
        self.sl_wm_opacity.set_tooltip_key("wm.opacity")
        pos_tip = tip("wm.position")
        self.btn_wm_center_x.setText(tr("wm.align_center_x"))
        self.btn_wm_center_x.setToolTip(tip("wm.align_center_x"))
        self.btn_wm_bottom_center.setText(tr("wm.align_bottom_center"))
        self.btn_wm_bottom_center.setToolTip(tip("wm.align_bottom_center"))
        self.lbl_wm_x.setText(tr("wm.pos_x"))
        self.lbl_wm_y.setText(tr("wm.pos_y"))
        self.spin_wm_x.setToolTip(pos_tip)
        self.spin_wm_y.setToolTip(pos_tip)
        self.lbl_wm_pos.setToolTip(pos_tip)
        self._update_wm_pos_label()

        # --- Export Tab ---
        self.gb_smart_rec.setTitle(tr("export.group_smart_rec"))
        self.gb_smart_rec.setToolTip(tip("export.smart_rec"))
        self.chk_auto_apply_rec.setText(tr("export.rec_auto_apply"))
        self.chk_auto_apply_rec.setToolTip(tip("export.rec_auto_apply"))
        self.btn_reapply_rec.setText(tr("export.rec_reapply"))
        self.btn_reapply_rec.setToolTip(tip("export.rec_reapply"))

        self.gb_quick.setTitle(tr("export.group_quick"))
        for key, btn in self._quick_preset_buttons.items():
            btn.setText(tr(f"export.preset_{key}"))
            btn.setToolTip(tip(f"export.preset_{key}"))

        self.gb_codec.setTitle(tr("export.group_codec"))
        self.gb_codec.setToolTip(tip("export.codec"))
        self.combo_codec.setToolTip(tip("export.codec"))
        self.combo_codec.blockSignals(True)
        for i in range(self.combo_codec.count()):
            raw = self.combo_codec.itemData(i)
            try:
                codec = ExportCodec(str(raw))
                self.combo_codec.setItemText(i, self._codec_display_label(codec))
                self.combo_codec.setItemData(
                    i, tip(_CODEC_TIP_KEYS.get(codec, "export.codec")), Qt.ItemDataRole.ToolTipRole
                )
            except Exception:
                pass
        self.combo_codec.blockSignals(False)

        self.gb_rc.setTitle(tr("export.group_rc"))
        self.lbl_mezzanine_note.setText(tr("export.mezzanine_note"))
        self.combo_rate_control.setToolTip(tip("export.rate_control"))
        rc_labels = {
            RateControlMode.AUTO_MATCH_SOURCE.value: ("export.rc_auto_match", "export.rc_auto_match"),
            RateControlMode.CUSTOM_VBR.value: ("export.rc_custom_vbr", "export.rc_custom_vbr"),
            RateControlMode.CONSTANT_QUALITY.value: (
                "export.rc_constant_quality",
                "export.rc_constant_quality",
            ),
        }
        self.combo_rate_control.blockSignals(True)
        for i in range(self.combo_rate_control.count()):
            val = str(self.combo_rate_control.itemData(i))
            if val in rc_labels:
                lbl_k, tip_k = rc_labels[val]
                self.combo_rate_control.setItemText(i, tr(lbl_k))
                self.combo_rate_control.setItemData(i, tip(tip_k), Qt.ItemDataRole.ToolTipRole)
        self.combo_rate_control.blockSignals(False)

        self.combo_auto_match.setToolTip(tip("export.auto_match_strategy"))
        self.lbl_auto_match_detail.setToolTip(tip("export.auto_match_strategy"))
        am_labels = {
            AutoMatchStrategy.SMART_CROP_SCALED.value: (
                "export.am_smart_crop",
                "export.am_smart_crop",
            ),
            AutoMatchStrategy.MATCH_SOURCE.value: (
                "export.am_match_source",
                "export.am_match_source",
            ),
        }
        self.combo_auto_match.blockSignals(True)
        for i in range(self.combo_auto_match.count()):
            val = str(self.combo_auto_match.itemData(i))
            if val in am_labels:
                lbl_k, tip_k = am_labels[val]
                self.combo_auto_match.setItemText(i, tr(lbl_k))
                self.combo_auto_match.setItemData(i, tip(tip_k), Qt.ItemDataRole.ToolTipRole)
        self.combo_auto_match.blockSignals(False)

        self.sl_target_bitrate.set_title(tr("export.target_bitrate"))
        self.sl_target_bitrate.set_tooltip_key("export.target_bitrate")
        self.lbl_vbr_detail.setToolTip(tip("export.target_bitrate"))

        cq_tip = tip("export.cq_value")
        self.combo_cq_tier.setToolTip(cq_tip)
        cq_labels = {
            CQTier.NEAR_LOSSLESS.value: "export.cq_near_lossless",
            CQTier.HIGH.value: "export.cq_high",
            CQTier.BALANCED.value: "export.cq_balanced",
            CQTier.CUSTOM.value: "export.cq_custom",
        }
        self.combo_cq_tier.blockSignals(True)
        for i in range(self.combo_cq_tier.count()):
            val = str(self.combo_cq_tier.itemData(i))
            if val in cq_labels:
                self.combo_cq_tier.setItemText(i, tr(cq_labels[val]))
                self.combo_cq_tier.setItemData(i, cq_tip, Qt.ItemDataRole.ToolTipRole)
        self.combo_cq_tier.blockSignals(False)
        self.lbl_cq_value.setText(tr("export.cq_value_label"))
        self.lbl_cq_value.setToolTip(cq_tip)
        self.spin_cq_custom.setToolTip(cq_tip)
        self.lbl_cq_note.setText(tr("export.cq_note"))
        self.lbl_cq_note.setToolTip(cq_tip)

        self.gb_fid.setTitle(tr("export.group_fidelity"))
        self.chk_preserve_color.setText(tr("export.preserve_color"))
        self.chk_preserve_color.setToolTip(tip("export.preserve_color"))
        self.lbl_color_meta.setToolTip(tip("export.preserve_color"))
        self.chk_copy_audio.setText(tr("export.copy_audio"))
        self.chk_copy_audio.setToolTip(tip("export.copy_audio"))
        self.lbl_audio_meta.setToolTip(tip("export.copy_audio"))

        self.gb_export_mode.setTitle(tr("export.group_mode"))
        self.gb_export_mode.setToolTip(tip("export.mode"))
        self.combo_export_mode.setToolTip(tip("export.mode"))
        mode_map = {
            ExportMode.MERGE.value: ("export.mode_merge", "export.mode_merge"),
            ExportMode.BATCH_SPLIT.value: ("export.mode_batch", "export.mode_batch"),
        }
        self.combo_export_mode.blockSignals(True)
        for i in range(self.combo_export_mode.count()):
            val = str(self.combo_export_mode.itemData(i))
            if val in mode_map:
                lbl_k, tip_k = mode_map[val]
                self.combo_export_mode.setItemText(i, tr(lbl_k))
                self.combo_export_mode.setItemData(i, tip(tip_k), Qt.ItemDataRole.ToolTipRole)
        self.combo_export_mode.blockSignals(False)
        self.lbl_export_filename_preview_title.setText(tr("export.filename_preview_label"))
        self.lbl_export_filename_preview.setToolTip(tip("export.filename_preview"))

        self.gb_est.setTitle(tr("export.group_est"))
        self.gb_last_export.setTitle(tr("export.group_last_export"))
        self.btn_export_open_folder.setText(tr("export.open_output_folder_btn"))
        self.btn_export_open_folder.setToolTip(tip("export.open_output_folder"))
        self._refresh_smart_rec_card()
        self._refresh_export_ui()
