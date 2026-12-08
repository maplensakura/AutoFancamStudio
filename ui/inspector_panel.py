"""Right Inspector Panel with Framing, Color, and Watermark tabs."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.color_grade import ColorGradeParams
from core.transform import (
    ANCHOR_BBOX_CENTER,
    ANCHOR_SMART_CORE,
    TrajectoryStabilizationConfig,
)
from core.watermark import WatermarkConfig


class PrecisionSliderRow(QWidget):
    """Synchronized label + horizontal QSlider + QDoubleSpinBox with double-click reset."""

    value_changed = Signal(float)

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

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(3)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self.lbl = QLabel(title)
        self.lbl.setToolTip("Double-click to reset to default")
        self.lbl.mouseDoubleClickEvent = lambda _e: self.set_value(self.default, emit=True)  # type: ignore[method-assign]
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
        self.spin.valueChanged.connect(self._on_spin_changed)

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
    """Tabbed right inspector: Framing | Color | Watermark."""

    framing_changed = Signal()
    smoothing_changed = Signal()
    color_changed = Signal()
    watermark_changed = Signal()
    eyedropper_toggled = Signal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("InspectorPanel")
        self.setMinimumWidth(330)
        self.setMaximumWidth(390)
        self._text_color: tuple[int, int, int] = (255, 255, 255)
        self._image_path: str | None = None
        self._wm_position: str = "bottom-right"
        self._wm_custom_x: float = 0.5
        self._wm_custom_y: float = 0.9

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs)

        self.tabs.addTab(self._wrap_scroll(self._build_framing_tab()), "Framing")
        self.tabs.addTab(self._wrap_scroll(self._build_color_tab()), "Color")
        self.tabs.addTab(self._wrap_scroll(self._build_watermark_tab()), "Watermark")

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

        gb_cam = QGroupBox("Reframe & Composition")
        cl = QVBoxLayout(gb_cam)
        self.sl_zoom = PrecisionSliderRow("Zoom", 1.00, 3.00, 1.00, step=0.01, decimals=2, suffix="x")
        self.sl_rotate = PrecisionSliderRow("Rotation", -15.0, 15.0, 0.0, step=0.1, decimals=1, suffix="°")
        self.sl_headroom_y = PrecisionSliderRow("Headroom / Vertical", -0.40, 0.40, 0.08, step=0.01, decimals=2)
        self.sl_headroom_y.setToolTip(
            "Vertical framing offset. When Vertical Lock is ON, default 0.08 keeps head near top 20% (15%-25%)."
        )
        self.sl_headroom_x = PrecisionSliderRow("Horizontal Offset", -0.40, 0.40, 0.00, step=0.01, decimals=2)
        for s in (self.sl_zoom, self.sl_rotate, self.sl_headroom_y, self.sl_headroom_x):
            s.value_changed.connect(lambda _v: self.framing_changed.emit())
            cl.addWidget(s)
        lay.addWidget(gb_cam)

        gb_sm = QGroupBox("Camera Smoothing (One-Euro + Micro-Deadzone)")
        sl = QVBoxLayout(gb_sm)
        self.sl_smooth_cutoff = PrecisionSliderRow(
            "Smoothness (Cutoff Hz)", 0.10, 3.00, 0.45, step=0.05, decimals=2, suffix=" Hz"
        )
        self.sl_deadzone = PrecisionSliderRow(
            "One-Euro Micro-Deadzone (%)", 0.0, 8.0, 1.8, step=0.1, decimals=1, suffix="%"
        )
        self.sl_deadzone.setToolTip(
            "v1 per-frame micro-deadzone for One-Euro filter (separate from Stationary Lock Deadzone Width below)."
        )
        self.sl_smooth_cutoff.value_changed.connect(lambda _v: self.smoothing_changed.emit())
        self.sl_deadzone.value_changed.connect(lambda _v: self.smoothing_changed.emit())
        sl.addWidget(self.sl_smooth_cutoff)
        sl.addWidget(self.sl_deadzone)
        lay.addWidget(gb_sm)

        gb_lock = QGroupBox("Stationary Lock & Y-Damping")
        ll = QVBoxLayout(gb_lock)
        self.chk_stationary_lock = QCheckBox("Stationary Lock (Anti-Sway / Tripod Mode)")
        self.chk_stationary_lock.setChecked(False)
        self.chk_stationary_lock.setToolTip(
            "Offline dual-state lookahead lock: holds camera rock-steady during in-place movement "
            "and smoothly transitions with an S-curve when the subject moves."
        )
        self.chk_stationary_lock.toggled.connect(self._on_stabilization_toggled)
        ll.addWidget(self.chk_stationary_lock)

        self.sl_lock_deadzone = PrecisionSliderRow(
            "Lock Deadzone Width (% Crop)", 4.0, 20.0, 10.0, step=0.5, decimals=1, suffix="%"
        )
        self.sl_lock_deadzone.setToolTip(
            "Horizontal deadzone width (% of crop width) for Stationary Lock: Tight (4-8%), Normal (9-13%), Tripod (14-20%)."
        )
        self.sl_lock_deadzone.value_changed.connect(self._on_lock_deadzone_changed)
        ll.addWidget(self.sl_lock_deadzone)

        self.lbl_lock_deadzone_tag = QLabel()
        self.lbl_lock_deadzone_tag.setObjectName("MutedLabel")
        self.lbl_lock_deadzone_tag.setWordWrap(True)
        ll.addWidget(self.lbl_lock_deadzone_tag)

        anchor_row = QHBoxLayout()
        anchor_row.setContentsMargins(0, 2, 0, 2)
        self.lbl_anchor_mode = QLabel("Anchor Mode:")
        self.combo_anchor_mode = QComboBox()
        self.combo_anchor_mode.addItem("Smart Core (Anti-Arm-Sway)", ANCHOR_SMART_CORE)
        self.combo_anchor_mode.addItem("Standard BBox Center", ANCHOR_BBOX_CENTER)
        self.combo_anchor_mode.setToolTip(
            "Smart Core uses width-clamped rolling-median torso anchoring so waving arms do not pull the camera."
        )
        self.combo_anchor_mode.currentIndexChanged.connect(lambda _i: self.smoothing_changed.emit())
        anchor_row.addWidget(self.lbl_anchor_mode)
        anchor_row.addWidget(self.combo_anchor_mode, 1)
        ll.addLayout(anchor_row)

        self.chk_vertical_lock = QCheckBox("Vertical Lock / Heavy Y-Damping")
        self.chk_vertical_lock.setChecked(False)
        self.chk_vertical_lock.setToolTip(
            "Heavily damps vertical bounce/jump jitter and anchors head near top 15%-25%. "
            "Adjust vertical framing using the Headroom / Vertical slider above."
        )
        self.chk_vertical_lock.toggled.connect(self._on_stabilization_toggled)
        ll.addWidget(self.chk_vertical_lock)

        self.lbl_vlock_hint = QLabel("Headroom uses 'Headroom / Vertical' above (0.08 ≈ 20% top).")
        self.lbl_vlock_hint.setObjectName("MutedLabel")
        self.lbl_vlock_hint.setWordWrap(True)
        ll.addWidget(self.lbl_vlock_hint)

        self._update_lock_deadzone_tag(10.0)
        self._sync_stabilization_enabled()
        lay.addWidget(gb_lock)

        btn_reset = QPushButton("Reset Framing")
        btn_reset.clicked.connect(self.reset_framing)
        lay.addWidget(btn_reset)
        lay.addStretch(1)
        return w

    def _build_color_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        self.btn_wb_eyedropper = QPushButton("White Balance Eyedropper (Click Neutral)")
        self.btn_wb_eyedropper.setCheckable(True)
        self.btn_wb_eyedropper.toggled.connect(self.eyedropper_toggled)
        lay.addWidget(self.btn_wb_eyedropper)

        gb_wb = QGroupBox("White Balance")
        wbl = QVBoxLayout(gb_wb)
        self.sl_temp = PrecisionSliderRow("Temperature", -100.0, 100.0, 0.0, step=0.5, decimals=1)
        self.sl_tint = PrecisionSliderRow("Tint", -100.0, 100.0, 0.0, step=0.5, decimals=1)
        for s in (self.sl_temp, self.sl_tint):
            s.value_changed.connect(lambda _v: self.color_changed.emit())
            wbl.addWidget(s)
        lay.addWidget(gb_wb)

        gb_tone = QGroupBox("Tone & Color")
        tl = QVBoxLayout(gb_tone)
        self.sl_exposure = PrecisionSliderRow("Exposure (EV)", -3.0, 3.0, 0.0, step=0.05, decimals=2, suffix=" EV")
        self.sl_contrast = PrecisionSliderRow("Contrast", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        self.sl_highlights = PrecisionSliderRow("Highlights", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        self.sl_shadows = PrecisionSliderRow("Shadows", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        self.sl_saturation = PrecisionSliderRow("Saturation", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        self.sl_vibrance = PrecisionSliderRow("Vibrance", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        for s in (
            self.sl_exposure,
            self.sl_contrast,
            self.sl_highlights,
            self.sl_shadows,
            self.sl_saturation,
            self.sl_vibrance,
        ):
            s.value_changed.connect(lambda _v: self.color_changed.emit())
            tl.addWidget(s)
        lay.addWidget(gb_tone)

        btn_reset = QPushButton("Reset Color")
        btn_reset.clicked.connect(self.reset_color)
        lay.addWidget(btn_reset)
        lay.addStretch(1)
        return w

    def _build_watermark_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        self.chk_wm_enabled = QCheckBox("Enable Watermark Overlay")
        self.chk_wm_enabled.toggled.connect(lambda _c: self.watermark_changed.emit())
        lay.addWidget(self.chk_wm_enabled)

        gb_logo = QGroupBox("PNG Logo (Alpha Supported)")
        ll = QVBoxLayout(gb_logo)
        btn_row = QHBoxLayout()
        btn_load = QPushButton("Load PNG Logo...")
        btn_load.clicked.connect(self._on_load_png)
        btn_clear = QPushButton("Clear")
        btn_clear.clicked.connect(self._on_clear_png)
        btn_row.addWidget(btn_load, 1)
        btn_row.addWidget(btn_clear)
        ll.addLayout(btn_row)
        self.lbl_png_path = QLabel("No PNG loaded")
        self.lbl_png_path.setObjectName("MutedLabel")
        self.lbl_png_path.setWordWrap(True)
        ll.addWidget(self.lbl_png_path)
        self.sl_wm_scale = PrecisionSliderRow("Logo Scale", 0.03, 0.50, 0.15, step=0.01, decimals=2)
        self.sl_wm_scale.value_changed.connect(lambda _v: self.watermark_changed.emit())
        ll.addWidget(self.sl_wm_scale)
        lay.addWidget(gb_logo)

        gb_txt = QGroupBox("Custom Text")
        txl = QVBoxLayout(gb_txt)
        self.edit_wm_text = QLineEdit()
        self.edit_wm_text.setPlaceholderText("e.g. @SakuraFancam")
        self.edit_wm_text.textChanged.connect(self._on_text_changed)
        txl.addWidget(self.edit_wm_text)

        color_row = QHBoxLayout()
        self.btn_wm_color = QPushButton("Text Color")
        self.btn_wm_color.clicked.connect(self._on_pick_text_color)
        self.chk_wm_shadow = QCheckBox("Drop Shadow")
        self.chk_wm_shadow.setChecked(True)
        self.chk_wm_shadow.toggled.connect(lambda _c: self.watermark_changed.emit())
        color_row.addWidget(self.btn_wm_color)
        color_row.addWidget(self.chk_wm_shadow)
        txl.addLayout(color_row)

        self.sl_wm_text_size = PrecisionSliderRow("Text Size", 0.015, 0.100, 0.035, step=0.005, decimals=3)
        self.sl_wm_text_size.value_changed.connect(lambda _v: self.watermark_changed.emit())
        txl.addWidget(self.sl_wm_text_size)
        lay.addWidget(gb_txt)

        gb_pos = QGroupBox("Opacity & Quick Position")
        pl = QVBoxLayout(gb_pos)
        self.sl_wm_opacity = PrecisionSliderRow("Opacity", 0.0, 1.0, 0.85, step=0.05, decimals=2)
        self.sl_wm_opacity.value_changed.connect(lambda _v: self.watermark_changed.emit())
        pl.addWidget(self.sl_wm_opacity)

        grid = QGridLayout()
        corners = [
            ("Top-Left", "top-left", 0, 0),
            ("Top-Right", "top-right", 0, 1),
            ("Bottom-Left", "bottom-left", 1, 0),
            ("Bottom-Right", "bottom-right", 1, 1),
        ]
        for label, pos_key, r, c in corners:
            btn = QPushButton(label)
            btn.clicked.connect(lambda _chk=False, k=pos_key: self._set_wm_corner(k))
            grid.addWidget(btn, r, c)
        pl.addLayout(grid)

        self.lbl_wm_pos = QLabel("Position: bottom-right (drag on preview for custom)")
        self.lbl_wm_pos.setObjectName("MutedLabel")
        self.lbl_wm_pos.setWordWrap(True)
        pl.addWidget(self.lbl_wm_pos)
        lay.addWidget(gb_pos)

        lay.addStretch(1)
        return w

    def _on_text_changed(self, text: str) -> None:
        if text.strip() and not self.chk_wm_enabled.isChecked():
            self.chk_wm_enabled.blockSignals(True)
            self.chk_wm_enabled.setChecked(True)
            self.chk_wm_enabled.blockSignals(False)
        self.watermark_changed.emit()

    def _on_load_png(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Watermark PNG", "", "PNG Images (*.png);;All Images (*.png *.webp)"
        )
        if not path:
            return
        self._image_path = path
        self.lbl_png_path.setText(Path(path).name)
        self.chk_wm_enabled.setChecked(True)
        self.watermark_changed.emit()

    def _on_clear_png(self) -> None:
        self._image_path = None
        self.lbl_png_path.setText("No PNG loaded")
        self.watermark_changed.emit()

    def _on_pick_text_color(self) -> None:
        r, g, b = self._text_color
        col = QColorDialog.getColor(QColor(r, g, b), self, "Select Watermark Text Color")
        if col.isValid():
            self._text_color = (col.red(), col.green(), col.blue())
            self.watermark_changed.emit()

    def _set_wm_corner(self, corner: str) -> None:
        self._wm_position = corner
        self.lbl_wm_pos.setText(f"Position: {corner} (drag on preview for custom)")
        self.watermark_changed.emit()

    def set_custom_watermark_pos(self, nx: float, ny: float) -> None:
        self._wm_position = "custom"
        self._wm_custom_x = max(0.0, min(1.0, float(nx)))
        self._wm_custom_y = max(0.0, min(1.0, float(ny)))
        self.lbl_wm_pos.setText(
            f"Position: custom ({self._wm_custom_x:.2f}, {self._wm_custom_y:.2f})"
        )
        self.watermark_changed.emit()

    def set_eyedropper_checked(self, active: bool) -> None:
        if self.btn_wb_eyedropper.isChecked() != active:
            self.btn_wb_eyedropper.blockSignals(True)
            self.btn_wb_eyedropper.setChecked(active)
            self.btn_wb_eyedropper.blockSignals(False)

    def _update_lock_deadzone_tag(self, pct: float) -> None:
        if pct <= 8.0:
            zone = "Tight"
        elif pct <= 13.5:
            zone = "Normal"
        else:
            zone = "Tripod"
        self.lbl_lock_deadzone_tag.setText(
            f"Mode: {zone} ({pct:.1f}%)  [Tight 4–8% · Normal 9–13% · Tripod 14–20%]"
        )

    def _sync_stabilization_enabled(self) -> None:
        lock_on = self.chk_stationary_lock.isChecked()
        vlock_on = self.chk_vertical_lock.isChecked()
        self.sl_lock_deadzone.setEnabled(lock_on)
        self.lbl_lock_deadzone_tag.setEnabled(lock_on)
        self.lbl_anchor_mode.setEnabled(lock_on or vlock_on)
        self.combo_anchor_mode.setEnabled(lock_on or vlock_on)
        self.lbl_vlock_hint.setEnabled(vlock_on)

    def _on_stabilization_toggled(self, _checked: bool) -> None:
        self._sync_stabilization_enabled()
        self.smoothing_changed.emit()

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
        )

    def set_stabilization_config(
        self, cfg: TrajectoryStabilizationConfig, emit: bool = False
    ) -> None:
        self.chk_stationary_lock.blockSignals(True)
        self.chk_vertical_lock.blockSignals(True)
        self.combo_anchor_mode.blockSignals(True)

        self.chk_stationary_lock.setChecked(bool(cfg.stationary_lock))
        dz_pct = max(4.0, min(20.0, float(cfg.deadzone_width_ratio) * 100.0))
        self.sl_lock_deadzone.set_value(dz_pct, emit=False)
        self._update_lock_deadzone_tag(dz_pct)
        idx = self.combo_anchor_mode.findData(cfg.anchor_mode)
        self.combo_anchor_mode.setCurrentIndex(idx if idx >= 0 else 0)
        self.chk_vertical_lock.setChecked(bool(cfg.vertical_lock))

        self.chk_stationary_lock.blockSignals(False)
        self.chk_vertical_lock.blockSignals(False)
        self.combo_anchor_mode.blockSignals(False)
        self._sync_stabilization_enabled()
        if emit:
            self.smoothing_changed.emit()

    def reset_framing(self) -> None:
        self.sl_zoom.set_value(1.00, emit=False)
        self.sl_rotate.set_value(0.0, emit=False)
        self.sl_headroom_y.set_value(0.08, emit=False)
        self.sl_headroom_x.set_value(0.00, emit=False)
        self.sl_smooth_cutoff.set_value(0.45, emit=False)
        self.sl_deadzone.set_value(1.8, emit=False)
        self.set_stabilization_config(TrajectoryStabilizationConfig(), emit=False)
        self.framing_changed.emit()
        self.smoothing_changed.emit()

    def reset_color(self) -> None:
        for sl in (
            self.sl_temp,
            self.sl_tint,
            self.sl_exposure,
            self.sl_contrast,
            self.sl_highlights,
            self.sl_shadows,
            self.sl_saturation,
            self.sl_vibrance,
        ):
            sl.set_value(0.0, emit=False)
        self.color_changed.emit()

    def set_white_balance(self, temperature: float, tint: float) -> None:
        self.sl_temp.set_value(temperature, emit=False)
        self.sl_tint.set_value(tint, emit=False)
        self.color_changed.emit()

    def get_color_params(self) -> ColorGradeParams:
        return ColorGradeParams(
            temperature=self.sl_temp.value(),
            tint=self.sl_tint.value(),
            exposure=self.sl_exposure.value(),
            contrast=self.sl_contrast.value(),
            highlights=self.sl_highlights.value(),
            shadows=self.sl_shadows.value(),
            saturation=self.sl_saturation.value(),
            vibrance=self.sl_vibrance.value(),
        )

    def set_color_params(self, p: ColorGradeParams) -> None:
        self.sl_temp.set_value(p.temperature, emit=False)
        self.sl_tint.set_value(p.tint, emit=False)
        self.sl_exposure.set_value(p.exposure, emit=False)
        self.sl_contrast.set_value(p.contrast, emit=False)
        self.sl_highlights.set_value(p.highlights, emit=False)
        self.sl_shadows.set_value(p.shadows, emit=False)
        self.sl_saturation.set_value(p.saturation, emit=False)
        self.sl_vibrance.set_value(p.vibrance, emit=False)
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
        self.lbl_png_path.setText(Path(cfg.image_path).name if cfg.image_path else "No PNG loaded")
        self.sl_wm_scale.set_value(cfg.image_scale, emit=False)
        self.edit_wm_text.setText(cfg.text)
        self.sl_wm_text_size.set_value(cfg.font_size_ratio, emit=False)
        self._text_color = tuple(int(c) for c in cfg.text_color)  # type: ignore[assignment]
        self.chk_wm_shadow.setChecked(cfg.shadow_enabled)
        self.sl_wm_opacity.set_value(cfg.opacity, emit=False)
        self._wm_position = cfg.position
        self._wm_custom_x = cfg.custom_x
        self._wm_custom_y = cfg.custom_y
        if cfg.position == "custom":
            self.lbl_wm_pos.setText(f"Position: custom ({cfg.custom_x:.2f}, {cfg.custom_y:.2f})")
        else:
            self.lbl_wm_pos.setText(f"Position: {cfg.position} (drag on preview for custom)")

        self.chk_wm_enabled.blockSignals(False)
        self.edit_wm_text.blockSignals(False)
        self.chk_wm_shadow.blockSignals(False)
        self.watermark_changed.emit()
