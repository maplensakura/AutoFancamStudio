"""Right Inspector Panel with Framing, Color, Watermark, and Export tabs."""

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
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.color_grade import ColorGradeParams
from core.exporter import (
    CQ_TIER_VALUES,
    QUICK_EXPORT_PRESETS,
    AutoMatchStrategy,
    CQTier,
    ExportCodec,
    ExportConfig,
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
    TrajectoryStabilizationConfig,
)
from core.video_io import VideoMetadata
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
    """Tabbed right inspector: Framing | Color | Watermark | Export."""

    framing_changed = Signal()
    smoothing_changed = Signal()
    color_changed = Signal()
    watermark_changed = Signal()
    eyedropper_toggled = Signal(bool)
    export_changed = Signal()
    export_resolution_requested = Signal(str, int, int)  # aspect, width, height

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
        self._export_video_meta: VideoMetadata | None = None
        self._export_out_w: int = 1080
        self._export_out_h: int = 1920
        self._encoder_caps: dict[str, bool] | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs)

        self.tabs.addTab(self._wrap_scroll(self._build_framing_tab()), "Framing")
        self.tabs.addTab(self._wrap_scroll(self._build_color_tab()), "Color")
        self.tabs.addTab(self._wrap_scroll(self._build_watermark_tab()), "Watermark")
        self.tabs.addTab(self._wrap_scroll(self._build_export_tab()), "Export")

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

        # 1) One-Click Export Presets
        gb_quick = QGroupBox("One-Click Export Presets")
        ql = QVBoxLayout(gb_quick)
        ql.setSpacing(5)
        for key in ("youtube_4k60_master", "social_media", "editing_mezzanine"):
            spec = QUICK_EXPORT_PRESETS[key]
            btn = QPushButton(spec.label)
            btn.setToolTip(spec.description)
            btn.clicked.connect(lambda _chk=False, k=key: self.apply_quick_export_preset(k))
            ql.addWidget(btn)
        lay.addWidget(gb_quick)

        # 2) Codec & Container
        gb_codec = QGroupBox("Codec & Container")
        cl = QVBoxLayout(gb_codec)
        self.combo_codec = QComboBox()
        for codec in ExportCodec:
            self.combo_codec.addItem(self._codec_display_label(codec), codec.value)
        # Default to HEVC 8-bit to match v1 default
        hevc_idx = self.combo_codec.findData(ExportCodec.HEVC_8BIT.value)
        if hevc_idx >= 0:
            self.combo_codec.setCurrentIndex(hevc_idx)
        self.combo_codec.currentIndexChanged.connect(self._on_export_control_changed)
        cl.addWidget(self.combo_codec)

        self.lbl_codec_hw_note = QLabel("Probing hardware encoders...")
        self.lbl_codec_hw_note.setObjectName("MutedLabel")
        self.lbl_codec_hw_note.setWordWrap(True)
        cl.addWidget(self.lbl_codec_hw_note)
        lay.addWidget(gb_codec)

        # 3) Bitrate / Quality Control
        gb_rc = QGroupBox("Bitrate / Quality Control")
        rl = QVBoxLayout(gb_rc)

        self.lbl_mezzanine_note = QLabel(
            "Bitrate is determined automatically by the selected ProRes / DNxHR profile, resolution, and FPS."
        )
        self.lbl_mezzanine_note.setObjectName("MutedLabel")
        self.lbl_mezzanine_note.setWordWrap(True)
        self.lbl_mezzanine_note.hide()
        rl.addWidget(self.lbl_mezzanine_note)

        self.combo_rate_control = QComboBox()
        self.combo_rate_control.addItem(
            "Auto-Match Source", RateControlMode.AUTO_MATCH_SOURCE.value
        )
        self.combo_rate_control.addItem(
            "Custom Target Bitrate (VBR)", RateControlMode.CUSTOM_VBR.value
        )
        self.combo_rate_control.addItem(
            "Constant Quality (CQ / CRF)", RateControlMode.CONSTANT_QUALITY.value
        )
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
        self.combo_auto_match.addItem(
            "Smart Crop-Scaled (Area + Floor)", AutoMatchStrategy.SMART_CROP_SCALED.value
        )
        self.combo_auto_match.addItem(
            "Match Source (100%)", AutoMatchStrategy.MATCH_SOURCE.value
        )
        self.combo_auto_match.currentIndexChanged.connect(self._on_export_control_changed)
        al.addWidget(self.combo_auto_match)
        self.lbl_auto_match_detail = QLabel("Load a video to inspect source bitrate.")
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
            "Target Bitrate", 10.0, 300.0, 50.0, step=1.0, decimals=0, suffix=" Mbps"
        )
        self.sl_target_bitrate.value_changed.connect(lambda _v: self._on_export_control_changed())
        vl.addWidget(self.sl_target_bitrate)
        self.lbl_vbr_detail = QLabel("VBR: Maxrate 75 Mbps · Bufsize 100 Mbps")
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
        self.combo_cq_tier.addItem("Near-Lossless (15)", CQTier.NEAR_LOSSLESS.value)
        self.combo_cq_tier.addItem("High (18)", CQTier.HIGH.value)
        self.combo_cq_tier.addItem("Balanced (22)", CQTier.BALANCED.value)
        self.combo_cq_tier.addItem("Custom", CQTier.CUSTOM.value)
        self.combo_cq_tier.currentIndexChanged.connect(self._on_cq_tier_changed)
        cql.addWidget(self.combo_cq_tier)

        cq_row = QHBoxLayout()
        cq_row.setContentsMargins(0, 0, 0, 0)
        cq_row.addWidget(QLabel("CQ / CRF Value:"))
        self.spin_cq_custom = QSpinBox()
        self.spin_cq_custom.setRange(1, 51)
        self.spin_cq_custom.setValue(15)
        self.spin_cq_custom.setEnabled(False)
        self.spin_cq_custom.valueChanged.connect(lambda _v: self._on_export_control_changed())
        cq_row.addWidget(self.spin_cq_custom)
        cql.addLayout(cq_row)

        self.lbl_cq_note = QLabel("NVENC uses -rc vbr -cq Q -b:v 0 (unthrottled peak).")
        self.lbl_cq_note.setObjectName("MutedLabel")
        self.lbl_cq_note.setWordWrap(True)
        cql.addWidget(self.lbl_cq_note)
        rl.addWidget(self.w_mode_cq)

        lay.addWidget(gb_rc)

        # 4) Color Metadata & Audio Passthrough
        gb_fid = QGroupBox("Color Metadata & Audio")
        fl = QVBoxLayout(gb_fid)
        self.chk_preserve_color = QCheckBox("Preserve Source Color Metadata")
        self.chk_preserve_color.setChecked(True)
        self.chk_preserve_color.toggled.connect(lambda _c: self._on_export_control_changed())
        fl.addWidget(self.chk_preserve_color)
        self.lbl_color_meta = QLabel("Color: Rec.709 default (load video to inspect)")
        self.lbl_color_meta.setObjectName("MutedLabel")
        self.lbl_color_meta.setWordWrap(True)
        fl.addWidget(self.lbl_color_meta)

        self.chk_copy_audio = QCheckBox("Audio Passthrough (-c:a copy when compatible)")
        self.chk_copy_audio.setChecked(True)
        self.chk_copy_audio.setToolTip(
            "Copies source audio losslessly when container-compatible; falls back to AAC 320k otherwise."
        )
        self.chk_copy_audio.toggled.connect(lambda _c: self._on_export_control_changed())
        fl.addWidget(self.chk_copy_audio)
        self.lbl_audio_meta = QLabel("Audio: No video loaded")
        self.lbl_audio_meta.setObjectName("MutedLabel")
        self.lbl_audio_meta.setWordWrap(True)
        fl.addWidget(self.lbl_audio_meta)
        lay.addWidget(gb_fid)

        # 5) Realtime Bitrate & File Size Estimate
        gb_est = QGroupBox("Estimated Output")
        el = QVBoxLayout(gb_est)
        self.lbl_est_encoder = QLabel("Format: MP4")
        self.lbl_est_encoder.setWordWrap(True)
        self.lbl_est_bitrate = QLabel("Est. Bitrate: -- Mbps")
        self.lbl_est_filesize = QLabel("Est. File Size: -- MB")
        self.lbl_est_note = QLabel("")
        self.lbl_est_note.setObjectName("MutedLabel")
        self.lbl_est_note.setWordWrap(True)
        el.addWidget(self.lbl_est_encoder)
        el.addWidget(self.lbl_est_bitrate)
        el.addWidget(self.lbl_est_filesize)
        el.addWidget(self.lbl_est_note)
        lay.addWidget(gb_est)

        self._refresh_export_ui()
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
        self._refresh_export_ui()
        self.export_changed.emit()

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

    def set_export_context(
        self,
        video_meta: VideoMetadata | None,
        out_w: int,
        out_h: int,
    ) -> None:
        """Sync loaded source video metadata and output resolution for live estimation."""
        self._export_video_meta = video_meta
        self._export_out_w = max(2, int(out_w))
        self._export_out_h = max(2, int(out_h))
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
                hw_note = "Hardware AV1 NVENC confirmed by runtime probe."
            else:
                hw_note = "AV1 defaults to CPU libsvtav1 (AV1 NVENC unavailable on this GPU)."
        elif codec == ExportCodec.HEVC_10BIT:
            if caps is None:
                hw_note = "10-bit main10: prefers hevc_nvenc (p010le) with libx265 fallback."
            elif caps.get("hevc_nvenc_10bit"):
                hw_note = "Active encoder: hevc_nvenc (-profile:v main10 -pix_fmt p010le)."
            else:
                hw_note = "Active encoder: CPU libx265 (-profile:v main10 -pix_fmt yuv420p10le)."
        elif codec == ExportCodec.HEVC_8BIT:
            if caps is None:
                hw_note = "8-bit HEVC: prefers hevc_nvenc with libx265 fallback."
            elif caps.get("hevc_nvenc"):
                hw_note = "Active encoder: hevc_nvenc (GPU hardware accelerated)."
            else:
                hw_note = "Active encoder: CPU libx265."
        elif codec == ExportCodec.H264_8BIT:
            if caps is None:
                hw_note = "8-bit H.264: prefers h264_nvenc with libx264 fallback."
            elif caps.get("h264_nvenc"):
                hw_note = "Active encoder: h264_nvenc (GPU hardware accelerated)."
            else:
                hw_note = "Active encoder: CPU libx264."
        elif codec in (
            ExportCodec.PRORES_422_PROXY,
            ExportCodec.PRORES_422_LT,
            ExportCodec.PRORES_422_STANDARD,
        ):
            hw_note = "Active encoder: prores_ks (CPU, 10-bit 4:2:2 MOV)."
        else:
            pix = "10-bit 4:2:2" if codec == ExportCodec.DNXHR_HQX else "8-bit 4:2:2"
            hw_note = f"Active encoder: dnxhd / DNxHR (CPU, {pix} MOV)."
        self.lbl_codec_hw_note.setText(hw_note)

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
            f"VBR: Target {vbr_mbps:.0f}M · Maxrate {vbr_mbps * 1.5:.1f}M · Bufsize {vbr_mbps * 2.0:.0f}M"
        )

        # Color metadata status
        meta = self._export_video_meta
        if meta is not None:
            c = meta.color
            self.lbl_color_meta.setText(
                f"Detected: {c.colorspace or 'bt709*'} / {c.trc or 'bt709*'} / "
                f"{c.primaries or 'bt709*'} / {c.color_range or 'tv*'}"
            )
        else:
            self.lbl_color_meta.setText("Color: Rec.709 default (load video to inspect)")

        # Audio passthrough status
        ext = codec_container_extension(codec)
        if meta is None:
            self.lbl_audio_meta.setText("Audio: No video loaded")
        elif not meta.has_audio:
            self.lbl_audio_meta.setText("Audio: Source has no audio stream")
        elif not cfg.copy_audio:
            self.lbl_audio_meta.setText("Audio: Disabled (video only)")
        else:
            ac = meta.audio_codec or "unknown"
            if is_audio_copy_compatible(meta.audio_codec, ext):
                self.lbl_audio_meta.setText(f"Audio: {ac} -> Stream Copy (-c:a copy) into {ext}")
            else:
                self.lbl_audio_meta.setText(
                    f"Audio: {ac} incompatible with {ext} -> Fallback AAC 320k"
                )

        # Live bitrate & file size estimate
        fps = (meta.fps if meta and meta.fps > 1e-3 else 30.0)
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
            self.lbl_auto_match_detail.setText(est.note)
        prefix = "~" if est.is_approximate else ""
        self.lbl_est_encoder.setText(
            f"Output: {ext.upper().lstrip('.')} · {self._export_out_w}×{self._export_out_h} @ {fps:.2f}fps"
        )
        self.lbl_est_bitrate.setText(f"Est. Bitrate: {prefix}{est.video_mbps:.1f} Mbps (video)")
        if dur > 0.0:
            self.lbl_est_filesize.setText(
                f"Est. File Size: {prefix}{est.format_size()} ({dur:.1f}s)"
            )
        else:
            self.lbl_est_filesize.setText("Est. File Size: -- (load video to calculate)")
        self.lbl_est_note.setText(est.note)
