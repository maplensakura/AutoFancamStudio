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
from ui.i18n import format_rich_tooltip, tip, tr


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
        self.lbl.setToolTip(format_rich_tooltip(tr("slider.double_click_reset")))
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
        self._wm_corner_buttons: dict[str, QPushButton] = {}
        self._quick_preset_buttons: dict[str, QPushButton] = {}

        self._build_ui()
        self.retranslate_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs)

        self.tabs.addTab(self._wrap_scroll(self._build_framing_tab()), "")
        self.tabs.addTab(self._wrap_scroll(self._build_color_tab()), "")
        self.tabs.addTab(self._wrap_scroll(self._build_watermark_tab()), "")
        self.tabs.addTab(self._wrap_scroll(self._build_export_tab()), "")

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

        self.gb_cam = QGroupBox()
        cl = QVBoxLayout(self.gb_cam)
        self.sl_zoom = PrecisionSliderRow("", 1.00, 3.00, 1.00, step=0.01, decimals=2, suffix="x")
        self.sl_rotate = PrecisionSliderRow("", -15.0, 15.0, 0.0, step=0.1, decimals=1, suffix="°")
        self.sl_headroom_y = PrecisionSliderRow("", -0.40, 0.40, 0.08, step=0.01, decimals=2)
        self.sl_headroom_x = PrecisionSliderRow("", -0.40, 0.40, 0.00, step=0.01, decimals=2)
        for s in (self.sl_zoom, self.sl_rotate, self.sl_headroom_y, self.sl_headroom_x):
            s.value_changed.connect(lambda _v: self.framing_changed.emit())
            cl.addWidget(s)
        lay.addWidget(self.gb_cam)

        self.gb_sm = QGroupBox()
        sl = QVBoxLayout(self.gb_sm)
        self.sl_smooth_cutoff = PrecisionSliderRow(
            "", 0.10, 3.00, 0.45, step=0.05, decimals=2, suffix=" Hz"
        )
        self.sl_deadzone = PrecisionSliderRow(
            "", 0.0, 8.0, 1.8, step=0.1, decimals=1, suffix="%"
        )
        self.sl_smooth_cutoff.value_changed.connect(lambda _v: self.smoothing_changed.emit())
        self.sl_deadzone.value_changed.connect(lambda _v: self.smoothing_changed.emit())
        sl.addWidget(self.sl_smooth_cutoff)
        sl.addWidget(self.sl_deadzone)
        lay.addWidget(self.gb_sm)

        self.gb_lock = QGroupBox()
        ll = QVBoxLayout(self.gb_lock)
        self.chk_stationary_lock = QCheckBox()
        self.chk_stationary_lock.setChecked(False)
        self.chk_stationary_lock.toggled.connect(self._on_stabilization_toggled)
        ll.addWidget(self.chk_stationary_lock)

        self.sl_lock_deadzone = PrecisionSliderRow(
            "", 4.0, 20.0, 10.0, step=0.5, decimals=1, suffix="%"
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
        anchor_row.addWidget(self.combo_anchor_mode, 1)
        ll.addLayout(anchor_row)

        self.chk_vertical_lock = QCheckBox()
        self.chk_vertical_lock.setChecked(False)
        self.chk_vertical_lock.toggled.connect(self._on_stabilization_toggled)
        ll.addWidget(self.chk_vertical_lock)

        self.lbl_vlock_hint = QLabel()
        self.lbl_vlock_hint.setObjectName("MutedLabel")
        self.lbl_vlock_hint.setWordWrap(True)
        ll.addWidget(self.lbl_vlock_hint)

        self._update_lock_deadzone_tag(10.0)
        self._sync_stabilization_enabled()
        lay.addWidget(self.gb_lock)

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

        self.btn_wb_eyedropper = QPushButton()
        self.btn_wb_eyedropper.setCheckable(True)
        self.btn_wb_eyedropper.toggled.connect(self.eyedropper_toggled)
        lay.addWidget(self.btn_wb_eyedropper)

        self.gb_wb = QGroupBox()
        wbl = QVBoxLayout(self.gb_wb)
        self.sl_temp = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=0.5, decimals=1)
        self.sl_tint = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=0.5, decimals=1)
        for s in (self.sl_temp, self.sl_tint):
            s.value_changed.connect(lambda _v: self.color_changed.emit())
            wbl.addWidget(s)
        lay.addWidget(self.gb_wb)

        self.gb_tone = QGroupBox()
        tl = QVBoxLayout(self.gb_tone)
        self.sl_exposure = PrecisionSliderRow("", -3.0, 3.0, 0.0, step=0.05, decimals=2, suffix=" EV")
        self.sl_contrast = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        self.sl_highlights = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        self.sl_shadows = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        self.sl_saturation = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=1.0, decimals=0)
        self.sl_vibrance = PrecisionSliderRow("", -100.0, 100.0, 0.0, step=1.0, decimals=0)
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
        lay.addWidget(self.gb_tone)

        self.btn_reset_color = QPushButton()
        self.btn_reset_color.clicked.connect(self.reset_color)
        lay.addWidget(self.btn_reset_color)
        lay.addStretch(1)
        return w

    def _build_watermark_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        self.chk_wm_enabled = QCheckBox()
        self.chk_wm_enabled.toggled.connect(lambda _c: self.watermark_changed.emit())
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

        color_row = QHBoxLayout()
        self.btn_wm_color = QPushButton()
        self.btn_wm_color.clicked.connect(self._on_pick_text_color)
        self.chk_wm_shadow = QCheckBox()
        self.chk_wm_shadow.setChecked(True)
        self.chk_wm_shadow.toggled.connect(lambda _c: self.watermark_changed.emit())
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

        grid = QGridLayout()
        corners = [
            ("top-left", 0, 0),
            ("top-right", 0, 1),
            ("bottom-left", 1, 0),
            ("bottom-right", 1, 1),
        ]
        for pos_key, r, c in corners:
            btn = QPushButton()
            btn.clicked.connect(lambda _chk=False, k=pos_key: self._set_wm_corner(k))
            self._wm_corner_buttons[pos_key] = btn
            grid.addWidget(btn, r, c)
        pl.addLayout(grid)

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

        # 1) One-Click Export Presets
        self.gb_quick = QGroupBox()
        ql = QVBoxLayout(self.gb_quick)
        ql.setSpacing(5)
        for key in ("youtube_4k60_master", "social_media", "editing_mezzanine"):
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
            self, tr("wm.dialog_png_title"), "", tr("wm.dialog_png_filter")
        )
        if not path:
            return
        self._image_path = path
        self.lbl_png_path.setText(Path(path).name)
        self.chk_wm_enabled.setChecked(True)
        self.watermark_changed.emit()

    def _on_clear_png(self) -> None:
        self._image_path = None
        self.lbl_png_path.setText(tr("wm.no_png"))
        self.watermark_changed.emit()

    def _on_pick_text_color(self) -> None:
        r, g, b = self._text_color
        col = QColorDialog.getColor(QColor(r, g, b), self, tr("wm.dialog_color_title"))
        if col.isValid():
            self._text_color = (col.red(), col.green(), col.blue())
            self.watermark_changed.emit()

    def _update_wm_pos_label(self) -> None:
        if self._wm_position == "custom":
            self.lbl_wm_pos.setText(
                tr("wm.pos_label_custom", x=self._wm_custom_x, y=self._wm_custom_y)
            )
        else:
            pos_tr_key = _WM_CORNER_TR_KEYS.get(self._wm_position)
            pos_disp = tr(pos_tr_key) if pos_tr_key else self._wm_position
            self.lbl_wm_pos.setText(tr("wm.pos_label_corner", pos=pos_disp))

    def _set_wm_corner(self, corner: str) -> None:
        self._wm_position = corner
        self._update_wm_pos_label()
        self.watermark_changed.emit()

    def set_custom_watermark_pos(self, nx: float, ny: float) -> None:
        self._wm_position = "custom"
        self._wm_custom_x = max(0.0, min(1.0, float(nx)))
        self._wm_custom_y = max(0.0, min(1.0, float(ny)))
        self._update_wm_pos_label()
        self.watermark_changed.emit()

    def set_eyedropper_checked(self, active: bool) -> None:
        if self.btn_wb_eyedropper.isChecked() != active:
            self.btn_wb_eyedropper.blockSignals(True)
            self.btn_wb_eyedropper.setChecked(active)
            self.btn_wb_eyedropper.blockSignals(False)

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
        self.lbl_png_path.setText(Path(cfg.image_path).name if cfg.image_path else tr("wm.no_png"))
        self.sl_wm_scale.set_value(cfg.image_scale, emit=False)
        self.edit_wm_text.setText(cfg.text)
        self.sl_wm_text_size.set_value(cfg.font_size_ratio, emit=False)
        self._text_color = tuple(int(c) for c in cfg.text_color)  # type: ignore[assignment]
        self.chk_wm_shadow.setChecked(cfg.shadow_enabled)
        self.sl_wm_opacity.set_value(cfg.opacity, emit=False)
        self._wm_position = cfg.position
        self._wm_custom_x = cfg.custom_x
        self._wm_custom_y = cfg.custom_y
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
            ac = meta.audio_codec or "unknown"
            if is_audio_copy_compatible(meta.audio_codec, ext):
                self.lbl_audio_meta.setText(tr("export.audio_copy_ok", codec=ac, ext=ext))
            else:
                self.lbl_audio_meta.setText(tr("export.audio_fallback", codec=ac, ext=ext))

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

    def retranslate_ui(self) -> None:
        """Refresh all localized labels, combo box display texts, and hover tooltips live."""
        # Tab titles
        self.tabs.setTabText(0, tr("tab.framing"))
        self.tabs.setTabText(1, tr("tab.color"))
        self.tabs.setTabText(2, tr("tab.watermark"))
        self.tabs.setTabText(3, tr("tab.export"))

        # --- Framing Tab ---
        self.gb_cam.setTitle(tr("framing.group_reframe"))
        self.sl_zoom.set_title(tr("framing.zoom"))
        self.sl_zoom.set_tooltip_key("framing.zoom")
        self.sl_rotate.set_title(tr("framing.rotation"))
        self.sl_rotate.set_tooltip_key("framing.rotation")
        self.sl_headroom_y.set_title(tr("framing.headroom_y"))
        self.sl_headroom_y.set_tooltip_key("framing.headroom_y")
        self.sl_headroom_x.set_title(tr("framing.headroom_x"))
        self.sl_headroom_x.set_tooltip_key("framing.headroom_x")

        self.gb_sm.setTitle(tr("framing.group_smoothing"))
        self.sl_smooth_cutoff.set_title(tr("framing.smooth_cutoff"))
        self.sl_smooth_cutoff.set_tooltip_key("framing.smooth_cutoff")
        self.sl_deadzone.set_title(tr("framing.micro_deadzone"))
        self.sl_deadzone.set_tooltip_key("framing.micro_deadzone")

        self.gb_lock.setTitle(tr("framing.group_lock"))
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
        self.btn_reset_framing.setText(tr("framing.reset"))

        # --- Color Tab ---
        self.btn_wb_eyedropper.setText(tr("color.wb_eyedropper"))
        self.btn_wb_eyedropper.setToolTip(tip("color.wb_eyedropper"))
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
        self.sl_saturation.set_title(tr("color.saturation"))
        self.sl_saturation.set_tooltip_key("color.saturation")
        self.sl_vibrance.set_title(tr("color.vibrance"))
        self.sl_vibrance.set_tooltip_key("color.vibrance")
        self.btn_reset_color.setText(tr("color.reset"))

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
        for pos_key, btn in self._wm_corner_buttons.items():
            btn.setText(tr(_WM_CORNER_TR_KEYS[pos_key]))
            btn.setToolTip(pos_tip)
        self.lbl_wm_pos.setToolTip(pos_tip)
        self._update_wm_pos_label()

        # --- Export Tab ---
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

        self.gb_est.setTitle(tr("export.group_est"))
        self._refresh_export_ui()
