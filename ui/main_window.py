"""Main Dark-Mode Studio Window connecting Top Bar, Preview, Inspector, Timeline, and Workers."""

from __future__ import annotations

import gc
import logging
import time
from typing import Any
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, QTimer, Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QIcon, QKeyEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.env_check import find_ffmpeg, find_ffprobe
from core.model_downloader import check_missing_models, should_suppress_model_setup
from core.exporter import (
    AutoMatchStrategy,
    BatchExportResult,
    CQTier,
    ExportCodec,
    ExportResult,
    RateControlMode,
    codec_to_legacy_preset,
    preset_to_codec,
    recommend_export_profile,
)
from core.paths import (
    APP_NAME,
    APP_VERSION,
    cleanup_input_cache,
    flush_app_logs,
    get_log_file,
    get_presets_dir,
    release_cuda_cache,
    resolve_asset,
    safe_cuda_available,
)

logger = logging.getLogger("autofancam.ui.main_window")
from core.sampler import IdentityBank, SampledKeyframe, YOLOPersonDetector
from core.segments import (
    ExportMode,
    SegmentPlan,
    TransitionType,
    clamp_transition_duration,
    evaluate_master_fade_gain,
)
from core.smart_cut import SmartCutSuggestion, analyze_track_for_smart_cuts
from core.tracker import (
    ExcludedImpostorEntry,
    SessionImpostorExclusions,
    TrackResult,
    recompute_smoothing,
)
from core.transform import (
    ASPECT_PRESETS,
    RESOLUTION_PRESETS,
    TrajectoryStabilizationConfig,
    TransformParams,
    apply_stabilization_to_track,
    compute_clamped_affine,
    compute_native_resolution_for_ratio,
    format_aspect_ratio_label,
    is_vertical_source,
    snap_even_dimension,
)
from core.video_io import VideoMetadata, VideoReader, _demux_frame_pts
from core.preview_player import (
    AsyncFrameScrubber,
    AudioScrubPlayer,
    FrameLRUCache,
    PlaybackClock,
    PreparedAudioPipe,
    PreviewAudioPlayer,
    PreviewVideoStream,
    ProxyCoverageMap,
    ProxySpan,
    cleanup_preview_proxy,
    compute_proxy_target_ranges,
    should_auto_generate_proxy,
)
from core.waveform import DEFAULT_SCRUB_SAMPLE_RATE
from ui.i18n import (
    SUPPORTED_LANGUAGES,
    get_language,
    load_saved_language,
    set_language,
    tip,
    tr,
)
from ui.inspector_panel import InspectorPanel
from ui.model_setup_dialog import ModelSetupDialog
from ui.preset_io import StudioPreset
from ui.preview_canvas import (
    PreviewCanvas,
    PreviewTransitionEffect,
    evaluate_preview_dip,
)
from ui.relock_dialog import ReLockDialog
from ui.target_picker_dialog import TargetPickerDialog
from ui.timeline_bar import TimelineBar
from ui.tutorial_overlay import (
    TutorialOverlay,
    TutorialStep,
    is_tutorial_seen,
    should_suppress_auto_tutorial,
)
from ui.undo_manager import StudioUndoManager
from ui.workers import (
    AudioWaveformWorker,
    EncoderProbeWorker,
    ExcludeTrackWorker,
    ExportWorker,
    PlaybackStartWorker,
    PreviewProxyWorker,
    RelockTrackWorker,
    VideoWarmupWorker,
)

_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts", ".mts"}
_UI_DEFAULT_RES_BY_ASPECT: dict[str, tuple[int, int]] = {
    "9:16": (1440, 2560),
}
_AUTO_PROXY_SETTINGS_ORG = "AutoFancamStudio"
_AUTO_PROXY_SETTINGS_APP = "AutoFancamStudio"
_AUTO_PROXY_SETTINGS_KEY = "preview/auto_proxy"
_AUDIO_SCRUB_SETTINGS_KEY = "preview/audio_scrub"
EDGE_PREVIEW_DURATION_SEC: float = 2.5


def load_auto_proxy_setting(settings: QSettings | None = None) -> bool:
    """Restore persisted Auto Background Proxy preference from QSettings (default True)."""
    try:
        st = (
            QSettings(_AUTO_PROXY_SETTINGS_ORG, _AUTO_PROXY_SETTINGS_APP)
            if settings is None
            else settings
        )
        if not st.contains(_AUTO_PROXY_SETTINGS_KEY):
            return True
        raw = st.value(_AUTO_PROXY_SETTINGS_KEY, True)
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() not in ("0", "false", "no", "off")
    except Exception:
        return True


def save_auto_proxy_setting(enabled: bool, settings: QSettings | None = None) -> None:
    """Persist Auto Background Proxy preference to QSettings."""
    try:
        st = (
            QSettings(_AUTO_PROXY_SETTINGS_ORG, _AUTO_PROXY_SETTINGS_APP)
            if settings is None
            else settings
        )
        st.setValue(_AUTO_PROXY_SETTINGS_KEY, bool(enabled))
        st.sync()
    except Exception:
        pass


def load_audio_scrub_setting(settings: QSettings | None = None) -> bool:
    """Restore persisted Audio Scrubbing preference from QSettings (default True)."""
    try:
        st = (
            QSettings(_AUTO_PROXY_SETTINGS_ORG, _AUTO_PROXY_SETTINGS_APP)
            if settings is None
            else settings
        )
        if not st.contains(_AUDIO_SCRUB_SETTINGS_KEY):
            return True
        raw = st.value(_AUDIO_SCRUB_SETTINGS_KEY, True)
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() not in ("0", "false", "no", "off")
    except Exception:
        return True


def save_audio_scrub_setting(enabled: bool, settings: QSettings | None = None) -> None:
    """Persist Audio Scrubbing preference to QSettings."""
    try:
        st = (
            QSettings(_AUTO_PROXY_SETTINGS_ORG, _AUTO_PROXY_SETTINGS_APP)
            if settings is None
            else settings
        )
        st.setValue(_AUDIO_SCRUB_SETTINGS_KEY, bool(enabled))
        st.sync()
    except Exception:
        pass


class MainWindow(QMainWindow):
    """AutoFancam Studio PySide6 Desktop Window."""

    _async_frame_ready = Signal(int, int, float, object, bool)  # gen, idx, pts, bgr, high_res

    def __init__(
        self,
        initial_video: str | None = None,
        parent=None,
        suppress_tutorial: bool = False,
        suppress_model_setup: bool = False,
    ) -> None:
        super().__init__(parent)
        load_saved_language()
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.resize(1500, 920)
        self.setAcceptDrops(True)
        if icon_path := resolve_asset("app_icon.ico"):
            self.setWindowIcon(QIcon(str(icon_path)))

        self.video_path: str | None = None
        self.video_meta: VideoMetadata | None = None
        self.track_result: TrackResult | None = None
        self.identity_bank: IdentityBank | None = None
        self._session_exclusions = SessionImpostorExclusions()
        self.stabilization_states: list[str] = []
        self.keyframes: list[SampledKeyframe] = []
        self._keyframes_keep_ranges: list[tuple[float, float]] | None = None
        self.segment_plan: SegmentPlan | None = None
        self._smart_cut_suggestion: SmartCutSuggestion | None = None
        self.detector: YOLOPersonDetector | None = None
        self.reid_extractor: Any = None
        self.face_extractor: Any = None

        self._proxy_reader: VideoReader | None = None
        self._play_stream: PreviewVideoStream | None = None
        self._audio_player = PreviewAudioPlayer(self)
        self._audio_scrub_player = AudioScrubPlayer(self)
        self._audio_scrub_enabled: bool = load_audio_scrub_setting()
        self._audio_scrub_player.set_enabled(self._audio_scrub_enabled)
        self._suppress_scrub_audio_until: float = 0.0
        self._playback_clock = PlaybackClock()
        self._demuxed_pts_table: list[float] | None = None
        self._last_played_frame: tuple[int, float, np.ndarray] | None = None
        self._frame_cache = FrameLRUCache()
        self._hires_cache: tuple[int, float, np.ndarray] | None = None
        self._scrubber_async = AsyncFrameScrubber(
            on_frame_ready=self._on_scrubber_thread_frame_ready,
            normal_max_dim=1280,
            hires_max_dim=1920,
        )
        self._current_frame_idx = 0
        self._is_playing = False
        self._is_starting_playback = False
        self._preview_stop_pts: float | None = None
        self._playback_generation: int = 0
        self._playback_start_worker: PlaybackStartWorker | None = None
        self._orphan_playback_workers: set[PlaybackStartWorker] = set()
        self._warmup_worker: VideoWarmupWorker | None = None

        self._export_worker: ExportWorker | None = None
        self._relock_worker: RelockTrackWorker | None = None
        self._exclude_worker: ExcludeTrackWorker | None = None
        self._probe_worker: EncoderProbeWorker | None = None
        self._proxy_worker: PreviewProxyWorker | None = None
        self._waveform_worker: AudioWaveformWorker | None = None
        self._preview_proxy_path: str | None = None
        self._preview_proxy_map: ProxyCoverageMap | None = None
        self._proxy_partial_spans: list[ProxySpan] = []
        self._proxy_deferred_until_pause: bool = False
        self._preview_proxy_enabled: bool = False
        self._preview_proxy_baked_sdr: bool = True
        self._proxy_build_hdr_tonemap: bool = True
        self._proxy_cancelled_silently: bool = False
        self._auto_proxy_enabled: bool = load_auto_proxy_setting()
        self._hdr_to_sdr_enabled: bool = True
        self._encoder_caps: dict[str, bool] | None = None
        self._last_hist_update_t: float = 0.0
        self._applying_rec_res: bool = False
        self._play_seg_id: str | None = None
        self._dissolve_from_bgr: np.ndarray | None = None
        self._dissolve_start_pts: float = 0.0
        self._dissolve_dur: float = 0.0

        self._undo_mgr = StudioUndoManager(max_steps=60)
        self._restoring_undo: bool = False
        self._undo_debounce_timer = QTimer(self)
        self._undo_debounce_timer.setSingleShot(True)
        self._undo_debounce_timer.timeout.connect(lambda: self._commit_undo_snapshot("edit"))

        self._play_timer = QTimer(self)
        self._play_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._play_timer.timeout.connect(self._on_play_tick)

        self._scrub_timer = QTimer(self)
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.timeout.connect(self._flush_scrub_seek)
        self._pending_scrub_idx: int | None = None

        self._hires_settle_timer = QTimer(self)
        self._hires_settle_timer.setSingleShot(True)
        self._hires_settle_timer.timeout.connect(self._on_hires_settle_timeout)

        self._traj_timer = QTimer(self)
        self._traj_timer.setSingleShot(True)
        self._traj_timer.timeout.connect(self._flush_recompute_trajectory)

        self._auto_proxy_timer = QTimer(self)
        self._auto_proxy_timer.setSingleShot(True)
        self._auto_proxy_timer.timeout.connect(self._on_auto_proxy_timeout)

        self._proxy_resume_timer = QTimer(self)
        self._proxy_resume_timer.setSingleShot(True)
        self._proxy_resume_timer.timeout.connect(self._on_proxy_resume_timeout)

        self._suppress_tutorial: bool = bool(suppress_tutorial)
        self._tutorial_auto_checked: bool = False
        self._suppress_model_setup: bool = bool(suppress_model_setup)
        self._model_setup_checked: bool = False

        self._build_ui()
        self.preview.set_auto_proxy_enabled(self._auto_proxy_enabled)
        self.preview.set_audio_scrub_enabled(self._audio_scrub_enabled, emit=False)
        self._tutorial_overlay = self._build_tutorial_overlay()
        self._connect_signals()
        self._populate_resolutions("9:16")
        self.retranslate_ui()
        self._sync_export_context()
        self._undo_mgr.reset(self._capture_undo_state())
        self._refresh_undo_buttons()
        self._start_encoder_probe()

        if initial_video:
            QTimer.singleShot(150, lambda: self.load_video(initial_video))

    @staticmethod
    def _make_topbar_divider() -> QFrame:
        div = QFrame()
        div.setObjectName("TopBarDivider")
        div.setFixedSize(1, 18)
        return div

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # ------------------------------------------------------------------
        # Top Bar
        # ------------------------------------------------------------------
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        tl = QHBoxLayout(top_bar)
        tl.setContentsMargins(10, 8, 10, 8)
        tl.setSpacing(8)

        self.btn_open = QPushButton()
        self.btn_open.setObjectName("PrimaryButton")
        tl.addWidget(self.btn_open)

        self.btn_pick_target = QPushButton()
        self.btn_pick_target.setEnabled(False)
        tl.addWidget(self.btn_pick_target)

        tl.addWidget(self._make_topbar_divider())

        self.lbl_aspect = QLabel()
        tl.addWidget(self.lbl_aspect)
        self.combo_aspect = QComboBox()
        for ar in ("9:16", "2:3", "3:2", "4:5", "3:4", "1:1", "16:9", "Custom"):
            self.combo_aspect.addItem(ar, ar)
        tl.addWidget(self.combo_aspect)

        self.lbl_res = QLabel()
        tl.addWidget(self.lbl_res)
        self.combo_res = QComboBox()
        self.combo_res.setMinimumWidth(185)
        tl.addWidget(self.combo_res)

        self.spin_custom_w = QSpinBox()
        self.spin_custom_w.setRange(320, 4320)
        self.spin_custom_w.setSingleStep(2)
        self.spin_custom_w.setValue(1080)
        self.spin_custom_w.hide()
        tl.addWidget(self.spin_custom_w)

        self.lbl_x = QLabel("×")
        self.lbl_x.hide()
        tl.addWidget(self.lbl_x)

        self.spin_custom_h = QSpinBox()
        self.spin_custom_h.setRange(320, 4320)
        self.spin_custom_h.setSingleStep(2)
        self.spin_custom_h.setValue(1920)
        self.spin_custom_h.hide()
        tl.addWidget(self.spin_custom_h)

        self.lbl_top_custom_ratio = QLabel("")
        self.lbl_top_custom_ratio.setStyleSheet("color: #60A5FA; font-size: 11px; font-weight: 600;")
        self.lbl_top_custom_ratio.hide()
        tl.addWidget(self.lbl_top_custom_ratio)

        tl.addWidget(self._make_topbar_divider())

        self.btn_save_preset = QPushButton()
        self.btn_save_preset.setObjectName("GhostButton")
        self.btn_load_preset = QPushButton()
        self.btn_load_preset.setObjectName("GhostButton")
        self.btn_undo = QPushButton("↶")
        self.btn_undo.setObjectName("GhostButton")
        self.btn_undo.setFixedWidth(30)
        self.btn_undo.setEnabled(False)
        self.btn_redo = QPushButton("↷")
        self.btn_redo.setObjectName("GhostButton")
        self.btn_redo.setFixedWidth(30)
        self.btn_redo.setEnabled(False)
        self.btn_about = QPushButton()
        self.btn_about.setObjectName("GhostButton")
        self.btn_tutorial = QPushButton()
        self.btn_tutorial.setObjectName("GhostButton")
        tl.addWidget(self.btn_save_preset)
        tl.addWidget(self.btn_load_preset)
        tl.addWidget(self.btn_undo)
        tl.addWidget(self.btn_redo)
        tl.addWidget(self._make_topbar_divider())
        tl.addWidget(self.btn_about)
        tl.addWidget(self.btn_tutorial)

        self.lbl_language = QLabel()
        tl.addWidget(self.lbl_language)
        self.combo_language = QComboBox()
        self.combo_language.setMinimumWidth(96)
        for code, native_name in SUPPORTED_LANGUAGES:
            self.combo_language.addItem(native_name, code)
        lang_idx = self.combo_language.findData(get_language())
        if lang_idx >= 0:
            self.combo_language.setCurrentIndex(lang_idx)
        tl.addWidget(self.combo_language)

        tl.addStretch(1)

        self.combo_export_preset = QComboBox()
        self._populate_top_export_combo()
        tl.addWidget(self.combo_export_preset)

        self.export_progress = QProgressBar()
        self.export_progress.setRange(0, 100)
        self.export_progress.setValue(0)
        self.export_progress.setFixedWidth(150)
        self.export_progress.hide()
        tl.addWidget(self.export_progress)

        self.lbl_export_eta = QLabel("")
        self.lbl_export_eta.setObjectName("MutedLabel")
        self.lbl_export_eta.hide()
        tl.addWidget(self.lbl_export_eta)

        self.btn_cancel_export = QPushButton()
        self.btn_cancel_export.setObjectName("DangerButton")
        self.btn_cancel_export.hide()
        tl.addWidget(self.btn_cancel_export)

        self.btn_export = QPushButton()
        self.btn_export.setObjectName("SuccessButton")
        self.btn_export.setEnabled(False)
        tl.addWidget(self.btn_export)

        root.addWidget(top_bar)

        # ------------------------------------------------------------------
        # Center Workspace: Onboarding Banner + Preview Canvas + Right Inspector
        # ------------------------------------------------------------------
        mid = QHBoxLayout()
        mid.setSpacing(10)

        left_col = QVBoxLayout()
        left_col.setSpacing(8)

        self.onboarding_banner = QFrame()
        self.onboarding_banner.setObjectName("OnboardingBanner")
        self.onboarding_banner.setStyleSheet(
            "QFrame#OnboardingBanner {"
            "  background-color: #17253B;"
            "  border: 1px solid #3B82F6;"
            "  border-radius: 8px;"
            "}"
        )
        ob_lay = QHBoxLayout(self.onboarding_banner)
        ob_lay.setContentsMargins(12, 8, 12, 8)
        ob_lay.setSpacing(10)
        self.lbl_onboard_title = QLabel()
        self.lbl_onboard_title.setStyleSheet("font-weight: 600; color: #EFF6FF;")
        ob_lay.addWidget(self.lbl_onboard_title, 1)

        self.btn_onboard_trim = QPushButton()
        self.btn_onboard_trim.setStyleSheet(
            "background-color: #1E3A5F; border: 1px solid #60A5FA; color: #EFF6FF; "
            "font-weight: 600; padding: 6px 12px; border-radius: 6px;"
        )
        ob_lay.addWidget(self.btn_onboard_trim)

        self.btn_onboard_pick = QPushButton()
        self.btn_onboard_pick.setObjectName("PrimaryButton")
        ob_lay.addWidget(self.btn_onboard_pick)
        self.onboarding_banner.hide()
        left_col.addWidget(self.onboarding_banner)

        self.preview = PreviewCanvas(proxy_max_dim=720)
        left_col.addWidget(self.preview, 1)
        mid.addLayout(left_col, 1)

        self.inspector = InspectorPanel()
        mid.addWidget(self.inspector)
        root.addLayout(mid, 1)

        # ------------------------------------------------------------------
        # Bottom Timeline Bar & Status Bar
        # ------------------------------------------------------------------
        self.timeline = TimelineBar()
        root.addWidget(self.timeline)

        cuda_ok, mode_label = safe_cuda_available()
        self._hw_mode_label = mode_label
        status_bar = self.statusBar()
        status_bar.setSizeGripEnabled(False)
        self.lbl_hw_mode = QLabel()
        color_hex = "#22C55E" if cuda_ok else "#F59E0B"
        self.lbl_hw_mode.setStyleSheet(
            f"color: {color_hex}; font-weight: 600; padding: 0 8px;"
        )
        self.lbl_version = QLabel(f"v{APP_VERSION}")
        self.lbl_version.setObjectName("MutedLabel")
        self.lbl_version.setStyleSheet("padding: 0 8px;")
        status_bar.addPermanentWidget(self.lbl_hw_mode)
        status_bar.addPermanentWidget(self.lbl_version)

    def _connect_signals(self) -> None:
        self.btn_open.clicked.connect(self._on_open_clicked)
        self.btn_pick_target.clicked.connect(lambda _c=False: self._open_target_picker(use_segments=True))
        self.combo_aspect.currentIndexChanged.connect(self._on_aspect_changed)
        self.combo_res.currentIndexChanged.connect(self._on_res_changed)
        self.spin_custom_w.valueChanged.connect(self._on_manual_res_changed)
        self.spin_custom_h.valueChanged.connect(self._on_manual_res_changed)
        self.btn_save_preset.clicked.connect(self._on_save_preset)
        self.btn_load_preset.clicked.connect(self._on_load_preset)
        self.btn_undo.clicked.connect(self.undo)
        self.btn_redo.clicked.connect(self.redo)
        self.btn_about.clicked.connect(self._on_about_clicked)
        self.btn_tutorial.clicked.connect(lambda: self.start_tutorial(manual=True))
        self.combo_language.currentIndexChanged.connect(self._on_language_changed)
        self.btn_export.clicked.connect(self._on_export_clicked)
        self.btn_cancel_export.clicked.connect(self._on_cancel_export)

        # Global Undo / Redo shortcuts (delegating to QLineEdit when typing text)
        self._sc_undo = QShortcut(QKeySequence("Ctrl+Z"), self)
        self._sc_undo.setContext(Qt.ShortcutContext.WindowShortcut)
        self._sc_undo.activated.connect(self._on_shortcut_undo)
        self._sc_redo_y = QShortcut(QKeySequence("Ctrl+Y"), self)
        self._sc_redo_y.setContext(Qt.ShortcutContext.WindowShortcut)
        self._sc_redo_y.activated.connect(self._on_shortcut_redo)
        self._sc_redo_sz = QShortcut(QKeySequence("Ctrl+Shift+Z"), self)
        self._sc_redo_sz.setContext(Qt.ShortcutContext.WindowShortcut)
        self._sc_redo_sz.activated.connect(self._on_shortcut_redo)

        # Preview <-> Inspector bindings
        self.preview.eyedropper_mode_changed.connect(self.inspector.set_eyedropper_checked)
        self.inspector.eyedropper_toggled.connect(self.preview.set_eyedropper_mode)
        self.inspector.scope_mode_changed.connect(self._on_scope_mode_changed)
        self.inspector.skin_roi_toggled.connect(self.preview.set_skin_roi_mode)
        self.preview.skin_roi_mode_changed.connect(self.inspector.color_scope.set_skin_roi_checked)
        self.preview.skin_roi_changed.connect(self._on_preview_skin_roi_changed)
        self.inspector.skin_roi_cleared.connect(self._on_clear_skin_roi)
        self.inspector.color_profile_feedback.connect(
            lambda msg: self.preview.show_warning_toast(msg, duration_ms=2600)
        )
        self.preview.wb_patch_size_changed.connect(self.inspector.set_wb_patch_size)
        self.inspector.wb_patch_size_changed.connect(self.preview.set_wb_patch_size)
        self.inspector.compare_toggled.connect(self.preview.set_compare_toggle)
        self.preview.white_balance_picked.connect(
            lambda res: self.inspector.set_white_balance(res.temperature, res.tint)
        )
        self.preview.watermark_dragged.connect(self.inspector.set_custom_watermark_pos)
        self.preview.watermark_drag_finished.connect(
            lambda: self._commit_undo_snapshot("wm_drag")
        )
        self.preview.proxy_button_clicked.connect(self._on_proxy_button_clicked)
        self.preview.proxy_rebuild_segments_requested.connect(
            self._on_proxy_rebuild_segments_requested
        )
        self.preview.auto_proxy_toggled.connect(self._on_auto_proxy_toggled)
        self.preview.hdr_tonemap_toggled.connect(self._on_hdr_tonemap_toggled)
        self.preview.compare_changed.connect(self._on_preview_compare_changed)
        self.preview.high_res_needed_changed.connect(self._on_high_res_needed_changed)
        self.preview.mute_toggled.connect(self._on_mute_toggled)
        self.preview.volume_changed.connect(self._on_volume_changed)
        self.preview.audio_scrub_toggled.connect(self._on_audio_scrub_toggled)
        self._async_frame_ready.connect(
            self._on_async_frame_ready, Qt.ConnectionType.QueuedConnection
        )

        self.inspector.framing_changed.connect(self._on_framing_changed)
        self.inspector.smoothing_changed.connect(self._on_smoothing_changed)
        self.inspector.color_changed.connect(self._render_current_frame)
        self.inspector.watermark_changed.connect(self._render_current_frame)
        self.inspector.export_changed.connect(self._on_inspector_export_changed)
        self.inspector.export_resolution_requested.connect(self._on_export_resolution_requested)
        self.inspector.reapply_recommendation_requested.connect(self._on_reapply_recommendation)
        self.inspector.custom_resolution_changed.connect(self._on_inspector_custom_res_changed)
        self.inspector.custom_ratio_apply_requested.connect(self._on_custom_ratio_apply)
        self.inspector.custom_match_source_requested.connect(self._on_custom_match_source)
        self.inspector.edit_committed.connect(self._commit_undo_snapshot)
        self.inspector.edit_debounced.connect(self._schedule_undo_snapshot)
        self.combo_export_preset.currentIndexChanged.connect(self._on_top_export_combo_changed)

        # Onboarding banner bindings
        self.btn_onboard_trim.clicked.connect(self._on_onboard_trim_clicked)
        self.btn_onboard_pick.clicked.connect(self._on_onboard_direct_pick_clicked)

        # Trim tab bindings
        self.inspector.segment_enable_toggled.connect(self._on_segment_enable_toggled)
        self.inspector.segment_delete_requested.connect(self._on_segment_delete_requested)
        self.inspector.segment_label_changed.connect(self._on_segment_label_changed)
        self.inspector.segment_bounds_changed.connect(self._on_inspector_segment_bounds_changed)
        self.inspector.segment_preview_edge_requested.connect(
            self._on_segment_preview_edge_requested
        )
        self.inspector.segment_jump_requested.connect(self._on_segment_jump_requested)
        self.inspector.segment_reset_requested.connect(self._on_segment_reset_requested)
        self.inspector.transition_changed.connect(self._on_transition_changed)
        self.inspector.master_fade_changed.connect(self._on_master_fade_changed)
        self.inspector.export_mode_changed.connect(self._on_export_mode_changed)
        self.inspector.smart_cut_params_changed.connect(
            lambda: self._refresh_smart_cut_suggestion(show_toast=False)
        )
        self.inspector.smart_cut_apply_requested.connect(self._on_apply_smart_cut)
        self.inspector.pick_target_from_trim_requested.connect(
            lambda: self._open_target_picker(use_segments=True)
        )

        # Timeline bindings
        self.timeline.play_toggled.connect(self.toggle_playback)
        self.timeline.step_requested.connect(self.step_frame)
        self.timeline.frame_seeked.connect(self._on_timeline_frame_seeked)
        self.timeline.relock_requested.connect(self._on_relock_requested)
        self.timeline.set_in_requested.connect(self._on_trim_set_in)
        self.timeline.set_out_requested.connect(self._on_trim_set_out)
        self.timeline.split_requested.connect(self._on_trim_split)
        self.timeline.toggle_segment_requested.connect(self._on_trim_toggle_current_segment)
        self.timeline.segment_edge_previewed.connect(self._on_segment_edge_previewed)
        self.timeline.segment_edge_committed.connect(self._on_segment_edge_committed)

    def _on_language_changed(self) -> None:
        lang = str(self.combo_language.currentData() or "")
        if lang:
            set_language(lang, persist=True)
            self.retranslate_ui()

    def set_language_code(self, lang: str, persist: bool = True) -> None:
        """Programmatically switch UI language and refresh all views."""
        active = set_language(lang, persist=persist)
        idx = self.combo_language.findData(active)
        if idx >= 0 and self.combo_language.currentIndex() != idx:
            self.combo_language.blockSignals(True)
            self.combo_language.setCurrentIndex(idx)
            self.combo_language.blockSignals(False)
        self.retranslate_ui()

    def _update_window_title(self) -> None:
        if self.video_path and self.video_meta is not None:
            p = Path(self.video_path)
            self.setWindowTitle(
                tr(
                    "app.title_with_video",
                    app_name=APP_NAME,
                    filename=p.name,
                    w=self.video_meta.width,
                    h=self.video_meta.height,
                    fps=self.video_meta.fps,
                )
            )
        else:
            self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")

    def retranslate_ui(self) -> None:
        """Refresh all top bar, status bar, inspector, and timeline text & tooltips live."""
        self._update_window_title()

        self.btn_open.setText(tr("top.open_video"))
        self.btn_pick_target.setText(tr("top.pick_target"))
        self.lbl_onboard_title.setText(tr("onboard.title"))
        self.btn_onboard_trim.setText(tr("onboard.btn_trim"))
        self.btn_onboard_pick.setText(tr("onboard.btn_direct_pick"))

        self.lbl_aspect.setText(tr("top.aspect"))
        self.lbl_aspect.setToolTip(tip("top.aspect"))
        self.combo_aspect.setToolTip(tip("top.aspect"))
        self.combo_aspect.blockSignals(True)
        for i in range(self.combo_aspect.count()):
            if self.combo_aspect.itemData(i) == "Custom":
                self.combo_aspect.setItemText(i, tr("top.custom"))
        self.combo_aspect.blockSignals(False)

        self.lbl_res.setText(tr("top.res"))
        self.lbl_res.setToolTip(tip("top.res"))
        self.combo_res.setToolTip(tip("top.res"))
        self.combo_res.blockSignals(True)
        for i in range(self.combo_res.count()):
            if self.combo_res.itemData(i) is None:
                self.combo_res.setItemText(i, tr("top.custom"))
        self.combo_res.blockSignals(False)

        self.btn_save_preset.setText(tr("top.save_preset"))
        self.btn_save_preset.setToolTip(tip("top.save_preset"))
        self.btn_load_preset.setText(tr("top.load_preset"))
        self.btn_load_preset.setToolTip(tip("top.load_preset"))
        self._refresh_undo_buttons()
        self.btn_about.setText(tr("top.about"))
        self.btn_tutorial.setText(tr("top.tutorial"))
        self.btn_tutorial.setToolTip(tip("top.tutorial"))

        self.lbl_language.setText(tr("top.language"))
        self.lbl_language.setToolTip(tip("top.language"))
        self.combo_language.setToolTip(tip("top.language"))

        self.combo_export_preset.setToolTip(tip("top.quick_codec"))
        codec_tip_map = {
            ExportCodec.H264_8BIT.value: "export.codec_h264_8bit",
            ExportCodec.HEVC_8BIT.value: "export.codec_hevc_8bit",
            ExportCodec.HEVC_10BIT.value: "export.codec_hevc_10bit",
            ExportCodec.PRORES_422_PROXY.value: "export.codec_prores_422_proxy",
            ExportCodec.PRORES_422_LT.value: "export.codec_prores_422_lt",
            ExportCodec.PRORES_422_STANDARD.value: "export.codec_prores_422_standard",
            ExportCodec.DNXHR_SQ.value: "export.codec_dnxhr_sq",
            ExportCodec.DNXHR_HQ.value: "export.codec_dnxhr_hq",
            ExportCodec.DNXHR_HQX.value: "export.codec_dnxhr_hqx",
            ExportCodec.AV1.value: "export.codec_av1",
        }
        self.combo_export_preset.blockSignals(True)
        for i in range(self.combo_export_preset.count()):
            val = str(self.combo_export_preset.itemData(i))
            if val in codec_tip_map:
                self.combo_export_preset.setItemData(
                    i, tip(codec_tip_map[val]), Qt.ItemDataRole.ToolTipRole
                )
        self.combo_export_preset.blockSignals(False)
        self.btn_cancel_export.setText(tr("top.cancel"))
        self.btn_export.setText(tr("top.export"))

        self.lbl_hw_mode.setText(tr("status.mode", mode=self._hw_mode_label))
        if self._export_worker is None:
            self.statusBar().showMessage(tr("status.ready"))

        self.preview.retranslate_ui()
        self.inspector.retranslate_ui()
        self.timeline.retranslate_ui()
        if hasattr(self, "_tutorial_overlay") and self._tutorial_overlay is not None:
            self._tutorial_overlay.retranslate_ui()

    def _build_tutorial_overlay(self) -> TutorialOverlay:
        steps = [
            TutorialStep(
                title_key="tutorial.step1_title",
                body_key="tutorial.step1_body",
                target_getter=lambda: self.btn_open,
                inspector_tab_idx=None,
                padding=6,
            ),
            TutorialStep(
                title_key="tutorial.step2_title",
                body_key="tutorial.step2_body",
                target_getter=lambda: self.timeline,
                inspector_tab_idx=None,
                padding=6,
            ),
            TutorialStep(
                title_key="tutorial.step3_title",
                body_key="tutorial.step3_body",
                target_getter=lambda: self.btn_pick_target,
                inspector_tab_idx=None,
                padding=6,
            ),
            TutorialStep(
                title_key="tutorial.step4_title",
                body_key="tutorial.step4_body",
                target_getter=lambda: self.inspector,
                inspector_tab_idx=1,
                padding=6,
            ),
            TutorialStep(
                title_key="tutorial.step5_title",
                body_key="tutorial.step5_body",
                target_getter=lambda: self.inspector,
                inspector_tab_idx=2,
                padding=6,
            ),
            TutorialStep(
                title_key="tutorial.step6_title",
                body_key="tutorial.step6_body",
                target_getter=lambda: self.inspector,
                inspector_tab_idx=4,
                padding=6,
            ),
        ]
        return TutorialOverlay(
            parent=self,
            steps=steps,
            tab_getter=self.inspector.tabs.currentIndex,
            tab_setter=self.inspector.tabs.setCurrentIndex,
        )

    def start_tutorial(self, manual: bool = True, persist_on_close: bool = True) -> None:
        """Start or replay the in-app spotlight guided tour."""
        if self._tutorial_overlay is None:
            return
        self._tutorial_overlay.start(persist_on_close=persist_on_close)

    def _should_auto_show_tutorial(self) -> bool:
        if self._suppress_tutorial or should_suppress_auto_tutorial():
            return False
        return not is_tutorial_seen()

    def _maybe_auto_start_tutorial(self) -> None:
        if not self.isVisible():
            return
        if self._should_auto_show_tutorial():
            self.start_tutorial(manual=False, persist_on_close=True)

    def _should_auto_show_model_setup(self) -> bool:
        if self._suppress_model_setup or should_suppress_model_setup():
            return False
        return bool(check_missing_models())

    def _run_first_launch_checks(self) -> None:
        if not self.isVisible():
            return
        if not self._model_setup_checked:
            self._model_setup_checked = True
            if not self._suppress_model_setup and not should_suppress_model_setup():
                missing = check_missing_models()
                if missing:
                    dlg = ModelSetupDialog(missing_specs=missing, parent=self)
                    dlg.exec()
        self._maybe_auto_start_tutorial()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._tutorial_auto_checked:
            self._tutorial_auto_checked = True
            if self._should_auto_show_model_setup() or self._should_auto_show_tutorial():
                QTimer.singleShot(250, self._run_first_launch_checks)

    # ------------------------------------------------------------------
    # Drag-and-drop & File Opening
    # ------------------------------------------------------------------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in _VIDEO_EXTS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile():
                p = Path(url.toLocalFile())
                if p.suffix.lower() in _VIDEO_EXTS and p.is_file():
                    self.load_video(str(p))
                    return

    def _on_open_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("dialog.open_video_title"),
            "",
            tr("dialog.video_filter"),
        )
        if path:
            self.load_video(path)

    def load_video(self, path: str, auto_open_picker: bool = False) -> None:
        p = Path(path)
        if not p.is_file():
            QMessageBox.warning(
                self,
                tr("dialog.file_not_found_title"),
                tr("dialog.file_not_found_body", path=path),
            )
            return

        self._auto_proxy_timer.stop()
        self._proxy_resume_timer.stop()
        self._proxy_deferred_until_pause = False
        self._stop_playback()
        self._audio_scrub_player.set_waveform(None)
        self._stop_warmup_worker()
        self._stop_waveform_worker()
        if self._relock_worker is not None:
            w = self._relock_worker
            self._relock_worker = None
            try:
                w.request_cancel()
                w.wait()
            except RuntimeError:
                pass
        if self._exclude_worker is not None:
            w_ex = self._exclude_worker
            self._exclude_worker = None
            try:
                w_ex.request_cancel()
                w_ex.wait()
            except RuntimeError:
                pass
        self._hires_settle_timer.stop()
        self._scrubber_async.configure(None)
        self._cleanup_preview_proxy()
        self._close_proxy_reader()
        self._frame_cache.clear()
        self._hires_cache = None
        self._last_played_frame = None
        self._demuxed_pts_table = None
        self._dissolve_from_bgr = None
        self.preview.clear_cached_frames()
        self.track_result = None
        self.identity_bank = None
        self._session_exclusions.clear()
        self._smart_cut_suggestion = None
        self.stabilization_states = []
        self.keyframes = []
        self._keyframes_keep_ranges = None
        self._current_frame_idx = 0
        release_cuda_cache()

        try:
            meta = VideoReader.probe(p)
        except Exception as exc:
            QMessageBox.critical(
                self,
                tr("dialog.video_open_error_title"),
                tr("dialog.video_open_error_body", err=exc),
            )
            return

        self.video_path = str(p.resolve())
        self.video_meta = meta
        self.segment_plan = SegmentPlan.full_video(meta.duration)
        hdr_on = bool(self._hdr_to_sdr_enabled)
        self._proxy_reader = VideoReader(
            self.video_path, precomputed_meta=meta, hdr_tonemap=hdr_on
        )
        self._scrubber_async.configure(
            source_path=self.video_path,
            proxy_path=None,
            proxy_enabled=False,
            source_start_offset=float(getattr(meta, "video_start_time", 0.0) or 0.0),
            source_meta=meta,
            hdr_tonemap=hdr_on,
            proxy_baked_sdr=True,
        )
        self._update_window_title()
        self.btn_pick_target.setEnabled(True)
        self.btn_export.setEnabled(False)
        self.preview.set_proxy_state("idle")
        self.preview.set_hdr_source(
            meta.is_hdr_source(),
            hdr_format=meta.color.hdr_format(),
            enabled=hdr_on,
        )
        self.preview.set_audio_available(bool(meta.has_audio))
        self.timeline.set_track_result(None, meta.frame_count_estimate, meta.fps)
        self.timeline.reset_zoom()
        self.inspector.set_source_is_vertical(is_vertical_source(meta.width, meta.height))
        self.inspector.set_smart_cut_suggestion(None, has_track=False)
        self._sync_segment_ui()
        self._start_waveform_worker(self.video_path, meta.duration, bool(meta.has_audio))
        self._refresh_smart_recommendation(apply_now=self.inspector.chk_auto_apply_rec.isChecked())
        self._sync_export_context()
        self._undo_mgr.reset(self._capture_undo_state())
        self._refresh_undo_buttons()
        self._render_current_frame(sync_fallback=True)

        # Background zero-freeze warmup: pre-demux PTS table & pre-decode initial frames
        self._start_warmup_worker(self.video_path)
        est_fps = meta.fps if meta.fps > 1e-3 else 30.0
        est_frames = max(1, int(meta.frame_count_estimate or 1))
        warmup_targets = [(i, i / est_fps) for i in range(1, min(7, est_frames))]
        if warmup_targets:
            self._scrubber_async.warmup(warmup_targets)

        # Silent Auto Background Proxy for heavy 4K60 / >80Mbps / 4K 10-bit 4:2:2 / 4K 10-bit HDR
        if self._auto_proxy_enabled and should_auto_generate_proxy(meta):
            self._auto_proxy_timer.start(400)

        if auto_open_picker:
            self.onboarding_banner.hide()
            self._open_target_picker(use_segments=False)
        else:
            self.onboarding_banner.show()

    def _on_onboard_trim_clicked(self) -> None:
        self.onboarding_banner.hide()
        self.inspector.tabs.setCurrentIndex(0)
        self.preview.show_warning_toast(tr("toast.trim_mode_ready"), duration_ms=3200)

    def _on_onboard_direct_pick_clicked(self) -> None:
        self.onboarding_banner.hide()
        self._open_target_picker(use_segments=False)

    # ------------------------------------------------------------------
    # Multi-Segment Trim Actions (Phase 3.3-A)
    # ------------------------------------------------------------------

    def _sync_segment_ui(self) -> None:
        cur_pts = self._pts_for_frame(self._current_frame_idx) if self.video_meta is not None else 0.0
        self.timeline.set_segment_plan(self.segment_plan)
        has_trim = bool(
            self.segment_plan is not None and not self.segment_plan.is_full_single_segment()
        )
        self.preview.set_has_trimmed_segments(has_trim)
        self.inspector.set_segment_plan(
            self.segment_plan,
            active_pts=cur_pts,
            has_video=self.video_meta is not None,
            has_track=self.track_result is not None,
            tracked_ranges=(
                getattr(self.track_result, "tracked_ranges", None)
                if self.track_result is not None
                else None
            ),
        )

    def _apply_trim_mutation(self, changed: bool, undo_label: str, fail_toast_key: str | None = None) -> None:
        if not changed:
            if fail_toast_key:
                self.preview.show_warning_toast(tr(fail_toast_key), duration_ms=2600)
            return
        self._clear_preview_transition_state()
        self._sync_segment_ui()
        self._sync_export_context()
        self._commit_undo_snapshot(undo_label)
        self._render_current_frame()
        self._maybe_switch_full_proxy_to_segments()

    def _on_trim_set_in(self) -> None:
        if self.segment_plan is None or self.video_meta is None:
            return
        pts = self._pts_for_frame(self._current_frame_idx)
        changed = self.segment_plan.set_in(pts)
        self._apply_trim_mutation(changed, "trim_set_in", "toast.trim_too_short")

    def _on_trim_set_out(self) -> None:
        if self.segment_plan is None or self.video_meta is None:
            return
        pts = self._pts_for_frame(self._current_frame_idx)
        changed = self.segment_plan.set_out(pts)
        self._apply_trim_mutation(changed, "trim_set_out", "toast.trim_too_short")

    def _on_trim_split(self) -> None:
        if self.segment_plan is None or self.video_meta is None:
            return
        pts = self._pts_for_frame(self._current_frame_idx)
        changed = self.segment_plan.split_at(pts)
        self._apply_trim_mutation(changed, "trim_split", "toast.trim_too_short")

    def _on_trim_toggle_current_segment(self) -> None:
        if self.segment_plan is None or self.video_meta is None:
            return
        pts = self._pts_for_frame(self._current_frame_idx)
        idx = self.segment_plan.find_segment_index_at(pts, strict=True)
        if idx < 0:
            return
        changed = self.segment_plan.toggle_segment_enabled(idx)
        self._apply_trim_mutation(changed, "trim_toggle_seg", "toast.trim_keep_one")

    def _on_segment_enable_toggled(self, seg_idx: int, enabled: bool) -> None:
        if self.segment_plan is None or self.video_meta is None:
            return
        changed = self.segment_plan.set_segment_enabled(seg_idx, enabled)
        if not changed and not enabled:
            self._sync_segment_ui()
            self.preview.show_warning_toast(tr("toast.trim_keep_one"), duration_ms=2600)
            return
        self._apply_trim_mutation(changed, "trim_seg_enable")

    def _on_segment_delete_requested(self, seg_id: str) -> None:
        if self.segment_plan is None or self.video_meta is None:
            return
        changed = self.segment_plan.delete_segment(seg_id)
        self._apply_trim_mutation(changed, "trim_delete_seg", "toast.trim_delete_keep_one")

    def _stop_warmup_worker(self) -> None:
        if self._warmup_worker is not None:
            w = self._warmup_worker
            self._warmup_worker = None
            try:
                w.request_cancel()
                w.wait(2000)
            except RuntimeError:
                pass

    def _start_warmup_worker(self, video_path: str) -> None:
        self._stop_warmup_worker()
        worker = VideoWarmupWorker(video_path=video_path, parent=self)
        worker.finished_ok.connect(self._on_warmup_pts_ready)
        worker.finished.connect(worker.deleteLater)
        self._warmup_worker = worker
        worker.start()

    def _on_warmup_pts_ready(self, video_path: str, pts_table: object) -> None:
        if self.sender() is self._warmup_worker:
            self._warmup_worker = None
        if self.video_path == video_path and isinstance(pts_table, list) and pts_table:
            self._demuxed_pts_table = pts_table

    def _stop_waveform_worker(self) -> None:
        if self._waveform_worker is not None:
            w = self._waveform_worker
            self._waveform_worker = None
            try:
                w.request_cancel()
                w.wait(3000)
            except RuntimeError:
                pass

    def _start_waveform_worker(self, video_path: str, duration_sec: float, has_audio: bool) -> None:
        self._stop_waveform_worker()
        self.timeline.set_waveform(None)
        self._audio_scrub_player.set_waveform(None)
        if not has_audio:
            return
        worker = AudioWaveformWorker(
            video_path=video_path,
            duration_sec=duration_sec,
            target_bins=3000,
            sample_rate=DEFAULT_SCRUB_SAMPLE_RATE,
            retain_scrub_pcm=True,
            parent=self,
        )
        worker.finished_ok.connect(self._on_waveform_ready)
        worker.finished.connect(worker.deleteLater)
        self._waveform_worker = worker
        worker.start()

    def _on_waveform_ready(self, video_path: str, data: object) -> None:
        if self.sender() is self._waveform_worker:
            self._waveform_worker = None
        if self.video_path == video_path:
            self.timeline.set_waveform(data)  # type: ignore[arg-type]
            self._audio_scrub_player.set_waveform(data)  # type: ignore[arg-type]

    def _on_mute_toggled(self, muted: bool) -> None:
        self._audio_player.set_muted(muted)
        self._audio_scrub_player.set_muted(muted)

    def _on_volume_changed(self, volume: float) -> None:
        self._audio_player.set_volume(volume)
        self._audio_scrub_player.set_volume(volume)

    def _on_audio_scrub_toggled(self, enabled: bool) -> None:
        val = bool(enabled)
        self._audio_scrub_enabled = val
        self._audio_scrub_player.set_enabled(val)
        save_audio_scrub_setting(val)
        self.preview.show_warning_toast(
            tr("toast.audio_scrub_enabled" if val else "toast.audio_scrub_disabled"),
            duration_ms=2200,
        )

    def _trigger_scrub_audio(
        self,
        pts: float,
        duration_ms: float = 100.0,
        throttle_ms: float = 65.0,
        anchor: str = "start",
    ) -> None:
        if self._is_playing or self._is_starting_playback or not self._audio_scrub_enabled:
            return
        self._audio_scrub_player.play_snippet(
            timestamp_sec=pts,
            duration_ms=duration_ms,
            throttle_ms=throttle_ms,
            anchor=anchor,
        )

    def _on_timeline_frame_seeked(self, idx: int) -> None:
        was_playing = self._is_playing or self._is_starting_playback
        self.seek_to_frame(idx)
        if was_playing:
            # Suppress accidental scrub snippet from mouse jitter right after clicking timeline to stop
            self._suppress_scrub_audio_until = time.perf_counter() + 0.18
            return
        if self.video_meta is not None and time.perf_counter() >= self._suppress_scrub_audio_until:
            pts = self._pts_for_frame(self._current_frame_idx)
            self._trigger_scrub_audio(pts, duration_ms=100.0, throttle_ms=65.0, anchor="start")

    def _on_segment_edge_previewed(self, seg_id: str, edge: str, new_sec: float) -> None:
        if self.segment_plan is None or self.video_meta is None:
            return
        if self._is_playing or self._is_starting_playback:
            self._stop_playback()
        changed = self.segment_plan.adjust_segment_bounds(
            seg_id,
            new_start=new_sec if edge == "start" else None,
            new_end=new_sec if edge == "end" else None,
        )
        idx = self.segment_plan.segment_index_by_id(seg_id)
        if idx >= 0:
            seg = self.segment_plan.segments[idx]
            actual_sec = seg.start_sec if edge == "start" else seg.end_sec
        else:
            actual_sec = new_sec
        if changed:
            self._clear_preview_transition_state()
            self._sync_segment_ui()
            self._sync_export_context()
        self.seek_to_frame(self._match_frame_index_for_pts(actual_sec))
        self._trigger_scrub_audio(
            actual_sec,
            duration_ms=100.0,
            throttle_ms=65.0,
            anchor="start" if edge == "start" else "end",
        )

    def _on_segment_edge_committed(self, seg_id: str, edge: str, new_sec: float) -> None:
        if self.segment_plan is None or self.video_meta is None:
            return
        if self._is_playing or self._is_starting_playback:
            self._stop_playback()
        changed = self.segment_plan.adjust_segment_bounds(
            seg_id,
            new_start=new_sec if edge == "start" else None,
            new_end=new_sec if edge == "end" else None,
        )
        idx = self.segment_plan.segment_index_by_id(seg_id)
        if idx >= 0:
            seg = self.segment_plan.segments[idx]
            actual_sec = seg.start_sec if edge == "start" else seg.end_sec
        else:
            actual_sec = new_sec
        if changed:
            self._clear_preview_transition_state()
            self._sync_segment_ui()
            self._sync_export_context()
        self.seek_to_frame(self._match_frame_index_for_pts(actual_sec))
        self._commit_undo_snapshot("trim_bounds")
        self._maybe_switch_full_proxy_to_segments()

    def _on_inspector_segment_bounds_changed(
        self, seg_id: str, edge: str, new_sec: float, commit_undo: bool
    ) -> None:
        if self.segment_plan is None or self.video_meta is None or self._restoring_undo:
            return
        if self._is_playing or self._is_starting_playback:
            self._stop_playback()
        changed = self.segment_plan.adjust_segment_bounds(
            seg_id,
            new_start=new_sec if edge == "start" else None,
            new_end=new_sec if edge == "end" else None,
        )
        idx = self.segment_plan.segment_index_by_id(seg_id)
        if idx >= 0:
            seg = self.segment_plan.segments[idx]
            actual_sec = seg.start_sec if edge == "start" else seg.end_sec
        else:
            actual_sec = new_sec
        if changed:
            self._clear_preview_transition_state()
            self._sync_segment_ui()
            self._sync_export_context()
            if commit_undo:
                self._commit_undo_snapshot("trim_bounds")
            else:
                self._schedule_undo_snapshot("trim_bounds")
        elif commit_undo and self._undo_debounce_timer.isActive():
            self._commit_undo_snapshot("trim_bounds")
        # Live Scrub: always jump preview to latest boundary frame & audition 120ms directional audio
        self.seek_to_frame(self._match_frame_index_for_pts(actual_sec))
        self._trigger_scrub_audio(
            actual_sec,
            duration_ms=120.0,
            throttle_ms=35.0,
            anchor="start" if edge == "start" else "end",
        )
        if changed and commit_undo:
            self._maybe_switch_full_proxy_to_segments()

    def _on_segment_preview_edge_requested(self, seg_id: str, which: str) -> None:
        """One-click 2.5s A/V audition of a segment's head (In) or tail (Out, with Outro fade)."""
        if self.segment_plan is None or self.video_meta is None:
            return
        idx = self.segment_plan.segment_index_by_id(seg_id)
        if idx < 0:
            return
        seg = self.segment_plan.segments[idx]
        if not seg.enabled:
            return
        if which == "tail":
            start_pts = max(seg.start_sec, seg.end_sec - EDGE_PREVIEW_DURATION_SEC)
            stop_pts = seg.end_sec
        else:
            start_pts = seg.start_sec
            stop_pts = min(seg.end_sec, seg.start_sec + EDGE_PREVIEW_DURATION_SEC)
        if self._is_playing or self._is_starting_playback:
            self._stop_playback()
        self._start_playback(override_start_pts=start_pts, stop_at_pts=stop_pts)

    def _on_segment_label_changed(self, seg_idx: int, label: str) -> None:
        if self.segment_plan is None:
            return
        if self.segment_plan.set_segment_label(seg_idx, label):
            self.inspector.refresh_export_mode_preview()
            self._schedule_undo_snapshot("trim_label")

    def _on_segment_jump_requested(self, start_sec: float) -> None:
        if self.video_meta is None:
            return
        idx = self._match_frame_index_for_pts(start_sec)
        self.seek_to_frame(idx)

    def _on_segment_reset_requested(self) -> None:
        if self.segment_plan is None:
            return
        changed = self.segment_plan.reset_full()
        self._apply_trim_mutation(changed, "trim_reset")

    def _on_transition_changed(self, trans_type: str, duration_sec: float) -> None:
        if self.segment_plan is None:
            return
        if self.segment_plan.set_transition(trans_type, duration_sec):
            self._clear_preview_transition_state()
            self._sync_export_context()
            self._schedule_undo_snapshot("trim_transition")
            if not self._is_playing:
                self._render_current_frame()

    def _on_master_fade_changed(
        self,
        intro_enabled: bool,
        intro_sec: float,
        outro_enabled: bool,
        outro_sec: float,
    ) -> None:
        if self.segment_plan is not None:
            self.segment_plan.set_master_fade(
                intro_enabled=intro_enabled,
                intro_sec=intro_sec,
                outro_enabled=outro_enabled,
                outro_sec=outro_sec,
            )
            self._sync_export_context()
            if not self._is_playing:
                self._render_current_frame()

    def _on_export_mode_changed(self, mode_str: str) -> None:
        if self.segment_plan is None:
            return
        if self.segment_plan.set_export_mode(mode_str):
            self._sync_export_context()
            self._commit_undo_snapshot("export_mode")

    def _cleanup_preview_proxy(self) -> None:
        self._auto_proxy_timer.stop()
        self._proxy_resume_timer.stop()
        self._proxy_deferred_until_pause = False
        if self._proxy_worker is not None:
            w = self._proxy_worker
            self._proxy_worker = None
            self._proxy_cancelled_silently = True
            try:
                w.request_cancel()
                w.wait(3000)
            except RuntimeError:
                pass
        if self._preview_proxy_map is not None:
            self._preview_proxy_map.cleanup()
            self._preview_proxy_map = None
        for sp in self._proxy_partial_spans:
            cleanup_preview_proxy(sp.proxy_path)
        self._proxy_partial_spans.clear()
        if self._preview_proxy_path:
            cleanup_preview_proxy(self._preview_proxy_path)
            self._preview_proxy_path = None
        self._preview_proxy_enabled = False
        self._preview_proxy_baked_sdr = True
        self._scrubber_async.set_proxy_map(None, False)
        self.preview.set_proxy_state("disabled" if self.video_meta is None else "idle")

    def _yield_proxy_worker_for_heavy_task(self) -> None:
        """Silently cancel background proxy generation so AI tracking or export gets full GPU/CPU."""
        self._auto_proxy_timer.stop()
        self._proxy_resume_timer.stop()
        self._proxy_deferred_until_pause = False
        if self._proxy_worker is not None:
            w = self._proxy_worker
            self._proxy_worker = None
            self._proxy_cancelled_silently = True
            try:
                w.request_cancel()
                w.wait(2500)
            except RuntimeError:
                pass
            for sp in getattr(w, "partial_spans", []):
                if sp not in self._proxy_partial_spans and Path(sp.proxy_path).is_file():
                    self._proxy_partial_spans.append(sp)
            self._refresh_proxy_idle_or_active_button()

    def _yield_proxy_for_playback(self) -> None:
        """Pause/yield background proxy build while live playback runs so NVDEC & CPU stay 100% free."""
        self._auto_proxy_timer.stop()
        self._proxy_resume_timer.stop()
        if self._proxy_worker is None or not self._proxy_worker.isRunning():
            return
        w = self._proxy_worker
        self._proxy_worker = None
        self._proxy_cancelled_silently = True
        self._proxy_deferred_until_pause = True
        try:
            w.request_cancel()
            w.wait(1200)
        except RuntimeError:
            pass
        for sp in getattr(w, "partial_spans", []):
            if sp not in self._proxy_partial_spans and Path(sp.proxy_path).is_file():
                self._proxy_partial_spans.append(sp)
        self._refresh_proxy_idle_or_active_button()

    def _refresh_proxy_idle_or_active_button(self) -> None:
        if self.video_meta is None:
            self.preview.set_proxy_state("disabled")
        elif self._preview_proxy_map is not None and bool(self._preview_proxy_map):
            self.preview.set_proxy_state(
                "active" if self._preview_proxy_enabled else "bypassed",
                is_segmented=not self._preview_proxy_map.is_full,
            )
        else:
            self.preview.set_proxy_state("idle")

    def _maybe_switch_full_proxy_to_segments(self) -> None:
        """If full-video proxy is still early (<65%) and user trimmed heavily (<75%), switch to kept segments."""
        if (
            self._proxy_worker is None
            or not self._proxy_worker.isRunning()
            or self._proxy_worker.is_segmented
            or self.video_meta is None
            or self.segment_plan is None
        ):
            return
        if self._proxy_worker.last_progress_pct >= 65:
            return
        target_ranges = compute_proxy_target_ranges(
            self.segment_plan,
            self.video_meta.duration,
            full_coverage_ratio=0.75,
        )
        if not target_ranges:
            return
        w = self._proxy_worker
        self._proxy_worker = None
        self._proxy_cancelled_silently = True
        try:
            w.request_cancel()
            w.wait(1500)
        except RuntimeError:
            pass
        if self._is_playing or self._is_starting_playback:
            self._proxy_deferred_until_pause = True
            self._refresh_proxy_idle_or_active_button()
            return
        self._start_proxy_generation(auto=True, target_ranges=target_ranges)

    def _on_proxy_resume_timeout(self) -> None:
        if (
            not self._proxy_deferred_until_pause
            or self._is_playing
            or self._is_starting_playback
            or not self.video_path
            or self.video_meta is None
            or self._proxy_worker is not None
            or self._export_worker is not None
            or self._relock_worker is not None
            or self._exclude_worker is not None
        ):
            return
        self._proxy_deferred_until_pause = False
        self._start_proxy_generation(auto=True)

    def _on_proxy_rebuild_segments_requested(self) -> None:
        if not self.video_path or self.video_meta is None:
            return
        if self._proxy_worker is not None and self._proxy_worker.isRunning():
            return
        target_ranges = compute_proxy_target_ranges(
            self.segment_plan,
            self.video_meta.duration,
            full_coverage_ratio=0.95,
        )
        self._start_proxy_generation(auto=False, target_ranges=target_ranges, force_rebuild=True)

    def _on_auto_proxy_toggled(self, enabled: bool) -> None:
        self._auto_proxy_enabled = bool(enabled)
        save_auto_proxy_setting(self._auto_proxy_enabled)
        if not self._auto_proxy_enabled:
            self._auto_proxy_timer.stop()
            self._proxy_resume_timer.stop()
            self._proxy_deferred_until_pause = False
            self.preview.show_warning_toast(tr("toast.auto_proxy_disabled"), duration_ms=2600)
        else:
            self.preview.show_warning_toast(tr("toast.auto_proxy_enabled"), duration_ms=2600)
            if (
                self.video_meta is not None
                and not self._preview_proxy_path
                and self._proxy_worker is None
                and not self._is_playing
                and not self._is_starting_playback
                and should_auto_generate_proxy(self.video_meta)
            ):
                self._auto_proxy_timer.start(400)

    def _on_auto_proxy_timeout(self) -> None:
        if (
            not self._auto_proxy_enabled
            or self._is_playing
            or self._is_starting_playback
            or not self.video_path
            or self.video_meta is None
            or self._preview_proxy_path is not None
            or self._proxy_worker is not None
            or self._export_worker is not None
            or self._relock_worker is not None
            or self._exclude_worker is not None
        ):
            if self._is_playing or self._is_starting_playback:
                self._proxy_deferred_until_pause = True
            return
        if not should_auto_generate_proxy(self.video_meta):
            return
        self._start_proxy_generation(auto=True)

    def _start_proxy_generation(
        self,
        auto: bool = False,
        target_ranges: list[tuple[float, float]] | None = None,
        force_rebuild: bool = False,
    ) -> None:
        if not self.video_path or self.video_meta is None:
            return
        if self._proxy_worker is not None and self._proxy_worker.isRunning():
            return
        self._auto_proxy_timer.stop()
        self._proxy_resume_timer.stop()
        self._proxy_deferred_until_pause = False

        if target_ranges is None and self.segment_plan is not None:
            target_ranges = compute_proxy_target_ranges(
                self.segment_plan, self.video_meta.duration
            )

        reusable_spans: list[ProxySpan] = []
        if not force_rebuild:
            if self._preview_proxy_map is not None:
                reusable_spans.extend(self._preview_proxy_map.spans)
            reusable_spans.extend(self._proxy_partial_spans)
        existing_map = ProxyCoverageMap(spans=reusable_spans, is_full=False) if reusable_spans else None

        prefer_nvenc = bool((self._encoder_caps or {}).get("h264_nvenc", True))
        self._proxy_cancelled_silently = False
        self._proxy_build_hdr_tonemap = bool(self._hdr_to_sdr_enabled)
        self.preview.set_proxy_state("building", progress=0, is_segmented=bool(target_ranges))
        worker = PreviewProxyWorker(
            source_video=self.video_path,
            video_meta=self.video_meta,
            proxy_max_dim=1280,
            prefer_nvenc=prefer_nvenc,
            hdr_tonemap=self._proxy_build_hdr_tonemap,
            target_ranges=target_ranges,
            existing_map=existing_map,
            low_priority=True,
            parent=self,
        )
        worker.progress.connect(
            lambda pct, _seg=bool(target_ranges): self.preview.set_proxy_state(
                "building", progress=pct, is_segmented=_seg
            )
        )
        worker.finished_map.connect(self._on_proxy_map_ready)
        worker.cancelled.connect(self._on_proxy_cancelled)
        worker.failed.connect(self._on_proxy_failed)
        worker.finished.connect(worker.deleteLater)
        self._proxy_worker = worker
        worker.start()

    def _on_proxy_button_clicked(self) -> None:
        # Cancel if currently building
        if self._proxy_worker is not None and self._proxy_worker.isRunning():
            self._proxy_cancelled_silently = False
            self._proxy_deferred_until_pause = False
            self._proxy_worker.request_cancel()
            return
        # Toggle bypass/active if proxy already exists for current video
        has_valid_proxy = bool(
            self._preview_proxy_map is not None and bool(self._preview_proxy_map)
        ) or bool(self._preview_proxy_path and Path(self._preview_proxy_path).is_file())
        if has_valid_proxy:
            self._preview_proxy_enabled = not self._preview_proxy_enabled
            is_seg = bool(self._preview_proxy_map is not None and not self._preview_proxy_map.is_full)
            self.preview.set_proxy_state(
                "active" if self._preview_proxy_enabled else "bypassed",
                is_segmented=is_seg,
            )
            if self._preview_proxy_map is not None:
                self._scrubber_async.set_proxy_map(
                    self._preview_proxy_map, self._preview_proxy_enabled
                )
            else:
                start_off = (
                    float(getattr(self.video_meta, "video_start_time", 0.0) or 0.0)
                    if self.video_meta is not None
                    else 0.0
                )
                self._scrubber_async.set_proxy(
                    self._preview_proxy_path,
                    self._preview_proxy_enabled,
                    start_off,
                    proxy_baked_sdr=self._preview_proxy_baked_sdr,
                )
            self._frame_cache.clear(only_normal=True)
            self._last_played_frame = None
            if self._is_playing or self._is_starting_playback:
                self._stop_playback()
                self._start_playback()
            elif self.video_meta is not None:
                self._render_current_frame()
            return
        self._start_proxy_generation(auto=False)

    def _on_proxy_map_ready(self, proxy_map_obj: object) -> None:
        if self.sender() is self._proxy_worker:
            self._proxy_worker = None
        else:
            self._proxy_worker = None
        if not isinstance(proxy_map_obj, ProxyCoverageMap) or not proxy_map_obj:
            return
        new_paths = set(proxy_map_obj.all_paths())
        if self._preview_proxy_map is not None:
            for old_p in self._preview_proxy_map.all_paths():
                if old_p not in new_paths:
                    cleanup_preview_proxy(old_p)
        for sp in self._proxy_partial_spans:
            if sp.proxy_path not in new_paths:
                cleanup_preview_proxy(sp.proxy_path)
        self._proxy_partial_spans.clear()

        self._preview_proxy_map = proxy_map_obj
        self._preview_proxy_path = proxy_map_obj.primary_path
        self._preview_proxy_enabled = True
        self._preview_proxy_baked_sdr = bool(proxy_map_obj.baked_sdr)
        self._scrubber_async.set_proxy_map(proxy_map_obj, True)
        self._frame_cache.clear(only_normal=True)
        self._last_played_frame = None
        is_seg = not proxy_map_obj.is_full
        self.preview.set_proxy_state("active", is_segmented=is_seg)
        self.preview.show_warning_toast(
            tr("toast.proxy_ready_segments" if is_seg else "toast.proxy_ready"),
            duration_ms=2800,
        )
        # Never interrupt active playback when background proxy finishes; next seek/play uses it seamlessly
        if not self._is_playing and not self._is_starting_playback and self.video_meta is not None:
            self._render_current_frame()

    def _on_proxy_ready(self, proxy_path: str) -> None:
        dur = float(self.video_meta.duration) if self.video_meta is not None else 0.0
        off = float(getattr(self.video_meta, "video_start_time", 0.0) or 0.0) if self.video_meta else 0.0
        pmap = ProxyCoverageMap.from_single_file(
            proxy_path=proxy_path,
            duration_sec=dur,
            source_start_offset=off,
            baked_sdr=bool(self._proxy_build_hdr_tonemap),
        )
        self._on_proxy_map_ready(pmap)

    def _on_proxy_cancelled(self) -> None:
        if self.sender() is self._proxy_worker:
            self._proxy_worker = None
        silent = self._proxy_cancelled_silently
        self._proxy_cancelled_silently = False
        self._refresh_proxy_idle_or_active_button()
        if not silent:
            self.preview.show_warning_toast(tr("toast.proxy_cancelled"), duration_ms=2200)

    def _on_proxy_failed(self, err: str) -> None:
        if self.sender() is self._proxy_worker:
            self._proxy_worker = None
        self._proxy_cancelled_silently = False
        self._refresh_proxy_idle_or_active_button()
        self.preview.show_warning_toast(tr("toast.proxy_failed", err=err), duration_ms=4500)

    def _on_hdr_tonemap_toggled(self, enabled: bool) -> None:
        val = bool(enabled)
        self._hdr_to_sdr_enabled = val
        self.inspector.set_hdr_to_sdr_enabled(val)
        self._scrubber_async.set_hdr_tonemap(val)
        if self._proxy_reader is not None and self.video_path and self.video_meta is not None:
            try:
                self._proxy_reader.close()
            except Exception:
                pass
            self._proxy_reader = VideoReader(
                self.video_path, precomputed_meta=self.video_meta, hdr_tonemap=val
            )
        self._frame_cache.clear()
        self._hires_cache = None
        self._last_played_frame = None
        self.preview.show_warning_toast(
            tr("toast.hdr_sdr_toggled_on" if val else "toast.hdr_sdr_toggled_off"),
            duration_ms=2600,
        )
        if self._is_playing or self._is_starting_playback:
            self._stop_playback()
            self._start_playback()
        elif self.video_meta is not None:
            self._render_current_frame()
        if not self._restoring_undo:
            self._commit_undo_snapshot("hdr_to_sdr")

    def _close_proxy_reader(self) -> None:
        if self._play_stream is not None:
            self._play_stream.close()
            self._play_stream = None
        if self._proxy_reader is not None:
            self._proxy_reader.close()
            self._proxy_reader = None

    # ------------------------------------------------------------------
    # Aspect & Resolution Controls
    # ------------------------------------------------------------------

    def _populate_resolutions(self, aspect: str) -> None:
        self.combo_res.blockSignals(True)
        self.combo_res.clear()
        is_custom_ar = aspect == "Custom"
        default_idx = 0
        default_wh = _UI_DEFAULT_RES_BY_ASPECT.get(aspect, ASPECT_PRESETS.get(aspect))
        if not is_custom_ar and aspect in RESOLUTION_PRESETS:
            for idx, (label, w, h) in enumerate(RESOLUTION_PRESETS[aspect]):
                self.combo_res.addItem(label, (w, h))
                if default_wh is not None and (w, h) == default_wh:
                    default_idx = idx
        self.combo_res.addItem(tr("top.custom"), None)
        self.combo_res.setCurrentIndex(default_idx)
        self.combo_res.blockSignals(False)
        self._sync_custom_res_visibility()

    def _sync_custom_res_visibility(self) -> None:
        data = self.combo_res.currentData()
        show_custom = data is None or self.combo_aspect.currentData() == "Custom"
        self.spin_custom_w.setVisible(show_custom)
        self.lbl_x.setVisible(show_custom)
        self.spin_custom_h.setVisible(show_custom)
        self.lbl_top_custom_ratio.setVisible(show_custom)
        self.inspector.set_custom_resolution_visible(show_custom)
        if show_custom:
            ew = snap_even_dimension(self.spin_custom_w.value(), minimum=320, maximum=4320)
            eh = snap_even_dimension(self.spin_custom_h.value(), minimum=320, maximum=4320)
            self.lbl_top_custom_ratio.setText(format_aspect_ratio_label(ew, eh))
            self.inspector.set_custom_resolution(ew, eh, emit=False)

    def _on_aspect_changed(self) -> None:
        ar = str(self.combo_aspect.currentData())
        self._populate_resolutions(ar)
        if not self._applying_rec_res and not self._restoring_undo and self.video_meta is not None:
            self._refresh_smart_recommendation(apply_now=False)
            self.inspector.mark_export_customized(True)
        self._on_framing_changed()
        if not self._applying_rec_res and not self._restoring_undo:
            self._commit_undo_snapshot("aspect_ratio")

    def _on_res_changed(self) -> None:
        data = self.combo_res.currentData()
        if isinstance(data, tuple) and len(data) == 2:
            self.spin_custom_w.blockSignals(True)
            self.spin_custom_h.blockSignals(True)
            self.spin_custom_w.setValue(int(data[0]))
            self.spin_custom_h.setValue(int(data[1]))
            self.spin_custom_w.blockSignals(False)
            self.spin_custom_h.blockSignals(False)
        self._sync_custom_res_visibility()
        if not self._applying_rec_res and not self._restoring_undo and self.video_meta is not None:
            self._refresh_smart_recommendation(apply_now=False)
            self.inspector.mark_export_customized(True)
        self._on_framing_changed()
        if not self._applying_rec_res and not self._restoring_undo:
            self._commit_undo_snapshot("resolution")

    def _apply_custom_wh_both(self, width: int, height: int, mark_custom: bool = True) -> None:
        ew = snap_even_dimension(width, minimum=320, maximum=4320)
        eh = snap_even_dimension(height, minimum=320, maximum=4320)
        self.spin_custom_w.blockSignals(True)
        self.spin_custom_h.blockSignals(True)
        self.spin_custom_w.setValue(ew)
        self.spin_custom_h.setValue(eh)
        self.spin_custom_w.blockSignals(False)
        self.spin_custom_h.blockSignals(False)
        self.inspector.set_custom_resolution(ew, eh, emit=False)
        self.lbl_top_custom_ratio.setText(format_aspect_ratio_label(ew, eh))
        if mark_custom and not self._applying_rec_res and not self._restoring_undo and self.video_meta is not None:
            self._refresh_smart_recommendation(apply_now=False)
            self.inspector.mark_export_customized(True)
        self._on_framing_changed()

    def _on_manual_res_changed(self) -> None:
        self._apply_custom_wh_both(self.spin_custom_w.value(), self.spin_custom_h.value())
        self._schedule_undo_snapshot("custom_res")

    def _on_inspector_custom_res_changed(self, width: int, height: int) -> None:
        self._apply_custom_wh_both(width, height)
        self._schedule_undo_snapshot("custom_res")

    def _on_custom_ratio_apply(self, ratio_w: float, ratio_h: float) -> None:
        sw = self.video_meta.width if self.video_meta is not None else 1920
        sh = self.video_meta.height if self.video_meta is not None else 1080
        ew, eh = compute_native_resolution_for_ratio(sw, sh, ratio_w, ratio_h)
        self._apply_custom_wh_both(ew, eh)
        self._commit_undo_snapshot("custom_ratio_apply")

    def _on_custom_match_source(self) -> None:
        if self.video_meta is None:
            return
        self._apply_custom_wh_both(self.video_meta.width, self.video_meta.height)
        self._commit_undo_snapshot("custom_match_source")

    def get_output_resolution(self) -> tuple[int, int]:
        data = self.combo_res.currentData()
        if isinstance(data, tuple) and len(data) == 2 and self.combo_aspect.currentData() != "Custom":
            return int(data[0]), int(data[1])
        w = snap_even_dimension(self.spin_custom_w.value(), minimum=320, maximum=4320)
        h = snap_even_dimension(self.spin_custom_h.value(), minimum=320, maximum=4320)
        return w, h

    def get_transform_params(self, frame_idx: int | None = None) -> TransformParams:
        w, h = self.get_output_resolution()
        zoom = self.inspector.sl_zoom.value()
        if frame_idx is not None and self.track_result is not None:
            zooms = getattr(self.track_result, "auto_zooms", None)
            if zooms:
                zi = max(0, min(len(zooms) - 1, int(frame_idx)))
                zoom = float(zooms[zi])
        return TransformParams(
            output_width=w,
            output_height=h,
            zoom=zoom,
            rotation_deg=self.inspector.sl_rotate.value(),
            headroom_x=self.inspector.sl_headroom_x.value(),
            headroom_y=self.inspector.get_headroom_y(),
        )

    # ------------------------------------------------------------------
    # Target Picker & Tracking Integration
    # ------------------------------------------------------------------

    def _open_target_picker(self, use_segments: bool | None = None) -> None:
        if not self.video_path:
            return
        self._stop_playback()
        self._yield_proxy_worker_for_heavy_task()
        self.onboarding_banner.hide()

        keep_ranges: list[tuple[float, float]] | None = None
        if self.segment_plan is not None and not self.segment_plan.is_full_single_segment():
            if use_segments is None or use_segments:
                keep_ranges = self.segment_plan.enabled_ranges()

        def _ranges_equal(
            a: list[tuple[float, float]] | None, b: list[tuple[float, float]] | None
        ) -> bool:
            if a is None and b is None:
                return True
            if a is None or b is None or len(a) != len(b):
                return False
            return all(abs(x[0] - y[0]) <= 0.05 and abs(x[1] - y[1]) <= 0.05 for x, y in zip(a, b))

        reuse_kfs = (
            self.keyframes
            if _ranges_equal(keep_ranges, self._keyframes_keep_ranges)
            else []
        )

        dlg = TargetPickerDialog(
            video_path=self.video_path,
            video_meta=self.video_meta,
            keyframes=reuse_kfs,
            detector=self.detector,
            reid_extractor=self.reid_extractor,
            face_extractor=self.face_extractor,
            default_proxy_dim=1280,
            one_euro_min_cutoff=self.inspector.sl_smooth_cutoff.value(),
            deadzone_ratio=self.inspector.sl_deadzone.value() / 100.0,
            keep_ranges=keep_ranges,
            parent=self,
        )
        if dlg.exec() == TargetPickerDialog.DialogCode.Accepted and dlg.track_result is not None:
            self.keyframes = dlg.keyframes
            self._keyframes_keep_ranges = dlg.active_keep_ranges()
            self.detector = dlg.detector
            if dlg.reid_extractor is not None:
                self.reid_extractor = dlg.reid_extractor
            if dlg.face_extractor is not None:
                self.face_extractor = dlg.face_extractor
            self.identity_bank = dlg.identity_bank
            self._session_exclusions.clear()
            self.apply_track_result(dlg.track_result)
        else:
            if dlg.keyframes:
                self.keyframes = dlg.keyframes
                self._keyframes_keep_ranges = dlg.active_keep_ranges()
            if dlg.detector is not None:
                self.detector = dlg.detector

    def apply_track_result(self, track_result: TrackResult) -> None:
        """Load a TrackResult into the studio UI and sync smoothing sliders."""
        self.track_result = track_result
        self.video_meta = track_result.video_meta
        self._hires_settle_timer.stop()
        self._scrubber_async.cancel_pending()
        self._frame_cache.clear()
        self._hires_cache = None
        self._last_played_frame = None
        self.onboarding_banner.hide()
        if self.segment_plan is None:
            self.segment_plan = SegmentPlan.full_video(self.video_meta.duration)
        self.inspector.sl_smooth_cutoff.set_value(
            track_result.config.one_euro_min_cutoff, emit=False
        )
        self.inspector.sl_deadzone.set_value(
            track_result.config.deadzone_ratio * 100.0, emit=False
        )
        if self.inspector.get_stabilization_config().is_active():
            self._recompute_trajectory()
        else:
            setattr(self.track_result, "stabilization_states", [])
            self.stabilization_states = []
        self.timeline.set_track_result(
            track_result,
            len(track_result.frames),
            track_result.video_meta.fps,
        )
        self.btn_export.setEnabled(True)
        self._sync_segment_ui()
        self._sync_export_context()
        self._refresh_smart_cut_suggestion(show_toast=True)
        self._current_frame_idx = 0
        self._clear_preview_transition_state()
        self.timeline.ensure_time_visible(self._pts_for_frame(0), playing=False)
        self._render_current_frame(sync_fallback=True)

    def _refresh_smart_cut_suggestion(self, show_toast: bool = False) -> None:
        if self.track_result is None:
            self._smart_cut_suggestion = None
            self.inspector.set_smart_cut_suggestion(None, has_track=False)
            return
        sugg = analyze_track_for_smart_cuts(
            self.track_result,
            params=self.inspector.get_smart_cut_params(),
            base_plan=self.segment_plan,
        )
        self._smart_cut_suggestion = sugg
        self.inspector.set_smart_cut_suggestion(sugg, has_track=True)
        if show_toast and sugg.has_suggestion:
            mins = int(sugg.total_missing_sec // 60)
            rem = int(round(sugg.total_missing_sec - mins * 60))
            if rem >= 60:
                mins += 1
                rem -= 60
            self.preview.show_warning_toast(
                tr(
                    "toast.smart_cut_detected",
                    gaps=len(sugg.missing_ranges),
                    missing=f"{mins}:{rem:02d}",
                    keep=len(sugg.keep_ranges),
                ),
                duration_ms=4800,
            )

    def _on_apply_smart_cut(self) -> None:
        sugg = self._smart_cut_suggestion
        if sugg is None or not sugg.has_suggestion:
            return
        new_plan = SegmentPlan.from_dict(
            sugg.suggested_plan.to_dict(),
            duration_fallback=self.video_meta.duration if self.video_meta else sugg.duration_sec,
        )
        if self.segment_plan is not None:
            new_plan.transition_type = self.segment_plan.transition_type
            new_plan.transition_duration_sec = self.segment_plan.transition_duration_sec
            new_plan.export_mode = self.segment_plan.export_mode
            new_plan.set_master_fade(
                intro_enabled=self.segment_plan.intro_fade_enabled,
                intro_sec=self.segment_plan.intro_fade_sec,
                outro_enabled=self.segment_plan.outro_fade_enabled,
                outro_sec=self.segment_plan.outro_fade_sec,
            )
        self.segment_plan = new_plan
        self._sync_segment_ui()
        self._sync_export_context()
        self._commit_undo_snapshot("smart_cut_apply")
        self.preview.show_warning_toast(
            tr("toast.smart_cut_applied", n=len(new_plan.enabled_segments())),
            duration_ms=3000,
        )

    def _recompute_trajectory(self) -> None:
        if self.track_result is None:
            self.stabilization_states = []
            return
        recompute_smoothing(
            self.track_result,
            one_euro_min_cutoff=self.inspector.sl_smooth_cutoff.value(),
            deadzone_ratio=self.inspector.sl_deadzone.value() / 100.0,
        )
        stab_cfg = self.inspector.get_stabilization_config()
        if stab_cfg.is_active():
            res = apply_stabilization_to_track(
                self.track_result,
                self.get_transform_params(),
                stab_cfg,
            )
            self.stabilization_states = res.states if res is not None else []
        else:
            setattr(self.track_result, "stabilization_states", [])
            self.stabilization_states = []

    def _flush_recompute_trajectory(self) -> None:
        if self._traj_timer.isActive():
            self._traj_timer.stop()
        if self.track_result is not None and self.inspector.get_stabilization_config().is_active():
            self._recompute_trajectory()
            self._render_current_frame()

    def _on_framing_changed(self) -> None:
        self.inspector.refresh_vertical_stabilize_hint()
        self._sync_export_context()
        self._render_current_frame()
        if self.track_result is not None and self.inspector.get_stabilization_config().is_active():
            self._traj_timer.start(40)

    def _populate_top_export_combo(self) -> None:
        self.combo_export_preset.blockSignals(True)
        self.combo_export_preset.clear()
        labels = [
            ("H.264 8-bit (.mp4)", ExportCodec.H264_8BIT.value),
            ("H.265 8-bit (.mp4)", ExportCodec.HEVC_8BIT.value),
            ("H.265 10-bit (.mp4)", ExportCodec.HEVC_10BIT.value),
            ("ProRes 422 Proxy (.mov)", ExportCodec.PRORES_422_PROXY.value),
            ("ProRes 422 LT (.mov)", ExportCodec.PRORES_422_LT.value),
            ("ProRes 422 Std (.mov)", ExportCodec.PRORES_422_STANDARD.value),
            ("DNxHR SQ (.mov)", ExportCodec.DNXHR_SQ.value),
            ("DNxHR HQ (.mov)", ExportCodec.DNXHR_HQ.value),
            ("DNxHR HQX 10-bit (.mov)", ExportCodec.DNXHR_HQX.value),
            ("AV1 (.mp4)", ExportCodec.AV1.value),
        ]
        for label, val in labels:
            self.combo_export_preset.addItem(label, val)
        idx = self.combo_export_preset.findData(ExportCodec.HEVC_8BIT.value)
        if idx >= 0:
            self.combo_export_preset.setCurrentIndex(idx)
        self.combo_export_preset.blockSignals(False)

    def _start_encoder_probe(self) -> None:
        if self._probe_worker is not None:
            return
        worker = EncoderProbeWorker(parent=self)
        worker.finished_ok.connect(self._on_encoder_probe_done)
        worker.finished.connect(worker.deleteLater)
        self._probe_worker = worker
        worker.start()

    def _on_preview_compare_changed(self, bypass: bool) -> None:
        self.inspector.set_compare_checked(self.preview.btn_compare.isChecked())
        self._render_current_frame()

    def _on_scope_mode_changed(self, mode: str) -> None:
        is_vec = mode == "vectorscope"
        if not is_vec:
            self.preview.set_skin_roi_mode(False)
        self.preview.set_skin_roi_visible(is_vec and self.preview.skin_roi is not None)
        if self.preview.last_graded_bgr is not None:
            self.inspector.update_scope(self.preview.last_graded_bgr)

    def _on_preview_skin_roi_changed(self, roi: object) -> None:
        self.inspector.color_scope.set_skin_roi(roi)  # type: ignore[arg-type]
        if self.preview.last_graded_bgr is not None:
            self.inspector.update_scope(self.preview.last_graded_bgr)

    def _on_clear_skin_roi(self) -> None:
        self.preview.clear_skin_roi(emit=False)
        self.preview.set_skin_roi_mode(False)
        self.inspector.color_scope.set_skin_roi(None)
        if self.preview.last_graded_bgr is not None:
            self.inspector.update_scope(self.preview.last_graded_bgr)

    def _on_encoder_probe_done(self, caps: dict[str, bool]) -> None:
        if self._probe_worker is not None and (
            self.sender() is self._probe_worker or self._probe_worker.isFinished()
        ):
            self._probe_worker = None
        self._encoder_caps = dict(caps)
        self.inspector.set_encoder_capabilities(caps)
        # Update recommendation backend metadata without overwriting user-customized settings
        if self.video_meta is not None:
            self._refresh_smart_recommendation(apply_now=False)

    def _refresh_smart_recommendation(self, apply_now: bool = False) -> None:
        if self.video_meta is None:
            self.inspector.set_smart_recommendation(None, apply_now=False)
            return
        aspect = str(self.combo_aspect.currentData() or "9:16")
        custom_size = self.get_output_resolution() if aspect == "Custom" else None
        rec = recommend_export_profile(
            self.video_meta,
            aspect_ratio=aspect,
            encoder_caps=self._encoder_caps,
            custom_size=custom_size,
        )
        self._applying_rec_res = apply_now
        try:
            self.inspector.set_smart_recommendation(rec, apply_now=apply_now)
        finally:
            self._applying_rec_res = False

    def _on_reapply_recommendation(self) -> None:
        if self.video_meta is None:
            return
        self._refresh_smart_recommendation(apply_now=True)

    def _sync_export_context(self) -> None:
        w, h = self.get_output_resolution()
        eff_dur: float | None = None
        if self.segment_plan is not None and not self.segment_plan.is_full_single_segment():
            eff_dur = self.segment_plan.effective_duration_sec()
        src_stem = Path(self.video_path).stem if self.video_path else None
        self.inspector.set_export_context(
            self.video_meta, w, h, effective_duration_sec=eff_dur, source_stem=src_stem
        )

    def _on_top_export_combo_changed(self) -> None:
        raw = str(self.combo_export_preset.currentData() or ExportCodec.HEVC_8BIT.value)
        try:
            codec = ExportCodec(raw)
        except Exception:
            codec = preset_to_codec(raw)
        self.inspector.set_export_codec(codec, emit=False)
        if not self._restoring_undo and self.video_meta is not None:
            self.inspector.mark_export_customized(True)
        if not self._restoring_undo:
            self._commit_undo_snapshot("export_codec")

    def _on_inspector_export_changed(self) -> None:
        codec_val = self.inspector.get_export_codec().value
        idx = self.combo_export_preset.findData(codec_val)
        if idx >= 0 and self.combo_export_preset.currentIndex() != idx:
            self.combo_export_preset.blockSignals(True)
            self.combo_export_preset.setCurrentIndex(idx)
            self.combo_export_preset.blockSignals(False)

    def _on_export_resolution_requested(self, aspect: str, width: int, height: int) -> None:
        idx_ar = self.combo_aspect.findData(aspect)
        if idx_ar >= 0:
            self.combo_aspect.setCurrentIndex(idx_ar)
        matched = False
        for i in range(self.combo_res.count()):
            data = self.combo_res.itemData(i)
            if isinstance(data, tuple) and data == (width, height):
                self.combo_res.setCurrentIndex(i)
                matched = True
                break
        if not matched:
            custom_idx = self.combo_res.findData(None)
            if custom_idx >= 0:
                self.combo_res.setCurrentIndex(custom_idx)
            self.spin_custom_w.setValue(int(width))
            self.spin_custom_h.setValue(int(height))
        self._sync_export_context()

    def _on_smoothing_changed(self) -> None:
        if self.track_result is None:
            return
        self._recompute_trajectory()
        self._render_current_frame()

    # ------------------------------------------------------------------
    # Proxy Frame Access, Playback & Scrubbing
    # ------------------------------------------------------------------

    def _total_frames(self) -> int:
        if self.track_result is not None:
            return len(self.track_result.frames)
        if self.video_meta is not None:
            return max(1, self.video_meta.frame_count_estimate)
        return 0

    def _pts_for_frame(self, idx: int) -> float:
        if self.track_result is not None and 0 <= idx < len(self.track_result.frames):
            return self.track_result.frames[idx].pts
        fps = (self.video_meta.fps if self.video_meta else 30.0) or 30.0
        return idx / fps

    def _center_and_state_for_frame(self, idx: int) -> tuple[tuple[float, float], str]:
        if self.track_result is not None and self.track_result.frames:
            clamped = max(0, min(len(self.track_result.frames) - 1, idx))
            tf = self.track_result.frames[clamped]
            return tf.smoothed_center, tf.state
        if self.video_meta is not None:
            return (self.video_meta.width * 0.5, self.video_meta.height * 0.5), "untracked"
        return (0.0, 0.0), ""

    def _tracking_status_for_frame(self, idx: int) -> str:
        """Map frame tracking & stabilization state to minimal pill status."""
        if self.track_result is None or not self.track_result.frames:
            return ""
        clamped = max(0, min(len(self.track_result.frames) - 1, idx))
        st = self.track_result.frames[clamped].state
        if st == "untracked_disabled":
            return ""
        if st in ("occluded", "bridged"):
            return "lost"
        if 0 <= clamped < len(self.stabilization_states):
            stab = self.stabilization_states[clamped]
            if stab == "LOCKED":
                return "locked"
            if stab == "FOLLOWING":
                return "following"
        if st in ("locked_face", "locked_body", "locked_manual", "interpolated"):
            return "locked"
        return ""

    def _clear_preview_transition_state(self) -> None:
        self._play_seg_id = None
        self._dissolve_from_bgr = None
        self._dissolve_start_pts = 0.0
        self._dissolve_dur = 0.0

    def _capture_dissolve_tail(self, prev_seg_id: str | None, next_pts: float) -> None:
        plan = self.segment_plan
        if (
            plan is None
            or plan.export_mode != ExportMode.MERGE
            or plan.transition_type != TransitionType.CROSS_DISSOLVE
        ):
            return
        tail = self.preview.last_clean_graded_bgr
        if tail is None:
            return
        enabled = plan.enabled_segments()
        if len(enabled) < 2:
            return
        next_idx = -1
        for i, seg in enumerate(enabled):
            if seg.start_sec - 0.05 <= next_pts <= seg.end_sec + 0.05:
                next_idx = i
                break
        if next_idx <= 0:
            return
        prev_seg = enabled[next_idx - 1]
        if prev_seg_id is not None and prev_seg.seg_id != prev_seg_id:
            return
        d = clamp_transition_duration(
            plan.transition_duration_sec, prev_seg.duration_sec, enabled[next_idx].duration_sec
        )
        if d <= 1e-4:
            return
        self._dissolve_from_bgr = tail.copy()
        self._dissolve_start_pts = float(next_pts)
        self._dissolve_dur = float(d)

    def _compute_preview_transition(
        self, pts: float, is_playing: bool
    ) -> tuple[PreviewTransitionEffect | None, np.ndarray | None]:
        plan = self.segment_plan
        if plan is None or plan.export_mode != ExportMode.MERGE:
            return None, None
        if plan.transition_type in (TransitionType.DIP_BLACK, TransitionType.DIP_WHITE):
            eff = evaluate_preview_dip(plan, pts)
            return (eff if eff.kind != "none" else None), None
        if (
            plan.transition_type == TransitionType.CROSS_DISSOLVE
            and is_playing
            and self._dissolve_from_bgr is not None
            and self._dissolve_dur > 1e-4
        ):
            elapsed = float(pts) - self._dissolve_start_pts
            if 0.0 <= elapsed < self._dissolve_dur:
                w = max(0.0, min(1.0, elapsed / self._dissolve_dur))
                return PreviewTransitionEffect("cross_dissolve", w), self._dissolve_from_bgr
            self._dissolve_from_bgr = None
            self._dissolve_dur = 0.0
        return None, None

    def _on_scrubber_thread_frame_ready(
        self, gen: int, idx: int, pts: float, bgr: np.ndarray, high_res: bool
    ) -> None:
        self._async_frame_ready.emit(gen, idx, pts, bgr, high_res)

    def _is_scrubber_dragging(self) -> bool:
        return self.timeline.scrubber._drag_mode in ("seek", "edge")

    def _on_async_frame_ready(
        self, gen: int, idx: int, pts: float, bgr: object, high_res: bool
    ) -> None:
        if not isinstance(bgr, np.ndarray) or self.video_meta is None:
            return
        if gen != self._scrubber_async.generation:
            return
        self._frame_cache.put(idx, pts, bgr, high_res=high_res)
        if high_res:
            self._hires_cache = (idx, pts, bgr)
        if self._is_playing:
            return
        dragging = self._is_scrubber_dragging()
        if high_res:
            if (
                idx != self._current_frame_idx
                or dragging
                or not self.preview.needs_high_res_preview()
            ):
                return
            self._render_frame_bgr(idx, pts, bgr, is_hires=True, sync_playhead=True)
            return
        if idx == self._current_frame_idx:
            self._render_frame_bgr(idx, pts, bgr, is_hires=False, sync_playhead=True)
        elif dragging:
            self._render_frame_bgr(idx, pts, bgr, is_hires=False, sync_playhead=False)

    def _on_high_res_needed_changed(self, need_hi: bool) -> None:
        if self._is_playing or self.video_meta is None:
            return
        if need_hi:
            if self._is_scrubber_dragging():
                self._hires_settle_timer.start(150)
            else:
                self._request_hires_for_current()
        else:
            self._hires_settle_timer.stop()
            self._scrubber_async.cancel_pending()
            self._render_current_frame()

    def _on_hires_settle_timeout(self) -> None:
        if self._is_playing or self.video_meta is None:
            return
        if not self.preview.needs_high_res_preview():
            return
        if self._is_scrubber_dragging():
            # User still holding mouse on scrubber or segment edge; wait until settled
            self._hires_settle_timer.start(120)
            return
        self._request_hires_for_current()

    def _request_hires_for_current(self) -> None:
        if self.video_meta is None or self._is_playing:
            return
        idx = self._current_frame_idx
        cached_hi = self._frame_cache.get(idx, high_res=True)
        if cached_hi is not None:
            self._render_frame_bgr(idx, cached_hi[0], cached_hi[1], is_hires=True)
            return
        self._scrubber_async.request(idx, self._pts_for_frame(idx), high_res=True)

    def _cache_put(self, idx: int, pts: float, bgr: np.ndarray, high_res: bool = False) -> None:
        self._frame_cache.put(idx, pts, bgr, high_res=high_res)

    def _get_proxy_frame(self, idx: int) -> tuple[float, np.ndarray] | None:
        cached = self._frame_cache.get(idx, high_res=False)
        if cached is not None:
            return cached
        if self._proxy_reader is None:
            return None
        pts = self._pts_for_frame(idx)
        fdata = self._proxy_reader.read_frame_at_time(
            pts, proxy_max_dim=1280, seek_back_margin=0.0, allow_sequential=True
        )
        if fdata is None or fdata.bgr is None:
            return None
        self._cache_put(idx, fdata.pts, fdata.bgr, high_res=False)
        return (fdata.pts, fdata.bgr)

    def _get_frame_for_preview(
        self, idx: int, high_res: bool
    ) -> tuple[float, np.ndarray] | None:
        if high_res and not self._is_playing:
            cached_hi = self._frame_cache.get(idx, high_res=True)
            if cached_hi is not None:
                return cached_hi
            if self._hires_cache is not None and self._hires_cache[0] == idx:
                return (self._hires_cache[1], self._hires_cache[2])
            if self._proxy_reader is not None:
                pts = self._pts_for_frame(idx)
                fdata = self._proxy_reader.read_frame_at_time(
                    pts, proxy_max_dim=1920, seek_back_margin=0.0, allow_sequential=False
                )
                if fdata is not None and fdata.bgr is not None:
                    self._hires_cache = (idx, fdata.pts, fdata.bgr)
                    self._cache_put(idx, fdata.pts, fdata.bgr, high_res=True)
                    return (fdata.pts, fdata.bgr)
        if self._last_played_frame is not None and self._last_played_frame[0] == idx:
            return (self._last_played_frame[1], self._last_played_frame[2])
        return self._get_proxy_frame(idx)

    def _render_frame_bgr(
        self,
        idx: int,
        pts: float,
        bgr: np.ndarray,
        is_hires: bool,
        sync_playhead: bool = True,
    ) -> None:
        if self.video_meta is None:
            return
        center, state = self._center_and_state_for_frame(idx)
        tp = self.get_transform_params(idx)
        try:
            _, info = compute_clamped_affine(
                self.video_meta.width, self.video_meta.height, center, tp
            )
            self.inspector.set_vertical_clamp_hint(
                hit_bottom=bool(info.get("hit_bottom_clamp", 0.0) > 0.5),
                hit_top=bool(info.get("hit_top_clamp", 0.0) > 0.5),
                vertical_slack=float(info.get("vertical_slack", 0.0)),
                zoom=tp.zoom,
            )
        except Exception:
            pass
        trans_eff, diss_bgr = self._compute_preview_transition(pts, is_playing=False)
        fade_gain = evaluate_master_fade_gain(
            self.segment_plan, pts, total_duration_sec=self.video_meta.duration
        )
        self.preview.render_frame(
            source_bgr=bgr,
            src_full_w=self.video_meta.width,
            src_full_h=self.video_meta.height,
            center_full_xy=center,
            transform_params=tp,
            grade_params=self.inspector.get_color_params(),
            watermark_cfg=self.inspector.get_watermark_config(),
            frame_state=state,
            proxy_max_dim_override=1080 if is_hires else 720,
            is_playing=False,
            transition_effect=trans_eff,
            dissolve_from_bgr=diss_bgr,
            tracking_status=self._tracking_status_for_frame(idx),
            master_fade_gain=fade_gain,
        )
        self.inspector.update_scope(self.preview.last_graded_bgr)
        self._last_hist_update_t = time.perf_counter()
        if sync_playhead:
            self.timeline.set_current_frame(idx, pts=pts)
            self.inspector.refresh_trim_active_playhead(pts)

    def _render_current_frame(self, sync_fallback: bool = False) -> None:
        if self.video_meta is None:
            return
        idx = self._current_frame_idx
        actively_scrubbing = self._is_scrubber_dragging()
        wb_active = bool(self.preview.display.eyedropper_active)
        want_hires = (
            (not self._is_playing)
            and self.preview.needs_high_res_preview()
            and (wb_active or not actively_scrubbing)
        )
        # Fast non-blocking cache lookup first
        if want_hires:
            cached_hi = self._frame_cache.get(idx, high_res=True)
            if cached_hi is not None:
                self._render_frame_bgr(idx, cached_hi[0], cached_hi[1], is_hires=True)
                return
            if not sync_fallback:
                cached_lo = self._frame_cache.get(idx, high_res=False)
                if cached_lo is not None:
                    self._render_frame_bgr(idx, cached_lo[0], cached_lo[1], is_hires=False)
                self._scrubber_async.request(idx, self._pts_for_frame(idx), high_res=True)
                return
        else:
            cached_lo = self._frame_cache.get(idx, high_res=False)
            if cached_lo is not None:
                self._render_frame_bgr(idx, cached_lo[0], cached_lo[1], is_hires=False)
                return
            if self._last_played_frame is not None and self._last_played_frame[0] == idx:
                self._render_frame_bgr(
                    idx, self._last_played_frame[1], self._last_played_frame[2], is_hires=False
                )
                return
            if not sync_fallback:
                self._scrubber_async.request(idx, self._pts_for_frame(idx), high_res=False)
                return

        item = self._get_frame_for_preview(idx, high_res=want_hires)
        if item is None:
            return
        self._render_frame_bgr(idx, item[0], item[1], is_hires=want_hires)

    def seek_to_frame(self, idx: int) -> None:
        total = self._total_frames()
        if total <= 0:
            return
        clamped = max(0, min(total - 1, int(idx)))
        self._current_frame_idx = clamped
        cur_pts = self._pts_for_frame(clamped)
        self.timeline.set_current_frame(clamped, pts=cur_pts)
        is_dragging = self._is_scrubber_dragging()
        if not is_dragging:
            self.timeline.ensure_time_visible(cur_pts, playing=False)
        self.inspector.refresh_trim_active_playhead(cur_pts)
        if self._is_playing or self._is_starting_playback:
            self._stop_playback()
        else:
            self._audio_player.set_fade_gain(1.0)
            self._clear_preview_transition_state()

        # UX Refinement #1: During scrubbing (including zoom > 1.5x), always prioritize fast
        # proxy frames so scrubbing stays silky-smooth; asynchronously fetch 4K after 150ms settle.
        need_hi = self.preview.needs_high_res_preview()
        wb_active = bool(self.preview.display.eyedropper_active)
        if need_hi and (not is_dragging) and wb_active:
            cached_hi = self._frame_cache.get(clamped, high_res=True)
            if cached_hi is not None:
                self._hires_settle_timer.stop()
                self._scrubber_async.cancel_pending()
                self._render_frame_bgr(clamped, cached_hi[0], cached_hi[1], is_hires=True)
                return
            cached_lo = self._frame_cache.get(clamped, high_res=False)
            if cached_lo is not None:
                self._render_frame_bgr(clamped, cached_lo[0], cached_lo[1], is_hires=False)
            self._scrubber_async.request(clamped, cur_pts, high_res=True)
            return

        cached_lo = self._frame_cache.get(clamped, high_res=False)
        if cached_lo is not None:
            self._scrubber_async.cancel_pending()
            self._render_frame_bgr(clamped, cached_lo[0], cached_lo[1], is_hires=False)
        else:
            self._scrubber_async.request(clamped, cur_pts, high_res=False)

        if need_hi:
            self._hires_settle_timer.start(150)
        else:
            self._hires_settle_timer.stop()

    def _flush_scrub_seek(self) -> None:
        if self._pending_scrub_idx is None:
            return
        self._current_frame_idx = self._pending_scrub_idx
        self._pending_scrub_idx = None
        self._render_current_frame()

    def step_frame(self, delta: int) -> None:
        self.seek_to_frame(self._current_frame_idx + int(delta))

    def toggle_playback(self) -> None:
        if self._is_playing or self._is_starting_playback:
            self._stop_playback()
        else:
            self._start_playback()

    def _start_playback(
        self,
        override_start_pts: float | None = None,
        stop_at_pts: float | None = None,
    ) -> None:
        if not self.video_path or self.video_meta is None:
            return
        self._audio_scrub_player.stop()
        self._yield_proxy_for_playback()
        self._hires_settle_timer.stop()
        self._scrubber_async.cancel_pending()
        if self._pending_scrub_idx is not None:
            if self._scrub_timer.isActive():
                self._scrub_timer.stop()
            self._current_frame_idx = self._pending_scrub_idx
            self._pending_scrub_idx = None

        if override_start_pts is not None:
            start_pts = max(0.0, min(float(self.video_meta.duration or 0.0), float(override_start_pts)))
            self._current_frame_idx = self._match_frame_index_for_pts(start_pts)
            self.timeline.set_current_frame(self._current_frame_idx, pts=start_pts)
            self.timeline.ensure_time_visible(start_pts, playing=False)
            self.inspector.refresh_trim_active_playhead(start_pts)
        else:
            total = self._total_frames()
            if total > 0 and self._current_frame_idx >= total - 1:
                self._current_frame_idx = 0
            start_pts = self._pts_for_frame(self._current_frame_idx)

            if self.segment_plan is not None and not self.segment_plan.is_full_single_segment():
                resolved = self.segment_plan.resolve_playback_start(start_pts)
                if resolved is None:
                    return
                if abs(resolved - start_pts) > 0.05:
                    start_pts = resolved
                    self._current_frame_idx = self._match_frame_index_for_pts(start_pts)
                    self.timeline.set_current_frame(self._current_frame_idx, pts=start_pts)
                    self.timeline.ensure_time_visible(start_pts, playing=False)
                    self.inspector.refresh_trim_active_playhead(start_pts)

        self._preview_stop_pts = (
            max(start_pts + 0.05, float(stop_at_pts))
            if stop_at_pts is not None
            else None
        )
        self._clear_preview_transition_state()
        if self.segment_plan is not None and self.segment_plan.segments:
            sidx = self.segment_plan.find_segment_index_at(start_pts, strict=True)
            self._play_seg_id = self.segment_plan.segments[sidx].seg_id if sidx >= 0 else None
        self._last_hist_update_t = 0.0
        self._is_playing = False
        self._is_starting_playback = True
        self.timeline.set_play_loading(True)
        self._launch_playback_start_worker(start_pts)

    def _launch_playback_start_worker(self, start_pts: float) -> None:
        if self.video_path is None or self.video_meta is None:
            self._is_starting_playback = False
            self.timeline.set_playing(False)
            return

        if self._play_stream is not None:
            self._play_stream.close(async_cleanup=True)
            self._play_stream = None

        # Detach any previous startup worker without blocking UI thread
        self._playback_generation += 1
        gen = self._playback_generation
        if self._playback_start_worker is not None:
            old_w = self._playback_start_worker
            self._playback_start_worker = None
            self._orphan_playback_workers.add(old_w)
            try:
                old_w.request_cancel()
            except RuntimeError:
                self._orphan_playback_workers.discard(old_w)

        pts_table: list[float] | None
        if self.track_result is not None and self.track_result.frames:
            pts_table = [tf.pts for tf in self.track_result.frames]
            need_demux_pts = False
        else:
            pts_table = self._demuxed_pts_table
            need_demux_pts = pts_table is None

        src_is_hdr = bool(self.video_meta.is_hdr_source())
        resolved_span: ProxySpan | None = None
        if self._preview_proxy_enabled:
            if self._preview_proxy_map is not None:
                resolved_span = self._preview_proxy_map.resolve(start_pts)
            elif self._preview_proxy_path and Path(self._preview_proxy_path).is_file():
                resolved_span = ProxySpan(
                    src_start=float(getattr(self.video_meta, "video_start_time", 0.0) or 0.0),
                    src_end=float(self.video_meta.duration or 0.0),
                    proxy_path=self._preview_proxy_path,
                    is_full=True,
                    baked_sdr=self._preview_proxy_baked_sdr,
                )
        span_baked_sdr = (
            resolved_span.baked_sdr if resolved_span is not None else self._preview_proxy_baked_sdr
        )
        proxy_hdr_ok = (not src_is_hdr) or (self._hdr_to_sdr_enabled == span_baked_sdr)
        use_proxy_file = bool(resolved_span is not None and proxy_hdr_ok)
        stream_path = resolved_span.proxy_path if (use_proxy_file and resolved_span is not None) else self.video_path
        rot_override = 0 if use_proxy_file else None
        source_start_offset = (
            float(resolved_span.src_start)
            if (use_proxy_file and resolved_span is not None)
            else 0.0
        )
        assert stream_path is not None

        worker = PlaybackStartWorker(
            generation=gen,
            stream_path=stream_path,
            audio_source_path=self.video_path,
            video_meta=self.video_meta,
            start_pts=start_pts,
            pts_table=pts_table,
            need_demux_pts=need_demux_pts,
            source_rotation_override=rot_override,
            source_start_offset=source_start_offset,
            hdr_tonemap=(self._hdr_to_sdr_enabled and not use_proxy_file),
            has_audio=bool(self.video_meta.has_audio),
            audio_backend_available=bool(self._audio_player.backend_available),
            proxy_max_dim=960,
            buffer_size=24,
            parent=self,
        )
        worker.ready.connect(self._on_playback_start_ready)
        worker.failed.connect(self._on_playback_start_failed)
        worker.finished.connect(self._on_playback_worker_finished)
        self._playback_start_worker = worker
        worker.start()

    def _on_playback_worker_finished(self) -> None:
        w = self.sender()
        if w is self._playback_start_worker:
            self._playback_start_worker = None
        if isinstance(w, PlaybackStartWorker):
            self._orphan_playback_workers.discard(w)
            w.deleteLater()

    def _on_playback_start_ready(
        self,
        gen: int,
        start_pts: float,
        stream: object,
        audio_pipe: object,
        pts_table: object,
    ) -> None:
        s_obj = stream if isinstance(stream, PreviewVideoStream) else None
        a_obj = audio_pipe if isinstance(audio_pipe, PreparedAudioPipe) else None
        if (
            gen != self._playback_generation
            or not self._is_starting_playback
            or self.video_meta is None
            or s_obj is None
        ):
            if a_obj is not None:
                a_obj.close()
            if s_obj is not None:
                s_obj.close()
            return

        if (
            isinstance(pts_table, list)
            and pts_table
            and self._demuxed_pts_table is None
            and self.track_result is None
        ):
            self._demuxed_pts_table = pts_table

        if self._play_stream is not None:
            self._play_stream.close(async_cleanup=True)
        self._play_stream = s_obj

        init_fade = evaluate_master_fade_gain(
            self.segment_plan, start_pts, total_duration_sec=self.video_meta.duration
        )
        # Strictly construct & attach QAudioSink on the Qt main thread
        audio_started = (
            self._audio_player.attach_prepared(a_obj, fade_gain=init_fade)
            if a_obj is not None
            else False
        )
        if not audio_started:
            self._audio_player.set_fade_gain(init_fade)
        self._playback_clock.start(start_pts, expect_audio=bool(audio_started))
        self._is_starting_playback = False
        self._is_playing = True
        self.timeline.set_playing(True)
        self._play_timer.start(8)

    def _on_playback_start_failed(self, gen: int, err: str) -> None:
        if gen != self._playback_generation:
            return
        logger.error("Async playback startup failed: %s", err)
        self._stop_playback()

    def _jump_playback_to_pts(self, target_pts: float) -> None:
        if not self._is_playing or self.video_meta is None:
            return
        prev_seg_id = self._play_seg_id
        self._capture_dissolve_tail(prev_seg_id, target_pts)
        self._play_timer.stop()
        self._audio_player.stop(async_cleanup=True)
        self._audio_scrub_player.stop()
        self._audio_player.set_fade_gain(1.0)
        if self._play_stream is not None:
            self._play_stream.close(async_cleanup=True)
            self._play_stream = None
        self._current_frame_idx = self._match_frame_index_for_pts(target_pts)
        if self.segment_plan is not None and self.segment_plan.segments:
            sidx = self.segment_plan.find_segment_index_at(target_pts, strict=True)
            self._play_seg_id = self.segment_plan.segments[sidx].seg_id if sidx >= 0 else None
        self.timeline.set_current_frame(self._current_frame_idx, pts=target_pts)
        self.timeline.ensure_time_visible(target_pts, playing=True)
        self.inspector.refresh_trim_active_playhead(target_pts)
        self._is_playing = False
        self._is_starting_playback = True
        self.timeline.set_play_loading(True)
        self._launch_playback_start_worker(target_pts)

    def _stop_playback(self) -> None:
        was_playing = self._is_playing
        self._playback_generation += 1
        self._is_starting_playback = False
        self._is_playing = False
        self._preview_stop_pts = None
        if self._playback_start_worker is not None:
            old_w = self._playback_start_worker
            self._playback_start_worker = None
            self._orphan_playback_workers.add(old_w)
            try:
                old_w.request_cancel()
            except RuntimeError:
                self._orphan_playback_workers.discard(old_w)
        self._clear_preview_transition_state()
        self._play_timer.stop()
        self._audio_player.stop(async_cleanup=True)
        self._audio_scrub_player.stop()
        self._audio_player.set_fade_gain(1.0)
        if self._play_stream is not None:
            self._play_stream.close(async_cleanup=True)
            self._play_stream = None
        self.timeline.set_playing(False)
        if was_playing:
            if self.preview.needs_high_res_preview():
                self._render_current_frame()
            elif self.preview.last_graded_bgr is not None:
                self.inspector.update_scope(self.preview.last_graded_bgr)
        if self._proxy_deferred_until_pause and self.video_meta is not None:
            self._proxy_resume_timer.start(800)

    def _match_frame_index_for_pts(self, pts: float) -> int:
        if self.track_result is not None and self.track_result.frames:
            frames = self.track_result.frames
            lo, hi = 0, len(frames) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if frames[mid].pts < pts:
                    lo = mid + 1
                else:
                    hi = mid
            if lo > 0 and abs(frames[lo - 1].pts - pts) <= abs(frames[lo].pts - pts):
                return lo - 1
            return lo
        fps = (self.video_meta.fps if self.video_meta else 30.0) or 30.0
        total = self._total_frames()
        est = int(round(pts * fps))
        return max(0, min(max(0, total - 1), est))

    def _on_play_tick(self) -> None:
        if not self._is_playing or self._play_stream is None or self.video_meta is None:
            self._stop_playback()
            return

        self._audio_player.pump()
        self._playback_clock.update_audio_elapsed(self._audio_player.elapsed_sec())
        master_pts = self._playback_clock.current_pts()
        self._play_stream.update_master_pts(master_pts)
        audio_fade_gain = evaluate_master_fade_gain(
            self.segment_plan, master_pts, total_duration_sec=self.video_meta.duration
        )
        self._audio_player.set_fade_gain(audio_fade_gain)

        # Auto-stop for one-click 2.5s Head/Tail edge audition
        if self._preview_stop_pts is not None:
            frame_dt = 1.0 / max(1.0, float(self.video_meta.fps or 30.0))
            stop_target = self._preview_stop_pts
            if master_pts >= stop_target - 0.5 * frame_dt:
                self._stop_playback()
                self._current_frame_idx = self._match_frame_index_for_pts(stop_target)
                self.timeline.set_current_frame(self._current_frame_idx, pts=stop_target)
                self.inspector.refresh_trim_active_playhead(stop_target)
                self._render_current_frame()
                return

        if self.segment_plan is not None and not self.segment_plan.is_full_single_segment():
            action, target_pts = self.segment_plan.resolve_playback_tick(
                master_pts, fps=self.video_meta.fps
            )
            if action == "stop":
                self._stop_playback()
                if target_pts is not None:
                    self._current_frame_idx = self._match_frame_index_for_pts(target_pts)
                    self.timeline.set_current_frame(self._current_frame_idx, pts=target_pts)
                    self.inspector.refresh_trim_active_playhead(target_pts)
                    self._render_current_frame()
                return
            if action == "jump" and target_pts is not None:
                self._jump_playback_to_pts(target_pts)
                return

        fdata, _dropped = self._play_stream.pop_for_time(master_pts)
        if fdata is None:
            if self._play_stream.is_eof():
                self._stop_playback()
            return
        if fdata.bgr is None:
            return

        idx = self._match_frame_index_for_pts(fdata.pts)
        self._current_frame_idx = idx
        self._last_played_frame = (idx, fdata.pts, fdata.bgr)
        if (idx % 4) == 0:
            self._frame_cache.put(idx, fdata.pts, fdata.bgr, high_res=False)
        # Detect contiguous enabled segment crossing to trigger Cross Dissolve without seeking
        if self.segment_plan is not None and self.segment_plan.segments:
            sidx = self.segment_plan.find_segment_index_at(fdata.pts, strict=True)
            if sidx >= 0:
                cur_seg = self.segment_plan.segments[sidx]
                if self._play_seg_id is not None and cur_seg.seg_id != self._play_seg_id and cur_seg.enabled:
                    self._capture_dissolve_tail(self._play_seg_id, cur_seg.start_sec)
                if cur_seg.enabled:
                    self._play_seg_id = cur_seg.seg_id
        center, state = self._center_and_state_for_frame(idx)
        trans_eff, diss_bgr = self._compute_preview_transition(fdata.pts, is_playing=True)
        fade_gain = evaluate_master_fade_gain(
            self.segment_plan, fdata.pts, total_duration_sec=self.video_meta.duration
        )
        self.preview.render_frame(
            source_bgr=fdata.bgr,
            src_full_w=self.video_meta.width,
            src_full_h=self.video_meta.height,
            center_full_xy=center,
            transform_params=self.get_transform_params(idx),
            grade_params=self.inspector.get_color_params(),
            watermark_cfg=self.inspector.get_watermark_config(),
            frame_state=state,
            is_playing=True,
            transition_effect=trans_eff,
            dissolve_from_bgr=diss_bgr,
            tracking_status=self._tracking_status_for_frame(idx),
            master_fade_gain=fade_gain,
        )
        # Re-pump audio immediately after heavy LUT/warp rendering so 80ms sink stays fed
        self._audio_player.pump()
        now = time.perf_counter()
        if (now - self._last_hist_update_t) >= 0.09:
            self._last_hist_update_t = now
            self.inspector.update_scope(self.preview.last_graded_bgr)
        self.timeline.set_current_frame(idx, pts=fdata.pts)
        self.timeline.ensure_time_visible(fdata.pts, playing=True)
        self.inspector.refresh_trim_active_playhead(fdata.pts)

    # ------------------------------------------------------------------
    # Quick Re-Lock Fix
    # ------------------------------------------------------------------

    def _on_relock_requested(self, frame_idx: int) -> None:
        if (
            not self.video_path
            or self.track_result is None
            or self._relock_worker is not None
            or self._exclude_worker is not None
            or self._export_worker is not None
        ):
            return
        self._stop_playback()
        pts = self._pts_for_frame(frame_idx)
        with VideoReader(
            self.video_path,
            precomputed_meta=self.video_meta,
            hdr_tonemap=self._hdr_to_sdr_enabled,
        ) as vr:
            fdata = vr.read_frame_at_time(pts, proxy_max_dim=None, seek_back_margin=0.0)
        if fdata is None or fdata.bgr is None:
            QMessageBox.warning(
                self,
                tr("dialog.frame_read_error_title"),
                tr("dialog.frame_read_error_body"),
            )
            return

        full_size = (
            (self.video_meta.width, self.video_meta.height)
            if self.video_meta is not None
            else (fdata.bgr.shape[1], fdata.bgr.shape[0])
        )
        clamped_idx = max(0, min(len(self.track_result.frames) - 1, int(frame_idx)))
        cur_bbox = self.track_result.frames[clamped_idx].bbox if self.track_result.frames else None
        dlg = ReLockDialog(
            frame_bgr=fdata.bgr,
            frame_index=frame_idx,
            pts=pts,
            detector=self.detector,
            src_full_size=full_size,
            current_tracked_bbox=cur_bbox,
            exclusion_count=self._session_exclusions.count,
            parent=self,
        )
        if dlg.exec() == ReLockDialog.DialogCode.Accepted:
            if dlg.action == "clear_exclusions":
                self._on_clear_exclusions()
                return
            if dlg.action == "exclude":
                self._start_exclude_worker(
                    frame_idx=frame_idx,
                    frame_bgr=fdata.bgr,
                    excluded_bbox=dlg.excluded_bbox,
                    frame_detections=dlg.detections,
                    mode=dlg.selected_mode,
                )
                return
            if dlg.selected_center is not None:
                self._start_relock_worker(
                    frame_idx=frame_idx,
                    frame_bgr=fdata.bgr,
                    selected_center=dlg.selected_center,
                    selected_bbox=dlg.selected_bbox,
                    frame_detections=dlg.detections,
                    mode=dlg.selected_mode,
                )

    def _on_clear_exclusions(self) -> None:
        cleared = self._session_exclusions.clear()
        if cleared > 0:
            self.preview.show_warning_toast(
                tr("toast.exclude_cleared", n=cleared),
                duration_ms=2600,
            )

    def _start_relock_worker(
        self,
        frame_idx: int,
        frame_bgr: np.ndarray,
        selected_center: tuple[float, float],
        selected_bbox: tuple[float, float, float, float] | None,
        frame_detections: list | None,
        mode: str,
    ) -> None:
        if (
            not self.video_path
            or self.track_result is None
            or self._relock_worker is not None
            or self._exclude_worker is not None
        ):
            return
        self._yield_proxy_worker_for_heavy_task()
        self.btn_export.setEnabled(False)
        self.btn_open.setEnabled(False)
        self.btn_pick_target.setEnabled(False)
        self.timeline.btn_relock.setEnabled(False)
        self.export_progress.setValue(0)
        self.export_progress.show()
        self.lbl_export_eta.setText(tr("status.relocking"))
        self.lbl_export_eta.show()
        self.btn_cancel_export.show()

        worker = RelockTrackWorker(
            video_path=self.video_path,
            track_result=self.track_result,
            identity_bank=self.identity_bank,
            frame_index=frame_idx,
            frame_bgr=frame_bgr,
            selected_center=selected_center,
            selected_bbox=selected_bbox,
            frame_detections=frame_detections,
            mode=mode,
            session_exclusions=self._session_exclusions if self._session_exclusions.count > 0 else None,
            detector=self.detector,
            reid_extractor=self.reid_extractor,
            face_extractor=self.face_extractor,
            parent=self,
        )
        worker.progress.connect(self._on_relock_progress)
        worker.finished_ok.connect(self._on_relock_ok)
        worker.cancelled.connect(self._on_relock_cancelled)
        worker.failed.connect(self._on_relock_fail)
        worker.finished.connect(worker.deleteLater)
        self._relock_worker = worker
        worker.start()

    def _start_exclude_worker(
        self,
        frame_idx: int,
        frame_bgr: np.ndarray,
        excluded_bbox: tuple[float, float, float, float] | None,
        frame_detections: list | None,
        mode: str,
    ) -> None:
        if (
            not self.video_path
            or self.track_result is None
            or self._relock_worker is not None
            or self._exclude_worker is not None
        ):
            return
        self._yield_proxy_worker_for_heavy_task()
        self.btn_export.setEnabled(False)
        self.btn_open.setEnabled(False)
        self.btn_pick_target.setEnabled(False)
        self.timeline.btn_relock.setEnabled(False)
        self.export_progress.setValue(0)
        self.export_progress.show()
        self.lbl_export_eta.setText(tr("status.excluding"))
        self.lbl_export_eta.show()
        self.btn_cancel_export.show()

        worker = ExcludeTrackWorker(
            video_path=self.video_path,
            track_result=self.track_result,
            identity_bank=self.identity_bank,
            session_exclusions=self._session_exclusions,
            frame_index=frame_idx,
            frame_bgr=frame_bgr,
            excluded_bbox=excluded_bbox,
            frame_detections=frame_detections,
            mode=mode,
            detector=self.detector,
            reid_extractor=self.reid_extractor,
            face_extractor=self.face_extractor,
            parent=self,
        )
        worker.progress.connect(self._on_relock_progress)
        worker.finished_ok.connect(self._on_exclude_ok)
        worker.cancelled.connect(self._on_exclude_cancelled)
        worker.failed.connect(self._on_exclude_fail)
        worker.finished.connect(worker.deleteLater)
        self._exclude_worker = worker
        worker.start()

    def _on_relock_progress(self, done: int, total: int, fps: float, eta: float) -> None:
        pct = min(100, int(round(100.0 * done / float(max(1, total)))))
        self.export_progress.setValue(pct)
        m, s = divmod(max(0, int(round(eta))), 60)
        self.lbl_export_eta.setText(
            tr("status.relock_progress", pct=pct, fps=fps, m=m, s=s)
        )

    def _reset_relock_ui(self) -> None:
        self._relock_worker = None
        self._exclude_worker = None
        self.export_progress.hide()
        self.lbl_export_eta.hide()
        self.btn_cancel_export.hide()
        self.btn_export.setEnabled(self.track_result is not None)
        self.btn_open.setEnabled(True)
        self.btn_pick_target.setEnabled(self.video_path is not None)
        self.timeline.btn_relock.setEnabled(self.track_result is not None)

    def _on_relock_ok(self, new_track: TrackResult, new_bank: IdentityBank) -> None:
        worker = self._relock_worker
        summary: dict = {}
        if worker is not None:
            summary = dict(getattr(worker, "relock_summary", {}) or {})
            if worker.detector is not None:
                self.detector = worker.detector
            if worker.reid_extractor is not None:
                self.reid_extractor = worker.reid_extractor
            if worker.face_extractor is not None:
                self.face_extractor = worker.face_extractor
        self._reset_relock_ui()
        self.track_result = new_track
        self.identity_bank = new_bank
        # Always recompute smoothing + stabilization (Stationary/Vertical Lock & Auto Zoom)
        self._recompute_trajectory()
        self.timeline.set_track_result(
            self.track_result,
            len(self.track_result.frames),
            self.track_result.video_meta.fps,
        )
        self._refresh_smart_cut_suggestion(show_toast=False)
        self._render_current_frame()
        if summary.get("early_stopped"):
            self.preview.show_warning_toast(
                tr(
                    "toast.relock_converged",
                    tracked=float(summary.get("tracked_sec", 0.0)),
                    saved=float(summary.get("saved_sec", 0.0)),
                    warnings=len(self.timeline._red_warnings()),
                ),
                duration_ms=3600,
            )
        else:
            self.preview.show_warning_toast(
                tr("toast.relock_done", warnings=len(self.timeline._red_warnings())),
                duration_ms=3200,
            )

    def _on_exclude_ok(
        self, new_track: TrackResult, _entry: ExcludedImpostorEntry | None
    ) -> None:
        worker = self._exclude_worker
        summary: dict = {}
        if worker is not None:
            summary = dict(getattr(worker, "relock_summary", {}) or {})
            if worker.detector is not None:
                self.detector = worker.detector
            if worker.reid_extractor is not None:
                self.reid_extractor = worker.reid_extractor
            if worker.face_extractor is not None:
                self.face_extractor = worker.face_extractor
        self._reset_relock_ui()
        self.track_result = new_track
        self._recompute_trajectory()
        self.timeline.set_track_result(
            self.track_result,
            len(self.track_result.frames),
            self.track_result.video_meta.fps,
        )
        self._refresh_smart_cut_suggestion(show_toast=False)
        self._render_current_frame()
        if summary.get("early_stopped"):
            self.preview.show_warning_toast(
                tr(
                    "toast.exclude_done_converged",
                    count=self._session_exclusions.count,
                    tracked=float(summary.get("tracked_sec", 0.0)),
                ),
                duration_ms=3600,
            )
        else:
            self.preview.show_warning_toast(
                tr("toast.exclude_done", count=self._session_exclusions.count),
                duration_ms=3200,
            )

    def _on_exclude_cancelled(self) -> None:
        self._reset_relock_ui()
        self.preview.show_warning_toast(tr("toast.relock_cancelled"), duration_ms=2600)

    def _on_exclude_fail(self, err: str) -> None:
        self._reset_relock_ui()
        logger.error("UI error dialog [Exclude Target]: %s", err)
        flush_app_logs()
        QMessageBox.critical(self, tr("dialog.relock_error_title"), err)

    def _on_relock_cancelled(self) -> None:
        self._reset_relock_ui()
        self.preview.show_warning_toast(tr("toast.relock_cancelled"), duration_ms=2600)

    def _on_relock_fail(self, err: str) -> None:
        self._reset_relock_ui()
        logger.error("UI error dialog [Quick Re-Lock]: %s", err)
        flush_app_logs()
        QMessageBox.critical(self, tr("dialog.relock_error_title"), err)

    # ------------------------------------------------------------------
    # Preset Save / Load
    # ------------------------------------------------------------------

    def get_current_preset(self) -> StudioPreset:
        w, h = self.get_output_resolution()
        stab = self.inspector.get_stabilization_config()
        exp_cfg = self.inspector.get_export_config()
        codec = exp_cfg.effective_codec()
        return StudioPreset(
            aspect_ratio=str(self.combo_aspect.currentData()),
            output_width=w,
            output_height=h,
            zoom=self.inspector.sl_zoom.value(),
            rotation_deg=self.inspector.sl_rotate.value(),
            headroom_x=self.inspector.sl_headroom_x.value(),
            headroom_y=self.inspector.get_headroom_y(),
            one_euro_min_cutoff=self.inspector.sl_smooth_cutoff.value(),
            deadzone_ratio=self.inspector.sl_deadzone.value() / 100.0,
            stationary_lock_enabled=stab.stationary_lock,
            stationary_deadzone_width=stab.deadzone_width_ratio,
            anchor_mode=stab.anchor_mode,
            vertical_lock_enabled=stab.vertical_lock,
            auto_zoom_enabled=stab.auto_zoom,
            auto_zoom_target_height=stab.auto_zoom_target_height,
            auto_zoom_max_zoom=stab.auto_zoom_max_zoom,
            auto_zoom_deadzone=stab.auto_zoom_deadzone,
            auto_zoom_damping=stab.auto_zoom_damping,
            vertical_stabilize_enabled=stab.vertical_stabilize,
            color=self.inspector.get_color_params(),
            watermark=self.inspector.get_watermark_config(),
            export_preset=codec_to_legacy_preset(codec).value,
            export_codec=codec.value,
            rate_control_mode=exp_cfg.rate_control.value,
            auto_match_strategy=exp_cfg.auto_match_strategy.value,
            target_bitrate_mbps=float(exp_cfg.target_bitrate_mbps),
            cq_tier=self.inspector.get_cq_tier().value,
            cq_value=exp_cfg.effective_cq(),
            preserve_color_metadata=exp_cfg.preserve_color_metadata,
            hdr_to_sdr=exp_cfg.hdr_to_sdr,
            copy_audio=exp_cfg.copy_audio,
            intro_fade_enabled=self.inspector.chk_intro_fade.isChecked(),
            intro_fade_sec=float(self.inspector.spin_intro_fade.value()),
            outro_fade_enabled=self.inspector.chk_outro_fade.isChecked(),
            outro_fade_sec=float(self.inspector.spin_outro_fade.value()),
        )

    # ------------------------------------------------------------------
    # Global Multi-Step Undo / Redo (60 steps)
    # ------------------------------------------------------------------

    def _refresh_undo_buttons(self) -> None:
        self.btn_undo.setEnabled(self._undo_mgr.can_undo())
        self.btn_redo.setEnabled(self._undo_mgr.can_redo())
        self.btn_undo.setToolTip(tip("top.undo"))
        self.btn_redo.setToolTip(tip("top.redo"))

    def _schedule_undo_snapshot(self, _label: str = "edit") -> None:
        if self._restoring_undo or self._applying_rec_res:
            return
        if self.inspector.has_active_slider_drag():
            return
        self._undo_debounce_timer.start(350)

    def _capture_undo_state(self) -> dict[str, Any]:
        state = self.get_current_preset().to_dict()
        if self.segment_plan is not None:
            state["segment_plan"] = self.segment_plan.to_dict()
        return state

    def _restore_undo_state(self, state: dict[str, Any], recompute_traj: bool) -> None:
        self.apply_preset(
            StudioPreset.from_dict(state), record_undo=False, recompute_traj=recompute_traj
        )
        raw_plan = state.get("segment_plan")
        if isinstance(raw_plan, dict) and self.video_meta is not None:
            self.segment_plan = SegmentPlan.from_dict(
                raw_plan, duration_fallback=self.video_meta.duration
            )
            self._sync_segment_ui()
            self._sync_export_context()
        elif isinstance(raw_plan, dict):
            self.segment_plan = SegmentPlan.from_dict(raw_plan)
            self._sync_segment_ui()

    def _commit_undo_snapshot(self, label: str = "edit") -> None:
        if self._restoring_undo or self._applying_rec_res:
            return
        if self._undo_debounce_timer.isActive():
            self._undo_debounce_timer.stop()
        if self._undo_mgr.push(self._capture_undo_state(), label=label):
            self._refresh_undo_buttons()

    def _on_shortcut_undo(self) -> None:
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QPlainTextEdit, QTextEdit)):
            focused.undo()
            return
        self.undo()

    def _on_shortcut_redo(self) -> None:
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QPlainTextEdit, QTextEdit)):
            focused.redo()
            return
        self.redo()

    def undo(self) -> bool:
        """Undo the most recent studio edit step."""
        if self._undo_debounce_timer.isActive():
            self._commit_undo_snapshot("pending")
        prev_state = self._undo_mgr.current_state()
        target = self._undo_mgr.undo()
        if target is None:
            return False
        need_traj = StudioUndoManager.needs_trajectory_recompute(prev_state, target)
        self._restore_undo_state(target, recompute_traj=need_traj)
        self._refresh_undo_buttons()
        return True

    def redo(self) -> bool:
        """Redo the next studio edit step."""
        if self._undo_debounce_timer.isActive():
            self._commit_undo_snapshot("pending")
        prev_state = self._undo_mgr.current_state()
        target = self._undo_mgr.redo()
        if target is None:
            return False
        need_traj = StudioUndoManager.needs_trajectory_recompute(prev_state, target)
        self._restore_undo_state(target, recompute_traj=need_traj)
        self._refresh_undo_buttons()
        return True

    def apply_preset(
        self,
        preset: StudioPreset,
        record_undo: bool = True,
        recompute_traj: bool = True,
    ) -> None:
        prev_restoring = self._restoring_undo
        self._restoring_undo = True
        try:
            self.combo_aspect.blockSignals(True)
            idx_ar = self.combo_aspect.findData(preset.aspect_ratio)
            if idx_ar >= 0:
                self.combo_aspect.setCurrentIndex(idx_ar)
            self.combo_aspect.blockSignals(False)
            self._populate_resolutions(str(self.combo_aspect.currentData()))

            # Select matching resolution preset or fallback to Custom W x H
            self.combo_res.blockSignals(True)
            matched = False
            for i in range(self.combo_res.count()):
                data = self.combo_res.itemData(i)
                if isinstance(data, tuple) and data == (preset.output_width, preset.output_height):
                    self.combo_res.setCurrentIndex(i)
                    matched = True
                    break
            if not matched:
                custom_idx = self.combo_res.findData(None)
                if custom_idx >= 0:
                    self.combo_res.setCurrentIndex(custom_idx)
            self.combo_res.blockSignals(False)
            self._sync_custom_res_visibility()
            if not matched:
                ew = snap_even_dimension(preset.output_width, minimum=320, maximum=4320)
                eh = snap_even_dimension(preset.output_height, minimum=320, maximum=4320)
                self._apply_custom_wh_both(ew, eh, mark_custom=False)

            self.inspector.sl_zoom.set_value(preset.zoom, emit=False)
            self.inspector.sl_rotate.set_value(preset.rotation_deg, emit=False)
            self.inspector.sl_headroom_x.set_value(preset.headroom_x, emit=False)
            self.inspector.set_headroom_y(preset.headroom_y, emit=False)
            self.inspector.sl_smooth_cutoff.set_value(preset.one_euro_min_cutoff, emit=False)
            self.inspector.sl_deadzone.set_value(preset.deadzone_ratio * 100.0, emit=False)
            self.inspector.set_stabilization_config(
                TrajectoryStabilizationConfig(
                    stationary_lock=preset.stationary_lock_enabled,
                    deadzone_width_ratio=preset.stationary_deadzone_width,
                    anchor_mode=preset.anchor_mode,
                    vertical_lock=preset.vertical_lock_enabled,
                    auto_zoom=preset.auto_zoom_enabled,
                    auto_zoom_target_height=preset.auto_zoom_target_height,
                    auto_zoom_max_zoom=preset.auto_zoom_max_zoom,
                    auto_zoom_deadzone=preset.auto_zoom_deadzone,
                    auto_zoom_damping=preset.auto_zoom_damping,
                    vertical_stabilize=preset.vertical_stabilize_enabled,
                ),
                emit=False,
            )
            self.inspector.set_color_params(preset.color)
            self.inspector.set_watermark_config(preset.watermark)

            try:
                exp_codec = ExportCodec(preset.export_codec)
            except Exception:
                exp_codec = preset_to_codec(preset.export_preset)
            try:
                exp_rc = RateControlMode(preset.rate_control_mode)
            except Exception:
                exp_rc = RateControlMode.CONSTANT_QUALITY
            try:
                exp_am = AutoMatchStrategy(preset.auto_match_strategy)
            except Exception:
                exp_am = AutoMatchStrategy.SMART_CROP_SCALED
            try:
                exp_cq_tier = CQTier(preset.cq_tier)
            except Exception:
                exp_cq_tier = CQTier.NEAR_LOSSLESS

            self.inspector.set_export_settings(
                codec=exp_codec,
                rate_control=exp_rc,
                auto_match_strategy=exp_am,
                target_bitrate_mbps=preset.target_bitrate_mbps,
                cq_tier=exp_cq_tier,
                cq_value=preset.cq_value,
                preserve_color_metadata=preset.preserve_color_metadata,
                copy_audio=preset.copy_audio,
                emit=False,
                hdr_to_sdr=preset.hdr_to_sdr,
            )
            if self._hdr_to_sdr_enabled != bool(preset.hdr_to_sdr):
                self._hdr_to_sdr_enabled = bool(preset.hdr_to_sdr)
                self.preview.set_hdr_tonemap_enabled(self._hdr_to_sdr_enabled, emit=False)
                self._scrubber_async.set_hdr_tonemap(self._hdr_to_sdr_enabled)
                if self._proxy_reader is not None and self.video_path and self.video_meta is not None:
                    try:
                        self._proxy_reader.close()
                    except Exception:
                        pass
                    self._proxy_reader = VideoReader(
                        self.video_path,
                        precomputed_meta=self.video_meta,
                        hdr_tonemap=self._hdr_to_sdr_enabled,
                    )
                self._frame_cache.clear()
                self._hires_cache = None
                self._last_played_frame = None
            self.inspector.set_master_fade_settings(
                preset.intro_fade_enabled,
                preset.intro_fade_sec,
                preset.outro_fade_enabled,
                preset.outro_fade_sec,
                emit=False,
            )
            if self.segment_plan is not None:
                self.segment_plan.set_master_fade(
                    intro_enabled=preset.intro_fade_enabled,
                    intro_sec=preset.intro_fade_sec,
                    outro_enabled=preset.outro_fade_enabled,
                    outro_sec=preset.outro_fade_sec,
                )
            self._on_inspector_export_changed()
            self._sync_export_context()

            if self._traj_timer.isActive():
                self._traj_timer.stop()
            if recompute_traj:
                self._on_smoothing_changed()
            else:
                self._render_current_frame()
        finally:
            self._restoring_undo = prev_restoring

        if record_undo:
            self._commit_undo_snapshot("apply_preset")

    def _on_save_preset(self) -> None:
        default_preset = str(get_presets_dir() / "autofancam_preset.json")
        path, _ = QFileDialog.getSaveFileName(
            self, tr("dialog.save_preset_title"), default_preset, tr("dialog.preset_filter")
        )
        if not path:
            return
        self.get_current_preset().save_json(path)
        self.preview.show_warning_toast(
            tr("toast.preset_saved", name=Path(path).name), duration_ms=2500
        )

    def _on_load_preset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("dialog.load_preset_title"), str(get_presets_dir()), tr("dialog.preset_filter")
        )
        if not path:
            return
        try:
            preset = StudioPreset.load_json(path)
            self.apply_preset(preset)
        except Exception as exc:
            QMessageBox.critical(self, tr("dialog.preset_load_error_title"), str(exc))

    def _on_about_clicked(self) -> None:
        _, mode_label = safe_cuda_available()
        not_found = tr("dialog.not_found")
        ff_path = find_ffmpeg() or not_found
        fp_path = find_ffprobe() or not_found
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(tr("dialog.about_title", app_name=APP_NAME))
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextBrowserInteraction
            | Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        box.setText(
            tr(
                "dialog.about_body",
                app_name=APP_NAME,
                version=APP_VERSION,
                mode=mode_label,
                ffmpeg=ff_path,
                ffprobe=fp_path,
                presets=get_presets_dir(),
                log=get_log_file(),
            )
        )
        for lbl in box.findChildren(QLabel):
            lbl.setOpenExternalLinks(True)
        box.exec()

    # ------------------------------------------------------------------
    # Full-Resolution FFmpeg Export
    # ------------------------------------------------------------------

    def _on_export_clicked(self) -> None:
        if not self.video_path or self.track_result is None or self._export_worker is not None:
            return

        self._stop_playback()
        self._yield_proxy_worker_for_heavy_task()
        if self._traj_timer.isActive():
            self._traj_timer.stop()
            self._recompute_trajectory()
        export_cfg = self.inspector.get_export_config()
        src = Path(self.video_path)
        ext = export_cfg.container_extension()
        plan = self.segment_plan
        is_batch = bool(
            plan is not None
            and not plan.is_full_single_segment()
            and plan.export_mode == ExportMode.BATCH_SPLIT
        )

        if is_batch:
            target_path = QFileDialog.getExistingDirectory(
                self, tr("dialog.batch_export_dir_title"), str(src.parent)
            )
            if not target_path:
                return
        else:
            default_name = str(src.with_name(f"{src.stem}_fancam{ext}"))
            flt = tr("dialog.mov_filter") if ext == ".mov" else tr("dialog.mp4_filter")
            target_path, _ = QFileDialog.getSaveFileName(
                self, tr("dialog.export_title"), default_name, flt
            )
            if not target_path:
                return

        self.btn_export.setEnabled(False)
        self.btn_open.setEnabled(False)
        self.btn_pick_target.setEnabled(False)
        self.export_progress.setValue(0)
        self.export_progress.show()
        self.lbl_export_eta.setText(tr("status.starting_export"))
        self.lbl_export_eta.show()
        self.btn_cancel_export.show()

        self._release_ai_models_for_export()
        worker = ExportWorker(
            source_video=self.video_path,
            output_path=target_path,
            track_result=self.track_result,
            transform_params=self.get_transform_params(),
            grade_params=self.inspector.get_color_params(),
            watermark_cfg=self.inspector.get_watermark_config(),
            export_config=export_cfg,
            segment_plan=plan,
            parent=self,
        )
        worker.progress.connect(self._on_export_progress)
        worker.batch_progress.connect(self._on_batch_export_progress)
        worker.finished_ok.connect(self._on_export_ok)
        worker.cancelled.connect(self._on_export_cancelled)
        worker.failed.connect(self._on_export_fail)
        worker.finished.connect(worker.deleteLater)
        self._export_worker = worker
        worker.start()

    def _on_export_progress(self, written: int, total: int, fps: float, eta: float) -> None:
        pct = min(100, int(round(100.0 * written / float(max(1, total)))))
        self.export_progress.setValue(pct)
        m, s = divmod(max(0, int(round(eta))), 60)
        self.lbl_export_eta.setText(
            tr("status.export_progress", pct=pct, fps=fps, m=m, s=s)
        )

    def _on_batch_export_progress(
        self,
        seg_idx: int,
        seg_total: int,
        written: int,
        total: int,
        fps: float,
        eta: float,
    ) -> None:
        pct = min(100, int(round(100.0 * written / float(max(1, total)))))
        self.export_progress.setValue(pct)
        m, s = divmod(max(0, int(round(eta))), 60)
        self.lbl_export_eta.setText(
            tr(
                "status.batch_export_progress",
                idx=seg_idx,
                tot=seg_total,
                pct=pct,
                fps=fps,
                m=m,
                s=s,
            )
        )

    def _reset_export_ui(self) -> None:
        self._export_worker = None
        self.export_progress.hide()
        self.lbl_export_eta.hide()
        self.btn_cancel_export.hide()
        self.btn_export.setEnabled(self.track_result is not None)
        self.btn_open.setEnabled(True)
        self.btn_pick_target.setEnabled(self.video_path is not None)

    def _on_export_ok(self, res: object) -> None:
        self._reset_export_ui()
        if isinstance(res, BatchExportResult):
            names = [Path(r.output_path).name for r in res.results[:6]]
            if len(res.results) > 6:
                names.append(f"... (+{len(res.results) - 6})")
            QMessageBox.information(
                self,
                tr("dialog.batch_export_complete_title"),
                tr(
                    "dialog.batch_export_complete_body",
                    count=res.total_segments,
                    dir=res.output_dir,
                    encoder=res.encoder_used,
                    audio=res.audio_mode_used or "none",
                    elapsed=res.total_elapsed_sec,
                    files="\n".join(names),
                ),
            )
            return
        assert isinstance(res, ExportResult)
        audio_desc = res.audio_mode_used or ("copy" if res.has_audio else "none")
        QMessageBox.information(
            self,
            tr("dialog.export_complete_title"),
            tr(
                "dialog.export_complete_body",
                path=res.output_path,
                encoder=res.encoder_used,
                w=res.width,
                h=res.height,
                fps=res.target_fps,
                frames=res.cfr_frames_written,
                audio=audio_desc,
                elapsed=res.elapsed_sec,
            ),
        )

    def _on_export_cancelled(self) -> None:
        self._reset_export_ui()
        self.preview.show_warning_toast(tr("toast.export_cancelled"), duration_ms=3000)

    def _on_export_fail(self, err: str) -> None:
        self._reset_export_ui()
        logger.error("UI error dialog [Export]: %s", err)
        flush_app_logs()
        QMessageBox.critical(self, tr("dialog.export_error_title"), err)

    def _on_cancel_export(self) -> None:
        if self._relock_worker is not None:
            self.lbl_export_eta.setText(tr("status.cancelling"))
            self._relock_worker.request_cancel()
            return
        if self._exclude_worker is not None:
            self.lbl_export_eta.setText(tr("status.cancelling"))
            self._exclude_worker.request_cancel()
            return
        if self._export_worker is not None:
            self.lbl_export_eta.setText(tr("status.cancelling"))
            self._export_worker.request_cancel()

    # ------------------------------------------------------------------
    # Keyboard Shortcuts & Shutdown
    # ------------------------------------------------------------------

    @staticmethod
    def _is_text_input_focused() -> bool:
        focused = QApplication.focusWidget()
        if isinstance(focused, (QLineEdit, QPlainTextEdit, QTextEdit, QDoubleSpinBox, QSpinBox)):
            return True
        if isinstance(focused, QComboBox) and focused.isEditable():
            return True
        return False

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self._is_text_input_focused():
            super().keyPressEvent(event)
            return

        if event.key() == Qt.Key.Key_Space:
            self.toggle_playback()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Left:
            self.step_frame(-1)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Right:
            self.step_frame(1)
            event.accept()
            return

        if self.video_meta is not None:
            mods = event.modifiers()
            key = event.key()
            if (
                (mods & Qt.KeyboardModifier.ControlModifier)
                and not (mods & Qt.KeyboardModifier.AltModifier)
                and key in (Qt.Key.Key_Equal, Qt.Key.Key_Plus)
            ):
                self.timeline.zoom_in()
                event.accept()
                return
            if (
                (mods & Qt.KeyboardModifier.ControlModifier)
                and not (mods & Qt.KeyboardModifier.AltModifier)
                and key == Qt.Key.Key_Minus
            ):
                self.timeline.zoom_out()
                event.accept()
                return
            if mods == Qt.KeyboardModifier.ShiftModifier and key == Qt.Key.Key_Z:
                self.timeline.reset_zoom()
                event.accept()
                return

        if (
            self.video_meta is not None
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
        ):
            key = event.key()
            if key == Qt.Key.Key_I:
                self._on_trim_set_in()
                event.accept()
                return
            if key == Qt.Key.Key_O:
                self._on_trim_set_out()
                event.accept()
                return
            if key == Qt.Key.Key_S:
                self._on_trim_split()
                event.accept()
                return
            if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
                self._on_trim_toggle_current_segment()
                event.accept()
                return

        super().keyPressEvent(event)

    def _release_ai_models_for_export(self) -> None:
        """Unload idle tracking models and free CUDA allocator cache before GPU export (6GB/8GB safe)."""
        if (
            self.detector is not None
            or self.reid_extractor is not None
            or self.face_extractor is not None
        ):
            self.detector = None
            self.reid_extractor = None
            self.face_extractor = None
            gc.collect()
        release_cuda_cache()

    def closeEvent(self, event) -> None:
        if getattr(self, "_tutorial_overlay", None) is not None and self._tutorial_overlay.is_active:
            self.removeEventFilter(self._tutorial_overlay)
            self._tutorial_overlay.hide()
        self._auto_proxy_timer.stop()
        self._proxy_resume_timer.stop()
        self._stop_playback()
        self._stop_warmup_worker()
        self._stop_waveform_worker()
        self._audio_player.stop()
        self._audio_scrub_player.stop()
        for w_pb in list(self._orphan_playback_workers):
            try:
                w_pb.request_cancel()
                w_pb.wait(2500)
            except RuntimeError:
                pass
        self._orphan_playback_workers.clear()
        if self._relock_worker is not None:
            w = self._relock_worker
            self._relock_worker = None
            try:
                w.request_cancel()
                w.wait()
            except RuntimeError:
                pass
        if self._exclude_worker is not None:
            w_ex = self._exclude_worker
            self._exclude_worker = None
            try:
                w_ex.request_cancel()
                w_ex.wait()
            except RuntimeError:
                pass
        self._hires_settle_timer.stop()
        self._scrub_timer.stop()
        self._traj_timer.stop()
        self._undo_debounce_timer.stop()
        self._scrubber_async.close()
        if self._export_worker is not None:
            w = self._export_worker
            self._export_worker = None
            try:
                w.request_cancel()
                w.wait()
            except RuntimeError:
                pass
        if self._probe_worker is not None:
            w = self._probe_worker
            self._probe_worker = None
            try:
                w.wait(10000)
            except RuntimeError:
                pass
        self._cleanup_preview_proxy()
        self._close_proxy_reader()
        self._release_ai_models_for_export()
        cleanup_input_cache()
        super().closeEvent(event)
