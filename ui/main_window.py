"""Main Dark-Mode Studio Window connecting Top Bar, Preview, Inspector, Timeline, and Workers."""

from __future__ import annotations

import gc
import logging
import os
import sys
import time
from typing import Any, Callable, Sequence
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QIcon,
    QKeyEvent,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core.env_check import find_ffmpeg, find_ffprobe
from core.face_db import FaceDBMatchContext, FaceLibraryStore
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
    get_logs_dir,
    get_presets_dir,
    open_directory_in_explorer,
    release_cuda_cache,
    resolve_asset,
    reveal_in_explorer,
    safe_cuda_available,
)
from core.project_io import (
    PROJECT_EXTENSION,
    SourceMismatchReport,
    SourceVideoRef,
    StudioProject,
    check_source_video_compatibility,
    load_project,
    resolve_source_video_path,
    save_project as write_studio_project,
)
from core.update_checker import (
    UpdateCheckResult,
    should_suppress_auto_update_check,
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
    clear_proxy_reader_pool,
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
from ui.face_library_dialog import FaceLibraryDialog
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
from ui.undo_manager import StudioUndoManager, _values_equal
from ui.workers import (
    AudioWaveformWorker,
    EncoderProbeWorker,
    ExcludeTrackWorker,
    ExportWorker,
    PlaybackStartWorker,
    PreviewProxyWorker,
    RelockTrackWorker,
    UpdateCheckWorker,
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
_SKIPPED_UPDATE_SETTINGS_KEY = "updates/skipped_version"
_RECENT_PROJECTS_SETTINGS_KEY = "projects/recent"
MAX_RECENT_PROJECTS: int = 10
_VIEW_SETTING_DEFAULTS: dict[str, bool] = {
    "view/inspector": True,
    "view/scope": True,
    "view/tracking_overlay": True,
    "view/thirds": False,
    "view/safe_zone": False,
    "view/waveform": True,
}
EDGE_PREVIEW_DURATION_SEC: float = 2.5


def _load_bool_setting(
    key: str, default: bool = True, settings: QSettings | None = None
) -> bool:
    """Restore a persisted boolean preference from QSettings."""
    try:
        st = (
            QSettings(_AUTO_PROXY_SETTINGS_ORG, _AUTO_PROXY_SETTINGS_APP)
            if settings is None
            else settings
        )
        if not st.contains(key):
            return bool(default)
        raw = st.value(key, default)
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() not in ("0", "false", "no", "off")
    except Exception:
        return bool(default)


def _save_bool_setting(
    key: str, enabled: bool, settings: QSettings | None = None
) -> None:
    """Persist a boolean preference to QSettings."""
    try:
        st = (
            QSettings(_AUTO_PROXY_SETTINGS_ORG, _AUTO_PROXY_SETTINGS_APP)
            if settings is None
            else settings
        )
        st.setValue(key, bool(enabled))
        st.sync()
    except Exception:
        pass


def load_auto_proxy_setting(settings: QSettings | None = None) -> bool:
    """Restore persisted Auto Background Proxy preference from QSettings (default True)."""
    return _load_bool_setting(_AUTO_PROXY_SETTINGS_KEY, True, settings=settings)


def save_auto_proxy_setting(enabled: bool, settings: QSettings | None = None) -> None:
    """Persist Auto Background Proxy preference to QSettings."""
    _save_bool_setting(_AUTO_PROXY_SETTINGS_KEY, enabled, settings=settings)


def load_audio_scrub_setting(settings: QSettings | None = None) -> bool:
    """Restore persisted Audio Scrubbing preference from QSettings (default True)."""
    return _load_bool_setting(_AUDIO_SCRUB_SETTINGS_KEY, True, settings=settings)


def save_audio_scrub_setting(enabled: bool, settings: QSettings | None = None) -> None:
    """Persist Audio Scrubbing preference to QSettings."""
    _save_bool_setting(_AUDIO_SCRUB_SETTINGS_KEY, enabled, settings=settings)


def load_view_setting(
    key: str, default: bool | None = None, settings: QSettings | None = None
) -> bool:
    """Restore a persisted View toggle preference from QSettings."""
    fallback = _VIEW_SETTING_DEFAULTS.get(key, True) if default is None else bool(default)
    return _load_bool_setting(key, fallback, settings=settings)


def save_view_setting(key: str, enabled: bool, settings: QSettings | None = None) -> None:
    """Persist a View toggle preference to QSettings."""
    _save_bool_setting(key, enabled, settings=settings)


def load_skipped_update_version(settings: QSettings | None = None) -> str:
    """Return the last release version the user chose to skip for auto-update prompts."""
    try:
        st = (
            QSettings(_AUTO_PROXY_SETTINGS_ORG, _AUTO_PROXY_SETTINGS_APP)
            if settings is None
            else settings
        )
        return str(st.value(_SKIPPED_UPDATE_SETTINGS_KEY, "") or "").strip().lstrip("vV")
    except Exception:
        return ""


def save_skipped_update_version(version: str, settings: QSettings | None = None) -> None:
    """Persist a skipped update version string to QSettings."""
    try:
        st = (
            QSettings(_AUTO_PROXY_SETTINGS_ORG, _AUTO_PROXY_SETTINGS_APP)
            if settings is None
            else settings
        )
        st.setValue(_SKIPPED_UPDATE_SETTINGS_KEY, str(version or "").strip().lstrip("vV"))
        st.sync()
    except Exception:
        pass


def load_recent_projects(settings: QSettings | None = None) -> list[str]:
    """Load up to MAX_RECENT_PROJECTS recent .afproj paths from QSettings."""
    try:
        st = (
            QSettings(_AUTO_PROXY_SETTINGS_ORG, _AUTO_PROXY_SETTINGS_APP)
            if settings is None
            else settings
        )
        raw = st.value(_RECENT_PROJECTS_SETTINGS_KEY, [])
        if raw is None:
            return []
        if isinstance(raw, str):
            items = [raw] if raw.strip() else []
        elif isinstance(raw, (list, tuple)):
            items = [str(x).strip() for x in raw if str(x).strip()]
        else:
            return []
        deduped: list[str] = []
        seen: set[str] = set()
        for item in items:
            key = os.path.normcase(os.path.normpath(item))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
            if len(deduped) >= MAX_RECENT_PROJECTS:
                break
        return deduped
    except Exception:
        return []


def save_recent_projects(
    paths: Sequence[str], settings: QSettings | None = None
) -> list[str]:
    """Persist a deduplicated recent .afproj path list (capped at MAX_RECENT_PROJECTS)."""
    deduped: list[str] = []
    seen: set[str] = set()
    for p in paths:
        s = str(p or "").strip()
        if not s:
            continue
        key = os.path.normcase(os.path.normpath(s))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(s)
        if len(deduped) >= MAX_RECENT_PROJECTS:
            break
    try:
        st = (
            QSettings(_AUTO_PROXY_SETTINGS_ORG, _AUTO_PROXY_SETTINGS_APP)
            if settings is None
            else settings
        )
        st.setValue(_RECENT_PROJECTS_SETTINGS_KEY, deduped)
        st.sync()
    except Exception:
        pass
    return deduped


def add_recent_project(path: str | Path, settings: QSettings | None = None) -> list[str]:
    """Insert or move a .afproj path to the top of the recent projects list."""
    norm = str(Path(path).resolve())
    existing = load_recent_projects(settings=settings)
    return save_recent_projects([norm, *existing], settings=settings)


def clear_recent_projects(settings: QSettings | None = None) -> None:
    """Clear the persisted recent projects list."""
    save_recent_projects([], settings=settings)


def should_suppress_unsaved_prompt(
    argv: Sequence[str] | None = None,
    environ: dict[str, str] | None = None,
) -> bool:
    """Return True in headless/offscreen/smoke/automated test runs to avoid modal hangs."""
    env = os.environ if environ is None else environ
    args = list(sys.argv[1:]) if argv is None else list(argv)
    if str(env.get("QT_QPA_PLATFORM", "")).strip().lower() == "offscreen":
        return True
    if str(env.get("AUTOFANCAM_SUPPRESS_UNSAVED_PROMPT", "")).strip() == "1":
        return True
    for a in args:
        if a in ("--smoke-test", "--self-test", "--probe-ort-cuda") or a.startswith("--test-"):
            return True
    return False


class ShortcutsDialog(QDialog):
    """Compact dark-mode keyboard shortcuts reference dialog (F1)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("shortcuts.title"))
        self.setMinimumSize(540, 480)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 12)
        root.setSpacing(10)

        lbl_intro = QLabel(tr("shortcuts.subtitle"))
        lbl_intro.setObjectName("MutedLabel")
        lbl_intro.setWordWrap(True)
        root.addWidget(lbl_intro)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        bl = QVBoxLayout(body)
        bl.setContentsMargins(6, 6, 6, 6)
        bl.setSpacing(12)

        sections = [
            (
                tr("shortcuts.cat_playback"),
                [
                    ("Space", tr("shortcuts.key_space")),
                    ("← / →", tr("shortcuts.key_step")),
                    ("Ctrl + =", tr("shortcuts.key_tl_zoom_in")),
                    ("Ctrl + -", tr("shortcuts.key_tl_zoom_out")),
                    ("Shift + Z", tr("shortcuts.key_tl_reset")),
                    ("Ctrl + Wheel", tr("shortcuts.key_tl_wheel")),
                    ("Shift + Wheel / Mid-Drag", tr("shortcuts.key_tl_pan")),
                ],
            ),
            (
                tr("shortcuts.cat_trim"),
                [
                    ("I", tr("shortcuts.key_set_in")),
                    ("O", tr("shortcuts.key_set_out")),
                    ("S", tr("shortcuts.key_split")),
                    ("Delete / Backspace", tr("shortcuts.key_toggle_seg")),
                ],
            ),
            (
                tr("shortcuts.cat_view"),
                [
                    ("F3", tr("shortcuts.key_toggle_preview_mode")),
                    ("F2", tr("shortcuts.key_toggle_inspector")),
                    ("Ctrl + G", tr("shortcuts.key_toggle_thirds")),
                    ("Ctrl + 0", tr("shortcuts.key_preview_zoom_reset")),
                    ("F1", tr("shortcuts.key_shortcuts")),
                ],
            ),
            (
                tr("shortcuts.cat_workflow"),
                [
                    ("Ctrl + O", tr("shortcuts.key_open_project")),
                    ("Ctrl + S", tr("shortcuts.key_save_project")),
                    ("Ctrl + Shift + S", tr("shortcuts.key_save_project_as")),
                    ("Ctrl + Shift + O", tr("shortcuts.key_open_video")),
                    ("Ctrl + T", tr("shortcuts.key_pick_target")),
                    ("Ctrl + R", tr("shortcuts.key_relock")),
                    ("Alt + Left / Right", tr("shortcuts.key_jump_question")),
                    ("Ctrl + Z", tr("shortcuts.key_undo")),
                    ("Ctrl + Y / Ctrl + Shift + Z", tr("shortcuts.key_redo")),
                    ("Ctrl + E", tr("shortcuts.key_export")),
                    ("Ctrl + Q", tr("shortcuts.key_exit")),
                ],
            ),
        ]

        for sec_title, rows in sections:
            card = QFrame()
            card.setObjectName("PanelCard")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(10, 8, 10, 8)
            cl.setSpacing(6)
            hdr = QLabel(sec_title)
            hdr.setStyleSheet("color: #93C5FD; font-weight: 700; font-size: 12px;")
            cl.addWidget(hdr)
            grid = QGridLayout()
            grid.setHorizontalSpacing(14)
            grid.setVerticalSpacing(5)
            for r_idx, (key_txt, desc_txt) in enumerate(rows):
                k_lbl = QLabel(key_txt)
                k_lbl.setStyleSheet(
                    'font-family: "Cascadia Mono", "Consolas", monospace; '
                    "background-color: #11141B; border: 1px solid #2E3648; "
                    "border-radius: 4px; padding: 2px 7px; color: #F8FAFC; font-weight: 600;"
                )
                d_lbl = QLabel(desc_txt)
                d_lbl.setWordWrap(True)
                d_lbl.setStyleSheet("color: #CBD5E1;")
                grid.addWidget(k_lbl, r_idx, 0, Qt.AlignmentFlag.AlignLeft)
                grid.addWidget(d_lbl, r_idx, 1)
            grid.setColumnStretch(1, 1)
            cl.addLayout(grid)
            bl.addWidget(card)

        bl.addStretch(1)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        btns.accepted.connect(self.accept)
        root.addWidget(btns)


class UpdateAvailableDialog(QDialog):
    """Non-destructive GitHub release update summary dialog (opens Releases page)."""

    def __init__(self, result: UpdateCheckResult, parent=None) -> None:
        super().__init__(parent)
        self.result_info = result
        self.skipped_chosen = False
        self.opened_download = False
        self.setWindowTitle(tr("update.dialog_title"))
        self.setMinimumSize(520, 400)
        self._build_ui()

    def _build_ui(self) -> None:
        res = self.result_info
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QLabel(
            tr(
                "update.available_header",
                latest=res.latest_version,
                current=res.current_version,
            )
        )
        hdr.setStyleSheet("font-size: 14px; font-weight: 700; color: #93C5FD;")
        hdr.setWordWrap(True)
        root.addWidget(hdr)

        if res.release_name:
            sub = QLabel(res.release_name)
            sub.setStyleSheet("font-size: 12px; font-weight: 600; color: #E2E8F0;")
            sub.setWordWrap(True)
            root.addWidget(sub)

        lbl_notes = QLabel(tr("update.notes_label"))
        lbl_notes.setObjectName("MutedLabel")
        root.addWidget(lbl_notes)

        self.txt_notes = QPlainTextEdit()
        self.txt_notes.setReadOnly(True)
        self.txt_notes.setPlainText(res.release_notes or tr("update.notes_empty"))
        self.txt_notes.setStyleSheet(
            "QPlainTextEdit { background-color: #11141B; border: 1px solid #293040; "
            "border-radius: 6px; padding: 8px; color: #E2E8F0; }"
        )
        root.addWidget(self.txt_notes, 1)

        note_box = QFrame()
        note_box.setStyleSheet(
            "QFrame { background-color: rgba(245, 158, 11, 0.12); "
            "border: 1px solid rgba(245, 158, 11, 0.55); border-radius: 6px; }"
        )
        nl = QVBoxLayout(note_box)
        nl.setContentsMargins(10, 8, 10, 8)
        lbl_keep = QLabel(tr("update.keep_models_note"))
        lbl_keep.setWordWrap(True)
        lbl_keep.setStyleSheet("color: #FDE68A; font-size: 11.5px;")
        nl.addWidget(lbl_keep)
        root.addWidget(note_box)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_skip = QPushButton(tr("update.btn_skip"))
        self.btn_skip.setObjectName("GhostButton")
        self.btn_skip.clicked.connect(self._on_skip)
        btn_row.addWidget(self.btn_skip)

        btn_row.addStretch(1)

        self.btn_later = QPushButton(tr("update.btn_later"))
        self.btn_later.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_later)

        self.btn_download = QPushButton(tr("update.btn_open_releases"))
        self.btn_download.setObjectName("PrimaryButton")
        self.btn_download.clicked.connect(self._on_download)
        btn_row.addWidget(self.btn_download)
        root.addLayout(btn_row)

    def _on_skip(self) -> None:
        self.skipped_chosen = True
        self.reject()

    def _on_download(self) -> None:
        self.opened_download = True
        QDesktopServices.openUrl(QUrl(self.result_info.html_url))
        self.accept()


class MainWindow(QMainWindow):
    """AutoFancam Studio PySide6 Desktop Window."""

    _async_frame_ready = Signal(int, int, float, object, bool)  # gen, idx, pts, bgr, high_res

    def __init__(
        self,
        initial_video: str | None = None,
        initial_project: str | None = None,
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
        self.project_path: str | None = None
        self._project_created_utc: str = ""
        self._is_dirty: bool = False
        self._non_undo_dirty: bool = False
        self._saved_undo_state: dict[str, Any] | None = None
        self._loading_project: bool = False
        self._force_unsaved_prompt: bool = False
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
        self._face_library = FaceLibraryStore()
        self._active_face_db_member_id: str | None = None
        self._face_db_exclude_teammates: bool = True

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
        self._proxy_paused_for_playback: bool = False
        self._preview_proxy_enabled: bool = False
        self._preview_proxy_baked_sdr: bool = True
        self._proxy_build_hdr_tonemap: bool = True
        self._proxy_cancelled_silently: bool = False
        self._auto_proxy_enabled: bool = load_auto_proxy_setting()
        self._hdr_to_sdr_enabled: bool = True
        self._encoder_caps: dict[str, bool] | None = None
        self._last_hist_update_t: float = 0.0
        self._applying_rec_res: bool = False
        self._loading_video: bool = False
        self._preview_mode: str = "source"  # "source" | "output"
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
        if self._audio_player.backend_available:
            QTimer.singleShot(250, self._audio_player.warmup_sink)

        self._suppress_tutorial: bool = bool(suppress_tutorial)
        self._tutorial_auto_checked: bool = False
        self._suppress_model_setup: bool = bool(suppress_model_setup)
        self._model_setup_checked: bool = False
        self._update_auto_checked: bool = False
        self._update_worker: UpdateCheckWorker | None = None
        self._latest_update_result: UpdateCheckResult | None = None
        self._last_export_path: str | None = None
        self._last_export_is_dir: bool = False

        # Persisted View toggles (View menu checkboxes)
        self._view_inspector: bool = load_view_setting("view/inspector", True)
        self._view_scope: bool = load_view_setting("view/scope", True)
        self._view_overlay: bool = load_view_setting("view/tracking_overlay", True)
        self._view_thirds: bool = load_view_setting("view/thirds", False)
        self._view_safe: bool = load_view_setting("view/safe_zone", False)
        self._view_waveform: bool = load_view_setting("view/waveform", True)

        self._build_menu_bar()
        self._build_ui()
        self._apply_view_toggles(persist=False)
        self.preview.set_preview_mode(self._preview_mode, emit=False)
        self.preview.set_auto_proxy_enabled(self._auto_proxy_enabled)
        self.preview.set_audio_scrub_enabled(self._audio_scrub_enabled, emit=False)
        self._tutorial_overlay = self._build_tutorial_overlay()
        self._connect_signals()
        self._populate_resolutions("9:16")
        self.retranslate_ui()
        self._sync_export_context()
        self._undo_mgr.reset(self._capture_undo_state())
        self._saved_undo_state = self._undo_mgr.current_state()
        self._refresh_undo_buttons()
        self._sync_menu_action_states()
        self._start_encoder_probe()

        if initial_project:
            QTimer.singleShot(150, lambda: self.open_project(initial_project))
        elif initial_video:
            QTimer.singleShot(150, lambda: self.load_video(initial_video))

    @staticmethod
    def _make_topbar_divider() -> QFrame:
        div = QFrame()
        div.setObjectName("TopBarDivider")
        div.setFixedSize(1, 18)
        return div

    def _build_menu_bar(self) -> None:
        mb = self.menuBar()

        # 1) File Menu
        self.menu_file = mb.addMenu("")
        self.act_open_project = QAction(self)
        self.act_open_project.setShortcut(QKeySequence("Ctrl+O"))
        self.act_open_project.triggered.connect(self._on_open_project_clicked)
        self.menu_file.addAction(self.act_open_project)

        self.menu_recent_projects = self.menu_file.addMenu("")

        self.act_save_project = QAction(self)
        self.act_save_project.setShortcut(QKeySequence("Ctrl+S"))
        self.act_save_project.setEnabled(False)
        self.act_save_project.triggered.connect(self._on_save_project_clicked)
        self.menu_file.addAction(self.act_save_project)

        self.act_save_project_as = QAction(self)
        self.act_save_project_as.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.act_save_project_as.setEnabled(False)
        self.act_save_project_as.triggered.connect(self._on_save_project_as_clicked)
        self.menu_file.addAction(self.act_save_project_as)

        self.menu_file.addSeparator()

        self.act_open_video = QAction(self)
        self.act_open_video.setShortcut(QKeySequence("Ctrl+Shift+O"))
        self.act_open_video.triggered.connect(self._on_open_clicked)
        self.menu_file.addAction(self.act_open_video)

        self.menu_file.addSeparator()

        self.act_save_preset = QAction(self)
        self.act_save_preset.triggered.connect(self._on_save_preset)
        self.menu_file.addAction(self.act_save_preset)

        self.act_load_preset = QAction(self)
        self.act_load_preset.triggered.connect(self._on_load_preset)
        self.menu_file.addAction(self.act_load_preset)

        self.menu_file.addSeparator()

        self.act_export_video = QAction(self)
        self.act_export_video.setShortcut(QKeySequence("Ctrl+E"))
        self.act_export_video.setEnabled(False)
        self.act_export_video.triggered.connect(self._on_export_clicked)
        self.menu_file.addAction(self.act_export_video)

        self.act_open_output_dir = QAction(self)
        self.act_open_output_dir.setEnabled(False)
        self.act_open_output_dir.triggered.connect(self._open_last_export_location)
        self.menu_file.addAction(self.act_open_output_dir)

        self.menu_file.addSeparator()

        self.act_exit = QAction(self)
        self.act_exit.setShortcut(QKeySequence("Ctrl+Q"))
        self.act_exit.triggered.connect(self.close)
        self.menu_file.addAction(self.act_exit)

        # 2) Edit Menu
        self.menu_edit = mb.addMenu("")
        self.act_undo = QAction(self)
        self.act_undo.setEnabled(False)
        self.act_undo.triggered.connect(self.undo)
        self.menu_edit.addAction(self.act_undo)

        self.act_redo = QAction(self)
        self.act_redo.setEnabled(False)
        self.act_redo.triggered.connect(self.redo)
        self.menu_edit.addAction(self.act_redo)

        self.menu_edit.addSeparator()

        self.act_trim_in = QAction(self)
        self.act_trim_in.setEnabled(False)
        self.act_trim_in.triggered.connect(self._on_trim_set_in)
        self.menu_edit.addAction(self.act_trim_in)

        self.act_trim_out = QAction(self)
        self.act_trim_out.setEnabled(False)
        self.act_trim_out.triggered.connect(self._on_trim_set_out)
        self.menu_edit.addAction(self.act_trim_out)

        self.act_trim_split = QAction(self)
        self.act_trim_split.setEnabled(False)
        self.act_trim_split.triggered.connect(self._on_trim_split)
        self.menu_edit.addAction(self.act_trim_split)

        self.act_trim_toggle = QAction(self)
        self.act_trim_toggle.setEnabled(False)
        self.act_trim_toggle.triggered.connect(self._on_trim_toggle_current_segment)
        self.menu_edit.addAction(self.act_trim_toggle)

        self.act_trim_reset = QAction(self)
        self.act_trim_reset.setEnabled(False)
        self.act_trim_reset.triggered.connect(self._on_segment_reset_requested)
        self.menu_edit.addAction(self.act_trim_reset)

        self.menu_edit.addSeparator()

        self.act_reset_color = QAction(self)
        self.act_reset_color.triggered.connect(lambda: self.inspector.reset_color())
        self.menu_edit.addAction(self.act_reset_color)

        # 3) View Menu (Preview Source/Output + 6 persisted checkable panel/overlay toggles + zoom + language)
        self.menu_view = mb.addMenu("")

        self.act_view_source_mode = QAction(self)
        self.act_view_source_mode.setCheckable(True)
        self.act_view_source_mode.setChecked(self._preview_mode == "source")
        self.act_view_source_mode.setShortcut(QKeySequence("F3"))
        self.act_view_source_mode.toggled.connect(self._on_view_source_mode_toggled)
        self.menu_view.addAction(self.act_view_source_mode)

        self.menu_view.addSeparator()

        self.act_view_inspector = QAction(self)
        self.act_view_inspector.setCheckable(True)
        self.act_view_inspector.setChecked(self._view_inspector)
        self.act_view_inspector.setShortcut(QKeySequence("F2"))
        self.act_view_inspector.toggled.connect(self.set_inspector_visible)
        self.menu_view.addAction(self.act_view_inspector)

        self.act_view_scope = QAction(self)
        self.act_view_scope.setCheckable(True)
        self.act_view_scope.setChecked(self._view_scope)
        self.act_view_scope.toggled.connect(self.set_scope_visible)
        self.menu_view.addAction(self.act_view_scope)

        self.act_view_overlay = QAction(self)
        self.act_view_overlay.setCheckable(True)
        self.act_view_overlay.setChecked(self._view_overlay)
        self.act_view_overlay.toggled.connect(self.set_tracking_overlay_visible)
        self.menu_view.addAction(self.act_view_overlay)

        self.act_view_thirds = QAction(self)
        self.act_view_thirds.setCheckable(True)
        self.act_view_thirds.setChecked(self._view_thirds)
        self.act_view_thirds.setShortcut(QKeySequence("Ctrl+G"))
        self.act_view_thirds.toggled.connect(self.set_thirds_visible)
        self.menu_view.addAction(self.act_view_thirds)

        self.act_view_safe = QAction(self)
        self.act_view_safe.setCheckable(True)
        self.act_view_safe.setChecked(self._view_safe)
        self.act_view_safe.toggled.connect(self.set_safe_zone_visible)
        self.menu_view.addAction(self.act_view_safe)

        self.act_view_waveform = QAction(self)
        self.act_view_waveform.setCheckable(True)
        self.act_view_waveform.setChecked(self._view_waveform)
        self.act_view_waveform.toggled.connect(self.set_waveform_visible)
        self.menu_view.addAction(self.act_view_waveform)

        self.menu_view.addSeparator()

        self.act_zoom_reset = QAction(self)
        self.act_zoom_reset.setShortcut(QKeySequence("Ctrl+0"))
        self.act_zoom_reset.triggered.connect(lambda: self.preview.reset_view())
        self.menu_view.addAction(self.act_zoom_reset)

        self.act_timeline_fit = QAction(self)
        self.act_timeline_fit.setEnabled(False)
        self.act_timeline_fit.triggered.connect(lambda: self.timeline.reset_zoom())
        self.menu_view.addAction(self.act_timeline_fit)

        self.menu_view.addSeparator()

        self.menu_language = self.menu_view.addMenu("")
        self._lang_action_group = QActionGroup(self)
        self._lang_action_group.setExclusive(True)
        self._lang_actions: dict[str, QAction] = {}
        active_lang = get_language()
        for code, native_name in SUPPORTED_LANGUAGES:
            act_lang = QAction(native_name, self)
            act_lang.setCheckable(True)
            act_lang.setData(code)
            act_lang.setChecked(code == active_lang)
            act_lang.triggered.connect(
                lambda _checked=False, c=code: self.set_language_code(c, persist=True)
            )
            self._lang_action_group.addAction(act_lang)
            self.menu_language.addAction(act_lang)
            self._lang_actions[code] = act_lang

        # 4) Tools Menu
        self.menu_tools = mb.addMenu("")
        self.act_pick_target = QAction(self)
        self.act_pick_target.setShortcut(QKeySequence("Ctrl+T"))
        self.act_pick_target.setEnabled(False)
        self.act_pick_target.triggered.connect(
            lambda _c=False: self._open_target_picker(use_segments=True)
        )
        self.menu_tools.addAction(self.act_pick_target)

        self.act_relock_here = QAction(self)
        self.act_relock_here.setShortcut(QKeySequence("Ctrl+R"))
        self.act_relock_here.setEnabled(False)
        self.act_relock_here.triggered.connect(
            lambda _c=False: self._on_relock_requested(self._current_frame_idx)
        )
        self.menu_tools.addAction(self.act_relock_here)

        self.act_clear_exclusions = QAction(self)
        self.act_clear_exclusions.setEnabled(False)
        self.act_clear_exclusions.triggered.connect(self._on_clear_exclusions)
        self.menu_tools.addAction(self.act_clear_exclusions)

        self.act_face_library = QAction(self)
        self.act_face_library.triggered.connect(self._open_face_library_dialog)
        self.menu_tools.addAction(self.act_face_library)

        self.menu_tools.addSeparator()

        self.act_auto_proxy = QAction(self)
        self.act_auto_proxy.setCheckable(True)
        self.act_auto_proxy.setChecked(self._auto_proxy_enabled)
        self.act_auto_proxy.triggered.connect(self._on_auto_proxy_menu_triggered)
        self.menu_tools.addAction(self.act_auto_proxy)

        self.act_rebuild_seg_proxy = QAction(self)
        self.act_rebuild_seg_proxy.setEnabled(False)
        self.act_rebuild_seg_proxy.triggered.connect(self._on_proxy_rebuild_segments_requested)
        self.menu_tools.addAction(self.act_rebuild_seg_proxy)

        self.act_audio_scrub = QAction(self)
        self.act_audio_scrub.setCheckable(True)
        self.act_audio_scrub.setChecked(self._audio_scrub_enabled)
        self.act_audio_scrub.triggered.connect(self._on_audio_scrub_menu_triggered)
        self.menu_tools.addAction(self.act_audio_scrub)

        self.act_hdr_tonemap = QAction(self)
        self.act_hdr_tonemap.setCheckable(True)
        self.act_hdr_tonemap.setChecked(self._hdr_to_sdr_enabled)
        self.act_hdr_tonemap.triggered.connect(self._on_hdr_menu_triggered)
        self.menu_tools.addAction(self.act_hdr_tonemap)

        self.menu_tools.addSeparator()

        self.act_model_manager = QAction(self)
        self.act_model_manager.triggered.connect(self._on_open_model_manager)
        self.menu_tools.addAction(self.act_model_manager)

        self.act_open_presets_dir = QAction(self)
        self.act_open_presets_dir.triggered.connect(
            lambda _c=False: open_directory_in_explorer(get_presets_dir())
        )
        self.menu_tools.addAction(self.act_open_presets_dir)

        # 5) Help Menu
        self.menu_help = mb.addMenu("")
        self.act_tutorial = QAction(self)
        self.act_tutorial.triggered.connect(lambda _c=False: self.start_tutorial(manual=True))
        self.menu_help.addAction(self.act_tutorial)

        self.act_shortcuts = QAction(self)
        self.act_shortcuts.setShortcut(QKeySequence("F1"))
        self.act_shortcuts.triggered.connect(self._on_show_shortcuts)
        self.menu_help.addAction(self.act_shortcuts)

        self.menu_help.addSeparator()

        self.act_check_updates = QAction(self)
        self.act_check_updates.triggered.connect(lambda _c=False: self.check_for_updates(manual=True))
        self.menu_help.addAction(self.act_check_updates)

        self.act_open_logs_dir = QAction(self)
        self.act_open_logs_dir.triggered.connect(
            lambda _c=False: open_directory_in_explorer(get_logs_dir())
        )
        self.menu_help.addAction(self.act_open_logs_dir)

        self.menu_help.addSeparator()

        self.act_about = QAction(self)
        self.act_about.triggered.connect(self._on_about_clicked)
        self.menu_help.addAction(self.act_about)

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

        self.btn_face_db = QToolButton()
        self.btn_face_db.setObjectName("FaceDBPill")
        self.btn_face_db.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_face_db.setCursor(Qt.CursorShape.PointingHandCursor)
        self._face_db_menu = QMenu(self)
        self._face_db_menu.aboutToShow.connect(self._rebuild_face_db_menu)
        self.btn_face_db.setMenu(self._face_db_menu)
        tl.addWidget(self.btn_face_db)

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

        self.btn_undo = QPushButton("↶")
        self.btn_undo.setObjectName("GhostButton")
        self.btn_undo.setFixedWidth(30)
        self.btn_undo.setEnabled(False)
        self.btn_redo = QPushButton("↷")
        self.btn_redo.setObjectName("GhostButton")
        self.btn_redo.setFixedWidth(30)
        self.btn_redo.setEnabled(False)
        tl.addWidget(self.btn_undo)
        tl.addWidget(self.btn_redo)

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

        self.btn_open_output = QPushButton()
        self.btn_open_output.setObjectName("OutputFolderButton")
        self.btn_open_output.hide()
        tl.addWidget(self.btn_open_output)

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

        self.btn_status_open_output = QPushButton()
        self.btn_status_open_output.setObjectName("StatusLinkButton")
        self.btn_status_open_output.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_status_open_output.hide()
        status_bar.addWidget(self.btn_status_open_output)

        self.lbl_hw_mode = QLabel()
        color_hex = "#22C55E" if cuda_ok else "#F59E0B"
        self.lbl_hw_mode.setStyleSheet(
            f"color: {color_hex}; font-weight: 600; padding: 0 8px;"
        )
        self.btn_version_badge = QPushButton(f"v{APP_VERSION}")
        self.btn_version_badge.setObjectName("VersionBadgeButton")
        self.btn_version_badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_version_badge.setProperty("updateAvailable", False)
        self.lbl_version = self.btn_version_badge
        status_bar.addPermanentWidget(self.lbl_hw_mode)
        status_bar.addPermanentWidget(self.btn_version_badge)

    def _connect_signals(self) -> None:
        self.btn_open.clicked.connect(self._on_open_clicked)
        self.btn_pick_target.clicked.connect(lambda _c=False: self._open_target_picker(use_segments=True))
        self.combo_aspect.currentIndexChanged.connect(self._on_aspect_changed)
        self.combo_res.currentIndexChanged.connect(self._on_res_changed)
        self.spin_custom_w.valueChanged.connect(self._on_manual_res_changed)
        self.spin_custom_h.valueChanged.connect(self._on_manual_res_changed)
        self.btn_undo.clicked.connect(self.undo)
        self.btn_redo.clicked.connect(self.redo)
        self.btn_open_output.clicked.connect(self._open_last_export_location)
        self.btn_status_open_output.clicked.connect(self._open_last_export_location)
        self.btn_version_badge.clicked.connect(self._on_version_badge_clicked)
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
        self._sc_prev_q = QShortcut(QKeySequence("Alt+Left"), self)
        self._sc_prev_q.setContext(Qt.ShortcutContext.WindowShortcut)
        self._sc_prev_q.activated.connect(self.timeline._jump_prev_issue)
        self._sc_next_q = QShortcut(QKeySequence("Alt+Right"), self)
        self._sc_next_q.setContext(Qt.ShortcutContext.WindowShortcut)
        self._sc_next_q.activated.connect(self.timeline._jump_next_issue)

        # Preview <-> Inspector bindings
        self.preview.preview_mode_changed.connect(self._on_preview_mode_changed_from_toolbar)
        self.preview.eyedropper_mode_changed.connect(self.inspector.set_eyedropper_checked)
        self.inspector.eyedropper_toggled.connect(self.preview.set_eyedropper_mode)
        self.inspector.scope_mode_changed.connect(self._on_scope_mode_changed)
        self.inspector.skin_roi_toggled.connect(self._on_inspector_skin_roi_toggled)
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
        self.inspector.open_last_export_requested.connect(self._open_last_export_location)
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

    def set_language_code(self, lang: str, persist: bool = True) -> None:
        """Programmatically switch UI language and refresh all views."""
        active = set_language(lang, persist=persist)
        for code, act in self._lang_actions.items():
            act.blockSignals(True)
            act.setChecked(code == active)
            act.blockSignals(False)
        self.retranslate_ui()

    # ------------------------------------------------------------------
    # Preview Source <-> Output Smart Mode Machine (v3.4.0 Phase 2)
    # ------------------------------------------------------------------

    @property
    def preview_mode(self) -> str:
        return self._preview_mode

    def toggle_preview_mode(self) -> str:
        """Toggle preview between 'source' (full-frame) and 'output' (cropped/stabilized)."""
        next_mode = "output" if self._preview_mode == "source" else "source"
        self.set_preview_mode(next_mode)
        return self._preview_mode

    def _on_view_source_mode_toggled(self, checked: bool) -> None:
        self.set_preview_mode("source" if checked else "output")

    def _on_preview_mode_changed_from_toolbar(self, mode: str) -> None:
        self.set_preview_mode(mode)

    def _on_inspector_skin_roi_toggled(self, active: bool) -> None:
        if active and self._preview_mode == "source":
            self.set_preview_mode("output", rerender=True)
        self.preview.set_skin_roi_mode(active)

    def set_preview_mode(self, mode: str, rerender: bool = True) -> None:
        """Switch preview mode and keep toolbar toggle, View menu/F3, and Skin ROI in sync."""
        norm = "source" if str(mode).lower() == "source" else "output"
        changed = norm != self._preview_mode
        self._preview_mode = norm
        self.preview.set_preview_mode(norm, emit=False)
        if hasattr(self, "act_view_source_mode"):
            want_checked = norm == "source"
            if self.act_view_source_mode.isChecked() != want_checked:
                self.act_view_source_mode.blockSignals(True)
                self.act_view_source_mode.setChecked(want_checked)
                self.act_view_source_mode.blockSignals(False)
        if not changed:
            return
        # Clear any cross-dissolve tail snapshot from the previous aspect space
        self._dissolve_from_bgr = None
        self._dissolve_dur = 0.0
        # Isolate Skin Scope ROI strictly to Output coordinate space
        if norm == "source":
            self.preview.set_skin_roi_mode(False)
            self.preview.set_skin_roi_visible(False)
            self.inspector.color_scope.set_skin_roi(None)
        else:
            saved_roi = self.preview.skin_roi
            is_vec = self.inspector.color_scope.mode() == "vectorscope"
            self.inspector.color_scope.set_skin_roi(saved_roi)
            self.preview.set_skin_roi_visible(is_vec and saved_roi is not None)
        if rerender and self.video_meta is not None and not self._is_playing:
            self._render_current_frame()

    def _maybe_auto_switch_to_output_on_framing_edit(self) -> None:
        """Auto-switch Source -> Output on manual framing/aspect/res/stabilization edit (guarded against init)."""
        if (
            self._preview_mode == "source"
            and self.video_meta is not None
            and not self._loading_video
            and not self._applying_rec_res
            and not self._restoring_undo
        ):
            self.set_preview_mode("output", rerender=False)

    # ------------------------------------------------------------------
    # View Toggles (Menu Bar + QSettings persistence)
    # ------------------------------------------------------------------

    def _apply_view_toggles(self, persist: bool = False) -> None:
        self.set_inspector_visible(self._view_inspector, persist=persist)
        self.set_scope_visible(self._view_scope, persist=persist)
        self.set_tracking_overlay_visible(self._view_overlay, persist=persist)
        self.set_thirds_visible(self._view_thirds, persist=persist)
        self.set_safe_zone_visible(self._view_safe, persist=persist)
        self.set_waveform_visible(self._view_waveform, persist=persist)

    def set_inspector_visible(self, visible: bool, persist: bool = True) -> None:
        val = bool(visible)
        self._view_inspector = val
        self.inspector.setVisible(val)
        if self.act_view_inspector.isChecked() != val:
            self.act_view_inspector.blockSignals(True)
            self.act_view_inspector.setChecked(val)
            self.act_view_inspector.blockSignals(False)
        if persist:
            save_view_setting("view/inspector", val)

    def set_scope_visible(self, visible: bool, persist: bool = True) -> None:
        val = bool(visible)
        self._view_scope = val
        self.inspector.set_scope_visible(val)
        if self.act_view_scope.isChecked() != val:
            self.act_view_scope.blockSignals(True)
            self.act_view_scope.setChecked(val)
            self.act_view_scope.blockSignals(False)
        if val and self.preview.last_clean_graded_bgr is not None:
            self.inspector.update_scope(self.preview.last_clean_graded_bgr)
        if persist:
            save_view_setting("view/scope", val)

    def set_tracking_overlay_visible(self, visible: bool, persist: bool = True) -> None:
        val = bool(visible)
        self._view_overlay = val
        self.preview.set_tracking_overlay_visible(val)
        if self.act_view_overlay.isChecked() != val:
            self.act_view_overlay.blockSignals(True)
            self.act_view_overlay.setChecked(val)
            self.act_view_overlay.blockSignals(False)
        if persist:
            save_view_setting("view/tracking_overlay", val)

    def set_thirds_visible(self, visible: bool, persist: bool = True) -> None:
        val = bool(visible)
        self._view_thirds = val
        self.preview.set_thirds_visible(val)
        if self.act_view_thirds.isChecked() != val:
            self.act_view_thirds.blockSignals(True)
            self.act_view_thirds.setChecked(val)
            self.act_view_thirds.blockSignals(False)
        if persist:
            save_view_setting("view/thirds", val)

    def set_safe_zone_visible(self, visible: bool, persist: bool = True) -> None:
        val = bool(visible)
        self._view_safe = val
        self.preview.set_safe_zone_visible(val)
        if self.act_view_safe.isChecked() != val:
            self.act_view_safe.blockSignals(True)
            self.act_view_safe.setChecked(val)
            self.act_view_safe.blockSignals(False)
        if persist:
            save_view_setting("view/safe_zone", val)

    def set_waveform_visible(self, visible: bool, persist: bool = True) -> None:
        val = bool(visible)
        self._view_waveform = val
        self.timeline.set_waveform_visible(val)
        if self.act_view_waveform.isChecked() != val:
            self.act_view_waveform.blockSignals(True)
            self.act_view_waveform.setChecked(val)
            self.act_view_waveform.blockSignals(False)
        if persist:
            save_view_setting("view/waveform", val)

    # ------------------------------------------------------------------
    # Tools / Help Menu Handlers & GitHub Update Checker
    # ------------------------------------------------------------------

    def _on_auto_proxy_menu_triggered(self, checked: bool) -> None:
        val = bool(checked)
        self.preview.set_auto_proxy_enabled(val)
        self._on_auto_proxy_toggled(val)

    def _on_audio_scrub_menu_triggered(self, checked: bool) -> None:
        val = bool(checked)
        self.preview.set_audio_scrub_enabled(val, emit=False)
        self._on_audio_scrub_toggled(val)

    def _on_hdr_menu_triggered(self, checked: bool) -> None:
        val = bool(checked)
        self.preview.set_hdr_tonemap_enabled(val, emit=False)
        self._on_hdr_tonemap_toggled(val)

    def _on_open_model_manager(self) -> None:
        missing = check_missing_models()
        if not missing:
            QMessageBox.information(
                self,
                tr("menu.tools.model_manager_title"),
                tr("menu.tools.models_all_ready"),
            )
            return
        dlg = ModelSetupDialog(missing_specs=missing, parent=self)
        dlg.exec()

    def _on_show_shortcuts(self) -> None:
        dlg = ShortcutsDialog(parent=self)
        dlg.exec()

    def _open_last_export_location(self) -> None:
        if not self._last_export_path:
            return
        if self._last_export_is_dir:
            ok = open_directory_in_explorer(self._last_export_path)
        else:
            ok = reveal_in_explorer(self._last_export_path)
        if not ok:
            self.preview.show_warning_toast(
                tr("toast.output_folder_missing", path=self._last_export_path),
                duration_ms=3200,
            )

    def _record_last_export(self, path: str, is_dir: bool, summary: str = "") -> None:
        self._last_export_path = str(path)
        self._last_export_is_dir = bool(is_dir)
        self.btn_open_output.show()
        self.btn_status_open_output.show()
        self.act_open_output_dir.setEnabled(True)
        self.inspector.set_last_export_info(self._last_export_path, summary=summary)
        name = Path(self._last_export_path).name or self._last_export_path
        self.statusBar().showMessage(tr("status.export_done_bar", name=name))

    def _sync_menu_action_states(self) -> None:
        has_vid = self.video_meta is not None
        has_trk = self.track_result is not None
        busy_exp = self._export_worker is not None
        has_trim = bool(
            self.segment_plan is not None and not self.segment_plan.is_full_single_segment()
        )
        n_excl = int(self._session_exclusions.count)

        self.act_open_project.setEnabled(not busy_exp)
        self.menu_recent_projects.setEnabled(not busy_exp)
        self.act_save_project.setEnabled(has_vid and not busy_exp)
        self.act_save_project_as.setEnabled(has_vid and not busy_exp)
        self.act_open_video.setEnabled(not busy_exp)
        self.act_export_video.setEnabled(has_trk and not busy_exp)
        self.act_open_output_dir.setEnabled(bool(self._last_export_path))

        self.act_undo.setEnabled(self._undo_mgr.can_undo())
        self.act_redo.setEnabled(self._undo_mgr.can_redo())
        for act in (
            self.act_trim_in,
            self.act_trim_out,
            self.act_trim_split,
            self.act_trim_toggle,
            self.act_trim_reset,
            self.act_timeline_fit,
        ):
            act.setEnabled(has_vid)

        self.act_pick_target.setEnabled(has_vid and not busy_exp)
        self.act_relock_here.setEnabled(has_trk and not busy_exp)
        self.act_clear_exclusions.setText(tr("menu.tools.clear_exclusions", n=n_excl))
        self.act_clear_exclusions.setEnabled(n_excl > 0)

        self.act_auto_proxy.blockSignals(True)
        self.act_auto_proxy.setChecked(self._auto_proxy_enabled)
        self.act_auto_proxy.blockSignals(False)

        proxy_building = self._proxy_worker is not None and self._proxy_worker.isRunning()
        self.act_rebuild_seg_proxy.setEnabled(has_vid and has_trim and not proxy_building)

        self.act_audio_scrub.blockSignals(True)
        self.act_audio_scrub.setChecked(self._audio_scrub_enabled)
        self.act_audio_scrub.blockSignals(False)

        self.act_hdr_tonemap.blockSignals(True)
        self.act_hdr_tonemap.setChecked(self._hdr_to_sdr_enabled)
        self.act_hdr_tonemap.blockSignals(False)

    def _start_auto_update_check(self) -> None:
        if not self.isVisible():
            return
        if should_suppress_auto_update_check():
            return
        self.check_for_updates(manual=False)

    def check_for_updates(self, manual: bool = True, urlopen_fn=None) -> None:
        """Query GitHub latest release asynchronously without blocking the UI thread."""
        if self._update_worker is not None and self._update_worker.isRunning():
            return
        if manual:
            self.statusBar().showMessage(tr("update.status_checking"), 4000)
        worker = UpdateCheckWorker(
            current_version=APP_VERSION,
            is_manual=bool(manual),
            urlopen_fn=urlopen_fn,
            parent=self,
        )
        worker.finished_result.connect(self._on_update_check_finished)
        worker.finished.connect(worker.deleteLater)
        self._update_worker = worker
        worker.start()

    def _refresh_version_badge_ui(self) -> None:
        res = self._latest_update_result
        if res is not None and res.has_update:
            self.btn_version_badge.setText(tr("update.badge_new", ver=res.latest_version))
            self.btn_version_badge.setToolTip(
                tip("update.badge_available")
            )
            self.btn_version_badge.setProperty("updateAvailable", True)
        else:
            self.btn_version_badge.setText(f"v{APP_VERSION}")
            self.btn_version_badge.setToolTip(tip("update.badge_current"))
            self.btn_version_badge.setProperty("updateAvailable", False)
        self.btn_version_badge.style().unpolish(self.btn_version_badge)
        self.btn_version_badge.style().polish(self.btn_version_badge)

    def _on_version_badge_clicked(self) -> None:
        if self._latest_update_result is not None and self._latest_update_result.has_update:
            self._show_update_available_dialog(self._latest_update_result)
        else:
            self.check_for_updates(manual=True)

    def _show_update_available_dialog(self, result: UpdateCheckResult) -> None:
        dlg = UpdateAvailableDialog(result, parent=self)
        dlg.exec()
        if dlg.skipped_chosen and result.latest_version:
            save_skipped_update_version(result.latest_version)

    def _on_update_check_finished(self, result: object, is_manual: bool) -> None:
        if self.sender() is self._update_worker:
            self._update_worker = None
        if not isinstance(result, UpdateCheckResult):
            return
        if result.has_update:
            self._latest_update_result = result
            self._refresh_version_badge_ui()
            skipped = load_skipped_update_version()
            if is_manual or (result.latest_version and result.latest_version != skipped):
                self._show_update_available_dialog(result)
            return

        if result.status == "up_to_date":
            self._latest_update_result = result
            self._refresh_version_badge_ui()
            if is_manual:
                QMessageBox.information(
                    self,
                    tr("update.dialog_title"),
                    tr("update.up_to_date_body", version=result.current_version),
                )
            return

        # Offline / network error: silent on automatic startup check, polite message on manual check
        if is_manual:
            QMessageBox.warning(
                self,
                tr("update.dialog_title"),
                tr("update.check_failed_body", err=result.error_message or "Network unavailable"),
            )

    @property
    def is_dirty(self) -> bool:
        return self._is_dirty

    def _mark_dirty(self, dirty: bool = True, non_undo: bool = False) -> None:
        if dirty:
            if self._loading_video or self._loading_project or self.video_meta is None:
                return
            self._is_dirty = True
            if non_undo:
                self._non_undo_dirty = True
        else:
            self._is_dirty = False
            self._non_undo_dirty = False
            self._saved_undo_state = self._undo_mgr.current_state()
        self._update_window_title()

    def _update_window_title(self) -> None:
        dirty_mark = "*" if self._is_dirty else ""
        if self.project_path and self.video_meta is not None:
            proj_name = Path(self.project_path).name
            vid_name = Path(self.video_path).name if self.video_path else ""
            self.setWindowTitle(
                tr(
                    "app.title_with_project",
                    app_name=APP_NAME,
                    project=f"{proj_name}{dirty_mark}",
                    filename=vid_name,
                    w=self.video_meta.width,
                    h=self.video_meta.height,
                    fps=self.video_meta.fps,
                )
            )
        elif self.video_path and self.video_meta is not None:
            p = Path(self.video_path)
            base = tr(
                "app.title_with_video",
                app_name=APP_NAME,
                filename=p.name,
                w=self.video_meta.width,
                h=self.video_meta.height,
                fps=self.video_meta.fps,
            )
            self.setWindowTitle(f"*{base}" if self._is_dirty else base)
        else:
            self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")

    def retranslate_ui(self) -> None:
        """Refresh all top bar, status bar, inspector, and timeline text & tooltips live."""
        self._update_window_title()

        self.btn_open.setText(tr("top.open_video"))
        self.btn_onboard_trim.setText(tr("onboard.btn_trim"))
        self._sync_pick_target_labels()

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

        self._refresh_undo_buttons()

        # Standard 5-column Menu Bar localization
        self.menu_file.setTitle(tr("menu.file"))
        self.act_open_project.setText(tr("menu.file.open_project"))
        self.menu_recent_projects.setTitle(tr("menu.file.recent_projects"))
        self.act_save_project.setText(tr("menu.file.save_project"))
        self.act_save_project_as.setText(tr("menu.file.save_project_as"))
        self._rebuild_recent_projects_menu()
        self.act_open_video.setText(tr("menu.file.open_video"))
        self.act_save_preset.setText(tr("menu.file.save_preset"))
        self.act_load_preset.setText(tr("menu.file.load_preset"))
        self.act_export_video.setText(tr("menu.file.export"))
        self.act_open_output_dir.setText(tr("menu.file.open_output_dir"))
        self.act_exit.setText(tr("menu.file.exit"))

        self.menu_edit.setTitle(tr("menu.edit"))
        self.act_undo.setText(f"{tr('menu.edit.undo')}\tCtrl+Z")
        self.act_redo.setText(f"{tr('menu.edit.redo')}\tCtrl+Y")
        self.act_trim_in.setText(f"{tr('menu.edit.trim_in')}\tI")
        self.act_trim_out.setText(f"{tr('menu.edit.trim_out')}\tO")
        self.act_trim_split.setText(f"{tr('menu.edit.trim_split')}\tS")
        self.act_trim_toggle.setText(f"{tr('menu.edit.trim_toggle')}\tDel")
        self.act_trim_reset.setText(tr("menu.edit.trim_reset"))
        self.act_reset_color.setText(tr("menu.edit.reset_color"))

        self.menu_view.setTitle(tr("menu.view"))
        self.act_view_source_mode.setText(tr("menu.view.source_preview"))
        self.act_view_inspector.setText(tr("menu.view.inspector"))
        self.act_view_scope.setText(tr("menu.view.scope"))
        self.act_view_overlay.setText(tr("menu.view.tracking_overlay"))
        self.act_view_thirds.setText(tr("menu.view.thirds"))
        self.act_view_safe.setText(tr("menu.view.safe_zone"))
        self.act_view_waveform.setText(tr("menu.view.waveform"))
        self.act_zoom_reset.setText(tr("menu.view.zoom_reset"))
        self.act_timeline_fit.setText(f"{tr('menu.view.timeline_fit')}\tShift+Z")
        self.menu_language.setTitle(tr("menu.view.language"))

        self.menu_tools.setTitle(tr("menu.tools"))
        self._sync_pick_target_labels()
        self.act_relock_here.setText(tr("menu.tools.relock_here"))
        self.act_clear_exclusions.setText(
            tr("menu.tools.clear_exclusions", n=self._session_exclusions.count)
        )
        self.act_face_library.setText(tr("menu.tools.face_library"))
        self._sync_face_db_pill()
        self.act_auto_proxy.setText(tr("menu.tools.auto_proxy"))
        self.act_rebuild_seg_proxy.setText(tr("menu.tools.rebuild_seg_proxy"))
        self.act_audio_scrub.setText(tr("menu.tools.audio_scrub"))
        self.act_hdr_tonemap.setText(tr("menu.tools.hdr_tonemap"))
        self.act_model_manager.setText(tr("menu.tools.model_manager"))
        self.act_open_presets_dir.setText(tr("menu.tools.open_presets_dir"))

        self.menu_help.setTitle(tr("menu.help"))
        self.act_tutorial.setText(tr("menu.help.tutorial"))
        self.act_shortcuts.setText(tr("menu.help.shortcuts"))
        self.act_check_updates.setText(tr("menu.help.check_updates"))
        self.act_open_logs_dir.setText(tr("menu.help.open_logs_dir"))
        self.act_about.setText(tr("menu.help.about", app_name=APP_NAME))

        self.btn_open_output.setText(tr("top.open_output_folder"))
        self.btn_open_output.setToolTip(tip("export.open_output_folder"))
        self.btn_status_open_output.setText(tr("status.open_output_link"))
        self.btn_status_open_output.setToolTip(tip("export.open_output_folder"))
        self._refresh_version_badge_ui()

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
        if not self._view_inspector:
            self.set_inspector_visible(True, persist=False)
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
        if not self._update_auto_checked:
            self._update_auto_checked = True
            if not should_suppress_auto_update_check():
                QTimer.singleShot(1500, self._start_auto_update_check)

    # ------------------------------------------------------------------
    # Drag-and-drop & File Opening
    # ------------------------------------------------------------------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    suf = Path(url.toLocalFile()).suffix.lower()
                    if suf in _VIDEO_EXTS or suf == PROJECT_EXTENSION:
                        event.acceptProposedAction()
                        return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile():
                p = Path(url.toLocalFile())
                if not p.is_file():
                    continue
                suf = p.suffix.lower()
                if suf == PROJECT_EXTENSION:
                    self.open_project(str(p))
                    return
                if suf in _VIDEO_EXTS:
                    self.load_video(str(p))
                    return

    def _on_open_clicked(self) -> None:
        if not self._confirm_discard_unsaved_changes():
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("dialog.open_video_title"),
            "",
            tr("dialog.video_filter"),
        )
        if path:
            self.load_video(path, _skip_unsaved_check=True)

    def load_video(
        self,
        path: str,
        auto_open_picker: bool = False,
        apply_smart_rec: bool = True,
        _skip_unsaved_check: bool = False,
        _from_project: bool = False,
    ) -> None:
        if not _skip_unsaved_check and not _from_project:
            if not self._confirm_discard_unsaved_changes():
                return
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
        if not _from_project:
            self.project_path = None
            self._project_created_utc = ""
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
        self._loading_video = True
        try:
            self.timeline.set_track_result(None, meta.frame_count_estimate, meta.fps)
            self.timeline.reset_zoom()
            self.inspector.set_source_is_vertical(is_vertical_source(meta.width, meta.height))
            self.inspector.set_smart_cut_suggestion(None, has_track=False)
            self._sync_segment_ui()
            self._start_waveform_worker(self.video_path, meta.duration, bool(meta.has_audio))
            self._refresh_smart_recommendation(
                apply_now=bool(apply_smart_rec and self.inspector.chk_auto_apply_rec.isChecked())
            )
            self._sync_export_context()
            self.set_preview_mode("source", rerender=False)
            self._undo_mgr.reset(self._capture_undo_state())
            self._refresh_undo_buttons()
            self._sync_menu_action_states()
            if not _from_project:
                self._mark_dirty(False)
        finally:
            self._loading_video = False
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

    def _has_trimmed_segments(self) -> bool:
        return bool(
            self.segment_plan is not None and not self.segment_plan.is_full_single_segment()
        )

    def _sync_pick_target_labels(self) -> None:
        """Keep target-picking labels strictly in sync with full-video vs trimmed-segment state."""
        if self._has_trimmed_segments() and self.segment_plan is not None:
            enabled = self.segment_plan.enabled_segments()
            eff_dur = self.segment_plan.effective_duration_sec()
            self.btn_pick_target.setText(tr("top.pick_target_segments"))
            self.btn_pick_target.setToolTip(
                tr("top.pick_target_segments_tip", n=len(enabled), dur=eff_dur)
            )
            self.act_pick_target.setText(tr("menu.tools.pick_target_segments"))
            self.lbl_onboard_title.setText(
                tr("onboard.title_trimmed", n=len(enabled), dur=eff_dur)
            )
            self.btn_onboard_pick.setText(tr("onboard.btn_pick_segments"))
        else:
            self.btn_pick_target.setText(tr("top.pick_target"))
            self.btn_pick_target.setToolTip("")
            self.act_pick_target.setText(tr("menu.tools.pick_target"))
            self.lbl_onboard_title.setText(tr("onboard.title"))
            self.btn_onboard_pick.setText(tr("onboard.btn_direct_pick"))

    def _on_onboard_direct_pick_clicked(self) -> None:
        self.onboarding_banner.hide()
        self._open_target_picker(use_segments=True)

    # ------------------------------------------------------------------
    # Multi-Segment Trim Actions (Phase 3.3-A)
    # ------------------------------------------------------------------

    def _sync_segment_ui(self) -> None:
        cur_pts = self._pts_for_frame(self._current_frame_idx) if self.video_meta is not None else 0.0
        self.timeline.set_segment_plan(self.segment_plan)
        has_trim = self._has_trimmed_segments()
        self.preview.set_has_trimmed_segments(has_trim)
        self._sync_pick_target_labels()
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
        self._sync_menu_action_states()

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
        self._sync_menu_action_states()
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
            changed = self.segment_plan.set_master_fade(
                intro_enabled=intro_enabled,
                intro_sec=intro_sec,
                outro_enabled=outro_enabled,
                outro_sec=outro_sec,
            )
            self._sync_export_context()
            if changed and not self._restoring_undo and not self._loading_video and not self._loading_project:
                self._mark_dirty(True)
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
        self._proxy_paused_for_playback = False
        if self._proxy_worker is not None:
            w = self._proxy_worker
            self._proxy_worker = None
            self._proxy_cancelled_silently = True
            try:
                w.request_cancel()
                w.wait(3000)
            except RuntimeError:
                pass
        clear_proxy_reader_pool()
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
        self._proxy_paused_for_playback = False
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
        """Freeze background proxy build in <1ms via NtSuspendProcess without losing progress."""
        self._auto_proxy_timer.stop()
        self._proxy_resume_timer.stop()
        if self._proxy_worker is None or not self._proxy_worker.isRunning():
            return
        self._proxy_worker.pause()
        self._proxy_paused_for_playback = True
        self._proxy_deferred_until_pause = True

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
        self._proxy_paused_for_playback = False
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
            self._is_playing
            or self._is_starting_playback
            or not self.video_path
            or self.video_meta is None
            or self._export_worker is not None
            or self._relock_worker is not None
            or self._exclude_worker is not None
        ):
            return
        # Fast path: resume suspended proxy worker in <1ms without restarting from 0%
        if (
            self._proxy_paused_for_playback
            and self._proxy_worker is not None
            and self._proxy_worker.isRunning()
        ):
            self._proxy_paused_for_playback = False
            self._proxy_deferred_until_pause = False
            self._proxy_worker.resume()
            return
        self._proxy_paused_for_playback = False
        if not self._proxy_deferred_until_pause or self._proxy_worker is not None:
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
        self._sync_menu_action_states()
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
        self._proxy_paused_for_playback = False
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
            include_audio=True,
            parent=self,
        )
        worker.progress.connect(
            lambda pct, _seg=bool(target_ranges): self.preview.set_proxy_state(
                "building", progress=pct, is_segmented=_seg
            )
        )
        worker.span_completed.connect(self._on_proxy_span_completed)
        worker.finished_map.connect(self._on_proxy_map_ready)
        worker.cancelled.connect(self._on_proxy_cancelled)
        worker.failed.connect(self._on_proxy_failed)
        worker.finished.connect(worker.deleteLater)
        self._proxy_worker = worker
        worker.start()

    def _on_proxy_span_completed(self, span_obj: object) -> None:
        """Register each completed 15s proxy chunk immediately so scrubbing & playback benefit live."""
        if (
            self._proxy_worker is None
            or (self.sender() is not None and self.sender() is not self._proxy_worker)
            or self.video_meta is None
        ):
            return
        if not isinstance(span_obj, ProxySpan) or not Path(span_obj.proxy_path).is_file():
            return
        if span_obj not in self._proxy_partial_spans:
            self._proxy_partial_spans.append(span_obj)
        if self._preview_proxy_map is None:
            self._preview_proxy_map = ProxyCoverageMap(spans=[span_obj], is_full=False)
        else:
            self._preview_proxy_map.add_span(span_obj)
        self._preview_proxy_path = self._preview_proxy_map.primary_path
        self._preview_proxy_enabled = True
        self._preview_proxy_baked_sdr = bool(span_obj.baked_sdr)
        self._scrubber_async.set_proxy_map(self._preview_proxy_map, True)

    def _on_proxy_button_clicked(self) -> None:
        # Cancel if currently building
        if self._proxy_worker is not None and self._proxy_worker.isRunning():
            self._proxy_cancelled_silently = False
            self._proxy_deferred_until_pause = False
            self._proxy_paused_for_playback = False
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
        self._proxy_paused_for_playback = False
        self._proxy_deferred_until_pause = False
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
        self._proxy_paused_for_playback = False
        silent = self._proxy_cancelled_silently
        self._proxy_cancelled_silently = False
        self._refresh_proxy_idle_or_active_button()
        if not silent:
            self.preview.show_warning_toast(tr("toast.proxy_cancelled"), duration_ms=2200)

    def _on_proxy_failed(self, err: str) -> None:
        if self.sender() is self._proxy_worker:
            self._proxy_worker = None
        self._proxy_paused_for_playback = False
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
        self._sync_menu_action_states()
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
    # Optional Offline Face DB Pill & Dialog (Two-Tier Identity)
    # ------------------------------------------------------------------

    def _active_face_db_context(self) -> FaceDBMatchContext | None:
        if not self._active_face_db_member_id:
            return None
        ctx = self._face_library.build_match_context(
            self._active_face_db_member_id,
            exclude_group_teammates=self._face_db_exclude_teammates,
        )
        if ctx is None or not ctx.is_valid:
            self._active_face_db_member_id = None
            return None
        return ctx

    def _sync_face_db_pill(self) -> None:
        ctx = self._active_face_db_context()
        if ctx is not None:
            self.btn_face_db.setText(tr("facedb.pill_active", name=ctx.member_name))
            self.btn_face_db.setStyleSheet(
                "QToolButton#FaceDBPill {"
                "  background-color: #162C24; color: #A7F3D0; "
                "  border: 1px solid #10B981; border-radius: 12px; "
                "  padding: 4px 10px; font-size: 11px; font-weight: 600;"
                "}"
                "QToolButton#FaceDBPill:hover { background-color: #1D3B30; }"
                "QToolButton#FaceDBPill::menu-indicator { image: none; }"
            )
            excl_n = ctx.impostor_member_count if ctx.exclude_teammates else 0
            self.btn_face_db.setToolTip(
                tr("facedb.pill_active_tip", label=ctx.display_label, n=excl_n)
            )
        else:
            self.btn_face_db.setText(tr("facedb.pill_off"))
            self.btn_face_db.setStyleSheet(
                "QToolButton#FaceDBPill {"
                "  background-color: #151923; color: #94A3B8; "
                "  border: 1px solid #293040; border-radius: 12px; "
                "  padding: 4px 10px; font-size: 11px; font-weight: 500;"
                "}"
                "QToolButton#FaceDBPill:hover { border-color: #475569; color: #E2E8F0; }"
                "QToolButton#FaceDBPill::menu-indicator { image: none; }"
            )
            self.btn_face_db.setToolTip(tip("facedb.pill"))

    def _set_active_face_db_member(self, member_id: str | None) -> None:
        self._active_face_db_member_id = member_id
        self._sync_face_db_pill()

    def _on_toggle_face_db_exclude_teammates(self, checked: bool) -> None:
        self._face_db_exclude_teammates = bool(checked)
        self._sync_face_db_pill()

    def _rebuild_face_db_menu(self) -> None:
        self._face_db_menu.clear()
        act_off = self._face_db_menu.addAction(tr("facedb.menu_off"))
        act_off.setCheckable(True)
        act_off.setChecked(self._active_face_db_member_id is None)
        act_off.triggered.connect(lambda _c=False: self._set_active_face_db_member(None))

        if self._face_library.groups:
            self._face_db_menu.addSeparator()
            for grp in self._face_library.groups:
                sub = self._face_db_menu.addMenu(grp.name)
                mems = self._face_library.members_in_group(grp.group_id)
                if not mems:
                    empty_act = sub.addAction(tr("facedb.menu_empty_group"))
                    empty_act.setEnabled(False)
                    continue
                for mem in mems:
                    label = tr("facedb.member_tree_row", name=mem.name, n=mem.sample_count)
                    act_m = sub.addAction(label)
                    act_m.setCheckable(True)
                    act_m.setChecked(mem.member_id == self._active_face_db_member_id)
                    act_m.setEnabled(mem.sample_count > 0)
                    mid = mem.member_id
                    act_m.triggered.connect(
                        lambda _c=False, m_id=mid: self._set_active_face_db_member(m_id)
                    )

        self._face_db_menu.addSeparator()
        act_excl = self._face_db_menu.addAction(tr("facedb.menu_exclude_teammates"))
        act_excl.setCheckable(True)
        act_excl.setChecked(self._face_db_exclude_teammates)
        act_excl.triggered.connect(self._on_toggle_face_db_exclude_teammates)

        act_manage = self._face_db_menu.addAction(tr("facedb.menu_manage"))
        act_manage.triggered.connect(self._open_face_library_dialog)

    def _open_face_library_dialog(self) -> None:
        dlg = FaceLibraryDialog(
            store=self._face_library,
            face_extractor=self.face_extractor,
            initial_member_id=self._active_face_db_member_id,
            parent=self,
        )
        dlg.exec()
        if dlg.face_extractor is not None:
            self.face_extractor = dlg.face_extractor
        if dlg.activated_member_id:
            self._active_face_db_member_id = dlg.activated_member_id
        self._sync_face_db_pill()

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

        def _kfs_within_ranges(
            kfs: list[SampledKeyframe], ranges: list[tuple[float, float]] | None
        ) -> bool:
            if not kfs:
                return False
            if not ranges:
                return True
            return all(
                any((s - 0.08) <= float(kf.timestamp) <= (e + 0.08) for s, e in ranges)
                for kf in kfs
            )

        reuse_kfs = (
            self.keyframes
            if (
                _ranges_equal(keep_ranges, self._keyframes_keep_ranges)
                and _kfs_within_ranges(self.keyframes, keep_ranges)
            )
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
            face_db_context=self._active_face_db_context(),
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
        self.set_preview_mode("output", rerender=False)
        self.timeline.ensure_time_visible(self._pts_for_frame(0), playing=False)
        if not self._loading_project:
            self._mark_dirty(True, non_undo=True)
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
        self._maybe_auto_switch_to_output_on_framing_edit()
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
        self.preview.set_skin_roi_visible(
            self._preview_mode == "output" and is_vec and self.preview.skin_roi is not None
        )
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
        self._maybe_auto_switch_to_output_on_framing_edit()
        if self.track_result is None:
            if self.video_meta is not None:
                self._render_current_frame()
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

    def _target_bbox_for_frame(self, idx: int) -> tuple[float, float, float, float] | None:
        if self.track_result is None or not self.track_result.frames:
            return None
        clamped = max(0, min(len(self.track_result.frames) - 1, idx))
        tf = self.track_result.frames[clamped]
        if tf.state == "untracked_disabled":
            return None
        return tf.bbox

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
        is_src = self._preview_mode == "source"
        self.preview.render_frame(
            source_bgr=bgr,
            src_full_w=self.video_meta.width,
            src_full_h=self.video_meta.height,
            center_full_xy=center,
            transform_params=tp,
            grade_params=self.inspector.get_color_params(),
            watermark_cfg=self.inspector.get_watermark_config(),
            frame_state=state,
            proxy_max_dim_override=(1920 if is_hires else 1280) if is_src else (1080 if is_hires else 720),
            is_playing=False,
            transition_effect=trans_eff,
            dissolve_from_bgr=diss_bgr,
            tracking_status=self._tracking_status_for_frame(idx),
            master_fade_gain=fade_gain,
            preview_mode=self._preview_mode,
            target_bbox=self._target_bbox_for_frame(idx),
            has_track=(self.track_result is not None),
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
        proxy_chain: list[ProxySpan] = []
        if self._preview_proxy_enabled:
            if self._preview_proxy_map is not None:
                proxy_chain = self._preview_proxy_map.contiguous_chain_from(start_pts)
                resolved_span = proxy_chain[0] if proxy_chain else None
            elif self._preview_proxy_path and Path(self._preview_proxy_path).is_file():
                resolved_span = ProxySpan(
                    src_start=float(getattr(self.video_meta, "video_start_time", 0.0) or 0.0),
                    src_end=float(self.video_meta.duration or 0.0),
                    proxy_path=self._preview_proxy_path,
                    is_full=True,
                    baked_sdr=self._preview_proxy_baked_sdr,
                )
                proxy_chain = [resolved_span]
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
            is_proxy_stream=use_proxy_file,
            proxy_spans=proxy_chain if use_proxy_file else None,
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
                # If playing an incomplete 15s partial proxy span, seamlessly continue from next span / source
                if self._play_stream.is_proxy_stream:
                    eff_end = float(self.video_meta.duration or 0.0)
                    if self._preview_stop_pts is not None:
                        eff_end = min(eff_end, float(self._preview_stop_pts))
                    elif self.segment_plan is not None and self.segment_plan.enabled_ranges():
                        eff_end = min(eff_end, float(self.segment_plan.enabled_ranges()[-1][1]))
                    if master_pts < eff_end - 0.25:
                        next_pts = min(
                            eff_end,
                            master_pts + (1.0 / max(1.0, float(self.video_meta.fps or 30.0))),
                        )
                        self._jump_playback_to_pts(next_pts)
                        return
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
            proxy_max_dim_override=960 if self._preview_mode == "source" else None,
            is_playing=True,
            transition_effect=trans_eff,
            dissolve_from_bgr=diss_bgr,
            tracking_status=self._tracking_status_for_frame(idx),
            master_fade_gain=fade_gain,
            preview_mode=self._preview_mode,
            target_bbox=self._target_bbox_for_frame(idx),
            has_track=(self.track_result is not None),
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
        self._sync_menu_action_states()
        if cleared > 0:
            self._mark_dirty(True, non_undo=True)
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
        self._sync_menu_action_states()
        self._mark_dirty(True, non_undo=True)
        self._render_current_frame()
        bwd_sec = float(summary.get("backward_retracked_sec", 0.0) or 0.0)
        if bwd_sec > 0.05:
            self.preview.show_warning_toast(
                tr(
                    "toast.relock_bidirectional",
                    bwd=bwd_sec,
                    fwd=float(summary.get("tracked_sec", 0.0)),
                    warnings=len(self.timeline._red_warnings()),
                ),
                duration_ms=3800,
            )
        elif summary.get("early_stopped"):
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
        self._sync_menu_action_states()
        self._mark_dirty(True, non_undo=True)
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
        can_u = self._undo_mgr.can_undo()
        can_r = self._undo_mgr.can_redo()
        self.btn_undo.setEnabled(can_u)
        self.btn_redo.setEnabled(can_r)
        self.btn_undo.setToolTip(tip("top.undo"))
        self.btn_redo.setToolTip(tip("top.redo"))
        if hasattr(self, "act_undo"):
            self.act_undo.setEnabled(can_u)
        if hasattr(self, "act_redo"):
            self.act_redo.setEnabled(can_r)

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
        if self._restoring_undo or self._applying_rec_res or self._loading_video or self._loading_project:
            return
        if self._undo_debounce_timer.isActive():
            self._undo_debounce_timer.stop()
        if self._undo_mgr.push(self._capture_undo_state(), label=label):
            self._refresh_undo_buttons()
            if self.video_meta is not None:
                self._mark_dirty(True)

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
        if self.video_meta is not None:
            cur_snap = self._undo_mgr.current_state()
            if (
                (not self._non_undo_dirty)
                and self._saved_undo_state is not None
                and cur_snap is not None
                and _values_equal(cur_snap, self._saved_undo_state)
            ):
                self._mark_dirty(False)
            else:
                self._mark_dirty(True)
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
        if self.video_meta is not None:
            cur_snap = self._undo_mgr.current_state()
            if (
                (not self._non_undo_dirty)
                and self._saved_undo_state is not None
                and cur_snap is not None
                and _values_equal(cur_snap, self._saved_undo_state)
            ):
                self._mark_dirty(False)
            else:
                self._mark_dirty(True)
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

    # ------------------------------------------------------------------
    # Project Save / Load (.afproj), Relink, Recent Projects & Dirty Guard
    # ------------------------------------------------------------------

    def _rebuild_recent_projects_menu(self, settings: QSettings | None = None) -> None:
        if not hasattr(self, "menu_recent_projects"):
            return
        self.menu_recent_projects.clear()
        recent = load_recent_projects(settings=settings)
        if not recent:
            act_empty = QAction(tr("menu.file.recent_empty"), self)
            act_empty.setEnabled(False)
            self.menu_recent_projects.addAction(act_empty)
            return

        for idx, raw_path in enumerate(recent, start=1):
            p = Path(raw_path)
            parent_name = p.parent.name
            label = f"{idx}. {p.name}" + (f"  ({parent_name})" if parent_name else "")
            act = QAction(label, self)
            act.setToolTip(raw_path)
            act.setData(raw_path)
            act.triggered.connect(
                lambda _checked=False, rp=raw_path: self._on_open_recent_project(rp)
            )
            self.menu_recent_projects.addAction(act)

        self.menu_recent_projects.addSeparator()
        self.act_clear_recent = QAction(tr("menu.file.recent_clear"), self)
        self.act_clear_recent.triggered.connect(self._on_clear_recent_projects)
        self.menu_recent_projects.addAction(self.act_clear_recent)

    def _on_clear_recent_projects(self) -> None:
        clear_recent_projects()
        self._rebuild_recent_projects_menu()

    def _on_open_recent_project(self, raw_path: str) -> None:
        p = Path(raw_path)
        if not p.is_file():
            QMessageBox.warning(
                self,
                tr("dialog.project_missing_title"),
                tr("dialog.project_missing_body", path=raw_path),
            )
            remaining = [
                item
                for item in load_recent_projects()
                if os.path.normcase(os.path.normpath(item))
                != os.path.normcase(os.path.normpath(raw_path))
            ]
            save_recent_projects(remaining)
            self._rebuild_recent_projects_menu()
            return
        self.open_project(str(p))

    def _confirm_discard_unsaved_changes(
        self,
        prompt_callback: Callable[[], str] | None = None,
    ) -> bool:
        """Prompt user before discarding unsaved edits; auto-bypassed in offscreen/smoke tests."""
        if not self._is_dirty or self.video_meta is None:
            return True
        if (
            prompt_callback is None
            and not self._force_unsaved_prompt
            and should_suppress_unsaved_prompt()
        ):
            return True

        if prompt_callback is not None:
            choice = str(prompt_callback() or "cancel").strip().lower()
        else:
            proj_label = (
                Path(self.project_path).name
                if self.project_path
                else (Path(self.video_path).name if self.video_path else APP_NAME)
            )
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle(tr("dialog.unsaved_title"))
            box.setText(tr("dialog.unsaved_body", name=proj_label))
            btn_save = box.addButton(
                tr("dialog.unsaved_save"), QMessageBox.ButtonRole.AcceptRole
            )
            btn_discard = box.addButton(
                tr("dialog.unsaved_discard"), QMessageBox.ButtonRole.DestructiveRole
            )
            btn_cancel = box.addButton(
                tr("dialog.unsaved_cancel"), QMessageBox.ButtonRole.RejectRole
            )
            box.setDefaultButton(btn_save)
            box.exec()
            clicked = box.clickedButton()
            if clicked is btn_save:
                choice = "save"
            elif clicked is btn_discard:
                choice = "discard"
            else:
                choice = "cancel"

        if choice == "discard":
            return True
        if choice == "save":
            return self.save_project()
        return False

    def build_studio_project(self) -> StudioProject:
        """Snapshot the complete current workspace into a StudioProject instance."""
        if not self.video_path or self.video_meta is None:
            raise RuntimeError("No source video loaded.")
        if self._traj_timer.isActive():
            self._traj_timer.stop()
            self._recompute_trajectory()

        src_ref = SourceVideoRef.from_video_meta(
            self.video_path,
            self.video_meta,
            project_dir=Path(self.project_path).parent if self.project_path else None,
        )
        ui_state: dict[str, Any] = {
            "preview_mode": str(self._preview_mode),
            "current_frame_idx": int(self._current_frame_idx),
            "active_tab_idx": int(self.inspector.tabs.currentIndex()),
            "scope_mode": str(self.inspector.color_scope.mode()),
            "skin_roi": (
                [round(float(v), 5) for v in self.preview.skin_roi]
                if self.preview.skin_roi is not None
                else None
            ),
            "smart_cut_min_gap": float(self.inspector.sl_sc_min_gap.value()),
            "smart_cut_min_clip": float(self.inspector.sl_sc_min_clip.value()),
            "smart_cut_padding": float(self.inspector.sl_sc_padding.value()),
            "export_customized": True,
        }
        proj = StudioProject(
            source=src_ref,
            preset=self.get_current_preset().to_dict(),
            segment_plan=self.segment_plan,
            track_result=self.track_result,
            identity_bank=self.identity_bank,
            session_exclusions=self._session_exclusions,
            ui_state=ui_state,
            project_path=self.project_path,
        )
        if self._project_created_utc:
            proj.created_utc = self._project_created_utc
        return proj

    def _default_project_save_path(self) -> str:
        if self.project_path:
            return self.project_path
        if self.video_path:
            vp = Path(self.video_path)
            return str(vp.with_suffix(PROJECT_EXTENSION))
        return str(get_presets_dir() / f"untitled{PROJECT_EXTENSION}")

    def save_project(
        self,
        path: str | Path | None = None,
        save_as: bool = False,
        record_recent: bool = True,
        compress: bool = True,
    ) -> bool:
        """Save the active workspace to a .afproj file (atomic gzip JSON)."""
        if not self.video_path or self.video_meta is None:
            return False

        target: str | Path | None = path
        if target is None:
            if save_as or not self.project_path:
                chosen, _ = QFileDialog.getSaveFileName(
                    self,
                    tr("dialog.save_project_title"),
                    self._default_project_save_path(),
                    tr("dialog.project_filter"),
                )
                if not chosen:
                    return False
                target = chosen
            else:
                target = self.project_path

        try:
            proj = self.build_studio_project()
            saved_path = write_studio_project(proj, target, compress=compress)
            self.project_path = str(saved_path)
            self._project_created_utc = proj.created_utc
            self._mark_dirty(False)
            if record_recent:
                add_recent_project(saved_path)
                self._rebuild_recent_projects_menu()
            self.statusBar().showMessage(
                tr("status.project_saved", name=saved_path.name), 5000
            )
            self.preview.show_warning_toast(
                tr("toast.project_saved", name=saved_path.name), duration_ms=2600
            )
            return True
        except Exception as exc:
            logger.exception("Failed to save project: %s", exc)
            flush_app_logs()
            QMessageBox.critical(
                self,
                tr("dialog.project_save_error_title"),
                tr("dialog.project_save_error_body", err=exc),
            )
            return False

    def _on_save_project_clicked(self) -> None:
        self.save_project(save_as=False)

    def _on_save_project_as_clicked(self) -> None:
        self.save_project(save_as=True)

    def _on_open_project_clicked(self) -> None:
        if not self._confirm_discard_unsaved_changes():
            return
        start_dir = (
            str(Path(self.project_path).parent)
            if self.project_path
            else (str(Path(self.video_path).parent) if self.video_path else "")
        )
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            tr("dialog.open_project_title"),
            start_dir,
            tr("dialog.project_filter"),
        )
        if chosen:
            self.open_project(chosen, _skip_unsaved_check=True)

    def _prompt_relink_video(self, source_ref: SourceVideoRef) -> str | None:
        """Show missing-source dialog and let the user browse for the moved video file."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(tr("dialog.relink_title"))
        box.setText(
            tr(
                "dialog.relink_body",
                path=source_ref.abs_path or source_ref.file_name,
                w=source_ref.width,
                h=source_ref.height,
                dur=source_ref.duration,
            )
        )
        btn_locate = box.addButton(
            tr("dialog.relink_locate"), QMessageBox.ButtonRole.AcceptRole
        )
        box.addButton(tr("dialog.relink_cancel"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_locate)
        box.exec()
        if box.clickedButton() is not btn_locate:
            return None

        start_dir = (
            str(Path(source_ref.abs_path).parent)
            if source_ref.abs_path and Path(source_ref.abs_path).parent.is_dir()
            else ""
        )
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            tr("dialog.relink_browse_title"),
            start_dir,
            tr("dialog.video_filter"),
        )
        return chosen or None

    def _prompt_source_mismatch(
        self, report: SourceMismatchReport, candidate: Path
    ) -> str:
        """Warn user when a relinked video differs in resolution or duration."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(tr("dialog.relink_mismatch_title"))
        box.setText(
            tr(
                "dialog.relink_mismatch_body",
                filename=candidate.name,
                exp_w=report.expected_res[0],
                exp_h=report.expected_res[1],
                exp_dur=report.expected_duration,
                act_w=report.actual_res[0],
                act_h=report.actual_res[1],
                act_dur=report.actual_duration,
            )
        )
        btn_reselect = box.addButton(
            tr("dialog.relink_reselect"), QMessageBox.ButtonRole.AcceptRole
        )
        btn_continue = box.addButton(
            tr("dialog.relink_continue"), QMessageBox.ButtonRole.DestructiveRole
        )
        box.addButton(tr("dialog.relink_cancel"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_reselect)
        box.exec()
        clicked = box.clickedButton()
        if clicked is btn_reselect:
            return "reselect"
        if clicked is btn_continue:
            return "continue"
        return "cancel"

    def open_project(
        self,
        path: str | Path,
        relink_callback: Callable[[SourceVideoRef], str | None] | None = None,
        mismatch_callback: Callable[[SourceMismatchReport, Path], str] | None = None,
        record_recent: bool = True,
        _skip_unsaved_check: bool = False,
        silent_errors: bool = False,
    ) -> bool:
        """Load a .afproj file, relinking source video if moved, without Smart Auto Export override."""
        if not _skip_unsaved_check:
            if not self._confirm_discard_unsaved_changes():
                return False

        proj_path = Path(path).resolve()
        try:
            proj = load_project(proj_path)
        except Exception as exc:
            logger.exception("Failed to load project %s: %s", proj_path, exc)
            flush_app_logs()
            if not silent_errors:
                QMessageBox.critical(
                    self,
                    tr("dialog.project_load_error_title"),
                    tr("dialog.project_load_error_body", err=exc),
                )
            return False

        resolved = resolve_source_video_path(proj.source, proj_path)
        relinked = False
        orig_abs_norm = (
            os.path.normcase(os.path.normpath(proj.source.abs_path))
            if proj.source.abs_path
            else ""
        )

        # Resolve / Relink + resolution & duration fingerprint verification loop
        probed_meta: VideoMetadata | None = None
        while True:
            while resolved is None:
                picked = (
                    relink_callback(proj.source)
                    if relink_callback is not None
                    else self._prompt_relink_video(proj.source)
                )
                if not picked:
                    return False
                cand = Path(picked)
                if not cand.is_file():
                    continue
                resolved = cand.resolve()
                relinked = True

            try:
                probed_meta = VideoReader.probe(resolved)
            except Exception as exc:
                if not silent_errors and relink_callback is None:
                    QMessageBox.warning(
                        self,
                        tr("dialog.video_open_error_title"),
                        tr("dialog.video_open_error_body", err=exc),
                    )
                if relink_callback is not None:
                    return False
                resolved = None
                continue

            report = check_source_video_compatibility(proj.source, probed_meta)
            if not report.is_compatible:
                decision = (
                    mismatch_callback(report, resolved)
                    if mismatch_callback is not None
                    else self._prompt_source_mismatch(report, resolved)
                )
                if decision == "reselect":
                    resolved = None
                    continue
                if decision != "continue":
                    return False
            break

        if resolved is None or probed_meta is None:
            return False

        if orig_abs_norm and os.path.normcase(os.path.normpath(str(resolved))) != orig_abs_norm:
            relinked = True

        self._loading_project = True
        try:
            # 1) Load source video with Smart Auto Export strictly disabled
            self.load_video(
                str(resolved),
                auto_open_picker=False,
                apply_smart_rec=False,
                _skip_unsaved_check=True,
                _from_project=True,
            )
            if self.video_meta is None:
                return False

            self.project_path = str(proj_path)
            self._project_created_utc = proj.created_utc

            # 2) Restore SegmentPlan
            if proj.segment_plan is not None:
                self.segment_plan = SegmentPlan.from_dict(
                    proj.segment_plan.to_dict(),
                    duration_fallback=self.video_meta.duration,
                )

            # 3) Restore IdentityBank & SessionImpostorExclusions (Re-Lock ready)
            self.identity_bank = proj.identity_bank
            db_ref = getattr(self.identity_bank, "db_profile_ref", None) if self.identity_bank is not None else None
            if isinstance(db_ref, dict) and db_ref.get("member_id"):
                ref_mid = str(db_ref["member_id"])
                if self._face_library.get_member(ref_mid) is not None:
                    self._active_face_db_member_id = ref_mid
                    self._face_db_exclude_teammates = bool(db_ref.get("exclude_teammates", True))
                else:
                    self._active_face_db_member_id = None
            else:
                self._active_face_db_member_id = None
            self._sync_face_db_pill()
            self._session_exclusions = (
                proj.session_exclusions
                if proj.session_exclusions is not None
                else SessionImpostorExclusions()
            )

            # 4) Apply full StudioPreset (including HDR->SDR, color, watermark, framing, export)
            preset = StudioPreset.from_dict(proj.preset or {})
            self.apply_preset(preset, record_undo=False, recompute_traj=False)

            # Lock Export as customized so Smart Auto Export / EncoderProbeWorker NEVER overwrite it
            self.inspector.mark_export_customized(True)
            self._refresh_smart_recommendation(apply_now=False)

            # 5) Restore TrackResult (0-second reopen without AI re-tracking)
            if proj.track_result is not None:
                proj.track_result.video_meta = self.video_meta
                self.track_result = proj.track_result
                self.onboarding_banner.hide()
                self._recompute_trajectory()
                self.timeline.set_track_result(
                    self.track_result,
                    len(self.track_result.frames),
                    self.track_result.video_meta.fps,
                )
                self.btn_export.setEnabled(True)
            else:
                self.track_result = None
                self.stabilization_states = []
                self.btn_export.setEnabled(False)

            # 6) Restore UI state (Smart Cut params, Scope, Skin ROI, Tab, Preview Mode, Frame)
            ui_state = proj.ui_state or {}
            if "smart_cut_min_gap" in ui_state:
                self.inspector.sl_sc_min_gap.set_value(
                    float(ui_state["smart_cut_min_gap"]), emit=False
                )
            if "smart_cut_min_clip" in ui_state:
                self.inspector.sl_sc_min_clip.set_value(
                    float(ui_state["smart_cut_min_clip"]), emit=False
                )
            if "smart_cut_padding" in ui_state:
                self.inspector.sl_sc_padding.set_value(
                    float(ui_state["smart_cut_padding"]), emit=False
                )
            self._refresh_smart_cut_suggestion(show_toast=False)

            scope_mode = str(ui_state.get("scope_mode", "") or "").lower()
            if scope_mode in ("histogram", "vectorscope"):
                self.inspector.color_scope.set_mode(scope_mode)

            raw_roi = ui_state.get("skin_roi")
            restored_roi: tuple[float, float, float, float] | None = None
            if isinstance(raw_roi, (list, tuple)) and len(raw_roi) >= 4:
                restored_roi = (
                    float(raw_roi[0]),
                    float(raw_roi[1]),
                    float(raw_roi[2]),
                    float(raw_roi[3]),
                )
                self.preview.set_skin_roi(restored_roi, emit=False)
            else:
                self.preview.clear_skin_roi(emit=False)

            raw_tab = ui_state.get("active_tab_idx")
            if isinstance(raw_tab, int) and 0 <= raw_tab < self.inspector.tabs.count():
                self.inspector.tabs.setCurrentIndex(raw_tab)

            default_pm = "output" if self.track_result is not None else "source"
            saved_pm = str(ui_state.get("preview_mode", default_pm) or default_pm).lower()
            norm_pm = "source" if saved_pm == "source" else "output"
            self.set_preview_mode(norm_pm, rerender=False)
            if norm_pm == "source":
                self.preview.set_skin_roi_mode(False)
                self.preview.set_skin_roi_visible(False)
                self.inspector.color_scope.set_skin_roi(None)
            else:
                self.inspector.color_scope.set_skin_roi(restored_roi)
                is_vec = self.inspector.color_scope.mode() == "vectorscope"
                self.preview.set_skin_roi_visible(is_vec and restored_roi is not None)

            total_f = max(1, self._total_frames())
            saved_idx = int(ui_state.get("current_frame_idx", 0) or 0)
            self._current_frame_idx = max(0, min(total_f - 1, saved_idx))
            cur_pts = self._pts_for_frame(self._current_frame_idx)
            self.timeline.set_current_frame(self._current_frame_idx, pts=cur_pts)
            self.timeline.ensure_time_visible(cur_pts, playing=False)

            self._sync_segment_ui()
            self._sync_export_context()
            self._undo_mgr.reset(self._capture_undo_state())
            self._refresh_undo_buttons()
            self._sync_menu_action_states()
        finally:
            self._loading_project = False

        if relinked:
            self._mark_dirty(True, non_undo=True)
        else:
            self._mark_dirty(False)

        if record_recent:
            add_recent_project(proj_path)
            self._rebuild_recent_projects_menu()

        self._render_current_frame(sync_fallback=True)
        toast_key = "toast.project_loaded_relinked" if relinked else "toast.project_loaded"
        self.preview.show_warning_toast(
            tr(toast_key, name=proj_path.name), duration_ms=3200
        )
        self.statusBar().showMessage(
            tr("status.project_loaded", name=proj_path.name), 5000
        )
        return True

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
        self._sync_menu_action_states()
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
        self._sync_menu_action_states()

    def _on_export_ok(self, res: object) -> None:
        self._reset_export_ui()
        if isinstance(res, BatchExportResult):
            names = [Path(r.output_path).name for r in res.results[:6]]
            if len(res.results) > 6:
                names.append(f"... (+{len(res.results) - 6})")
            self._record_last_export(
                res.output_dir,
                is_dir=True,
                summary=f"{res.total_segments} clips · {res.encoder_used}",
            )
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Information)
            box.setWindowTitle(tr("dialog.batch_export_complete_title"))
            box.setText(
                tr(
                    "dialog.batch_export_complete_body",
                    count=res.total_segments,
                    dir=res.output_dir,
                    encoder=res.encoder_used,
                    audio=res.audio_mode_used or "none",
                    elapsed=res.total_elapsed_sec,
                    files="\n".join(names),
                )
            )
            btn_open_dir = box.addButton(
                tr("dialog.open_output_folder"), QMessageBox.ButtonRole.ActionRole
            )
            box.addButton(QMessageBox.StandardButton.Ok)
            box.exec()
            if box.clickedButton() is btn_open_dir:
                self._open_last_export_location()
            return
        assert isinstance(res, ExportResult)
        audio_desc = res.audio_mode_used or ("copy" if res.has_audio else "none")
        self._record_last_export(
            res.output_path,
            is_dir=False,
            summary=f"{res.width}×{res.height} @ {res.target_fps:.2f}fps · {res.encoder_used}",
        )
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(tr("dialog.export_complete_title"))
        box.setText(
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
            )
        )
        btn_open_dir = box.addButton(
            tr("dialog.open_output_folder"), QMessageBox.ButtonRole.ActionRole
        )
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()
        if box.clickedButton() is btn_open_dir:
            self._open_last_export_location()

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
        if not self._confirm_discard_unsaved_changes():
            event.ignore()
            return
        if getattr(self, "_tutorial_overlay", None) is not None and self._tutorial_overlay.is_active:
            self.removeEventFilter(self._tutorial_overlay)
            self._tutorial_overlay.hide()
        self._auto_proxy_timer.stop()
        self._proxy_resume_timer.stop()
        self._stop_playback()
        self._stop_warmup_worker()
        self._stop_waveform_worker()
        self._audio_player.close()
        self._audio_scrub_player.stop()
        clear_proxy_reader_pool()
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
        if self._update_worker is not None:
            w_upd = self._update_worker
            self._update_worker = None
            try:
                w_upd.wait(1500)
            except RuntimeError:
                pass
        self._cleanup_preview_proxy()
        self._close_proxy_reader()
        self._release_ai_models_for_export()
        cleanup_input_cache()
        super().closeEvent(event)
