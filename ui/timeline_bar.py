"""Bottom Timeline Bar with scrubbable red occlusion markers, frame step, and Quick Re-Lock."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.tracker import TrackResult, WarningMarker
from ui.i18n import tip, tr


def _fmt_timecode(sec: float) -> str:
    sec = max(0.0, float(sec))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


class TimelineScrubber(QWidget):
    """Custom timeline track painting red occlusion spans, manual lock ticks, and playhead."""

    frame_seeked = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.total_frames = 0
        self.current_frame = 0
        self.warnings: list[WarningMarker] = []
        self.manual_frames: list[int] = []
        self._dragging = False
        self.setMinimumHeight(34)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_track_data(self, total_frames: int, warnings: list[WarningMarker], manual_frames: list[int]) -> None:
        self.total_frames = max(0, int(total_frames))
        self.warnings = list(warnings)
        self.manual_frames = list(manual_frames)
        self.update()

    def set_current_frame(self, idx: int) -> None:
        self.current_frame = max(0, min(max(0, self.total_frames - 1), int(idx)))
        self.update()

    def _x_to_frame(self, x: float) -> int:
        if self.total_frames <= 1:
            return 0
        pad = 10.0
        usable = max(1.0, self.width() - 2.0 * pad)
        frac = max(0.0, min(1.0, (x - pad) / usable))
        return int(round(frac * (self.total_frames - 1)))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.total_frames > 0:
            self._dragging = True
            self.frame_seeked.emit(self._x_to_frame(event.position().x()))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and self.total_frames > 0:
            self.frame_seeked.emit(self._x_to_frame(event.position().x()))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging = False

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        pad = 10
        w = max(4, self.width() - pad * 2)
        cy = self.height() // 2
        track_h = 10
        y0 = cy - track_h // 2

        # Base groove
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#2E2E36"))
        p.drawRoundedRect(pad, y0, w, track_h, 4, 4)

        if self.total_frames <= 1:
            return

        denom = float(self.total_frames - 1)
        # Played progress fill
        cur_x = pad + int(round((self.current_frame / denom) * w))
        p.setBrush(QColor("#3B82F6"))
        p.drawRoundedRect(pad, y0, max(2, cur_x - pad), track_h, 4, 4)

        # Red occlusion warning spans
        p.setBrush(QColor(239, 68, 68, 225))
        for warn in self.warnings:
            x0 = pad + int(round((warn.start_frame / denom) * w))
            x1 = pad + int(round((warn.end_frame / denom) * w))
            span_w = max(4, x1 - x0)
            p.drawRect(x0, y0 - 3, span_w, track_h + 6)

        # Green manual re-lock markers
        p.setPen(QPen(QColor("#22C55E"), 2))
        for m_idx in self.manual_frames:
            mx = pad + int(round((m_idx / denom) * w))
            p.drawLine(mx, y0 - 4, mx, y0 + track_h + 4)

        # Playhead handle
        p.setPen(QPen(QColor("#FFFFFF"), 2))
        p.setBrush(QColor("#3B82F6"))
        p.drawEllipse(cur_x - 6, cy - 6, 12, 12)


class TimelineBar(QFrame):
    """Bottom transport bar with Play/Pause, arrow stepping, issue jump, and Quick Re-Lock."""

    play_toggled = Signal()
    step_requested = Signal(int)  # -1 or +1
    frame_seeked = Signal(int)
    relock_requested = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("TimelineBar")
        self._warnings: list[WarningMarker] = []
        self._total_frames = 0
        self._fps = 30.0
        self._current_frame = 0
        self._last_pts: float | None = None
        self._is_playing = False
        self._has_track_data = False
        self._build_ui()
        self.retranslate_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 6, 10, 8)
        root.setSpacing(6)

        self.scrubber = TimelineScrubber()
        self.scrubber.frame_seeked.connect(self.frame_seeked)
        root.addWidget(self.scrubber)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)

        self.btn_prev_frame = QPushButton("< Frame")
        self.btn_prev_frame.clicked.connect(lambda: self.step_requested.emit(-1))
        ctrl.addWidget(self.btn_prev_frame)

        self.btn_play = QPushButton("Play")
        self.btn_play.setObjectName("PrimaryButton")
        self.btn_play.setMinimumWidth(78)
        self.btn_play.clicked.connect(self.play_toggled)
        ctrl.addWidget(self.btn_play)

        self.btn_next_frame = QPushButton("Frame >")
        self.btn_next_frame.clicked.connect(lambda: self.step_requested.emit(1))
        ctrl.addWidget(self.btn_next_frame)

        self.lbl_timecode = QLabel("00:00.00 / 00:00.00  |  Frame 0 / 0")
        self.lbl_timecode.setStyleSheet("font-family: Consolas, monospace; font-size: 12px;")
        ctrl.addWidget(self.lbl_timecode)

        ctrl.addStretch(1)

        self.lbl_issues = QLabel("Issues: 0")
        self.lbl_issues.setObjectName("MutedLabel")
        ctrl.addWidget(self.lbl_issues)

        self.btn_prev_issue = QPushButton("Prev Issue")
        self.btn_prev_issue.clicked.connect(self._jump_prev_issue)
        ctrl.addWidget(self.btn_prev_issue)

        self.btn_next_issue = QPushButton("Next Issue")
        self.btn_next_issue.clicked.connect(self._jump_next_issue)
        ctrl.addWidget(self.btn_next_issue)

        self.btn_relock = QPushButton("Re-Lock Target Here")
        self.btn_relock.setObjectName("SuccessButton")
        self.btn_relock.clicked.connect(lambda: self.relock_requested.emit(self._current_frame))
        ctrl.addWidget(self.btn_relock)

        root.addLayout(ctrl)
        self.set_enabled_controls(False)

    def set_enabled_controls(self, enabled: bool) -> None:
        for w in (
            self.btn_prev_frame,
            self.btn_play,
            self.btn_next_frame,
            self.btn_prev_issue,
            self.btn_next_issue,
            self.btn_relock,
        ):
            w.setEnabled(enabled)

    def set_playing(self, playing: bool) -> None:
        self._is_playing = playing
        self.btn_play.setText(tr("timeline.pause") if playing else tr("timeline.play"))

    def set_track_result(self, track_result: TrackResult | None, total_frames: int, fps: float) -> None:
        self._total_frames = max(0, int(total_frames))
        self._fps = float(fps or 30.0)
        self._has_track_data = True
        if track_result is not None:
            self._warnings = list(track_result.warnings)
            manual = [f.frame_index for f in track_result.frames if f.state == "locked_manual"]
        else:
            self._warnings = []
            manual = []
        self.scrubber.set_track_data(self._total_frames, self._warnings, manual)
        n_warn = len(self._warnings)
        self.lbl_issues.setText(tr("timeline.red_markers", n=n_warn))
        self.lbl_issues.setStyleSheet(
            "color: #EF4444; font-weight: 700;" if n_warn > 0 else "color: #22C55E; font-weight: 600;"
        )
        self.btn_prev_issue.setEnabled(n_warn > 0)
        self.btn_next_issue.setEnabled(n_warn > 0)
        self.set_enabled_controls(self._total_frames > 0)
        self.set_current_frame(self._current_frame)

    def set_current_frame(self, idx: int, pts: float | None = None) -> None:
        self._current_frame = max(0, min(max(0, self._total_frames - 1), int(idx)))
        self._last_pts = pts
        self.scrubber.set_current_frame(self._current_frame)
        cur_sec = pts if pts is not None else (self._current_frame / max(1e-3, self._fps))
        tot_sec = (max(0, self._total_frames - 1)) / max(1e-3, self._fps)
        self.lbl_timecode.setText(
            tr(
                "timeline.timecode",
                cur=_fmt_timecode(cur_sec),
                tot=_fmt_timecode(tot_sec),
                f_cur=self._current_frame + (1 if self._total_frames else 0),
                f_tot=self._total_frames,
            )
        )

    def retranslate_ui(self) -> None:
        """Refresh all timeline labels, buttons, and hover tooltips live."""
        self.btn_prev_frame.setText(tr("timeline.prev_frame"))
        self.btn_play.setText(tr("timeline.pause") if self._is_playing else tr("timeline.play"))
        self.btn_next_frame.setText(tr("timeline.next_frame"))
        self.btn_prev_issue.setText(tr("timeline.prev_issue"))
        self.btn_next_issue.setText(tr("timeline.next_issue"))
        self.btn_relock.setText(tr("timeline.relock"))

        self.scrubber.setToolTip(tip("timeline.scrubber"))
        self.lbl_issues.setToolTip(tip("timeline.issues"))
        jump_tip = tip("timeline.jump_issue")
        self.btn_prev_issue.setToolTip(jump_tip)
        self.btn_next_issue.setToolTip(jump_tip)
        self.btn_relock.setToolTip(tip("timeline.relock"))

        if self._has_track_data:
            self.lbl_issues.setText(tr("timeline.red_markers", n=len(self._warnings)))
        else:
            self.lbl_issues.setText(tr("timeline.issues_zero"))
        self.set_current_frame(self._current_frame, pts=self._last_pts)

    def _jump_prev_issue(self) -> None:
        if not self._warnings:
            return
        mids = [(w.start_frame + w.end_frame) // 2 for w in self._warnings]
        prev_mids = [m for m in mids if m < self._current_frame - 2]
        target = prev_mids[-1] if prev_mids else mids[-1]
        self.frame_seeked.emit(target)

    def _jump_next_issue(self) -> None:
        if not self._warnings:
            return
        mids = [(w.start_frame + w.end_frame) // 2 for w in self._warnings]
        next_mids = [m for m in mids if m > self._current_frame + 2]
        target = next_mids[0] if next_mids else mids[0]
        self.frame_seeked.emit(target)
