"""Bottom Timeline Bar with scrubbable red occlusion markers, frame step, and Quick Re-Lock."""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QMouseEvent, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.segments import SegmentPlan, VideoSegment
from core.tracker import TrackResult, WarningMarker
from ui.i18n import tip, tr


def _fmt_timecode(sec: float) -> str:
    sec = max(0.0, float(sec))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


class TimelineScrubber(QWidget):
    """Custom timeline track painting segments, red occlusion spans, manual lock ticks, and playhead."""

    frame_seeked = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.total_frames = 0
        self.current_frame = 0
        self.warnings: list[WarningMarker] = []
        self.manual_frames: list[int] = []
        self.segments: list[VideoSegment] = []
        self.duration_sec: float = 0.0
        self.current_pts: float = 0.0
        self._dragging = False
        self.setMinimumHeight(34)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_track_data(self, total_frames: int, warnings: list[WarningMarker], manual_frames: list[int]) -> None:
        self.total_frames = max(0, int(total_frames))
        self.warnings = list(warnings)
        self.manual_frames = list(manual_frames)
        self.update()

    def set_segments(self, segments: list[VideoSegment], duration_sec: float) -> None:
        self.segments = list(segments)
        self.duration_sec = max(0.0, float(duration_sec))
        self.update()

    def set_current_frame(self, idx: int, pts: float | None = None) -> None:
        self.current_frame = max(0, min(max(0, self.total_frames - 1), int(idx)))
        if pts is not None:
            self.current_pts = max(0.0, float(pts))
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
        track_h = 12
        y0 = cy - track_h // 2

        # Base groove
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#1E2330"))
        p.drawRoundedRect(pad, y0, w, track_h, 4, 4)

        if self.total_frames <= 1:
            return

        denom = float(self.total_frames - 1)
        cur_x = pad + int(round((self.current_frame / denom) * w))

        # Segment-aware painting (enabled deep-blue blocks, hatched slate skipped blocks)
        if self.segments and self.duration_sec > 1e-4:
            dur = self.duration_sec
            active_idx = -1
            for i, seg in enumerate(self.segments):
                if seg.start_sec - 1e-4 <= self.current_pts <= seg.end_sec + 1e-4:
                    active_idx = i
                    break

            for i, seg in enumerate(self.segments):
                x0 = pad + int(round((max(0.0, min(dur, seg.start_sec)) / dur) * w))
                x1 = pad + int(round((max(0.0, min(dur, seg.end_sec)) / dur) * w))
                seg_w = max(2, x1 - x0)
                if seg.enabled:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor("#1D3557"))
                    p.drawRoundedRect(x0, y0, seg_w, track_h, 3, 3)
                    # Played progress highlight strictly inside enabled spans
                    if cur_x > x0:
                        prog_w = max(2, min(x1, cur_x) - x0)
                        p.setBrush(QColor("#3B82F6"))
                        p.drawRoundedRect(x0, y0, prog_w, track_h, 3, 3)
                    if i == active_idx and len(self.segments) > 1:
                        p.setPen(QPen(QColor("#93C5FD"), 1.0))
                        p.setBrush(Qt.BrushStyle.NoBrush)
                        p.drawRoundedRect(x0, y0, seg_w, track_h, 3, 3)
                else:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor("#171B24"))
                    p.drawRoundedRect(x0, y0, seg_w, track_h, 3, 3)
                    p.setBrush(QBrush(QColor(100, 116, 139, 95), Qt.BrushStyle.BDiagPattern))
                    p.drawRoundedRect(x0, y0, seg_w, track_h, 3, 3)
                    if i == active_idx:
                        p.setPen(QPen(QColor("#94A3B8"), 1.0))
                        p.setBrush(Qt.BrushStyle.NoBrush)
                        p.drawRoundedRect(x0, y0, seg_w, track_h, 3, 3)

            # Crisp cut divider lines between adjacent segments
            if len(self.segments) > 1:
                p.setPen(QPen(QColor("#E4E4E7"), 1.5))
                for seg in self.segments[:-1]:
                    dx = pad + int(round((max(0.0, min(dur, seg.end_sec)) / dur) * w))
                    p.drawLine(dx, y0 - 3, dx, y0 + track_h + 3)
        else:
            # Played progress fill (legacy single-groove rendering)
            p.setBrush(QColor("#3B82F6"))
            p.drawRoundedRect(pad, y0, max(2, cur_x - pad), track_h, 4, 4)

        # Red occlusion warning spans
        p.setPen(Qt.PenStyle.NoPen)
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

        # Precision NLE playhead: slim vertical line + inverted top triangle pointer
        fx = float(cur_x)
        line_top = float(y0 - 2)
        line_bot = float(y0 + track_h + 5)
        p.setPen(QPen(QColor(14, 16, 21, 185), 3.6))
        p.drawLine(QPointF(fx, line_top), QPointF(fx, line_bot))
        p.setPen(QPen(QColor("#F8FAFC"), 1.8))
        p.drawLine(QPointF(fx, line_top), QPointF(fx, line_bot))

        head = QPolygonF(
            [
                QPointF(fx - 5.0, float(y0 - 8)),
                QPointF(fx + 5.0, float(y0 - 8)),
                QPointF(fx + 5.0, float(y0 - 4)),
                QPointF(fx, float(y0 + 1)),
                QPointF(fx - 5.0, float(y0 - 4)),
            ]
        )
        p.setPen(QPen(QColor("#F8FAFC"), 1.0))
        p.setBrush(QColor("#60A5FA"))
        p.drawPolygon(head)


class TimelineBar(QFrame):
    """Bottom transport bar with Play/Pause, arrow stepping, compact trim controls, issue jump, and Quick Re-Lock."""

    play_toggled = Signal()
    step_requested = Signal(int)  # -1 or +1
    frame_seeked = Signal(int)
    relock_requested = Signal(int)
    set_in_requested = Signal()
    set_out_requested = Signal()
    split_requested = Signal()
    toggle_segment_requested = Signal()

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
        self._has_track_result = False
        self._segment_plan: SegmentPlan | None = None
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
        ctrl.setSpacing(6)

        self.btn_prev_frame = QPushButton("< Frame")
        self.btn_prev_frame.clicked.connect(lambda: self.step_requested.emit(-1))
        ctrl.addWidget(self.btn_prev_frame)

        self.btn_play = QPushButton("Play")
        self.btn_play.setObjectName("PrimaryButton")
        self.btn_play.setMinimumWidth(72)
        self.btn_play.clicked.connect(self.play_toggled)
        ctrl.addWidget(self.btn_play)

        self.btn_next_frame = QPushButton("Frame >")
        self.btn_next_frame.clicked.connect(lambda: self.step_requested.emit(1))
        ctrl.addWidget(self.btn_next_frame)

        self.lbl_timecode = QLabel("00:00.00 / 00:00.00  |  Frame 0 / 0")
        self.lbl_timecode.setObjectName("TimecodeLabel")
        self.lbl_timecode.setStyleSheet(
            'font-family: "Cascadia Mono", "Consolas", "Courier New", monospace; font-size: 12px; font-weight: 600;'
        )
        ctrl.addWidget(self.lbl_timecode)

        # Compact inline trim buttons (detailed segment list & transitions live in [Trim] tab)
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color: #293040;")
        ctrl.addWidget(sep)

        self.btn_set_in = QPushButton()
        self.btn_set_in.setStyleSheet("padding: 4px 8px;")
        self.btn_set_in.clicked.connect(self.set_in_requested)
        ctrl.addWidget(self.btn_set_in)

        self.btn_set_out = QPushButton()
        self.btn_set_out.setStyleSheet("padding: 4px 8px;")
        self.btn_set_out.clicked.connect(self.set_out_requested)
        ctrl.addWidget(self.btn_set_out)

        self.btn_split = QPushButton()
        self.btn_split.setStyleSheet("padding: 4px 8px;")
        self.btn_split.clicked.connect(self.split_requested)
        ctrl.addWidget(self.btn_split)

        self.btn_toggle_seg = QPushButton()
        self.btn_toggle_seg.setStyleSheet("padding: 4px 8px;")
        self.btn_toggle_seg.clicked.connect(self.toggle_segment_requested)
        ctrl.addWidget(self.btn_toggle_seg)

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
            self.btn_set_in,
            self.btn_set_out,
            self.btn_split,
            self.btn_toggle_seg,
            self.btn_prev_issue,
            self.btn_next_issue,
            self.btn_relock,
        ):
            w.setEnabled(enabled)
        if enabled:
            self.btn_prev_issue.setEnabled(len(self._warnings) > 0)
            self.btn_next_issue.setEnabled(len(self._warnings) > 0)
            self.btn_relock.setEnabled(self._has_track_result)
            self._refresh_toggle_seg_button()

    def set_playing(self, playing: bool) -> None:
        self._is_playing = playing
        self.btn_play.setText(tr("timeline.pause") if playing else tr("timeline.play"))

    def set_segment_plan(self, plan: SegmentPlan | None) -> None:
        self._segment_plan = plan
        if plan is None:
            self.scrubber.set_segments([], 0.0)
        else:
            self.scrubber.set_segments(plan.segments, plan.duration_sec)
        self._refresh_toggle_seg_button()

    def _current_pts_sec(self) -> float:
        if self._last_pts is not None:
            return float(self._last_pts)
        return self._current_frame / max(1e-3, self._fps)

    def _refresh_toggle_seg_button(self) -> None:
        if self._segment_plan is None or not self._segment_plan.segments:
            self.btn_toggle_seg.setText(tr("timeline.disable_seg"))
            self.btn_toggle_seg.setEnabled(False)
            return
        idx = self._segment_plan.segment_index_at(self._current_pts_sec())
        seg = self._segment_plan.segments[idx]
        if seg.enabled:
            self.btn_toggle_seg.setText(tr("timeline.disable_seg"))
            can_disable = len(self._segment_plan.enabled_segments()) > 1
            self.btn_toggle_seg.setEnabled(self._total_frames > 0 and can_disable)
        else:
            self.btn_toggle_seg.setText(tr("timeline.enable_seg"))
            self.btn_toggle_seg.setEnabled(self._total_frames > 0)

    def set_track_result(self, track_result: TrackResult | None, total_frames: int, fps: float) -> None:
        self._total_frames = max(0, int(total_frames))
        self._fps = float(fps or 30.0)
        self._has_track_data = True
        self._has_track_result = track_result is not None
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
        self.set_enabled_controls(self._total_frames > 0)
        self.set_current_frame(self._current_frame)

    def set_current_frame(self, idx: int, pts: float | None = None) -> None:
        self._current_frame = max(0, min(max(0, self._total_frames - 1), int(idx)))
        self._last_pts = pts
        cur_sec = pts if pts is not None else (self._current_frame / max(1e-3, self._fps))
        self.scrubber.set_current_frame(self._current_frame, pts=cur_sec)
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
        self._refresh_toggle_seg_button()

    def retranslate_ui(self) -> None:
        """Refresh all timeline labels, buttons, and hover tooltips live."""
        self.btn_prev_frame.setText(tr("timeline.prev_frame"))
        self.btn_play.setText(tr("timeline.pause") if self._is_playing else tr("timeline.play"))
        self.btn_next_frame.setText(tr("timeline.next_frame"))
        self.btn_set_in.setText(tr("timeline.set_in"))
        self.btn_set_in.setToolTip(tip("timeline.set_in"))
        self.btn_set_out.setText(tr("timeline.set_out"))
        self.btn_set_out.setToolTip(tip("timeline.set_out"))
        self.btn_split.setText(tr("timeline.split"))
        self.btn_split.setToolTip(tip("timeline.split"))
        self.btn_toggle_seg.setToolTip(tip("timeline.toggle_seg"))
        self._refresh_toggle_seg_button()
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
