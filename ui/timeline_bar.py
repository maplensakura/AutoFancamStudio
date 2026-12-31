"""Bottom Timeline Bar with waveform overlay, 1x-20x zoom/pan, boundary drag, markers, and Quick Re-Lock."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QMouseEvent,
    QPainter,
    QPen,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollBar,
    QVBoxLayout,
    QWidget,
)

from core.segments import SegmentPlan, VideoSegment
from core.tracker import TrackResult, WarningMarker, classify_warning_severity
from core.waveform import AudioWaveformData
from ui.i18n import tip, tr


def _resolve_warning_severity(warn: WarningMarker) -> str:
    sev = str(getattr(warn, "severity", "") or "").strip().lower()
    if sev in ("high", "low"):
        return sev
    return classify_warning_severity(warn, frames=None, src_w=0.0)


def _fmt_timecode(sec: float) -> str:
    sec = max(0.0, float(sec))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


class TimelineScrubber(QWidget):
    """Custom timeline track with waveform overlay, zoom/pan, edge trimming, occlusion spans, and playhead."""

    MIN_ZOOM: float = 1.0
    MAX_ZOOM: float = 20.0
    EDGE_HIT_TOL_PX: float = 6.0
    TRACK_PAD: float = 10.0

    frame_seeked = Signal(int)
    question_marker_clicked = Signal(int)  # midpoint frame index of clicked '?' low-confidence span
    segment_edge_previewed = Signal(str, str, float)  # seg_id, "start"|"end", new_sec
    segment_edge_committed = Signal(str, str, float)  # seg_id, "start"|"end", new_sec
    view_changed = Signal(float, float, float)  # zoom_factor, view_start_sec, view_end_sec

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.total_frames = 0
        self.current_frame = 0
        self.warnings: list[WarningMarker] = []
        self.manual_frames: list[int] = []
        self.confidence_spans: list[tuple[int, int, str]] = []  # (start_f, end_f, "high"|"low")
        self._question_badges: list[tuple[QRectF, WarningMarker]] = []
        self._hover_question_idx: int = -1
        self.segments: list[VideoSegment] = []
        self.duration_sec: float = 0.0
        self.current_pts: float = 0.0
        self.waveform: AudioWaveformData | None = None
        self.show_waveform: bool = True

        self.zoom_factor: float = 1.0
        self.view_start_sec: float = 0.0

        self._drag_mode: str = ""  # "", "seek", "edge", "pan"
        self._hover_edge: tuple[str, str] | None = None  # (seg_id, "start"|"end")
        self._drag_edge: tuple[str, str] | None = None
        self._drag_edge_initial_sec: float = 0.0
        self._drag_edge_last_sec: float = 0.0
        self._drag_edge_changed: bool = False
        self._pan_start_x: float = 0.0
        self._pan_start_view_sec: float = 0.0

        self.setMinimumHeight(48)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_track_data(
        self,
        total_frames: int,
        warnings: list[WarningMarker],
        manual_frames: list[int],
        confidence_spans: list[tuple[int, int, str]] | None = None,
    ) -> None:
        self.total_frames = max(0, int(total_frames))
        self.warnings = list(warnings)
        self.manual_frames = list(manual_frames)
        self.confidence_spans = list(confidence_spans or [])
        self._question_badges = []
        self._hover_question_idx = -1
        self.update()

    def set_segments(self, segments: list[VideoSegment], duration_sec: float) -> None:
        self.segments = list(segments)
        self.duration_sec = max(0.0, float(duration_sec))
        self.view_start_sec = self._clamp_view_start(self.view_start_sec)
        self.update()

    def set_waveform(self, waveform: AudioWaveformData | None) -> None:
        self.waveform = waveform
        self.update()

    def set_waveform_visible(self, visible: bool) -> None:
        self.show_waveform = bool(visible)
        self.update()

    def set_current_frame(self, idx: int, pts: float | None = None) -> None:
        self.current_frame = max(0, min(max(0, self.total_frames - 1), int(idx)))
        if pts is not None:
            self.current_pts = max(0.0, float(pts))
        elif self.total_frames > 1:
            self.current_pts = self._frame_to_time(self.current_frame)
        self.update()

    # ------------------------------------------------------------------
    # Unified Coordinate Mapping (Full Duration <-> Zoomed Canvas X)
    # ------------------------------------------------------------------

    def _effective_duration(self) -> float:
        if self.duration_sec > 1e-4:
            return float(self.duration_sec)
        if self.total_frames > 1:
            return max(1e-3, (self.total_frames - 1) / 30.0)
        return 0.0

    def view_span_sec(self) -> float:
        dur = self._effective_duration()
        if dur <= 0.0:
            return 0.0
        return dur / max(self.MIN_ZOOM, float(self.zoom_factor))

    def view_end_sec(self) -> float:
        dur = self._effective_duration()
        return min(dur, self.view_start_sec + self.view_span_sec())

    def _clamp_view_start(self, start_sec: float) -> float:
        dur = self._effective_duration()
        span = self.view_span_sec()
        return max(0.0, min(max(0.0, dur - span), float(start_sec)))

    def time_to_x(self, t_sec: float) -> float:
        pad = self.TRACK_PAD
        usable = max(1.0, float(self.width()) - 2.0 * pad)
        span = max(1e-6, self.view_span_sec())
        return pad + ((float(t_sec) - self.view_start_sec) / span) * usable

    def x_to_time(self, x_px: float) -> float:
        dur = self._effective_duration()
        if dur <= 0.0:
            return 0.0
        pad = self.TRACK_PAD
        usable = max(1.0, float(self.width()) - 2.0 * pad)
        frac = (float(x_px) - pad) / usable
        t = self.view_start_sec + frac * self.view_span_sec()
        return max(0.0, min(dur, t))

    def _frame_to_time(self, idx: int) -> float:
        dur = self._effective_duration()
        if self.total_frames <= 1 or dur <= 0.0:
            return 0.0
        return (max(0, min(self.total_frames - 1, int(idx))) / float(self.total_frames - 1)) * dur

    def _time_to_frame(self, t_sec: float) -> int:
        dur = self._effective_duration()
        if self.total_frames <= 1 or dur <= 1e-6:
            return 0
        frac = max(0.0, min(1.0, float(t_sec) / dur))
        return int(round(frac * (self.total_frames - 1)))

    def _x_to_frame(self, x: float) -> int:
        return self._time_to_frame(self.x_to_time(x))

    # ------------------------------------------------------------------
    # Zoom, Pan & Auto-Scroll
    # ------------------------------------------------------------------

    def _emit_view_changed(self) -> None:
        self.view_changed.emit(float(self.zoom_factor), float(self.view_start_sec), float(self.view_end_sec()))

    def set_zoom(self, new_zoom: float, anchor_sec: float | None = None) -> None:
        dur = self._effective_duration()
        z = max(self.MIN_ZOOM, min(self.MAX_ZOOM, float(new_zoom)))
        if dur <= 1e-6:
            self.zoom_factor = 1.0
            self.view_start_sec = 0.0
            self._emit_view_changed()
            self.update()
            return

        old_span = max(1e-6, self.view_span_sec())
        if anchor_sec is None:
            if self.view_start_sec <= self.current_pts <= self.view_start_sec + old_span:
                anchor = float(self.current_pts)
            else:
                anchor = self.view_start_sec + 0.5 * old_span
        else:
            anchor = max(0.0, min(dur, float(anchor_sec)))

        rel = max(0.0, min(1.0, (anchor - self.view_start_sec) / old_span))
        self.zoom_factor = z
        new_span = dur / z
        self.view_start_sec = self._clamp_view_start(anchor - rel * new_span)
        self._emit_view_changed()
        self.update()

    def zoom_by(self, factor: float, anchor_sec: float | None = None) -> None:
        self.set_zoom(self.zoom_factor * float(factor), anchor_sec=anchor_sec)

    def reset_zoom(self) -> None:
        self.zoom_factor = 1.0
        self.view_start_sec = 0.0
        self._emit_view_changed()
        self.update()

    def set_view_start(self, start_sec: float) -> None:
        clamped = self._clamp_view_start(start_sec)
        if abs(clamped - self.view_start_sec) > 1e-6:
            self.view_start_sec = clamped
            self._emit_view_changed()
            self.update()

    def pan_by_sec(self, delta_sec: float) -> None:
        self.set_view_start(self.view_start_sec + float(delta_sec))

    def ensure_time_visible(self, t_sec: float, playing: bool = False) -> None:
        if self.zoom_factor <= 1.0 + 1e-4 or self._drag_mode in ("pan", "edge"):
            return
        span = self.view_span_sec()
        if span <= 1e-6:
            return
        t = float(t_sec)
        right_margin = 0.05 * span if playing else 0.02 * span
        if t < self.view_start_sec or t > self.view_start_sec + span - right_margin:
            lead = 0.15 if playing else 0.50
            self.set_view_start(t - lead * span)

    # ------------------------------------------------------------------
    # Segment Edge Hit-Testing & Pointer Interaction
    # ------------------------------------------------------------------

    def hit_test_segment_edge(self, x_px: float) -> tuple[str, str] | None:
        """Return (seg_id, 'start'|'end') for nearest enabled segment boundary within ±6px."""
        dur = self._effective_duration()
        if not self.segments or dur <= 1e-4:
            return None
        span = self.view_span_sec()
        lo_t = self.view_start_sec - 0.02 * span
        hi_t = self.view_end_sec() + 0.02 * span

        best: tuple[str, str] | None = None
        best_dist = self.EDGE_HIT_TOL_PX + 1e-6
        best_pref = 2

        for seg in self.segments:
            if not seg.enabled:
                continue
            for edge, t_val in (("start", seg.start_sec), ("end", seg.end_sec)):
                if t_val < lo_t or t_val > hi_t:
                    continue
                ex = self.time_to_x(t_val)
                dist = abs(float(x_px) - ex)
                if dist <= self.EDGE_HIT_TOL_PX:
                    # Touching enabled edges: left side grabs prev end, right side grabs next start
                    pref = 0 if ((x_px <= ex and edge == "end") or (x_px > ex and edge == "start")) else 1
                    if dist < best_dist - 1e-3 or (abs(dist - best_dist) <= 1e-3 and pref < best_pref):
                        best_dist = dist
                        best_pref = pref
                        best = (seg.seg_id, edge)
        return best

    def _find_edge_sec(self, seg_id: str, edge: str) -> float:
        for seg in self.segments:
            if seg.seg_id == seg_id:
                return float(seg.start_sec if edge == "start" else seg.end_sec)
        return 0.0

    def _compute_question_badges(self) -> list[tuple[QRectF, WarningMarker]]:
        """Compute clickable '?' badge pill rects for all high-severity uncertain spans in view."""
        badges: list[tuple[QRectF, WarningMarker]] = []
        dur = self._effective_duration()
        if self.total_frames <= 1 or dur <= 1e-6 or not self.warnings:
            return badges
        pad = float(self.TRACK_PAD)
        w = max(4.0, float(self.width()) - 2.0 * pad)
        cy = float(self.height() // 2 + 2)
        track_h = 28.0
        y0 = cy - track_h * 0.5
        badge_w = 16.0
        badge_h = 16.0
        by = y0 + (track_h - badge_h) * 0.5
        for warn in self.warnings:
            if _resolve_warning_severity(warn) != "high":
                continue
            mid_f = (int(warn.start_frame) + int(warn.end_frame)) // 2
            mx = self.time_to_x(self._frame_to_time(mid_f))
            if mx < pad - badge_w or mx > pad + w + badge_w:
                continue
            bx = max(pad, min(pad + w - badge_w, mx - badge_w * 0.5))
            badges.append((QRectF(bx, by, badge_w, badge_h), warn))
        return badges

    def hit_test_question_marker(self, x_px: float, y_px: float) -> WarningMarker | None:
        """Return WarningMarker if (x_px, y_px) hits a clickable '?' badge pill."""
        badges = self._question_badges or self._compute_question_badges()
        pt = QPointF(float(x_px), float(y_px))
        for rect, warn in badges:
            if rect.adjusted(-3.0, -3.0, 3.0, 3.0).contains(pt):
                return warn
        return None

    def _sync_hover_cursor(self, x_px: float, y_px: float | None = None) -> None:
        badges = self._question_badges or self._compute_question_badges()
        q_idx = -1
        if y_px is not None and badges:
            pt = QPointF(float(x_px), float(y_px))
            for i, (rect, _warn) in enumerate(badges):
                if rect.adjusted(-3.0, -3.0, 3.0, 3.0).contains(pt):
                    q_idx = i
                    break
        if q_idx != self._hover_question_idx:
            self._hover_question_idx = q_idx
            self.update()
        if q_idx >= 0:
            if self._hover_edge is not None:
                self._hover_edge = None
                self.update()
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            return
        hit = self.hit_test_segment_edge(x_px) if self.total_frames > 0 else None
        if hit != self._hover_edge:
            self._hover_edge = hit
            self.update()
        self.setCursor(
            Qt.CursorShape.SizeHorCursor if hit is not None else Qt.CursorShape.PointingHandCursor
        )

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.total_frames <= 1:
            event.ignore()
            return
        mods = event.modifiers()
        dy = event.angleDelta().y()
        dx = event.angleDelta().x()
        if mods & Qt.KeyboardModifier.ControlModifier:
            if dy != 0:
                factor = 1.25 if dy > 0 else (1.0 / 1.25)
                anchor = self.x_to_time(event.position().x())
                self.zoom_by(factor, anchor_sec=anchor)
                event.accept()
                return
        if (mods & Qt.KeyboardModifier.ShiftModifier) or dx != 0:
            if self.zoom_factor > 1.0 + 1e-4:
                raw = dx if dx != 0 else dy
                if raw != 0:
                    step = (-0.12 if raw > 0 else 0.12) * self.view_span_sec()
                    self.pan_by_sec(step)
                    event.accept()
                    return
        event.ignore()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton and self.zoom_factor > 1.0 + 1e-4:
            self._drag_mode = "pan"
            self._pan_start_x = float(event.position().x())
            self._pan_start_view_sec = self.view_start_sec
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton and self.total_frames > 0:
            x = float(event.position().x())
            y = float(event.position().y())
            q_warn = self.hit_test_question_marker(x, y)
            if q_warn is not None:
                mid_f = (int(q_warn.start_frame) + int(q_warn.end_frame)) // 2
                self.question_marker_clicked.emit(mid_f)
                self.frame_seeked.emit(mid_f)
                event.accept()
                return
            hit = self.hit_test_segment_edge(x)
            if hit is not None:
                seg_id, edge = hit
                init_sec = self._find_edge_sec(seg_id, edge)
                self._drag_mode = "edge"
                self._drag_edge = hit
                self._drag_edge_initial_sec = init_sec
                self._drag_edge_last_sec = init_sec
                self._drag_edge_changed = False
                self.setCursor(Qt.CursorShape.SizeHorCursor)
                self.update()
                event.accept()
                return

            self._drag_mode = "seek"
            self.frame_seeked.emit(self._x_to_frame(x))
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        x = float(event.position().x())
        if self._drag_mode == "pan":
            usable = max(1.0, float(self.width()) - 2.0 * self.TRACK_PAD)
            dx = x - self._pan_start_x
            delta_t = -(dx / usable) * self.view_span_sec()
            self.set_view_start(self._pan_start_view_sec + delta_t)
            event.accept()
            return

        if self._drag_mode == "edge" and self._drag_edge is not None:
            seg_id, edge = self._drag_edge
            new_t = self.x_to_time(x)
            self._drag_edge_last_sec = new_t
            if abs(new_t - self._drag_edge_initial_sec) > 1e-4 or self._drag_edge_changed:
                self._drag_edge_changed = True
                self.segment_edge_previewed.emit(seg_id, edge, new_t)
            event.accept()
            return

        if self._drag_mode == "seek" and self.total_frames > 0:
            self.frame_seeked.emit(self._x_to_frame(x))
            event.accept()
            return

        self._sync_hover_cursor(x, float(event.position().y()))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_mode == "edge" and self._drag_edge is not None:
            seg_id, edge = self._drag_edge
            changed = self._drag_edge_changed
            final_t = self._drag_edge_last_sec
            self._drag_mode = ""
            self._drag_edge = None
            self._drag_edge_changed = False
            self._sync_hover_cursor(float(event.position().x()), float(event.position().y()))
            self.update()
            if changed:
                self.segment_edge_committed.emit(seg_id, edge, final_t)
            event.accept()
            return

        if self._drag_mode in ("pan", "seek"):
            self._drag_mode = ""
            self._sync_hover_cursor(float(event.position().x()), float(event.position().y()))
            event.accept()
            return

        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        if not self._drag_mode and (self._hover_edge is not None or self._hover_question_idx >= 0):
            self._hover_edge = None
            self._hover_question_idx = -1
            self.update()
        super().leaveEvent(event)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        pad = int(self.TRACK_PAD)
        w = max(4, self.width() - pad * 2)
        cy = self.height() // 2 + 2
        track_h = 28
        y0 = cy - track_h // 2
        dur = self._effective_duration()
        track_rect = QRectF(float(pad), float(y0), float(w), float(track_h))

        # 1) Base groove
        p.setPen(QPen(QColor("#293040"), 1.0))
        p.setBrush(QColor("#151923"))
        p.drawRoundedRect(track_rect, 4, 4)

        if self.total_frames <= 1 or dur <= 1e-6:
            return

        cur_t = self.current_pts if self.current_pts > 0.0 else self._frame_to_time(self.current_frame)
        cur_x = self.time_to_x(cur_t)

        # Clip layers strictly inside track groove
        p.save()
        p.setClipRect(QRectF(float(pad), float(y0 - 3), float(w), float(track_h + 6)))

        # 2) Segment blocks (or legacy single-groove fill)
        enabled_x_spans: list[tuple[float, float]] = []
        if self.segments and self.duration_sec > 1e-4:
            # Subtle hatched backdrop marks deleted / unkept gaps clearly against kept blue spans
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#13161E"))
            p.drawRoundedRect(track_rect, 3, 3)
            p.setBrush(QBrush(QColor(100, 116, 139, 60), Qt.BrushStyle.BDiagPattern))
            p.drawRoundedRect(track_rect, 3, 3)

            active_idx = -1
            for i, seg in enumerate(self.segments):
                if seg.start_sec - 1e-4 <= cur_t <= seg.end_sec + 1e-4:
                    active_idx = i
                    break

            for i, seg in enumerate(self.segments):
                x0f = self.time_to_x(seg.start_sec)
                x1f = self.time_to_x(seg.end_sec)
                if seg.enabled:
                    enabled_x_spans.append((x0f, x1f))
                if x1f < pad - 2 or x0f > pad + w + 2:
                    continue
                rx0 = max(float(pad), x0f)
                rx1 = min(float(pad + w), x1f)
                seg_w = max(2.0, rx1 - rx0)
                seg_rect = QRectF(rx0, float(y0), seg_w, float(track_h))

                if seg.enabled:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor("#182C49"))
                    p.drawRoundedRect(seg_rect, 3, 3)
                    # Subtle played tint keeps waveform overlay readable
                    if cur_x > rx0:
                        prog_w = max(2.0, min(rx1, cur_x) - rx0)
                        p.setBrush(QColor(59, 130, 246, 85))
                        p.drawRoundedRect(QRectF(rx0, float(y0), prog_w, float(track_h)), 3, 3)
                    if i == active_idx and len(self.segments) > 1:
                        p.setPen(QPen(QColor("#60A5FA"), 1.0))
                        p.setBrush(Qt.BrushStyle.NoBrush)
                        p.drawRoundedRect(seg_rect.adjusted(0.5, 0.5, -0.5, -0.5), 3, 3)
                else:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor("#13161E"))
                    p.drawRoundedRect(seg_rect, 3, 3)
                    p.setBrush(QBrush(QColor(100, 116, 139, 80), Qt.BrushStyle.BDiagPattern))
                    p.drawRoundedRect(seg_rect, 3, 3)
                    if i == active_idx:
                        p.setPen(QPen(QColor("#94A3B8"), 1.0))
                        p.setBrush(Qt.BrushStyle.NoBrush)
                        p.drawRoundedRect(seg_rect.adjusted(0.5, 0.5, -0.5, -0.5), 3, 3)
        else:
            enabled_x_spans.append((float(pad), float(pad + w)))
            if cur_x > pad:
                fill_w = max(2.0, min(float(pad + w), cur_x) - float(pad))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(59, 130, 246, 85))
                p.drawRoundedRect(QRectF(float(pad), float(y0), fill_w, float(track_h)), 4, 4)

        # 2.5) High-confidence locked color strip (emerald top ribbon for locked spans)
        if self.confidence_spans:
            p.setPen(Qt.PenStyle.NoPen)
            for s_f, e_f, kind in self.confidence_spans:
                if kind != "high":
                    continue
                cx0 = self.time_to_x(self._frame_to_time(s_f))
                cx1 = self.time_to_x(self._frame_to_time(e_f))
                if cx1 < pad - 2 or cx0 > pad + w + 2:
                    continue
                rx0 = max(float(pad), cx0)
                rx1 = min(float(pad + w), cx1)
                if rx1 > rx0:
                    p.setBrush(QColor(16, 185, 129, 210))
                    p.drawRect(QRectF(rx0, float(y0), max(2.0, rx1 - rx0), 3.0))

        # 3) Audio Waveform Overlay (translucent peak + RMS core)
        wf = self.waveform
        if self.show_waveform and wf is not None and wf.num_bins > 0 and wf.duration_sec > 1e-4:
            p.setPen(QPen(QColor(148, 163, 184, 38), 1.0))
            p.drawLine(QPointF(float(pad), float(cy)), QPointF(float(pad + w), float(cy)))

            gain = min(2.2, 1.0 / max(0.25, wf.global_peak))
            half_h = float(track_h) * 0.5 - 3.0
            n_bins = wf.num_bins
            wf_dur = wf.duration_sec
            view_span = max(1e-6, self.view_span_sec())
            usable_f = float(max(1, w))
            view_s = self.view_start_sec
            p_max_arr = wf.peaks_max
            p_min_arr = wf.peaks_min
            rms_arr = wf.rms

            pen_en_peak = QPen(QColor(96, 165, 250, 145), 1.0)
            pen_en_rms = QPen(QColor(186, 230, 253, 210), 1.0)
            pen_dis_peak = QPen(QColor(100, 116, 139, 58), 1.0)
            pen_dis_rms = QPen(QColor(100, 116, 139, 80), 1.0)

            span_idx = 0
            n_spans = len(enabled_x_spans)

            for px in range(pad, pad + w):
                rel0 = (px - pad) / usable_f
                rel1 = (px + 1 - pad) / usable_f
                t0 = view_s + rel0 * view_span
                t1 = view_s + rel1 * view_span
                if t1 < 0.0 or t0 > wf_dur:
                    continue
                i0 = max(0, min(n_bins - 1, int((t0 / wf_dur) * n_bins)))
                i1 = max(i0 + 1, min(n_bins, int((t1 / wf_dur) * n_bins) + 1))

                pk_hi = float(p_max_arr[i0:i1].max())
                pk_lo = float(abs(p_min_arr[i0:i1].min()))
                if pk_hi <= 1e-4 and pk_lo <= 1e-4:
                    continue
                rv = float(rms_arr[i0:i1].max())

                mid_x = float(px) + 0.5
                while span_idx < n_spans and enabled_x_spans[span_idx][1] < mid_x:
                    span_idx += 1
                is_enabled_col = (
                    span_idx < n_spans
                    and enabled_x_spans[span_idx][0] <= mid_x <= enabled_x_spans[span_idx][1]
                )

                top_y = float(cy) - min(1.0, pk_hi * gain) * half_h
                bot_y = float(cy) + min(1.0, pk_lo * gain) * half_h
                p.setPen(pen_en_peak if is_enabled_col else pen_dis_peak)
                p.drawLine(QPointF(mid_x, top_y), QPointF(mid_x, bot_y))

                if rv > 1e-4:
                    rh = min(1.0, rv * gain) * half_h
                    p.setPen(pen_en_rms if is_enabled_col else pen_dis_rms)
                    p.drawLine(QPointF(mid_x, float(cy) - rh), QPointF(mid_x, float(cy) + rh))

        # 4) Two-tier occlusion warning spans: low=subtle amber (auto-bridged), high=crisp red (inspect)
        p.setPen(Qt.PenStyle.NoPen)
        low_warns: list[WarningMarker] = []
        high_warns: list[WarningMarker] = []
        for warn in self.warnings:
            if _resolve_warning_severity(warn) == "high":
                high_warns.append(warn)
            else:
                low_warns.append(warn)

        for warn in low_warns:
            wx0 = self.time_to_x(self._frame_to_time(warn.start_frame))
            wx1 = self.time_to_x(self._frame_to_time(warn.end_frame))
            if wx1 < pad - 2 or wx0 > pad + w + 2:
                continue
            span_w = max(3.0, wx1 - wx0)
            p.setBrush(QColor(245, 158, 11, 34))
            p.drawRect(QRectF(wx0, float(y0), span_w, float(track_h)))
            p.setBrush(QColor(245, 158, 11, 155))
            p.drawRect(QRectF(wx0, float(y0 + track_h - 1), span_w, 2.0))

        for warn in high_warns:
            wx0 = self.time_to_x(self._frame_to_time(warn.start_frame))
            wx1 = self.time_to_x(self._frame_to_time(warn.end_frame))
            if wx1 < pad - 2 or wx0 > pad + w + 2:
                continue
            span_w = max(4.0, wx1 - wx0)
            p.setBrush(QColor(239, 68, 68, 72))
            p.drawRect(QRectF(wx0, float(y0), span_w, float(track_h)))
            p.setBrush(QColor(239, 68, 68, 230))
            p.drawRect(QRectF(wx0, float(y0 - 2), span_w, 3.0))
            p.drawRect(QRectF(wx0, float(y0 + track_h - 1), span_w, 3.0))

        # 4.5) Clickable '?' low-confidence badge pills centered on high-severity spans
        self._question_badges = self._compute_question_badges()
        if self._question_badges:
            q_font = QFont("Segoe UI", 9, QFont.Weight.Bold)
            p.setFont(q_font)
            for b_idx, (rect, _warn) in enumerate(self._question_badges):
                hovered = b_idx == self._hover_question_idx
                bg = QColor("#F59E0B") if hovered else QColor("#DC2626")
                border = QColor("#FEF3C7") if hovered else QColor("#FCA5A5")
                p.setPen(QPen(border, 1.2))
                p.setBrush(bg)
                p.drawRoundedRect(rect, 8.0, 8.0)
                p.setPen(QColor("#FFFFFF"))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "?")

        # 5) Green manual re-lock markers
        p.setPen(QPen(QColor("#22C55E"), 2.0))
        for m_idx in self.manual_frames:
            mx = self.time_to_x(self._frame_to_time(m_idx))
            if pad - 2 <= mx <= pad + w + 2:
                p.drawLine(QPointF(mx, float(y0 - 3)), QPointF(mx, float(y0 + track_h + 3)))

        # 6) Cut dividers & interactive edge trim handles
        if self.segments and self.duration_sec > 1e-4:
            divider_times: list[float] = []
            if len(self.segments) > 1:
                for seg in self.segments[:-1]:
                    divider_times.append(float(seg.end_sec))
            for seg in self.segments:
                if not seg.enabled:
                    continue
                if seg.start_sec > 0.05:
                    divider_times.append(float(seg.start_sec))
                if seg.end_sec < self.duration_sec - 0.05:
                    divider_times.append(float(seg.end_sec))
            if divider_times:
                divider_times.sort()
                dedup_times: list[float] = [divider_times[0]]
                for dt in divider_times[1:]:
                    if dt - dedup_times[-1] > 1e-3:
                        dedup_times.append(dt)
                p.setPen(QPen(QColor("#E4E4E7"), 1.4))
                for dt in dedup_times:
                    dx = self.time_to_x(dt)
                    if pad - 2 <= dx <= pad + w + 2:
                        p.drawLine(QPointF(dx, float(y0 - 2)), QPointF(dx, float(y0 + track_h + 2)))

            active_edge = self._drag_edge or self._hover_edge
            if active_edge is not None:
                a_sid, a_edge = active_edge
                edge_t = self._find_edge_sec(a_sid, a_edge)
                ex = self.time_to_x(edge_t)
                if pad - 4 <= ex <= pad + w + 4:
                    is_dragging = self._drag_edge is not None
                    col = QColor("#FFFFFF") if is_dragging else QColor("#93C5FD")
                    p.setPen(QPen(col, 3.0))
                    p.drawLine(QPointF(ex, float(y0 - 3)), QPointF(ex, float(y0 + track_h + 3)))
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(col)
                    p.drawRoundedRect(QRectF(ex - 2.5, float(cy - 6), 5.0, 12.0), 2, 2)

        p.restore()

        # 7) Precision NLE playhead (unclipped vertically for crisp top triangle pointer)
        if pad - 4 <= cur_x <= pad + w + 4:
            fx = float(cur_x)
            line_top = float(y0 - 2)
            line_bot = float(y0 + track_h + 4)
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
    """Bottom transport bar with waveform scrubber, zoom/pan, trim controls, issue jump, and Quick Re-Lock."""

    _SCROLL_SCALE = 10000

    play_toggled = Signal()
    step_requested = Signal(int)  # -1 or +1
    frame_seeked = Signal(int)
    question_marker_clicked = Signal(int)
    relock_requested = Signal(int)
    set_in_requested = Signal()
    set_out_requested = Signal()
    split_requested = Signal()
    toggle_segment_requested = Signal()
    segment_edge_previewed = Signal(str, str, float)
    segment_edge_committed = Signal(str, str, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("TimelineBar")
        self._warnings: list[WarningMarker] = []
        self._total_frames = 0
        self._fps = 30.0
        self._current_frame = 0
        self._last_pts: float | None = None
        self._is_playing = False
        self._is_play_loading = False
        self._has_track_data = False
        self._has_track_result = False
        self._segment_plan: SegmentPlan | None = None
        self._build_ui()
        self.retranslate_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 6, 10, 8)
        root.setSpacing(5)

        self.scrubber = TimelineScrubber()
        self.scrubber.frame_seeked.connect(self.frame_seeked)
        self.scrubber.question_marker_clicked.connect(self.question_marker_clicked)
        self.scrubber.segment_edge_previewed.connect(self.segment_edge_previewed)
        self.scrubber.segment_edge_committed.connect(self.segment_edge_committed)
        self.scrubber.view_changed.connect(self._on_scrubber_view_changed)
        root.addWidget(self.scrubber)

        self.hscroll = QScrollBar(Qt.Orientation.Horizontal)
        self.hscroll.setFixedHeight(10)
        self.hscroll.setRange(0, 0)
        self.hscroll.valueChanged.connect(self._on_hscroll_changed)
        self.hscroll.hide()
        root.addWidget(self.hscroll)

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

        # Compact timeline zoom controls: [-] [100%] [+]
        sep_z = QFrame()
        sep_z.setFrameShape(QFrame.Shape.VLine)
        sep_z.setStyleSheet("color: #293040;")
        ctrl.addWidget(sep_z)

        self.btn_zoom_out = QPushButton("-")
        self.btn_zoom_out.setFixedSize(24, 24)
        self.btn_zoom_out.setStyleSheet("padding: 0;")
        self.btn_zoom_out.clicked.connect(self.zoom_out)
        ctrl.addWidget(self.btn_zoom_out)

        self.btn_zoom_reset = QPushButton("100%")
        self.btn_zoom_reset.setMinimumWidth(48)
        self.btn_zoom_reset.setFixedHeight(24)
        self.btn_zoom_reset.setStyleSheet("padding: 0 6px; font-size: 11px; font-weight: 600;")
        self.btn_zoom_reset.clicked.connect(self.reset_zoom)
        ctrl.addWidget(self.btn_zoom_reset)

        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_in.setFixedSize(24, 24)
        self.btn_zoom_in.setStyleSheet("padding: 0;")
        self.btn_zoom_in.clicked.connect(self.zoom_in)
        ctrl.addWidget(self.btn_zoom_in)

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

        self.lbl_warn_hint = QLabel("")
        self.lbl_warn_hint.setStyleSheet("color: #8B95A8; font-size: 11px; padding-left: 2px;")
        self.lbl_warn_hint.hide()
        root.addWidget(self.lbl_warn_hint)

        self.set_enabled_controls(False)

    # ------------------------------------------------------------------
    # Zoom, Waveform & Scrollbar Sync
    # ------------------------------------------------------------------

    def set_waveform(self, waveform: AudioWaveformData | None) -> None:
        self.scrubber.set_waveform(waveform)

    def set_waveform_visible(self, visible: bool) -> None:
        self.scrubber.set_waveform_visible(visible)

    def is_waveform_visible(self) -> bool:
        return bool(self.scrubber.show_waveform)

    def zoom_in(self) -> None:
        self.scrubber.zoom_by(1.5)

    def zoom_out(self) -> None:
        self.scrubber.zoom_by(1.0 / 1.5)

    def reset_zoom(self) -> None:
        self.scrubber.reset_zoom()

    def ensure_time_visible(self, t_sec: float, playing: bool = False) -> None:
        self.scrubber.ensure_time_visible(t_sec, playing=playing)

    def _on_scrubber_view_changed(self, zoom: float, view_start: float, _view_end: float) -> None:
        pct = int(round(zoom * 100.0))
        self.btn_zoom_reset.setText(tr("timeline.zoom_reset", pct=pct))
        dur = self.scrubber._effective_duration()
        if zoom <= 1.0 + 1e-4 or dur <= 1e-6:
            self.hscroll.blockSignals(True)
            self.hscroll.setRange(0, 0)
            self.hscroll.setValue(0)
            self.hscroll.blockSignals(False)
            self.hscroll.hide()
            return
        page = max(1, int(round(self._SCROLL_SCALE / zoom)))
        max_val = max(0, self._SCROLL_SCALE - page)
        val = int(round((view_start / dur) * self._SCROLL_SCALE))
        val = max(0, min(max_val, val))
        self.hscroll.blockSignals(True)
        self.hscroll.setPageStep(page)
        self.hscroll.setSingleStep(max(1, page // 10))
        self.hscroll.setRange(0, max_val)
        self.hscroll.setValue(val)
        self.hscroll.blockSignals(False)
        self.hscroll.show()

    def _on_hscroll_changed(self, value: int) -> None:
        dur = self.scrubber._effective_duration()
        if dur <= 1e-6 or self.scrubber.zoom_factor <= 1.0 + 1e-4:
            return
        new_start = (float(value) / float(self._SCROLL_SCALE)) * dur
        self.scrubber.set_view_start(new_start)

    # ------------------------------------------------------------------
    # State Sync
    # ------------------------------------------------------------------

    def _red_warnings(self) -> list[WarningMarker]:
        return [w for w in self._warnings if _resolve_warning_severity(w) == "high"]

    def _yellow_warnings(self) -> list[WarningMarker]:
        return [w for w in self._warnings if _resolve_warning_severity(w) != "high"]

    def set_enabled_controls(self, enabled: bool) -> None:
        for w in (
            self.btn_prev_frame,
            self.btn_play,
            self.btn_next_frame,
            self.btn_set_in,
            self.btn_set_out,
            self.btn_split,
            self.btn_toggle_seg,
            self.btn_zoom_out,
            self.btn_zoom_reset,
            self.btn_zoom_in,
            self.btn_prev_issue,
            self.btn_next_issue,
            self.btn_relock,
        ):
            w.setEnabled(enabled)
        if enabled:
            n_red = len(self._red_warnings())
            self.btn_prev_issue.setEnabled(n_red > 0)
            self.btn_next_issue.setEnabled(n_red > 0)
            self.btn_relock.setEnabled(self._has_track_result)
            self._refresh_toggle_seg_button()

    def set_play_loading(self, loading: bool) -> None:
        self._is_play_loading = bool(loading)
        if self._is_play_loading:
            self.btn_play.setText(tr("timeline.play_loading"))
        else:
            self.btn_play.setText(tr("timeline.pause") if self._is_playing else tr("timeline.play"))

    def set_playing(self, playing: bool) -> None:
        self._is_playing = playing
        self._is_play_loading = False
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
        idx = self._segment_plan.find_segment_index_at(self._current_pts_sec(), strict=True)
        if idx < 0:
            self.btn_toggle_seg.setText(tr("timeline.disable_seg"))
            self.btn_toggle_seg.setEnabled(False)
            return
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
            conf_spans: list[tuple[int, int, str]] = []
            high_warn_ranges = [
                (int(w.start_frame), int(w.end_frame))
                for w in self._warnings
                if _resolve_warning_severity(w) == "high"
            ]
            high_states = ("locked_face", "locked_body", "locked_manual", "interpolated")
            span_start: int | None = None
            span_end: int = 0
            hw_ptr = 0
            n_hw = len(high_warn_ranges)
            high_warn_ranges.sort()
            for tf in track_result.frames:
                fidx = int(tf.frame_index)
                while hw_ptr < n_hw and high_warn_ranges[hw_ptr][1] < fidx:
                    hw_ptr += 1
                in_high_warn = (
                    hw_ptr < n_hw
                    and high_warn_ranges[hw_ptr][0] <= fidx <= high_warn_ranges[hw_ptr][1]
                )
                is_hi = (
                    (not in_high_warn)
                    and tf.state in high_states
                    and (tf.state == "locked_manual" or tf.confidence >= 0.50)
                )
                if is_hi:
                    if span_start is None:
                        span_start = fidx
                    span_end = fidx
                elif span_start is not None:
                    conf_spans.append((span_start, span_end, "high"))
                    span_start = None
            if span_start is not None:
                conf_spans.append((span_start, span_end, "high"))
        else:
            self._warnings = []
            manual = []
            conf_spans = []
        if self._segment_plan is None and self._total_frames > 1:
            self.scrubber.duration_sec = (self._total_frames - 1) / max(1e-3, self._fps)
        self.scrubber.set_track_data(self._total_frames, self._warnings, manual, confidence_spans=conf_spans)
        self._refresh_issues_label()
        self.lbl_warn_hint.setVisible(self._has_track_result)
        self.set_enabled_controls(self._total_frames > 0)
        self.set_current_frame(self._current_frame)

    def _refresh_issues_label(self) -> None:
        if not self._has_track_data:
            self.lbl_issues.setText(tr("timeline.issues_zero"))
            self.lbl_issues.setStyleSheet("")
            return
        n_red = len(self._red_warnings())
        n_yellow = len(self._yellow_warnings())
        if n_yellow > 0:
            self.lbl_issues.setText(tr("timeline.issues_split", red=n_red, yellow=n_yellow))
        else:
            self.lbl_issues.setText(tr("timeline.red_markers", n=n_red))
        if n_red > 0:
            self.lbl_issues.setStyleSheet("color: #EF4444; font-weight: 700;")
        else:
            self.lbl_issues.setStyleSheet("color: #22C55E; font-weight: 600;")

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
        if self._is_play_loading:
            self.btn_play.setText(tr("timeline.play_loading"))
        else:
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

        self.btn_zoom_out.setText(tr("timeline.zoom_out"))
        self.btn_zoom_out.setToolTip(tip("timeline.zoom_out"))
        self.btn_zoom_reset.setText(
            tr("timeline.zoom_reset", pct=int(round(self.scrubber.zoom_factor * 100.0)))
        )
        self.btn_zoom_reset.setToolTip(tip("timeline.zoom_reset"))
        self.btn_zoom_in.setText(tr("timeline.zoom_in"))
        self.btn_zoom_in.setToolTip(tip("timeline.zoom_in"))

        self.btn_prev_issue.setText(tr("timeline.prev_issue"))
        self.btn_next_issue.setText(tr("timeline.next_issue"))
        self.btn_relock.setText(tr("timeline.relock"))
        self.lbl_warn_hint.setText(tr("timeline.warn_guidance"))

        self.scrubber.setToolTip(tip("timeline.scrubber"))
        self.lbl_issues.setToolTip(tip("timeline.issues"))
        jump_tip = tip("timeline.jump_issue")
        self.btn_prev_issue.setToolTip(jump_tip)
        self.btn_next_issue.setToolTip(jump_tip)
        self.btn_relock.setToolTip(tip("timeline.relock"))

        self._refresh_issues_label()
        self.set_current_frame(self._current_frame, pts=self._last_pts)

    def _jump_prev_issue(self) -> None:
        reds = self._red_warnings()
        if not reds:
            return
        mids = [(w.start_frame + w.end_frame) // 2 for w in reds]
        prev_mids = [m for m in mids if m < self._current_frame - 2]
        target = prev_mids[-1] if prev_mids else mids[-1]
        self.frame_seeked.emit(target)

    def _jump_next_issue(self) -> None:
        reds = self._red_warnings()
        if not reds:
            return
        mids = [(w.start_frame + w.end_frame) // 2 for w in reds]
        next_mids = [m for m in mids if m > self._current_frame + 2]
        target = next_mids[0] if next_mids else mids[0]
        self.frame_seeked.emit(target)
