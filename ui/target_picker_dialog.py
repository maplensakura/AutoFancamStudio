"""Step-guided Multi-Frame Target Picker Dialog with background QThread tracking."""

from __future__ import annotations

from collections import deque
import logging
import math
from typing import Sequence

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.paths import flush_app_logs
from core.sampler import SampledKeyframe, YOLOPersonDetector
from core.segments import clamp_timestamp_to_owning_range, owning_range_for_timestamp
from core.tracker import IdentityBank, TrackResult, TrackerConfig
from core.video_io import VideoMetadata
from ui.i18n import tip, tr
from ui.workers import (
    KeyframeExtractWorker,
    SingleKeyframeResampleWorker,
    TrackingWorker,
)

logger = logging.getLogger("autofancam.ui.target_picker")

_TILE_REFRESH_OFFSETS: tuple[float, ...] = (1.5, -1.5, 3.0, -3.0, 0.0)


def _bgr_to_qpixmap(bgr: np.ndarray, target_w: int = 340) -> tuple[QPixmap, float]:
    h, w = bgr.shape[:2]
    scale = target_w / float(max(1, w))
    tw = max(2, int(round(w * scale)))
    th = max(2, int(round(h * scale)))
    resized = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    qimg = QImage(rgb.data, tw, th, tw * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg), scale


class _KeyframeTile(QWidget):
    """Clickable keyframe thumbnail with numbered person boxes, active selection, and refresh button."""

    detection_toggled = Signal(int, int)  # sample_index, det_id
    refresh_requested = Signal(int)  # sample_index

    def __init__(self, keyframe: SampledKeyframe, tile_width: int = 320, parent=None) -> None:
        super().__init__(parent)
        self.keyframe = keyframe
        self.orig_timestamp: float = float(keyframe.timestamp)
        self.refresh_step: int = 0
        self._delta_sec: float = 0.0
        self._busy: bool = False
        self._tile_width: int = int(tile_width)
        self.selected_det_id: int | None = None
        self._base_pixmap, self._scale = _bgr_to_qpixmap(keyframe.frame_bgr, target_w=tile_width)
        self.setFixedSize(self._base_pixmap.size())
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self.btn_refresh = QPushButton("↻", self)
        self.btn_refresh.setFixedSize(26, 24)
        self.btn_refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_refresh.setStyleSheet(
            "QPushButton {"
            "  background-color: rgba(24, 24, 27, 215);"
            "  color: #F4F4F5;"
            "  border: 1px solid rgba(255, 255, 255, 65);"
            "  border-radius: 4px;"
            "  font-size: 13px;"
            "  font-weight: 700;"
            "  padding: 0px;"
            "}"
            "QPushButton:hover {"
            "  background-color: rgba(59, 130, 246, 225);"
            "  border-color: #93C5FD;"
            "}"
            "QPushButton:disabled {"
            "  background-color: rgba(24, 24, 27, 150);"
            "  color: #71717A;"
            "}"
        )
        self.btn_refresh.setToolTip(tip("picker.tile_refresh"))
        self.btn_refresh.move(max(4, self.width() - self.btn_refresh.width() - 6), 6)
        self.btn_refresh.clicked.connect(self._on_refresh_clicked)

    def _on_refresh_clicked(self) -> None:
        if not self._busy:
            self.refresh_requested.emit(self.keyframe.sample_index)

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self.btn_refresh.setEnabled(not self._busy)
        self.btn_refresh.setText("…" if self._busy else "↻")
        self.update()

    def set_refresh_tooltip(self, tooltip_html: str) -> None:
        self.btn_refresh.setToolTip(tooltip_html)

    def update_keyframe(
        self, keyframe: SampledKeyframe, step: int, delta_sec: float
    ) -> None:
        self.keyframe = keyframe
        self.refresh_step = int(step)
        self._delta_sec = float(delta_sec)
        self.selected_det_id = None
        self._base_pixmap, self._scale = _bgr_to_qpixmap(
            keyframe.frame_bgr, target_w=self._tile_width
        )
        self.setFixedSize(self._base_pixmap.size())
        self.btn_refresh.move(max(4, self.width() - self.btn_refresh.width() - 6), 6)
        self.update()

    def set_selected_det(self, det_id: int | None) -> None:
        self.selected_det_id = det_id
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._busy or event.button() != Qt.MouseButton.LeftButton:
            return
        px = event.position().x() / max(1e-6, self._scale)
        py = event.position().y() / max(1e-6, self._scale)

        # Pick smallest bounding box containing click point (handles overlapping dancers cleanly)
        hits = [
            d
            for d in self.keyframe.detections
            if d.bbox[0] <= px <= d.bbox[2] and d.bbox[1] <= py <= d.bbox[3]
        ]
        if not hits:
            return
        chosen = min(hits, key=lambda d: d.area)
        self.detection_toggled.emit(self.keyframe.sample_index, chosen.det_id)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.drawPixmap(0, 0, self._base_pixmap)

        font = QFont("Segoe UI", 9, QFont.Weight.Bold)
        painter.setFont(font)

        for det in self.keyframe.detections:
            if len(det.bbox) < 4 or not all(math.isfinite(float(v)) for v in det.bbox[:4]):
                continue
            x1 = det.bbox[0] * self._scale
            y1 = det.bbox[1] * self._scale
            x2 = det.bbox[2] * self._scale
            y2 = det.bbox[3] * self._scale
            is_sel = det.det_id == self.selected_det_id

            if is_sel:
                pen = QPen(QColor("#22C55E"), 3.0)
                fill = QColor(34, 197, 94, 45)
                badge_bg = QColor("#22C55E")
                badge_fg = QColor("#09090B")
                label = f"[{det.det_id}] {tr('picker.selected_badge')}"
            else:
                pen = QPen(QColor("#F59E0B"), 1.8)
                fill = QColor(0, 0, 0, 0)
                badge_bg = QColor(24, 24, 27, 210)
                badge_fg = QColor("#F4F4F5")
                label = f"[{det.det_id}] {det.confidence:.2f}"

            painter.setPen(pen)
            painter.setBrush(fill)
            painter.drawRect(int(x1), int(y1), int(max(4.0, x2 - x1)), int(max(4.0, y2 - y1)))

            metrics = painter.fontMetrics()
            tw = metrics.horizontalAdvance(label) + 10
            th = metrics.height() + 4
            ly = max(0.0, y1 - th)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(badge_bg)
            painter.drawRoundedRect(int(x1), int(ly), int(tw), int(th), 3, 3)
            painter.setPen(badge_fg)
            painter.drawText(int(x1 + 5), int(ly + metrics.ascent() + 2), label)

        # Header chip
        if abs(self._delta_sec) >= 0.05:
            hdr = f"#{self.keyframe.sample_index}  {self.keyframe.timestamp:.2f}s ({self._delta_sec:+.1f}s)"
        else:
            hdr = f"#{self.keyframe.sample_index}  {self.keyframe.timestamp:.2f}s"
        hdr_w = painter.fontMetrics().horizontalAdvance(hdr) + 14
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(24, 24, 27, 215))
        painter.drawRoundedRect(6, 6, hdr_w, 22, 4, 4)
        painter.setPen(QColor("#F4F4F5"))
        painter.drawText(13, 21, hdr)

        if self._busy:
            painter.fillRect(self.rect(), QColor(9, 9, 11, 115))

        if self.selected_det_id is not None:
            painter.setPen(QPen(QColor("#22C55E"), 2.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(1, 1, self.width() - 2, self.height() - 2)


class TargetPickerDialog(QDialog):
    """Multi-frame target picker + QThread auto-tracking runner."""

    tracking_completed = Signal(object, object)  # TrackResult, IdentityBank

    def __init__(
        self,
        video_path: str,
        video_meta: VideoMetadata | None = None,
        keyframes: Sequence[SampledKeyframe] | None = None,
        detector: YOLOPersonDetector | None = None,
        reid_extractor=None,
        face_extractor=None,
        default_proxy_dim: int = 1280,
        one_euro_min_cutoff: float = 0.30,
        deadzone_ratio: float = 0.025,
        keep_ranges: Sequence[tuple[float, float]] | None = None,
        face_db_context: object | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.resize(1380, 860)
        self.video_path = video_path
        self.video_meta = video_meta
        self.keyframes: list[SampledKeyframe] = list(keyframes or [])
        self.detector = detector
        self.reid_extractor = reid_extractor
        self.face_extractor = face_extractor
        self.default_proxy_dim = default_proxy_dim
        self._one_euro_min_cutoff = float(one_euro_min_cutoff)
        self._deadzone_ratio = float(deadzone_ratio)
        self._keep_ranges: list[tuple[float, float]] | None = (
            [(float(s), float(e)) for s, e in keep_ranges] if keep_ranges else None
        )
        self._face_db_context = face_db_context

        self._selections: dict[int, int] = {}  # sample_index -> det_id
        self._tiles: dict[int, _KeyframeTile] = {}
        self._extract_worker: KeyframeExtractWorker | None = None
        self._track_worker: TrackingWorker | None = None
        self._resample_queue: deque[tuple[int, float, int]] = deque()
        self._pending_resample_indices: set[int] = set()
        self._active_resample_worker: SingleKeyframeResampleWorker | None = None
        self._closing: bool = False
        self.track_result: TrackResult | None = None
        self.identity_bank: IdentityBank | None = None

        self._build_ui()
        self.retranslate_ui()
        if self.keyframes:
            self._populate_grid()
        else:
            self._start_extraction()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # Header & controls
        header = QFrame()
        header.setObjectName("PanelCard")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(12, 10, 12, 10)

        title_col = QVBoxLayout()
        self.lbl_step_title = QLabel()
        self.lbl_step_title.setStyleSheet("font-size: 14px; font-weight: 700;")
        self.lbl_step_sub = QLabel()
        self.lbl_step_sub.setObjectName("MutedLabel")
        self.lbl_step_sub.setWordWrap(True)
        title_col.addWidget(self.lbl_step_title)
        title_col.addWidget(self.lbl_step_sub)
        self.chk_keep_ranges_only = QCheckBox()
        self.chk_keep_ranges_only.setChecked(bool(self._keep_ranges))
        self.chk_keep_ranges_only.setVisible(bool(self._keep_ranges))
        self.chk_keep_ranges_only.toggled.connect(self._on_keep_ranges_toggled)
        title_col.addWidget(self.chk_keep_ranges_only)

        self.lbl_facedb_badge = QLabel()
        self.lbl_facedb_badge.setStyleSheet(
            "font-size: 11px; font-weight: 600; color: #A7F3D0; "
            "background-color: #162C24; border: 1px solid #10B981; "
            "border-radius: 4px; padding: 2px 8px;"
        )
        self.lbl_facedb_badge.hide()
        title_col.addWidget(self.lbl_facedb_badge, 0, Qt.AlignmentFlag.AlignLeft)
        hl.addLayout(title_col, 1)

        self.lbl_keyframes = QLabel()
        hl.addWidget(self.lbl_keyframes)
        self.spin_samples = QSpinBox()
        self.spin_samples.setRange(5, 20)
        self.spin_samples.setValue(max(5, min(20, len(self.keyframes) or 12)))
        hl.addWidget(self.spin_samples)

        self.btn_reextract = QPushButton()
        self.btn_reextract.clicked.connect(self._start_extraction)
        hl.addWidget(self.btn_reextract)

        self.lbl_stride = QLabel()
        hl.addWidget(self.lbl_stride)
        self.combo_stride = QComboBox()
        self.combo_stride.addItem("", None)
        self.combo_stride.addItem("", 1)
        self.combo_stride.addItem("", 2)
        self.combo_stride.addItem("", 3)
        self.combo_stride.addItem("", 4)
        self.combo_stride.addItem("", 5)
        hl.addWidget(self.combo_stride)

        self.lbl_face = QLabel()
        hl.addWidget(self.lbl_face)
        self.combo_face = QComboBox()
        self.combo_face.addItem("", "auto")
        self.combo_face.addItem("", "cuda")
        self.combo_face.addItem("", "cpu")
        self.combo_face.addItem("", "off")
        hl.addWidget(self.combo_face)

        root.addWidget(header)

        # Scrollable grid
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.grid_host = QWidget()
        self.grid_layout = QGridLayout(self.grid_host)
        self.grid_layout.setSpacing(10)
        self.grid_layout.setContentsMargins(6, 6, 6, 6)
        self.scroll.setWidget(self.grid_host)
        root.addWidget(self.scroll, 1)

        # Bottom progress + action bar
        footer = QFrame()
        footer.setObjectName("PanelCard")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(12, 10, 12, 10)
        fl.setSpacing(10)

        self.lbl_sel_count = QLabel()
        self.lbl_sel_count.setStyleSheet("font-weight: 600;")
        fl.addWidget(self.lbl_sel_count)

        self.btn_clear = QPushButton()
        self.btn_clear.clicked.connect(self._clear_selections)
        fl.addWidget(self.btn_clear)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setMinimumWidth(240)
        fl.addWidget(self.progress_bar, 1)

        self.lbl_status = QLabel()
        self.lbl_status.setObjectName("MutedLabel")
        self.lbl_status.setMinimumWidth(220)
        fl.addWidget(self.lbl_status)

        self.btn_cancel = QPushButton()
        self.btn_cancel.clicked.connect(self._on_cancel_clicked)
        fl.addWidget(self.btn_cancel)

        self.btn_start = QPushButton()
        self.btn_start.setObjectName("SuccessButton")
        self.btn_start.setEnabled(False)
        self.btn_start.clicked.connect(self._start_tracking)
        fl.addWidget(self.btn_start)

        root.addWidget(footer)

    def _sync_step_header_text(self) -> None:
        kr = self.active_keep_ranges()
        if kr:
            tot_keep = sum(max(0.0, e - s) for s, e in kr)
            self.lbl_step_title.setText(
                tr("picker.step_title_segments", n=len(kr), dur=tot_keep)
            )
            self.lbl_step_sub.setText(tr("picker.step_sub_segments"))
        else:
            self.lbl_step_title.setText(tr("picker.step_title"))
            self.lbl_step_sub.setText(tr("picker.step_sub"))

    def retranslate_ui(self) -> None:
        """Refresh all dialog labels, combo display text, and tooltips."""
        self.setWindowTitle(tr("picker.window_title"))
        self._sync_step_header_text()
        self.lbl_keyframes.setText(tr("picker.keyframes"))
        self.lbl_keyframes.setToolTip(tip("picker.keyframes"))
        self.spin_samples.setToolTip(tip("picker.keyframes"))
        self.btn_reextract.setText(tr("picker.resample"))

        self.lbl_stride.setText(tr("picker.stride"))
        self.lbl_stride.setToolTip(tip("picker.stride"))
        self.combo_stride.setToolTip(tip("picker.stride"))
        self.combo_stride.blockSignals(True)
        for i in range(self.combo_stride.count()):
            data = self.combo_stride.itemData(i)
            if data is None:
                self.combo_stride.setItemText(i, tr("picker.stride_auto"))
            elif data == 1:
                self.combo_stride.setItemText(i, tr("picker.stride_1"))
            else:
                self.combo_stride.setItemText(i, tr("picker.stride_n", n=int(data)))
        self.combo_stride.blockSignals(False)

        self.lbl_face.setText(tr("picker.face"))
        self.lbl_face.setToolTip(tip("picker.face"))
        self.combo_face.setToolTip(tip("picker.face"))
        face_keys = {
            "auto": "picker.face_auto",
            "cuda": "picker.face_cuda",
            "cpu": "picker.face_cpu",
            "off": "picker.face_off",
        }
        self.combo_face.blockSignals(True)
        for i in range(self.combo_face.count()):
            data = str(self.combo_face.itemData(i))
            if data in face_keys:
                self.combo_face.setItemText(i, tr(face_keys[data]))
        self.combo_face.blockSignals(False)

        self.btn_clear.setText(tr("picker.clear"))
        self.btn_cancel.setText(tr("picker.cancel"))
        self.btn_start.setText(tr("picker.start"))
        if self._keep_ranges:
            tot_keep = sum(max(0.0, e - s) for s, e in self._keep_ranges)
            self.chk_keep_ranges_only.setText(
                tr("picker.keep_ranges_only", n=len(self._keep_ranges), dur=tot_keep)
            )
            self.chk_keep_ranges_only.setToolTip(tip("picker.keep_ranges_only"))
        if self._has_valid_face_db():
            ctx = self._face_db_context
            excl_n = int(getattr(ctx, "impostor_member_count", 0) or 0) if getattr(ctx, "exclude_teammates", True) else 0
            if excl_n > 0:
                self.lbl_facedb_badge.setText(
                    tr("picker.facedb_active_excl", name=getattr(ctx, "display_label", ""), n=excl_n)
                )
            else:
                self.lbl_facedb_badge.setText(
                    tr("picker.facedb_active", name=getattr(ctx, "display_label", ""))
                )
            self.lbl_facedb_badge.show()
        else:
            self.lbl_facedb_badge.hide()
        if not self.lbl_status.text():
            self.lbl_status.setText(tr("picker.ready"))
        self._update_selection_label()
        refresh_tip = tip("picker.tile_refresh")
        for tile in self._tiles.values():
            tile.set_refresh_tooltip(refresh_tip)
            tile.update()

    def _clear_grid(self) -> None:
        self._tiles.clear()
        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()

    def _populate_grid(self) -> None:
        self._clear_grid()
        self._selections.clear()
        cols = 4
        refresh_tip = tip("picker.tile_refresh")
        for idx, kf in enumerate(self.keyframes):
            tile = _KeyframeTile(kf, tile_width=318)
            tile.set_refresh_tooltip(refresh_tip)
            tile.detection_toggled.connect(self._on_detection_toggled)
            tile.refresh_requested.connect(self._on_tile_refresh_requested)
            self._tiles[kf.sample_index] = tile
            r, c = divmod(idx, cols)
            self.grid_layout.addWidget(tile, r, c, Qt.AlignmentFlag.AlignTop)
        self._update_selection_label()

    def active_keep_ranges(self) -> list[tuple[float, float]] | None:
        if self._keep_ranges and self.chk_keep_ranges_only.isChecked():
            return list(self._keep_ranges)
        return None

    def _on_keep_ranges_toggled(self, _checked: bool) -> None:
        self._sync_step_header_text()
        if self._extract_worker is None and self._track_worker is None:
            self._start_extraction()

    def _compute_next_resample_target(self, tile: _KeyframeTile) -> tuple[float, int]:
        """Pick the next valid cycle offset timestamp strictly inside video bounds or owning keep segment."""
        duration = float(self.video_meta.duration) if (self.video_meta and self.video_meta.duration > 0.0) else 0.0
        max_ts = max(0.0, duration - 0.05) if duration > 0.05 else 0.0
        keep = self.active_keep_ranges()
        owner = owning_range_for_timestamp(tile.orig_timestamp, keep) if keep else None
        # Scale offsets proportionally for very short keep segments so refresh still probes distinct frames
        offset_scale = 1.0
        if owner is not None:
            owner_span = max(0.0, owner[1] - owner[0])
            if 0.0 < owner_span < 6.0:
                offset_scale = max(0.10, owner_span / 8.0)

        n_off = len(_TILE_REFRESH_OFFSETS)
        start_step = tile.refresh_step
        cur_ts = float(tile.keyframe.timestamp)

        fallback_ts = cur_ts
        fallback_step = (start_step + 1) % n_off
        min_delta = min(0.20, 0.25 * (owner[1] - owner[0])) if owner is not None else 0.20
        for k in range(n_off):
            step_idx = (start_step + k) % n_off
            cand_raw = tile.orig_timestamp + (_TILE_REFRESH_OFFSETS[step_idx] * offset_scale)
            if keep:
                cand_ts = clamp_timestamp_to_owning_range(tile.orig_timestamp, cand_raw, keep)
                if max_ts > 0.0:
                    cand_ts = max(0.0, min(max_ts, cand_ts))
            else:
                cand_ts = max(0.0, min(max_ts, cand_raw)) if max_ts > 0.0 else 0.0
            if k == 0:
                fallback_ts = cand_ts
                fallback_step = (step_idx + 1) % n_off
            if abs(cand_ts - cur_ts) >= max(0.05, min_delta):
                return cand_ts, (step_idx + 1) % n_off
        return fallback_ts, fallback_step

    def _on_tile_refresh_requested(self, sample_index: int) -> None:
        if (
            self._closing
            or self._extract_worker is not None
            or self._track_worker is not None
            or sample_index in self._pending_resample_indices
        ):
            return
        tile = self._tiles.get(sample_index)
        if tile is None:
            return
        target_ts, next_step = self._compute_next_resample_target(tile)
        tile.set_busy(True)
        self._pending_resample_indices.add(sample_index)
        self._resample_queue.append((sample_index, target_ts, next_step))
        self.lbl_status.setText(tr("picker.tile_refreshing", idx=sample_index, ts=target_ts))
        self._pump_resample_queue()

    def _pump_resample_queue(self) -> None:
        if self._closing or self._active_resample_worker is not None or not self._resample_queue:
            return
        s_idx, target_ts, next_step = self._resample_queue.popleft()
        dur_hint = self.video_meta.duration if self.video_meta is not None else None
        tile = self._tiles.get(s_idx)
        anchor_ts = float(tile.orig_timestamp) if tile is not None else None
        worker = SingleKeyframeResampleWorker(
            video_path=self.video_path,
            sample_index=s_idx,
            target_timestamp=target_ts,
            step_index=next_step,
            detector=self.detector,
            proxy_max_dim=self.default_proxy_dim,
            duration_hint=dur_hint,
            keep_ranges=self.active_keep_ranges(),
            anchor_timestamp=anchor_ts,
            parent=self,
        )
        worker.finished_ok.connect(self._on_single_resample_ok)
        worker.failed.connect(self._on_single_resample_fail)
        worker.finished.connect(worker.deleteLater)
        self._active_resample_worker = worker
        worker.start()

    def _on_single_resample_ok(
        self,
        sample_index: int,
        new_kf: SampledKeyframe,
        step_index: int,
        det: YOLOPersonDetector,
    ) -> None:
        self._active_resample_worker = None
        self._pending_resample_indices.discard(sample_index)
        if self._closing:
            return

        self.detector = det
        for i, old_kf in enumerate(self.keyframes):
            if old_kf.sample_index == sample_index:
                self.keyframes[i] = new_kf
                break

        self._selections.pop(sample_index, None)
        tile = self._tiles.get(sample_index)
        if tile is not None:
            delta_sec = float(new_kf.timestamp) - tile.orig_timestamp
            tile.update_keyframe(new_kf, step=step_index, delta_sec=delta_sec)
            tile.set_busy(False)
            self.lbl_status.setText(
                tr("picker.tile_refreshed", idx=sample_index, ts=new_kf.timestamp, delta=delta_sec)
            )
        self._update_selection_label()
        self._pump_resample_queue()

    def _on_single_resample_fail(self, sample_index: int, err: str) -> None:
        self._active_resample_worker = None
        self._pending_resample_indices.discard(sample_index)
        if self._closing:
            return
        tile = self._tiles.get(sample_index)
        if tile is not None:
            tile.set_busy(False)
        self.lbl_status.setText(tr("picker.tile_refresh_failed", idx=sample_index, err=err))
        self._pump_resample_queue()

    def _cancel_all_resamples(self) -> None:
        self._resample_queue.clear()
        pending = list(self._pending_resample_indices)
        self._pending_resample_indices.clear()
        if self._active_resample_worker is not None:
            worker = self._active_resample_worker
            self._active_resample_worker = None
            worker.request_cancel()
            worker.wait()
        if not self._closing:
            for s_idx in pending:
                tile = self._tiles.get(s_idx)
                if tile is not None:
                    tile.set_busy(False)

    def _on_detection_toggled(self, sample_index: int, det_id: int) -> None:
        if self._selections.get(sample_index) == det_id:
            del self._selections[sample_index]
            self._tiles[sample_index].set_selected_det(None)
        else:
            self._selections[sample_index] = det_id
            self._tiles[sample_index].set_selected_det(det_id)
        self._update_selection_label()

    def _clear_selections(self) -> None:
        self._selections.clear()
        for tile in self._tiles.values():
            tile.set_selected_det(None)
        self._update_selection_label()

    def _has_valid_face_db(self) -> bool:
        return bool(
            self._face_db_context is not None
            and getattr(self._face_db_context, "is_valid", False)
        )

    def _update_selection_label(self) -> None:
        n = len(self._selections)
        has_db = self._has_valid_face_db()
        if n == 0:
            if has_db:
                name = str(getattr(self._face_db_context, "member_name", "") or "")
                self.lbl_sel_count.setText(tr("picker.sel_facedb_zero", name=name))
                self.lbl_sel_count.setStyleSheet("font-weight: 600; color: #34D399;")
            else:
                self.lbl_sel_count.setText(tr("picker.sel_zero"))
                self.lbl_sel_count.setStyleSheet("font-weight: 600; color: #A1A1AA;")
        elif n < 3:
            if has_db:
                self.lbl_sel_count.setText(tr("picker.sel_facedb_boosted", n=n))
                self.lbl_sel_count.setStyleSheet("font-weight: 600; color: #22C55E;")
            else:
                self.lbl_sel_count.setText(tr("picker.sel_few", n=n, need=4 - n))
                self.lbl_sel_count.setStyleSheet("font-weight: 600; color: #F59E0B;")
        else:
            self.lbl_sel_count.setText(tr("picker.sel_ready", n=n))
            self.lbl_sel_count.setStyleSheet("font-weight: 600; color: #22C55E;")
        can_start = (n > 0 or has_db) and self._track_worker is None and self._extract_worker is None
        self.btn_start.setEnabled(can_start)

    def _set_busy(self, busy: bool) -> None:
        self.spin_samples.setEnabled(not busy)
        self.btn_reextract.setEnabled(not busy)
        self.btn_clear.setEnabled(not busy)
        self.combo_stride.setEnabled(not busy)
        self.combo_face.setEnabled(not busy)
        self.chk_keep_ranges_only.setEnabled(not busy)
        self.btn_start.setEnabled(not busy and (len(self._selections) > 0 or self._has_valid_face_db()))

    def _start_extraction(self) -> None:
        if self._extract_worker is not None or self._track_worker is not None:
            return
        self._cancel_all_resamples()
        self._set_busy(True)
        self.progress_bar.setRange(0, 0)
        self.lbl_status.setText(tr("picker.extracting"))
        self._extract_worker = KeyframeExtractWorker(
            video_path=self.video_path,
            num_samples=self.spin_samples.value(),
            proxy_max_dim=self.default_proxy_dim,
            detector=self.detector,
            keep_ranges=self.active_keep_ranges(),
            parent=self,
        )
        self._extract_worker.status.connect(self.lbl_status.setText)
        self._extract_worker.finished_ok.connect(self._on_extract_ok)
        self._extract_worker.failed.connect(self._on_extract_fail)
        self._extract_worker.start()

    def _on_extract_ok(self, meta: VideoMetadata, keyframes: list[SampledKeyframe], det: YOLOPersonDetector) -> None:
        self.video_meta = meta
        self.keyframes = keyframes
        self.detector = det
        self._extract_worker = None
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.lbl_status.setText(
            tr("picker.extracted", n=len(keyframes), w=meta.width, h=meta.height, fps=meta.fps)
        )
        self._populate_grid()
        self._set_busy(False)

    def _on_extract_fail(self, err: str) -> None:
        self._extract_worker = None
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.lbl_status.setText(tr("picker.extract_failed"))
        self._set_busy(False)
        logger.error("UI error dialog [Keyframe Extraction]: %s", err)
        flush_app_logs()
        QMessageBox.critical(self, tr("picker.extract_error_title"), err)

    def _start_tracking(self) -> None:
        if (not self._selections and not self._has_valid_face_db()) or self._track_worker is not None:
            return
        self._cancel_all_resamples()
        self._set_busy(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.lbl_status.setText(tr("picker.init_trackers"))

        face_choice = self.combo_face.currentData()
        enable_face = (face_choice != "off") or self._has_valid_face_db()
        face_dev = "auto" if face_choice in (None, "off") else str(face_choice)

        cfg = TrackerConfig(
            proxy_max_dim=720,
            detect_stride=self.combo_stride.currentData(),
            face_device=face_dev,
            one_euro_min_cutoff=self._one_euro_min_cutoff,
            deadzone_ratio=self._deadzone_ratio,
            verbose=True,
        )
        pairs = sorted(self._selections.items())
        reuse_face = (
            self.face_extractor
            if (enable_face and face_dev == "auto")
            else None
        )
        self._track_worker = TrackingWorker(
            video_path=self.video_path,
            keyframes=self.keyframes,
            selections=pairs,
            tracker_config=cfg,
            detector=self.detector,
            reid_extractor=self.reid_extractor,
            face_extractor=reuse_face,
            enable_face=enable_face,
            keep_ranges=self.active_keep_ranges(),
            face_db_context=self._face_db_context,
            parent=self,
        )
        self._track_worker.status.connect(self.lbl_status.setText)
        self._track_worker.progress.connect(self._on_track_progress)
        self._track_worker.finished_ok.connect(self._on_track_ok)
        self._track_worker.cancelled.connect(self._on_track_cancelled)
        self._track_worker.failed.connect(self._on_track_fail)
        self._track_worker.start()

    def _on_track_progress(self, done: int, total: int, fps: float, eta: float) -> None:
        pct = int(round(100.0 * done / float(max(1, total))))
        self.progress_bar.setValue(min(100, pct))
        m, s = divmod(max(0, int(round(eta))), 60)
        self.lbl_status.setText(
            tr("picker.track_progress", done=done, total=total, pct=pct, fps=fps, m=m, s=s)
        )

    def _on_track_ok(self, result: TrackResult, bank: IdentityBank) -> None:
        worker = self._track_worker
        self._track_worker = None
        if worker is not None:
            if worker.detector is not None:
                self.detector = worker.detector
            if worker.reid_extractor is not None:
                self.reid_extractor = worker.reid_extractor
            if worker.face_extractor is not None:
                self.face_extractor = worker.face_extractor
        self.track_result = result
        self.identity_bank = bank
        self.progress_bar.setValue(100)
        self.lbl_status.setText(
            tr("picker.track_done", frames=len(result.frames), warnings=len(result.warnings))
        )
        self._set_busy(False)
        self.tracking_completed.emit(result, bank)
        self.accept()

    def _on_track_cancelled(self) -> None:
        self._track_worker = None
        self.progress_bar.setValue(0)
        self.lbl_status.setText(tr("picker.track_cancelled"))
        self._set_busy(False)

    def _on_track_fail(self, err: str) -> None:
        self._track_worker = None
        self.progress_bar.setValue(0)
        self.lbl_status.setText(tr("picker.track_failed"))
        self._set_busy(False)
        logger.error("UI error dialog [AI Tracking]: %s", err)
        flush_app_logs()
        QMessageBox.critical(self, tr("picker.track_error_title"), err)

    def _on_cancel_clicked(self) -> None:
        if self._track_worker is not None:
            self.lbl_status.setText(tr("picker.cancelling"))
            self._track_worker.request_cancel()
            return
        self._closing = True
        self._cancel_all_resamples()
        self.reject()

    def closeEvent(self, event) -> None:
        self._closing = True
        self._cancel_all_resamples()
        if self._track_worker is not None:
            self._track_worker.request_cancel()
            self._track_worker.wait()
        if self._extract_worker is not None:
            self._extract_worker.wait()
        super().closeEvent(event)
