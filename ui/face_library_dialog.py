"""Pro NLE Dark Face Library Dialog for optional offline Face DB management."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

from PySide6.QtCore import QEvent, QSize, Qt, QThread, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDragMoveEvent, QDropEvent, QIcon, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.face_db import (
    SUPPORTED_FACE_PHOTO_EXTS,
    FaceGroup,
    FaceLibraryStore,
    FaceMember,
    PhotoIngestResult,
    detect_faces_with_extractor,
    read_image_utf8,
    validate_and_extract_face_photo,
)
from core.paths import flush_app_logs
from core.tracker import FaceEmbeddingExtractor
from ui.i18n import tip, tr

logger = logging.getLogger("autofancam.ui.face_library")


def _make_rounded_avatar_pixmap(avatar_path: Path | None, size_px: int = 32, fallback_letter: str = "?") -> QPixmap:
    """Load and circular-clip a tiny avatar thumbnail, or draw a sleek dark monogram."""
    out = QPixmap(size_px, size_px)
    out.fill(Qt.GlobalColor.transparent)
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    path = QPainterPath()
    path.addEllipse(0, 0, size_px, size_px)
    p.setClipPath(path)

    loaded = False
    if avatar_path is not None and avatar_path.is_file():
        src = QPixmap(str(avatar_path))
        if not src.isNull():
            scaled = src.scaled(
                size_px,
                size_px,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            sx = max(0, (scaled.width() - size_px) // 2)
            sy = max(0, (scaled.height() - size_px) // 2)
            p.drawPixmap(0, 0, scaled, sx, sy, size_px, size_px)
            loaded = True

    if not loaded:
        p.fillRect(0, 0, size_px, size_px, QColor("#243247"))
        p.setPen(QColor("#93C5FD"))
        font = p.font()
        font.setBold(True)
        font.setPixelSize(max(11, int(size_px * 0.44)))
        p.setFont(font)
        ch = (fallback_letter or "?").strip()[:1].upper() or "?"
        p.drawText(out.rect(), Qt.AlignmentFlag.AlignCenter, ch)

    p.end()
    return out


class FacePhotoImportWorker(QThread):
    """Background worker extracting & validating face embeddings from dropped/picked photos."""

    progress = Signal(int, int, str)  # done, total, filename
    finished_ok = Signal(object, object)  # list[PhotoIngestResult], FaceEmbeddingExtractor
    failed = Signal(str)

    def __init__(
        self,
        image_paths: Sequence[str | Path],
        existing_embeddings: Sequence,
        face_extractor: FaceEmbeddingExtractor | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.image_paths = [Path(p) for p in image_paths]
        self.existing_embeddings = list(existing_embeddings)
        self.face_extractor = face_extractor

    def run(self) -> None:
        try:
            ext = self.face_extractor
            if ext is None:
                ext = FaceEmbeddingExtractor(device="auto", verbose=False)
            self.face_extractor = ext

            results: list[PhotoIngestResult] = []
            running_embs = list(self.existing_embeddings)
            total = max(1, len(self.image_paths))

            for idx, p in enumerate(self.image_paths):
                self.progress.emit(idx, total, p.name)
                img = read_image_utf8(p)
                res = validate_and_extract_face_photo(
                    img_bgr=img,
                    source_name=p.name,
                    detector_fn=lambda im: detect_faces_with_extractor(im, ext),
                    existing_embeddings=running_embs,
                )
                if res.accepted and res.sample is not None:
                    running_embs.append(res.sample.embedding)
                results.append(res)
                self.progress.emit(idx + 1, total, p.name)

            self.finished_ok.emit(results, ext)
        except Exception as exc:
            logger.exception("FacePhotoImportWorker failed")
            flush_app_logs()
            self.failed.emit(str(exc))


class _PhotoDropZone(QFrame):
    """Dark NLE drag-and-drop photo intake panel accepting 3-10+ solo reference photos."""

    files_dropped = Signal(list)  # list[str]

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setObjectName("FaceDropZone")
        self._apply_style(hovered=False)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 18, 16, 18)
        lay.setSpacing(6)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.lbl_title = QLabel()
        self.lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_title.setStyleSheet("font-size: 13px; font-weight: 700; color: #E2E8F0;")
        self.lbl_title.setAcceptDrops(False)
        self.lbl_title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        lay.addWidget(self.lbl_title)

        self.lbl_sub = QLabel()
        self.lbl_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_sub.setWordWrap(True)
        self.lbl_sub.setStyleSheet("font-size: 11px; color: #94A3B8;")
        self.lbl_sub.setAcceptDrops(False)
        self.lbl_sub.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        lay.addWidget(self.lbl_sub)

        self.btn_browse = QPushButton()
        self.btn_browse.setObjectName("PrimaryButton")
        self.btn_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_browse.setAcceptDrops(False)
        lay.addWidget(self.btn_browse, 0, Qt.AlignmentFlag.AlignCenter)

    def set_drop_hover(self, hovered: bool) -> None:
        self._apply_style(hovered=hovered)

    def _apply_style(self, hovered: bool) -> None:
        border = "#60A5FA" if hovered else "#334155"
        bg = "#17253B" if hovered else "#121722"
        self.setStyleSheet(
            f"QFrame#FaceDropZone {{"
            f"  background-color: {bg};"
            f"  border: 1.5px dashed {border};"
            f"  border-radius: 8px;"
            f"}}"
        )

    @staticmethod
    def _extract_image_paths(mime_data) -> list[str]:
        if not mime_data or not mime_data.hasUrls():
            return []
        paths: list[str] = []
        for url in mime_data.urls():
            if url.isLocalFile():
                p = Path(url.toLocalFile())
                if p.is_file() and p.suffix.lower() in SUPPORTED_FACE_PHOTO_EXTS:
                    paths.append(str(p))
        return paths

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self.isEnabled() and self._extract_image_paths(event.mimeData()):
            self._apply_style(hovered=True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if self.isEnabled() and self._extract_image_paths(event.mimeData()):
            self._apply_style(hovered=True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._apply_style(hovered=False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self._apply_style(hovered=False)
        if not self.isEnabled():
            event.ignore()
            return
        paths = self._extract_image_paths(event.mimeData())
        if paths:
            self.files_dropped.emit(paths)
            event.acceptProposedAction()
        else:
            event.ignore()


class FaceLibraryDialog(QDialog):
    """Two-pane dark NLE manager for optional offline Face DB (Groups -> Members -> Embeddings)."""

    def __init__(
        self,
        store: FaceLibraryStore,
        face_extractor: FaceEmbeddingExtractor | None = None,
        initial_member_id: str | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.resize(940, 620)
        self.setMinimumSize(780, 520)
        self.store = store
        self.face_extractor = face_extractor
        self.selected_member_id: str | None = initial_member_id
        self.activated_member_id: str | None = None
        self._import_worker: FacePhotoImportWorker | None = None

        self._build_ui()
        self.retranslate_ui()
        self._populate_tree(select_member_id=initial_member_id)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        # --------------------------------------------------------------
        # Left Pane: Groups & Members Tree
        # --------------------------------------------------------------
        left_card = QFrame()
        left_card.setObjectName("PanelCard")
        ll = QVBoxLayout(left_card)
        ll.setContentsMargins(10, 10, 10, 10)
        ll.setSpacing(8)

        self.lbl_left_title = QLabel()
        self.lbl_left_title.setStyleSheet("font-size: 13px; font-weight: 700;")
        ll.addWidget(self.lbl_left_title)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_add_group = QPushButton()
        self.btn_add_group.clicked.connect(self._on_add_group)
        btn_row.addWidget(self.btn_add_group)

        self.btn_add_member = QPushButton()
        self.btn_add_member.setObjectName("PrimaryButton")
        self.btn_add_member.clicked.connect(self._on_add_member)
        btn_row.addWidget(self.btn_add_member)
        ll.addLayout(btn_row)

        btn_row2 = QHBoxLayout()
        btn_row2.setSpacing(6)
        self.btn_rename = QPushButton()
        self.btn_rename.setObjectName("GhostButton")
        self.btn_rename.clicked.connect(self._on_rename_item)
        btn_row2.addWidget(self.btn_rename)

        self.btn_delete = QPushButton()
        self.btn_delete.setObjectName("DangerButton")
        self.btn_delete.clicked.connect(self._on_delete_item)
        btn_row2.addWidget(self.btn_delete)
        ll.addLayout(btn_row2)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIconSize(QSize(26, 26))
        self.tree.setIndentation(16)
        self.tree.currentItemChanged.connect(self._on_tree_selection_changed)
        ll.addWidget(self.tree, 1)

        splitter.addWidget(left_card)

        # --------------------------------------------------------------
        # Right Pane: Member Profile, Photo Dropzone & Stored Embeddings
        # --------------------------------------------------------------
        right_card = QFrame()
        right_card.setObjectName("PanelCard")
        right_card.setAcceptDrops(True)
        right_card.installEventFilter(self)
        self.right_card = right_card
        rl = QVBoxLayout(right_card)
        rl.setContentsMargins(14, 12, 14, 12)
        rl.setSpacing(10)

        # Member header
        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(12)
        self.lbl_avatar = QLabel()
        self.lbl_avatar.setFixedSize(56, 56)
        hdr_row.addWidget(self.lbl_avatar)

        hdr_text = QVBoxLayout()
        hdr_text.setSpacing(2)
        self.lbl_member_title = QLabel()
        self.lbl_member_title.setStyleSheet("font-size: 16px; font-weight: 700;")
        self.lbl_member_sub = QLabel()
        self.lbl_member_sub.setObjectName("MutedLabel")
        hdr_text.addWidget(self.lbl_member_title)
        hdr_text.addWidget(self.lbl_member_sub)
        hdr_row.addLayout(hdr_text, 1)
        rl.addLayout(hdr_row)

        # Drag-and-drop photo intake zone
        self.drop_zone = _PhotoDropZone()
        self.drop_zone.files_dropped.connect(self._start_photo_import)
        self.drop_zone.btn_browse.clicked.connect(self._on_browse_photos)
        rl.addWidget(self.drop_zone)

        # Import progress & validation feedback
        self.import_progress = QProgressBar()
        self.import_progress.setRange(0, 100)
        self.import_progress.setValue(0)
        self.import_progress.hide()
        rl.addWidget(self.import_progress)

        self.lbl_import_feedback = QLabel()
        self.lbl_import_feedback.setWordWrap(True)
        self.lbl_import_feedback.setStyleSheet("font-size: 11px; color: #94A3B8;")
        self.lbl_import_feedback.hide()
        rl.addWidget(self.lbl_import_feedback)

        # Samples list header + actions
        smp_hdr = QHBoxLayout()
        self.lbl_samples_title = QLabel()
        self.lbl_samples_title.setStyleSheet("font-weight: 600;")
        smp_hdr.addWidget(self.lbl_samples_title, 1)

        self.btn_remove_sample = QPushButton()
        self.btn_remove_sample.setObjectName("GhostButton")
        self.btn_remove_sample.clicked.connect(self._on_remove_sample)
        smp_hdr.addWidget(self.btn_remove_sample)

        self.btn_clear_samples = QPushButton()
        self.btn_clear_samples.setObjectName("GhostButton")
        self.btn_clear_samples.clicked.connect(self._on_clear_samples)
        smp_hdr.addWidget(self.btn_clear_samples)
        rl.addLayout(smp_hdr)

        self.list_samples = QListWidget()
        self.list_samples.setAcceptDrops(False)
        self.list_samples.viewport().setAcceptDrops(False)
        self.list_samples.currentRowChanged.connect(lambda _r: self._sync_right_buttons())
        rl.addWidget(self.list_samples, 1)

        self.lbl_privacy_note = QLabel()
        self.lbl_privacy_note.setObjectName("MutedLabel")
        self.lbl_privacy_note.setWordWrap(True)
        self.lbl_privacy_note.setStyleSheet("font-size: 11px; color: #8B95A8;")
        rl.addWidget(self.lbl_privacy_note)

        # Ensure child widgets inside right_card never swallow photo drag-and-drop events
        for child_w in (
            self.lbl_avatar,
            self.lbl_member_title,
            self.lbl_member_sub,
            self.import_progress,
            self.lbl_import_feedback,
            self.lbl_samples_title,
            self.btn_remove_sample,
            self.btn_clear_samples,
            self.lbl_privacy_note,
        ):
            child_w.setAcceptDrops(False)

        splitter.addWidget(right_card)
        splitter.setSizes([300, 610])
        root.addWidget(splitter, 1)

        # Footer action bar
        footer = QHBoxLayout()
        footer.addStretch(1)
        self.btn_use_member = QPushButton()
        self.btn_use_member.setObjectName("SuccessButton")
        self.btn_use_member.clicked.connect(self._on_use_selected_member)
        footer.addWidget(self.btn_use_member)

        self.btn_close = QPushButton()
        self.btn_close.clicked.connect(self.accept)
        footer.addWidget(self.btn_close)
        root.addLayout(footer)

    def retranslate_ui(self) -> None:
        self.setWindowTitle(tr("facedb.dialog_title"))
        self.lbl_left_title.setText(tr("facedb.groups_members"))
        self.btn_add_group.setText(tr("facedb.add_group"))
        self.btn_add_member.setText(tr("facedb.add_member"))
        self.btn_rename.setText(tr("facedb.rename"))
        self.btn_delete.setText(tr("facedb.delete"))
        self.drop_zone.lbl_title.setText(tr("facedb.drop_title"))
        self.drop_zone.lbl_sub.setText(tr("facedb.drop_sub"))
        self.drop_zone.btn_browse.setText(tr("facedb.browse_photos"))
        self.lbl_samples_title.setText(tr("facedb.samples_header"))
        self.btn_remove_sample.setText(tr("facedb.remove_sample"))
        self.btn_clear_samples.setText(tr("facedb.clear_samples"))
        self.lbl_privacy_note.setText(tr("facedb.privacy_note"))
        self.btn_use_member.setText(tr("facedb.use_member"))
        self.btn_use_member.setToolTip(tip("facedb.use_member"))
        self.btn_close.setText(tr("facedb.close"))
        self._refresh_right_pane()

    # ------------------------------------------------------------------
    # Tree Population & Selection
    # ------------------------------------------------------------------

    def _populate_tree(
        self,
        select_member_id: str | None = None,
        select_group_id: str | None = None,
    ) -> None:
        self.tree.blockSignals(True)
        self.tree.clear()
        target_item: QTreeWidgetItem | None = None

        for grp in self.store.groups:
            g_item = QTreeWidgetItem([grp.name])
            g_item.setData(0, Qt.ItemDataRole.UserRole, ("group", grp.group_id))
            f = g_item.font(0)
            f.setBold(True)
            g_item.setFont(0, f)
            self.tree.addTopLevelItem(g_item)
            if select_group_id and grp.group_id == select_group_id:
                target_item = g_item

            for mem in self.store.members_in_group(grp.group_id):
                label = tr("facedb.member_tree_row", name=mem.name, n=mem.sample_count)
                m_item = QTreeWidgetItem([label])
                m_item.setData(0, Qt.ItemDataRole.UserRole, ("member", mem.member_id))
                av_pix = _make_rounded_avatar_pixmap(
                    self.store.avatar_path(mem), size_px=26, fallback_letter=mem.name
                )
                m_item.setIcon(0, QIcon(av_pix))
                g_item.addChild(m_item)
                if select_member_id and mem.member_id == select_member_id:
                    target_item = m_item
            g_item.setExpanded(True)

        self.tree.blockSignals(False)
        if target_item is not None:
            self.tree.setCurrentItem(target_item)
        elif self.tree.topLevelItemCount() > 0:
            first_grp = self.tree.topLevelItem(0)
            if first_grp is not None and first_grp.childCount() > 0:
                self.tree.setCurrentItem(first_grp.child(0))
            elif first_grp is not None:
                self.tree.setCurrentItem(first_grp)
        self._refresh_right_pane()

    def _current_selection_info(self) -> tuple[str | None, str | None]:
        item = self.tree.currentItem()
        if item is None:
            return (None, None)
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple) and len(data) == 2:
            return (str(data[0]), str(data[1]))
        return (None, None)

    def _current_group_id(self) -> str | None:
        kind, obj_id = self._current_selection_info()
        if kind == "group":
            return obj_id
        if kind == "member" and obj_id:
            mem = self.store.get_member(obj_id)
            return mem.group_id if mem is not None else None
        return self.store.groups[0].group_id if self.store.groups else None

    def _current_member(self) -> FaceMember | None:
        kind, obj_id = self._current_selection_info()
        if kind == "member" and obj_id:
            return self.store.get_member(obj_id)
        return None

    def _on_tree_selection_changed(self, _cur, _prev) -> None:
        mem = self._current_member()
        self.selected_member_id = mem.member_id if mem is not None else None
        self.lbl_import_feedback.hide()
        self._refresh_right_pane()

    def _refresh_right_pane(self) -> None:
        mem = self._current_member()
        busy = self._import_worker is not None
        self.list_samples.clear()

        if mem is None:
            self.lbl_avatar.setPixmap(_make_rounded_avatar_pixmap(None, size_px=56, fallback_letter="?"))
            self.lbl_member_title.setText(tr("facedb.no_member_selected"))
            self.lbl_member_sub.setText(tr("facedb.select_or_create_hint"))
            self.drop_zone.setEnabled(False)
            self._sync_right_buttons()
            return

        grp = self.store.get_group(mem.group_id)
        grp_name = grp.name if grp is not None else ""
        self.lbl_avatar.setPixmap(
            _make_rounded_avatar_pixmap(self.store.avatar_path(mem), size_px=56, fallback_letter=mem.name)
        )
        self.lbl_member_title.setText(mem.name)
        self.lbl_member_sub.setText(
            tr("facedb.member_sub", group=grp_name, n=mem.sample_count)
        )
        self.drop_zone.setEnabled(not busy)

        for idx, smp in enumerate(mem.samples, start=1):
            row_txt = tr(
                "facedb.sample_row",
                idx=idx,
                w=smp.face_size[0],
                h=smp.face_size[1],
                det=smp.det_score,
                blur=smp.blur_score,
            )
            item = QListWidgetItem(row_txt)
            item.setData(Qt.ItemDataRole.UserRole, smp.sample_id)
            self.list_samples.addItem(item)

        self._sync_right_buttons()

    def _sync_right_buttons(self) -> None:
        busy = self._import_worker is not None
        kind, _ = self._current_selection_info()
        mem = self._current_member()
        self.btn_add_group.setEnabled(not busy)
        self.btn_add_member.setEnabled((not busy) and bool(self.store.groups))
        self.btn_rename.setEnabled((not busy) and kind in ("group", "member"))
        self.btn_delete.setEnabled((not busy) and kind in ("group", "member"))
        self.drop_zone.setEnabled((not busy) and mem is not None)
        self.btn_remove_sample.setEnabled(
            (not busy) and mem is not None and self.list_samples.currentItem() is not None
        )
        self.btn_clear_samples.setEnabled(
            (not busy) and mem is not None and mem.sample_count > 0
        )
        self.btn_use_member.setEnabled(
            (not busy) and mem is not None and mem.sample_count > 0
        )

    # ------------------------------------------------------------------
    # CRUD Handlers
    # ------------------------------------------------------------------

    def _on_add_group(self) -> None:
        name, ok = QInputDialog.getText(
            self, tr("facedb.add_group_title"), tr("facedb.add_group_prompt")
        )
        if not ok or not name.strip():
            return
        grp = self.store.create_group(name.strip())
        self._populate_tree(select_group_id=grp.group_id)

    def _on_add_member(self) -> None:
        gid = self._current_group_id()
        if not gid:
            return
        name, ok = QInputDialog.getText(
            self, tr("facedb.add_member_title"), tr("facedb.add_member_prompt")
        )
        if not ok or not name.strip():
            return
        mem = self.store.create_member(gid, name.strip())
        self._populate_tree(select_member_id=mem.member_id)

    def _on_rename_item(self) -> None:
        kind, obj_id = self._current_selection_info()
        if not kind or not obj_id:
            return
        if kind == "group":
            grp = self.store.get_group(obj_id)
            if grp is None:
                return
            name, ok = QInputDialog.getText(
                self, tr("facedb.rename_title"), tr("facedb.rename_prompt"), text=grp.name
            )
            if ok and name.strip():
                self.store.rename_group(obj_id, name.strip())
                self._populate_tree(select_group_id=obj_id)
        elif kind == "member":
            mem = self.store.get_member(obj_id)
            if mem is None:
                return
            name, ok = QInputDialog.getText(
                self, tr("facedb.rename_title"), tr("facedb.rename_prompt"), text=mem.name
            )
            if ok and name.strip():
                self.store.rename_member(obj_id, name.strip())
                self._populate_tree(select_member_id=obj_id)

    def _on_delete_item(self) -> None:
        kind, obj_id = self._current_selection_info()
        if not kind or not obj_id:
            return
        if kind == "group":
            grp = self.store.get_group(obj_id)
            if grp is None:
                return
            reply = QMessageBox.question(
                self,
                tr("facedb.delete_title"),
                tr("facedb.delete_group_confirm", name=grp.name),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.store.delete_group(obj_id)
                self._populate_tree()
        elif kind == "member":
            mem = self.store.get_member(obj_id)
            if mem is None:
                return
            reply = QMessageBox.question(
                self,
                tr("facedb.delete_title"),
                tr("facedb.delete_member_confirm", name=mem.name),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                gid = mem.group_id
                self.store.delete_member(obj_id)
                self._populate_tree(select_group_id=gid)

    def _on_remove_sample(self) -> None:
        mem = self._current_member()
        item = self.list_samples.currentItem()
        if mem is None or item is None:
            return
        smp_id = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if self.store.remove_sample_from_member(mem.member_id, smp_id):
            self._populate_tree(select_member_id=mem.member_id)

    def _on_clear_samples(self) -> None:
        mem = self._current_member()
        if mem is None or mem.sample_count == 0:
            return
        self.store.clear_member_samples(mem.member_id)
        self._populate_tree(select_member_id=mem.member_id)

    # ------------------------------------------------------------------
    # Photo Ingestion (Background QThread)
    # ------------------------------------------------------------------

    def _on_browse_photos(self) -> None:
        mem = self._current_member()
        if mem is None or self._import_worker is not None:
            return
        ext_glob = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_FACE_PHOTO_EXTS))
        files, _ = QFileDialog.getOpenFileNames(
            self,
            tr("facedb.browse_dialog_title"),
            "",
            f"Images ({ext_glob})",
        )
        if files:
            self._start_photo_import(files)

    def _start_photo_import(self, file_paths: list[str]) -> None:
        mem = self._current_member()
        if mem is None or not file_paths or self._import_worker is not None:
            return
        self._importing_member_id = mem.member_id
        self.import_progress.setRange(0, len(file_paths))
        self.import_progress.setValue(0)
        self.import_progress.show()
        self.lbl_import_feedback.setText(tr("facedb.importing", n=len(file_paths)))
        self.lbl_import_feedback.setStyleSheet("font-size: 11px; color: #93C5FD;")
        self.lbl_import_feedback.show()

        worker = FacePhotoImportWorker(
            image_paths=file_paths,
            existing_embeddings=mem.embeddings,
            face_extractor=self.face_extractor,
            parent=self,
        )
        worker.progress.connect(self._on_import_progress)
        worker.finished_ok.connect(self._on_import_ok)
        worker.failed.connect(self._on_import_fail)
        worker.finished.connect(worker.deleteLater)
        self._import_worker = worker
        self._sync_right_buttons()
        worker.start()

    def _on_import_progress(self, done: int, total: int, fname: str) -> None:
        self.import_progress.setRange(0, max(1, total))
        self.import_progress.setValue(done)
        self.lbl_import_feedback.setText(
            tr("facedb.importing_file", done=done, total=total, name=fname)
        )

    def _on_import_ok(self, results: list[PhotoIngestResult], ext: FaceEmbeddingExtractor) -> None:
        self._import_worker = None
        self.face_extractor = ext
        self.import_progress.hide()

        mid = getattr(self, "_importing_member_id", None)
        accepted_cnt = 0
        reason_counts: dict[str, int] = {}
        if mid:
            for res in results:
                if res.accepted and res.sample is not None:
                    self.store.add_sample_to_member(
                        mid, res.sample, avatar_bgr=res.avatar_bgr, replace_avatar=False
                    )
                    accepted_cnt += 1
                else:
                    reason_counts[res.reason] = reason_counts.get(res.reason, 0) + 1

        skipped = len(results) - accepted_cnt
        reason_labels = {
            "no_face": tr("facedb.reason_no_face"),
            "multiple_faces": tr("facedb.reason_multi_face"),
            "too_small": tr("facedb.reason_too_small"),
            "too_blurry": tr("facedb.reason_too_blurry"),
            "identity_mismatch": tr("facedb.reason_mismatch"),
            "read_error": tr("facedb.reason_read_error"),
        }
        details = ", ".join(
            f"{reason_labels.get(k, k)}×{v}" for k, v in reason_counts.items()
        )
        if skipped > 0:
            self.lbl_import_feedback.setText(
                tr("facedb.import_summary_skipped", ok=accepted_cnt, skip=skipped, details=details)
            )
            self.lbl_import_feedback.setStyleSheet(
                "font-size: 11px; color: #F59E0B;" if accepted_cnt == 0 else "font-size: 11px; color: #34D399;"
            )
        else:
            self.lbl_import_feedback.setText(tr("facedb.import_summary_ok", ok=accepted_cnt))
            self.lbl_import_feedback.setStyleSheet("font-size: 11px; color: #22C55E;")
        self.lbl_import_feedback.show()

        self._populate_tree(select_member_id=mid)

    def _on_import_fail(self, err: str) -> None:
        self._import_worker = None
        self.import_progress.hide()
        self.lbl_import_feedback.setText(tr("facedb.import_failed", err=err))
        self.lbl_import_feedback.setStyleSheet("font-size: 11px; color: #EF4444;")
        self.lbl_import_feedback.show()
        self._sync_right_buttons()

    def _on_use_selected_member(self) -> None:
        mem = self._current_member()
        if mem is not None and mem.sample_count > 0:
            self.activated_member_id = mem.member_id
            self.accept()

    def eventFilter(self, obj, event) -> bool:
        if obj is getattr(self, "right_card", None):
            etype = event.type()
            if etype in (QEvent.Type.DragEnter, QEvent.Type.DragMove):
                if (
                    self.drop_zone.isEnabled()
                    and _PhotoDropZone._extract_image_paths(event.mimeData())
                ):
                    self.drop_zone.set_drop_hover(True)
                    event.acceptProposedAction()
                else:
                    event.ignore()
                return True
            if etype == QEvent.Type.DragLeave:
                self.drop_zone.set_drop_hover(False)
                return True
            if etype == QEvent.Type.Drop:
                self.drop_zone.set_drop_hover(False)
                if self.drop_zone.isEnabled():
                    paths = _PhotoDropZone._extract_image_paths(event.mimeData())
                    if paths:
                        self._start_photo_import(paths)
                        event.acceptProposedAction()
                        return True
                event.ignore()
                return True
        return super().eventFilter(obj, event)

    def closeEvent(self, event) -> None:
        if self._import_worker is not None:
            self._import_worker.wait()
        super().closeEvent(event)
