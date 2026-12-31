"""First-launch dark-themed AI Model Downloader dialog."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Callable

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.model_downloader import (
    DownloadCancelledError,
    ModelSpec,
    download_model_spec,
    get_models_dir,
    total_missing_size_mb,
)
from ui.i18n import tr


class ModelDownloadWorker(QThread):
    """Background worker streaming missing AI model weights from official upstream URLs."""

    model_started = Signal(int, int, str)
    file_progress = Signal(int, int, int, int)
    model_done = Signal(int, str)
    finished_ok = Signal()
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        specs: list[ModelSpec],
        models_dir: Path,
        urlopen_fn: Callable[..., object] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._specs = list(specs)
        self._models_dir = Path(models_dir)
        self._urlopen_fn = urlopen_fn
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def run(self) -> None:
        total = len(self._specs)
        for idx, spec in enumerate(self._specs):
            if self.is_cancelled():
                self.cancelled.emit()
                return
            self.model_started.emit(idx, total, spec.display_name)
            try:
                download_model_spec(
                    spec=spec,
                    models_dir=self._models_dir,
                    progress_cb=lambda dl, tot, i=idx: self.file_progress.emit(i, total, dl, tot),
                    cancel_check=self.is_cancelled,
                    urlopen_fn=self._urlopen_fn,
                )
            except DownloadCancelledError:
                self.cancelled.emit()
                return
            except Exception as exc:
                self.failed.emit(f"{spec.display_name}: {exc}")
                return
            self.model_done.emit(idx, spec.display_name)
        self.finished_ok.emit()


class ModelSetupDialog(QDialog):
    """Guides first-time users to download missing AI models directly from official sources."""

    def __init__(
        self,
        missing_specs: list[ModelSpec],
        models_dir: Path | None = None,
        urlopen_fn: Callable[..., object] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._specs = list(missing_specs)
        self._models_dir = Path(models_dir) if models_dir is not None else get_models_dir()
        self._urlopen_fn = urlopen_fn
        self._worker: ModelDownloadWorker | None = None
        self._run_specs: list[ModelSpec] = []
        self._completed_keys: set[str] = set()
        self._status_labels: dict[str, QLabel] = {}
        self._name_labels: dict[str, QLabel] = {}
        self._meta_labels: dict[str, QLabel] = {}
        self._row_statuses: dict[str, str] = {s.key: "pending" for s in self._specs}
        self._has_non_commercial = any(s.non_commercial_notice for s in self._specs)
        self._state: str = "idle"  # idle | downloading | failed | cancelled | done

        self.setModal(True)
        self.setMinimumWidth(580)
        self._build_ui()
        self.retranslate_ui()
        self._update_controls()
        self.adjustSize()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 18)
        root.setSpacing(12)
        root.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)

        self.lbl_title = QLabel()
        self.lbl_title.setWordWrap(True)
        self.lbl_title.setStyleSheet(
            "font-size: 16px; font-weight: 700; color: #F8FAFC; "
            "background: transparent; border: none; padding: 1px 0px 2px 0px;"
        )
        root.addWidget(self.lbl_title)

        self.lbl_desc = QLabel()
        self.lbl_desc.setWordWrap(True)
        self.lbl_desc.setStyleSheet(
            "color: #CBD5E1; font-size: 12px; "
            "background: transparent; border: none; padding: 1px 0px 2px 0px;"
        )
        root.addWidget(self.lbl_desc)

        # Model checklist card (objectName-scoped so child QLabels keep transparent bg)
        list_card = QFrame()
        list_card.setObjectName("ModelListCard")
        list_card.setStyleSheet(
            "QFrame#ModelListCard { background-color: #151820; border: 1px solid #293040; border-radius: 8px; }"
        )
        list_layout = QVBoxLayout(list_card)
        list_layout.setContentsMargins(14, 12, 14, 12)
        list_layout.setSpacing(10)

        for spec in self._specs:
            row = QHBoxLayout()
            row.setContentsMargins(0, 2, 0, 2)
            row.setSpacing(12)
            row.setAlignment(Qt.AlignmentFlag.AlignVCenter)

            info_col = QVBoxLayout()
            info_col.setContentsMargins(0, 0, 0, 0)
            info_col.setSpacing(4)

            lbl_name = QLabel(f"{spec.display_name}  (~{spec.approx_size_mb:.0f} MB)")
            lbl_name.setWordWrap(True)
            lbl_name.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
            lbl_name.setStyleSheet(
                "color: #F1F5F9; font-weight: 600; font-size: 12px; "
                "background: transparent; border: none; padding: 1px 0px 2px 0px;"
            )
            self._name_labels[spec.key] = lbl_name

            lbl_meta = QLabel(f"{spec.source_host}  ·  {spec.license_name}")
            lbl_meta.setWordWrap(True)
            lbl_meta.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
            lbl_meta.setStyleSheet(
                "color: #94A3B8; font-size: 11px; "
                "background: transparent; border: none; padding: 1px 0px 3px 0px;"
            )
            self._meta_labels[spec.key] = lbl_meta

            info_col.addWidget(lbl_name)
            info_col.addWidget(lbl_meta)
            row.addLayout(info_col, 1)

            lbl_status = QLabel()
            lbl_status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            lbl_status.setMinimumWidth(92)
            lbl_status.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Preferred)
            lbl_status.setStyleSheet(
                "color: #94A3B8; font-size: 11px; font-weight: 600; "
                "background: transparent; border: none; padding: 1px 0px 2px 0px;"
            )
            self._status_labels[spec.key] = lbl_status
            row.addWidget(lbl_status)

            list_layout.addLayout(row)

        root.addWidget(list_card)

        # InsightFace Non-Commercial Research License Notice
        self.notice_card = QFrame()
        self.notice_card.setObjectName("ModelNoticeCard")
        self.notice_card.setStyleSheet(
            "QFrame#ModelNoticeCard { background-color: #1E1B16; border: 1px solid #92400E; border-radius: 8px; }"
        )
        notice_layout = QVBoxLayout(self.notice_card)
        notice_layout.setContentsMargins(14, 12, 14, 12)
        notice_layout.setSpacing(6)

        self.lbl_license_title = QLabel()
        self.lbl_license_title.setWordWrap(True)
        self.lbl_license_title.setStyleSheet(
            "color: #FBBF24; font-weight: 700; font-size: 12px; "
            "background: transparent; border: none; padding: 1px 0px 2px 0px;"
        )
        notice_layout.addWidget(self.lbl_license_title)

        self.lbl_license_body = QLabel()
        self.lbl_license_body.setWordWrap(True)
        self.lbl_license_body.setStyleSheet(
            "color: #FDE68A; font-size: 11px; "
            "background: transparent; border: none; padding: 1px 0px 2px 0px;"
        )
        notice_layout.addWidget(self.lbl_license_body)

        self.chk_accept_license = QCheckBox()
        self.chk_accept_license.setStyleSheet(
            "color: #F8FAFC; font-size: 12px; font-weight: 600; background: transparent;"
        )
        self.chk_accept_license.toggled.connect(self._update_controls)
        notice_layout.addWidget(self.chk_accept_license)

        if not self._has_non_commercial:
            self.notice_card.hide()
            self.chk_accept_license.setChecked(True)
        root.addWidget(self.notice_card)

        # Progress section
        self.lbl_progress = QLabel()
        self.lbl_progress.setWordWrap(True)
        self.lbl_progress.setStyleSheet(
            "color: #CBD5E1; font-size: 12px; "
            "background: transparent; border: none; padding: 1px 0px 2px 0px;"
        )
        root.addWidget(self.lbl_progress)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        root.addWidget(self.progress_bar)

        self.lbl_error = QLabel()
        self.lbl_error.setWordWrap(True)
        self.lbl_error.setStyleSheet(
            "color: #F87171; font-size: 11px; "
            "background: transparent; border: none; padding: 1px 0px 2px 0px;"
        )
        self.lbl_error.hide()
        root.addWidget(self.lbl_error)

        # Action buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_skip = QPushButton()
        self.btn_skip.setObjectName("GhostButton")
        self.btn_skip.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_skip)

        btn_row.addStretch(1)

        self.btn_cancel = QPushButton()
        self.btn_cancel.clicked.connect(self._on_cancel_clicked)
        self.btn_cancel.hide()
        btn_row.addWidget(self.btn_cancel)

        self.btn_download = QPushButton()
        self.btn_download.setObjectName("PrimaryButton")
        self.btn_download.clicked.connect(self._on_download_clicked)
        btn_row.addWidget(self.btn_download)

        root.addLayout(btn_row)

    def _refresh_status_badges(self) -> None:
        colors = {
            "pending": "#94A3B8",
            "downloading": "#60A5FA",
            "done": "#34D399",
            "failed": "#F87171",
        }
        for key, lbl in self._status_labels.items():
            st = self._row_statuses.get(key, "pending")
            lbl.setText(tr(f"model_setup.status_{st}"))
            lbl.setStyleSheet(
                f"color: {colors.get(st, '#94A3B8')}; font-size: 11px; font-weight: 600; "
                "background: transparent; border: none; padding: 1px 0px 2px 0px;"
            )

    def retranslate_ui(self) -> None:
        self.setWindowTitle(tr("model_setup.window_title"))
        self.lbl_title.setText(tr("model_setup.heading"))
        self.lbl_desc.setText(
            tr(
                "model_setup.desc",
                count=len(self._specs),
                size_mb=total_missing_size_mb(self._specs),
                target=str(self._models_dir),
            )
        )
        self.lbl_license_title.setText(tr("model_setup.license_title"))
        self.lbl_license_body.setText(tr("model_setup.license_body"))
        self.chk_accept_license.setText(tr("model_setup.license_accept"))
        self.btn_skip.setText(tr("model_setup.btn_skip"))
        self.btn_cancel.setText(tr("model_setup.btn_cancel"))
        if self._state in {"failed", "cancelled"}:
            self.btn_download.setText(tr("model_setup.btn_retry"))
        elif self._state == "done":
            self.btn_download.setText(tr("model_setup.btn_close"))
        else:
            self.btn_download.setText(tr("model_setup.btn_download"))
        if self._state == "idle":
            self.lbl_progress.setText(tr("model_setup.ready"))
        self._refresh_status_badges()

    def _update_controls(self) -> None:
        is_running = self._state == "downloading"
        license_ok = (not self._has_non_commercial) or self.chk_accept_license.isChecked()
        self.chk_accept_license.setEnabled(not is_running and self._state != "done")
        self.btn_skip.setEnabled(not is_running)
        self.btn_cancel.setVisible(is_running)
        self.btn_cancel.setEnabled(is_running)
        if self._state == "done":
            self.btn_download.setEnabled(True)
            self.btn_download.setText(tr("model_setup.btn_close"))
            self.btn_skip.hide()
        else:
            self.btn_download.setEnabled((not is_running) and license_ok)
            self.btn_download.setText(
                tr("model_setup.btn_retry")
                if self._state in {"failed", "cancelled"}
                else tr("model_setup.btn_download")
            )

    def _remaining_specs(self) -> list[ModelSpec]:
        return [s for s in self._specs if s.key not in self._completed_keys]

    def _on_download_clicked(self) -> None:
        if self._state == "done":
            self.accept()
            return
        pending = self._remaining_specs()
        if not pending:
            self._state = "done"
            self.accept()
            return

        self._state = "downloading"
        self._run_specs = list(pending)
        self.lbl_error.hide()
        self.progress_bar.setValue(0)
        for s in pending:
            self._row_statuses[s.key] = "pending"
        self._refresh_status_badges()
        self._update_controls()

        worker = ModelDownloadWorker(
            specs=self._run_specs,
            models_dir=self._models_dir,
            urlopen_fn=self._urlopen_fn,
            parent=self,
        )
        worker.model_started.connect(self._on_model_started)
        worker.file_progress.connect(self._on_file_progress)
        worker.model_done.connect(self._on_model_done)
        worker.finished_ok.connect(self._on_finished_ok)
        worker.cancelled.connect(self._on_cancelled)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        worker.start()

    def _on_cancel_clicked(self) -> None:
        if self._worker is not None:
            self.btn_cancel.setEnabled(False)
            self.lbl_progress.setText(tr("model_setup.cancelling"))
            self._worker.request_cancel()

    def _on_model_started(self, idx: int, total: int, name: str) -> None:
        if 0 <= idx < len(self._run_specs):
            self._row_statuses[self._run_specs[idx].key] = "downloading"
            self._refresh_status_badges()
        self.lbl_progress.setText(tr("model_setup.downloading", idx=idx + 1, total=total, name=name))

    def _on_file_progress(self, idx: int, total: int, dl_bytes: int, total_bytes: int) -> None:
        if total_bytes > 0:
            file_frac = min(1.0, float(dl_bytes) / float(total_bytes))
            overall_pct = int(round(100.0 * (idx + file_frac) / float(max(1, total))))
            self.progress_bar.setValue(max(0, min(100, overall_pct)))
            dl_mb = dl_bytes / float(1024 * 1024)
            tot_mb = total_bytes / float(1024 * 1024)
            self.lbl_progress.setText(
                tr(
                    "model_setup.progress_mb",
                    idx=idx + 1,
                    total=total,
                    dl_mb=dl_mb,
                    tot_mb=tot_mb,
                    pct=overall_pct,
                )
            )
        else:
            dl_mb = dl_bytes / float(1024 * 1024)
            self.lbl_progress.setText(
                tr("model_setup.progress_unknown", idx=idx + 1, total=total, dl_mb=dl_mb)
            )

    def _on_model_done(self, idx: int, _name: str) -> None:
        if 0 <= idx < len(self._run_specs):
            done_spec = self._run_specs[idx]
            self._completed_keys.add(done_spec.key)
            self._row_statuses[done_spec.key] = "done"
            self._refresh_status_badges()

    def _on_finished_ok(self) -> None:
        self._worker = None
        self._state = "done"
        self.progress_bar.setValue(100)
        self.lbl_progress.setText(tr("model_setup.done"))
        self._update_controls()
        self.accept()

    def _on_cancelled(self) -> None:
        self._worker = None
        self._state = "cancelled"
        for s in self._remaining_specs():
            self._row_statuses[s.key] = "pending"
        self._refresh_status_badges()
        self.lbl_progress.setText(tr("model_setup.cancelled"))
        self._update_controls()

    def _on_failed(self, err: str) -> None:
        self._worker = None
        self._state = "failed"
        for s in self._remaining_specs():
            if self._row_statuses.get(s.key) == "downloading":
                self._row_statuses[s.key] = "failed"
        self._refresh_status_badges()
        self.lbl_progress.setText(tr("model_setup.failed"))
        self.lbl_error.setText(err)
        self.lbl_error.show()
        self._update_controls()

    def closeEvent(self, event) -> None:
        if self._worker is not None:
            w = self._worker
            self._worker = None
            try:
                w.request_cancel()
                w.wait(5000)
            except RuntimeError:
                pass
        super().closeEvent(event)
