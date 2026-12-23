"""In-app Spotlight Guided Tour overlay for AutoFancam Studio."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Callable, Sequence

from PySide6.QtCore import QEvent, QPoint, QRect, QRectF, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ui.i18n import tr

_SETTINGS_ORG = "AutoFancamStudio"
_SETTINGS_APP = "AutoFancamStudio"
TUTORIAL_SEEN_KEY = "ui/tutorial_seen"


def get_tutorial_settings() -> QSettings:
    """Return shared QSettings instance for tutorial persistence."""
    return QSettings(_SETTINGS_ORG, _SETTINGS_APP)


def is_tutorial_seen(settings: QSettings | None = None) -> bool:
    """Return True if the user has already completed or skipped the guided tour."""
    try:
        st = settings if settings is not None else get_tutorial_settings()
        raw = st.value(TUTORIAL_SEEN_KEY, False)
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            return raw.strip().lower() in ("1", "true", "yes")
        return bool(raw)
    except Exception:
        return False


def set_tutorial_seen(seen: bool, settings: QSettings | None = None) -> None:
    """Persist tutorial seen flag to QSettings."""
    try:
        st = settings if settings is not None else get_tutorial_settings()
        st.setValue(TUTORIAL_SEEN_KEY, bool(seen))
        st.sync()
    except Exception:
        pass


def should_suppress_auto_tutorial(argv: Sequence[str] | None = None) -> bool:
    """Return True in automated/headless runs where first-launch tour must stay hidden."""
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return True
    args = list(sys.argv[1:] if argv is None else argv)
    for arg in args:
        if arg in ("--smoke-test", "--self-test") or arg.startswith("--test-"):
            return True
    return False


@dataclass(frozen=True)
class TutorialStep:
    """Single step specification for the Spotlight Guided Tour."""

    title_key: str
    body_key: str
    target_getter: Callable[[], QWidget | None]
    inspector_tab_idx: int | None = None
    padding: int = 8


class TutorialOverlay(QWidget):
    """Translucent spotlight overlay with floating dark-mode step card."""

    finished = Signal()
    skipped = Signal()
    closed = Signal(bool)  # True when completed, False when skipped

    _CARD_WIDTH = 368
    _CARD_MARGIN = 16
    _SPOTLIGHT_RADIUS = 10.0

    def __init__(
        self,
        parent: QWidget,
        steps: list[TutorialStep],
        tab_getter: Callable[[], int] | None = None,
        tab_setter: Callable[[int], None] | None = None,
        settings: QSettings | None = None,
    ) -> None:
        super().__init__(parent)
        self._steps: list[TutorialStep] = list(steps)
        self._tab_getter = tab_getter
        self._tab_setter = tab_setter
        self._settings = settings
        self._step_idx: int = 0
        self._active: bool = False
        self._persist_on_close: bool = True
        self._saved_tab_idx: int | None = None
        self._spotlight_rect: QRect | None = None

        self.setObjectName("TutorialOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.hide()

        self._build_card()
        self.retranslate_ui()

    def _build_card(self) -> None:
        self.card = QFrame(self)
        self.card.setObjectName("TutorialCard")
        self.card.setFixedWidth(self._CARD_WIDTH)
        self.card.setStyleSheet(
            "QFrame#TutorialCard {"
            "  background-color: #1C202B;"
            "  border: 1px solid #3B82F6;"
            "  border-radius: 12px;"
            "}"
            "QLabel#TutorialStepBadge {"
            "  background-color: #151820;"
            "  color: #60A5FA;"
            "  border: 1px solid #293040;"
            "  border-radius: 6px;"
            "  padding: 2px 8px;"
            "  font-size: 11px;"
            "  font-weight: 700;"
            "}"
            "QLabel#TutorialTitle {"
            "  color: #F8FAFC;"
            "  font-size: 15px;"
            "  font-weight: 700;"
            "}"
            "QLabel#TutorialBody {"
            "  color: #CBD5E1;"
            "  font-size: 12px;"
            "  line-height: 1.45;"
            "}"
        )

        lay = QVBoxLayout(self.card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(8)
        self.lbl_title = QLabel()
        self.lbl_title.setObjectName("TutorialTitle")
        self.lbl_title.setWordWrap(True)
        hdr.addWidget(self.lbl_title, 1)

        self.lbl_step_badge = QLabel()
        self.lbl_step_badge.setObjectName("TutorialStepBadge")
        self.lbl_step_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hdr.addWidget(self.lbl_step_badge, 0, Qt.AlignmentFlag.AlignTop)
        lay.addLayout(hdr)

        self.lbl_body = QLabel()
        self.lbl_body.setObjectName("TutorialBody")
        self.lbl_body.setWordWrap(True)
        lay.addWidget(self.lbl_body)

        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet("background-color: #293040;")
        lay.addWidget(sep)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 2, 0, 0)
        btn_row.setSpacing(8)

        self.btn_skip = QPushButton()
        self.btn_skip.setObjectName("GhostButton")
        self.btn_skip.clicked.connect(self.skip)
        btn_row.addWidget(self.btn_skip)

        btn_row.addStretch(1)

        self.btn_prev = QPushButton()
        self.btn_prev.setObjectName("GhostButton")
        self.btn_prev.clicked.connect(self.prev_step)
        btn_row.addWidget(self.btn_prev)

        self.btn_next = QPushButton()
        self.btn_next.setObjectName("PrimaryButton")
        self.btn_next.clicked.connect(self.next_step)
        btn_row.addWidget(self.btn_next)

        lay.addLayout(btn_row)

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def current_step_index(self) -> int:
        return self._step_idx

    @property
    def total_steps(self) -> int:
        return len(self._steps)

    def start(self, persist_on_close: bool = True) -> None:
        """Show the spotlight tour starting at step 0."""
        if not self._steps or self.parentWidget() is None:
            return
        if not self._active and self._tab_getter is not None:
            try:
                self._saved_tab_idx = int(self._tab_getter())
            except Exception:
                self._saved_tab_idx = None

        self._persist_on_close = bool(persist_on_close)
        self._active = True
        self._step_idx = 0

        parent = self.parentWidget()
        assert parent is not None
        parent.installEventFilter(self)
        self.setGeometry(parent.rect())
        self.show()
        self.raise_()
        self.setFocus(Qt.FocusReason.OtherFocusReason)
        self.go_to_step(0)

    def go_to_step(self, index: int) -> None:
        """Jump to a specific 0-based tutorial step and update spotlight + card."""
        if not self._steps:
            return
        clamped = max(0, min(len(self._steps) - 1, int(index)))
        self._step_idx = clamped
        step = self._steps[clamped]

        if step.inspector_tab_idx is not None and self._tab_setter is not None:
            try:
                self._tab_setter(step.inspector_tab_idx)
            except Exception:
                pass

        self._refresh_card_content()
        self._reposition()
        if self._active:
            QTimer.singleShot(0, self._reposition)

    def next_step(self) -> None:
        """Advance to the next step, or complete and close on the final step."""
        if not self._active:
            return
        if self._step_idx + 1 >= len(self._steps):
            self.finish()
        else:
            self.go_to_step(self._step_idx + 1)

    def prev_step(self) -> None:
        """Return to the previous step if available."""
        if not self._active or self._step_idx <= 0:
            return
        self.go_to_step(self._step_idx - 1)

    def skip(self) -> None:
        """Dismiss the tour immediately and restore previous inspector tab."""
        if not self._active:
            return
        self._close_overlay(completed=False)

    def finish(self) -> None:
        """Complete the tour and restore previous inspector tab."""
        if not self._active:
            return
        self._close_overlay(completed=True)

    def _close_overlay(self, completed: bool) -> None:
        self._active = False
        parent = self.parentWidget()
        if parent is not None:
            parent.removeEventFilter(self)
        self.hide()

        if self._saved_tab_idx is not None and self._tab_setter is not None:
            saved_idx = self._saved_tab_idx
            self._saved_tab_idx = None
            try:
                self._tab_setter(saved_idx)
            except Exception:
                pass
        else:
            self._saved_tab_idx = None

        if self._persist_on_close:
            set_tutorial_seen(True, settings=self._settings)

        if completed:
            self.finished.emit()
        else:
            self.skipped.emit()
        self.closed.emit(completed)

    def retranslate_ui(self) -> None:
        """Refresh localized text on buttons and active step card."""
        self.btn_skip.setText(tr("tutorial.btn_skip"))
        self.btn_prev.setText(tr("tutorial.btn_prev"))
        self._refresh_card_content()
        if self._active:
            self._reposition()

    def _refresh_card_content(self) -> None:
        if not self._steps:
            return
        step = self._steps[self._step_idx]
        total = len(self._steps)
        is_last = self._step_idx >= total - 1

        self.lbl_step_badge.setText(
            tr("tutorial.step_counter", cur=self._step_idx + 1, total=total)
        )
        self.lbl_title.setText(tr(step.title_key))
        self.lbl_body.setText(tr(step.body_key))
        self.btn_prev.setVisible(self._step_idx > 0)
        self.btn_next.setText(
            tr("tutorial.btn_done") if is_last else tr("tutorial.btn_next")
        )
        self.card.adjustSize()

    def _compute_target_rect(self) -> QRect | None:
        if not self._steps or self.parentWidget() is None:
            return None
        step = self._steps[self._step_idx]
        target = step.target_getter()
        if target is None or not target.isVisible():
            return None
        parent = self.parentWidget()
        assert parent is not None
        top_left = target.mapTo(parent, QPoint(0, 0))
        rect = QRect(top_left, target.size())
        pad = max(0, int(step.padding))
        rect = rect.adjusted(-pad, -pad, pad, pad)
        bounds = self.rect().adjusted(4, 4, -4, -4)
        return rect.intersected(bounds) if rect.intersects(bounds) else None

    def _reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        if self.size() != parent.size():
            self.setGeometry(parent.rect())

        self._spotlight_rect = self._compute_target_rect()
        self.card.adjustSize()
        cw = self.card.width()
        ch = self.card.height()
        margin = self._CARD_MARGIN
        vw = max(cw + margin * 2, self.width())
        vh = max(ch + margin * 2, self.height())

        if self._spotlight_rect is None:
            cx = max(margin, (vw - cw) // 2)
            cy = max(margin, (vh - ch) // 2)
            self.card.move(cx, cy)
            self.update()
            return

        spot = self._spotlight_rect
        gap = 14
        candidates: list[tuple[int, int]] = [
            # Below spotlight
            (spot.left(), spot.bottom() + gap),
            # Left of spotlight (ideal for right-hand Inspector)
            (spot.left() - cw - gap, spot.top() + max(0, (spot.height() - ch) // 3)),
            # Above spotlight (ideal for bottom Timeline)
            (spot.center().x() - cw // 2, spot.top() - ch - gap),
            # Right of spotlight
            (spot.right() + gap, spot.top()),
        ]

        chosen: tuple[int, int] | None = None
        for cand_x, cand_y in candidates:
            clamped_x = max(margin, min(vw - cw - margin, cand_x))
            clamped_y = max(margin, min(vh - ch - margin, cand_y))
            card_rect = QRect(clamped_x, clamped_y, cw, ch)
            if not card_rect.intersects(spot.adjusted(-4, -4, 4, 4)):
                chosen = (clamped_x, clamped_y)
                break

        if chosen is None:
            # Fallback: center on the side with largest free area
            cx = max(margin, min(vw - cw - margin, (vw - cw) // 2))
            cy = max(margin, min(vh - ch - margin, (vh - ch) // 2))
            chosen = (cx, cy)

        self.card.move(chosen[0], chosen[1])
        self.update()

    def eventFilter(self, watched, event) -> bool:
        if watched is self.parentWidget() and self._active:
            if event.type() in (QEvent.Type.Resize, QEvent.Type.LayoutRequest):
                self._reposition()
        return super().eventFilter(watched, event)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        full_path = QPainterPath()
        full_path.addRect(QRectF(self.rect()))

        if self._spotlight_rect is not None and not self._spotlight_rect.isEmpty():
            hole_rect = QRectF(self._spotlight_rect)
            hole_path = QPainterPath()
            hole_path.addRoundedRect(
                hole_rect, self._SPOTLIGHT_RADIUS, self._SPOTLIGHT_RADIUS
            )
            mask_path = full_path.subtracted(hole_path)
            p.fillPath(mask_path, QColor(10, 12, 18, 184))

            # Soft outer glow + crisp highlight border around spotlight
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(59, 130, 246, 80), 6.0))
            p.drawRoundedRect(
                hole_rect.adjusted(-1.0, -1.0, 1.0, 1.0),
                self._SPOTLIGHT_RADIUS + 1.0,
                self._SPOTLIGHT_RADIUS + 1.0,
            )
            p.setPen(QPen(QColor(96, 165, 250, 225), 2.0))
            p.drawRoundedRect(
                hole_rect, self._SPOTLIGHT_RADIUS, self._SPOTLIGHT_RADIUS
            )
        else:
            p.fillPath(full_path, QColor(10, 12, 18, 184))

    def mousePressEvent(self, event) -> None:
        # Absorb clicks outside the floating card so underlying controls aren't triggered
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if not self._active:
            super().keyPressEvent(event)
            return
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.skip()
            event.accept()
            return
        if key == Qt.Key.Key_Left:
            self.prev_step()
            event.accept()
            return
        if key in (Qt.Key.Key_Right, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.next_step()
            event.accept()
            return
        event.accept()
