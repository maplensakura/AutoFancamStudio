"""Lightweight, dark NLE-style PySide6 splash screen for AutoFancam Studio."""

from __future__ import annotations

from pathlib import Path
import sys

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QGuiApplication,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

try:
    from core.paths import APP_NAME, APP_VERSION
except Exception:
    APP_NAME = "AutoFancam Studio"
    APP_VERSION = "1.0.0"

_CARD_WIDTH = 520
_CARD_HEIGHT = 300
_SHADOW_MARGIN = 12
_CARD_RADIUS = 14.0
_ICON_SIZE = 74
_ICON_BOX_SIZE = 92


def resolve_splash_icon_path(explicit_path: str | Path | None = None) -> Path | None:
    """Resolve app_icon.ico across dev and PyInstaller frozen (sys._MEIPASS) layouts."""
    if explicit_path is not None:
        candidate = Path(explicit_path)
        if candidate.is_file():
            return candidate

    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "assets" / "app_icon.ico")
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "assets" / "app_icon.ico")
        candidates.append(exe_dir / "_internal" / "assets" / "app_icon.ico")
    candidates.append(Path(__file__).resolve().parent.parent / "assets" / "app_icon.ico")

    for path in candidates:
        if path.is_file():
            return path
    return None


class _SplashCard(QWidget):
    """Custom-painted dark rounded card with subtle ambient glow and top accent strip."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(_CARD_WIDTH, _CARD_HEIGHT)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        card_path = QPainterPath()
        card_path.addRoundedRect(rect, _CARD_RADIUS, _CARD_RADIUS)

        painter.save()
        painter.setClipPath(card_path)

        # Base dark NLE surface gradient
        bg = QLinearGradient(0.0, 0.0, float(self.width()), float(self.height()))
        bg.setColorAt(0.0, QColor("#0E1525"))
        bg.setColorAt(0.52, QColor("#101727"))
        bg.setColorAt(1.0, QColor("#0B0F1A"))
        painter.fillPath(card_path, bg)

        # Subtle cool ambient glow (top-left blue)
        blue_glow = QRadialGradient(self.width() * 0.22, self.height() * 0.30, self.width() * 0.55)
        blue_glow.setColorAt(0.0, QColor(59, 130, 246, 52))
        blue_glow.setColorAt(1.0, QColor(59, 130, 246, 0))
        painter.fillRect(rect, blue_glow)

        # Subtle accent glow (top-right violet/magenta)
        violet_glow = QRadialGradient(self.width() * 0.84, self.height() * 0.16, self.width() * 0.52)
        violet_glow.setColorAt(0.0, QColor(139, 92, 246, 54))
        violet_glow.setColorAt(0.55, QColor(236, 72, 153, 18))
        violet_glow.setColorAt(1.0, QColor(139, 92, 246, 0))
        painter.fillRect(rect, violet_glow)

        # Recessed bottom footer strip
        footer_top = float(self.height() - 62)
        painter.fillRect(QRectF(0.0, footer_top, float(self.width()), 62.0), QColor(6, 9, 16, 135))
        painter.setPen(QPen(QColor(148, 163, 184, 30), 1.0))
        painter.drawLine(24, int(footer_top), self.width() - 24, int(footer_top))

        # Top 3px brand accent gradient line
        accent = QLinearGradient(0.0, 0.0, float(self.width()), 0.0)
        accent.setColorAt(0.0, QColor("#3B82F6"))
        accent.setColorAt(0.52, QColor("#8B5CF6"))
        accent.setColorAt(1.0, QColor("#EC4899"))
        painter.fillRect(QRectF(0.0, 0.0, float(self.width()), 3.5), accent)

        painter.restore()

        # Crisp outer border
        painter.setPen(QPen(QColor(148, 163, 184, 48), 1.0))
        painter.drawPath(card_path)
        painter.end()


class _IconBadge(QWidget):
    """Subtle rounded icon container matching modern dark studio splash screens."""

    def __init__(self, icon_path: Path | None, dpr: float = 1.0, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(_ICON_BOX_SIZE, _ICON_BOX_SIZE)
        self._icon_path = icon_path
        self._icon = QIcon(str(icon_path)) if icon_path is not None else QIcon()
        self._dpr = max(1.0, float(dpr))

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 18.0, 18.0)

        painter.fillPath(path, QColor(12, 18, 30, 190))
        painter.setPen(QPen(QColor(148, 163, 184, 46), 1.0))
        painter.drawPath(path)

        if not self._icon.isNull():
            dpr = max(self._dpr, float(self.devicePixelRatioF()))
            pm = self._icon.pixmap(QSize(_ICON_SIZE, _ICON_SIZE), dpr)
            if not pm.isNull():
                x = (self.width() - _ICON_SIZE) / 2.0
                y = (self.height() - _ICON_SIZE) / 2.0
                painter.drawPixmap(QRectF(x, y, float(_ICON_SIZE), float(_ICON_SIZE)), pm, QRectF(pm.rect()))
        painter.end()


class SplashScreen(QWidget):
    """Frameless, topmost, translucent dark NLE splash screen with smooth progress updates."""

    def __init__(
        self,
        app_name: str = APP_NAME,
        app_version: str = APP_VERSION,
        icon_path: str | Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.SplashScreen
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, False)
        self.setFixedSize(_CARD_WIDTH + _SHADOW_MARGIN * 2, _CARD_HEIGHT + _SHADOW_MARGIN * 2)
        self.setWindowOpacity(1.0)
        self.setWindowTitle(app_name)

        self._fade_anim: QPropertyAnimation | None = None
        self._closing = False
        self._percent = 0

        resolved_icon = resolve_splash_icon_path(icon_path)
        if resolved_icon is not None:
            self.setWindowIcon(QIcon(str(resolved_icon)))

        screen = self._target_screen()
        dpr = float(screen.devicePixelRatio()) if screen is not None else 1.0

        outer = QVBoxLayout(self)
        outer.setContentsMargins(_SHADOW_MARGIN, _SHADOW_MARGIN, _SHADOW_MARGIN, _SHADOW_MARGIN)
        outer.setSpacing(0)

        self._card = _SplashCard(self)
        shadow = QGraphicsDropShadowEffect(self._card)
        shadow.setBlurRadius(22)
        shadow.setOffset(0, 6)
        shadow.setColor(QColor(0, 0, 0, 145))
        self._card.setGraphicsEffect(shadow)
        outer.addWidget(self._card)

        card_layout = QVBoxLayout(self._card)
        card_layout.setContentsMargins(32, 34, 32, 16)
        card_layout.setSpacing(0)

        # Center hero row (Icon + Title / Version / Tagline)
        hero_row = QHBoxLayout()
        hero_row.setSpacing(24)
        hero_row.setContentsMargins(4, 16, 4, 24)

        self._icon_badge = _IconBadge(resolved_icon, dpr=dpr, parent=self._card)
        hero_row.addWidget(self._icon_badge, 0, Qt.AlignmentFlag.AlignVCenter)

        text_col = QVBoxLayout()
        text_col.setSpacing(6)
        text_col.setContentsMargins(0, 0, 0, 0)

        self._title_label = QLabel(app_name, self._card)
        title_font = QFont("Segoe UI")
        title_font.setPixelSize(28)
        title_font.setWeight(QFont.Weight.Bold)
        self._title_label.setFont(title_font)
        self._title_label.setStyleSheet("color: #F8FAFC; background: transparent;")
        text_col.addWidget(self._title_label)

        version_row = QHBoxLayout()
        version_row.setContentsMargins(0, 2, 0, 4)
        version_row.setSpacing(8)
        self._version_label = QLabel(f"v{app_version}", self._card)
        ver_font = QFont("Segoe UI")
        ver_font.setPixelSize(11)
        ver_font.setWeight(QFont.Weight.DemiBold)
        self._version_label.setFont(ver_font)
        self._version_label.setStyleSheet(
            "color: #BFDBFE;"
            "background-color: rgba(59, 130, 246, 0.20);"
            "border: 1px solid rgba(96, 165, 250, 0.45);"
            "border-radius: 9px;"
            "padding: 2px 10px;"
        )
        version_row.addWidget(self._version_label, 0, Qt.AlignmentFlag.AlignLeft)
        version_row.addStretch(1)
        text_col.addLayout(version_row)

        self._subtitle_label = QLabel("AI Concert & Stage Fancam Workstation", self._card)
        sub_font = QFont("Segoe UI")
        sub_font.setPixelSize(13)
        sub_font.setWeight(QFont.Weight.Normal)
        self._subtitle_label.setFont(sub_font)
        self._subtitle_label.setStyleSheet("color: #CBD5E1; background: transparent;")
        text_col.addWidget(self._subtitle_label)

        self._features_label = QLabel("Dual-Lock AI Tracking  ·  HDR→SDR  ·  33³ LUT  ·  GPU Export", self._card)
        feat_font = QFont("Segoe UI")
        feat_font.setPixelSize(10)
        self._features_label.setFont(feat_font)
        self._features_label.setStyleSheet("color: #64748B; background: transparent;")
        text_col.addWidget(self._features_label)

        hero_row.addLayout(text_col, 1)
        card_layout.addLayout(hero_row)
        card_layout.addStretch(1)

        # Bottom status row + slim rounded progress bar
        status_row = QHBoxLayout()
        status_row.setContentsMargins(0, 0, 0, 7)
        status_row.setSpacing(12)

        self._status_label = QLabel("Starting...", self._card)
        status_font = QFont("Segoe UI")
        status_font.setPixelSize(11)
        self._status_label.setFont(status_font)
        self._status_label.setStyleSheet("color: #CBD5E1; background: transparent;")
        status_row.addWidget(self._status_label, 1)

        self._percent_label = QLabel("0%", self._card)
        pct_font = QFont("Segoe UI")
        pct_font.setPixelSize(11)
        pct_font.setWeight(QFont.Weight.DemiBold)
        self._percent_label.setFont(pct_font)
        self._percent_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._percent_label.setMinimumWidth(36)
        self._percent_label.setStyleSheet("color: #93C5FD; background: transparent;")
        status_row.addWidget(self._percent_label, 0)

        card_layout.addLayout(status_row)

        self._progress_bar = QProgressBar(self._card)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setFixedHeight(6)
        self._progress_bar.setStyleSheet(
            "QProgressBar {"
            "  background-color: rgba(255, 255, 255, 0.09);"
            "  border: none;"
            "  border-radius: 3px;"
            "}"
            "QProgressBar::chunk {"
            "  border-radius: 3px;"
            "  background: qlineargradient(x1:0, y1:0, x2:1, y2:0,"
            "    stop:0 #3B82F6, stop:0.55 #8B5CF6, stop:1 #EC4899);"
            "}"
        )
        card_layout.addWidget(self._progress_bar)

        self.center_on_screen()

    @staticmethod
    def _target_screen():
        screen = QGuiApplication.screenAt(QCursor.pos())
        if screen is None:
            screen = QGuiApplication.primaryScreen()
        return screen

    def center_on_screen(self) -> None:
        """Center the splash window on the active monitor's available geometry."""
        screen = self._target_screen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + (geo.height() - self.height()) // 2
        self.move(x, y)

    def set_progress(self, percent: int, message: str = "") -> None:
        """Update progress bar value (0-100) and status message, keeping UI responsive."""
        clamped = max(0, min(100, int(percent)))
        self._percent = clamped
        self._progress_bar.setValue(clamped)
        self._percent_label.setText(f"{clamped}%")
        if message:
            self._status_label.setText(str(message))
        app = QApplication.instance()
        if app is not None:
            app.processEvents()

    def finish(self, target_window: QWidget | None = None, fade_ms: int = 180) -> None:
        """Fade out and close the splash screen smoothly, bringing target_window to focus."""
        if self._closing:
            return
        self._closing = True

        def _finalize() -> None:
            self._fade_anim = None
            self.hide()
            self.close()
            if target_window is not None:
                try:
                    target_window.raise_()
                    target_window.activateWindow()
                except RuntimeError:
                    pass

        if target_window is not None:
            try:
                target_window.raise_()
                target_window.activateWindow()
            except RuntimeError:
                pass

        if fade_ms <= 0 or not self.isVisible():
            _finalize()
            return

        anim = QPropertyAnimation(self, b"windowOpacity", self)
        anim.setDuration(int(fade_ms))
        anim.setStartValue(float(self.windowOpacity()))
        anim.setEndValue(0.0)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.finished.connect(_finalize)
        self._fade_anim = anim
        anim.start()
