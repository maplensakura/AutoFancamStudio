"""Pro Dark Studio QSS theme with 3-tier surface hierarchy (#0E1015 / #151820 / #1C202B)."""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPolygonF
from PySide6.QtWidgets import QApplication, QProxyStyle, QStyle, QStyleFactory

DARK_STUDIO_QSS = """
QWidget {
    background-color: #0E1015;
    color: #F1F5F9;
    font-family: "Segoe UI", "Microsoft JhengHei UI", "Yu Gothic UI", "Malgun Gothic", "Inter", sans-serif;
    font-size: 12px;
}

QMainWindow, QDialog {
    background-color: #0E1015;
}

QStatusBar {
    background-color: #0E1015;
    color: #94A3B8;
    border-top: 1px solid #1E2433;
}

QMenuBar {
    background-color: #12151D;
    color: #E2E8F0;
    border-bottom: 1px solid #222836;
    padding: 2px 6px;
    spacing: 2px;
}

QMenuBar::item {
    background-color: transparent;
    color: #E2E8F0;
    padding: 4px 10px;
    border-radius: 4px;
}

QMenuBar::item:selected, QMenuBar::item:pressed {
    background-color: rgba(59, 130, 246, 0.24);
    color: #FFFFFF;
}

QMenu {
    background-color: #1A1F2B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 5px 0px;
}

QMenu::item {
    padding: 6px 26px 6px 28px;
    background-color: transparent;
    color: #E2E8F0;
}

QMenu::item:selected {
    background-color: #2563EB;
    color: #FFFFFF;
}

QMenu::item:disabled {
    color: #526075;
    background-color: transparent;
}

QMenu::separator {
    height: 1px;
    background-color: #293040;
    margin: 4px 10px;
}

QMenu::indicator {
    width: 14px;
    height: 14px;
    left: 8px;
}

QPushButton#OutputFolderButton {
    background-color: rgba(34, 197, 94, 0.16);
    border: 1px solid #4ADE80;
    color: #DCFCE7;
    border-radius: 6px;
    padding: 5px 11px;
    font-weight: 600;
}

QPushButton#OutputFolderButton:hover {
    background-color: rgba(34, 197, 94, 0.28);
    color: #FFFFFF;
}

QPushButton#StatusLinkButton {
    background-color: transparent;
    border: none;
    color: #4ADE80;
    font-size: 11px;
    font-weight: 600;
    padding: 1px 6px;
    text-decoration: underline;
}

QPushButton#StatusLinkButton:hover {
    color: #86EFAC;
}

QPushButton#VersionBadgeButton {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    color: #94A3B8;
    font-size: 11px;
    padding: 1px 8px;
}

QPushButton#VersionBadgeButton:hover {
    background-color: rgba(148, 163, 184, 0.12);
    color: #E2E8F0;
}

QPushButton#VersionBadgeButton[updateAvailable="true"] {
    background-color: rgba(37, 99, 235, 0.22);
    border: 1px solid #60A5FA;
    color: #DBEAFE;
    font-weight: 600;
}

QPushButton#VersionBadgeButton[updateAvailable="true"]:hover {
    background-color: rgba(37, 99, 235, 0.36);
    color: #FFFFFF;
}

QFrame#TopBar, QFrame#InspectorPanel, QFrame#TimelineBar, QFrame#PanelCard, QFrame#PreviewToolbar {
    background-color: #151820;
    border: 1px solid #242A38;
    border-radius: 8px;
}

QFrame#TopBarDivider {
    background-color: #293040;
    border: none;
}

QLabel {
    background: transparent;
    color: #F1F5F9;
}

QLabel#MutedLabel {
    color: #94A3B8;
    font-size: 11px;
}

QLabel#TimecodeLabel {
    font-family: "Cascadia Mono", "Consolas", "Courier New", monospace;
    font-size: 12px;
    font-weight: 600;
    color: #E2E8F0;
}

QLabel#ToastWarning {
    background-color: rgba(245, 158, 11, 232);
    color: #0E1015;
    font-weight: 600;
    padding: 6px 12px;
    border-radius: 8px;
}

QLabel#OriginalBadge {
    background-color: rgba(59, 130, 246, 215);
    color: #FFFFFF;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 5px;
}

QPushButton {
    background-color: #1E2330;
    color: #E2E8F0;
    border: 1px solid #2C3446;
    border-radius: 6px;
    padding: 5px 11px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #262D3E;
    border-color: #3E4860;
    color: #F8FAFC;
}

QPushButton:pressed {
    background-color: #171B25;
}

QPushButton:checked {
    background-color: rgba(59, 130, 246, 0.24);
    border-color: #60A5FA;
    color: #EFF6FF;
    font-weight: 600;
}

QPushButton:disabled {
    background-color: #13161E;
    color: #4B5568;
    border-color: #1E2330;
}

QPushButton#GhostButton {
    background-color: transparent;
    color: #CBD5E1;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 5px 9px;
    font-weight: 500;
}

QPushButton#GhostButton:hover {
    background-color: rgba(148, 163, 184, 0.14);
    border-color: #2E3648;
    color: #F8FAFC;
}

QPushButton#GhostButton:pressed {
    background-color: rgba(148, 163, 184, 0.22);
}

QPushButton#GhostButton:disabled {
    background-color: transparent;
    border-color: transparent;
    color: #475569;
}

QFrame#PreviewToolbar QPushButton:checked {
    background-color: rgba(59, 130, 246, 0.22);
    border: 1px solid #60A5FA;
    color: #EFF6FF;
    font-weight: 600;
}

QFrame#PreviewModeSwitch {
    background-color: #11141B;
    border: 1px solid #2C3446;
    border-radius: 6px;
}

QFrame#PreviewModeSwitch QPushButton {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    color: #94A3B8;
    padding: 3px 10px;
    font-weight: 600;
    font-size: 11.5px;
}

QFrame#PreviewModeSwitch QPushButton:hover:!checked {
    background-color: rgba(148, 163, 184, 0.14);
    color: #E2E8F0;
}

QFrame#PreviewModeSwitch QPushButton:checked {
    background-color: rgba(59, 130, 246, 0.30);
    border: 1px solid #60A5FA;
    color: #EFF6FF;
    font-weight: 700;
}

QPushButton#PrimaryButton {
    background-color: #2563EB;
    border: 1px solid #60A5FA;
    color: #FFFFFF;
    font-weight: 600;
    padding: 6px 15px;
}

QPushButton#PrimaryButton:hover {
    background-color: #3B82F6;
}

QPushButton#PrimaryButton:pressed {
    background-color: #1D4ED8;
}

QPushButton#SuccessButton {
    background-color: #16A34A;
    border: 1px solid #4ADE80;
    color: #FFFFFF;
    font-weight: 600;
    padding: 6px 15px;
}

QPushButton#SuccessButton:hover {
    background-color: #15803D;
}

QPushButton#SuccessButton:pressed {
    background-color: #166534;
}

QPushButton#DangerButton {
    background-color: #B91C1C;
    border: 1px solid #F87171;
    color: #FFFFFF;
    font-weight: 600;
}

QPushButton#DangerButton:hover {
    background-color: #991B1B;
}

QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #11141B;
    color: #F1F5F9;
    border: 1px solid #293040;
    border-radius: 6px;
    padding: 4px 8px;
    selection-background-color: #3B82F6;
}

QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {
    border-color: #3B465E;
}

QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
    border: 1px solid #3B82F6;
    background-color: #141925;
}

QComboBox::drop-down {
    border: none;
    width: 18px;
}

QComboBox QAbstractItemView {
    background-color: #1C202B;
    color: #F1F5F9;
    border: 1px solid #2E3648;
    border-radius: 6px;
    selection-background-color: #2563EB;
    outline: 0;
}

QTabWidget::pane {
    border: 1px solid #242A38;
    border-radius: 8px;
    background-color: #151820;
    top: -1px;
}

QTabBar::tab {
    background-color: transparent;
    color: #94A3B8;
    border: none;
    border-bottom: 2px solid transparent;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 6px 5px;
    margin-right: 1px;
    font-weight: 600;
    font-size: 11.5px;
}

QTabBar::tab:selected {
    background-color: rgba(59, 130, 246, 0.14);
    color: #F8FAFC;
    border-bottom: 2px solid #3B82F6;
}

QTabBar::tab:hover:!selected {
    color: #E2E8F0;
    background-color: rgba(148, 163, 184, 0.08);
}

QSlider::groove:horizontal {
    border: none;
    height: 4px;
    background: #262C3A;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2563EB, stop:1 #60A5FA);
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #F8FAFC;
    border: 2px solid #3B82F6;
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 7px;
}

QSlider::handle:horizontal:hover {
    background: #FFFFFF;
    border-color: #60A5FA;
}

QProgressBar {
    background-color: #11141B;
    border: 1px solid #293040;
    border-radius: 6px;
    text-align: center;
    color: #F1F5F9;
    font-size: 11px;
    height: 18px;
}

QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2563EB, stop:1 #60A5FA);
    border-radius: 5px;
}

QScrollArea {
    border: none;
    background-color: #151820;
}

QScrollArea > QWidget > QWidget {
    background-color: #151820;
}

QScrollBar:vertical {
    background: transparent;
    width: 6px;
    margin: 2px 0;
}

QScrollBar::handle:vertical {
    background: #333B4D;
    min-height: 28px;
    border-radius: 3px;
}

QScrollBar::handle:vertical:hover {
    background: #4E5A74;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    height: 0px;
    background: transparent;
}

QScrollBar:horizontal {
    background: transparent;
    height: 6px;
    margin: 0 2px;
}

QScrollBar::handle:horizontal {
    background: #333B4D;
    min-width: 28px;
    border-radius: 3px;
}

QScrollBar::handle:horizontal:hover {
    background: #4E5A74;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    width: 0px;
    background: transparent;
}

QCheckBox {
    spacing: 6px;
    background: transparent;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid #3E4860;
    background-color: #11141B;
}

QCheckBox::indicator:hover {
    border-color: #60A5FA;
}

QCheckBox::indicator:checked {
    background-color: #3B82F6;
    border-color: #60A5FA;
}

QGroupBox {
    background-color: #1C202B;
    border: 1px solid #293040;
    border-radius: 8px;
    margin-top: 10px;
    padding: 10px 6px 6px 6px;
    font-weight: 600;
    color: #CBD5E1;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 5px;
    background-color: #151820;
    color: #E2E8F0;
    border-radius: 3px;
}

QToolTip {
    background-color: #11141B;
    color: #F1F5F9;
    border: 1px solid #3B82F6;
    border-radius: 8px;
    padding: 8px 11px;
    font-family: "Segoe UI", "Microsoft JhengHei UI", "Yu Gothic UI", "Malgun Gothic", "Inter", sans-serif;
    font-size: 12px;
    max-width: 360px;
}
"""


class DarkStudioProxyStyle(QProxyStyle):
    """Lightweight Fusion proxy style rendering crisp silver-white SpinBox arrows."""

    def __init__(self, base_style: str = "Fusion") -> None:
        style = QStyleFactory.create(base_style)
        super().__init__(style if style is not None else base_style)

    def drawPrimitive(self, element, option, painter: QPainter, widget=None) -> None:
        if element in (
            QStyle.PrimitiveElement.PE_IndicatorSpinUp,
            QStyle.PrimitiveElement.PE_IndicatorSpinDown,
        ):
            self._draw_spin_arrow(
                painter,
                option,
                is_up=(element == QStyle.PrimitiveElement.PE_IndicatorSpinUp),
            )
            return
        super().drawPrimitive(element, option, painter, widget)

    @staticmethod
    def _draw_spin_arrow(painter: QPainter, option, is_up: bool) -> None:
        rect = option.rect
        if rect.width() <= 0 or rect.height() <= 0:
            return
        enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        pressed = bool(option.state & QStyle.StateFlag.State_Sunken)

        if not enabled:
            bg_color = QColor("#13161E")
            arrow_color = QColor("#4B5568")
        elif pressed:
            bg_color = QColor(59, 130, 246, 92)
            arrow_color = QColor("#FFFFFF")
        elif hovered:
            bg_color = QColor("#2B3448")
            arrow_color = QColor("#FFFFFF")
        else:
            bg_color = QColor("#1A202D")
            arrow_color = QColor("#CBD5E1")

        cx = rect.x() + rect.width() * 0.5
        cy = rect.y() + rect.height() * 0.5
        half_w = min(3.4, max(2.2, rect.width() * 0.24))
        half_h = min(2.1, max(1.5, rect.height() * 0.22))

        if is_up:
            poly = QPolygonF(
                [
                    QPointF(cx, cy - half_h),
                    QPointF(cx + half_w, cy + half_h),
                    QPointF(cx - half_w, cy + half_h),
                ]
            )
        else:
            poly = QPolygonF(
                [
                    QPointF(cx - half_w, cy - half_h),
                    QPointF(cx + half_w, cy - half_h),
                    QPointF(cx, cy + half_h),
                ]
            )

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg_color)
        painter.drawRoundedRect(rect.adjusted(1, 0, -1, 0), 2.5, 2.5)
        painter.setBrush(arrow_color)
        painter.drawPolygon(poly)
        painter.restore()


def apply_dark_theme(app: QApplication) -> None:
    """Apply DarkStudioProxyStyle (Fusion) and Pro Dark Studio QSS app-wide."""
    app.setStyle(DarkStudioProxyStyle("Fusion"))
    app.setStyleSheet(DARK_STUDIO_QSS)

