"""Dark Studio QSS palette inspired by DaVinci Resolve / CapCut (#18181B / #222226)."""

DARK_STUDIO_QSS = """
QWidget {
    background-color: #18181B;
    color: #F4F4F5;
    font-family: "Segoe UI", "Microsoft JhengHei UI", "Yu Gothic UI", "Malgun Gothic", "Inter", sans-serif;
    font-size: 12px;
}

QMainWindow, QDialog {
    background-color: #18181B;
}

QFrame#TopBar, QFrame#InspectorPanel, QFrame#TimelineBar, QFrame#PanelCard {
    background-color: #222226;
    border: 1px solid #303038;
    border-radius: 6px;
}

QLabel {
    background: transparent;
    color: #F4F4F5;
}

QLabel#MutedLabel {
    color: #A1A1AA;
    font-size: 11px;
}

QLabel#ToastWarning {
    background-color: rgba(245, 158, 11, 230);
    color: #18181B;
    font-weight: 600;
    padding: 6px 12px;
    border-radius: 6px;
}

QLabel#OriginalBadge {
    background-color: rgba(59, 130, 246, 220);
    color: #FFFFFF;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 4px;
}

QPushButton {
    background-color: #2A2A30;
    color: #F4F4F5;
    border: 1px solid #3A3A44;
    border-radius: 5px;
    padding: 5px 11px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #34343C;
    border-color: #4E4E5A;
}

QPushButton:pressed {
    background-color: #202026;
}

QPushButton:checked {
    background-color: #2563EB;
    border-color: #3B82F6;
    color: #FFFFFF;
}

QPushButton:disabled {
    background-color: #202024;
    color: #63636E;
    border-color: #2A2A30;
}

QPushButton#PrimaryButton {
    background-color: #3B82F6;
    border-color: #60A5FA;
    color: #FFFFFF;
    font-weight: 600;
    padding: 6px 16px;
}

QPushButton#PrimaryButton:hover {
    background-color: #2563EB;
}

QPushButton#SuccessButton {
    background-color: #16A34A;
    border-color: #22C55E;
    color: #FFFFFF;
    font-weight: 600;
    padding: 6px 16px;
}

QPushButton#SuccessButton:hover {
    background-color: #15803D;
}

QPushButton#DangerButton {
    background-color: #B91C1C;
    border-color: #EF4444;
    color: #FFFFFF;
    font-weight: 600;
}

QPushButton#DangerButton:hover {
    background-color: #991B1B;
}

QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #18181B;
    color: #F4F4F5;
    border: 1px solid #34343C;
    border-radius: 4px;
    padding: 4px 8px;
    selection-background-color: #3B82F6;
}

QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {
    border-color: #4B4B56;
}

QComboBox QAbstractItemView {
    background-color: #222226;
    color: #F4F4F5;
    border: 1px solid #3A3A44;
    selection-background-color: #3B82F6;
}

QTabWidget::pane {
    border: 1px solid #303038;
    border-radius: 6px;
    background-color: #222226;
    top: -1px;
}

QTabBar::tab {
    background-color: #18181B;
    color: #A1A1AA;
    border: 1px solid #303038;
    border-bottom: none;
    padding: 7px 14px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    margin-right: 2px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #222226;
    color: #F4F4F5;
    border-bottom: 2px solid #3B82F6;
}

QTabBar::tab:hover:!selected {
    color: #E4E4E7;
    background-color: #202025;
}

QSlider::groove:horizontal {
    border: none;
    height: 4px;
    background: #34343C;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: #3B82F6;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #F4F4F5;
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
    background-color: #18181B;
    border: 1px solid #34343C;
    border-radius: 4px;
    text-align: center;
    color: #F4F4F5;
    font-size: 11px;
    height: 18px;
}

QProgressBar::chunk {
    background-color: #3B82F6;
    border-radius: 3px;
}

QScrollArea {
    border: none;
    background-color: #18181B;
}

QScrollBar:vertical {
    background: #18181B;
    width: 10px;
    margin: 0px;
}

QScrollBar::handle:vertical {
    background: #3A3A44;
    min-height: 24px;
    border-radius: 5px;
}

QScrollBar::handle:vertical:hover {
    background: #52525E;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QCheckBox {
    spacing: 6px;
    background: transparent;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1px solid #4E4E5A;
    background-color: #18181B;
}

QCheckBox::indicator:checked {
    background-color: #3B82F6;
    border-color: #60A5FA;
}

QGroupBox {
    border: 1px solid #303038;
    border-radius: 6px;
    margin-top: 8px;
    padding-top: 8px;
    font-weight: 600;
    color: #D4D4D8;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}

QToolTip {
    background-color: #141418;
    color: #F4F4F5;
    border: 1px solid #3B82F6;
    border-radius: 6px;
    padding: 8px 11px;
    font-family: "Segoe UI", "Microsoft JhengHei UI", "Yu Gothic UI", "Malgun Gothic", "Inter", sans-serif;
    font-size: 12px;
    max-width: 360px;
}
"""
