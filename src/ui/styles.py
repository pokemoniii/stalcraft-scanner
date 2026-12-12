"""Современная тёмная тема оформления (QSS) для STALCRAFT SCANNER."""

DARK_THEME_QSS = """
QMainWindow, QWidget {
    background-color: #11141a;
    color: #e4e9f2;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}

QFrame#Sidebar {
    background-color: #161b23;
    border-right: 1px solid #252d3b;
}

QFrame#Card {
    background-color: #1b222d;
    border: 1px solid #283243;
    border-radius: 10px;
}

QLabel#AppTitle {
    font-size: 18px;
    font-weight: 700;
    color: #f3f6fc;
    letter-spacing: 0.6px;
}

QLabel#AppSubtitle {
    font-size: 11px;
    color: #8b98ad;
}

QLabel#SectionTitle {
    font-size: 12px;
    font-weight: 600;
    color: #93a4be;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

QLabel#StatValue {
    font-size: 22px;
    font-weight: 700;
    color: #f4f7fc;
}

QLabel#StatLabel {
    font-size: 11px;
    color: #8c9ab0;
}

QLabel#PreviewArea {
    background-color: #0b0e13;
    border: 1px solid #252e3d;
    border-radius: 10px;
    color: #6d7b91;
    font-size: 14px;
}

QPushButton {
    background-color: #242e3e;
    color: #e8eef8;
    border: 1px solid #334157;
    border-radius: 8px;
    padding: 8px 14px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #2d3a4f;
    border-color: #465875;
}

QPushButton:disabled {
    background-color: #1b212c;
    color: #5d6a7e;
    border-color: #252d3a;
}

QPushButton#StartButton {
    background-color: #1f8a5b;
    border: 1px solid #28a970;
    color: #ffffff;
}

QPushButton#StartButton:hover {
    background-color: #25a16b;
}

QPushButton#StartButton:disabled {
    background-color: #1a3b2e;
    border-color: #214a39;
    color: #7ca390;
}

QPushButton#StopButton {
    background-color: #b83b47;
    border: 1px solid #d44a57;
    color: #ffffff;
}

QPushButton#StopButton:hover {
    background-color: #cf4452;
}

QPushButton#StopButton:disabled {
    background-color: #3d1e23;
    border-color: #4d252b;
    color: #8e676c;
}

QComboBox, QSpinBox, QLineEdit {
    background-color: #121720;
    color: #e5ebf5;
    border: 1px solid #2e394c;
    border-radius: 6px;
    padding: 5px 8px;
}

QComboBox:hover, QSpinBox:hover, QLineEdit:hover, QLineEdit:focus {
    border-color: #4a5e7d;
}

QTableWidget {
    background-color: #121720;
    alternate-background-color: #171d28;
    color: #e5ebf5;
    gridline-color: #252f40;
    border: 1px solid #283243;
    border-radius: 8px;
}

QHeaderView::section {
    background-color: #1b222d;
    color: #9eb0c9;
    border: none;
    border-bottom: 1px solid #2c374a;
    padding: 6px 8px;
    font-weight: 600;
}

QTabWidget::pane {
    border: 1px solid #283243;
    border-radius: 8px;
    background-color: #161b23;
    padding: 10px;
}

QTabBar::tab {
    background-color: #1b222d;
    color: #93a4be;
    border: 1px solid #283243;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 8px 14px;
    margin-right: 4px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #242f40;
    color: #f3f6fc;
    border-color: #3d8bfd;
}

QListWidget, QTextEdit {
    background-color: #121720;
    color: #e5ebf5;
    border: 1px solid #283243;
    border-radius: 8px;
    padding: 6px;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QCheckBox {
    spacing: 8px;
    color: #d7e0ee;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #41506a;
    background-color: #121720;
}

QCheckBox::indicator:checked {
    background-color: #2b7fff;
    border-color: #4a93ff;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #283244;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #3d8bfd;
    border: 1px solid #6ea8fe;
    width: 16px;
    height: 16px;
    margin: -5px 0;
    border-radius: 8px;
}

QSlider::sub-page:horizontal {
    background: #2b7fff;
    border-radius: 3px;
}

QStatusBar {
    background-color: #141922;
    color: #96a4ba;
    border-top: 1px solid #242d3b;
}
"""
