"""Dark theme and stylesheet for the PyQt6 desktop application (OpenCode-inspired)."""

from __future__ import annotations

# Palette (dark operator console; body text >= 4.5:1 contrast on panels)
BG = "#0b0d10"
PANEL = "#12151a"
PANEL_ALT = "#171b22"
BORDER = "#2a313c"
TEXT = "#e8ebf0"
MUTED = "#9aa6b5"
ACCENT = "#4fd1c5"
ACCENT_DIM = "#2c7a7b"
WARN = "#f6ad55"
DANGER = "#f56565"
OK = "#68d391"
FONT_UI = "'Inter', 'Noto Sans', 'DejaVu Sans', 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', 'DejaVu Sans Mono', 'Consolas', monospace"

STYLESHEET = f"""
* {{ color: {TEXT}; font-family: {FONT_UI}; font-size: 13px; }}
QMainWindow, QWidget#root {{ background: {BG}; }}
QWidget#setupPage {{ background: {BG}; }}
QWidget {{ background: transparent; }}
QFrame#card {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px; }}
QFrame#setupCard {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 12px; }}
QFrame#setupPanel {{ background: {PANEL}; border-left: 1px solid {BORDER}; }}
QFrame#setupCard[chosen="true"] {{ border: 1px solid {ACCENT}; background: #131f21; }}
QFrame#topbar {{ background: {PANEL}; border-bottom: 1px solid {BORDER}; }}
QLabel#appTitle {{ font-size: 18px; font-weight: 700; color: {ACCENT}; }}
QLabel#heroTitle {{ font-size: 24px; font-weight: 700; color: {TEXT}; }}
QLabel#panelTitle {{ font-size: 18px; font-weight: 700; color: {TEXT}; }}
QLabel#sectionTitle {{ font-size: 14px; font-weight: 700; color: {TEXT}; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#mono {{ font-family: {FONT_MONO}; }}
QLabel#pill {{ background: {PANEL_ALT}; border: 1px solid {BORDER}; border-radius: 9px; padding: 3px 9px; color: {MUTED}; }}
QLabel#okPill {{ background: #17271f; border: 1px solid #2f6b45; border-radius: 9px; padding: 3px 9px; color: {OK}; }}
QLabel#warnPill {{ background: #2b2315; border: 1px solid #7a5a24; border-radius: 9px; padding: 3px 9px; color: {WARN}; }}
QLabel#dangerPill {{ background: #2c1717; border: 1px solid #7a2e2e; border-radius: 9px; padding: 3px 9px; color: {DANGER}; }}
QListWidget#sidebar {{ background: {PANEL}; border: none; border-right: 1px solid {BORDER}; outline: none; padding-top: 8px; }}
QListWidget#sidebar::item {{ padding: 11px 18px; color: {MUTED}; border-left: 3px solid transparent; }}
QListWidget#sidebar::item:selected {{ background: {PANEL_ALT}; color: {TEXT}; border-left: 3px solid {ACCENT}; }}
QListWidget#sidebar::item:hover {{ color: {TEXT}; }}
QPushButton {{ background: {PANEL_ALT}; border: 1px solid {BORDER}; border-radius: 7px; padding: 6px 12px; }}
QPushButton:hover {{ border-color: {ACCENT_DIM}; background: #1c222b; }}
QPushButton:pressed {{ background: #0f1318; }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton:disabled {{ color: #66717f; background: #101317; border-color: #1d232b; }}
QPushButton#primary {{ background: {ACCENT_DIM}; border-color: {ACCENT}; color: #f2fffd; font-weight: 600; }}
QPushButton#primary:hover {{ background: #348f8f; }}
QPushButton#danger {{ background: #5a1f1f; border-color: {DANGER}; color: #ffecec; font-weight: 700; }}
QPushButton#danger:hover {{ background: #7a2929; }}
QPushButton#quiet {{ background: transparent; border-color: transparent; color: {MUTED}; padding: 5px 8px; }}
QPushButton#quiet:hover {{ color: {TEXT}; border-color: {BORDER}; }}
QPushButton#setupChoice {{ text-align: left; padding: 16px 18px; border-radius: 10px; font-size: 15px; font-weight: 600; }}
QPushButton#setupChoice:checked {{ background: #132326; border: 1px solid {ACCENT}; color: {TEXT}; }}
QLineEdit, QPlainTextEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTreeWidget, QTableWidget, QListWidget {{
    background: #0e1116; border: 1px solid {BORDER}; border-radius: 6px; padding: 4px 6px;
    selection-background-color: {ACCENT_DIM}; selection-color: #ffffff;
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {ACCENT_DIM};
}}
QPlainTextEdit, QTextEdit {{ font-family: {FONT_MONO}; font-size: 12px; }}
QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {BORDER}; selection-background-color: {ACCENT_DIM}; outline: none; }}
QHeaderView::section {{ background: {PANEL_ALT}; color: {MUTED}; border: none; border-right: 1px solid {BORDER}; border-bottom: 1px solid {BORDER}; padding: 5px 8px; font-weight: 600; }}
QTableWidget, QTreeWidget {{ gridline-color: {BORDER}; }}
QTableWidget::item, QTreeWidget::item, QListWidget::item {{ padding: 3px 4px; }}
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 8px; top: -1px; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 7px 14px; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 8px; margin-top: 14px; padding: 14px 12px 12px 12px; background: {PANEL}; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 6px; color: {ACCENT}; font-weight: 700; }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 14px; margin: -5px 0; border-radius: 7px; }}
QProgressBar {{ background: #0e1116; border: 1px solid {BORDER}; border-radius: 6px; text-align: center; height: 16px; }}
QProgressBar::chunk {{ background: {ACCENT_DIM}; border-radius: 5px; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #303845; border-radius: 5px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: #465264; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: #303845; border-radius: 5px; min-width: 28px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
QSplitter::handle {{ background: transparent; width: 6px; height: 6px; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{ width: 15px; height: 15px; }}
QToolTip {{ background: {PANEL_ALT}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}
QStatusBar {{ background: {PANEL}; border-top: 1px solid {BORDER}; color: {MUTED}; }}
QMenu {{ background: {PANEL}; border: 1px solid {BORDER}; }}
QMenu::item:selected {{ background: {ACCENT_DIM}; }}
"""
