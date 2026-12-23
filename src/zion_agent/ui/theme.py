"""Colours, type sizes and the stylesheet of the desktop application.

The surfaces are neutral greys, because the screens are mostly camera pictures and a tinted frame
changes how their colours look. Colour carries meaning only: green is fine, amber needs attention,
red is stopped or failed, blue is keyboard focus. The main action is the darkest or lightest thing.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

LIGHT = {
    "BG": "#f4f4f3",
    "PANEL": "#ffffff",
    "PANEL_ALT": "#ebebe9",
    "BORDER": "#d2d2cf",
    "TEXT": "#1c1c1b",
    "MUTED": "#5c5c59",
    "FOCUS": "#1d5fd1",
    "WARN": "#8a5200",
    "DANGER": "#b3261e",
    "DANGER_HOVER": "#8f1d17",
    "OK": "#1f6e3a",
    "WELL": "#dededb",  # behind a picture
}
DARK = {
    "BG": "#1a1a19",
    "PANEL": "#222221",
    "PANEL_ALT": "#30302e",
    "BORDER": "#454542",
    "TEXT": "#eeeeec",
    "MUTED": "#b0b0ab",
    "FOCUS": "#7eb0ff",
    "WARN": "#f0b45a",
    "DANGER": "#ff8f85",
    "DANGER_HOVER": "#8f1d17",
    "OK": "#7fcf98",
    "WELL": "#111110",
}
STOP = "#b3261e"  # the emergency stop is the same red in both themes, with white text
FONT_MONO = "'JetBrains Mono', 'DejaVu Sans Mono', 'Consolas', monospace"
SPACE = 8  # every gap is a multiple or half of this

# The colours in use, read when a widget paints. `apply` replaces them.
BG = PANEL = PANEL_ALT = BORDER = TEXT = MUTED = FOCUS = WARN = DANGER = DANGER_HOVER = OK = WELL = ""


_marks: tempfile.TemporaryDirectory[str] | None = None  # removed when the program ends


def _use(colours: dict[str, str]) -> None:
    globals().update(colours)


def stylesheet(c: dict[str, str], marks: str = "") -> str:
    """The stylesheet for one set of colours. ``marks`` is the folder of :func:`_draw_marks`."""
    return f"""
* {{ color: {c["TEXT"]}; font-size: 13px; }}
QWidget {{ background: transparent; }}
QMainWindow, QDialog, QMessageBox, QWidget#root {{ background: {c["BG"]}; }}
QFrame#card, QFrame#setupCard {{ background: {c["PANEL"]}; border: 1px solid {c["BORDER"]}; border-radius: 6px; }}
QFrame#setupCard[chosen="true"] {{ border-color: {c["TEXT"]}; }}
QFrame#setupPanel {{ background: {c["PANEL"]}; border-left: 1px solid {c["BORDER"]}; }}
QFrame#topbar {{ background: {c["PANEL"]}; border-bottom: 1px solid {c["BORDER"]}; }}
QFrame#askbar {{ background: {c["PANEL"]}; border-top: 1px solid {c["BORDER"]}; }}
QLabel#heroTitle, QLabel#panelTitle {{ font-size: 18px; font-weight: 600; }}
QLabel#sectionTitle {{ font-size: 15px; font-weight: 600; }}
QLabel#muted {{ color: {c["MUTED"]}; }}
QLabel#bad {{ color: {c["DANGER"]}; }}
QLabel#mono {{ font-family: {FONT_MONO}; }}
QLabel#picture {{ background: {c["WELL"]}; color: {c["MUTED"]}; border-radius: 4px; }}
QLabel#pill {{ color: {c["MUTED"]}; }}
QLabel#okPill {{ color: {c["OK"]}; }}
QLabel#warnPill {{ color: {c["WARN"]}; font-weight: 600; }}
QLabel#dangerPill {{ color: {c["DANGER"]}; font-weight: 600; }}
QListWidget#sidebar {{ background: {c["PANEL"]}; border: none; border-right: 1px solid {c["BORDER"]}; border-radius: 0;
    outline: none; padding: 8px 6px; }}
QListWidget#sidebar::item {{ padding: 8px 10px; border-radius: 4px; color: {c["MUTED"]}; }}
QListWidget#sidebar::item:selected {{ background: {c["PANEL_ALT"]}; color: {c["TEXT"]}; font-weight: 600; }}
QListWidget#sidebar::item:hover {{ color: {c["TEXT"]}; }}

QPushButton, QToolButton {{ background: {c["PANEL"]}; border: 1px solid {c["BORDER"]}; border-radius: 4px;
    padding: 5px 12px; }}
QPushButton:hover, QToolButton:hover {{ background: {c["PANEL_ALT"]}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {c["BORDER"]}; }}
QPushButton:checked, QToolButton:checked {{ background: {c["PANEL_ALT"]}; border-color: {c["MUTED"]}; }}
QPushButton:focus, QToolButton:focus {{ border-color: {c["FOCUS"]}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {c["MUTED"]}; background: transparent; border-style: dashed; }}
QToolButton[popupMode="2"] {{ padding-right: 26px; }}
QToolButton::menu-indicator {{ image: url({marks}/down.svg); subcontrol-origin: padding; right: 8px;
    subcontrol-position: center right; width: 12px; height: 12px; }}
QPushButton#primary {{ background: {c["TEXT"]}; border-color: {c["TEXT"]}; color: {c["PANEL"]}; font-weight: 600; }}
QPushButton#primary:hover {{ background: {c["MUTED"]}; border-color: {c["MUTED"]}; }}
QPushButton#primary:focus {{ border: 2px solid {c["FOCUS"]}; padding: 4px 11px; }}
QPushButton#primary:disabled {{ background: transparent; border-color: {c["BORDER"]}; color: {c["MUTED"]}; }}
QPushButton#danger {{ background: {STOP}; border-color: {STOP}; color: #ffffff; font-weight: 600; }}
QPushButton#danger:hover {{ background: {c["DANGER_HOVER"]}; }}
QPushButton#danger:focus {{ border: 2px solid {c["FOCUS"]}; padding: 4px 11px; }}
QPushButton#danger:disabled {{ background: transparent; border-color: {c["BORDER"]}; color: {c["MUTED"]}; }}
QPushButton#quiet {{ background: transparent; border-color: transparent; padding: 5px 8px; }}
QPushButton#quiet:hover {{ background: {c["PANEL_ALT"]}; }}
QPushButton#quiet:focus {{ border-color: {c["FOCUS"]}; }}
QPushButton#setupChoice {{ text-align: left; padding: 12px 14px; font-weight: 600; }}
QPushButton#setupChoice:checked {{ border-color: {c["TEXT"]}; }}
QLineEdit, QPlainTextEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTreeWidget, QTableWidget, QListWidget {{
    background: {c["PANEL"]}; border: 1px solid {c["BORDER"]}; border-radius: 4px; padding: 4px 6px;
    selection-background-color: {c["PANEL_ALT"]}; selection-color: {c["TEXT"]}; }}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QTreeWidget:focus, QTableWidget:focus, QListWidget:focus {{ border-color: {c["FOCUS"]}; }}
QPlainTextEdit, QTextEdit {{ font-family: {FONT_MONO}; font-size: 12px; }}
QPlainTextEdit#ask {{ font-family: sans-serif; font-size: 14px; }}
QListWidget, QTreeWidget, QTableWidget {{ outline: none; }}
QListWidget#steps, QListWidget#pictures {{ background: transparent; border: 1px solid transparent; padding: 0; }}
QListWidget#steps::item {{ padding: 4px 4px; }}
QListWidget#sidebar:focus {{ border-color: {c["BORDER"]}; }}
QListWidget#sidebar::item:selected:focus {{ border: 1px solid {c["FOCUS"]}; padding: 7px 9px; }}
QListWidget#steps:focus, QListWidget#pictures:focus {{ border-color: {c["FOCUS"]}; }}
QListWidget::item:selected, QTreeWidget::item:selected, QTableWidget::item:selected {{
    background: {c["PANEL_ALT"]}; color: {c["TEXT"]}; }}
QComboBox QAbstractItemView {{ background: {c["PANEL"]}; border: 1px solid {c["BORDER"]}; outline: none;
    selection-background-color: {c["PANEL_ALT"]}; selection-color: {c["TEXT"]}; }}
QHeaderView::section {{ background: {c["PANEL"]}; color: {c["MUTED"]}; border: none;
    border-bottom: 1px solid {c["BORDER"]}; padding: 5px 8px; font-weight: 600; text-align: left; }}
QTableWidget, QTreeWidget {{ gridline-color: {c["BORDER"]}; }}
QTableWidget::item, QTreeWidget::item, QListWidget::item {{ padding: 3px 4px; }}
QTabWidget::pane {{ border: none; border-top: 1px solid {c["BORDER"]}; top: -1px; }}
QTabBar::tab {{ background: transparent; color: {c["MUTED"]}; padding: 7px 12px; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {c["TEXT"]}; border-bottom-color: {c["TEXT"]}; }}
QTabBar::tab:hover {{ color: {c["TEXT"]}; }}
QTabBar::tab:focus {{ border-bottom-color: {c["FOCUS"]}; }}
QGroupBox {{ border: none; border-top: 1px solid {c["BORDER"]}; margin-top: 22px; padding: 10px 0 4px 0; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 0; padding: 0; font-weight: 600; }}
QSlider::groove:horizontal {{ height: 4px; background: {c["BORDER"]}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {c["TEXT"]}; width: 14px; margin: -5px 0; border-radius: 7px; }}
QSlider::handle:horizontal:focus {{ background: {c["FOCUS"]}; }}
QProgressBar {{ background: {c["PANEL_ALT"]}; border: none; border-radius: 4px; text-align: center; height: 16px; }}
QProgressBar::chunk {{ background: {c["BORDER"]}; border-radius: 4px; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {c["BORDER"]}; border-radius: 3px; min-height: 28px; min-width: 28px; }}
QScrollBar::handle:hover {{ background: {c["MUTED"]}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover {{ background: {c["BORDER"]}; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{ width: 13px; height: 13px; border: 1px solid {c["MUTED"]}; border-radius: 3px;
    background: {c["PANEL"]}; }}
QCheckBox::indicator:checked {{ background: {c["TEXT"]}; border-color: {c["TEXT"]}; image: url({marks}/check.svg); }}
QCheckBox::indicator:disabled {{ border-color: {c["BORDER"]}; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox::down-arrow {{ image: url({marks}/down.svg); width: 12px; height: 12px; }}
QRadioButton {{ spacing: 6px; }}
QRadioButton::indicator {{ width: 13px; height: 13px; border: 1px solid {c["MUTED"]}; border-radius: 7px;
    background: {c["PANEL"]}; }}
QRadioButton::indicator:checked {{ border: 4px solid {c["TEXT"]}; width: 7px; height: 7px; }}
QRadioButton::indicator:focus {{ border-color: {c["FOCUS"]}; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ border: none; background: transparent; width: 18px; }}
QAbstractSpinBox::up-arrow {{ image: url({marks}/up.svg); width: 10px; height: 10px; }}
QAbstractSpinBox::down-arrow {{ image: url({marks}/down.svg); width: 10px; height: 10px; }}
QCheckBox::indicator:focus {{ border: 2px solid {c["FOCUS"]}; width: 11px; height: 11px; }}
QToolTip {{ background: {c["PANEL"]}; color: {c["TEXT"]}; border: 1px solid {c["BORDER"]}; padding: 4px; }}
QStatusBar {{ background: {c["PANEL"]}; border-top: 1px solid {c["BORDER"]}; color: {c["MUTED"]}; }}
QStatusBar::item {{ border: none; }}
QMenu {{ background: {c["PANEL"]}; border: 1px solid {c["BORDER"]}; padding: 4px; }}
QMenu::item {{ padding: 5px 20px; border-radius: 3px; }}
QMenu::item:selected {{ background: {c["PANEL_ALT"]}; }}
"""


def _draw_marks(c: dict[str, str]) -> str:
    """Write the check mark and the arrows, which a stylesheet can only take from files."""
    global _marks
    _marks = tempfile.TemporaryDirectory(prefix="zion-ui-")
    for name, line, colour in (
        ("check", "M3.5 8.5l3 3 6-7", c["PANEL"]),
        ("down", "M4 6.5l4 4 4-4", c["MUTED"]),
        ("up", "M4 9.5l4-4 4 4", c["MUTED"]),
    ):
        (Path(_marks.name) / f"{name}.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">'
            f'<path d="{line}" fill="none" stroke="{colour}" stroke-width="2" stroke-linecap="round"/></svg>'
        )
    return Path(_marks.name).as_posix()


def apply(application: Any, name: str = "system") -> None:
    """Dress the application in ``light``, ``dark`` or the computer's own choice."""
    if name == "system":
        from PyQt6.QtCore import Qt

        name = "dark" if application.styleHints().colorScheme() == Qt.ColorScheme.Dark else "light"
    colours = DARK if name == "dark" else LIGHT
    _use(colours)
    # Parts the stylesheet leaves alone, such as the box of a check box, take their colours from here.
    from PyQt6.QtCore import QLocale
    from PyQt6.QtGui import QColor, QPalette

    # Numbers look the same in fields, results, YAML and Python, whatever the language of the computer.
    numbers = QLocale.c()
    numbers.setNumberOptions(QLocale.NumberOption.OmitGroupSeparator)
    QLocale.setDefault(numbers)

    palette, role = QPalette(), QPalette.ColorRole
    for roles, key in (
        ((role.Window, role.Button), "BG"),
        ((role.Base, role.AlternateBase, role.ToolTipBase), "PANEL"),
        ((role.Text, role.WindowText, role.ButtonText, role.ToolTipText), "TEXT"),
        ((role.PlaceholderText,), "MUTED"),
        ((role.Highlight, role.Link), "FOCUS"),
    ):
        for one in roles:
            palette.setColor(one, QColor(colours[key]))
    application.setPalette(palette)
    application.setStyleSheet(stylesheet(colours, _draw_marks(colours)))


_use(DARK)
STYLESHEET = stylesheet(DARK)
