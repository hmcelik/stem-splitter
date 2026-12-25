"""Colors, fonts and the style sheet.

The interface itself is neutral grey and paper white. Color is reserved for the stems, so a
color on screen always means "this stem".
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase

ASSETS = Path(__file__).resolve().parent / "assets"

RAIL = "#1b1d21"        # song list, track backgrounds
DESK = "#24272c"        # main area
RAISED = "#31353c"      # buttons, selected rows
LINE = "#444a53"
SOFT = "#a9afb8"        # secondary text
PAPER = "#f2f3ef"       # text, main button
INK = "#16181c"         # text on paper and on stem colors
WARNING = "#ffb4a3"

STEM_COLORS = {
    "vocals": "#e8557a", "drums": "#f0a030", "bass": "#4fa3e0", "guitar": "#7ac74f",
    "piano": "#b07ae0", "other": "#9aa3ad", "instrumental": "#46c2b5", "residual": "#858e99",
    "lead vocals": "#ff6f91", "backing vocals": "#d9688a",
    "kick": "#f5b041", "snare": "#e59866", "toms": "#d68910", "hi-hat": "#f7dc6f",
    "ride": "#eacd76", "crash": "#d4ac0d",
}


def stem_color(name: str) -> str:
    if name in STEM_COLORS:
        return STEM_COLORS[name]
    for k, c in STEM_COLORS.items():      # "lead vocals dry" -> "lead vocals"
        if name.startswith(k):
            return c
    return "#9aa3ad"


def mix(a: str, b: str, t: float) -> QColor:
    """Color `t` of the way from a to b."""
    a, b = QColor(a), QColor(b)
    return QColor(*(round(x + (y - x) * t) for x, y in
                    zip((a.red(), a.green(), a.blue()), (b.red(), b.green(), b.blue()))))


def font(px: int = 14, weight: QFont.Weight = QFont.Medium, tabular: bool = False) -> QFont:
    """Barlow at a pixel size, which looks the same on Windows and macOS (points don't)."""
    f = QFont("Barlow")
    f.setPixelSize(px)
    f.setWeight(weight)
    if tabular and hasattr(QFont, "Tag"):
        f.setFeature(QFont.Tag("tnum"), 1)
    return f


STYLE = f"""
QWidget {{ background: {DESK}; color: {PAPER}; }}
QLabel, QCheckBox, QScrollArea, QWidget#clear {{ background: transparent; }}
QWidget#rail, QWidget#rail QListWidget {{ background: {RAIL}; }}
QLabel#soft {{ color: {SOFT}; }}
QLabel#error {{ background: #46302f; color: {WARNING}; border-radius: 6px; padding: 10px 12px; }}

QPushButton {{ background: {RAISED}; border: 1px solid transparent; border-radius: 6px; padding: 7px 14px; }}
QPushButton:hover {{ background: #3b4048; }}
QPushButton:pressed {{ background: #2b2f35; }}
QPushButton:disabled {{ color: #767d87; }}
QPushButton:focus {{ border-color: {PAPER}; }}
QPushButton#primary {{ background: {PAPER}; color: {INK}; padding: 10px 24px; }}
QPushButton#primary:hover {{ background: #ffffff; }}
QPushButton#primary:pressed {{ background: #d5d7d1; }}
QPushButton#primary:disabled {{ background: {RAISED}; color: #767d87; }}
QPushButton#primary:focus {{ border: 2px solid #8fc4ee; }}
QPushButton#plain {{ background: transparent; color: {SOFT}; padding: 7px 8px; }}
QPushButton#plain:hover {{ color: {PAPER}; background: {RAISED}; }}
QPushButton#plain:focus {{ border-color: {PAPER}; }}
QPushButton#plain::menu-indicator {{ image: none; width: 0; }}

QComboBox {{ background: {RAIL}; border: 1px solid {LINE}; border-radius: 6px; padding: 6px 26px 6px 10px; }}
QComboBox:hover, QComboBox:focus {{ border-color: {SOFT}; }}
QComboBox:disabled {{ color: #767d87; border-color: {RAISED}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox::down-arrow {{ image: none; }}
QComboBox QAbstractItemView, QMenu {{ background: {RAIL}; border: 1px solid {LINE}; padding: 4px; outline: none; }}
QComboBox QAbstractItemView {{ selection-background-color: {RAISED}; selection-color: {PAPER}; }}
QMenu::item {{ padding: 6px 22px 6px 12px; border-radius: 4px; }}
QMenu::item:selected {{ background: {RAISED}; }}
QMenu::item:disabled {{ color: #767d87; }}
QMenu::separator {{ height: 1px; background: {LINE}; margin: 4px 8px; }}

QListWidget {{ border: none; outline: none; }}
QPlainTextEdit {{ background: {RAIL}; border: none; border-radius: 6px; padding: 8px; }}
QToolTip {{ background: {PAPER}; color: {INK}; border: none; padding: 5px 7px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 3px; min-height: 30px; margin: 0 2px; }}
QScrollBar::handle:vertical:hover {{ background: #5b626d; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QSlider::groove:horizontal {{ height: 4px; background: {LINE}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {SOFT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {PAPER}; width: 12px; height: 12px; margin: -4px 0; border-radius: 6px; }}
QSlider::handle:horizontal:focus {{ background: #8fc4ee; }}
"""


def apply(app) -> None:
    for f in sorted(ASSETS.glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(f))
    app.setStyle("Fusion")
    if hasattr(app.styleHints(), "setColorScheme"):     # Qt 6.8: dark title bar
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    app.setFont(font())
    app.setStyleSheet(STYLE)
