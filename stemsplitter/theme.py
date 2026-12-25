"""Colors, fonts and the style sheet: a dark studio workspace with the system's own font."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase

ASSETS = Path(__file__).resolve().parent / "assets"

LANE = "#141518"        # behind waveforms, meters and the time display
PANEL = "#202226"       # song list, track headers, settings
BAR = "#292c31"         # toolbar, status bar, selected rows
CONTROL = "#363a41"     # buttons and fields
EDGE = "#0c0d0f"        # lines between panels
GRID = "#212328"        # time grid in the lanes
TEXT = "#dcdfe3"
SOFT = "#9097a1"        # secondary text
FAINT = "#646b75"       # disabled
ACCENT = "#4a8fe0"      # main button, checked boxes, focus, loop
MUTE = "#e2793f"
SOLO = "#e2c044"
PLAYHEAD = "#f4f5f6"
WARNING = "#f0917f"
METER = ("#45b36b", "#d9b13b", "#e0503f")       # normal, loud, about to clip

STEM_COLORS = {
    "vocals": "#e8557a", "drums": "#f0a030", "bass": "#4fa3e0", "guitar": "#7ac74f",
    "piano": "#b07ae0", "other": "#9aa3ad", "instrumental": "#46c2b5", "residual": "#858e99",
    "lead vocals": "#ff6f91", "backing vocals": "#d9688a",
    "kick": "#f5b041", "snare": "#e59866", "toms": "#d68910", "hi-hat": "#f7dc6f",
    "ride": "#eacd76", "crash": "#d4ac0d", "original": "#c3c9d1",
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


def font(px: int = 13, weight: QFont.Weight = QFont.Normal, tabular: bool = False) -> QFont:
    """The system font at a pixel size, which is the same on Windows and macOS (points aren't)."""
    f = QFontDatabase.systemFont(QFontDatabase.GeneralFont)
    f.setPixelSize(px)
    f.setWeight(weight)
    if tabular and hasattr(QFont, "Tag"):
        f.setFeature(QFont.Tag("tnum"), 1)
    return f


STYLE = f"""
QWidget {{ background: {PANEL}; color: {TEXT}; }}
QLabel, QCheckBox, QSlider, QWidget#clear {{ background: transparent; }}
QWidget#bar, QWidget#bar QLabel {{ background: {BAR}; }}
QWidget#lanes {{ background: {LANE}; }}
QLabel#soft {{ color: {SOFT}; }}
QLabel#error {{ background: #3d2a29; color: {WARNING}; border-radius: 3px; padding: 7px 9px; }}
QMainWindow::separator, QSplitter::handle {{ background: {EDGE}; }}

QPushButton {{ background: {CONTROL}; border: 1px solid {EDGE}; border-radius: 4px; padding: 4px 11px; }}
QPushButton:hover {{ background: #42474f; }}
QPushButton:pressed {{ background: #2c2f35; }}
QPushButton:disabled {{ color: {FAINT}; background: #2a2d32; }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton#primary {{ background: {ACCENT}; color: #ffffff; padding: 7px 14px; }}
QPushButton#primary:hover {{ background: #5b9ceb; }}
QPushButton#primary:pressed {{ background: #3c7cc8; }}
QPushButton#primary:disabled {{ background: #2a2d32; color: {FAINT}; }}
QPushButton#primary:focus {{ border-color: #ffffff; }}
QPushButton#plain {{ background: transparent; border-color: transparent; color: {SOFT}; padding: 2px 5px; }}
QPushButton#plain:hover {{ color: {TEXT}; background: {CONTROL}; }}
QPushButton#plain:focus {{ border-color: {ACCENT}; }}
QPushButton::menu-indicator {{ image: none; width: 0; }}

QComboBox {{ background: {CONTROL}; border: 1px solid {EDGE}; border-radius: 4px; padding: 3px 20px 3px 8px; }}
QComboBox:hover {{ background: #42474f; }}
QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox:disabled {{ color: {FAINT}; background: #2a2d32; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox::down-arrow {{ image: none; }}
QComboBox QAbstractItemView, QMenu {{ background: {BAR}; border: 1px solid {EDGE}; padding: 4px; outline: none; }}
QComboBox QAbstractItemView {{ selection-background-color: {ACCENT}; selection-color: #ffffff; }}
QMenu::item {{ padding: 5px 22px 5px 12px; border-radius: 3px; }}
QMenu::item:selected {{ background: {ACCENT}; color: #ffffff; }}
QMenu::item:disabled {{ color: {FAINT}; }}
QMenu::separator {{ height: 1px; background: {CONTROL}; margin: 4px 8px; }}

QListWidget {{ border: none; outline: none; }}
QPlainTextEdit {{ background: {LANE}; border: 1px solid {EDGE}; padding: 6px; }}
QToolTip {{ background: {CONTROL}; color: {TEXT}; border: 1px solid {EDGE}; padding: 4px 6px; }}
QProgressBar {{ background: {LANE}; border: none; border-radius: 3px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}

QScrollBar:vertical {{ background: {PANEL}; width: 11px; margin: 0; }}
QScrollBar:horizontal {{ background: {PANEL}; height: 11px; margin: 0; }}
QScrollBar::handle {{ background: #454a53; border-radius: 3px; }}
QScrollBar::handle:vertical {{ min-height: 28px; margin: 1px 2px; }}
QScrollBar::handle:horizontal {{ min-width: 28px; margin: 2px 1px; }}
QScrollBar::handle:hover {{ background: #5a606b; }}
QScrollBar::handle:disabled {{ background: transparent; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QSlider::groove:horizontal {{ height: 3px; background: {LANE}; border-radius: 1px; }}
QSlider::sub-page:horizontal {{ background: #6d747f; border-radius: 1px; }}
QSlider::handle:horizontal {{ background: #c9cdd3; border: 1px solid {EDGE}; width: 7px; margin: -6px 0; border-radius: 2px; }}
QSlider::handle:horizontal:hover {{ background: #ffffff; }}
QSlider::handle:horizontal:focus {{ border-color: {ACCENT}; background: #ffffff; }}
"""


def apply(app) -> None:
    app.setStyle("Fusion")
    if hasattr(app.styleHints(), "setColorScheme"):     # Qt 6.8: dark title bar
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    app.setFont(font())
    app.setStyleSheet(STYLE)
