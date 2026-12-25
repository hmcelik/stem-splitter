"""The custom-drawn parts of the window: waveforms, stem labels, tracks, options, song list."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import (
    QEasingCurve, QMimeData, QObject, QPoint, QRect, QRectF, QRunnable, QSize, Qt, QThreadPool, QUrl,
    QVariantAnimation, Signal,
)
from PySide6.QtGui import QColor, QDesktopServices, QDrag, QFont, QFontMetrics, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractButton, QApplication, QComboBox, QHBoxLayout, QLabel, QLayout, QListWidget, QMenu,
    QPushButton, QSizePolicy, QSlider, QStyle, QStyledItemDelegate, QStyleOptionComboBox, QStylePainter,
    QVBoxLayout, QWidget,
)

from . import engine as eng
from .theme import DESK, INK, LINE, PAPER, RAIL, RAISED, SOFT, WARNING, font, mix, stem_color

AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".aif", ".aiff", ".wma", ".alac"}
SHOW_IN_FOLDER = "Show in Finder" if eng.IS_MAC else "Show in folder"


def title_case(name: str) -> str:
    return name[:1].upper() + name[1:]


def clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02}:{s % 60:02}" if s >= 3600 else f"{s // 60}:{s % 60:02}"


def reveal_in_folder(path: Path):
    if os.name == "nt":
        subprocess.Popen(["explorer", "/select,", str(path)])
    elif eng.IS_MAC:
        subprocess.Popen(["open", "-R", str(path)])
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))


def audio_paths(mime: QMimeData) -> list[Path]:
    """The audio files in a drop. Folders give the audio files directly inside them."""
    paths = []
    for u in mime.urls():
        p = Path(u.toLocalFile())
        if p.is_dir():
            paths += [q for q in sorted(p.iterdir()) if q.suffix.lower() in AUDIO_EXT]
        elif p.suffix.lower() in AUDIO_EXT:
            paths.append(p)
    return paths


# --------------------------------------------------------------------------------------
# Waveforms
# --------------------------------------------------------------------------------------

class Overview:
    """What the window shows about an audio file: the loudest sample in each of BINS slices,
    its length and its level."""
    BINS = 1200

    def __init__(self, path: Path):
        try:
            with sf.SoundFile(str(path)) as f:
                self._measure(f.blocks(max(1, -(-f.frames // self.BINS)), dtype="float32", always_2d=True),
                              f.frames, f.samplerate, f.channels)
        except sf.LibsndfileError:
            if not path.exists():
                raise FileNotFoundError(f"{path.name} isn't there any more") from None
            x, sr = eng.load_audio(path)            # M4A and others that need ffmpeg
            step = max(1, -(-x.shape[1] // self.BINS))
            self._measure((x[:, i:i + step].T for i in range(0, x.shape[1], step)), x.shape[1], sr, len(x))

    def _measure(self, blocks, frames, rate, channels):
        peaks, energy = [], 0.0
        for b in blocks:
            peaks.append(float(np.abs(b).max()) if b.size else 0.0)
            energy += float(np.square(b, dtype=np.float64).sum())
        self.peaks = np.array(peaks or [0.0], np.float32)
        self.seconds = frames / rate
        self.rate, self.channels = rate, channels
        self.peak_db = eng.db(float(self.peaks.max()))
        self.rms_db = eng.db((energy / max(1, frames * channels)) ** 0.5)


class OverviewLoader(QObject):
    """Measures files in the background and remembers the results."""
    ready = Signal(object, object)      # path, Overview or Exception

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(3)
        self.known: dict[Path, Overview] = {}
        self.pending: set[Path] = set()
        self.ready.connect(self._store)

    def request(self, path: Path):
        if path in self.known:
            self.ready.emit(path, self.known[path])
        elif path not in self.pending:
            self.pending.add(path)
            self.pool.start(_Measure(self, path))

    def forget(self, paths):
        for p in paths:
            self.known.pop(p, None)

    def _store(self, path, result):
        self.pending.discard(path)
        if isinstance(result, Overview):
            self.known[path] = result

    def close(self):
        self.pool.clear()
        self.pool.waitForDone()


class _Measure(QRunnable):
    def __init__(self, loader, path):
        super().__init__()
        self.loader, self.path = loader, path

    def run(self):
        try:
            result = Overview(self.path)
        except Exception as e:
            result = e
        self.loader.ready.emit(self.path, result)


class Waveform(QWidget):
    """Rounded bars, like the app icon. With `progress` set, the finished part shows the
    colors of the stems it is being split into."""
    seek = Signal(float)                # 0..1

    def __init__(self, color: str = SOFT, height: int = 56, margin: int = 3, seekable: bool = False):
        super().__init__()
        self.color, self.margin, self.seekable = color, margin, seekable
        self.peaks: np.ndarray | None = None
        self.scale = 1.0
        self.playhead: float | None = None
        self.progress: float | None = None
        self.progress_colors: list[str] = []
        self.dimmed = False
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        if seekable:
            self.setCursor(Qt.PointingHandCursor)

    def set_state(self, **kw):
        if any(getattr(self, k) is not v and not np.array_equal(getattr(self, k), v) for k, v in kw.items()):
            for k, v in kw.items():
                setattr(self, k, v)
            self.update()

    def mousePressEvent(self, e):
        if self.seekable and e.button() == Qt.LeftButton:
            self.seek.emit(min(1.0, max(0.0, e.position().x() / max(1, self.width()))))

    def mouseMoveEvent(self, e):
        if self.seekable and e.buttons() & Qt.LeftButton:
            self.seek.emit(min(1.0, max(0.0, e.position().x() / max(1, self.width()))))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        bar, step = 3, 5
        n = max(1, (w + step - bar) // step)
        if self.peaks is None:
            heights = np.zeros(n)
        else:
            edges = np.linspace(0, len(self.peaks), n + 1).astype(int)
            loud = np.array([self.peaks[a:max(b, a + 1)].max() for a, b in zip(edges[:-1], edges[1:])])
            # The power lifts quiet passages, which would otherwise be a flat line.
            heights = np.clip(loud / max(self.scale, 1e-6), 0, 1) ** 0.7
        rest = mix(self.color, RAIL, 0.72 if self.dimmed else 0.0)
        waiting = QColor(LINE)
        done = -1 if self.progress is None else self.progress * n
        p.setPen(Qt.NoPen)
        for i, v in enumerate(heights):
            if self.progress is None:
                p.setBrush(rest)
            elif i < done and self.progress_colors:
                p.setBrush(QColor(self.progress_colors[i % len(self.progress_colors)]))
            else:
                p.setBrush(waiting)
            bh = max(bar, v * (h - 2 * self.margin))
            p.drawRoundedRect(QRectF(i * step, (h - bh) / 2, bar, bh), bar / 2, bar / 2)
        if self.playhead is not None:
            p.setBrush(QColor(PAPER))
            p.drawRect(QRectF(min(self.playhead * w, w - 2), 0, 2, h))


# --------------------------------------------------------------------------------------
# A finished stem
# --------------------------------------------------------------------------------------

class StemLabel(QWidget):
    """The colored label of a track. Dragging it hands the audio file to a DAW or a folder."""

    def __init__(self, name: str, path: Path, indent: int = 0):
        super().__init__()
        self.name, self.path = name, path
        self.note = ""
        self.dimmed = False
        self._press: QPoint | None = None
        self.setFixedWidth(172 - indent)
        self.setCursor(Qt.OpenHandCursor)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        color = mix(stem_color(self.name), RAIL, 0.62) if self.dimmed else QColor(stem_color(self.name))
        ink = QColor(PAPER if self.dimmed else INK)
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0, 3, 0, -3), 6, 6)
        p.setBrush(ink)
        p.setOpacity(0.45)
        for x in (9, 13):                   # grip
            for k in (-1, 0, 1):
                p.drawEllipse(QRectF(x, self.height() / 2 + k * 5 - 1, 2, 2))
        p.setOpacity(1)
        p.setPen(ink)
        room = QRect(24, 0, self.width() - 30, self.height())
        lines = [(title_case(self.name), font(15, QFont.Bold))]
        if self.note:
            lines.append((self.note, font(12, QFont.Medium, tabular=True)))
        y = (self.height() - 18 * len(lines)) // 2
        for text, f in lines:
            p.setFont(f)
            text = QFontMetrics(f).elidedText(text, Qt.ElideRight, room.width())
            p.drawText(QRect(room.x(), y, room.width(), 18), Qt.AlignVCenter | Qt.AlignLeft, text)
            y += 18

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._press = e.position().toPoint()

    def mouseReleaseEvent(self, _):
        self._press = None

    def mouseMoveEvent(self, e):
        if self._press is None or not (e.buttons() & Qt.LeftButton):
            return
        if (e.position().toPoint() - self._press).manhattanLength() < QApplication.startDragDistance():
            return
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(self.path))])
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.setPixmap(self.grab())
        drag.setHotSpot(self._press)
        self._press = None
        drag.exec(Qt.CopyAction)


class LetterButton(QAbstractButton):
    """Mute and solo."""

    def __init__(self, letter: str, tip: str):
        super().__init__()
        self.setText(letter)
        self.setCheckable(True)
        self.setToolTip(tip)
        self.setAccessibleName(tip)
        self.setFixedSize(28, 28)
        self.setFocusPolicy(Qt.TabFocus)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        on = self.isChecked()
        p.setPen(QPen(QColor(PAPER), 1) if self.hasFocus() else Qt.NoPen)
        p.setBrush(QColor(PAPER) if on else QColor(LINE if self.underMouse() else RAISED))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 5, 5)
        p.setPen(QColor(INK if on else PAPER))
        p.setFont(font(13, QFont.Bold))
        p.drawText(self.rect(), Qt.AlignCenter, self.text())


class Track(QWidget):
    """One stem: label, mute, solo, waveform, level and a menu. Tracks are stacked without
    a gap, so the playhead is one line through all of them."""
    HEIGHT = 66
    changed = Signal()
    seek = Signal(float)
    save_requested = Signal(object)

    def __init__(self, name: str, path: Path, full: bool = False, child: bool = False):
        super().__init__()
        self.setObjectName("clear")
        self.name, self.path, self.full = name, path, full
        indent = 20 if child else 0
        self.label = StemLabel(name, path, indent)
        self.mute = LetterButton("M", f"Mute {name}")
        self.solo = LetterButton("S", f"Solo {name}")
        if full:        # its parts are playing already
            self.mute.setChecked(True)
        self.wave = Waveform(stem_color(name), height=self.HEIGHT, margin=7, seekable=True)
        self.wave.seek.connect(self.seek)
        self.level = QSlider(Qt.Horizontal)
        self.level.setRange(0, 100)
        self.level.setValue(100)
        self.level.setFixedWidth(76)
        self.level.setFocusPolicy(Qt.TabFocus)
        self.level.setAccessibleName(f"Level of {name}")
        self.level.setToolTip("Level while listening. The file isn't changed.")
        menu = QMenu(self)
        menu.addAction("Save as…", lambda: self.save_requested.emit(self))
        menu.addAction(SHOW_IN_FOLDER, lambda: reveal_in_folder(self.path))
        more = QPushButton("•••")
        more.setObjectName("plain")
        more.setFocusPolicy(Qt.TabFocus)
        more.setAccessibleName(f"More for {name}")
        more.setMenu(menu)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(indent, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(self.label)
        lay.addWidget(self.mute)
        lay.addWidget(self.solo)
        lay.addSpacing(6)
        lay.addWidget(self.wave, 1)
        lay.addSpacing(8)
        lay.addWidget(self.level)
        lay.addWidget(more)
        self.setFixedHeight(self.HEIGHT)
        self.label.setToolTip("Drag into your DAW or a folder")
        self.mute.toggled.connect(self.changed)
        self.solo.toggled.connect(self.changed)
        self.level.valueChanged.connect(self.changed)

    def show_overview(self, o):
        if isinstance(o, Exception):
            self.label.note = "File not found" if isinstance(o, FileNotFoundError) else "Can't be read"
            self.label.setToolTip(str(o))
        else:
            self.wave.set_state(peaks=o.peaks)
            if o.rms_db < -60:
                self.label.note = "Almost silent"
                self.label.setToolTip("Probably not in this song")
            else:
                self.label.note = "All parts together" if self.full else f"Peak {o.peak_db:.1f} dB".replace("-", "−")
                self.label.setToolTip(f"Drag into your DAW or a folder\n{o.rate / 1000:g} kHz, "
                                      f"peak {o.peak_db:.1f} dBFS, average {o.rms_db:.1f} dBFS")
        self.label.update()

    def set_audible(self, on: bool):
        self.label.dimmed = not on
        self.label.update()
        self.wave.set_state(dimmed=not on)


# --------------------------------------------------------------------------------------
# Setting up a split
# --------------------------------------------------------------------------------------

class Option(QAbstractButton):
    """A choice with a title and an explanation. Round marks pick one, square marks any."""

    def __init__(self, title: str, detail: str, exclusive: bool):
        super().__init__()
        self.setText(title)
        self.detail, self.exclusive = detail, exclusive
        self.setAccessibleDescription(detail)
        self.setCheckable(True)
        self.setAutoExclusive(exclusive)
        self.setCursor(Qt.PointingHandCursor)
        policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def _detail_height(self, width: int) -> int:
        return QFontMetrics(font(13)).boundingRect(
            QRect(0, 0, max(60, width - 50), 1000), Qt.TextWordWrap, self.detail).height()

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        return 34 + self._detail_height(w) + 6

    def sizeHint(self):
        return QSize(300, self.heightForWidth(300))

    def minimumSizeHint(self):
        return QSize(220, 60)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        on, live = self.isChecked(), self.isEnabled()
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor(PAPER)) if self.hasFocus() else Qt.NoPen)
        p.setBrush(QColor(RAISED) if live and (on or self.underMouse()) else QColor(DESK))
        p.drawRoundedRect(r, 6, 6)
        p.setOpacity(1 if live else 0.45)
        mark = QRectF(13, 12, 16, 16)
        radius = 8 if self.exclusive else 4
        p.setPen(QPen(QColor(PAPER if on else SOFT), 1.5))
        p.setBrush(QColor(PAPER) if on else Qt.NoBrush)
        p.drawRoundedRect(mark, radius, radius)
        if on and self.exclusive:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(INK))
            p.drawEllipse(mark.center(), 3.2, 3.2)
        elif on:
            p.setPen(QPen(QColor(INK), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.setBrush(Qt.NoBrush)
            p.drawPolyline(QPolygonF([mark.topLeft() + d for d in
                                      (QPoint(4, 8), QPoint(7, 11), QPoint(12, 5))]))
        p.setPen(QColor(PAPER))
        p.setFont(font(15, QFont.DemiBold))
        p.drawText(QRect(40, 9, self.width() - 50, 22), Qt.AlignVCenter, self.text())
        p.setPen(QColor(SOFT))
        p.setFont(font(13))
        p.drawText(QRect(40, 32, self.width() - 50, self.height()), Qt.TextWordWrap, self.detail)

    def enterEvent(self, e):
        self.update()
        super().enterEvent(e)

    def leaveEvent(self, e):
        self.update()
        super().leaveEvent(e)


class Tag(QWidget):
    """A small stem label, in the color its track will have."""

    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self._font = font(13, QFont.DemiBold)
        self.setFixedSize(QFontMetrics(self._font).horizontalAdvance(title_case(name)) + 18, 24)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(stem_color(self.name)))
        p.drawRoundedRect(QRectF(self.rect()), 5, 5)
        p.setPen(QColor(INK))
        p.setFont(self._font)
        p.drawText(self.rect(), Qt.AlignCenter, title_case(self.name))


class FlowLayout(QLayout):
    """Lays widgets out in rows, like words in a paragraph."""

    def __init__(self, gap: int = 6):
        super().__init__()
        self.gap, self.items = gap, []
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item): self.items.append(item)
    def count(self): return len(self.items)
    def itemAt(self, i): return self.items[i] if 0 <= i < len(self.items) else None
    def takeAt(self, i): return self.items.pop(i) if 0 <= i < len(self.items) else None
    def expandingDirections(self): return Qt.Orientation(0)
    def hasHeightForWidth(self): return True
    def heightForWidth(self, w): return self._arrange(QRect(0, 0, w, 0), False)
    def sizeHint(self): return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for i in self.items:
            size = size.expandedTo(i.minimumSize())
        return size

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._arrange(rect, True)

    def _arrange(self, rect, move):
        x, y, row = rect.x(), rect.y(), 0
        for i in self.items:
            s = i.sizeHint()
            if x > rect.x() and x + s.width() > rect.right() + 1:
                x, y, row = rect.x(), y + row + self.gap, 0
            if move:
                i.setGeometry(QRect(QPoint(x, y), s))
            x += s.width() + self.gap
            row = max(row, s.height())
        return y + row - rect.y()


class Tags(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("clear")
        self.names: list[str] = []
        self.flow = FlowLayout()
        self.setLayout(self.flow)
        policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def show_names(self, names: list[str]):
        if names == self.names:
            return
        self.names = names
        while self.flow.count():
            w = self.flow.takeAt(0).widget()
            w.hide()
            w.deleteLater()
        for n in names:
            self.flow.addWidget(Tag(n))
        self.setAccessibleName(", ".join(names))
        self.updateGeometry()


class ComboBox(QComboBox):
    def __init__(self, name: str):
        super().__init__()
        self.setAccessibleName(name)
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(4)

    def wheelEvent(self, e):
        e.ignore()          # scrolling the page must not change a setting

    def paintEvent(self, _):
        p = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        opt.currentText = self.fontMetrics().elidedText(opt.currentText, Qt.ElideRight, self.width() - 54)
        p.drawComplexControl(QStyle.CC_ComboBox, opt)
        p.drawControl(QStyle.CE_ComboBoxLabel, opt)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(SOFT if self.isEnabled() else LINE), 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        x, y = self.width() - 18, self.height() / 2 - 2
        p.drawPolyline(QPolygonF([QPoint(x, 0), QPoint(x + 4, 4), QPoint(x + 8, 0)]).translated(0, y))


def field(name: str, box: QWidget) -> QWidget:
    w = QWidget()
    w.setObjectName("clear")
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(5)
    label = QLabel(name)
    label.setObjectName("soft")
    label.setBuddy(box)
    lay.addWidget(label)
    lay.addWidget(box)
    return w


# --------------------------------------------------------------------------------------
# Empty window
# --------------------------------------------------------------------------------------

class SplitMark(QWidget):
    """The icon's bars standing together as one song. They come apart when files are dragged
    over the window."""
    BARS = (("vocals", .77), ("drums", .45), ("bass", 1.0), ("guitar", .61), ("piano", .86), ("other", .39))

    def __init__(self):
        super().__init__()
        self.setFixedSize(420, 190)
        self.apart = 0.0
        self.anim = QVariantAnimation(self)
        self.anim.setDuration(260)
        self.anim.setEasingCurve(QEasingCurve.OutCubic)
        self.anim.valueChanged.connect(self._move)

    def _move(self, v):
        self.apart = v
        self.update()

    def set_apart(self, on: bool):
        self.anim.stop()
        self.anim.setStartValue(self.apart)
        self.anim.setEndValue(1.0 if on else 0.0)
        self.anim.start()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        bar, tall = 18, 150
        step = 30 + 38 * self.apart
        x0 = (self.width() - step * (len(self.BARS) - 1)) / 2
        p.setFont(font(13, QFont.DemiBold))
        for i, (name, h) in enumerate(self.BARS):
            x = x0 + i * step
            p.setOpacity(1)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(stem_color(name)))
            p.drawRoundedRect(QRectF(x - bar / 2, 4 + tall * (1 - h) / 2, bar, tall * h), bar / 2, bar / 2)
            p.setOpacity(self.apart)
            p.setPen(QColor(PAPER))
            p.drawText(QRectF(x - 34, tall + 14, 68, 20), Qt.AlignCenter, title_case(name))


# --------------------------------------------------------------------------------------
# Song list
# --------------------------------------------------------------------------------------

SONG = Qt.UserRole + 1


class SongDelegate(QStyledItemDelegate):
    def sizeHint(self, option, index):
        return QSize(100, 58)

    def paint(self, p, option, index):
        s = index.data(SONG)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(option.rect).adjusted(8, 2, -8, -2)
        chosen = bool(option.state & QStyle.State_Selected)
        p.setPen(QPen(QColor(SOFT)) if option.widget.tabbed and chosen else Qt.NoPen)
        p.setBrush(QColor(RAISED) if chosen else QColor(RAIL) if not option.state & QStyle.State_MouseOver
                   else mix(RAIL, RAISED, 0.5))
        p.drawRoundedRect(r, 6, 6)
        x, w = int(r.x()) + 12, int(r.width()) - 24
        f = font(14, QFont.DemiBold)
        p.setFont(f)
        p.setPen(QColor(PAPER))
        p.drawText(QRect(x, int(r.y()) + 8, w, 20), Qt.AlignVCenter,
                   QFontMetrics(f).elidedText(s.path.stem, Qt.ElideRight, w))
        y = int(r.y()) + 30
        if s.state == "running":
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(LINE))
            p.drawRoundedRect(QRectF(x, y + 7, w - 44, 4), 2, 2)
            p.setBrush(QColor(PAPER))
            p.drawRoundedRect(QRectF(x, y + 7, max(4, (w - 44) * s.progress), 4), 2, 2)
            p.setPen(QColor(SOFT))
            p.setFont(font(13, tabular=True))
            p.drawText(QRect(x, y, w, 18), Qt.AlignRight | Qt.AlignVCenter, f"{s.progress:.0%}")
        elif s.state == "done":
            names = [n for n in s.result.stems if n not in s.result.full_stems]
            for i, n in enumerate(names):
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(stem_color(n)))
                p.drawRoundedRect(QRectF(x + i * 7, y + 3, 4, 12), 2, 2)
            p.setPen(QColor(SOFT))
            p.setFont(font(13))
            p.drawText(QRect(x + len(names) * 7 + 6, y, w, 18), Qt.AlignVCenter, f"{len(names)} stems")
        else:
            p.setPen(QColor(WARNING if s.state == "failed" else SOFT))
            f = font(13)
            p.setFont(f)
            p.drawText(QRect(x, y, w, 18), Qt.AlignVCenter,
                       QFontMetrics(f).elidedText(s.status, Qt.ElideRight, w))
        p.restore()


class SongList(QListWidget):
    remove_requested = Signal()

    def __init__(self):
        super().__init__()
        self.tabbed = False         # shows the focus ring only to people who use the keyboard
        self.setItemDelegate(SongDelegate(self))
        self.setMouseTracking(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.setAccessibleName("Songs")

    def focusInEvent(self, e):
        self.tabbed = e.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason)
        super().focusInEvent(e)

    def focusOutEvent(self, e):
        self.tabbed = False
        super().focusOutEvent(e)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.remove_requested.emit()
        elif e.key() in (Qt.Key_Space, Qt.Key_Left, Qt.Key_Right):
            e.ignore()          # the window plays and seeks with these
        else:
            super().keyPressEvent(e)
