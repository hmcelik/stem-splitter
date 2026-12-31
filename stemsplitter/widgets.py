"""The custom-drawn parts of the window: song list, timeline, tracks, faders and meters."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import QMimeData, QModelIndex, QObject, QPoint, QPointF, QRect, QRectF, QRunnable, QSize, Qt, QThreadPool, QUrl, Signal
from PySide6.QtGui import (
    QColor, QCursor, QDesktopServices, QDrag, QFont, QFontMetrics, QImage, QPainter, QPen, QPixmap, QPolygonF,
)
from PySide6.QtWidgets import (
    QAbstractButton, QApplication, QCheckBox, QComboBox, QHBoxLayout, QLabel, QListWidget, QMenu,
    QSizePolicy, QSlider, QStyle, QStyledItemDelegate, QStyleOptionComboBox,
    QStylePainter, QVBoxLayout, QWidget,
)

from . import engine as eng
from .engine import stem_name
from .i18n import N_, UserError, explain, tr
from .theme import (
    ACCENT, BAR, CONTROL, EDGE, FAINT, GRID, LANE, METER, MUTE, PANEL, PLAYHEAD, SOFT, SOLO, TEXT,
    WARNING, font, mix, stem_color,
)

AUDIO_EXT = eng.AUDIO_EXT
SHOW_IN_FOLDER = N_("Show in Finder") if eng.IS_MAC else N_("Show in folder")

_MAC_DIGIT_KEYS = {0x12: 1, 0x13: 2, 0x14: 3, 0x15: 4, 0x17: 5, 0x16: 6, 0x1A: 7, 0x1C: 8, 0x19: 9}
_SHIFT_KEYS = (
    Qt.Key_Exclam, Qt.Key_At, Qt.Key_NumberSign, Qt.Key_Dollar, Qt.Key_Percent,
    Qt.Key_AsciiCircum, Qt.Key_Ampersand, Qt.Key_Asterisk, Qt.Key_ParenLeft,
)
# As in GarageBand, Return also goes to the start and C also loops.
START_KEYS = (Qt.Key_Home, Qt.Key_Return, Qt.Key_Enter)
LOOP_KEYS = (Qt.Key_L, Qt.Key_C)
PLAYER_KEYS = (Qt.Key_Space, Qt.Key_Left, Qt.Key_Right, *START_KEYS, *LOOP_KEYS)


def track_key(e) -> tuple[int, bool] | None:
    """Return (0-based track index, solo) for keys 1..9 and Shift+1..9 across layouts."""
    mods = e.modifiers()
    if mods & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
        return None
    shift = bool(mods & Qt.ShiftModifier)
    key = e.key()
    if Qt.Key_1 <= key <= Qt.Key_9:
        return key - Qt.Key_1, shift
    vk, scan = e.nativeVirtualKey(), e.nativeScanCode()
    if sys.platform == "win32":
        if 0x31 <= vk <= 0x39:
            return vk - 0x31, shift
        if not vk and 2 <= scan <= 10:
            return scan - 2, shift
    elif sys.platform == "darwin":
        if vk in _MAC_DIGIT_KEYS:
            return _MAC_DIGIT_KEYS[vk] - 1, shift
    else:
        if 10 <= scan <= 18:        # the same codes on X11 and Wayland
            return scan - 10, shift
    if shift and not vk and not scan and key in _SHIFT_KEYS:
        return _SHIFT_KEYS.index(key), True
    return None


def title_case(name: str) -> str:
    return name[:1].upper() + name[1:]


def isolated(text: str) -> str:
    """Keeps the order of a path or "48 kHz" inside a window that reads from right to left."""
    return f"\u2068{text}\u2069" if QApplication.isRightToLeft() else text


def set_margins(layout, start: int, top: int, end: int, bottom: int):
    """Margins where a line of text starts and ends. Qt mirrors a layout from right to left without them."""
    if QApplication.isRightToLeft():
        start, end = end, start
    layout.setContentsMargins(start, top, end, bottom)


def clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02}:{s % 60:02}" if s >= 3600 else f"{s // 60}:{s % 60:02}"


def long_clock(seconds: float) -> str:
    ms = max(0, round(seconds * 1000))
    return f"{ms // 60000:02}:{ms // 1000 % 60:02}.{ms % 1000:03}"


def show_db(value: float) -> str:
    return "−∞" if value <= -100 else "0.0" if abs(value) < 0.05 else f"{value:+.1f}".replace("-", "−")


def reveal_in_folder(path: Path):
    if os.name == "nt":
        subprocess.Popen(["explorer", "/select,", str(path)])
    elif eng.IS_MAC:
        subprocess.Popen(["open", "-R", str(path)])
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))


def audio_paths(mime: QMimeData, out_dir: Path) -> tuple[list[Path], int]:
    """Expand folders, with their subfolders, and count dropped items with no usable audio.
    The output folder inside a dropped one is left out: its files are stems, not songs."""
    paths = []
    skipped = 0
    for url in mime.urls():
        if not url.isLocalFile():
            skipped += 1
            continue
        path = Path(url.toLocalFile())
        try:
            if path.is_dir():
                audio = eng.folder_audio(path, {out_dir.resolve()} - {path.resolve()})
            else:
                audio = [path] if path.suffix.lower() in AUDIO_EXT and path.is_file() else []
        except OSError:
            audio = []
        if not audio:
            skipped += 1
        paths.extend(audio)
    return paths, skipped


# --------------------------------------------------------------------------------------
# Waveform data
# --------------------------------------------------------------------------------------

class Missing(UserError):
    """The file was moved or deleted."""


class Overview:
    """What the window shows about an audio file: lowest, highest and average level in each of
    BINS slices, its length and its loudness."""
    BINS = 16000

    def __init__(self, path: Path):
        try:
            with sf.SoundFile(str(path)) as f:
                step = max(1, -(-f.frames // self.BINS))
                self._measure(f.blocks(step * 64, dtype="float32", always_2d=True), step,
                              f.frames, f.samplerate, f.channels)
        except sf.LibsndfileError:
            if not path.exists():
                raise Missing("{file} isn't there any more", file=path.name) from None
            x, sr = eng.load_audio(path)            # M4A and others that need ffmpeg
            step = max(1, -(-x.shape[1] // self.BINS))
            self._measure((x[:, i:i + step * 64].T for i in range(0, x.shape[1], step * 64)),
                          step, x.shape[1], sr, len(x))

    def _measure(self, blocks, step, frames, rate, channels):
        low, high, power = [], [], []
        for b in blocks:
            starts = np.arange(0, len(b), step)
            if not len(starts):
                continue
            low.append(np.minimum.reduceat(b.min(axis=1), starts))
            high.append(np.maximum.reduceat(b.max(axis=1), starts))
            sums = np.add.reduceat(np.square(b, dtype=np.float64).mean(axis=1), starts)
            power.append(sums / np.minimum(step, len(b) - starts))
        zero = [np.zeros(1, np.float32)]
        self.low, self.high = np.concatenate(low or zero), np.concatenate(high or zero)
        power = np.concatenate(power or zero)
        self.rms = np.sqrt(power).astype(np.float32)
        self.seconds = frames / rate
        self.per_second = rate / step
        self.rate, self.channels = rate, channels
        self.peak = float(max(self.high.max(), -self.low.min()))
        self.peak_db = eng.db(self.peak)
        self.rms_db = eng.db(float(np.sqrt(power.mean())))


class Loader(QObject):
    """Measures files in the background and remembers the results."""
    ready = Signal(object, object)      # path, what `measure` returned or its Exception

    def __init__(self, measure, threads: int, parent=None):
        super().__init__(parent)
        self.measure = measure
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(threads)
        self.known: dict[Path, object] = {}
        self.pending: set[Path] = set()
        self._waiting: list[Path] = []      # the pending ones that no thread has started on
        self._lock = threading.Lock()
        self.ready.connect(self._store)

    def request(self, path: Path, first: bool = False):
        """Measure a file, before all others that are waiting if `first`."""
        if path in self.known:
            self.ready.emit(path, self.known[path])
            return
        with self._lock:
            new = path not in self.pending
            if new:
                self.pending.add(path)
                self._waiting.append(path)
            if first and path in self._waiting:
                self._waiting.remove(path)
                self._waiting.insert(0, path)
        if new:
            self.pool.start(_Measure(self))

    def next(self) -> Path:
        with self._lock:
            return self._waiting.pop(0)

    def forget(self, paths):
        for p in paths:
            self.known.pop(p, None)

    def _store(self, path, result):
        self.pending.discard(path)
        if not isinstance(result, Exception):
            self.known[path] = result

    def close(self):
        self.pool.clear()
        self.pool.waitForDone()


class _Measure(QRunnable):
    def __init__(self, loader):
        super().__init__()
        self.loader = loader

    def run(self):
        path = self.loader.next()
        try:
            result = self.loader.measure(path)
        except Exception as e:
            result = e
        self.loader.ready.emit(path, result)


# --------------------------------------------------------------------------------------
# Timeline
# --------------------------------------------------------------------------------------

class Timeline(QObject):
    """The part of the song that all lanes show, the playhead and the loop."""
    changed = Signal()              # zoom, scroll, loop or length
    moved = Signal(float, float)    # playhead: from, to
    seek = Signal(float)            # seconds
    loop_changed = Signal()
    MAX_ZOOM = 24

    def __init__(self, parent=None):
        super().__init__(parent)
        self.length = self.start = self.span = self.pos = 0.0
        self.loop: tuple[float, float] | None = None
        self.loop_on = False

    def set_length(self, seconds: float):
        if seconds != self.length:
            self.length = self.span = seconds
            self.start = 0.0
            self.changed.emit()

    def reset(self):
        self.length = self.start = self.span = self.pos = 0.0
        self.loop, self.loop_on = None, False
        self.changed.emit()
        self.loop_changed.emit()

    def set_pos(self, t: float):
        old, self.pos = self.pos, t
        if self.span and self.span < self.length and not self.start <= t <= self.start + self.span:
            self.view(t - self.span * 0.05, self.span)      # turn the page
        self.moved.emit(old, t)

    def view(self, start: float, span: float):
        span = min(max(span, self.length / self.MAX_ZOOM), self.length)
        start = min(max(start, 0.0), self.length - span)
        if (start, span) != (self.start, self.span):
            self.start, self.span = start, span
            self.changed.emit()

    def zoom(self, factor: float, around: float | None = None):
        """Zoom in (factor above 1) or out, keeping the time `around` in its place."""
        if not self.length:
            return
        t = self.start + self.span / 2 if around is None else around
        span = min(max(self.span / factor, self.length / self.MAX_ZOOM), self.length)
        self.view(t - (t - self.start) * span / self.span, span)

    def set_loop(self, loop: tuple[float, float] | None, on: bool):
        self.loop, self.loop_on = loop, on and loop is not None
        self.changed.emit()
        self.loop_changed.emit()

    def x(self, t: float, width: int) -> float:
        return (t - self.start) / self.span * width if self.span else 0.0

    def t(self, x: float, width: int) -> float:
        return min(max(self.start + x / max(1, width) * self.span, 0.0), self.length)

    def step(self, width: int) -> float:
        """Seconds between two labels on the ruler."""
        for s in (0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600):
            if not self.span or s / self.span * width >= 70:
                return s
        return 1800

    def wheel(self, e, width: int) -> bool:
        """Pinch, or Ctrl / Cmd and the wheel, zooms. Sideways scrolls. True when used."""
        d = e.pixelDelta() if not e.pixelDelta().isNull() else e.angleDelta() / 2
        if e.modifiers() & Qt.ControlModifier:
            self.zoom(1.003 ** d.y(), self.t(e.position().x(), width))
        elif abs(d.x()) > abs(d.y()) or e.modifiers() & Qt.ShiftModifier:
            self.view(self.start - (d.x() or d.y()) / max(1, width) * self.span, self.span)
        else:
            return False
        return True


class TimeArea(QWidget):
    """A widget as wide as the lanes, that shows the playhead."""

    def __init__(self, timeline: Timeline):
        super().__init__()
        self.timeline = timeline
        timeline.changed.connect(self.update)
        timeline.moved.connect(self._moved)

    def _moved(self, old: float, new: float):
        for t in (old, new):
            self.update(int(self.timeline.x(t, self.width())) - 7, 0, 15, self.height())

    def wheelEvent(self, e):
        e.accept() if self.timeline.wheel(e, self.width()) else e.ignore()

    def event(self, e):
        if e.type() == e.Type.NativeGesture and e.gestureType() == Qt.ZoomNativeGesture:
            self.timeline.zoom(1 + e.value(), self.timeline.t(e.position().x(), self.width()))
            return True
        return super().event(e)


class Ruler(TimeArea):
    """Times. Click to jump, drag to mark a loop."""

    def __init__(self, timeline: Timeline):
        super().__init__(timeline)
        self.setFixedHeight(26)
        self.setToolTip(tr("Click to jump, drag to loop a part"))
        self._press: float | None = None
        self._dragged = False

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.timeline.length:
            self._press, self._dragged = e.position().x(), False

    def mouseMoveEvent(self, e):
        if self._press is None:
            return
        if abs(e.position().x() - self._press) > 5:
            self._dragged = True
        if self._dragged:
            a, b = sorted(self.timeline.t(x, self.width()) for x in (self._press, e.position().x()))
            self.timeline.set_loop((a, max(b, a + 0.1)), True)

    def mouseReleaseEvent(self, e):
        if self._press is not None and not self._dragged:
            self.timeline.seek.emit(self.timeline.t(e.position().x(), self.width()))
        self._press = None

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setLayoutDirection(Qt.LeftToRight)        # time runs to the right in every language
        tl, w, h = self.timeline, self.width(), self.height()
        p.fillRect(self.rect(), QColor(BAR))
        if tl.length:
            if tl.loop:
                a, b = (tl.x(t, w) for t in tl.loop)
                p.fillRect(QRectF(a, 0, b - a, h), QColor(ACCENT) if tl.loop_on else QColor(CONTROL))
            step = tl.step(w)
            p.setFont(font(10, tabular=True))
            for i in range(int(tl.start / step * 5), int((tl.start + tl.span) / step * 5) + 2):
                x = tl.x(i * step / 5, w)
                p.fillRect(QRectF(x, h - (9 if i % 5 == 0 else 4), 1, 9), QColor(FAINT))
                if i % 5 == 0:
                    t = i * step / 5
                    p.setPen(QColor(SOFT if not (tl.loop_on and tl.loop[0] <= t <= tl.loop[1]) else "#ffffff"))
                    p.drawText(QRectF(x + 5, 2, 70, 14), Qt.AlignVCenter,
                               clock(t) + (f"{t % 1:.1f}"[1:] if step < 1 else ""))
            x = tl.x(tl.pos, w)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(PLAYHEAD))
            p.drawPolygon(QPolygonF([QPointF(x - 5, h - 9), QPointF(x + 6, h - 9), QPointF(x + 0.5, h - 1)]))
        p.fillRect(QRectF(0, h - 1, w, 1), QColor(EDGE))


class Lane(TimeArea):
    """The waveform of one track: peaks, and inside them the average level."""

    def __init__(self, timeline: Timeline, color: str):
        super().__init__(timeline)
        self.color = color
        self.overview: Overview | None = None
        self.scale = 1.0
        self.gain = 1.0
        self.dimmed = False
        self.progress: float | None = None      # of the split, 0..1
        self.message = ""
        self._image = None
        self._image_key = None
        self.setAttribute(Qt.WA_OpaquePaintEvent)

    def set_state(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.timeline.length:
            self.timeline.seek.emit(self.timeline.t(e.position().x(), self.width()))

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton and self.timeline.length:
            self.timeline.seek.emit(self.timeline.t(e.position().x(), self.width()))

    def _waveform(self) -> QImage:
        tl, o = self.timeline, self.overview
        ratio = self.devicePixelRatioF()
        w, h = max(1, round(self.width() * ratio)), max(1, round(self.height() * ratio))
        key = (w, h, tl.start, tl.span, id(o), self.scale, self.gain, self.dimmed)
        if key == self._image_key:
            return self._image
        edges = ((tl.start + np.arange(w + 1) / w * tl.span) * o.per_second).astype(int)
        inside = edges[:-1] < len(o.high)
        at = np.minimum(edges, len(o.high))[:-1][inside]
        end = max(int(min(edges[-1], len(o.high))), int(at[-1]) + 1) if len(at) else 0
        zoom = (h / 2 - 3 * ratio) * self.gain / max(self.scale, 1e-6)

        def columns(values, combine):
            col = np.zeros(w, np.float32)
            if len(at):
                col[inside] = combine.reduceat(values[:end], at)
            return np.clip(col * zoom, -h / 2 + ratio, h / 2 - ratio)

        y = (h / 2 - 0.5 - np.arange(h, dtype=np.float32))[:, None]
        half = 0.5 * ratio                      # silence is still a thin line
        high, low = np.maximum(columns(o.high, np.maximum), half), np.minimum(columns(o.low, np.minimum), -half)
        rms = columns(o.rms, np.maximum)
        peaks = np.clip(np.minimum(high - y, y - low) + 0.5, 0, 1)
        body = np.clip(rms - np.abs(y) + 0.5, 0, 1) * peaks
        color = mix(self.color, "#6b7078", 0.65).name() if self.dimmed else self.color
        outer, inner = mix(color, LANE, 0.62 if self.dimmed else 0.42), mix(color, LANE, 0.4 if self.dimmed else 0)
        rgba = np.empty((h, w, 4), np.uint8)
        for i, (a, b) in enumerate(zip((outer.blue(), outer.green(), outer.red()),
                                       (inner.blue(), inner.green(), inner.red()))):
            rgba[..., i] = (a + (b - a) * body) * peaks         # premultiplied
        rgba[..., 3] = peaks * 255
        self._image = QImage(rgba.data, w, h, 4 * w, QImage.Format_ARGB32_Premultiplied).copy()
        self._image.setDevicePixelRatio(ratio)
        self._image_key = key
        return self._image

    def paintEvent(self, e):
        p = QPainter(self)
        tl, w, h = self.timeline, self.width(), self.height()
        p.fillRect(e.rect(), QColor(LANE))
        if tl.length:
            step = tl.step(w)
            for i in range(int(tl.start / step), int((tl.start + tl.span) / step) + 1):
                p.fillRect(QRectF(tl.x(i * step, w), 0, 1, h), QColor(GRID))
            if tl.loop and tl.loop_on:
                a, b = (tl.x(t, w) for t in tl.loop)
                tint = QColor(ACCENT); tint.setAlphaF(0.13)
                p.fillRect(QRectF(a, 0, b - a, h), tint)
        p.fillRect(QRectF(0, h // 2, w, 1), QColor(GRID))
        if self.overview and tl.span:
            p.drawImage(QPointF(0, 0), self._waveform())
        if self.progress is not None and tl.length:
            x = tl.x(self.progress * tl.length, w)
            veil = QColor(LANE); veil.setAlphaF(0.72)
            p.fillRect(QRectF(x, 0, w - x, h), veil)
            p.fillRect(QRectF(x, 0, 1, h), QColor(ACCENT))
        if self.message:
            p.setPen(QColor(FAINT))
            p.setFont(font(12))
            p.drawText(self.rect().adjusted(14, 0, -14, 0), Qt.AlignVCenter | Qt.AlignLeft, self.message)
        if tl.length:
            p.fillRect(QRectF(int(tl.x(tl.pos, w)), 0, 1, h), QColor(PLAYHEAD))
        p.fillRect(QRectF(0, h - 1, w, 1), QColor(EDGE))


# --------------------------------------------------------------------------------------
# Controls
# --------------------------------------------------------------------------------------

class Meter(QWidget):
    """Left and right peak level from -60 to 0 dB, with a slow fall."""
    FALL = 26       # dB per second

    def __init__(self, vertical: bool = True):
        super().__init__()
        self.vertical = vertical
        self.db = [-60.0, -60.0]
        self.clipped = False
        self._time = 0.0
        if vertical:
            self.setFixedWidth(11)
            self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        else:
            self.setFixedSize(124, 11)
            self.setToolTip(tr("Output level. The right end lights up when the output clips: click to clear."))

    def feed(self, peaks: tuple[float, float] | None):
        now = time.monotonic()
        fall = self.FALL * min(now - self._time, 0.2)
        self._time = now
        new = [max(-60.0, eng.db(v)) for v in (peaks or (0.0, 0.0))]
        db = [max(a, b - fall) for a, b in zip(new, self.db)]
        if peaks and max(peaks) > 1.0 and not self.clipped:
            self.clipped = True
            self.update()
        if db != self.db:
            self.db = db
            self.update()

    def silence(self):
        self.db = [-60.0, -60.0]
        self.update()

    def mousePressEvent(self, _):
        self.clipped = False
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(EDGE))
        long = (h if self.vertical else w - 8) - 2
        thick = ((w if self.vertical else h) - 3) / 2
        for ch, db in enumerate(self.db):
            for lo, hi, color in ((-60, -12, METER[0]), (-12, -3, METER[1]), (-3, 0, METER[2])):
                a, full, b = ((v + 60) / 60 * long for v in (lo, hi, min(max(db, lo), hi)))
                for start, end, c in ((a, full, mix(color, LANE, 0.84)), (a, b, QColor(color))):
                    across = 1 + ch * (thick + 1)
                    p.fillRect(QRectF(across, 1 + long - end, thick, end - start) if self.vertical
                               else QRectF(1 + start, across, end - start, thick), c)
        if not self.vertical:
            p.fillRect(QRectF(w - 7, 1, 6, h - 2), QColor(METER[2]) if self.clipped else mix(METER[2], LANE, 0.8))


class Fader(QSlider):
    """Level in dB, from silence to +6. Double-click for 0 dB."""

    def __init__(self, name: str):
        super().__init__(Qt.Horizontal)
        self.setRange(-120, 12)         # half dB steps
        self.setValue(0)
        self.setPageStep(6)
        self.setFocusPolicy(Qt.TabFocus)
        self.setLayoutDirection(Qt.LeftToRight)
        self.setAccessibleName(name)
        self.setToolTip(tr("Level while listening. The files aren't changed. Double-click for 0 dB."))

    def db(self) -> float:
        return -120.0 if self.value() == self.minimum() else self.value() / 2

    def gain(self) -> float:
        return 0.0 if self.value() == self.minimum() else 10 ** (self.db() / 20)

    def mouseDoubleClickEvent(self, _):
        self.setValue(0)

    def wheelEvent(self, e):
        e.ignore()


class Title(QLabel):
    """One line of text, shortened with an ellipsis when it doesn't fit."""

    def __init__(self, px: int, weight: QFont.Weight):
        super().__init__()
        self.setTextFormat(Qt.PlainText)
        self.setFont(font(px, weight))
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setPen(self.palette().windowText().color())
        text = QFontMetrics(self.font()).elidedText(self.text(), Qt.ElideRight, self.width())
        p.drawText(self.rect(), Qt.AlignLeft | Qt.AlignVCenter, isolated(text))


class SmallButton(QAbstractButton):
    """A drawn button: a letter (mute, solo) or an icon (transport)."""

    def __init__(self, face: str, tip: str, on_color: str = ACCENT, size: tuple[int, int] = (22, 18),
                 checkable: bool = True):
        super().__init__()
        self.face, self.on_color = face, on_color
        self.setCheckable(checkable)
        self.setToolTip(tip)
        self.setAccessibleName(tip)
        self.setFixedSize(*size)
        self.setFocusPolicy(Qt.TabFocus)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        on = self.isChecked()
        p.setPen(QPen(QColor(ACCENT if self.hasFocus() else EDGE), 1))
        p.setBrush(QColor(self.on_color) if on else QColor("#42474f" if self.underMouse() and self.isEnabled()
                                                           else CONTROL))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 3, 3)
        ink = QColor(EDGE if on and len(self.face) == 1 else "#ffffff" if on else TEXT if self.isEnabled() else FAINT)
        if len(self.face) == 1:
            p.setPen(ink)
            p.setFont(font(11, QFont.DemiBold))
            p.drawText(self.rect(), Qt.AlignCenter, self.face)
            return
        p.translate(self.width() / 2, self.height() / 2)
        p.setPen(Qt.NoPen)
        p.setBrush(ink)
        if self.face == "play":
            p.drawPolygon(QPolygonF([QPointF(-4.5, -6.5), QPointF(-4.5, 6.5), QPointF(6.5, 0)]))
        elif self.face == "pause":
            p.drawRect(QRectF(-5, -6, 3.5, 12))
            p.drawRect(QRectF(1.5, -6, 3.5, 12))
        elif self.face == "start":
            p.drawRect(QRectF(-6, -5.5, 2, 11))
            p.drawPolygon(QPolygonF([QPointF(6, -5.5), QPointF(6, 5.5), QPointF(-3, 0)]))
        elif self.face == "loop":
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(ink, 1.6))
            p.drawRoundedRect(QRectF(-7, -4.5, 14, 9), 4.5, 4.5)
            p.setPen(Qt.NoPen)
            p.setBrush(ink)
            p.drawPolygon(QPolygonF([QPointF(-1.5, -8), QPointF(-1.5, -1), QPointF(3.5, -4.5)]))


class Check(QCheckBox):
    def __init__(self, text: str, tip: str = ""):
        super().__init__(text)
        self.setToolTip(tip)

    def sizeHint(self):
        return QSize(QFontMetrics(self.font()).horizontalAdvance(self.text()) + 26, 22)

    def minimumSizeHint(self):
        return self.sizeHint()

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        on, live = self.isChecked(), self.isEnabled()
        box = QRectF(self.width() - 14.5 if self.isRightToLeft() else 0.5, self.height() / 2 - 7, 14, 14)
        p.setPen(QPen(QColor(ACCENT if self.hasFocus() else EDGE), 1))
        p.setBrush(QColor(ACCENT) if on and live else QColor(CONTROL))
        p.drawRoundedRect(box, 3, 3)
        if on:
            p.setPen(QPen(QColor("#ffffff" if live else FAINT), 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPolyline(QPolygonF([box.topLeft() + d for d in
                                      (QPointF(3.3, 7.3), QPointF(6, 10), QPointF(10.8, 4.2))]))
        p.setPen(QColor(TEXT if live else FAINT))
        text = QStyle.visualRect(self.layoutDirection(), self.rect(), self.rect().adjusted(22, 0, 0, 0))
        p.drawText(text, Qt.AlignVCenter, self.text())


class ComboBox(QComboBox):
    def __init__(self, name: str):
        super().__init__()
        self.setAccessibleName(name)
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(4)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def showPopup(self):
        # As wide as its longest text, which can be longer than the box in some languages.
        self.view().setMinimumWidth(self.view().sizeHintForColumn(0) + 16)
        super().showPopup()

    def wheelEvent(self, e):
        e.ignore()          # scrolling the page must not change a setting

    def paintEvent(self, _):
        p = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        opt.currentText = self.fontMetrics().elidedText(opt.currentText, Qt.ElideRight, self.width() - 48)
        p.drawComplexControl(QStyle.CC_ComboBox, opt)
        p.drawControl(QStyle.CE_ComboBoxLabel, opt)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(SOFT if self.isEnabled() else FAINT), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        x, y = self.width() - 15, self.height() / 2 - 1.5
        p.drawPolyline(QPolygonF([QPoint(x, 0), QPoint(x + 3, 3), QPoint(x + 6, 0)]).translated(0, y))


# --------------------------------------------------------------------------------------
# Tracks
# --------------------------------------------------------------------------------------

class TrackHeader(QWidget):
    """Name and controls of a track. Dragging it hands the audio file to a DAW or a folder."""
    WIDTH = 236

    def __init__(self, name: str, path: Path | None, child: bool):
        super().__init__()
        self.name, self.path, self.child = name, path, child
        self.present = path is not None and path.is_file()
        self.dimmed = not self.present
        self._press: QPoint | None = None
        self.setFixedWidth(self.WIDTH)
        if self.present:
            self.setCursor(Qt.OpenHandCursor)

    def paintEvent(self, _):
        p = QPainter(self)
        w, h = self.width(), self.height()
        if self.isRightToLeft():
            p.translate(w, 0)
            p.scale(-1, 1)
        p.fillRect(self.rect(), QColor(PANEL))
        color = QColor(stem_color(self.name)) if not self.dimmed else mix(stem_color(self.name), PANEL, 0.55)
        p.fillRect(QRect(12 if self.child else 0, 0, 4, h - 1), color)
        p.fillRect(QRect(0, h - 1, w, 1), QColor(EDGE))
        p.fillRect(QRect(w - 1, 0, 1, h), QColor(EDGE))

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.present:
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


class Track(QWidget):
    """Header and lane of the song, a stem, or (without a path) a stem that is still to come."""
    changed = Signal()
    save_requested = Signal(object)

    def __init__(self, timeline: Timeline, name: str, path: Path | None = None, full: bool = False,
                 child: bool = False, key: int | None = None):
        super().__init__()
        self.name, self.path, self.full = name, path, full
        self.head = TrackHeader(name, path, child)
        self.present = self.head.present         # there is a file to play
        self.lane = Lane(timeline, stem_color(name))
        self.setMinimumHeight(56)
        self.setMaximumHeight(104)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self.head)
        row.addWidget(self.lane, 1)

        self.title = Title(13, QFont.DemiBold)
        self.title.setText(title_case(stem_name(name)))
        self.note = QLabel()
        self.note.setObjectName("soft")
        self.note.setFont(font(11, tabular=True))
        self.mute = SmallButton("M", "", MUTE)
        self.solo = SmallButton("S", "", SOLO)
        self.set_key(key)
        self.fader = Fader(tr("Level of {stem}", stem=stem_name(name)))
        self.readout = QLabel()
        self.readout.setFont(font(11, tabular=True))
        self.readout.setObjectName("soft")
        self.readout.setFixedWidth(34)
        self.readout.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.meter = Meter()

        top = QHBoxLayout(); top.setSpacing(6)
        top.addWidget(self.title, 1); top.addWidget(self.note)
        low = QHBoxLayout(); low.setSpacing(4)
        low.addWidget(self.mute); low.addWidget(self.solo); low.addSpacing(4)
        low.addWidget(self.fader, 1); low.addWidget(self.readout)
        text = QVBoxLayout(); text.setSpacing(5)
        text.addStretch(1); text.addLayout(top); text.addLayout(low); text.addStretch(1)
        inner = QHBoxLayout(self.head)
        set_margins(inner, 26 if child else 14, 4, 7, 5)
        inner.setSpacing(8)
        inner.addLayout(text, 1); inner.addWidget(self.meter)

        if not self.present:
            for w in (self.mute, self.solo, self.fader, self.readout, self.meter, self.note):
                w.hide()
            self.title.setObjectName("soft")
            if path is not None:
                self.note.setText(tr("Not found"))
                self.note.show()
        elif full:
            self.mute.setChecked(True)          # its parts are playing already
        self.mute.toggled.connect(self.changed)
        self.solo.toggled.connect(self.changed)
        self.fader.valueChanged.connect(self._fader_moved)
        self._fader_moved()

    def set_key(self, key: int | None):
        n = key if key is not None and 1 <= key <= 9 else None
        stem = stem_name(self.name)
        for btn, text, mod in (
            (self.mute, tr("Mute {stem}", stem=stem), ""),
            (self.solo, tr("Solo {stem}", stem=stem), "Shift+"),
        ):
            tip = text + (f" ({mod}{n})" if n else "")
            btn.setToolTip(tip)
            btn.setAccessibleName(tip)

    def mix(self) -> tuple[bool, bool, int]:
        """Mute, solo and the fader's position, for set_mix()."""
        return self.mute.isChecked(), self.solo.isChecked(), self.fader.value()

    def set_mix(self, mute: bool, solo: bool, level: int):
        self.mute.setChecked(mute)
        self.solo.setChecked(solo)
        self.fader.setValue(level)

    def _fader_moved(self):
        self.readout.setText(show_db(self.fader.db()))
        self.changed.emit()

    def contextMenuEvent(self, e):
        if not self.present:
            return
        menu = QMenu(self)
        if self.name != "original":
            menu.addAction(tr("Save as…"), lambda: self.save_requested.emit(self))
        menu.addAction(tr(SHOW_IN_FOLDER), lambda: reveal_in_folder(self.path))
        menu.exec(e.globalPos())

    def show_overview(self, o):
        if isinstance(o, Exception):
            self.note.setText(tr("Not found") if isinstance(o, Missing) else tr("Unreadable"))
            self.lane.set_state(message=explain(o))
            return
        self.lane.set_state(overview=o, message="")
        tip = tr("{rate} kHz, peak {peak} dBFS, average {average} dBFS",
                 rate=f"{o.rate / 1000:g}", peak=f"{o.peak_db:.1f}", average=f"{o.rms_db:.1f}")
        if o.rms_db < -60:
            self.note.setText(tr("Silent"))
            tip = tr("Almost silent, so probably not in this song") + "\n" + tip
        else:
            self.note.setText(f"{show_db(o.peak_db)} dB")
        if self.full:
            tip = tr("The parts below in one piece. Muted, because they are playing already.") + "\n" + tip
        self.head.setToolTip(tip + "\n" + tr("Drag into your DAW or a folder. Right-click for more."))

    def set_audible(self, on: bool):
        self.head.dimmed = not on
        self.head.update()
        self.lane.set_state(dimmed=not on, gain=self.fader.gain())


# --------------------------------------------------------------------------------------
# Song list
# --------------------------------------------------------------------------------------

SONG = Qt.UserRole + 1


class SongDelegate(QStyledItemDelegate):
    def sizeHint(self, option, index):
        return QSize(100, 46)

    def paint(self, p, option, index):
        s = index.data(SONG)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        r = option.rect
        chosen = bool(option.state & QStyle.State_Selected)
        p.fillRect(r, QColor("#33435a") if chosen else QColor(BAR) if option.state & QStyle.State_MouseOver
                   else QColor(PANEL))
        if chosen and option.widget.tabbed:
            p.setPen(QColor(ACCENT))
            p.drawRect(QRectF(r).adjusted(0.5, 0.5, -0.5, -1.5))
        p.fillRect(QRect(r.x(), r.bottom(), r.width(), 1), QColor(EDGE))
        x, y, w = r.x() + 12, r.y() + 6, r.width() - 24
        name = font(13, QFont.Medium)
        p.setFont(name)
        p.setPen(QColor(TEXT))
        p.drawText(QRect(x, y, w, 17), Qt.AlignVCenter,
                   QFontMetrics(name).elidedText(s.path.stem, Qt.ElideRight, w))
        y += 17
        small = font(11, tabular=True)
        p.setFont(small)
        color, right = SOFT, s.status
        if s.state == "running":
            right, color = f"{s.progress:.0%}", TEXT
            p.fillRect(QRectF(r.x(), r.bottom() - 2, r.width(), 2), QColor(LANE))
            p.fillRect(QRectF(r.x(), r.bottom() - 2, r.width() * s.progress, 2), QColor(ACCENT))
        elif s.state == "done":
            right = tr("{n} stems", n=len(s.result.stems) - len(s.result.full_stems))
            color = METER[0]
        elif s.state == "unavailable":
            right, color = tr("Stems missing"), WARNING
        elif s.state == "failed":
            right, color = tr("Failed"), WARNING
        p.setPen(QColor(SOFT))
        small = QFontMetrics(small)
        info = small.elidedText(s.info(), Qt.ElideRight, w - small.horizontalAdvance(right) - 8)
        p.drawText(QRect(x, y, w, 16), Qt.AlignVCenter, isolated(info))
        p.setPen(QColor(color))
        p.drawText(QRect(x, y, w, 16), Qt.AlignVCenter | Qt.AlignRight, right)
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
        self.setAccessibleName(tr("Songs"))
        self.setDragDropMode(QListWidget.InternalMove)

    def startDrag(self, _):
        """Qt's own version can't pack a SongEntry, and its solid picture hides where the song would go."""
        r = self.visualItemRect(self.currentItem())
        song = self.viewport().grab(r)
        picture = QPixmap(song.size())
        picture.setDevicePixelRatio(song.devicePixelRatio())
        picture.fill(Qt.transparent)
        p = QPainter(picture)
        p.setOpacity(0.6)
        p.drawPixmap(0, 0, song)
        p.end()
        mime = QMimeData()
        mime.setData(self.mimeTypes()[0], b"")      # songs only move within the list, so the kind is enough
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.setPixmap(picture)
        drag.setHotSpot(self.viewport().mapFromGlobal(QCursor.pos()) - r.topLeft())
        drag.exec(Qt.MoveAction)

    def move_current(self, step: int):
        r = self.currentRow()
        if r >= 0 and 0 <= r + step < self.count():
            # Qt wants the row that the song goes in front of, counted before the move.
            self.model().moveRow(QModelIndex(), r, QModelIndex(), r + step + (step > 0))
            self.scrollToItem(self.currentItem())

    def focusInEvent(self, e):
        self.tabbed = e.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason)
        super().focusInEvent(e)

    def focusOutEvent(self, e):
        self.tabbed = False
        super().focusOutEvent(e)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.remove_requested.emit()
        elif e.modifiers() & Qt.AltModifier and e.key() in (Qt.Key_Up, Qt.Key_Down):
            self.move_current(1 if e.key() == Qt.Key_Down else -1)
        elif e.key() in PLAYER_KEYS or track_key(e) is not None:
            e.ignore()          # these are for the window
        else:
            super().keyPressEvent(e)
