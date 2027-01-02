"""Stem Splitter - desktop UI (PySide6)."""
from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import soundfile as sf
from PySide6.QtCore import (
    QByteArray, QLibraryInfo, QLocale, QObject, QSettings, Qt, QThread, QTimer, QTranslator, QUrl, Signal,
)
from PySide6.QtGui import QAction, QActionGroup, QColor, QDesktopServices, QFont, QIcon, QKeySequence, QPainter
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel,
    QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QScrollArea, QScrollBar, QSizePolicy, QSplitter, QVBoxLayout, QWidget,
)

from . import engine as eng
from . import i18n, theme
from .i18n import N_, explain, tr
from .music import Music, analyze
from .player import MASTER, Player, export_mix
from .theme import SOFT, TEXT, font
from .timeleft import TimeLeft
from .update import UpdateCheck
from .widgets import (
    AUDIO_EXT, LOOP_KEYS, SONG, START_KEYS, Check, ComboBox, Fader, Loader, Meter, Overview, Ruler,
    SmallButton, SongList, Timeline, Title, Track, TrackHeader, audio_paths, clock, isolated, long_clock,
    set_margins, show_db, track_key,
)

REPO = "https://github.com/hmcelik/stem-splitter"

# Short names for the engine's presets, whose descriptions are shown below the list.
MODES = {"max6": N_("6 stems, maximum"), "sw6": N_("6 stems, faster"), "demucs4": N_("4 stems, Demucs"),
         "vox2": N_("Vocals / instrumental")}


# --------------------------------------------------------------------------------------
# Worker
# --------------------------------------------------------------------------------------

class QtLogHandler(logging.Handler):
    def __init__(self, signal):
        super().__init__()
        self.signal = signal
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record):
        try:
            self.signal.emit(self.format(record))
        except Exception:
            pass


# What the engine reports during a pass: number, count, name, then percent or download
PASS = re.compile(r"Pass (\d+)/(\d+) - (.*?)(?: - (?:(\d+)%|downloading (.*)))?")


def pass_name(name: str) -> str:
    """What a pass does, in the window's language."""
    if m := re.fullmatch(r"(vocals|instruments|(\d) stems) \((.*)\)", name):
        what = (tr("{n} stems", n=m[2]) if m[2] else eng.stem_name("vocals") if m[1] == "vocals"
                else tr("instruments"))
        return f"{what} ({tr(m[3])})"
    if m := re.fullmatch("Removing reverb from (.*)", name):
        return tr("Removing reverb from {stem}", stem=eng.stem_name(m[1]))
    return eng.stem_name(name) if name == "vocals" else tr(name)


class Worker(QObject):
    progress = Signal(int, float, str)        # job index, fraction, message
    job_done = Signal(int, object)            # job index, Result
    job_failed = Signal(int, str)
    all_done = Signal()
    log = Signal(str)

    def __init__(self, engine: eng.Engine, jobs: list[eng.Job]):
        super().__init__()
        self.engine = engine
        self.jobs = jobs            # None: taken out before its turn
        self._begun = -1            # index of the last job that was started
        self._lock = threading.Lock()
        self._stop = False

    def stop(self):
        self._stop = True
        self.engine.cancel()

    def skip(self, i: int) -> bool:
        """Take out a job that hasn't started. False when it's too late. Called from the window's thread."""
        with self._lock:
            if i <= self._begun:
                return False
            self.jobs[i] = None
            return True

    def sort(self, rows: list[int | None]) -> list[int | None]:
        """Put the jobs that haven't started in the order of their rows in the song list, and return
        the rows in the new order of the jobs. Called from the window's thread."""
        with self._lock:
            first = self._begun + 1
            order = sorted(range(first, len(self.jobs)), key=lambda j: (rows[j] is None, rows[j] or 0))
            self.jobs[first:] = [self.jobs[j] for j in order]
            return rows[:first] + [rows[j] for j in order]

    def run(self):
        handler = QtLogHandler(self.log)
        handler.setLevel(logging.INFO)
        root = logging.getLogger()
        root.addHandler(handler)
        try:
            for i, _ in enumerate(self.jobs):
                if self._stop:
                    break
                with self._lock:
                    self._begun = i
                    job = self.jobs[i]
                if job is None:
                    continue
                try:
                    res = self.engine.run(job, lambda f, m, i=i: self.progress.emit(i, f, m))
                    self.job_done.emit(i, res)
                except eng.Cancelled:
                    self.job_failed.emit(i, "Cancelled")
                    break
                except Exception as e:
                    self.log.emit(traceback.format_exc())
                    self.job_failed.emit(i, explain(e))
        finally:
            root.removeHandler(handler)
            self.all_done.emit()


# --------------------------------------------------------------------------------------
# Small parts
# --------------------------------------------------------------------------------------

@dataclass
class SongEntry:
    path: Path
    state: str = "new"      # new, waiting, running, done, unavailable, failed, cancelled
    status: str = ""
    length: str = ""        # once measured
    music: Music = Music(None)
    progress: float = 0.0
    started: float = 0.0
    time_left: TimeLeft = field(default_factory=TimeLeft)
    job: eng.Job | None = None
    result: eng.Result | None = None
    folder: Path | None = None      # where its stems go, chosen at the first split
    mix: dict[str, tuple[bool, bool, int]] = field(default_factory=dict)    # Track.mix() of every track

    def set(self, state: str, status: str):
        self.state, self.status = state, status

    def set_split(self):
        """The song has stems. They can be moved or deleted at any time, also by hand."""
        self.set("unavailable" if self.result.missing else "done", "")

    def info(self) -> str:
        """For the song list: length and tempo as far as they are known."""
        tempo = self.music.tempo
        return "   ".join(filter(None, (self.length or self.path.suffix[1:].upper(), tempo and f"{tempo:.0f} BPM")))


class TimeDisplay(QWidget):
    """Position and length, like the counter of a tape machine."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(170, 32)
        self.now, self.length = 0.0, 0.0

    def show_time(self, now: float, length: float):
        self.now, self.length = now, length
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setLayoutDirection(Qt.LeftToRight)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QColor(theme.EDGE))
        p.setBrush(QColor(theme.LANE))
        p.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 3, 3)
        p.setPen(QColor(TEXT if self.length else theme.FAINT))
        p.setFont(font(18, QFont.Medium, tabular=True))
        p.drawText(self.rect().adjusted(12, 0, 0, 0), Qt.AlignVCenter, long_clock(self.now))
        p.setPen(QColor(SOFT if self.length else theme.FAINT))
        p.setFont(font(12, tabular=True))
        p.drawText(self.rect().adjusted(0, 1, -12, 0), Qt.AlignVCenter | Qt.AlignRight, clock(self.length))


class MusicDisplay(QWidget):
    """The tempo, next to the time."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(80, 32)
        self.show_music(Music(None))

    def show_music(self, music: Music):
        self.tempo = f"{music.tempo:.0f} BPM" if music.tempo else "– BPM"
        self.known = bool(music.tempo)
        self.setToolTip(tr("Tempo, estimated from the sound. It can also be half or twice as fast."))
        self.setAccessibleName(self.tempo)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QColor(theme.EDGE))
        p.setBrush(QColor(theme.LANE))
        p.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 3, 3)
        p.setFont(font(11, QFont.Medium, tabular=True))
        p.setPen(QColor(TEXT if self.known else theme.FAINT))
        p.drawText(self.rect(), Qt.AlignCenter, isolated(self.tempo))


def label(text: str = "", soft: bool = False, px: int = 13, weight=QFont.Normal, wrap: bool = False) -> QLabel:
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setFont(font(px, weight))
    w.setWordWrap(wrap)
    if soft:
        w.setObjectName("soft")
    return w


def button(text: str, action, kind: str = "") -> QPushButton:
    w = QPushButton(text)
    if kind:
        w.setObjectName(kind)
    if kind == "primary":
        w.setFont(font(13, QFont.DemiBold))
    w.setFocusPolicy(Qt.TabFocus)       # a click must not take the space bar away from the player
    w.clicked.connect(lambda: action())
    return w


def bar(height: int) -> tuple[QWidget, QHBoxLayout]:
    w = QWidget()
    w.setObjectName("bar")
    w.setFixedHeight(height)
    lay = QHBoxLayout(w)
    lay.setContentsMargins(10, 0, 10, 0)
    lay.setSpacing(6)
    return w, lay


def line(vertical: bool = False) -> QFrame:
    w = QFrame()
    w.setStyleSheet(f"background: {theme.EDGE};")
    w.setFixedWidth(1) if vertical else w.setFixedHeight(1)
    return w


def column(*parts) -> QWidget:
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    for part in parts:
        lay.addLayout(part) if isinstance(part, QHBoxLayout) else lay.addWidget(part)
    return w


# --------------------------------------------------------------------------------------
# Downloaded models
# --------------------------------------------------------------------------------------

def model_name(file: str) -> tuple[str, str]:
    """A model's name and what it's for. The second is empty for one that the app doesn't know."""
    if file in eng.VOCAL_MODELS:
        return tr(eng.VOCAL_MODELS[file]), tr("Vocals")
    return {
        eng.SW_6STEM: ("BS-RoFormer SW", tr("{n} stems", n=6)),
        eng.DEMUCS_FT: ("HTDemucs FT", tr("{n} stems", n=4)),
        eng.KARAOKE_MODEL: ("BS-RoFormer Karaoke (frazer, becruily)", tr("Lead / backing vocals")),
        eng.DEREVERB_MODEL: ("Mel-RoFormer De-Reverb (anvuew)", tr("Dry vocal / reverb")),
        eng.DRUMSEP_MODEL: ("MDX23C DrumSep (aufr33, jarredou)", tr("Drum kit pieces")),
    }.get(file, (file, ""))


def file_size(size: int) -> str:
    return isolated(f"{size / 1e9:.1f} GB" if size >= 999.5e6 else f"{max(round(size / 1e6), 1)} MB")


class ModelsWindow(QDialog):
    """Lists the downloaded models and deletes them. `busy` tells whether songs are being split, `release`
    drops the model that is loaded."""

    def __init__(self, parent: QWidget, busy: Callable[[], bool], release: Callable[[], None]):
        super().__init__(parent)
        self.busy, self.release = busy, release
        self.setWindowTitle(tr("Downloaded models"))
        self.resize(560, 480)
        self.rows: list[tuple[eng.DownloadedModel, QPushButton]] = []
        self.list = QScrollArea(); self.list.setWidgetResizable(True); self.list.setFrameShape(QFrame.NoFrame)
        self.note = label(soft=True, px=12, wrap=True)
        self.total = label(weight=QFont.DemiBold)
        foot = QHBoxLayout()
        foot.addWidget(self.total, 1); foot.addWidget(button(tr("Open folder"), self.open_folder))
        lay = QVBoxLayout(self)
        lay.setSpacing(10)
        lay.addWidget(self.list, 1); lay.addWidget(self.note); lay.addLayout(foot)

    def refresh(self):
        try:
            models, problem = eng.downloaded_models(), ""
        except OSError as e:            # on a drive that isn't connected, for example
            models, problem = [], tr("The models folder can't be opened") + f": {e.strerror or e}"
        self.rows = []
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(0)
        for m in models:
            name, purpose = model_name(m.file)
            text = QVBoxLayout(); text.setSpacing(2)
            title = label(isolated(name), wrap=True)
            if self.isRightToLeft():        # where Qt would put an English name on the left
                title.setAlignment(Qt.AlignRight | Qt.AlignAbsolute)
            text.addWidget(title)
            if purpose:
                text.addWidget(label(purpose, soft=True, px=12))
            delete = button(tr("Delete"), lambda m=m: self.delete(m))
            delete.setAccessibleName(tr("Delete {model}", model=name))
            delete.setEnabled(not self.busy())
            row = QHBoxLayout()
            set_margins(row, 2, 8, 8, 8)
            row.setSpacing(12)
            row.addLayout(text, 1); row.addWidget(label(file_size(m.size), soft=True)); row.addWidget(delete)
            lay.addLayout(row); lay.addWidget(line())
            self.rows.append((m, delete))
        if not models:
            lay.addWidget(label(problem or tr("No models yet. Each one is downloaded when it's first needed."),
                                soft=True, wrap=True))
        lay.addStretch(1)
        if old := self.list.takeWidget():
            old.deleteLater()           # not at once: the click on its button is still being handled
        self.list.setWidget(content)
        self.note.setText(tr("Models can't be deleted while songs are being split.") if self.busy()
                          else tr("A deleted model is downloaded again when it's needed."))
        self.note.setVisible(bool(models))
        self.total.setText(tr("Total: {size}", size=file_size(sum(m.size for m in models))) if models else "")

    def delete(self, m: eng.DownloadedModel):
        name = model_name(m.file)[0]
        if self.busy() or QMessageBox.question(
                self, tr("Delete this model?"), f"{name}\n{file_size(m.size)}",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self.release()          # Windows doesn't delete files that are in use
        try:
            m.delete()
        except OSError as e:
            QMessageBox.critical(self, tr("The model couldn't be deleted"), f"{e.filename}\n{e.strerror or e}")
        self.refresh()

    def open_folder(self):
        try:
            folder = eng.models_dir()
        except OSError as e:
            QMessageBox.critical(self, tr("The models folder can't be opened"), f"{e.filename}\n{e.strerror or e}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


# --------------------------------------------------------------------------------------
# Main window
# --------------------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        from . import __version__
        self.setWindowTitle(f"Stem Splitter {__version__}")
        self.resize(1320, 820)
        self.setAcceptDrops(True)
        self.settings = QSettings()
        self.updates = UpdateCheck(self.settings, self)
        self.updates.found.connect(self._on_update)
        self.engine = eng.Engine()
        self.songs: list[SongEntry] = []
        self.thread: QThread | None = None
        self.worker: Worker | None = None
        self.running_indices: list[int | None] = []     # None: finished and removed from the list
        self.current: SongEntry | None = None       # being split
        self._loading_model = False
        self._cancelled = False
        self._awake: subprocess.Popen | None = None

        self.shown: SongEntry | None = None
        self.tracks: list[Track] = []
        self._loaded: dict[str, Path] = {}          # what the player has open
        self._at = 0.0                              # playhead, seconds
        self._copy_dir: dict[Path, tempfile.TemporaryDirectory] = {}   # song -> folder of its decoded copy
        self._copy_file: dict[Path, Path | None] = {}                  # song -> decoded copy (None: failed)
        self._exporting: SongEntry | None = None    # files are being saved from its stems
        self._export_thread: threading.Thread | None = None
        self._export_stop = threading.Event()
        self.timeline = Timeline(self)
        self.overviews = Loader(Overview, 2, self)
        self.overviews.ready.connect(self._on_overview)
        self.analyses = Loader(analyze, 1, self)
        self.analyses.ready.connect(self._on_music)
        self.player = Player(self)
        self.player.position.connect(self._on_position)
        self.player.levels.connect(self._on_levels)
        self.player.playing.connect(self._on_playing)
        self.player.failed.connect(self.notify)
        self._decoded.connect(self._on_decoded)
        self._exported.connect(self._on_exported)
        self._saving.connect(self._on_saving)
        self.timeline.seek.connect(self.player.seek)
        self.timeline.changed.connect(self._sync_scroll)
        self.timeline.loop_changed.connect(self._on_loop)

        self._build_ui()
        self._restore_settings()
        self._restore_earlier_splits()
        self._restored_only = bool(self.songs)
        self.device_label.setText(eng.Engine.device_info())
        # A loaded model fills much of the graphics memory, which games and other music software need.
        self.idle_timer = QTimer(self); self.idle_timer.setSingleShot(True)
        self.idle_timer.setInterval(3 * 60 * 1000)
        self.idle_timer.timeout.connect(self.engine.release)
        self.clock = QTimer(self)
        self.clock.setInterval(1000)
        self.clock.timeout.connect(self._show_progress)
        if self.songs:
            self.queue.setCurrentRow(0)     # shows it; the files of the others are read when they are selected
        else:
            self.show_song(-1)
        self._apply_mix()

    # -- UI -----------------------------------------------------------------------
    def _build_ui(self):
        self._build_log()
        self.models_window = ModelsWindow(self, lambda: bool(self.worker), self.engine.release)
        self._build_actions()
        split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(1)
        split.setChildrenCollapsible(False)
        for w, stretch in ((self._build_browser(), 0), (self._build_tracks_area(), 1), (self._build_settings(), 0)):
            split.addWidget(w)
            split.setStretchFactor(split.count() - 1, stretch)
        split.setSizes([226, 810, split.widget(2).minimumWidth() + 16])
        content = column(self._build_toolbar(), line(), split, line(), self._build_status_bar())
        self.setCentralWidget(content)
        self.setMinimumSize(max(1040, content.minimumSizeHint().width()), 640)     # some languages need more

    def _build_toolbar(self) -> QWidget:
        w, lay = bar(50)
        lay.addWidget(button(tr("Add songs…"), self.pick_files))
        lay.addStretch(1)
        self.start_btn = SmallButton("start", tr("Go to the start (Home)"), size=(34, 28), checkable=False)
        self.start_btn.clicked.connect(lambda: self.player.seek(0.0))
        self.play_btn = SmallButton("play", tr("Play or pause (Space)"), size=(46, 28), checkable=False)
        self.play_btn.clicked.connect(self.player.toggle)
        self.loop_btn = SmallButton("loop", tr("Loop (L). Drag along the ruler to choose the part."), size=(34, 28))
        self.loop_btn.clicked.connect(self._toggle_loop)
        self.time = TimeDisplay()
        self.music = MusicDisplay()
        player = QWidget(); player.setObjectName("clear")
        player.setLayoutDirection(Qt.LeftToRight)       # in every language, as on a tape machine
        row = QHBoxLayout(player); row.setContentsMargins(0, 0, 0, 0); row.setSpacing(6)
        for b in (self.start_btn, self.play_btn, self.loop_btn):
            row.addWidget(b)
        row.addSpacing(8); row.addWidget(self.time); row.addWidget(self.music); row.addSpacing(14)
        self.master_meter = Meter(vertical=False)
        self.master = Fader(tr("Output level")); self.master.setFixedWidth(110)
        self.master_db = label(soft=True, px=11); self.master_db.setFont(font(11, tabular=True))
        self.master_db.setFixedWidth(36)
        self.master.valueChanged.connect(self._apply_mix)
        row.addWidget(self.master_meter); row.addSpacing(6); row.addWidget(self.master); row.addWidget(self.master_db)
        lay.addWidget(player)
        lay.addStretch(1)
        self.export_btn = QPushButton(tr("Export ▾")); self.export_btn.setFocusPolicy(Qt.TabFocus)
        self.export_btn.setAccessibleName(tr("Export"))
        self.export_btn.setToolTip(tr("Copy all stems, or save what you hear as one file with the current "
                                      "mute, solo and levels"))
        menu = QMenu(self)
        self.export_all_act = menu.addAction(tr("All stems…"), lambda: self.export_all())
        self.export_as_menu = menu.addMenu(tr("All stems as"))
        for fmt in eng.SAVE_FORMATS:
            self.export_as_menu.addAction(f"{fmt}…", lambda fmt=fmt: self.export_all(fmt))
        self.export_mix_act = menu.addAction(tr("Mix as one file…"), self.export_mix)
        self.export_btn.setMenu(menu)
        self.open_folder_btn = button(tr("Open folder"), self.open_song_folder)
        more = QPushButton("•••"); more.setAccessibleName(tr("Menu")); more.setFocusPolicy(Qt.TabFocus)
        more.setMenu(self._fill_menu(QMenu(self)))
        for b in (self.export_btn, self.open_folder_btn, more):
            lay.addWidget(b)
        return w

    def _build_browser(self) -> QWidget:
        self.queue = SongList()
        self.queue.currentRowChanged.connect(self.show_song)
        self.queue.remove_requested.connect(self.remove_selected)
        self.queue.model().rowsMoved.connect(self._on_moved)
        self.queue.setContextMenuPolicy(Qt.CustomContextMenu)
        self.queue.customContextMenuRequested.connect(self._song_menu)
        head, lay = bar(25)
        set_margins(lay, 12, 0, 4, 0)
        self.songs_label = label(tr("Songs"), px=12, weight=QFont.DemiBold)
        self.remove_btn = button(tr("Remove"), self.remove_selected, "plain")
        self.remove_btn.setFont(font(12))
        lay.addWidget(self.songs_label, 1); lay.addWidget(self.remove_btn)
        w = column(head, line(), self.queue)
        w.setMinimumWidth(180); w.setMaximumWidth(400)
        return w

    def _build_tracks_area(self) -> QWidget:
        self.song_title = Title(12, QFont.DemiBold)
        corner, lay = bar(25)
        corner = column(corner, line())
        corner.setFixedWidth(TrackHeader.WIDTH)
        set_margins(lay, 14, 0, 8, 0)
        lay.addWidget(self.song_title, 1)
        gap = column(bar(25)[0], line())        # above the scroll bar
        gap.setFixedWidth(11)
        top = QHBoxLayout(); top.setSpacing(0)
        top.addWidget(corner); top.addWidget(Ruler(self.timeline), 1); top.addWidget(gap)

        lanes = QWidget(); lanes.setObjectName("lanes")
        self.track_box = QVBoxLayout(lanes)
        self.track_box.setContentsMargins(0, 0, 0, 0)
        self.track_box.setSpacing(0)
        self.track_box.addStretch(0)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)       # keeps the lanes under the ruler
        area.setFocusPolicy(Qt.NoFocus)
        area.setWidget(lanes)

        self.empty_label = label(tr("Drop songs or folders here"), px=15, weight=QFont.Medium)
        hint = label(tr("WAV, FLAC, MP3, M4A, AIFF, OGG, MP4 and more"), soft=True, px=12)
        self.empty = QWidget(lanes); self.empty.setObjectName("clear")
        lay = QVBoxLayout(self.empty)
        lay.addStretch(1); lay.addWidget(self.empty_label, 0, Qt.AlignCenter)
        lay.addWidget(hint, 0, Qt.AlignCenter); lay.addStretch(1)
        self.empty.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.track_box.insertWidget(0, self.empty, 1)

        self.scroll = QScrollBar(Qt.Horizontal)
        self.scroll.setLayoutDirection(Qt.LeftToRight)
        self.scroll.valueChanged.connect(lambda v: self.timeline.view(v / 1000, self.timeline.span))
        zoom_out = button("−", lambda: self.timeline.zoom(1 / 1.6), "plain")
        zoom_in = button("+", lambda: self.timeline.zoom(1.6, self._zoom_center()), "plain")
        zoom_out.setAccessibleName(tr("Zoom out")); zoom_in.setAccessibleName(tr("Zoom in"))
        zoom_in.setToolTip(tr("Zoom in. Or pinch, or hold {key} and scroll.", key="⌘" if eng.IS_MAC else "Ctrl"))
        low, lay = bar(22)
        set_margins(lay, 8, 0, 11, 0); lay.setSpacing(0)
        zoom_label = label(tr("Zoom"), soft=True, px=11)
        side = QWidget(); side.setObjectName("bar"); side.setFixedWidth(TrackHeader.WIDTH - 8)
        row = QHBoxLayout(side); set_margins(row, 6, 0, 4, 0); row.setSpacing(2)
        row.addWidget(zoom_label); row.addStretch(1); row.addWidget(zoom_out); row.addWidget(zoom_in)
        lay.addWidget(side); lay.addWidget(self.scroll, 1)
        w = column(top, area, line(), low)
        w.setMinimumWidth(560)
        return w

    def _build_settings(self) -> QWidget:
        self.preset_cb = ComboBox(tr("Mode"))
        for p in eng.PRESETS.values():
            self.preset_cb.addItem(tr(MODES[p.key]), p.key)
        self.preset_desc = label(soft=True, px=12, wrap=True)
        self.vocal_cb = ComboBox(tr("Vocal model"))
        for k, v in eng.VOCAL_MODELS.items():
            self.vocal_cb.addItem(tr(v), k)
        self.quality_cb = ComboBox(tr("Quality"))
        for name in eng.QUALITY:
            self.quality_cb.addItem(tr(name), name)
        self.quality_cb.setToolTip(tr("How much the processing windows overlap. Each step up takes about "
                                      "twice as long and leaves fewer artefacts."))
        self.precision_cb = ComboBox(tr("Precision"))
        for text, key in eng.PRECISIONS.items():
            self.precision_cb.addItem(tr(text), key)
        self.precision_cb.setToolTip(
            tr("FP16 takes about half the memory and is usually faster, with a difference that is very hard "
               "to hear.\nUse it with 8 GB of graphics memory or less, or a Mac with 16 GB or less."))
        self.split_vocals_chk = Check(tr("Lead / backing vocals"),
                                      tr("Splits the vocals into the main vocal and harmonies, doubles and ad-libs"))
        self.dereverb_chk = Check(tr("Dry vocal / reverb"),
                                  tr("Splits the (lead) vocal into a dry vocal and its reverb and echo"))
        self.split_drums_chk = Check(tr("Drum kit pieces"),
                                     tr("Kick, snare, toms, hi-hat, ride and crash. Kick and snare "
                                        "are cleanest, cymbals bleed into each other more."))
        self.keep_full_chk = Check(tr("Also keep the full stems"),
                                   tr("Saves the vocals or drums in one piece as well"))
        self.keep_full_chk.setChecked(True)
        self.format_cb = ComboBox(tr("Format")); self.format_cb.addItems(list(eng.OUTPUT_FORMATS))
        self.residual_cb = ComboBox(tr("Leftover"))
        self.residual_cb.addItem(tr("Discard"), "none")
        self.residual_cb.addItem(tr("Save as a stem"), "file")
        self.residual_cb.addItem(tr("Add to Other"), "other")
        self.residual_cb.setToolTip(tr("What is left of the song after taking out all stems. "
                                       "Keep it if the stems must add up to the song exactly."))
        self.out_dir_label = Title(12, QFont.Normal)
        self.out_dir_label.setObjectName("soft")
        where = QHBoxLayout(); where.setSpacing(6)
        where.addWidget(self.out_dir_label, 1); where.addWidget(button(tr("Change…"), self.pick_out_dir))

        names: list[QLabel] = []

        def form(*rows) -> QFormLayout:
            f = QFormLayout()
            f.setContentsMargins(12, 10, 12, 14)
            f.setHorizontalSpacing(10); f.setVerticalSpacing(7)
            f.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
            f.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            for row in rows:
                if len(row) == 1:
                    f.addRow(row[0])
                else:
                    name = label(row[0], soft=True, px=12)
                    names.append(name)
                    f.addRow(name, row[1])
            return f

        content = QWidget()
        lay = QVBoxLayout(content); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(0)
        for title, f in (
            (tr("Separation"), form((tr("Mode"), self.preset_cb), (self.preset_desc,),
                                    (tr("Vocal model"), self.vocal_cb),
                                    (tr("Quality"), self.quality_cb), (tr("Precision"), self.precision_cb))),
            (tr("Extra splits"), form((self.split_vocals_chk,), (self.dereverb_chk,), (self.split_drums_chk,),
                                      (self.keep_full_chk,))),
            (tr("Output"), form((tr("Format"), self.format_cb), (tr("Leftover"), self.residual_cb),
                                (tr("Folder"), where))),
        ):
            head, row = bar(25)
            row.setContentsMargins(12, 0, 12, 0)
            row.addWidget(label(title, px=12, weight=QFont.DemiBold))
            lay.addWidget(head); lay.addWidget(line()); lay.addLayout(f)
            lay.addWidget(line())
        first = max(78, *(n.sizeHint().width() for n in names))      # one column in all sections
        for name in names:
            name.setFixedWidth(first)
        lay.addStretch(1)
        area = QScrollArea()
        area.setWidgetResizable(True); area.setFrameShape(QScrollArea.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); area.setFocusPolicy(Qt.NoFocus)
        area.setWidget(content)

        for cb in (self.preset_cb, self.residual_cb):
            cb.currentIndexChanged.connect(self._options_changed)
        for chk in self._checks().values():
            chk.toggled.connect(self._options_changed)

        # Progress and the main button
        self.error_label = label(px=12, wrap=True); self.error_label.setObjectName("error")
        self.run_title = Title(13, QFont.DemiBold)
        self.run_percent = label(px=13, weight=QFont.DemiBold)
        self.run_percent.setFont(font(13, QFont.DemiBold, tabular=True))
        self.run_bar = QProgressBar(); self.run_bar.setRange(0, 1000); self.run_bar.setTextVisible(False)
        self.run_bar.setFixedHeight(6)
        self.status = label(soft=True, px=12, wrap=True)
        self.cancel_btn = button(tr("Cancel"), self.cancel)
        top = QHBoxLayout(); top.addWidget(self.run_title, 1); top.addWidget(self.run_percent)
        low = QHBoxLayout(); low.addWidget(self.status, 1); low.addWidget(self.cancel_btn, 0, Qt.AlignBottom)
        self.run_box = QWidget()
        lay = QVBoxLayout(self.run_box); lay.setContentsMargins(0, 0, 0, 4); lay.setSpacing(7)
        lay.addLayout(top); lay.addWidget(self.run_bar); lay.addLayout(low)
        self.count_label = label(soft=True, px=12)
        self.only_btn = button(tr("Only this song"), lambda: self.start(only_this=True))
        self.go_btn = button(tr("Split stems"), self.start, "primary")
        foot = QWidget()
        lay = QVBoxLayout(foot); lay.setContentsMargins(12, 11, 12, 12); lay.setSpacing(8)
        for x in (self.error_label, self.run_box, self.count_label, self.only_btn, self.go_btn):
            lay.addWidget(x)
        w = column(area, line(), foot)
        w.setMinimumWidth(max(190 + first, content.minimumSizeHint().width())); w.setMaximumWidth(380)
        return w

    def _build_status_bar(self) -> QWidget:
        w, lay = bar(24)
        lay.setContentsMargins(12, 0, 12, 0)
        self.device_label = label(soft=True, px=11)
        self.notice = Title(11, QFont.Normal); self.notice.setObjectName("soft")
        self.file_label = label(soft=True, px=11)
        self.update_label = label(soft=True, px=11)
        self.update_label.setTextFormat(Qt.RichText)
        self.update_label.setOpenExternalLinks(True)
        self.update_label.hide()
        lay.addWidget(self.device_label); lay.addSpacing(24); lay.addWidget(self.notice, 1); lay.addWidget(self.file_label)
        lay.addSpacing(12); lay.addWidget(self.update_label)
        self.notice_timer = QTimer(self); self.notice_timer.setSingleShot(True)
        self.notice_timer.timeout.connect(lambda: self.notify(""))
        return w

    def _build_log(self):
        self.log_view = QPlainTextEdit(); self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(3000)
        f = QFont("Menlo" if eng.IS_MAC else "Consolas"); f.setPixelSize(12); f.setStyleHint(QFont.Monospace)
        self.log_view.setFont(f)
        self.log_window = QDialog(self)
        self.log_window.setWindowTitle(tr("Log"))
        self.log_window.resize(760, 420)
        lay = QVBoxLayout(self.log_window)
        lay.addWidget(self.log_view)
        lay.addWidget(button(tr("Copy"), lambda: QApplication.clipboard().setText(self.log_view.toPlainText())),
                      0, Qt.AlignRight)

    def _build_actions(self):
        def act(text, slot, key=None):
            a = QAction(text, self)
            if key:
                a.setShortcut(key)
            a.triggered.connect(lambda: slot())
            self.addAction(a)
            return a

        updates = act(tr("Tell me about new versions"), self._toggle_updates)
        updates.setCheckable(True)
        updates.setChecked(self.updates.enabled)
        self.update_act = updates
        # Findable for someone who can't read the language it is in.
        languages = QMenu(tr("Language") + ("" if i18n.language == "en" else " (Language)"), self)
        group = QActionGroup(self)
        chosen = self.settings.value("language", "")
        for code, name in (("", tr("Same as the system")), *i18n.available().items()):
            a = languages.addAction(name)
            a.setCheckable(True)
            a.setChecked(code == chosen)
            a.triggered.connect(lambda _, code=code: self._choose_language(code))
            group.addAction(a)
            if not code:
                languages.addSeparator()
        self.menu_actions = [
            act(tr("Add songs…"), self.pick_files, QKeySequence.Open),
            act(tr("Open output folder"), self.open_out_dir),
            act(tr("Downloaded models…"), self.show_models),
            None,
            act(tr("Show log"), self.show_log, QKeySequence("Ctrl+L")),
            act(tr("Report a problem"), lambda: QDesktopServices.openUrl(QUrl(REPO + "/issues"))),
            act(tr("Stem Splitter on GitHub"), lambda: QDesktopServices.openUrl(QUrl(REPO))),
            updates,
            languages.menuAction(),
        ]
        for a in filter(None, self.menu_actions):       # macOS would move some by their names
            a.setMenuRole(QAction.MenuRole.NoRole)
        if eng.IS_MAC:
            bar = self.menuBar()
            self._fill_menu(bar.addMenu(tr("File")), self.menu_actions[:3])
            self._fill_menu(bar.addMenu(tr("Help")), self.menu_actions[4:])

    def _fill_menu(self, menu: QMenu, actions=None) -> QMenu:
        for a in actions or self.menu_actions:
            menu.addAction(a) if a else menu.addSeparator()
        return menu

    def _choose_language(self, code: str):
        self.settings.setValue("language", code)
        new = choose_language(self.settings)
        if new == i18n.language:
            return
        old = i18n.language
        i18n.use(new)           # asked in the language that was just chosen
        text = tr("The new language appears the next time you open Stem Splitter.")
        i18n.use(old)
        QMessageBox.information(self, "Stem Splitter", text)

    def _toggle_updates(self):
        self.updates.set_enabled(self.update_act.isChecked())
        self.update_label.hide()
        self.updates.start()

    def _on_update(self, version: str):
        self.update_label.setText(f'<a href="{REPO}/releases/latest" style="color: {theme.ACCENT}">'
                                  f'{tr("Version {version} is out", version=version)}</a>')
        self.update_label.show()

    def show_models(self):
        self.models_window.refresh()
        self.models_window.show()
        self.models_window.raise_()
        self.models_window.activateWindow()

    def _models_changed(self):
        """A split began, which may use any of the models, or ended, which may have downloaded some."""
        if self.models_window.isVisible():
            self.models_window.refresh()

    def show_log(self):
        self.log_window.show()
        self.log_window.raise_()
        self.log_window.activateWindow()

    # -- settings -------------------------------------------------------------------
    def _restore_settings(self):
        s = self.settings
        geometry = s.value("window_geometry")
        if isinstance(geometry, QByteArray):
            # Qt also moves windows from disconnected screens back into view.
            self.restoreGeometry(geometry)
        self._restore_combo(self.preset_cb, "preset", data=True)
        self._restore_combo(self.vocal_cb, "vocal_model", data=True)
        self._restore_combo(self.quality_cb, "quality", data=True)
        self._restore_combo(self.format_cb, "format")
        self._restore_combo(self.residual_cb, "residual", data=True)
        if not eng.Engine.gpu()[0]:
            self.precision_cb.setCurrentIndex(self.precision_cb.findData("fp32"))
            self.precision_cb.setEnabled(False)
            self.precision_cb.setToolTip(tr("FP16 needs an NVIDIA or Apple GPU"))
        elif s.value("precision") is None:
            self.precision_cb.setCurrentIndex(self.precision_cb.findData(eng.Engine.default_precision()))
        else:
            self._restore_combo(self.precision_cb, "precision", data=True)
        for key, chk in self._checks().items():
            v = s.value(key)
            if v is not None:
                chk.setChecked(str(v).lower() in ("true", "1"))
        self._set_out_dir(Path(s.value("out_dir", str(Path.home() / "Music" / "Stem Splitter"))))
        self._options_changed()

    def _restore_combo(self, cb: QComboBox, key: str, data=False):
        v = self.settings.value(key)
        if v is None:
            return
        i = cb.findData(v) if data else cb.findText(v)
        if i >= 0:
            cb.setCurrentIndex(i)

    def _save_settings(self):
        s = self.settings
        s.setValue("window_geometry", self.saveGeometry())
        s.setValue("preset", self.preset_cb.currentData())
        s.setValue("vocal_model", self.vocal_cb.currentData())
        s.setValue("quality", self.quality_cb.currentData())
        s.setValue("format", self.format_cb.currentText())
        s.setValue("residual", self.residual_cb.currentData())
        if self.precision_cb.isEnabled():
            s.setValue("precision", self.precision_cb.currentData())
        s.setValue("out_dir", str(self.out_dir))
        for key, chk in self._checks().items():
            s.setValue(key, chk.isChecked())

    def _checks(self) -> dict[str, Check]:
        return {"split_vocals": self.split_vocals_chk, "dereverb": self.dereverb_chk,
                "split_drums": self.split_drums_chk, "keep_full": self.keep_full_chk}

    def _options_changed(self, *_):
        p = eng.PRESETS[self.preset_cb.currentData()]
        self.preset_desc.setText(tr(p.description))
        self.vocal_cb.setEnabled(p.key in ("max6", "vox2"))
        self.split_drums_chk.setEnabled("drums" in p.stems)
        self.keep_full_chk.setEnabled(any(
            o.isChecked() and o.isEnabled()
            for o in (self.split_vocals_chk, self.dereverb_chk, self.split_drums_chk)))
        names, full = eng.expected_stems(self._make_job(Path("song"), Path("out")))
        parts = len(names) - len(full)
        self.count_label.setText(tr("{n} stems and {full} full", n=parts, full=len(full)) if full
                                 else tr("{n} stems", n=parts))
        if self.shown and self.shown.state in ("new", "failed", "cancelled") and not self.shown.result:
            self._show_coming(names, full)

    def _make_job(self, song: Path, folder: Path) -> eng.Job:
        return eng.Job(
            input_path=song,
            output_dir=folder,
            preset=self.preset_cb.currentData(),
            vocal_model=self.vocal_cb.currentData(),
            quality=self.quality_cb.currentData(),
            output_format=self.format_cb.currentText(),
            residual=self.residual_cb.currentData(),
            precision=self.precision_cb.currentData(),
            split_vocals=self.split_vocals_chk.isChecked(),
            dereverb=self.dereverb_chk.isChecked(),
            split_drums=self.split_drums_chk.isChecked() and self.split_drums_chk.isEnabled(),
            keep_full=self.keep_full_chk.isChecked(),
        )

    def _set_out_dir(self, d: Path):
        self.out_dir = d
        home, text = str(Path.home()), str(d)
        self.out_dir_label.setText("~" + text[len(home):] if eng.IS_MAC and text.startswith(home + "/") else text)
        self.out_dir_label.setToolTip(text)

    def pick_out_dir(self):
        d = QFileDialog.getExistingDirectory(self, tr("Output folder"), str(self.out_dir))
        if d:
            self._set_out_dir(Path(d))
            self._save_settings()

    def open_out_dir(self):
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            QMessageBox.critical(self, tr("The output folder can't be opened"), f"{self.out_dir}\n{e.strerror or e}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.out_dir)))

    # -- earlier splits ---------------------------------------------------------------
    def _save_earlier_splits(self):
        """Remember the songs that have stems. One that is split again right now still counts, so
        its old stems aren't forgotten if that is cancelled."""
        self.settings.setValue("earlier_splits", json.dumps([
            {"path": str(s.path), "folder": str(s.folder) if s.folder else None, "length": s.length,
             "tempo": s.music.tempo and float(s.music.tempo), "result": s.result.to_dict()}
            for s in self.songs if s.result]))

    def _restore_earlier_splits(self):
        try:
            saved = json.loads(self.settings.value("earlier_splits") or "[]")
        except (TypeError, ValueError):
            saved = []
        for entry in saved if isinstance(saved, list) else []:
            try:
                song = SongEntry(Path(entry["path"]), length=str(entry.get("length") or ""),
                                 music=Music(entry.get("tempo") and float(entry["tempo"])),
                                 result=eng.Result.from_dict(entry["result"]),
                                 folder=Path(entry["folder"]) if entry.get("folder") else None)
            except (AttributeError, KeyError, TypeError, ValueError):
                continue        # written by another version, or damaged
            if song.result.stems:
                song.set_split()
                self._add_song(song)

    # -- song list --------------------------------------------------------------------
    def pick_files(self):
        start = self.settings.value("last_open_dir", str(Path.home()))
        exts = " ".join("*" + e for e in sorted(AUDIO_EXT))
        filters = f"{tr('Audio')} ({exts});;{tr('All files')} (*)"
        files, _ = QFileDialog.getOpenFileNames(self, tr("Add songs"), start, filters)
        if files:
            self.settings.setValue("last_open_dir", str(Path(files[0]).parent))
            self.add_files([Path(f) for f in files])

    def add_files(self, paths: list[Path]):
        before = len(self.songs)
        known = {s.path for s in self.songs}
        for p in paths:
            if p in known:
                continue
            known.add(p)
            self._add_song(SongEntry(p))
            self.overviews.request(p)
            self.analyses.request(p)
        if self.queue.currentRow() < 0 and self.songs:
            self.queue.setCurrentRow(0)
        elif len(self.songs) > before and self._restored_only:
            self.queue.setCurrentRow(before)    # new songs matter more than those of the last time
        self._restored_only = False
        self.queue.setFocus()
        self._refresh_buttons()

    def _add_song(self, song: SongEntry):
        self.songs.append(song)
        item = QListWidgetItem()
        item.setData(SONG, song)
        item.setData(Qt.AccessibleTextRole, song.path.stem)
        item.setToolTip(str(song.path))
        item.setFlags(item.flags() & ~Qt.ItemIsDropEnabled)     # songs go between others, not onto them
        self.queue.addItem(item)

    def _removable(self, r: int) -> bool:
        """Not a song that is being split, or was in this batch. "Remove finished songs" takes those."""
        return r >= 0 and (r not in self.running_indices or self.songs[r].state == "waiting")

    def remove_selected(self):
        r = self.queue.currentRow()
        if self._removable(r) and (r not in self.running_indices or
                                   self.worker.skip(self.running_indices.index(r))):
            self._remove([r])

    def _finished_rows(self) -> list[int]:
        return [i for i, s in enumerate(self.songs) if s.state in ("done", "unavailable")]

    def remove_finished(self):
        self._remove(self._finished_rows())

    def _remove(self, rows: list[int]):
        """Take songs off the list. Their files stay where they are."""
        if not rows:
            return
        # takeItem() changes the selection, which must not look up songs in a half-updated list.
        self.queue.blockSignals(True)
        for r in reversed(rows):
            self.queue.takeItem(r)
            del self.songs[r]
        self.queue.blockSignals(False)
        self._save_earlier_splits()
        # The worker counts its songs by their place in this list, so a removed one leaves a gap.
        self.running_indices = [None if i is None or i in rows else i - sum(r < i for r in rows)
                                for i in self.running_indices]
        if self.shown not in self.songs:
            self.show_song(self.queue.currentRow())
        self._refresh_buttons()

    def _on_moved(self, _parent, old: int, _last, _new_parent, before: int):
        """A song was dragged to another place in the list. Waiting songs are split in the new order."""
        new = before - (before > old)
        rows = list(range(len(self.songs)))
        for order in (self.songs, rows):
            order.insert(new, order.pop(old))
        self.running_indices = [None if i is None else rows.index(i) for i in self.running_indices]
        self._sort_waiting()
        self._save_earlier_splits()

    def _sort_waiting(self):
        if self.worker:
            self.running_indices = self.worker.sort(self.running_indices)

    def _song_menu(self, pos):
        if not self.queue.itemAt(pos):
            return
        menu = QMenu(self)
        a = menu.addAction(tr("Remove from the list"), self.remove_selected)
        a.setEnabled(self._removable(self.queue.currentRow()))
        menu.addAction(tr("Remove finished songs"), self.remove_finished).setEnabled(bool(self._finished_rows()))
        menu.exec(self.queue.mapToGlobal(pos))

    def _refresh_item(self, i: int):
        self.queue.update(self.queue.model().index(i, 0))

    def _assign_folder(self, song: SongEntry):
        """Give every song its own folder, also when two songs share a name (a.wav and a.mp3)
        or an earlier session left stems there. Splitting a song again replaces its stems, or gets
        another folder when the options now give different ones."""
        if (song.folder and song.folder.parent == self.out_dir
                and not eng.would_mix_stems(self._make_job(song.path, song.folder))):
            return
        taken = {str(s.folder).lower() for s in self.songs if s.folder}
        song.folder = self.out_dir / eng.folder_name(song.path, self.out_dir, lambda name: (
            str(self.out_dir / name).lower() in taken or self._has_files(self.out_dir / name)))

    @staticmethod
    def _has_files(folder: Path) -> bool:
        return folder.exists() and (not folder.is_dir() or any(folder.iterdir()))

    # -- processing -----------------------------------------------------------------
    def _to_split(self) -> list[int]:
        return [i for i, s in enumerate(self.songs) if s.state in ("new", "failed", "cancelled")]

    def start(self, only_this: bool = False):
        sel = self.queue.currentRow()
        if sel < 0 or self.songs[sel] is self._exporting:      # its stems are being read
            return
        todo = [sel] if only_this or self.songs[sel].state in ("done", "unavailable") else self._to_split()
        todo = [i for i in todo if i not in self.running_indices]
        self._save_settings()
        for i in todo:
            s = self.songs[i]
            self._assign_folder(s)
            s.job = self._make_job(s.path, s.folder)
            s.set("waiting", tr("Waiting"))
            s.progress = 0.0
        if self.worker:         # goes on after the songs that are being split now
            self.running_indices += todo
            self.worker.jobs += [self.songs[i].job for i in todo]
            self._sort_waiting()
        else:
            self._launch(todo)
        self.show_song(sel)
        self.queue.viewport().update()

    def _launch(self, todo: list[int]):
        self.running_indices = todo
        self._cancelled = False
        self.idle_timer.stop()
        self._keep_awake(True)
        self.thread = QThread(self)
        self.worker = Worker(self.engine, [self.songs[i].job for i in todo])
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self._on_progress)
        self.worker.job_done.connect(self._on_done)
        self.worker.job_failed.connect(self._on_failed)
        self.worker.log.connect(self._on_log)
        self.worker.all_done.connect(self._on_all_done)
        self.thread.start()
        self.clock.start()
        self._models_changed()

    def _keep_awake(self, on: bool):
        """Stop the computer from going to sleep in the middle of a split. The screen may turn off."""
        if eng.IS_WINDOWS:
            # Holds for the thread that calls it, so always call it from the window's own thread:
            # ES_CONTINUOUS, with ES_SYSTEM_REQUIRED while songs are being split.
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)
        elif on and eng.IS_MAC:
            self._awake = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
        elif self._awake:
            self._awake.terminate()
            self._awake.wait()
            self._awake = None

    def cancel(self):
        if self.worker:
            self._cancelled = True
            self.worker.stop()
            self.cancel_btn.setEnabled(False)
            self.cancel_btn.setText(tr("Cancelling…"))

    def _on_progress(self, j: int, frac: float, msg: str):
        i = self.running_indices[j]
        s = self.songs[i]
        begins = s.state != "running"
        if begins:
            s.started = time.monotonic()
            s.time_left = TimeLeft()
        s.set("running", msg)
        if begins:
            self._refresh_buttons()     # it can't be removed any more
        s.progress = frac
        if m := PASS.fullmatch(msg):
            s.time_left.update(time.monotonic(), int(m[1]), int(m[2]), int(m[4]) / 100 if m[4] else None)
        self.current = s
        self._loading_model &= not msg.endswith("%")
        self._refresh_item(i)
        self._show_progress()

    def _on_log(self, text: str):
        self.log_view.appendPlainText(text)
        if text.startswith("Loading model"):
            self._loading_model = True
            self._show_progress()

    def _show_progress(self):
        s = self.current
        self.run_box.setVisible(s is not None)
        if not s:
            return
        self.run_title.setText(s.path.stem)
        self.run_percent.setText(f"{s.progress:.0%}")
        self.run_bar.setValue(int(s.progress * 1000))
        m = PASS.fullmatch(s.status)
        text = (tr("Pass {number} of {count}: {name}", number=m[1], count=m[2], name=pass_name(m[3])) if m
                else tr(s.status))
        if m and m[5]:
            done = re.fullmatch(r"(\d+) of (\d+) MB", m[5])
            size = tr("{done} of {total} MB", done=done[1], total=done[2]) if done else m[5]
            text += "\n" + tr("Downloading the model: {size}", size=size)
        elif self._loading_model:
            text += "\n" + tr("Loading the model")
        else:
            now = time.monotonic()
            left = s.time_left.text(now) if m else ""
            text += "\n" + tr("{time} elapsed", time=clock(now - s.started)) + (f", {left}" if left else "")
        self.status.setText(text)
        if s is self.shown and self.tracks:
            self.tracks[0].lane.set_state(progress=s.progress)

    def _on_done(self, j: int, res: eng.Result):
        i = self.running_indices[j]
        s = self.songs[i]
        self.overviews.forget(res.stems.values())
        s.result = res
        s.mix = {}
        s.set_split()
        self._save_earlier_splits()
        self._refresh_item(i)
        self.log_view.appendPlainText(f"{s.path.name}: leftover {res.residual_db:.0f} dB relative to the song")
        if res.clipped:
            warning = eng.clipping_warning(res.clipped)
            self.log_view.appendPlainText(warning)
            self.notify(warning)
        self._finished(i)

    def _on_failed(self, j: int, err: str):
        i = self.running_indices[j]
        s = self.songs[i]
        if err == "Cancelled":
            self._not_split(s)
        else:
            s.set("failed", err)
            self.log_view.appendPlainText(f"ERROR ({s.path.name}): {err}")
        self._refresh_item(i)
        self._finished(i)

    def _finished(self, i: int):
        self.current = None
        self._show_progress()
        if self.songs[i] is self.shown:
            self.show_song(i)

    @staticmethod
    def _not_split(s: SongEntry):
        """After a cancelled run: stems of an earlier split are still there."""
        s.set_split() if s.result else s.set("cancelled", tr("Cancelled"))

    def _on_all_done(self):
        if self.thread:
            self.thread.quit()
            self.thread.wait()
        self.thread = self.worker = self.current = None
        self._keep_awake(False)
        self.clock.stop()
        left = [i for i in self.running_indices if i is not None and self.songs[i].state in ("waiting", "running")]
        self.running_indices = []
        self.cancel_btn.setEnabled(True)
        if left and not self._cancelled:    # added just as the last song finished
            self._launch(left)
            return
        self.idle_timer.start()
        self._models_changed()
        for i in left:
            self._not_split(self.songs[i])
        self.queue.viewport().update()
        self._show_progress()
        if self.shown and any(self.songs[i] is self.shown for i in left):
            self.show_song(self.queue.currentRow())
        self._refresh_buttons()
        if not self._cancelled and not QApplication.activeWindow():     # in another program meanwhile
            QApplication.alert(self)        # flashes the taskbar button or bounces the Dock icon

    # -- selected song ----------------------------------------------------------------
    def show_song(self, i: int):
        s = self.songs[i] if 0 <= i < len(self.songs) else None
        if self._has_mix():
            self.shown.mix = {t.name: t.mix() for t in self.tracks if t.path}
        self.shown = s
        self._clear_tracks()
        self.timeline.reset()
        self.time.show_time(0.0, 0.0)
        self.music.show_music(s.music if s else Music(None))
        self.empty.setVisible(s is None)
        self.song_title.setText(s.path.stem if s else "")
        self.file_label.setText("")
        if s:
            if s.state in ("done", "unavailable"):
                s.set_split()                   # looks again: a drive may be back, or stems deleted
                self._refresh_item(i)
            self._add_track(Track(self.timeline, "original", s.path))
            if s.result and s.state not in ("waiting", "running"):
                self._show_stems(s.result)
            elif s.state in ("waiting", "running"):
                self._show_coming(*eng.expected_stems(s.job))
                self.tracks[0].lane.set_state(progress=s.progress)
            else:
                self._show_coming(*eng.expected_stems(self._make_job(s.path, self.out_dir)))
            if self._has_mix():
                for t in self.tracks:
                    if t.name in s.mix:
                        t.set_mix(*s.mix[t.name])
            self._apply_mix()
            self.overviews.request(s.path)
            self.analyses.request(s.path, first=True)
        self._show_progress()
        self._refresh_buttons()

    def _has_mix(self) -> bool:
        """Whether the tracks are what the shown song's mix is for: not while it is split again,
        when only the song itself plays, nor before new stems are on screen."""
        if not self.shown:
            return False
        stems = self.shown.result.stems.values() if self.shown.result else ()
        return [t.path for t in self.tracks[1:] if t.path] == list(stems)

    def _refresh_buttons(self):
        s = self.shown
        busy = self.queue.currentRow() in self.running_indices
        mixing = bool(s and s.result) and not busy and any(t.present for t in self.tracks[1:])
        for action in (self.export_all_act, self.export_as_menu.menuAction(), self.export_mix_act):
            action.setEnabled(not self._exporting)
        self.export_mix_act.setText(tr("Saving a file…") if self._exporting else tr("Mix as one file…"))
        self.export_btn.setEnabled(mixing); self.open_folder_btn.setEnabled(mixing)
        self.remove_btn.setEnabled(self._removable(self.queue.currentRow()))
        for b in (self.play_btn, self.start_btn, self.loop_btn):
            b.setEnabled(bool(s))
        self.songs_label.setText(tr("Songs ({n})", n=len(self.songs)) if self.songs else tr("Songs"))
        n = len(self._to_split())
        batch = bool(s) and not busy and s.state not in ("done", "unavailable") and n > 1
        self.only_btn.setVisible(batch)
        self.go_btn.setEnabled(bool(s) and not busy and s is not self._exporting)
        if self.worker and not busy:
            text = tr("Add {n} songs to the queue", n=n) if batch else tr("Add song to the queue")
        elif batch:
            text = tr("Split all {n} songs", n=n)
        else:
            text = tr("Split again") if s and s.state in ("done", "unavailable") else tr("Split stems")
        self.go_btn.setText(text)
        waiting = sum(i is not None for i in self.running_indices)
        if not self._cancelled or not self.worker:
            self.cancel_btn.setText(tr("Cancel all {n}", n=waiting) if waiting > 1 else tr("Cancel"))
        failed = bool(s) and s.state == "failed"
        self.error_label.setVisible(failed)
        if failed:
            self.error_label.setText(tr("This song couldn't be split.") + f" {s.status}\n"
                                     + tr("The log in the ••• menu has the details."))

    def _on_overview(self, path: Path, o):
        # Without the song itself, its stems tell the length.
        stand_in = (isinstance(o, Overview) and self.shown and not self.tracks[0].present
                    and any(t.path == path for t in self.tracks[1:]))
        for i, s in enumerate(self.songs):
            if isinstance(o, Overview) and (s.path == path or stand_in and s is self.shown):
                s.length = clock(o.seconds)
                self._refresh_item(i)
        if not self.shown:
            return
        for t in self.tracks:
            if t.path == path:
                t.show_overview(o)
        if path == self.shown.path and isinstance(o, Overview):
            sound = (tr("mono") if o.channels == 1 else tr("stereo") if o.channels == 2
                     else tr("{n} channels", n=o.channels))
            self.file_label.setText(f"{path.suffix[1:].upper()}, {o.rate / 1000:g} kHz, {sound}")
        if stand_in or path == self.shown.path and isinstance(o, Overview):
            self.timeline.set_length(o.seconds)
            self.time.show_time(self.timeline.pos, o.seconds)
        # One scale for all stems, so their heights compare.
        song, stems = self.tracks[:1], self.tracks[1:]
        for group in (song, stems):
            loudest = max((t.lane.overview.peak for t in group if t.lane.overview), default=0.0)
            for t in group:
                t.lane.set_state(scale=max(loudest, 0.05))

    def _on_music(self, path: Path, music: Music | Exception):
        if isinstance(music, Exception):        # the overview says what is wrong with the file
            logging.info("No tempo for %s: %s", path.name, music)
            return
        for i, s in enumerate(self.songs):
            if s.path == path:
                s.music = music
                self._refresh_item(i)
        if self.shown and self.shown.path == path:
            self.music.show_music(music)

    # -- tracks -----------------------------------------------------------------------
    def _clear_tracks(self, keep: int = 0):
        if self.tracks and not keep:
            self.player.load({})
            self._loaded = {}
        for t in self.tracks[keep:]:
            self.track_box.removeWidget(t)
            t.hide()
            t.deleteLater()
        del self.tracks[keep:]

    def _add_track(self, t: Track):
        t.changed.connect(self._apply_mix)
        t.save_requested.connect(self.save_stem)
        self.tracks.append(t)
        t.set_key(len(self.tracks))
        self.track_box.insertWidget(len(self.tracks), t, 1)     # after the hint for an empty window

    @staticmethod
    def _is_part(name: str, full: set[str]) -> bool:
        return ("vocals" in full and "vocals" in name and name != "vocals"
                or "lead vocals" in full and name.startswith("lead vocals ")
                or "drums" in full and name in eng.DRUM_PIECES.values())

    def _show_coming(self, names: list[str], full: set[str]):
        """Empty tracks for the stems a split will give. The song itself can be played already."""
        self._clear_tracks(keep=1)
        for name in names:
            self._add_track(Track(self.timeline, name, full=name in full, child=self._is_part(name, full)))
        self._load_player()

    def _show_stems(self, result: eng.Result):
        for name, path in result.stems.items():
            self._add_track(Track(self.timeline, name, path, name in result.full_stems,
                                  self._is_part(name, result.full_stems)))
        self.tracks[0].mute.setChecked(True)        # solo it to compare with the stems
        self._load_player()
        for t in self.tracks[1:]:
            self.overviews.request(t.path)

    def _load_player(self):
        paths = {t.name: t.path for t in self.tracks if t.present}
        song = paths.get("original")
        if song and not _libsndfile_reads(song):       # M4A, AAC...: play a decoded copy instead
            if not song.exists():                      # gone: left out, as before
                del paths["original"]
            elif song in self._copy_file:
                if self._copy_file[song]:
                    paths["original"] = self._copy_file[song]
                else:
                    del paths["original"]
            else:
                del paths["original"]                  # the stems play while the copy is made
                if song not in self._copy_dir:
                    self._start_decode(song)
        if self._loaded == paths:
            return
        self._loaded = paths
        self._at = 0.0                              # the player starts again at the top
        self.player.load(paths)
        for src in [k for k in self._copy_dir if k != song]:     # copies nothing plays from now on
            self._copy_dir.pop(src).cleanup()
            self._copy_file.pop(src, None)

    _decoded = Signal(object, object, object)   # song, decoded copy or None, its folder (from _start_decode)

    def _start_decode(self, song: Path):
        folder = tempfile.TemporaryDirectory(prefix="stemsplitter-", ignore_cleanup_errors=True)
        self._copy_dir[song] = folder
        out = Path(folder.name) / "song.wav"      # a long name could make the path too long

        def work():     # decoding takes a while; the window stays responsive meanwhile
            try:
                data, sr = eng.load_audio(song)
                sf.write(str(out), data.T, sr, subtype="FLOAT")
                self._decoded.emit(song, out, folder)
            except Exception:
                if self._copy_dir.get(song) is folder:      # not removed while it was running
                    logging.exception("Could not decode %s for playback", song)
                self._decoded.emit(song, None, folder)
        threading.Thread(target=work, daemon=True).start()

    def _on_decoded(self, song: Path, copy: Path | None, folder: tempfile.TemporaryDirectory):
        if self._copy_dir.get(song) is not folder:
            return                              # the song was dropped or its copy was made again
        self._copy_file[song] = copy
        if not copy:                            # failed: the stems keep playing as they were
            return
        if not any(t.name == "original" and t.path == song for t in self.tracks):
            return                              # not on screen; _load_player uses the copy when it is
        was_playing, at = self.player.is_playing, self._at
        self._loaded = {}                       # reload with the copy, then pick up where it was
        self._load_player()
        self.player.seek(at)
        if was_playing:
            self.player.play()

    def _gains(self) -> dict[str, float]:
        """The level of every track after mute and solo."""
        soloed = any(t.solo.isChecked() for t in self.tracks)
        return {t.name: t.fader.gain() if (t.solo.isChecked() if soloed else not t.mute.isChecked()) else 0.0
                for t in self.tracks if t.path}

    def _apply_mix(self):
        self.master_db.setText(show_db(self.master.db()))
        soloed = any(t.solo.isChecked() for t in self.tracks)
        for t in self.tracks:
            if t.path:
                t.set_audible(t.solo.isChecked() if soloed else not t.mute.isChecked())
        self.player.set_gains(self._gains(), self.master.gain())

    # -- playback ---------------------------------------------------------------------
    def _on_position(self, seconds: float):
        self._at = seconds
        if self.shown:
            self.timeline.set_pos(seconds)
            self.time.show_time(seconds, self.timeline.length)

    def _on_levels(self, levels: dict):
        for t in self.tracks:
            if t.path:
                t.meter.feed(levels.get(t.name))
        self.master_meter.feed(levels.get(MASTER))

    def _on_playing(self, on: bool):
        self.play_btn.face = "pause" if on else "play"
        self.play_btn.update()
        if not on:
            for m in [t.meter for t in self.tracks] + [self.master_meter]:
                m.silence()

    def _toggle_loop(self):
        tl = self.timeline
        loop = tl.loop or ((0.0, tl.length) if tl.length else None)
        tl.set_loop(loop, not tl.loop_on)

    def _on_loop(self):
        tl = self.timeline
        self.loop_btn.setChecked(tl.loop_on)
        self.player.set_loop(tl.loop if tl.loop_on else None)

    def _zoom_center(self) -> float | None:
        tl = self.timeline
        return tl.pos if tl.start <= tl.pos <= tl.start + tl.span else None

    def _sync_scroll(self):
        tl = self.timeline
        self.scroll.blockSignals(True)
        self.scroll.setRange(0, int((tl.length - tl.span) * 1000))
        self.scroll.setPageStep(max(1, int(tl.span * 1000)))
        self.scroll.setSingleStep(max(1, int(tl.span * 50)))
        self.scroll.setValue(int(tl.start * 1000))
        self.scroll.blockSignals(False)
        self.scroll.setEnabled(tl.span < tl.length)

    def notify(self, text: str):
        """Shows a message in the status bar for a while."""
        self.notice.setText(text)
        if text:
            self.notice_timer.start(8000)

    def _with_extension(self, typed: Path, fmt: str | None, *, source_ext: str = "") -> Path | None:
        """The path with the output or source extension, or None to keep a file that is there.
        The dialog only asked about the name as it was typed."""
        dest = eng.output_path(typed, fmt) if fmt else eng.with_audio_extension(typed, source_ext)
        if dest != typed and dest.exists() and QMessageBox.question(
                self, tr("Replace the file?"),
                tr("{file} already exists. Do you want to replace it?", file=dest.name),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return None
        return dest

    def save_stem(self, t: Track):
        start = str(Path(self.settings.value("last_save_dir", str(Path.home()))) / t.path.name)
        same = tr("Same as source")
        filters = (f"{same} (*{t.path.suffix});;WAV 32-bit float (*.wav);;WAV 24-bit (*.wav);;"
                   f"FLAC 24-bit (*.flac);;{eng.MP3} (*.mp3)")
        dest, chosen = QFileDialog.getSaveFileName(self, tr("Save {stem}", stem=eng.stem_name(t.name)), start, filters)
        if not dest:
            return
        dest = Path(dest)
        self.settings.setValue("last_save_dir", str(dest.parent))
        fmt = None if chosen.startswith(same) else chosen.split(" (")[0]
        dest = self._with_extension(dest, fmt, source_ext=t.path.suffix)
        if not dest:
            return
        if fmt == eng.MP3:
            self._export({t.name: t.path}, {}, 1.0, dest, fmt, t.name)
            return
        try:
            if fmt:
                data, sr = sf.read(str(t.path), dtype="float32", always_2d=True)
                eng.write_audio(dest, data.T, sr, fmt)
            else:
                shutil.copy2(t.path, dest)
            message = tr("Saved {file}", file=dest.name)
            if fmt and eng.will_clip(data.T, fmt):
                message += f". {eng.clipping_warning([t.name])}"
            self.notify(message)
        except Exception as e:
            QMessageBox.critical(self, tr("The stem wasn't saved"), explain(e))

    _exported = Signal(str, object)     # what to say, Exception or None
    _saving = Signal(str)               # name of the next file, when there are several

    def export_mix(self):
        """Save what the player plays as one file."""
        s = self.shown
        if not s or not s.result or self._exporting:
            return
        paths, gains, master = dict(self._loaded), self._gains(), self.master.gain()
        if not master or not any(gains.get(name) for name in paths):
            self.notify(tr("Nothing to export: every track is silent"))
            return
        start = str(Path(self.settings.value("last_save_dir", str(Path.home()))) / f"{s.path.stem} - mix.wav")
        filters = ";;".join(f"{name} (*.{ext})" for name, (ext, _) in eng.SAVE_FORMATS.items())
        dest, chosen = QFileDialog.getSaveFileName(self, tr("Export the mix"), start, filters)
        if not dest:
            return
        fmt = chosen.split(" (")[0]
        dest = self._with_extension(Path(dest), fmt)
        if not dest:
            return
        self.settings.setValue("last_save_dir", str(dest.parent))
        sources = [s.path, *s.result.stems.values()]
        if dest.exists() and any(p.exists() and dest.samefile(p) for p in sources):
            QMessageBox.warning(self, tr("Choose another name"),
                                tr("{file} is the song or one of its stems.", file=dest.name))
            return
        self._export(paths, gains, master, dest, fmt, "mix")

    def _export(self, paths: dict[str, Path], gains: dict[str, float], master: float, dest: Path, fmt: str,
                what: str):
        """Write one file in the background."""
        def save() -> str:
            clipped = export_mix(paths, gains, master, dest, fmt, self._export_stop.is_set)
            return tr("Saved {file}", file=dest.name) + (f". {eng.clipping_warning([what])}" if clipped else "")
        self._in_background(save, tr("Saving {file}…", file=dest.name))

    def _in_background(self, save: Callable[[], str], message: str):
        """Run `save`, which writes files and returns what to say, while the window stays responsive."""
        if self._exporting:
            self.notify(tr("Another file is still being saved. Try again in a moment"))
            return

        def work():
            done, error = "", None
            try:
                done = save()
            except eng.Cancelled:
                return                          # the window is closing
            except Exception as e:
                logging.exception("Failed: %s", message)
                error = e
            self._exported.emit(done, error)

        self._exporting = self.shown
        self._refresh_buttons()
        self.notify(message)
        self._export_thread = threading.Thread(target=work, daemon=True)
        self._export_thread.start()

    def _on_saving(self, name: str):
        self.notify(tr("Saving {file}…", file=name))

    def _on_exported(self, done: str, error: Exception | None):
        self._exporting = None
        self._refresh_buttons()
        if error:
            self.notify("")
            QMessageBox.critical(self, tr("Nothing was saved"), explain(error))
        else:
            self.notify(done)

    def open_song_folder(self):
        if self.shown and self.shown.result:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(next(t.path for t in self.tracks[1:] if t.present).parent)))

    def export_all(self, fmt: str | None = None):
        """Copy all stems to a folder, or save them there in another format."""
        s = self.shown
        if not s or not s.result or self._exporting:
            return
        d = QFileDialog.getExistingDirectory(self, tr("Copy all stems to"), str(self.out_dir))
        if not d:
            return
        folder, stems = Path(d), {n: p for n, p in s.result.stems.items() if p.is_file()}
        files = list(stems.values())
        new = [(p, folder / (eng.output_path(p, fmt) if fmt else p).name) for p in files]
        there = [(p, dest) for p, dest in new if dest.exists()]
        if any(p.exists() and p.samefile(dest) for p, dest in there):
            QMessageBox.warning(self, tr("Choose another folder"), tr("The stems are already in this folder."))
            return
        conflicts = len(there)
        if conflicts:
            text = (tr("Replace 1 existing file in this folder?") if conflicts == 1
                    else tr("Replace {n} existing files in this folder?", n=conflicts))
            if QMessageBox.question(
                    self, tr("Copy all stems"), text,
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return

        def save() -> str:
            if fmt:
                clipped = eng.convert_files(files, folder, fmt, self._export_stop.is_set, self._saving.emit)
                names = [name for name, path in stems.items() if path in clipped]
                return (tr("Saved {n} stems to {folder}", n=len(stems), folder=d)
                        + (f". {eng.clipping_warning(names)}" if names else ""))
            eng.copy_files(files, folder, self._export_stop.is_set)
            return tr("Copied {n} stems to {folder}", n=len(stems), folder=d)
        self._in_background(save, tr("Copying {n} stems…", n=len(stems)))

    # -- window -----------------------------------------------------------------------
    def keyPressEvent(self, e):
        tl, key = self.timeline, e.key()
        if not self.shown:
            super().keyPressEvent(e)
        elif key == Qt.Key_Space:
            self.player.toggle()
        elif key in (Qt.Key_Left, Qt.Key_Right):
            self.player.seek(min(max(tl.pos + (5 if key == Qt.Key_Right else -5), 0.0), tl.length))
        elif key in START_KEYS:
            self.player.seek(0.0)
        elif key in LOOP_KEYS and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
            self._toggle_loop()
        elif (hit := track_key(e)) is not None:
            if not e.isAutoRepeat():
                idx, solo = hit
                if idx < len(self.tracks) and self.tracks[idx].present:
                    (self.tracks[idx].solo if solo else self.tracks[idx].mute).click()
        else:
            super().keyPressEvent(e)

    def _dragging(self, on: bool):
        self.empty_label.setText(tr("Let go to add them") if on else tr("Drop songs or folders here"))
        hint = tr("Let go to add the songs")
        if on or self.notice.text() == hint:
            self.notify(hint if on else "")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and e.source() is None:      # not one of our own stems
            e.acceptProposedAction()
            self._dragging(True)

    def dragLeaveEvent(self, e):
        self._dragging(False)

    def dropEvent(self, e):
        self._dragging(False)
        paths, skipped = audio_paths(e.mimeData(), self.out_dir)
        if not paths:
            self.notify(tr("No audio files found"))
        else:
            before = len(self.songs)
            self.add_files(paths)
            added = len(self.songs) - before
            skipped += len(paths) - added
            self.notify(tr("{added} added, {skipped} skipped", added=added, skipped=skipped) if skipped else "")
        e.acceptProposedAction()

    def closeEvent(self, e):
        if self.worker and QMessageBox.question(
                self, tr("Stop splitting and quit?"),
                tr("Closing the window stops the current split and cancels queued songs. Quit anyway?"),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            e.ignore()
            return
        # The worker may have finished while the question was open.
        if self.worker:
            self._cancelled = True
            self.worker.stop()
        if self.thread and self.thread.isRunning():
            self.thread.quit()
            self.thread.wait(30000)     # the model stops at its next chunk
        self._keep_awake(False)
        if self._export_thread:
            self._export_stop.set()
            self._export_thread.join()
        self.player.close()
        for folder in self._copy_dir.values():
            folder.cleanup()
        self.overviews.close()
        self.analyses.close()
        self._save_settings()
        self._save_earlier_splits()     # with lengths and tempos that were found since
        super().closeEvent(e)


def _libsndfile_reads(path: Path) -> bool:
    try:
        sf.info(str(path))
        return True
    except Exception:
        return False


def _ensure_std_streams():
    """Under pythonw.exe (no console) sys.stdout/stderr are None, and libraries that print
    progress bars (tqdm during model downloads) crash. Send that output to a log file.
    The packaged Mac app has streams, but nobody sees them, so it logs to the file as well."""
    bundled = getattr(sys, "frozen", False) and not (sys.stderr and sys.stderr.isatty())
    if bundled:
        sys.stdout = sys.stderr = None
    if sys.stdout is not None and sys.stderr is not None:
        return
    log_dir = eng.app_data_dir()
    log_path = log_dir / "app.log"
    prev_log_path = log_dir / "app.previous.log"
    if log_path.exists():
        try:
            log_path.replace(prev_log_path)
        except OSError:
            pass
    f = open(log_path, "w", encoding="utf-8", errors="replace", buffering=1)
    if sys.stdout is None:
        sys.stdout = f
    if sys.stderr is None:
        sys.stderr = f


def choose_language(settings: QSettings) -> str:
    """The one picked in the menu, or else the system's."""
    codes = i18n.available()
    code = settings.value("language", "")
    return code if code in codes else i18n.best(QLocale.system().uiLanguages(), codes)


class _Buttons(QTranslator):
    """The buttons of questions, in the languages that Qt itself doesn't have."""

    def translate(self, context, text, *_):
        return {"&Yes": tr("Yes"), "&No": tr("No"), "OK": tr("OK")}.get(text)

    def isEmpty(self):
        return False


def set_language(app: QApplication, code: str):
    i18n.use(code)
    if code == "en":
        return
    qt = QTranslator(app)       # buttons, and the menu of a text field
    if not qt.load(f"qtbase_{code}", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
        qt = _Buttons(app)
    app.installTranslator(qt)
    app.setLayoutDirection(Qt.RightToLeft if code in i18n.RIGHT_TO_LEFT else Qt.LeftToRight)


def main():
    _ensure_std_streams()
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("StemSplitter.App")
        except Exception:
            pass
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    app = QApplication(sys.argv)
    app.setOrganizationName("StemSplitter")
    app.setApplicationName("Stem Splitter")
    if not getattr(sys, "frozen", False):       # the packaged app has its own icon
        app.setWindowIcon(QIcon(str(theme.ASSETS / "icon.png")))
    theme.apply(app)
    set_language(app, choose_language(QSettings()))
    w = MainWindow()
    w.show()
    QTimer.singleShot(3000, w.updates.start)        # not while the window is still opening
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
