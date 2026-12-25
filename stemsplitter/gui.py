"""Stem Splitter - desktop UI (PySide6)."""
from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf
from PySide6.QtCore import QObject, QPointF, QSettings, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QAction, QColor, QDesktopServices, QFont, QFontMetrics, QIcon, QKeySequence, QPainter, QPolygonF,
)
from PySide6.QtWidgets import (
    QAbstractButton, QApplication, QComboBox, QDialog, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
    QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea,
    QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

from . import engine as eng
from . import theme
from .player import Player
from .theme import INK, PAPER, font
from .widgets import (
    AUDIO_EXT, SONG, ComboBox, Option, Overview, OverviewLoader, SongList, SplitMark, Tags, Track,
    Waveform, audio_paths, clock, field,
)

REPO = "https://github.com/hmcelik/stem-splitter"

# How the window words the engine's presets: key -> (title, explanation)
MODES = {
    "max6": ("6 stems, maximum quality",
             "A dedicated vocal model, then BS-RoFormer SW for the instruments. Sounds best, takes longest."),
    "sw6": ("6 stems, faster", "BS-RoFormer SW does everything in one pass, in about half the time."),
    "demucs4": ("4 stems", "HTDemucs FT. Needs the least memory and also works without a graphics card."),
    "vox2": ("Vocals and instrumental", "For karaoke and remixes. The two add up to the song exactly."),
}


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


class Worker(QObject):
    progress = Signal(int, float, str)        # job index, fraction, message
    job_done = Signal(int, object)            # job index, Result
    job_failed = Signal(int, str)
    all_done = Signal()
    log = Signal(str)

    def __init__(self, engine: eng.Engine, jobs: list[eng.Job]):
        super().__init__()
        self.engine = engine
        self.jobs = jobs
        self._stop = False

    def stop(self):
        self._stop = True
        self.engine.cancel()

    def run(self):
        handler = QtLogHandler(self.log)
        handler.setLevel(logging.INFO)
        root = logging.getLogger()
        root.addHandler(handler)
        try:
            for i, job in enumerate(self.jobs):
                if self._stop:
                    break
                try:
                    res = self.engine.run(job, lambda f, m, i=i: self.progress.emit(i, f, m))
                    self.job_done.emit(i, res)
                except eng.Cancelled:
                    self.job_failed.emit(i, "Cancelled")
                    break
                except Exception as e:
                    self.log.emit(traceback.format_exc())
                    self.job_failed.emit(i, str(e))
        finally:
            root.removeHandler(handler)
            self.all_done.emit()


# --------------------------------------------------------------------------------------
# Small parts
# --------------------------------------------------------------------------------------

@dataclass
class SongEntry:
    path: Path
    state: str = "new"      # new, waiting, running, done, failed, cancelled
    status: str = "Not split yet"
    progress: float = 0.0
    started: float = 0.0
    job: eng.Job | None = None
    result: eng.Result | None = None
    out_name: str = ""      # name of the song's folder inside the output folder

    def set(self, state: str, status: str):
        self.state, self.status = state, status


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
        p.drawText(self.rect(), Qt.AlignLeft | Qt.AlignVCenter, text)


class PlayButton(QAbstractButton):
    def __init__(self):
        super().__init__()
        self.setFixedSize(44, 44)
        self.setFocusPolicy(Qt.TabFocus)
        self.playing = False
        self.set_playing(False)

    def set_playing(self, on: bool):
        self.playing = on
        self.setAccessibleName("Pause" if on else "Play")
        self.setToolTip(self.accessibleName() + " (Space)")
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QColor("#8fc4ee") if self.hasFocus() else Qt.NoPen)
        p.setBrush(QColor("#ffffff" if self.underMouse() else PAPER))
        p.drawEllipse(self.rect().adjusted(1, 1, -1, -1))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(INK))
        if self.playing:
            p.drawRoundedRect(15, 14, 5, 16, 1, 1)
            p.drawRoundedRect(24, 14, 5, 16, 1, 1)
        else:
            p.drawPolygon(QPolygonF.fromList([QPointF(17, 13), QPointF(17, 31), QPointF(32, 22)]))


def label(text: str = "", soft: bool = False, px: int = 14, weight=QFont.Medium, wrap: bool = False) -> QLabel:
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
        w.setFont(font(15, QFont.DemiBold))
    w.setFocusPolicy(Qt.TabFocus)       # a click must not take the space bar away from the player
    w.clicked.connect(lambda: action())
    return w


def page(*margins) -> tuple[QWidget, QVBoxLayout]:
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(*(margins or (0, 0, 0, 0)))
    return w, lay


class SetupPage(QWidget):
    """Gets its height from its width. Without this, Qt reserves the height the wrapped texts
    would need at the narrowest width, and shows a scroll bar for nothing."""

    def minimumSizeHint(self):
        return QSize(super().minimumSizeHint().width(), 0)


def scrolling(content: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    area.setFocusPolicy(Qt.NoFocus)
    content.setObjectName("clear")
    area.setWidget(content)
    return area


# --------------------------------------------------------------------------------------
# Main window
# --------------------------------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        from . import __version__
        self.setWindowTitle(f"Stem Splitter {__version__}")
        self.resize(1180, 780)
        self.setMinimumSize(980, 560)
        self.setAcceptDrops(True)
        self.settings = QSettings()
        self.engine = eng.Engine()
        self.songs: list[SongEntry] = []
        self.thread: QThread | None = None
        self.worker: Worker | None = None
        self.running_indices: list[int] = []
        self._cancelled = False
        self._awake: subprocess.Popen | None = None

        self.shown: SongEntry | None = None
        self.tracks: list[Track] = []
        self.length = 0.0                           # of the song in the player, seconds
        self.overviews = OverviewLoader(self)
        self.overviews.ready.connect(self._on_overview)
        self.player = Player(self)
        self.player.position.connect(self._on_position)
        self.player.playing.connect(self._on_playing)
        self.player.failed.connect(self.notify)

        self._build_ui()
        self._restore_settings()
        self.device_label.setText(eng.Engine.device_info())
        self.empty_device.setText(eng.Engine.device_info())
        self.clock = QTimer(self)
        self.clock.setInterval(1000)
        self.clock.timeout.connect(self._show_elapsed)

    # -- UI -----------------------------------------------------------------------
    def _build_ui(self):
        self._build_log()
        self._build_actions()

        # Song list
        self.queue = SongList()
        self.queue.currentRowChanged.connect(self.show_song)
        self.queue.remove_requested.connect(self.remove_selected)
        self.queue.setContextMenuPolicy(Qt.CustomContextMenu)
        self.queue.customContextMenuRequested.connect(self._song_menu)
        self.device_label = label(soft=True, px=12, wrap=True)
        more = QPushButton("•••"); more.setObjectName("plain"); more.setAccessibleName("Menu")
        more.setFocusPolicy(Qt.TabFocus)
        more.setMenu(self._fill_menu(QMenu(self)))
        self.remove_btn = button("Remove", self.remove_selected, "plain")
        rail, lay = page(0, 16, 0, 14)
        rail.setObjectName("rail"); rail.setFixedWidth(264)
        top = QHBoxLayout(); top.setContentsMargins(20, 0, 10, 0)
        top.addWidget(label("Songs", px=18, weight=QFont.Bold), 1); top.addWidget(more)
        buttons = QHBoxLayout(); buttons.setContentsMargins(12, 0, 12, 0)
        buttons.addWidget(button("Add songs…", self.pick_files), 1); buttons.addWidget(self.remove_btn)
        foot = QHBoxLayout(); foot.setContentsMargins(20, 4, 16, 0); foot.addWidget(self.device_label)
        lay.addLayout(top); lay.addSpacing(4); lay.addWidget(self.queue, 1); lay.addLayout(buttons)
        lay.addLayout(foot)

        # Selected song
        self.song_title = Title(24, QFont.Bold)
        self.song_meta = label(soft=True)
        self.again_btn = button("Split again…", self._split_again, "plain")
        self.export_all_btn = button("Export all…", self.export_all)
        self.open_folder_btn = button("Open folder", self.open_song_folder)
        self.back_btn = button("Back to the stems", self._back_to_stems)
        head = QHBoxLayout()
        names = QVBoxLayout(); names.setSpacing(2)
        names.addWidget(self.song_title); names.addWidget(self.song_meta)
        head.addLayout(names, 1)
        head.addSpacing(12)
        for b in (self.again_btn, self.export_all_btn, self.open_folder_btn, self.back_btn):
            head.addWidget(b, 0, Qt.AlignTop)

        self.views = QStackedWidget()
        self.setup_view = self._build_setup()
        self.run_view = self._build_run()
        self.mixer_view = self._build_mixer()
        for v in (self.setup_view, self.run_view, self.mixer_view):
            self.views.addWidget(v)
        song, lay = page(28, 20, 28, 20)
        lay.setSpacing(14)
        lay.addLayout(head); lay.addWidget(self.views, 1)

        work = QWidget(); row = QHBoxLayout(work)
        row.setContentsMargins(0, 0, 0, 0); row.setSpacing(0)
        row.addWidget(rail); row.addWidget(song, 1)

        self.empty_view = self._build_empty()
        self.pages = QStackedWidget()
        self.pages.addWidget(self.empty_view); self.pages.addWidget(work)
        self.setCentralWidget(self.pages)

        self.drop_veil = QLabel("Drop to add to your songs", self.pages)
        self.drop_veil.setAlignment(Qt.AlignCenter)
        self.drop_veil.setFont(font(24, QFont.Bold))
        self.drop_veil.setStyleSheet("background: rgba(22, 24, 28, 215);")
        self.drop_veil.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.drop_veil.hide()

    def _build_empty(self) -> QWidget:
        w, lay = page(40, 30, 40, 20)
        self.mark = SplitMark()
        self.empty_device = label(soft=True, px=12)
        lay.addStretch(3)
        lay.addWidget(self.mark, 0, Qt.AlignCenter)
        lay.addSpacing(10)
        lay.addWidget(label("Drop songs here to split them", px=28, weight=QFont.Bold), 0, Qt.AlignCenter)
        lay.addSpacing(2)
        lay.addWidget(label("WAV, FLAC, MP3, M4A and more, or a whole folder", soft=True, px=15), 0, Qt.AlignCenter)
        lay.addSpacing(18)
        lay.addWidget(button("Choose songs…", self.pick_files, "primary"), 0, Qt.AlignCenter)
        lay.addStretch(4)
        lay.addWidget(self.empty_device, 0, Qt.AlignCenter)
        return w

    def _build_setup(self) -> QWidget:
        self.error_label = label(wrap=True); self.error_label.setObjectName("error")
        self.setup_wave = Waveform(height=72)

        self.modes: dict[str, Option] = {}
        mode_col = QVBoxLayout(); mode_col.setSpacing(4)
        mode_col.addWidget(label("Split into", px=16, weight=QFont.Bold))
        mode_box = QWidget(); mode_box.setObjectName("clear")
        mode_lay = QVBoxLayout(mode_box); mode_lay.setContentsMargins(0, 0, 0, 0); mode_lay.setSpacing(4)
        for key in eng.PRESETS:
            self.modes[key] = o = Option(*MODES[key], exclusive=True)
            o.toggled.connect(self._options_changed)
            mode_lay.addWidget(o)
        mode_col.addWidget(mode_box); mode_col.addStretch(1)

        self.split_vocals_chk = Option("Lead and backing vocals",
                                       "Separates harmonies, doubles and ad-libs from the main vocal.", False)
        self.dereverb_chk = Option("Dry vocal and reverb",
                                   "Takes the room and echo off the (lead) vocal.", False)
        self.split_drums_chk = Option("Drum kit", "Kick, snare, toms, hi-hat, ride and crash. "
                                      "Cymbals bleed into each other a little.", False)
        self.keep_full_chk = Option("Keep the full stems too",
                                    "Also saves the vocals or drums in one piece.", False)
        self.keep_full_chk.setChecked(True)
        extra_col = QVBoxLayout(); extra_col.setSpacing(4)
        extra_col.addWidget(label("Split further", px=16, weight=QFont.Bold))
        for o in self._checks().values():
            o.toggled.connect(self._options_changed)
            extra_col.addWidget(o)
        extra_col.addStretch(1)
        cols = QHBoxLayout(); cols.setSpacing(20)
        cols.addLayout(mode_col, 1); cols.addLayout(extra_col, 1)

        self.count_label = label(px=16, weight=QFont.Bold)
        self.tags = Tags()

        self.quality_cb = ComboBox("Quality")
        self.quality_cb.addItems(list(eng.QUALITY))
        self.quality_cb.setToolTip("Each step up takes about twice as long and leaves fewer artefacts")
        self.format_cb = ComboBox("Format"); self.format_cb.addItems(list(eng.OUTPUT_FORMATS))
        self.vocal_cb = ComboBox("Vocal model")
        for k, v in eng.VOCAL_MODELS.items():
            self.vocal_cb.addItem(v, k)
        self.vocal_cb.view().setMinimumWidth(360)
        self.precision_cb = ComboBox("Precision")
        for text, key in eng.PRECISIONS.items():
            self.precision_cb.addItem(text, key)
        self.precision_cb.setToolTip(
            "FP16 takes about half the memory and is usually faster, with a difference that is very hard "
            "to hear.\nUse it with 8 GB of graphics memory or less, or a Mac with 16 GB or less.")
        self.residual_cb = ComboBox("Leftover")
        self.residual_cb.addItem("Discard", "none")
        self.residual_cb.addItem("Save as a stem", "file")
        self.residual_cb.addItem("Add to Other", "other")
        self.residual_cb.setToolTip("What is left of the song after taking out all stems. "
                                    "Keep it if the stems must add up to the song exactly.")
        self.residual_cb.currentIndexChanged.connect(self._options_changed)
        grid = QGridLayout(); grid.setHorizontalSpacing(14)
        for i, (name, box, width) in enumerate((
                ("Quality", self.quality_cb, 3), ("Format", self.format_cb, 4), ("Vocal model", self.vocal_cb, 5),
                ("Precision", self.precision_cb, 3), ("Leftover", self.residual_cb, 3))):
            grid.addWidget(field(name, box), 0, i)
            grid.setColumnStretch(i, width)

        content = SetupPage()
        lay = QVBoxLayout(content); lay.setContentsMargins(0, 0, 8, 0)
        lay.setSpacing(16)
        lay.addWidget(self.error_label); lay.addWidget(self.setup_wave); lay.addLayout(cols)
        result = QVBoxLayout(); result.setSpacing(8)
        result.addWidget(self.count_label); result.addWidget(self.tags)
        lay.addLayout(result); lay.addLayout(grid); lay.addStretch(1)

        self.out_dir_label = Title(14, QFont.Medium)
        self.go_btn = button("Split stems", self.start, "primary")
        self.only_btn = button("Only this song", lambda: self.start(only_this=True))
        bar = QHBoxLayout(); bar.setSpacing(10)
        where = QVBoxLayout(); where.setSpacing(1)
        where.addWidget(label("Saves to", soft=True, px=12)); where.addWidget(self.out_dir_label)
        bar.addLayout(where, 1); bar.addWidget(button("Change…", self.pick_out_dir, "plain"))
        bar.addSpacing(8); bar.addWidget(self.only_btn); bar.addWidget(self.go_btn)

        w, lay = page()
        lay.setSpacing(14)
        lay.addWidget(scrolling(content), 1); lay.addLayout(bar)
        return w

    def _build_run(self) -> QWidget:
        self.run_wave = Waveform(height=170)
        self.run_percent = label(px=44, weight=QFont.Bold)
        self.run_percent.setFont(font(44, QFont.Bold, tabular=True))
        self.status = label(px=16, wrap=True)
        self.run_note = label(soft=True, wrap=True)
        self.run_tags = Tags()
        self.cancel_btn = button("Cancel", self.cancel)
        text = QVBoxLayout(); text.setSpacing(4)
        text.addWidget(self.run_percent); text.addWidget(self.status); text.addWidget(self.run_note)
        row = QHBoxLayout()
        row.addLayout(text, 1); row.addWidget(self.cancel_btn, 0, Qt.AlignTop)
        w, lay = page()
        lay.setSpacing(18)
        lay.addSpacing(10); lay.addWidget(self.run_wave); lay.addLayout(row)
        lay.addWidget(self.run_tags); lay.addStretch(1)
        return w

    def _build_mixer(self) -> QWidget:
        content, self.track_box = page(0, 0, 4, 0)
        self.track_box.setSpacing(0)
        self.track_box.addStretch(1)
        self.play_btn = PlayButton()
        self.play_btn.clicked.connect(self.player.toggle)
        self.time_label = label()
        self.time_label.setFont(font(18, QFont.DemiBold, tabular=True))
        self.notice = label(soft=True, wrap=True)
        self.notice.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        bar = QHBoxLayout(); bar.setSpacing(12)
        bar.addWidget(self.play_btn); bar.addWidget(self.time_label); bar.addWidget(self.notice, 1)
        w, lay = page()
        lay.setSpacing(14)
        lay.addWidget(scrolling(content), 1); lay.addLayout(bar)
        self.notice_timer = QTimer(self); self.notice_timer.setSingleShot(True)
        self.notice_timer.timeout.connect(lambda: self.notify(""))
        self.notify("")
        return w

    def _build_log(self):
        self.log_view = QPlainTextEdit(); self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(3000)
        f = QFont("Menlo" if eng.IS_MAC else "Consolas"); f.setPixelSize(12); f.setStyleHint(QFont.Monospace)
        self.log_view.setFont(f)
        self.log_window = QDialog(self)
        self.log_window.setWindowTitle("Log")
        self.log_window.resize(760, 420)
        lay = QVBoxLayout(self.log_window)
        lay.addWidget(self.log_view)
        lay.addWidget(button("Copy", lambda: QApplication.clipboard().setText(self.log_view.toPlainText())),
                      0, Qt.AlignRight)

    def _build_actions(self):
        def act(text, slot, key=None):
            a = QAction(text, self)
            if key:
                a.setShortcut(key)
            a.triggered.connect(lambda: slot())
            self.addAction(a)
            return a

        self.menu_actions = [
            act("Add songs…", self.pick_files, QKeySequence.Open),
            act("Open output folder", self.open_out_dir),
            None,
            act("Show log", self.show_log, QKeySequence("Ctrl+L")),
            act("Report a problem", lambda: QDesktopServices.openUrl(QUrl(REPO + "/issues"))),
            act("Stem Splitter on GitHub", lambda: QDesktopServices.openUrl(QUrl(REPO))),
        ]
        if eng.IS_MAC:
            bar = self.menuBar()
            self._fill_menu(bar.addMenu("File"), self.menu_actions[:2])
            self._fill_menu(bar.addMenu("Help"), self.menu_actions[3:])

    def _fill_menu(self, menu: QMenu, actions=None) -> QMenu:
        for a in actions or self.menu_actions:
            menu.addAction(a) if a else menu.addSeparator()
        return menu

    def show_log(self):
        self.log_window.show()
        self.log_window.raise_()
        self.log_window.activateWindow()

    # -- settings -------------------------------------------------------------------
    def _restore_settings(self):
        s = self.settings
        self.modes.get(s.value("preset"), self.modes["max6"]).setChecked(True)
        self._restore_combo(self.vocal_cb, "vocal_model", data=True)
        self._restore_combo(self.quality_cb, "quality")
        self._restore_combo(self.format_cb, "format")
        self._restore_combo(self.residual_cb, "residual", data=True)
        if not eng.Engine.gpu()[0]:
            self.precision_cb.setCurrentIndex(self.precision_cb.findData("fp32"))
            self.precision_cb.setEnabled(False)
            self.precision_cb.setToolTip("FP16 needs an NVIDIA or Apple GPU")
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
        s.setValue("preset", self.preset())
        s.setValue("vocal_model", self.vocal_cb.currentData())
        s.setValue("quality", self.quality_cb.currentText())
        s.setValue("format", self.format_cb.currentText())
        s.setValue("residual", self.residual_cb.currentData())
        if self.precision_cb.isEnabled():
            s.setValue("precision", self.precision_cb.currentData())
        s.setValue("out_dir", str(self.out_dir))
        for key, chk in self._checks().items():
            s.setValue(key, chk.isChecked())

    def _checks(self) -> dict[str, Option]:
        return {"split_vocals": self.split_vocals_chk, "dereverb": self.dereverb_chk,
                "split_drums": self.split_drums_chk, "keep_full": self.keep_full_chk}

    def preset(self) -> str:
        return next((k for k, o in self.modes.items() if o.isChecked()), "max6")

    def _options_changed(self, *_):
        p = eng.PRESETS[self.preset()]
        self.vocal_cb.setEnabled(p.key in ("max6", "vox2"))
        self.split_drums_chk.setEnabled("drums" in p.stems)
        self.keep_full_chk.setEnabled(any(
            o.isChecked() and o.isEnabled()
            for o in (self.split_vocals_chk, self.dereverb_chk, self.split_drums_chk)))
        names, full = eng.expected_stems(self._make_job(Path("song"), Path("out")))
        parts = len(names) - len(full)
        self.count_label.setText(f"You'll get {parts} stems" + (f", plus {len(full)} full one{'s' * (len(full) > 1)}" if full else ""))
        self.tags.show_names(names)

    def _make_job(self, song: Path, folder: Path) -> eng.Job:
        return eng.Job(
            input_path=song,
            output_dir=folder,
            preset=self.preset(),
            vocal_model=self.vocal_cb.currentData(),
            quality=self.quality_cb.currentText(),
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
        home = str(Path.home())
        text = str(d)
        self.out_dir_label.setText("~" + text[len(home):] if eng.IS_MAC and text.startswith(home + "/") else text)
        self.out_dir_label.setToolTip(text)

    def pick_out_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", str(self.out_dir))
        if d:
            self._set_out_dir(Path(d))
            self._save_settings()

    def open_out_dir(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.out_dir)))

    # -- song list --------------------------------------------------------------------
    def pick_files(self):
        start = self.settings.value("last_open_dir", str(Path.home()))
        exts = " ".join("*" + e for e in sorted(AUDIO_EXT))
        files, _ = QFileDialog.getOpenFileNames(self, "Add songs", start, f"Audio ({exts});;All files (*)")
        if files:
            self.settings.setValue("last_open_dir", str(Path(files[0]).parent))
            self.add_files([Path(f) for f in files])

    def add_files(self, paths: list[Path]):
        known = {s.path for s in self.songs}
        for p in paths:
            if p in known:
                continue
            known.add(p)
            self.songs.append(SongEntry(p))
            item = QListWidgetItem()
            item.setData(SONG, self.songs[-1])
            item.setData(Qt.AccessibleTextRole, p.stem)
            item.setToolTip(str(p))
            self.queue.addItem(item)
        if self.queue.currentRow() < 0 and self.songs:
            self.queue.setCurrentRow(0)
        self.pages.setCurrentIndex(1 if self.songs else 0)
        self.queue.setFocus()
        self._refresh_buttons()

    def remove_selected(self):
        r = self.queue.currentRow()
        if r < 0 or r in self.running_indices:
            return
        # takeItem() changes the selection, which must not look up songs in a half-updated list.
        self.queue.blockSignals(True)
        self.queue.takeItem(r)
        self.queue.blockSignals(False)
        del self.songs[r]
        self.running_indices = [i - (i > r) for i in self.running_indices]
        self.show_song(self.queue.currentRow())
        self.pages.setCurrentIndex(1 if self.songs else 0)

    def _song_menu(self, pos):
        if not self.queue.itemAt(pos):
            return
        menu = QMenu(self)
        a = menu.addAction("Remove from the list", self.remove_selected)
        a.setEnabled(self.queue.currentRow() not in self.running_indices)
        menu.exec(self.queue.mapToGlobal(pos))

    def _refresh_item(self, i: int):
        self.queue.update(self.queue.model().index(i, 0))

    def _assign_folder(self, song: SongEntry):
        """Give every song its own folder, also when two songs share a name (a.wav and a.mp3)."""
        if song.out_name:
            return
        taken = {s.out_name.lower() for s in self.songs}
        name, n = song.path.stem, 2
        while name.lower() in taken:
            name, n = f"{song.path.stem} ({n})", n + 1
        song.out_name = name

    # -- processing -----------------------------------------------------------------
    def _to_split(self) -> list[int]:
        return [i for i, s in enumerate(self.songs) if s.state in ("new", "failed", "cancelled")]

    def start(self, only_this: bool = False):
        sel = self.queue.currentRow()
        if sel < 0:
            return
        todo = [sel] if only_this or self.songs[sel].state == "done" else self._to_split()
        todo = [i for i in todo if i not in self.running_indices]
        self._save_settings()
        for i in todo:
            s = self.songs[i]
            self._assign_folder(s)
            s.job = self._make_job(s.path, self.out_dir / s.out_name)
            s.set("waiting", "Waiting")
            s.progress = 0.0
        if self.worker:         # goes on after the songs that are being split now
            self.running_indices += todo
            self.worker.jobs += [self.songs[i].job for i in todo]
        else:
            self._launch(todo)
        self.show_song(sel)
        self.queue.viewport().update()

    def _launch(self, todo: list[int]):
        self.running_indices = todo
        self._cancelled = False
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

    def _keep_awake(self, on: bool):
        """Stop a Mac from going to sleep in the middle of a split."""
        if on and eng.IS_MAC:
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
            self.cancel_btn.setText("Cancelling…")

    def _on_progress(self, j: int, frac: float, msg: str):
        i = self.running_indices[j]
        s = self.songs[i]
        if s.state != "running":
            s.started = time.monotonic()
        s.set("running", msg)
        s.progress = frac
        self._refresh_item(i)
        if s is self.shown:
            if self.views.currentWidget() is not self.run_view:
                self.show_song(i)
            self._show_progress()

    def _on_log(self, text: str):
        self.log_view.appendPlainText(text)
        if text.startswith("Loading model") and self.shown and self.shown.state == "running":
            self.run_note.setText("Loading the model. The first time, it has to download (0.2 to 0.9 GB).")

    def _on_done(self, j: int, res: eng.Result):
        i = self.running_indices[j]
        s = self.songs[i]
        self.overviews.forget(res.stems.values())
        s.result = res
        s.set("done", f"{len(res.stems) - len(res.full_stems)} stems")
        self._refresh_item(i)
        self.log_view.appendPlainText(f"{s.path.name}: leftover {res.residual_db:.0f} dB relative to the song")
        if s is self.shown:
            self.show_song(i)

    def _on_failed(self, j: int, err: str):
        i = self.running_indices[j]
        s = self.songs[i]
        if err == "Cancelled":
            self._not_split(s)
        else:
            s.set("failed", err)
            self.log_view.appendPlainText(f"ERROR ({s.path.name}): {err}")
        self._refresh_item(i)
        if s is self.shown:
            self.show_song(i)

    @staticmethod
    def _not_split(s: SongEntry):
        """After a cancelled run: stems of an earlier split are still there."""
        s.set("done", "") if s.result else s.set("cancelled", "Cancelled")

    def _on_all_done(self):
        if self.thread:
            self.thread.quit()
            self.thread.wait()
        self.thread = self.worker = None
        self._keep_awake(False)
        self.clock.stop()
        left = [i for i in self.running_indices if self.songs[i].state in ("waiting", "running")]
        self.running_indices = []
        self.cancel_btn.setEnabled(True)
        if left and not self._cancelled:    # added just as the last song finished
            self._launch(left)
            return
        for i in left:
            self._not_split(self.songs[i])
        self.queue.viewport().update()
        if self.shown and self.views.currentWidget() is self.run_view:
            self.show_song(self.queue.currentRow())
        self._refresh_buttons()

    def _show_progress(self):
        s = self.shown
        if s.state == "waiting":
            self.run_percent.setText("Waiting")
            self.status.setText("This song is split after the ones before it.")
            self.run_note.setText("")
        else:
            self.run_percent.setText(f"{s.progress:.0%}")
            m = re.fullmatch(r"Pass (\d+)/(\d+) - (.*?)(?: - (\d+)%)?", s.status)
            self.status.setText(f"Pass {m[1]} of {m[2]}: {m[3]}" if m else s.status)
            if not m or m[4]:
                self._show_elapsed()
        self.run_wave.set_state(progress=s.progress)

    def _show_elapsed(self):
        s = self.shown
        if s and s.state == "running" and not (self.run_note.text().startswith("Loading") and
                                               not s.status.endswith("%")):
            self.run_note.setText(f"{clock(time.monotonic() - s.started)} so far. You can keep adding songs.")

    # -- selected song ----------------------------------------------------------------
    def show_song(self, i: int, setup: bool = False):
        s = self.songs[i] if 0 <= i < len(self.songs) else None
        self.shown = s
        self._clear_tracks()
        self.song_title.setText(s.path.stem if s else "")
        self.song_meta.setText("")
        if not s:
            self._refresh_buttons()
            return
        if s.state in ("waiting", "running"):
            names, full = eng.expected_stems(s.job)
            self.run_wave.set_state(peaks=None, progress=s.progress, progress_colors=[
                theme.stem_color(n) for n in names if n not in full])
            self.run_tags.show_names(names)
            self.run_note.setText("")
            n = len(self.running_indices)
            if not self._cancelled:
                self.cancel_btn.setText(f"Cancel all {n} songs" if n > 1 else "Cancel")
            self.views.setCurrentWidget(self.run_view)
            self._show_progress()
        elif s.result and s.state != "failed" and not setup:
            self.views.setCurrentWidget(self.mixer_view)
            self._build_tracks(s)
        else:
            self.setup_wave.set_state(peaks=None)
            self.error_label.setVisible(s.state == "failed")
            self.error_label.setText(f"This song couldn't be split: {s.status}\nThe log in the ••• menu has the details.")
            self.views.setCurrentWidget(self.setup_view)
        self._refresh_buttons()
        self.overviews.request(s.path)

    def _refresh_buttons(self):
        s = self.shown
        view = self.views.currentWidget()
        mixing = bool(s) and view is self.mixer_view
        for b in (self.again_btn, self.export_all_btn, self.open_folder_btn):
            b.setVisible(mixing)
        self.back_btn.setVisible(bool(s and s.result) and view is self.setup_view)
        self.remove_btn.setEnabled(bool(s) and self.queue.currentRow() not in self.running_indices)
        n = len(self._to_split())
        batch = bool(s) and s.state != "done" and n > 1
        self.go_btn.setText(f"Split all {n} songs" if batch else "Split again" if s and s.result else "Split stems")
        self.only_btn.setVisible(batch)

    def _split_again(self):
        self.show_song(self.queue.currentRow(), setup=True)

    def _back_to_stems(self):
        if self.shown.state == "failed":
            self.shown.set("done", "")
        self.show_song(self.queue.currentRow())

    def _on_overview(self, path: Path, o):
        s = self.shown
        if not s:
            return
        if path == s.path:
            if isinstance(o, Overview):
                self.song_meta.setText(f"{clock(o.seconds)}   {o.rate / 1000:g} kHz   "
                                       f"{'Mono' if o.channels == 1 else 'Stereo' if o.channels == 2 else str(o.channels) + ' channels'}   "
                                       f"{path.suffix[1:].upper()}")
                for w in (self.setup_wave, self.run_wave):
                    w.set_state(peaks=o.peaks, scale=float(o.peaks.max()) or 1.0)
            else:
                self.song_meta.setText(str(o))
        for t in self.tracks:
            if t.path == path:
                t.show_overview(o)
        # One scale for all tracks, so their heights compare. Full stems count too.
        loudest = max((float(t.wave.peaks.max()) for t in self.tracks if t.wave.peaks is not None), default=0)
        for t in self.tracks:
            t.wave.set_state(scale=loudest or 1.0)
            if t.path == path and isinstance(o, Overview):
                self.length = max(self.length, o.seconds)
                self._show_time(0.0 if not self.player.is_playing else None)

    # -- stems ------------------------------------------------------------------------
    def _clear_tracks(self):
        if self.tracks:
            self.player.load({})
        for t in self.tracks:
            self.track_box.removeWidget(t)
            t.hide()
            t.deleteLater()
        self.tracks = []
        self.length = 0.0

    def _build_tracks(self, s: SongEntry):
        full = s.result.full_stems
        for k, (name, path) in enumerate(s.result.stems.items()):
            part = ("vocals" in full and "vocals" in name and name != "vocals"
                    or "lead vocals" in full and name.startswith("lead vocals ")
                    or "drums" in full and name in eng.DRUM_PIECES.values())
            t = Track(name, path, full=name in full, child=part)
            t.changed.connect(self._apply_mix)
            t.seek.connect(self._seek)
            t.save_requested.connect(self.save_stem)
            self.tracks.append(t)
            self.track_box.insertWidget(k, t)
        self._show_time(0.0)
        self._apply_mix()
        self.player.load({t.name: t.path for t in self.tracks})
        for t in self.tracks:
            self.overviews.request(t.path)

    def _apply_mix(self):
        soloed = any(t.solo.isChecked() for t in self.tracks)
        gains = {}
        for t in self.tracks:
            on = t.solo.isChecked() if soloed else not t.mute.isChecked()
            t.set_audible(on)
            gains[t.name] = (t.level.value() / 100) ** 2 if on else 0.0
        self.player.set_gains(gains)

    def _seek(self, where: float):
        self.player.seek(min(max(where, 0.0), 1.0) * self.length)

    def _on_position(self, seconds: float):
        if self.tracks:
            self._show_time(seconds)

    def _show_time(self, seconds: float | None):
        if seconds is not None:
            self.now = seconds
        self.time_label.setText(f"{clock(self.now)} / {clock(self.length)}")
        for t in self.tracks:
            t.wave.set_state(playhead=self.now / self.length if self.length else 0.0)

    def _on_playing(self, on: bool):
        self.play_btn.set_playing(on)

    def notify(self, text: str):
        """Shows a message next to the player for a while; the rest of the time a hint is there."""
        self.notice.setText(text or "Drag a colored label into your DAW. Click a waveform to jump there.")
        if text:
            self.notice_timer.start(8000)

    def save_stem(self, t: Track):
        start = str(Path(self.settings.value("last_save_dir", str(Path.home()))) / t.path.name)
        filters = "Same as source (*%s);;WAV 32-bit float (*.wav);;WAV 24-bit (*.wav);;FLAC 24-bit (*.flac)" % t.path.suffix
        dest, chosen = QFileDialog.getSaveFileName(self, f"Save {t.name}", start, filters)
        if not dest:
            return
        dest = Path(dest)
        self.settings.setValue("last_save_dir", str(dest.parent))
        try:
            if chosen.startswith("Same"):
                shutil.copy2(t.path, dest)
            else:
                data, sr = sf.read(str(t.path), dtype="float32", always_2d=True)
                eng.write_audio(dest, data.T, sr, chosen.split(" (")[0])
            self.notify(f"Saved {dest.name}")
        except Exception as e:
            QMessageBox.critical(self, "The stem wasn't saved", str(e))

    def open_song_folder(self):
        if self.shown and self.shown.result:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(next(iter(self.shown.result.stems.values())).parent)))

    def export_all(self):
        s = self.shown
        if not s or not s.result:
            return
        d = QFileDialog.getExistingDirectory(self, "Copy all stems to", str(self.out_dir))
        if not d:
            return
        try:
            for p in s.result.stems.values():
                shutil.copy2(p, Path(d) / p.name)
        except (OSError, shutil.SameFileError) as e:
            QMessageBox.critical(self, "The stems weren't exported", str(e))
            return
        self.notify(f"Copied {len(s.result.stems)} stems to {d}")

    # -- window -----------------------------------------------------------------------
    def keyPressEvent(self, e):
        if self.tracks and e.key() == Qt.Key_Space:
            self.player.toggle()
        elif self.tracks and self.length and e.key() in (Qt.Key_Left, Qt.Key_Right):
            self._seek((self.now + (5 if e.key() == Qt.Key_Right else -5)) / self.length)
        else:
            super().keyPressEvent(e)

    def _dragging(self, on: bool):
        self.mark.set_apart(on)
        self.drop_veil.setGeometry(self.pages.rect())
        self.drop_veil.setVisible(on and self.pages.currentIndex() == 1)
        self.drop_veil.raise_()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and e.source() is None:      # not one of our own stems
            e.acceptProposedAction()
            self._dragging(True)

    def dragLeaveEvent(self, e):
        self._dragging(False)

    def dropEvent(self, e):
        self._dragging(False)
        self.add_files(audio_paths(e.mimeData()))
        e.acceptProposedAction()

    def closeEvent(self, e):
        if self.worker:
            self._cancelled = True
            self.worker.stop()
        if self.thread and self.thread.isRunning():
            self.thread.quit()
            self.thread.wait(30000)     # the model stops at its next chunk
        self._keep_awake(False)
        self.player.close()
        self.overviews.close()
        self._save_settings()
        super().closeEvent(e)


def _ensure_std_streams():
    """Under pythonw.exe (no console) sys.stdout/stderr are None, and libraries that print
    progress bars (tqdm during model downloads) crash. Send that output to a log file.
    The packaged Mac app has streams, but nobody sees them, so it logs to the file as well."""
    bundled = getattr(sys, "frozen", False) and not (sys.stderr and sys.stderr.isatty())
    if bundled:
        sys.stdout = sys.stderr = None
    if sys.stdout is not None and sys.stderr is not None:
        return
    log_path = eng.app_data_dir() / "app.log"
    f = open(log_path, "w", encoding="utf-8", errors="replace", buffering=1)
    if sys.stdout is None:
        sys.stdout = f
    if sys.stderr is None:
        sys.stderr = f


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
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
