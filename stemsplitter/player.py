"""Plays all stems of a song in sync, with a level per stem, meters and a loop.

`Player` lives in the GUI thread. The audio is read, mixed and handed to the sound card by a
`_Feeder` in a thread of its own, so a busy interface doesn't make the sound stutter.
"""
from __future__ import annotations

import os
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices

from . import engine as eng
from .i18n import tr

BUFFER_SECONDS = 0.2
MASTER = "*"        # the sum of all stems, in the levels


class StemMixer:
    """Reads several audio files of the same length side by side and sums them."""

    def __init__(self, paths: dict[str, Path]):
        self.files: dict[str, sf.SoundFile] = {}
        try:
            for name, path in paths.items():
                self.files[name] = sf.SoundFile(str(path))
        except Exception:
            self.close()
            raise
        self.rate = max((f.samplerate for f in self.files.values()), default=44100)
        self.frames = max((f.frames for f in self.files.values()), default=0)
        self.pos = 0
        self._gains: dict[str, float] = {}      # what the last block ended with

    def read(self, n: int, gains: dict[str, float]) -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
        """The next n frames (fewer at the end of the song) as stereo float32, and the peak of
        every audible stem in them (left, right). Level changes are spread over the block, so
        they don't click."""
        n = max(0, min(n, self.frames - self.pos))
        out = np.zeros((n, 2), np.float32)
        levels = {}
        for name, f in self.files.items():
            new = gains.get(name, 1.0)
            old = self._gains.get(name, new)
            self._gains[name] = new
            if not n or (old == new == 0) or self.pos >= f.frames:
                continue
            if f.tell() != self.pos:
                f.seek(self.pos)
            x = f.read(n, dtype="float32", always_2d=True)[:, :2]      # mono is spread to both sides
            if len(x):
                x = x * (new if old == new else np.linspace(old, new, n, dtype=np.float32)[:len(x), None])
                out[:len(x)] += x
                peak = np.abs(x).max(axis=0)
                levels[name] = float(peak[0]), float(peak[-1])
        self.pos += n
        return out, levels

    def seek(self, frame: int):
        self.pos = max(0, min(frame, self.frames))

    def close(self):
        for f in self.files.values():
            f.close()
        self.files = {}


def export_mix(paths: dict[str, Path], gains: dict[str, float], master: float, dest: Path, fmt: str,
               stopped: Callable[[], bool] = lambda: False) -> bool:
    """Write the mix with these levels to one file, at the sample rate of the stems if the format
    has it. True when the format clipped it. `dest` only changes once the whole mix is written: not
    after an error, and not when `stopped` ends it early with Cancelled."""
    # Only what can be heard has to be read.
    mixer = StemMixer({name: path for name, path in paths.items() if gains.get(name, 1.0)})

    def blocks():
        while mixer.pos < mixer.frames:
            if stopped():
                raise eng.Cancelled()
            yield mixer.read(1 << 16, gains)[0] * np.float32(master)

    try:
        fd, name = tempfile.mkstemp(prefix=".mix-", suffix=dest.suffix, dir=dest.parent)
        os.close(fd)
        part = Path(name)
        try:
            clipped = eng.write_blocks(part, blocks(), mixer.rate, 2, fmt)
            if os.name != "nt":         # mkstemp makes files that only their owner can read
                umask = os.umask(0)
                os.umask(umask)
                part.chmod(0o666 & ~umask)
            os.replace(part, dest)
        finally:
            part.unlink(missing_ok=True)
    finally:
        mixer.close()
    return clipped


class _Feeder(QObject):
    position = Signal(float)
    levels = Signal(object)
    playing = Signal(bool)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self.master = 1.0
        self.loop: tuple[float, float] | None = None    # seconds
        self.lock = threading.Lock()
        self.gains: dict[str, float] = {}
        self.mixer: StemMixer | None = None
        self.sink = None
        self.device_id = None                           # the output the sink is open on
        self.devices = QMediaDevices(self)              # tells when the outputs change
        self.devices.audioOutputsChanged.connect(self._outputs_changed)
        self.timer = None

    @Slot(object)
    def load(self, paths):
        self._stop_sink()
        if self.mixer:
            self.mixer.close()
        self.mixer = None
        self.playing.emit(False)
        if paths:
            try:
                self.mixer = StemMixer(paths)
            except Exception as e:
                self.failed.emit(tr("Couldn't open the stems: {reason}", reason=e))

    @Slot()
    def play(self):
        if not self.mixer or self.sink:
            return
        if self.mixer.pos >= self.mixer.frames:
            self.mixer.seek(0)
        if self._start_sink():
            self.playing.emit(True)

    @Slot()
    def pause(self):
        if self.sink:
            at = self._audible()
            self._stop_sink()
            self.mixer.seek(at)
            self.position.emit(at / self.mixer.rate)
        self.playing.emit(False)

    @Slot(float)
    def seek(self, seconds: float):
        if not self.mixer:
            return
        running = self.sink is not None
        self._stop_sink()
        self.mixer.seek(int(seconds * self.mixer.rate))
        self.position.emit(self.mixer.pos / self.mixer.rate)
        if running and not self._start_sink():
            self.playing.emit(False)

    @Slot()
    def shutdown(self):
        self._stop_sink()
        if self.mixer:
            self.mixer.close()
            self.mixer = None

    # -- sound card -------------------------------------------------------------------
    def _open_sink(self) -> tuple[QAudioSink, QAudioFormat]:
        device = QMediaDevices.defaultAudioOutput()
        if device.isNull():
            raise RuntimeError(tr("No sound output found. Connect speakers or headphones and try again."))
        fmt = QAudioFormat()
        fmt.setSampleRate(self.mixer.rate)
        fmt.setChannelCount(2)
        fmt.setSampleFormat(QAudioFormat.Float)
        if not device.isFormatSupported(fmt):
            fmt = device.preferredFormat()
        sink = QAudioSink(device, fmt)
        sink.setBufferSize(fmt.bytesForDuration(int(BUFFER_SECONDS * 1e6)))
        self.device_id = device.id()
        return sink, fmt

    def _default_changed(self) -> bool:
        default = QMediaDevices.defaultAudioOutput()
        return not default.isNull() and default.id() != self.device_id

    @Slot()
    def _outputs_changed(self):
        """Headphones plugged in, another output picked, or the one in use gone: carry on from the
        same place on the default output."""
        if self.sink and self._default_changed():
            self._move_to_default()

    def _move_to_default(self):
        at = self._audible()
        self._stop_sink()
        self.mixer.seek(at)
        if not self._start_sink(tr("The sound output stopped. Press play to try again.")):
            self.playing.emit(False)

    def _sink_error(self) -> str:
        # By name: PySide 6.12 has two versions of this enum, which never compare equal.
        name = self.sink.error().name
        return "" if name == "NoError" else name

    def _start_sink(self, failure: str | None = None) -> bool:
        try:
            self.sink, self.fmt = self._open_sink()
            self.out = self.sink.start()
            if self.out is None or self._sink_error():
                raise RuntimeError(tr("The sound output couldn't be opened."))
        except Exception as e:
            self.sink = None
            self.failed.emit(failure or str(e))
            return False
        rate = self.fmt.sampleRate()
        self.resampler = None if rate == self.mixer.rate else soxr.ResampleStream(
            self.mixer.rate, rate, 2, dtype="float32")
        self.pending = b""
        self.sent = 0               # frames handed over, at the sound card's rate
        self.blocks = deque()       # what they were: (first of those frames, frame in the song, levels)
        self.finished = False
        self.silent_at = None       # when the last of the song will have been heard
        if self.timer is None:
            self.timer = QTimer(self)
            self.timer.setTimerType(Qt.PreciseTimer)
            self.timer.timeout.connect(self._tick)
        self.timer.start(20)
        self._tick()
        return True

    def _stop_sink(self):
        if self.timer:
            self.timer.stop()
        if self.sink:
            self.sink.reset()       # drops what is still buffered
            self.sink = None

    def _queued(self) -> float:
        """Seconds of sound handed over but not heard yet."""
        waiting = self.sink.bufferSize() - self.sink.bytesFree() + len(self.pending)
        return max(0, waiting) / (self.fmt.bytesPerFrame() * self.fmt.sampleRate())

    def _audible(self) -> int:
        """The frame of the song that is heard now. Drops the blocks before it."""
        heard = self.sent - self._queued() * self.fmt.sampleRate()
        while len(self.blocks) > 1 and self.blocks[1][0] <= heard:
            self.blocks.popleft()
        if not self.blocks:
            return self.mixer.pos
        first, frame, _ = self.blocks[0]
        return frame + max(0, int((heard - first) * self.mixer.rate / self.fmt.sampleRate()))

    def _tick(self):
        if not self.sink:
            return
        for _ in range(40):
            if not self._feed():
                break
        if self._sink_error() not in ("", "UnderrunError"):
            if self._default_changed():         # the output went away: carry on with the one left
                self._move_to_default()
                return
            at = self._audible()
            self._stop_sink()
            self.mixer.seek(at)
            self.playing.emit(False)
            self.failed.emit(tr("The sound output stopped. Press play to try again."))
            return
        if self.finished and not self.pending and self.silent_at is None:
            self.silent_at = time.monotonic() + self._queued() + 0.05
        if self.silent_at and time.monotonic() >= self.silent_at:
            self._stop_sink()
            self.mixer.seek(0)
            self.position.emit(0.0)
            self.playing.emit(False)
        else:
            self.position.emit(self._audible() / self.mixer.rate)
            if self.blocks:
                self.levels.emit(self.blocks[0][2])

    def _feed(self) -> bool:
        """Hands the sound card what it has room for. False when it is full or the song is over."""
        room = self.sink.bytesFree() // self.fmt.bytesPerFrame()
        if room <= 0:
            return False
        if not self.pending and not self.finished:
            with self.lock:
                gains, master, loop = dict(self.gains), self.master, self.loop
            # Short blocks, so the meters move smoothly.
            n = int(min(room / self.fmt.sampleRate(), 0.025) * self.mixer.rate) or 1
            if loop:
                a, b = (int(t * self.mixer.rate) for t in loop)
                b = min(b, self.mixer.frames)
                if self.mixer.pos == b:
                    self.mixer.seek(a)
                if self.mixer.pos < b:
                    n = min(n, b - self.mixer.pos)
            start = self.mixer.pos
            x, levels = self.mixer.read(n, gains)
            if master != 1.0:
                x *= master
            if len(x):
                peak = np.abs(x).max(axis=0)
                levels[MASTER] = float(peak[0]), float(peak[1])
            self.finished = self.mixer.pos >= self.mixer.frames and not (loop and b >= self.mixer.frames)
            self.blocks.append((self.sent, start, levels))
            if self.resampler:
                x = self.resampler.resample_chunk(x, last=self.finished)
            self.pending = self._encode(x)
            self.sent += len(x)
        if self.pending:
            sent = self.out.write(self.pending)
            if sent <= 0:
                return False
            self.pending = self.pending[sent:]
        return not self.finished

    def _encode(self, x: np.ndarray) -> bytes:
        x = np.clip(x, -1.0, 1.0)
        ch = self.fmt.channelCount()
        if ch == 1:
            x = x.mean(axis=1, keepdims=True)
        elif ch > 2:
            x = np.pad(x, ((0, 0), (0, ch - 2)))
        kind = self.fmt.sampleFormat()
        if kind == QAudioFormat.Int16:
            x = (x * 32767).astype(np.int16)
        elif kind == QAudioFormat.Int32:
            x = (x.astype(np.float64) * 2147483647).astype(np.int32)
        elif kind == QAudioFormat.UInt8:
            x = (x * 127 + 128).astype(np.uint8)
        return x.astype(x.dtype, order="C").tobytes()


class Player(QObject):
    position = Signal(float)        # seconds
    levels = Signal(object)         # stem name (or MASTER) -> peak left, right
    playing = Signal(bool)
    failed = Signal(str)
    _load, _play, _pause, _seek, _shutdown = Signal(object), Signal(), Signal(), Signal(float), Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.is_playing = False
        self._thread = QThread(self)
        self._feeder = f = _Feeder()
        f.moveToThread(self._thread)
        # Loading waits for the audio thread: afterwards the old files are closed, and
        # Windows only lets a new split overwrite files that nobody has open.
        self._load.connect(f.load, Qt.BlockingQueuedConnection)
        self._shutdown.connect(f.shutdown, Qt.BlockingQueuedConnection)
        self._play.connect(f.play)
        self._pause.connect(f.pause)
        self._seek.connect(f.seek)
        f.position.connect(self.position)
        f.levels.connect(self.levels)
        f.failed.connect(self.failed)
        f.playing.connect(self._on_playing)
        self._thread.start(QThread.HighPriority)

    def _on_playing(self, on: bool):
        self.is_playing = on
        self.playing.emit(on)

    def load(self, paths: dict[str, Path]):
        self._load.emit(paths)

    def set_gains(self, gains: dict[str, float], master: float = 1.0):
        with self._feeder.lock:
            self._feeder.gains, self._feeder.master = dict(gains), master

    def set_loop(self, loop: tuple[float, float] | None):
        with self._feeder.lock:
            self._feeder.loop = loop

    def toggle(self):
        (self._pause if self.is_playing else self._play).emit()

    def play(self):
        self._play.emit()

    def seek(self, seconds: float):
        self._seek.emit(seconds)

    def close(self):
        if self._thread.isRunning():
            self._shutdown.emit()
            self._thread.quit()
            self._thread.wait()
