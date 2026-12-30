"""Estimates the tempo and the key of a song from its sound.

Tempo: how strongly the song repeats itself at the distance of 1, 2, 3 and 4 beats.
Key: which of the 24 major and minor keys fits best to how much each of the 12 notes is heard.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from . import engine as eng
from . import i18n
from .i18n import tr

RATE = 22050                # plenty for both, and quick
SHORTEST = 8                # seconds: in less, chance looks like a beat
LONGEST = 8 * 60            # seconds: of a longer file, the middle
NOTES = ("C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B")
MINOR_NOTES = ("C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "G♯", "A", "B♭", "B")

# Tempo
BEAT_HOP = 256
BANDS = 36
SLOWEST, FASTEST = 45, 220
USUAL = 110                 # of two tempos that fit, such as 70 and 140, the one closer to this wins
CLEAR_BEAT = 0.1            # noise and beatless music stay below

# Key
NOTE_SIZE, NOTE_HOP = 16384, 4096
LOWEST_NOTE, HIGHEST_NOTE = 37, 96      # MIDI: bass drums below, mostly overtones above
CLEAR_KEY = 0.65            # below, the answer is wrong more often than right
# How often each note is used in major and minor, counted from the key note.
# From Albrecht and Shanahan, "The Use of Large Corpora to Train a New Type of Key-Finding Algorithm", 2013.
MAJOR = (.238, .006, .111, .006, .137, .094, .016, .214, .009, .080, .008, .081)
MINOR = (.220, .006, .104, .123, .019, .103, .012, .214, .062, .022, .061, .052)
MINOR_BONUS = 0.08          # minor keys use more notes, so they fit a little worse than they should


@dataclass(frozen=True)
class Key:
    note: int       # 0 is C
    minor: bool

    def name(self) -> str:
        """In the window's language, such as "A minor"."""
        note = MINOR_NOTES[self.note] if self.minor else NOTES[self.note]
        if i18n.language in i18n.RIGHT_TO_LEFT:
            note = f"\u2066{note}\u2069"        # or the ♭ ends up in front of its letter
        return tr("{note} minor", note=note) if self.minor else tr("{note} major", note=note)

    def short(self) -> str:
        """As in chord symbols: Am, C."""
        return MINOR_NOTES[self.note] + "m" if self.minor else NOTES[self.note]

    def camelot(self) -> str:
        """The code DJs use to find songs that go together: 8A for A minor, 8B for C major."""
        major = self.note + 3 if self.minor else self.note
        return f"{(major * 7 + 7) % 12 + 1}{'A' if self.minor else 'B'}"


@dataclass(frozen=True)
class Music:
    """What was found. None: not clear, for example without a beat."""
    tempo: float | None
    key: Key | None


def analyze(path: Path) -> Music:
    x = _load(path)
    level = float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0
    if level < 1e-5 or len(x) < SHORTEST * RATE:    # silent, or too short
        return Music(None, None)
    x = x / level
    return Music(find_tempo(x), find_key(x))


def _load(path: Path) -> np.ndarray:
    """Mono at RATE."""
    try:
        with sf.SoundFile(str(path)) as f:
            most = LONGEST * f.samplerate
            if f.frames > most:
                f.seek((f.frames - most) // 2)
            blocks = [b.mean(axis=1) for b in f.blocks(1 << 18, frames=min(f.frames, most), dtype="float32",
                                                       always_2d=True)]
            x, sr = np.concatenate(blocks or [np.zeros(0, np.float32)]), f.samplerate
    except sf.LibsndfileError:
        x, sr = eng.load_audio(path)            # M4A and others that need ffmpeg
        first = max(0, (x.shape[1] - LONGEST * sr) // 2)
        x = x[:, first:first + LONGEST * sr].mean(axis=0)
    return np.nan_to_num(eng.resample(x[None], sr, RATE)[0])


def _spectra(x: np.ndarray, size: int, hop: int):
    """Magnitude spectra, some hundred at a time to save memory."""
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::hop]
    window = np.hanning(size).astype(np.float32)
    for i in range(0, len(frames), 256):
        yield np.abs(np.fft.rfft(frames[i:i + 256] * window, axis=1)).astype(np.float32)


# --------------------------------------------------------------------------------------
# Tempo
# --------------------------------------------------------------------------------------

def _hits(x: np.ndarray) -> np.ndarray:
    """How much louder the sound gets at every moment, over all frequencies: notes and drum hits."""
    size = 4 * BEAT_HOP
    edges = np.unique(np.searchsorted(np.fft.rfftfreq(size, 1 / RATE), np.geomspace(30, 10500, BANDS + 1)))
    bands = np.concatenate([np.add.reduceat(m, edges[:-1], axis=1) / np.diff(edges)
                            for m in _spectra(x, size, BEAT_HOP)])
    rise = np.maximum(0, np.diff(np.log1p(10 * bands), axis=0)).mean(axis=1)
    n = int(0.5 * RATE / BEAT_HOP) | 1
    around = np.convolve(np.pad(rise, n // 2, mode="edge"), np.ones(n) / n, "valid")
    return np.maximum(0, rise - around)


def _repetition(hits: np.ndarray) -> np.ndarray:
    """How alike the hits are to themselves some frames later, -1 to 1. Measured in windows of
    8 seconds, so a band that speeds up a little is no problem."""
    n = min(int(8 * RATE / BEAT_HOP), len(hits))
    total = np.zeros(n)
    for i in range(0, len(hits) - n + 1, max(1, n // 2)):
        part = hits[i:i + n] - hits[i:i + n].mean()
        alike = np.fft.irfft(np.abs(np.fft.rfft(part, 2 * n)) ** 2)[:n] / (n - np.arange(n))
        if alike[0] > 0:
            total += alike / alike[0]
    return total / total[0] if total[0] > 0 else total


def find_tempo(x: np.ndarray) -> float | None:
    """Beats per minute, or None without a clear beat."""
    alike = _repetition(_hits(x))

    def fit(tempos, beats):
        lag = 60 * RATE / BEAT_HOP / tempos
        return np.mean([np.interp(k * lag, np.arange(len(alike)), alike, right=0) for k in beats], axis=0)

    tempos = np.geomspace(SLOWEST, FASTEST, 400)
    fits = fit(tempos, (1, 2, 3, 4))
    if fits.max() < CLEAR_BEAT:
        return None
    tempo = tempos[np.argmax(np.maximum(fits, 0) * np.exp(-0.5 * np.log2(tempos / USUAL) ** 2))]
    close = np.linspace(0.98, 1.02, 401) * tempo        # more beats in a row tell it more exactly
    return float(close[np.argmax(fit(close, range(1, 9)))])


# --------------------------------------------------------------------------------------
# Key
# --------------------------------------------------------------------------------------

def _notes(x: np.ndarray) -> np.ndarray:
    """How much of each of the 12 notes is heard, from C, whatever pitch the song is tuned to."""
    if len(x) < NOTE_SIZE:
        x = np.pad(x, (0, NOTE_SIZE - len(x)))
    lo, hi = (int(440 * 2 ** ((n - 69) / 12) * NOTE_SIZE / RATE) for n in (LOWEST_NOTE - 1, HIGHEST_NOTE + 1))
    pitches, weights = [], []
    for m in _spectra(x, NOTE_SIZE, NOTE_HOP):
        a, b, c = m[:, lo - 1:hi - 1], m[:, lo:hi], m[:, lo + 1:hi + 1]
        t, k = np.nonzero((b > a) & (b >= c) & (b > 1e-3 * m.max(axis=1, keepdims=True)))
        if not len(t):
            continue
        # The true top of a peak lies between the measured frequencies.
        la, lb, lc = (np.log(v[t, k] + 1e-9) for v in (a, b, c))
        top = k + lo + np.clip(0.5 * (la - lc) / (la - 2 * lb + lc - 1e-9), -0.5, 0.5)
        pitches.append(69 + 12 * np.log2(top * RATE / NOTE_SIZE / 440))
        sums = np.bincount(t, b[t, k], len(m))
        weights.append(b[t, k] / sums[t])       # quiet parts count as much as loud ones
    if not pitches:
        return np.zeros(12)
    pitch, weight = np.concatenate(pitches), np.concatenate(weights)
    pitch -= np.angle(np.sum(weight * np.exp(2j * np.pi * pitch))) / (2 * np.pi)
    use = (pitch > LOWEST_NOTE) & (pitch < HIGHEST_NOTE)
    return np.bincount(np.round(pitch[use]).astype(int) % 12, weight[use], 12)


def find_key(x: np.ndarray) -> Key | None:
    """The key, or None when no key fits well."""
    heard = _notes(x)
    if heard.std() < 1e-9:
        return None
    fits = [(np.corrcoef(heard, np.roll(profile, note))[0, 1] + (MINOR_BONUS if minor else 0), Key(note, minor))
            for minor, profile in ((False, MAJOR), (True, MINOR)) for note in range(12)]
    fit, key = max(fits, key=lambda f: f[0])
    return key if fit >= CLEAR_KEY else None
