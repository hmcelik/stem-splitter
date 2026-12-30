"""Estimates the tempo of a song from its sound:
how strongly the song repeats itself at the distance of 1, 2, 3 and 4 beats.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from . import engine as eng

RATE = 22050                # plenty for a beat, and quick
SHORTEST = 8                # seconds: in less, chance looks like a beat
LONGEST = 8 * 60            # seconds: of a longer file, the middle

# Tempo
BEAT_HOP = 256
BANDS = 36
SLOWEST, FASTEST = 45, 220
USUAL = 110                 # of two tempos that fit, such as 70 and 140, the one closer to this wins
CLEAR_BEAT = 0.1            # noise and beatless music stay below


@dataclass(frozen=True)
class Music:
    """What was found. None: not clear, for example without a beat."""
    tempo: float | None


def analyze(path: Path) -> Music:
    x = _load(path)
    level = float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0
    if level < 1e-5 or len(x) < SHORTEST * RATE:    # silent, or too short
        return Music(None)
    x = x / level
    return Music(find_tempo(x))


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
