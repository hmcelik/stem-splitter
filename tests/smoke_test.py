"""End-to-end smoke test: separates a short synthetic clip and checks that the stems
plus the residual null against the input. Downloads the model on first run.

    python tests/smoke_test.py [preset]        (default preset: demucs4 - fastest on CPU)
    python tests/smoke_test.py demucs4 --app "dist/Stem Splitter.app/Contents/MacOS/Stem Splitter"

With --app, the packaged app does the separation instead of the source code.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stemsplitter import engine as eng  # noqa: E402


def make_clip(path: Path, sr: int = 48000, seconds: float = 8.0):
    t = np.arange(int(sr * seconds)) / sr
    rng = np.random.default_rng(0)
    bass = 0.3 * np.sin(2 * np.pi * 55 * t)
    hats = 0.1 * rng.standard_normal(t.size) * (np.sin(2 * np.pi * 4 * t) > 0.9)
    f0 = 220 * (1 + 0.02 * np.sin(2 * np.pi * 5 * t))
    phase = np.cumsum(2 * np.pi * f0 / sr)
    voice = 0.15 * sum(np.sin(k * phase) / k for k in range(1, 12))
    mix = np.stack([bass + hats + voice, bass + 0.7 * hats + voice], axis=1)
    sf.write(str(path), mix.astype(np.float32), sr, subtype="FLOAT")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preset", nargs="?", default="demucs4")
    ap.add_argument("--app")
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()
    preset = args.preset
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        src = td / "clip v1.2 (test).wav"          # dots in the name on purpose
        make_clip(src)
        expected = set(eng.PRESETS[preset].stems) | {"residual"}
        if args.app:
            subprocess.run([args.app, "--cli", str(src), "-p", preset, "-q", "Standard",
                            "--residual", "file", "-o", str(td / "out")]
                           + ["--fp16" if args.fp16 else "--fp32"], check=True)
            folder = td / "out" / src.stem
            stems = {p.stem.rsplit(" - ", 1)[1]: p for p in folder.iterdir()}
        else:
            job = eng.Job(src, td / "out", preset=preset, quality="Standard", residual="file",
                          precision="fp16" if args.fp16 else "fp32")
            stems = eng.Engine().run(job, lambda f, m: print(f"[{f * 100:5.1f}%] {m}", flush=True)).stems

        x, sr = sf.read(str(src), dtype="float32")
        assert set(stems) == expected, f"stems {set(stems)} != {expected}"
        total = 0
        for name, p in stems.items():
            assert p.exists() and p.name.endswith(f" - {name}.wav"), p
            y, ysr = sf.read(str(p), dtype="float32")
            assert ysr == sr and y.shape == x.shape, (name, ysr, y.shape)
            total = total + y
        err = float(np.max(np.abs(x - total)))
        left = sf.read(str(stems["residual"]), dtype="float32")[0]
        left_db = eng.db(float(np.sqrt(np.mean(left**2)))) - eng.db(float(np.sqrt(np.mean(x**2))))
        print(f"null test: max error {err:.2e}, residual {left_db:.1f} dB")
        assert err < 1e-4, "stems + residual do not sum to the input"
        assert left_db < -10, "the model left most of the song unassigned"
        print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
