"""Fast checks that need no model downloads:  python -m pytest tests/test_app.py"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stemsplitter import engine as eng  # noqa: E402

SECONDS = 2


class FakeSeparator:
    """Stands in for audio-separator: five chunks per run, every stem gets an equal share."""
    stems = ("vocals", "drums", "bass", "guitar", "piano", "other")

    def __init__(self, started=None):
        self.started = started
        self.chunks = 0

    def load_model(self, model_filename):
        self.model = model_filename

    def separate(self, path):
        for _ in eng._tracked(range(5)):
            self.chunks += 1
            if self.started:
                self.started()
        x, _ = sf.read(path, dtype="float32", always_2d=True)
        names = self.stems if self.model == eng.SW_6STEM else ("vocals", "instrumental")
        for name in names:
            eng._capture[name] = x / len(names)


@pytest.fixture
def song(tmp_path):
    p = tmp_path / "in" / "song.wav"
    p.parent.mkdir()
    x = np.random.default_rng(0).uniform(-0.5, 0.5, (48000 * SECONDS, 2))
    sf.write(str(p), x.astype(np.float32), 48000, subtype="FLOAT")
    return p


def make_engine(monkeypatch, fake):
    e = eng.Engine()
    monkeypatch.setattr(e, "_get_separator", lambda *a: fake)
    return e


def test_progress_moves_within_a_pass_and_never_goes_back(monkeypatch, song, tmp_path):
    e = make_engine(monkeypatch, FakeSeparator())
    seen = []
    res = e.run(eng.Job(song, tmp_path / "out", residual="file"), lambda f, m: seen.append(f))
    assert seen == sorted(seen) and seen[-1] == 1.0
    assert len(seen) >= 2 * 5                # two passes of five chunks
    x, _ = sf.read(str(song), dtype="float32")
    total = sum(sf.read(str(p), dtype="float32")[0] for p in res.stems.values())
    assert np.max(np.abs(x - total)) < 1e-5


def test_cancel_stops_in_the_middle_of_a_model(monkeypatch, song, tmp_path):
    fake = FakeSeparator()
    e = make_engine(monkeypatch, fake)
    fake.started = e.cancel
    with pytest.raises(eng.Cancelled):
        e.run(eng.Job(song, tmp_path / "out"))
    assert fake.chunks == 1
    assert eng._on_chunk is None
    fake.started = None                      # the engine is usable again afterwards
    assert e.run(eng.Job(song, tmp_path / "out")).stems


def test_command_line_continues_after_a_song_fails(monkeypatch, song, tmp_path, capsys):
    monkeypatch.setattr(eng.Engine, "_get_separator", lambda *a: FakeSeparator())
    bad = tmp_path / "in" / "bad.wav"
    bad.write_text("not audio")
    out = tmp_path / "out"
    assert eng.main([str(bad), str(song), "-o", str(out)]) == 1
    assert (out / "song" / "song - vocals.wav").exists()
    err = capsys.readouterr().err
    assert "1 of 2 songs failed" in err and "bad.wav" in err
    assert eng.main([str(song), "-o", str(out)]) == 0


@pytest.mark.parametrize("kind,gb,model,expected", [
    ("cuda", 8, eng.SW_6STEM, (True, False)),
    ("cuda", 8, eng.DEMUCS_FT, (False, True)),
    ("mps", 16, eng.SW_6STEM, (True, False)),
    ("mps", 16, eng.DEMUCS_FT, (False, False)),
    ("", 0, eng.SW_6STEM, (False, False)),
])
def test_fp16_per_device(monkeypatch, kind, gb, model, expected):
    monkeypatch.setattr(eng.Engine, "gpu", staticmethod(lambda: (kind, gb)))
    job = eng.Job(Path("a.wav"), Path("out"), precision="fp16")
    assert eng.Engine._precision_flags(job, model) == expected
    assert eng.Engine.default_precision() == ("fp16" if kind else "fp32")


def test_gpu_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("STEMSPLITTER_DEVICE", "cpu")
    assert eng.Engine.gpu() == ("", 0.0)


@pytest.fixture
def window(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("StemSplitterTest")
    app.setApplicationName("StemSplitterTest")
    from stemsplitter import gui
    w = gui.MainWindow()
    yield w
    w.close()


def test_removing_a_song_during_a_run_keeps_the_right_one_active(window):
    window.add_files([Path("a.wav"), Path("b.wav"), Path("c.wav")])
    window.running_indices = [1, 2]
    window.queue.setCurrentRow(1)
    window.remove_selected()                 # b is running: refused
    assert len(window.songs) == 3
    window.queue.setCurrentRow(0)
    window.remove_selected()
    assert [s.path.name for s in window.songs] == ["b.wav", "c.wav"]
    assert window.running_indices == [0, 1]
    window._on_failed(0, "boom")
    assert window.songs[0].status == "✗ boom"
    assert "b.wav" in window.song_title.text()


def test_songs_with_the_same_name_get_their_own_folder(window):
    window.add_files([Path("x/Song.wav"), Path("y/song.mp3"), Path("z/other.wav")])
    for _ in range(2):                       # a second run reuses the folder
        for s in window.songs:
            window._assign_folder(s)
    assert [s.out_name for s in window.songs] == ["Song", "song (2)", "other"]


def test_app_data_dir_on_a_mac(monkeypatch, tmp_path):
    monkeypatch.setattr(eng, "IS_MAC", True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert eng.app_data_dir() == tmp_path / "Library" / "Application Support" / "StemSplitter"
