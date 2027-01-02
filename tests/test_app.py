"""Fast checks that need no model downloads:  python -m pytest tests/test_app.py"""
import json
import os
import shutil
import subprocess
import sys
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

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


# Equal-power contribution to stereo, i.e. -3 dB.
HALF_POWER = np.sqrt(0.5)


@pytest.mark.parametrize("weights", [
    [[1]],                                                   # mono
    [[1, 0], [0, 1]],                                        # stereo
    [[0.5, 0], [0, 1], [0.5, 0]],                            # unknown 3-channel layout
    [[1, 0], [0, 1], [HALF_POWER, 0], [0, HALF_POWER]],       # quad
    [[1, 0], [0, 1], [HALF_POWER, HALF_POWER], [0, 0],
     [HALF_POWER, 0], [0, HALF_POWER]],                       # 5.1
    [[1, 0], [0, 1], [HALF_POWER, HALF_POWER], [0, 0],
     [HALF_POWER, 0], [0, HALF_POWER], [HALF_POWER, 0], [0, HALF_POWER]],  # 7.1
], ids=["mono", "stereo", "unknown", "quad", "5.1", "7.1"])
def test_downmix_keeps_channel_levels_and_residual(monkeypatch, tmp_path, weights):
    channels = len(weights)
    # Isolated channel blocks, then all channels together. Float levels may exceed 1.
    x = np.vstack([np.eye(channels), np.ones((1, channels))]).astype(np.float32)
    x = np.repeat(x, 1024, axis=0) * np.float32(1.25)
    expected = x @ np.asarray(weights, dtype=np.float32)
    song = tmp_path / "surround.wav"
    sf.write(str(song), x, 48000, subtype="FLOAT")
    job = eng.Job(song, tmp_path / "out", preset="sw6", residual="file")

    res = make_engine(monkeypatch, FakeSeparator()).run(job)
    assert res.sample_rate == 48000 and "residual" in res.stems
    stems = {}
    for name, path in res.stems.items():
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        assert sr == 48000 and sf.info(str(path)).subtype == "FLOAT"
        assert data.dtype == np.float32 and data.shape == expected.shape
        stems[name] = data

    # The fake model shares the mix between stems. Compare the steady part of each block,
    # away from the resampler's transitions, to check what the model actually received.
    leaves = sum(s for n, s in stems.items() if n != "residual")
    np.testing.assert_allclose(leaves[512::1024], expected[512::1024], atol=1e-5)
    np.testing.assert_allclose(sum(stems.values()), expected, atol=1e-5)


def test_vocal_model_help_and_custom_filename(monkeypatch, capsys, tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        eng.main(["--help"])
    assert exit_info.value.code == 0
    help_text = "".join(capsys.readouterr().out.split())
    assert f"default:{eng.DEFAULT_VOCAL_MODEL}" in help_text
    for filename, description in eng.VOCAL_MODELS.items():
        assert filename in help_text
        assert "".join(description.split()) in help_text

    from types import SimpleNamespace

    def check_model(self, job, progress):
        assert job.vocal_model == "custom.ckpt"
        return SimpleNamespace(residual_db=0, stems={}, clipped=[])

    monkeypatch.setattr(eng.Engine, "run", check_model)
    assert eng.main([str(tmp_path / "song.wav"), "--vocal-model", "custom.ckpt"]) == 0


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


class DownloadingSeparator(FakeSeparator):
    """Downloads every model in ten blocks first, the way audio-separator does it."""
    def __init__(self, total=640_000_000, on_block=None):
        super().__init__()
        self.total, self.on_block, self.blocks = total, on_block, 0

    def load_model(self, model_filename):
        bar = eng._DownloadBar(total=self.total, unit="iB", unit_scale=True)
        for _ in range(10):
            if self.on_block:
                self.on_block()
            self.blocks += 1
            bar.update(64_000_000)
        bar.close()
        super().load_model(model_filename)


@pytest.mark.parametrize("total, expected", [
    (640_000_000, "downloading 318 of 640 MB"),
    (0, "downloading 320 MB"),                  # the server didn't say how large it is
])
def test_model_download_is_reported(monkeypatch, song, tmp_path, total, expected):
    e = make_engine(monkeypatch, DownloadingSeparator(total))
    seen = []
    e.run(eng.Job(song, tmp_path / "out", preset="sw6"), lambda f, m: seen.append((f, m)))
    assert any(m.endswith(f" - {expected}") for _, m in seen)
    assert [f for f, _ in seen] == sorted(f for f, _ in seen)
    assert eng._on_download is None


def test_cancel_stops_a_model_download(monkeypatch, song, tmp_path):
    fake = DownloadingSeparator()
    e = make_engine(monkeypatch, fake)
    fake.on_block = lambda: e.cancel() if fake.blocks == 3 else None
    with pytest.raises(eng.Cancelled):
        e.run(eng.Job(song, tmp_path / "out"))
    assert fake.blocks == 4 and fake.chunks == 0
    assert eng._on_download is None
    fake.on_block = None                     # the next split downloads it again
    assert e.run(eng.Job(song, tmp_path / "out")).stems


def test_a_cancelled_download_leaves_no_file(monkeypatch, tmp_path):
    """The same with the real library, where it is installed (not in requirements-dev.txt)."""
    pytest.importorskip("audio_separator")
    from types import SimpleNamespace
    from audio_separator.separator import separator
    eng._patch_audio_separator()
    response = SimpleNamespace(status_code=200, headers={"content-length": "80000000"},
                               iter_content=lambda chunk_size: (bytes(chunk_size) for _ in range(10)))
    monkeypatch.setattr(separator.requests, "get", lambda *a, **k: response)
    e = eng.Engine()
    e.cancel()
    monkeypatch.setattr(eng, "_on_download", e._follow_download())
    sep = separator.Separator(info_only=True)
    with pytest.raises(eng.Cancelled):
        sep.download_file_if_not_exists("https://example.com/model.ckpt", str(tmp_path / "model.ckpt"))
    assert list(tmp_path.iterdir()) == []


def test_window_shows_the_model_download(window, song):
    window.add_files([song])
    window.running_indices = [0]
    window._on_progress(0, 0.05, "Pass 1/2 - vocals")
    window._on_log("Loading model x.ckpt (downloads on first use)...")
    assert "Loading the model" in window.status.text()
    window._on_progress(0, 0.05, "Pass 1/2 - vocals - downloading 312 of 640 MB")
    assert window.status.text().startswith("Pass 1 of 2: vocals\n")
    assert "312 of 640 MB" in window.status.text()
    window._on_progress(0, 0.05, "Pass 1/2 - vocals")
    assert "Loading the model" in window.status.text()
    window._on_progress(0, 0.10, "Pass 1/2 - vocals - 12%")
    assert window.status.text().endswith("elapsed")


def test_window_shows_the_time_left(monkeypatch, window, song):
    from stemsplitter import gui
    now = 1000.0
    monkeypatch.setattr(gui.time, "monotonic", lambda: now)
    window.add_files([song])
    window.running_indices = [0]
    window._on_progress(0, 0.05, "Pass 1/1 - vocals")
    for percent in range(0, 21, 5):
        window._on_progress(0, 0.05, f"Pass 1/1 - vocals - {percent}%")
        now += 30
    assert window.status.text().endswith("2:00 elapsed, about 8 min left")
    window._on_progress(0, 0.92, "Writing stems")
    assert window.status.text().endswith("elapsed")


def split_times(passes, load=10.0, download=0.0):
    """Progress reports (time, pass, count, done) of a split whose passes take that many seconds."""
    now = 1000.0
    for i, seconds in enumerate(passes, 1):
        yield now, i, len(passes), None
        for _ in range(10 if download else 0):
            now += download / 10
            yield now, i, len(passes), None
        now += load
        for percent in range(101):
            yield now + seconds * percent / 100, i, len(passes), percent / 100
        now += seconds


@pytest.mark.parametrize("passes, off", [
    ([600], 1), ([300, 300], 1), ([240, 480], 5), ([400, 200, 200], 8),
])
def test_time_left_is_steady_and_ends_right(passes, off):
    from stemsplitter.timeleft import TimeLeft
    left = TimeLeft()
    steps = list(split_times(passes))
    end = steps[-1][0]
    assert left.text(1000.0) == ""
    minutes = []
    for now, *report in steps:
        left.update(now, *report)
        text = left.text(now)
        if text:
            minutes.append(1 if "less" in text else int(text.split()[1]))
            assert abs(minutes[-1] - (end - now) / 60) <= off
    assert len(minutes) > 0.9 * len(steps)
    assert max(abs(a - b) for a, b in zip(minutes, minutes[1:])) <= 2
    assert text == "less than a minute left"


def test_time_left_waits_for_a_download():
    from stemsplitter.timeleft import TimeLeft
    left = TimeLeft()
    for now, number, count, done in split_times([300, 300], download=600):
        left.update(now, number, count, done)
        if number == 2 and done is None:
            assert left.text(now) in ("about 6 min left", "about 5 min left")
    assert left.text(now) == "less than a minute left"


def test_time_left_text():
    from stemsplitter.timeleft import TimeLeft
    left = TimeLeft()
    for seconds, text in [(4000, "about 1 h 5 min left"), (3590, "about 1 h left"), (3500, "about 59 min left"),
                          (61, "about 2 min left"), (59, "less than a minute left"), (-5, "less than a minute left"),
                          (70, "less than a minute left"), (130, "about 3 min left")]:
        left._finish = seconds
        assert left.text(0) == text


def test_cli_version_without_inputs(capsys):
    from stemsplitter import __version__

    with pytest.raises(SystemExit) as exit_info:
        eng.main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == __version__


def test_command_line_stops_cleanly_on_ctrl_c(monkeypatch, capsys, tmp_path):
    from types import SimpleNamespace

    calls = 0

    def run_then_interrupt(self, job, progress):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return SimpleNamespace(residual_db=0.0, stems={}, clipped=[])

    monkeypatch.setattr(eng.Engine, "run", run_then_interrupt)
    code = eng.main([str(tmp_path / "one.wav"), str(tmp_path / "two.wav"), str(tmp_path / "three.wav")])
    assert code == 130
    err = capsys.readouterr().err
    assert "Stopped after 1 of 3 songs." in err


def test_empty_file_says_it_contains_no_audio(tmp_path):
    empty = tmp_path / "song.wav"
    sf.write(str(empty), np.zeros((0, 2), np.float32), 48000, subtype="FLOAT")
    with pytest.raises(RuntimeError, match="song.wav contains no audio"):
        eng.Engine().run(eng.Job(empty, tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def test_missing_song_gets_a_short_message(tmp_path):
    with pytest.raises(RuntimeError) as err:
        eng.load_audio(tmp_path / "gone.wav")
    assert str(err.value) == "gone.wav can't be found. Was it moved or renamed?"


def test_unreadable_song_gets_a_short_message_and_the_log_has_the_details(tmp_path, caplog):
    (tmp_path / "bad.mp3").write_text("not audio")
    with pytest.raises(RuntimeError) as err:
        eng.load_audio(tmp_path / "bad.mp3")
    assert str(err.value) == "bad.mp3 can't be read. It may be damaged or not an audio file."
    assert "ffmpeg could not decode bad.mp3: " in caplog.text


def test_unreadable_song_with_letters_outside_the_windows_code_page(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(subprocess, "_text_encoding", lambda: "cp1252", raising=False)     # as on Windows
    song = tmp_path / "\u00c1vila \u00cd.mp3"
    song.write_bytes(b"not a song")
    with pytest.raises(RuntimeError, match="can't be read"):
        eng.load_audio(song)
    assert "ffmpeg could not decode" in caplog.text


def test_damaged_samples_become_silence(monkeypatch, song, tmp_path, caplog):
    x, sr = sf.read(str(song), dtype="float32")
    damaged = [(1000, 0), (1000, 1), (5000, 0), (70000, 1)]
    for at, value in zip(damaged, (np.nan, np.inf, -np.inf, np.nan)):
        x[at] = value
    sf.write(str(song), x, sr, subtype="FLOAT")
    for at in damaged:
        x[at] = 0

    res = make_engine(monkeypatch, FakeSeparator()).run(eng.Job(song, tmp_path / "out", residual="file"))

    stems = {name: sf.read(str(p), dtype="float32")[0] for name, p in res.stems.items()}
    assert all(np.isfinite(s).all() for s in stems.values())
    np.testing.assert_allclose(sum(stems.values()), x, atol=1e-5)
    assert "song.wav: 4 damaged samples" in caplog.text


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


@pytest.mark.parametrize("bundled", [False, True])     # pythonw on Windows, the packaged Mac app
def test_the_previous_log_is_kept(monkeypatch, tmp_path, bundled):
    import io
    from stemsplitter import gui
    monkeypatch.setattr(eng, "app_data_dir", lambda: tmp_path)
    monkeypatch.setattr(sys, "frozen", bundled, raising=False)

    def open_app(text):
        with monkeypatch.context() as m:
            for name in ("stdout", "stderr"):
                m.setattr(sys, name, io.StringIO() if bundled else None)
            gui._ensure_std_streams()
            log = sys.stdout
            print(text)
        log.close()

    def logs():
        return {p.name: p.read_text(encoding="utf-8").strip() for p in tmp_path.iterdir()}

    open_app("first")
    assert logs() == {"app.log": "first"}
    open_app("second")
    assert logs() == {"app.log": "second", "app.previous.log": "first"}
    open_app("third")
    assert logs() == {"app.log": "third", "app.previous.log": "second"}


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


def test_close_during_split_can_be_declined(window, monkeypatch):
    from unittest.mock import Mock
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QMessageBox

    worker = Mock()
    window.worker = worker
    window.running_indices = [0, 1]
    answer = QMessageBox.No
    monkeypatch.setattr(QMessageBox, "question", lambda *args: answer)
    try:
        event = QCloseEvent()
        window.closeEvent(event)
        assert not event.isAccepted()
        assert not window._cancelled and window.running_indices == [0, 1]
        worker.stop.assert_not_called()
        answer = QMessageBox.Yes
        window.closeEvent(event)
        assert event.isAccepted()
        worker.stop.assert_called_once()
    finally:
        window.worker = None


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
    assert (window.songs[0].state, window.songs[0].status) == ("failed", "boom")
    assert window.song_title.text() == "b"


@pytest.mark.parametrize("in_front, cancelled, alerts", [(False, False, 1), (True, False, 0), (False, True, 0)],
                         ids=["in another program", "window in front", "cancelled"])
def test_alert_once_when_the_batch_is_finished(monkeypatch, window, song, tmp_path, in_front, cancelled, alerts):
    from stemsplitter.gui import QApplication
    second = song.with_name("b.wav")
    second.write_bytes(song.read_bytes())
    seen = []
    monkeypatch.setattr(QApplication, "activeWindow", lambda: window if in_front else None)
    monkeypatch.setattr(QApplication, "alert", lambda w, *a: seen.append((w, [s.state for s in window.songs])))
    monkeypatch.setattr(window.engine, "_get_separator", lambda *a: FakeSeparator())
    window._set_out_dir(tmp_path / "stems")
    window.add_files([song, second])
    window.start()
    if cancelled:
        window.cancel()
    wait_for(lambda: window.worker is None)
    assert seen == [(window, ["done", "done"])] * alerts


def test_remove_finished_songs_during_a_batch(monkeypatch, window, song, tmp_path):
    import threading
    songs = [song, *(song.with_name(n) for n in ("b.wav", "c.wav", "d.wav"))]
    for p in songs[1:]:
        p.write_bytes(song.read_bytes())
    reached, go_on = threading.Event(), threading.Event()
    fake = FakeSeparator()
    monkeypatch.setattr(window.engine, "_get_separator", lambda *a: fake)
    window._set_out_dir(tmp_path / "stems")
    window.preset_cb.setCurrentIndex(window.preset_cb.findData("sw6"))
    window.add_files(songs)

    def wait_in_third_song():
        if fake.chunks == 11:
            reached.set()
            go_on.wait(20)
    fake.started = wait_in_third_song
    window.start()
    try:
        wait_for(lambda: reached.is_set() and [s.state for s in window.songs] == ["done", "done", "running", "waiting"])
        stems = [p for s in window.songs[:2] for p in s.result.stems.values()]
        window.remove_finished()
        assert [s.path.name for s in window.songs] == ["c.wav", "d.wav"]
        assert window.queue.count() == 2 and window.shown is window.songs[window.queue.currentRow()]
    finally:
        go_on.set()
    wait_for(lambda: window.worker is None)
    assert [(s.path.name, s.state) for s in window.songs] == [("c.wav", "done"), ("d.wav", "done")]
    assert [s.result.stems["vocals"].name for s in window.songs] == ["c - vocals.wav", "d - vocals.wav"]
    window.remove_finished()
    assert not window.songs and window.queue.count() == 0 and window.shown is None
    assert all(p.exists() for p in [*songs, *stems])


def test_remove_a_waiting_song_during_a_batch(monkeypatch, window, song, tmp_path):
    import threading
    songs = [song, *(song.with_name(n) for n in ("b.wav", "c.wav", "d.wav"))]
    for p in songs[1:]:
        p.write_bytes(song.read_bytes())
    reached, go_on = threading.Event(), threading.Event()
    fake = FakeSeparator()
    monkeypatch.setattr(window.engine, "_get_separator", lambda *a: fake)
    out = tmp_path / "stems"
    window._set_out_dir(out)
    window.preset_cb.setCurrentIndex(window.preset_cb.findData("sw6"))
    window.add_files(songs)

    def wait_in_first_song():
        if fake.chunks == 1:
            reached.set()
            go_on.wait(20)
    fake.started = wait_in_first_song
    window.start()
    try:
        wait_for(lambda: reached.is_set() and window.songs[0].state == "running")
        assert not window.remove_btn.isEnabled()
        window.remove_selected()            # the song that is being split stays
        assert len(window.songs) == 4
        window.queue.setCurrentRow(1)
        assert window.remove_btn.isEnabled()
        window.remove_selected()
        assert [s.path.name for s in window.songs] == ["song.wav", "c.wav", "d.wav"]
        assert window.queue.count() == 3 and window.shown is window.songs[window.queue.currentRow()]
        assert window.cancel_btn.text() == "Cancel all 3"
    finally:
        go_on.set()
        wait_for(lambda: window.worker is None)
    assert [(s.path.name, s.state) for s in window.songs] == [(n, "done") for n in ("song.wav", "c.wav", "d.wav")]
    assert [s.result.stems["vocals"].name for s in window.songs] == [f"{n} - vocals.wav" for n in ("song", "c", "d")]
    assert fake.chunks == 15 and not (out / "b").exists() and songs[1].exists()


def test_a_song_whose_turn_has_come_is_not_removed(window):
    from stemsplitter.gui import Worker
    window.add_files([Path("a.wav"), Path("b.wav")])
    window.running_indices = [0, 1]
    for s in window.songs:
        s.job = window._make_job(s.path, Path("out"))
        s.set("waiting", "Waiting")
    worker = Worker(window.engine, [s.job for s in window.songs])
    window.worker = worker
    seen = []

    def run(job, progress):
        window.remove_selected()        # a has begun, but the window hasn't heard of it yet
        seen.append((job.input_path.name, [s.path.name for s in window.songs]))
        window.queue.setCurrentRow(1)
        window.remove_selected()
    window.engine.run = run
    try:
        worker.run()
    finally:
        window.worker = None
    assert seen == [("a.wav", ["a.wav", "b.wav"])]
    assert [s.path.name for s in window.songs] == ["a.wav"]


def test_remove_finished_keeps_the_other_songs_and_the_selection(window):
    window.add_files([Path(f"{n}.wav") for n in "abcde"])
    window.queue.setCurrentRow(3)
    for i, state in enumerate(["done", "failed", "done", "new", "cancelled"]):
        window.songs[i].state = state
    shown = window.shown
    window.remove_finished()
    assert [s.path.stem for s in window.songs] == ["b", "d", "e"]
    assert window.shown is shown and window.queue.currentRow() == 1


def names(window):
    return [s.path.stem for s in window.songs]


def move_song(window, row: int, before: int):
    from PySide6.QtCore import QModelIndex
    assert window.queue.model().moveRow(QModelIndex(), row, QModelIndex(), before)


def test_moving_songs_keeps_the_list_and_the_selection_together(window):
    window.add_files([Path(f"{n}.wav") for n in "abcd"])
    window.queue.setCurrentRow(1)
    shown = window.shown
    for row, before, order in ((3, 0, "dabc"), (0, 3, "abdc"), (1, 4, "adcb"), (2, 1, "acdb")):
        move_song(window, row, before)
        assert "".join(names(window)) == order
        assert [window.queue.item(i).toolTip() for i in range(4)] == [f"{n}.wav" for n in order]
        assert window.shown is shown is window.songs[window.queue.currentRow()]


def test_alt_and_arrow_keys_move_a_song(window):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    window.add_files([Path(f"{n}.wav") for n in "abc"])
    for key, order in ((Qt.Key_Up, "abc"), (Qt.Key_Down, "bac"), (Qt.Key_Down, "bca"), (Qt.Key_Down, "bca"),
                       (Qt.Key_Up, "bac")):
        QTest.keyClick(window.queue, key, Qt.AltModifier)
        assert "".join(names(window)) == order and window.shown.path.stem == "a"
    QTest.keyClick(window.queue, Qt.Key_Down)       # without Alt it still selects
    assert "".join(names(window)) == "bac" and window.shown.path.stem == "c"


def test_waiting_songs_are_split_in_their_new_order(monkeypatch, window, song, tmp_path):
    import threading
    songs = [song.with_name(f"{n}.wav") for n in "abcdef"]
    for p in songs:
        p.write_bytes(song.read_bytes())
    reached, go_on = threading.Event(), threading.Event()
    fake = FakeSeparator()
    monkeypatch.setattr(window.engine, "_get_separator", lambda *a: fake)
    window._set_out_dir(tmp_path / "stems")
    window.preset_cb.setCurrentIndex(window.preset_cb.findData("sw6"))
    window.add_files(songs[:5])
    split = []
    run = window.engine.run
    monkeypatch.setattr(window.engine, "run", lambda job, p: (split.append(job.input_path.stem), run(job, p))[1])

    def wait_in_second_song():
        if fake.chunks == 6:
            reached.set()
            go_on.wait(20)
    fake.started = wait_in_second_song
    window.start()
    try:
        wait_for(lambda: reached.is_set() and [s.state for s in window.songs[:2]] == ["done", "running"])
        move_song(window, 4, 0)             # e to the top, before the finished one
        move_song(window, 2, 5)             # b, which is being split, to the end
        assert names(window) == ["e", "a", "c", "d", "b"]
        window.queue.setCurrentRow(2)
        window.remove_selected()            # c
        window.add_files(songs[5:])
        move_song(window, 4, 0)             # f, which isn't in the queue yet
        window.queue.setCurrentRow(0)
        window.start()
        assert names(window) == ["f", "e", "a", "d", "b"]
        assert window.cancel_btn.text() == "Cancel all 5"
    finally:
        go_on.set()
        wait_for(lambda: window.worker is None)
    assert split == ["a", "b", "f", "e", "d"]
    assert [s.state for s in window.songs] == ["done"] * 5
    assert [s.result.stems["vocals"].name for s in window.songs] == [f"{n} - vocals.wav" for n in names(window)]


def test_a_song_whose_turn_has_come_keeps_it_when_moved(window):
    from stemsplitter.gui import Worker
    window.add_files([Path(f"{n}.wav") for n in "abc"])
    window.running_indices = [0, 1, 2]
    for s in window.songs:
        s.job = window._make_job(s.path, Path("out"))
        s.set("waiting", "Waiting")
    worker = window.worker = Worker(window.engine, [s.job for s in window.songs])
    seen = []

    def run(job, progress):
        if not seen:
            move_song(window, 0, 3)     # a has begun, but the window hasn't heard of it yet
            move_song(window, 1, 0)
        seen.append(job.input_path.stem)
    window.engine.run = run
    try:
        worker.run()
        assert names(window) == ["c", "b", "a"] and seen == ["a", "c", "b"]
        assert [window.songs[i].path.stem for i in window.running_indices] == seen
    finally:
        window.worker = None


def test_dragging_a_song_offers_only_a_move_within_the_list(monkeypatch, window):
    from PySide6.QtCore import Qt
    from stemsplitter import widgets
    window.add_files([Path("a.wav"), Path("b.wav")])
    drags = []
    monkeypatch.setattr(widgets.QDrag, "exec", lambda drag, actions: drags.append(
        (actions, drag.mimeData().formats(), drag.pixmap().isNull())))
    window.queue.startDrag(Qt.MoveAction)
    assert drags == [(Qt.MoveAction, window.queue.mimeTypes(), False)]      # no file for other programs
    assert not window.queue.item(0).flags() & Qt.ItemIsDropEnabled          # between songs, never onto one
    assert names(window) == ["a", "b"]


def test_files_can_still_be_dropped_on_the_song_list(window, song):
    from PySide6.QtCore import QMimeData, QPoint, Qt, QUrl
    from PySide6.QtGui import QDragEnterEvent
    from PySide6.QtWidgets import QApplication
    window.add_files([Path("a.wav")])
    window.show()
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(song))])
    event = QDragEnterEvent(QPoint(20, 20), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    QApplication.sendEvent(window.queue.viewport(), event)
    assert event.isAccepted() and window.notice.text() == "Let go to add the songs"


def test_drop_reports_empty_and_partial_results(window, tmp_path):
    from unittest.mock import Mock
    from PySide6.QtCore import QMimeData, QUrl

    folder = tmp_path / "empty"
    folder.mkdir()
    note = tmp_path / "notes.txt"
    note.touch()
    song = tmp_path / "demo.wav"
    sf.write(str(song), np.zeros(4800, np.float32), 48000)

    def drop(*paths):
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
        event = Mock()
        event.mimeData.return_value = mime
        window.dropEvent(event)
        event.acceptProposedAction.assert_called_once()

    drop(folder, note)
    assert not window.songs and "No audio files" in window.notice.text()
    drop(song, note, folder)
    assert [s.path for s in window.songs] == [song]
    assert "2 skipped" in window.notice.text()
    drop(song)
    assert len(window.songs) == 1 and "1 skipped" in window.notice.text()


def link_folder(link, target):
    """A junction on Windows, which needs no special rights, and a symlink elsewhere."""
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_dropped_folder_includes_its_subfolders(tmp_path):
    from PySide6.QtCore import QMimeData, QUrl
    from stemsplitter.widgets import audio_paths

    artist = tmp_path / "Artist"
    first, second = artist / "Album 1", artist / "Album 2"
    hidden = [artist / ".trash"]
    if os.name == "nt":
        hidden.append(artist / "hidden")
    for d in (first / "Disc 2", second, *hidden):
        d.mkdir(parents=True)
    songs = [artist / "single.mp3", first / "01.wav", first / "02.FLAC", first / "Disc 2" / "03.wav",
             second / "01.wav"]
    for f in (*songs, first / "cover.png", tmp_path / "elsewhere.wav", *(d / "no.wav" for d in hidden)):
        f.touch()
    if os.name == "nt":
        import ctypes
        assert ctypes.windll.kernel32.SetFileAttributesW(str(artist / "hidden"), 2)     # Hidden
    link_folder(first / "back", artist)            # to a folder above
    link_folder(second / "up", tmp_path)           # to above the dropped folder
    link_folder(second / "again", first)           # the same songs a second time

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(artist))])
    assert audio_paths(mime, tmp_path / "out") == (songs, 0)
    assert audio_paths(mime, first) == ([songs[0], songs[-1]], 0)      # stems in the output folder aren't songs
    assert audio_paths(mime, artist) == (songs, 0)                     # unless it's the one that was dropped


def test_songs_with_the_same_name_get_their_own_folder(window, tmp_path):
    window.out_dir = tmp_path
    window.add_files([Path("x/Song.wav"), Path("y/song.mp3"), Path("z/other.wav")])
    for _ in range(2):                       # a second run reuses the folder
        for s in window.songs:
            window._assign_folder(s)
            s.folder.mkdir(exist_ok=True)
            (s.folder / "stem.wav").touch()
    assert [s.folder.name for s in window.songs] == ["Song", "song (2)", "other"]


def test_window_restores_geometry_and_maximized_state(window):
    from PySide6.QtCore import Qt

    window.settings.remove("window_geometry")
    original = window.size()
    window._restore_settings()
    assert window.size() == original
    width = max(1100, window.minimumWidth())         # wide fonts need more
    window.resize(width, 700)
    window.move(20, 30)
    window._save_settings()
    window.resize(width + 150, 780)
    window._restore_settings()
    # Qt may shrink the window on a small offscreen display.
    assert window.width() <= width and window.height() <= 700
    assert window.screen().availableGeometry().intersects(window.frameGeometry())
    window.setWindowState(Qt.WindowMaximized)
    window._save_settings()
    window.setWindowState(Qt.WindowNoState)
    window._restore_settings()
    assert window.isMaximized()


def test_stems_of_an_earlier_session_are_not_overwritten(window, tmp_path):
    earlier, empty, elsewhere = tmp_path / "Song", tmp_path / "empty", tmp_path / "elsewhere"
    for d in (earlier, empty, elsewhere / "Song"):
        d.mkdir(parents=True)
    (earlier / "Song - vocals.wav").touch()
    (elsewhere / "Song" / "Song - vocals.wav").touch()
    window.out_dir = tmp_path
    window.add_files([Path("x/Song.wav"), Path("x/empty.wav")])
    for s in window.songs:
        window._assign_folder(s)
    assert [s.folder.name for s in window.songs] == ["Song (2)", "empty"]
    window.out_dir = elsewhere               # another output folder is checked as well
    window._assign_folder(window.songs[0])
    assert window.songs[0].folder == elsewhere / "Song (2)"


def test_cli_album(monkeypatch, tmp_path):
    from types import SimpleNamespace

    album = tmp_path / "Album [live]"
    album.mkdir()
    for name in ("02.FLAC", "01.wav", "cover.png"):
        (album / name).touch()
    (album / "bonus.mp3").mkdir()
    (album / "bonus.mp3" / "hidden.wav").touch()
    seen = []

    def record(self, job, progress):
        seen.append(job.input_path.name)
        return SimpleNamespace(residual_db=0, stems={}, clipped=[])

    monkeypatch.setattr(eng.Engine, "run", record)
    assert eng.main([str(album)]) == 0
    assert seen == ["01.wav", "02.FLAC", "hidden.wav"]


@pytest.mark.parametrize("custom_output", [False, True])
def test_cli_recursive_album_skips_output_and_cycles(monkeypatch, tmp_path, custom_output):
    from types import SimpleNamespace

    artist = tmp_path / "Artist"
    album = artist / "Album"
    output = artist / "exports" if custom_output else album / "stems"
    for folder in (album / "Disc 2", output, artist / ".trash", artist / "stems"):
        folder.mkdir(parents=True, exist_ok=True)
    expected = [album / "01.wav", album / "02.FLAC", album / "Disc 2" / "03.mp3"]
    for path in (*expected, output / "old.wav", artist / "stems" / "old.wav",
                 artist / ".trash" / "hidden.wav", album / "cover.png"):
        path.touch()
    link_folder(album / "back", artist)
    link_folder(album / "repeat", album / "Disc 2")
    seen = []

    def record(self, job, progress):
        seen.append(job.input_path)
        return SimpleNamespace(residual_db=0, stems={}, clipped=[])

    monkeypatch.setattr(eng.Engine, "run", record)
    args = [str(artist)] + (["-o", str(output)] if custom_output else [])
    assert eng.main(args) == 0
    assert seen == expected


def test_cli_wildcard_skips_generated_stems(monkeypatch, tmp_path):
    from types import SimpleNamespace

    (tmp_path / "stems").mkdir()
    (tmp_path / "stems" / "old.wav").touch()
    (tmp_path / "song.wav").touch()
    seen = []

    def record(self, job, progress):
        seen.append(job.input_path.name)
        return SimpleNamespace(residual_db=0, stems={}, clipped=[])

    monkeypatch.setattr(eng.Engine, "run", record)
    assert eng.main([str(tmp_path / "*")]) == 0
    assert seen == ["song.wav"]


def test_cli_skips_folders_without_audio(monkeypatch, tmp_path, capsys):
    from types import SimpleNamespace

    (tmp_path / "artwork").mkdir()
    (tmp_path / "artwork" / "cover.png").touch()
    (tmp_path / "disc 1").mkdir()
    (tmp_path / "disc 1" / "01.wav").touch()
    (tmp_path / "bonus.wav").touch()
    seen = []

    def record(self, job, progress):
        seen.append(job.input_path.name)
        return SimpleNamespace(residual_db=0, stems={}, clipped=[])

    monkeypatch.setattr(eng.Engine, "run", record)
    assert eng.main([str(tmp_path / "*")]) == 0
    assert seen == ["bonus.wav", "01.wav"]
    err = capsys.readouterr().err
    assert "artwork" in err and "no audio files" in err


@pytest.mark.parametrize("gb, args, expected", [
    (8.0, [], "fp16"), (24.0, [], "fp32"), (8.0, ["--fp32"], "fp32"), (24.0, ["--fp16"], "fp16")])
def test_cli_picks_the_precision_like_the_window(monkeypatch, song, tmp_path, gb, args, expected):
    used = []

    def record(self, job, progress):
        used.append(job.precision)
        return eng.Result(sample_rate=48000)

    monkeypatch.setattr(eng.Engine, "gpu", staticmethod(lambda: ("cuda", gb)))
    monkeypatch.setattr(eng.Engine, "run", record)
    assert eng.main([str(song), "-o", str(tmp_path / "out"), *args]) == 0
    assert used == [expected]


def test_cli_skips_duplicate_songs(monkeypatch, tmp_path):
    from types import SimpleNamespace

    album = tmp_path / "album"
    other = tmp_path / "other"
    album.mkdir()
    other.mkdir()
    first = album / "01.wav"
    second = album / "song.flac"
    same_name = other / "song.flac"
    for path in (first, second, same_name):
        path.touch()
    seen = []

    def record(self, job, progress):
        seen.append(job.input_path.resolve())
        return SimpleNamespace(residual_db=0, stems={}, clipped=[])

    monkeypatch.setattr(eng.Engine, "run", record)
    monkeypatch.chdir(tmp_path)
    assert eng.main(["album", "album/song.flac"]) == 0
    assert seen == [first.resolve(), second.resolve()]

    seen.clear()
    assert eng.main([
        "album/song.flac",
        "./album/song.flac",
        "album/../album/song.flac",
        "album",
        "album/*",
        "other/song.flac",
    ]) == 0
    assert seen == [second.resolve(), first.resolve(), same_name.resolve()]


def test_cli_empty_album(tmp_path, capsys):
    (tmp_path / "cover.png").touch()
    with pytest.raises(SystemExit) as exit_info:
        eng.main([str(tmp_path)])
    assert exit_info.value.code == 2
    assert "No audio files found" in capsys.readouterr().err


def test_command_line_keeps_songs_with_the_same_name_apart(monkeypatch, song, tmp_path):
    fake = FakeSeparator()
    monkeypatch.setattr(eng.Engine, "_get_separator", lambda *a: fake)
    other = tmp_path / "other" / "song.wav"
    other.parent.mkdir()
    sf.write(str(other), np.zeros((4800, 2), np.float32), 48000, subtype="FLOAT")
    out = tmp_path / "out"
    for _ in range(2):                       # the same command writes to the same folders again
        assert eng.main([str(song), str(other), "-p", "vox2", "-o", str(out)]) == 0
        assert sorted(d.name for d in out.iterdir()) == ["song", "song (2)"]
    assert sf.info(str(out / "song" / "song - vocals.wav")).frames == 48000 * SECONDS


def test_an_output_folder_that_cannot_be_used_is_noticed_first(monkeypatch, song, tmp_path):
    fake = FakeSeparator()
    e = make_engine(monkeypatch, fake)
    blocked = tmp_path / "file" / "song"
    blocked.parent.write_text("not a folder")
    with pytest.raises(RuntimeError) as error:
        e.run(eng.Job(song, blocked))
    assert str(blocked) in str(error.value) and fake.chunks == 0


@pytest.mark.parametrize("channels, options, needed", [
    (2, {}, 6 * 2 * 4), (1, {}, 6 * 4), (6, {"output_format": "WAV 16-bit"}, 6 * 2 * 2),
    (2, {"preset": "vox2", "residual": "file", "output_format": "WAV 24-bit"}, 3 * 2 * 3),
])
def test_a_full_disk_is_noticed_first(monkeypatch, tmp_path, channels, options, needed):
    from types import SimpleNamespace

    fake = FakeSeparator()
    e = make_engine(monkeypatch, fake)
    song, out, frames = tmp_path / "song.wav", tmp_path / "new" / "song", 4800
    sf.write(str(song), np.full((frames, channels), 0.1, np.float32), 48000, subtype="FLOAT")
    space = SimpleNamespace(free=frames * needed - 1)
    monkeypatch.setattr(eng.shutil, "disk_usage", lambda folder: space)
    with pytest.raises(RuntimeError, match="Not enough free space"):
        e.run(eng.Job(song, out, **options))
    assert fake.chunks == 0 and not out.exists()

    space.free += 1
    stems = e.run(eng.Job(song, out, **options)).stems
    assert frames * needed <= sum(p.stat().st_size for p in stems.values()) < frames * needed * 1.1


def test_directml_is_not_used(monkeypatch, tmp_path):
    # The models don't run on AMD and Intel GPUs through DirectML, even when it's installed.
    used = {}

    def make_separator(**options):
        used.update(options)
        return SimpleNamespace(torch_device="privateuseone", torch_device_cpu="cpu")

    nothing = SimpleNamespace(is_available=lambda: False)
    torch = SimpleNamespace(cuda=nothing, backends=SimpleNamespace(mps=nothing))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch_directml", SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "audio_separator", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "audio_separator.separator", SimpleNamespace(Separator=make_separator))
    monkeypatch.setattr(eng, "_patch_audio_separator", lambda: None)
    assert eng.Engine.device_info().startswith("CPU")
    sep = eng.Engine()._get_separator(eng.Job(Path("a.wav"), tmp_path), 4, 1, eng.SW_6STEM)
    assert not used.get("use_directml") and sep.torch_device == "cpu"


class FailsOnce(FakeSeparator):
    """Fails for the first song, while loading the model or while splitting."""
    def __init__(self, where, text):
        super().__init__()
        self.where, self.text = where, text
        self.in_memory = None

    def fail(self, where):
        if self.where != where or self.in_memory:
            return
        tensor = np.zeros(10)
        self.in_memory = weakref.ref(tensor)
        raise RuntimeError(self.text)

    def load_model(self, model_filename):
        try:
            self.fail("load")
        except RuntimeError:
            sys.exit(1)             # what audio-separator does
        super().load_model(model_filename)

    def separate(self, path):
        self.fail("split")
        assert not self.in_memory or self.in_memory() is None, "the memory wasn't freed"
        super().separate(path)


@pytest.mark.parametrize("where, text, gpu, fp16, message", [
    ("split", "CUDA out of memory. Tried to allocate 2.00 GiB.", "cuda", False, "Set the precision to FP16"),
    ("load", "CUDA out of memory. Tried to allocate 2.00 GiB.", "cuda", False, "Set the precision to FP16"),
    ("split", "MPS backend out of memory (MPS allocated: 9 GB)", "mps", True, "The GPU ran out of memory. Close"),
    ("load", "PytorchStreamReader failed reading zip archive", "cuda", False, "Its file may be damaged"),
])
def test_the_next_song_is_split_after_a_model_fails(monkeypatch, song, tmp_path, caplog, where, text, gpu, fp16,
                                                    message):
    fake = FailsOnce(where, text)
    monkeypatch.setattr(eng.Engine, "_get_separator", lambda *a: fake)
    monkeypatch.setattr(eng.Engine, "gpu", staticmethod(lambda: (gpu, 8.0)))
    second = song.with_name("second.wav")
    shutil.copy(song, second)
    errors = []
    monkeypatch.setattr(eng.log, "exception", lambda *a: errors.append(str(sys.exc_info()[1])))
    out = tmp_path / "out"
    assert eng.main([str(song), str(second), "-o", str(out), "-p", "sw6", "--fp16" if fp16 else "--fp32"]) == 1
    assert len(errors) == 1 and message in errors[0]
    assert text in caplog.text              # the log still has the original error
    assert [p.name for p in out.iterdir()] == ["second"]


def test_a_song_with_a_very_long_name_can_be_saved(monkeypatch, tmp_path):
    # As long as the system allows for the song itself. Its name comes back in the folder and the stems.
    room = min(eng.MAX_NAME, eng._max_path() - len(str(tmp_path)) - 1) - len("a.wav")
    songs = [tmp_path / f"{('long name ' * 30)[:room]}{end}.wav" for end in "ab"]
    for p in songs:
        sf.write(str(p), np.full((4410, 2), 0.1, np.float32), 44100, subtype="FLOAT")
    fake = FakeSeparator()
    monkeypatch.setattr(eng.Engine, "_get_separator", lambda *a: fake)
    out = tmp_path / "out"
    options = ["-p", "sw6", "-f", "FLAC 24-bit", "--split-vocals", "--dereverb"]
    monkeypatch.setattr(eng.Engine, "_target", lambda self, model, x, *a: x / 2)
    for _ in range(2):          # the second time replaces the stems of the first
        assert eng.main([*map(str, songs), "-o", str(out), *options]) == 0
        folders = list(out.iterdir())
        assert len(folders) == 2        # the two names only differ at the end
        for folder in folders:
            names = [p.name for p in folder.iterdir()]
            assert len(names) == 10 and all(n.startswith("long name long name") for n in names)
            assert sum(n.endswith(" - lead vocals reverb.flac") for n in names) == 1


@pytest.mark.parametrize("song", ["x" * 200, "\u6b4c" * 100, "\U0001f3b5" * 100, "short"],
                         ids=["long", "Japanese", "emoji", "short"])
def test_paths_stay_within_the_windows_limit(monkeypatch, song):
    monkeypatch.setattr(eng, "IS_WINDOWS", True)
    monkeypatch.setattr(eng, "_max_path", lambda: 259)
    parent = Path("/Users/somebody/Music/Stem Splitter")
    seen = []
    name = eng.folder_name(Path(f"{song}.mp3"), parent, lambda n: seen.append(n) or len(seen) < 3)
    assert name == f"{seen[0]} (3)"
    job = eng.Job(Path(f"{song}.mp3"), parent / name, split_vocals=True, dereverb=True, output_format="FLAC 24-bit")
    paths = [eng.stem_path(job, n) for n in eng.expected_stems(job)[0]]
    longest = max(eng._length(str(p.parent / ".12345678" / "old" / p.name)) for p in paths)
    assert longest <= 259
    if song == "short":
        assert name == "short (3)" and paths[0].name == "short - vocals.flac"
    else:
        assert longest > 200        # no shorter than it has to be


def test_an_output_folder_with_a_too_long_path_is_noticed_first(monkeypatch, song):
    fake = FakeSeparator()
    monkeypatch.setattr(eng.Engine, "_get_separator", lambda *a: fake)
    monkeypatch.setattr(eng, "_max_path", lambda: 259)
    deep = Path("/", *["folder"] * 34)
    with pytest.raises(RuntimeError, match="its path is too long"):
        eng.Engine().run(eng.Job(song, deep, "sw6"))
    assert not fake.chunks


def test_open_output_folder_says_why_it_cannot(monkeypatch, window, tmp_path):
    from PySide6.QtWidgets import QMessageBox
    from stemsplitter import gui

    shown, opened = [], []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: shown.append(args[-1]))
    monkeypatch.setattr(gui.QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile()))
    (tmp_path / "file").write_text("not a folder")
    window._set_out_dir(tmp_path / "file" / "stems")
    window.open_out_dir()
    assert not opened and str(window.out_dir) in shown[0]
    window._set_out_dir(tmp_path / "stems")
    window.open_out_dir()
    assert len(opened) == len(shown) == 1 and window.out_dir.is_dir()


def test_command_line_does_not_mix_stems_of_different_runs(monkeypatch, song, tmp_path):
    monkeypatch.setattr(eng.Engine, "_get_separator", lambda *a: FakeSeparator())
    out = tmp_path / "out"
    six, two = ["-p", "sw6"], ["-p", "vox2", "-f", "FLAC 24-bit"]
    for options in (six, two, two, six):
        assert eng.main([str(song), "-o", str(out), *options]) == 0
    assert {d.name: sorted(p.name for p in d.iterdir()) for d in out.iterdir()} == {
        "song": sorted(f"song - {s}.wav" for s in FakeSeparator.stems),
        "song (2)": ["song - instrumental.flac", "song - vocals.flac"]}


@pytest.mark.parametrize("failing", ["write", "move", "cancel"])
def test_a_failed_second_split_leaves_the_first_stems_alone(monkeypatch, song, tmp_path, failing):
    e = make_engine(monkeypatch, FakeSeparator())
    out = tmp_path / "out"
    e.run(eng.Job(song, out, preset="sw6"))
    (out / "notes.txt").write_text("mine")
    before = {p.name: p.read_bytes() for p in out.iterdir()}

    calls = []

    def fail_at_the_fourth(real):
        def call(*args, **kwargs):
            calls.append(args)
            if len(calls) == 4:
                if failing != "cancel":
                    raise OSError(28, "No space left on device")
                e.cancel()
            return real(*args, **kwargs)
        return call

    target = (eng, "_move") if failing == "move" else (eng, "write_audio")
    monkeypatch.setattr(*target, fail_at_the_fourth(getattr(*target)))
    x, sr = sf.read(str(song))
    sf.write(str(song), x / 2, sr, subtype="FLOAT")         # so that every new stem differs
    fresh = tmp_path / "fresh"
    with pytest.raises((OSError, eng.Cancelled)):
        e.run(eng.Job(song, out, preset="sw6"))
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before

    calls.clear()
    with pytest.raises((OSError, eng.Cancelled)):
        e.run(eng.Job(song, fresh, preset="sw6"))
    assert not fresh.exists()                               # nor an empty folder

    e.run(eng.Job(song, out, preset="sw6"))                 # the next try replaces all of them
    after = {p.name: p.read_bytes() for p in out.iterdir()}
    assert after.keys() == before.keys()
    assert [name for name in after if after[name] == before[name]] == ["notes.txt"]


@pytest.mark.parametrize("options", [
    {}, {"preset": "sw6", "residual": "file"}, {"preset": "vox2", "dereverb": True},
    {"split_vocals": True, "dereverb": True}, {"split_vocals": True, "dereverb": True, "keep_full": False},
])
def test_announced_stems_are_the_ones_written(monkeypatch, song, tmp_path, options):
    monkeypatch.setattr(FakeSeparator, "stems", (*FakeSeparator.stems, "lead", "dry"))
    job = eng.Job(song, tmp_path / "out", **options)
    res = make_engine(monkeypatch, FakeSeparator()).run(job)
    assert eng.expected_stems(job) == (list(res.stems), res.full_stems)


def wait_for(condition, seconds=20):
    from PySide6.QtWidgets import QApplication
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        QApplication.processEvents()
        time.sleep(0.005)


def test_split_in_the_window_shows_tracks(monkeypatch, window, song, tmp_path):
    other = song.with_name("other.wav")
    other.write_bytes(song.read_bytes())
    fake = FakeSeparator()
    monkeypatch.setattr(window.engine, "_get_separator", lambda *a: fake)
    window._set_out_dir(tmp_path / "stems")
    window.preset_cb.setCurrentIndex(window.preset_cb.findData("sw6"))
    window.add_files([song])
    window.start()
    window.add_files([other])                # added while the first one is being split
    window.start()
    wait_for(lambda: all(s.state == "done" for s in window.songs) and not window.running_indices)
    wait_for(lambda: all(t.lane.overview is not None for t in window.tracks))
    assert [t.name for t in window.tracks] == ["original", *eng.PRESETS["sw6"].stems]
    assert window.timeline.length == pytest.approx(SECONDS)

    def heard():
        return [n for n, g in window.player._feeder.gains.items() if g]
    stems = list(eng.PRESETS["sw6"].stems)
    assert heard() == stems                  # not the original as well
    window.tracks[1].solo.click()
    assert heard() == ["vocals"]
    window.tracks[1].solo.click()
    window.tracks[2].mute.click()
    assert heard() == ["vocals", *stems[2:]]


def test_every_song_keeps_its_mix_until_it_is_split_again(window, song, tmp_path):
    def split(row, folder):
        stems = {}
        for name in ("vocals", "drums"):
            stems[name] = tmp_path / f"{folder} - {name}.wav"
            sf.write(str(stems[name]), np.zeros((4800, 2), np.float32), 48000)
        window.running_indices = [row]
        window._on_done(0, eng.Result(stems=stems, sample_rate=48000, residual_db=-100.0))
        window.running_indices = []

    def mix():
        return {t.name: (t.mute.isChecked(), t.solo.isChecked(), t.fader.value())
                for t in window.tracks if t.path}

    other = tmp_path / "in" / "other.wav"
    other.write_bytes(song.read_bytes())
    window.add_files([song, other])
    window.tracks[0].fader.setValue(-20)                # the song itself, not split yet
    window.queue.setCurrentRow(1)
    assert mix() == {"original": (False, False, 0)}
    window.queue.setCurrentRow(0)
    assert mix() == {"original": (False, False, -20)}

    fresh = {"original": (True, False, 0), "vocals": (False, False, 0), "drums": (False, False, 0)}
    split(0, "first")
    split(1, "other")
    assert mix() == fresh                               # new stems start from the defaults
    original, vocals, drums = window.tracks
    original.mute.setChecked(False)
    vocals.solo.setChecked(True)
    vocals.fader.setValue(-12)
    drums.mute.setChecked(True)
    mine = mix()
    gains = window._gains()
    window.queue.setCurrentRow(1)
    assert mix() == fresh
    window.queue.setCurrentRow(0)
    assert mix() == mine and window._gains() == gains

    first = window.songs[0]
    first.job = window._make_job(first.path, tmp_path / "out")
    first.set("waiting", "Waiting")                     # a second split starts, and is cancelled
    window.show_song(0)
    assert mix() == {"original": (False, False, 0)}
    window.queue.setCurrentRow(1)
    window.queue.setCurrentRow(0)
    window._not_split(first)
    window.show_song(0)
    assert mix() == mine

    split(0, "second")
    assert mix() == fresh


def test_splitting_again_does_not_mix_stems(monkeypatch, window, song, tmp_path):
    fake = FakeSeparator()
    monkeypatch.setattr(window.engine, "_get_separator", lambda *a: fake)
    window._set_out_dir(tmp_path / "stems")
    window.add_files([song])

    def split(preset):
        window.preset_cb.setCurrentIndex(window.preset_cb.findData(preset))
        window.start()
        wait_for(lambda: window.songs[0].state == "done" and not window.running_indices)
        stems = list(window.songs[0].result.stems.values())
        folder = stems[0].parent
        assert sorted(folder.iterdir()) == sorted(stems)        # nothing else is in there
        assert [t.path for t in window.tracks[1:]] == stems
        return folder.name

    assert split("sw6") == "song"
    assert split("sw6") == "song"           # the same stems again: replaced
    assert split("vox2") == "song (2)"
    assert len(list((tmp_path / "stems" / "song").iterdir())) == 6


def test_the_worker_of_a_split_is_gone_before_the_next(monkeypatch, window, song, tmp_path):
    """Left over, it was destroyed in the thread of the next split, which could freeze the window."""
    monkeypatch.setattr(window.engine, "_get_separator", lambda *a: FakeSeparator())
    window._set_out_dir(tmp_path / "stems")
    window.add_files([song])
    window.start()
    worker = weakref.ref(window.worker)
    wait_for(lambda: window.songs[0].state == "done" and not window.running_indices)
    assert worker() is None


def test_cancelling_a_second_split_keeps_the_first_stems(monkeypatch, window, song, tmp_path):
    fake = FakeSeparator()
    monkeypatch.setattr(window.engine, "_get_separator", lambda *a: fake)
    window._set_out_dir(tmp_path / "stems")
    window.add_files([song])
    window.start()
    wait_for(lambda: window.songs[0].state == "done" and not window.running_indices)
    first = window.songs[0].result
    fake.started = window.engine.cancel
    window.start()
    wait_for(lambda: not window.running_indices)
    assert window.songs[0].result is first and window.songs[0].state == "done"
    assert all(t.path for t in window.tracks)


def test_windows_stays_awake_only_during_a_split(monkeypatch, window, song, tmp_path):
    import ctypes
    import threading
    from types import SimpleNamespace
    calls = []

    def set_state(flags):
        calls.append((flags, threading.current_thread()))
    monkeypatch.setattr(eng, "IS_WINDOWS", True)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(
        kernel32=SimpleNamespace(SetThreadExecutionState=set_state)), raising=False)
    fake = FakeSeparator()
    monkeypatch.setattr(window.engine, "_get_separator", lambda *a: fake)
    window._set_out_dir(tmp_path / "stems")
    window.add_files([song])
    awake, normal = 0x80000001, 0x80000000

    def split(state):
        calls.clear()
        window.start()
        assert [c[0] for c in calls] == [awake]
        wait_for(lambda: window.worker is None)
        assert window.songs[0].state == state
        assert [c[0] for c in calls] == [awake, normal]
        assert {c[1] for c in calls} == {threading.main_thread()}    # Windows keeps it per thread

    def fail():
        raise RuntimeError("broken")
    fake.started = fail
    split("failed")
    fake.started = window.engine.cancel      # not window.cancel: this runs in the worker's thread
    split("cancelled")
    fake.started = None
    split("done")


@pytest.mark.skipif(os.name != "nt", reason="needs Windows")
def test_windows_accepts_the_request_to_stay_awake(window):
    import ctypes
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_state.restype = ctypes.c_uint32
    window._keep_awake(True)
    assert set_state(0x80000000) == 0x80000001      # returns what was set before
    window._keep_awake(True)
    window._keep_awake(False)
    assert set_state(0x80000000) == 0x80000000


def test_stem_mixer_sums_with_levels_and_stays_in_sync(tmp_path):
    from stemsplitter.player import StemMixer
    rng = np.random.default_rng(1)
    stems = {n: rng.uniform(-0.3, 0.3, (5000, 2)).astype(np.float32) for n in ("a", "b")}
    paths = {}
    for n, x in stems.items():
        paths[n] = tmp_path / f"{n}.wav"
        sf.write(str(paths[n]), x, 48000, subtype="FLOAT")
    m = StemMixer(paths)
    assert np.allclose(m.read(1000, {})[0], (stems["a"] + stems["b"])[:1000])
    for _ in range(2):                       # the first block fades b out, the second is without it
        block, levels = m.read(1000, {"b": 0.0})
    assert np.allclose(block, stems["a"][2000:3000]) and list(levels) == ["a"]
    assert levels["a"] == pytest.approx(tuple(np.abs(block).max(axis=0)))
    m.read(1000, {"b": 1.0})
    assert np.allclose(m.read(9999, {})[0], (stems["a"] + stems["b"])[4000:])
    m.close()


def test_overview_measures_every_part_of_a_file(tmp_path):
    from stemsplitter.widgets import Overview
    x = np.zeros((100_000, 2), np.float32)
    x[50_000] = (0.5, -0.8)
    sf.write(str(tmp_path / "x.wav"), x, 48000, subtype="FLOAT")
    o = Overview(tmp_path / "x.wav")
    at = int(50_000 / 48000 * o.per_second)
    assert (o.high[at], o.low[at], o.peak) == pytest.approx((0.5, -0.8, 0.8))
    assert np.count_nonzero(o.rms) == 1
    assert o.rms_db == pytest.approx(eng.db(np.sqrt(np.mean(x**2))), abs=0.01)


def test_app_data_dir_on_a_mac(monkeypatch, tmp_path):
    monkeypatch.setattr(eng, "IS_MAC", True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert eng.app_data_dir() == tmp_path / "Library" / "Application Support" / "StemSplitter"


def test_write_audio_replaces_mismatched_extension(tmp_path):
    x = np.zeros((2, 4800), np.float32)

    out = eng.write_audio(tmp_path / "song - vocals.wav", x, 48000, "FLAC 24-bit")
    assert out == tmp_path / "song - vocals.flac" and out.exists()
    assert not (tmp_path / "song - vocals.wav.flac").exists()

    out = eng.write_audio(tmp_path / "track - vocals.mp3", x, 48000, "FLAC 24-bit")
    assert out == tmp_path / "track - vocals.flac" and out.exists()
    assert not (tmp_path / "track - vocals.mp3.flac").exists()

    out = eng.write_audio(tmp_path / "Song Pt.2", x, 48000, "FLAC 24-bit")
    assert out == tmp_path / "Song Pt.2.flac" and out.exists()

    out = eng.write_audio(tmp_path / "song - vocals.FLAC", x, 48000, "FLAC 24-bit")
    assert out == tmp_path / "song - vocals.FLAC" and out.exists()
    assert not (tmp_path / "song - vocals.FLAC.flac").exists()


def test_save_as_asks_before_replacing_a_file_the_dialog_did_not_see(monkeypatch, window, tmp_path):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from stemsplitter.widgets import Track
    stem = tmp_path / "stem.wav"
    sf.write(str(stem), np.zeros((4800, 2), np.float32), 48000, subtype="FLOAT")
    track = Track(window.timeline, "vocals", stem)
    old = tmp_path / "vocals.flac"
    name, answer, asked = "vocals.wav", QMessageBox.No, []
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a: (str(tmp_path / name), "FLAC 24-bit (*.flac)"))
    monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(a[2]) or answer)

    for name in ("vocals.wav", "vocals"):       # both become vocals.flac
        old.write_bytes(b"old")
        window.save_stem(track)
        assert old.read_bytes() == b"old"
    assert len(asked) == 2 and "vocals.flac" in asked[0]

    answer = QMessageBox.Yes
    window.save_stem(track)
    assert sf.info(str(old)).format == "FLAC"

    name = "vocals.flac"                        # the dialog has asked about this one already
    window.save_stem(track)
    name = "new.wav"                            # nothing to replace
    window.save_stem(track)
    assert (tmp_path / "new.flac").exists() and len(asked) == 3


@pytest.mark.parametrize("source_name, subtype, wrong_suffix", [
    ("stem.flac", "PCM_24", ".wav"),
    ("stem.wav", "FLOAT", ".flac"),
])
def test_save_as_source_uses_the_source_extension_and_confirms_overwrites(
        monkeypatch, window, tmp_path, source_name, subtype, wrong_suffix):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from stemsplitter.widgets import Track
    stem = tmp_path / source_name
    sf.write(str(stem), np.zeros((128, 2), np.float32), 48000, subtype=subtype)
    track = Track(window.timeline, "vocals", stem)
    name, answer, asked = "vocals" + wrong_suffix, QMessageBox.No, []
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a: (str(tmp_path / name), f"Same as source (*{stem.suffix})"))
    monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(a[2]) or answer)

    dest = tmp_path / ("vocals" + stem.suffix)
    dest.write_bytes(b"keep")
    window.save_stem(track)
    assert dest.read_bytes() == b"keep" and not (tmp_path / name).exists()
    assert len(asked) == 1 and dest.name in asked[0]

    name, answer = "vocals", QMessageBox.Yes
    window.save_stem(track)
    assert dest.read_bytes() == stem.read_bytes() and not (tmp_path / name).exists()
    assert len(asked) == 2

    for name, expected in (("new" + wrong_suffix, "new" + stem.suffix),
                           ("part.2", "part.2" + stem.suffix),
                           ("caps" + stem.suffix.upper(), "caps" + stem.suffix.upper())):
        window.save_stem(track)
        assert (tmp_path / expected).read_bytes() == stem.read_bytes()
        if expected != name:
            assert not (tmp_path / name).exists()
    assert len(asked) == 2


def test_will_clip_only_for_fixed_point_formats():
    x = np.array([[0.5, -1.2]], np.float32)
    assert eng.will_clip(x, "WAV 16-bit")
    assert eng.will_clip(x, "FLAC 24-bit")
    assert not eng.will_clip(x, "WAV 32-bit float")
    assert not eng.will_clip(np.zeros((2, 0), np.float32), "WAV 16-bit")
    assert "vocals" in eng.clipping_warning(["vocals"])
    assert "32-bit float" in eng.clipping_warning(["vocals"])


def test_save_as_tells_when_the_stem_was_clipped(monkeypatch, window, tmp_path):
    from PySide6.QtWidgets import QFileDialog
    from stemsplitter.widgets import Track
    stem = tmp_path / "stem.wav"
    x = np.array([[1.2, -0.5]], np.float32)
    sf.write(str(stem), x.T, 48000, subtype="FLOAT")
    track = Track(window.timeline, "vocals", stem)
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a: (str(tmp_path / "vocals.wav"), "WAV 24-bit (*.wav)"))
    window.save_stem(track)
    assert "Clipped in the saved format: vocals" in window.notice.text()
    assert "32-bit float" in window.notice.text()


def test_finished_split_tells_when_stems_were_clipped(window, song):
    window.add_files([song])
    window.running_indices = [0]
    res = eng.Result(clipped=["vocals", "drums"], residual_db=-40.0)
    window._on_done(0, res)
    assert "Clipped in the saved format: vocals, drums" in window.notice.text()
    assert "32-bit float" in window.notice.text()


def show_stems(window, folder, stems):
    from stemsplitter.gui import SongEntry
    window.shown = SongEntry(folder / "song.wav")
    window.shown.result = eng.Result(sample_rate=48000, stems=stems)


def test_export_all_checks_every_conflict_before_copying(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    dest = tmp_path / "export"
    dest.mkdir()
    stems = {name: tmp_path / name for name in ("one.wav", "two.wav", "three.wav")}
    for path in stems.values():
        path.write_bytes(b"new")
    for name in ("two.wav", "three.wav"):
        (dest / name).write_bytes(b"old")
    show_stems(window, tmp_path, stems)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(dest))
    prompts = []
    answer = QMessageBox.No
    monkeypatch.setattr(QMessageBox, "question", lambda *args: prompts.append(args[2]) or answer)
    window.export_all()
    assert len(prompts) == 1 and "2" in prompts[0]
    assert not (dest / "one.wav").exists()
    assert all(path.read_bytes() == b"old" for path in dest.iterdir())
    answer = QMessageBox.Yes
    window.export_all()
    wait_for(lambda: not window._exporting)
    assert len(prompts) == 2 and "Copied 3 stems" in window.notice.text()
    assert sorted(p.name for p in dest.iterdir()) == sorted(stems)
    assert all((dest / name).read_bytes() == b"new" for name in stems)

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path))
    window.export_all()                     # to where they already are
    assert warnings and len(prompts) == 2 and not window._exporting


def test_copying_all_stems_leaves_the_window_usable_and_nothing_half_copied(window, tmp_path, monkeypatch):
    import threading
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    dest = tmp_path / "export"
    dest.mkdir()
    (dest / "one.wav").write_bytes(b"old")
    stems = {name: tmp_path / name for name in ("one.wav", "two.wav")}
    for path in stems.values():
        path.write_bytes(b"new")
    show_stems(window, tmp_path, stems)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(dest))
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: errors.append(a[2]))
    go_on, copystat = threading.Event(), shutil.copystat

    def slow_disk_that_fills_up(src, dst):
        assert go_on.wait(10)
        if Path(src).name == "two.wav":
            raise OSError("No space left on device")
        copystat(src, dst)
    monkeypatch.setattr(shutil, "copystat", slow_disk_that_fills_up)
    try:
        window.export_all()                 # comes back while the disk is still busy
        assert "Copying 2 stems" in window.notice.text()
        assert not window.export_all_act.isEnabled() and not window.export_mix_act.isEnabled()
    finally:
        go_on.set()
    wait_for(lambda: not window._exporting)
    assert errors == ["No space left on device"] and window.export_all_act.isEnabled()
    assert [p.name for p in dest.iterdir()] == ["one.wav"] and (dest / "one.wav").read_bytes() == b"old"

    with pytest.raises(eng.Cancelled):      # closing the window
        eng.copy_files(list(stems.values()), dest, lambda: True)
    assert [p.name for p in dest.iterdir()] == ["one.wav"]


def test_export_all_in_another_format(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    dest = tmp_path / "export"
    dest.mkdir()
    t = np.arange(96000 * 2) / 96000
    tone = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    stems = {}
    for name, x in (("vocals", np.stack([1.3 * tone, 0.2 * tone], 1)), ("bass", 0.5 * tone[:, None])):
        stems[name] = tmp_path / f"Song Pt.2 - {name}.wav"
        sf.write(str(stems[name]), x, 96000, subtype="FLOAT")
    show_stems(window, tmp_path, stems)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(dest))
    prompts, seen, notify = [], [], window.notify
    monkeypatch.setattr(QMessageBox, "question", lambda *args: prompts.append(args[2]) or QMessageBox.No)
    monkeypatch.setattr(window, "notify", lambda text: (seen.append(text), notify(text)))
    actions = {a.text(): a for a in window.export_as_menu.actions()}
    assert list(actions) == [f"{fmt}…" for fmt in eng.SAVE_FORMATS]

    def export(fmt):
        seen.clear()
        actions[f"{fmt}…"].trigger()
        wait_for(lambda: not window._exporting)
        return [sf.info(str(dest / f"Song Pt.2 - {name}.{eng.SAVE_FORMATS[fmt][0]}")) for name in stems]

    vocals, bass = export(eng.MP3)
    assert (vocals.format, vocals.samplerate, vocals.channels, bass.channels) == ("MP3", 48000, 2, 1)
    assert abs(vocals.duration - 2) < 0.001 and abs(bass.duration - 2) < 0.001
    assert "Saving Song Pt.2 - bass.mp3…" in seen
    assert "Saved 2 stems" in seen[-1] and "Clipped in the saved format: vocals." in seen[-1]

    vocals, bass = export("WAV 24-bit")
    assert (vocals.subtype, vocals.samplerate, bass.channels) == ("PCM_24", 96000, 1) and not prompts
    np.testing.assert_allclose(sf.read(str(dest / "Song Pt.2 - bass.wav"))[0], 0.5 * tone, atol=1e-6)

    before = {p.name: p.read_bytes() for p in dest.iterdir()}
    export("WAV 32-bit float")                  # would replace the 24-bit files: declined
    assert len(prompts) == 1 and "2" in prompts[0]
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == before

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path))
    warnings, originals = [], {p: p.read_bytes() for p in stems.values()}
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))
    actions["WAV 16-bit…"].trigger()            # never over the stems themselves
    assert warnings and not window._exporting
    actions["FLAC 24-bit…"].trigger()           # but next to them is fine
    wait_for(lambda: not window._exporting)
    assert (tmp_path / "Song Pt.2 - bass.flac").exists() and len(prompts) == 1
    assert {p: p.read_bytes() for p in stems.values()} == originals


def test_converting_leaves_nothing_half_done_and_copies_what_already_fits(tmp_path):
    x = np.random.default_rng(0).uniform(-1, 1, (100000, 2))
    files = [tmp_path / "a.wav", tmp_path / "b.wav"]
    sf.write(str(files[0]), x, 44100, subtype="PCM_16")
    sf.write(str(files[1]), x, 44100, subtype="FLOAT")
    dest = tmp_path / "out"
    assert eng.convert_files(files, dest, "WAV 16-bit") == []
    assert (dest / "a.wav").read_bytes() == files[0].read_bytes()
    assert sf.info(str(dest / "b.wav")).subtype == "PCM_16"

    before = {p.name: p.read_bytes() for p in dest.iterdir()}
    names = []
    with pytest.raises(eng.Cancelled):          # closing the window during the second file
        eng.convert_files(files, dest, "WAV 24-bit", lambda: len(names) == 2, names.append)
    files[1].write_bytes(b"damaged")
    with pytest.raises(sf.LibsndfileError):     # the reason, not that the other file stopped
        eng.convert_files(files, dest, "WAV 24-bit")
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == before


def test_the_model_is_dropped_some_time_after_a_batch(monkeypatch, window, song, tmp_path):
    active, freed = [], []

    def separator(engine, *a):
        active.append(window.idle_timer.isActive())
        engine._sep = engine._sep or FakeSeparator()
        return engine._sep
    monkeypatch.setattr(eng.Engine, "_get_separator", separator)
    window._set_out_dir(tmp_path / "stems")
    window.preset_cb.setCurrentIndex(window.preset_cb.findData("sw6"))
    window.add_files([song])
    window.start()
    wait_for(lambda: window.songs[0].state == "done" and not window.running_indices)
    first = window.engine._sep
    assert first and window.idle_timer.isActive()       # kept for a while, for another song

    window.start()
    assert not window.idle_timer.isActive()             # never in the middle of a split
    wait_for(lambda: len(active) == 2 and not window.running_indices)
    assert window.engine._sep is first and active == [False, False]

    monkeypatch.setattr(eng.Engine, "_free_gpu", staticmethod(lambda: freed.append(window.engine._sep)))
    window.idle_timer.start(0)
    wait_for(lambda: freed)
    assert freed == [None] and window.engine._loaded_key is None


def test_export_mix_writes_what_the_player_plays(monkeypatch, window, song, tmp_path):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    monkeypatch.setattr(window.engine, "_get_separator", lambda *a: FakeSeparator())
    window._set_out_dir(tmp_path / "stems")
    window.preset_cb.setCurrentIndex(window.preset_cb.findData("sw6"))
    window.add_files([song])
    window.start()
    wait_for(lambda: window.songs[0].state == "done" and not window.running_indices)
    dest, fmt = tmp_path / "karaoke.wav", "WAV 32-bit float"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a: (str(dest), f"{fmt} (*.{eng.OUTPUT_FORMATS[fmt][0]})"))
    stems = {n: sf.read(str(p), dtype="float32")[0] for n, p in window.songs[0].result.stems.items()}

    def export():
        window.export_mix()
        assert not window.export_mix_act.isEnabled() and not window.go_btn.isEnabled()
        wait_for(lambda: not window._exporting)
        assert window.export_mix_act.isEnabled() and window.go_btn.isEnabled()
        assert "Saved" in window.notice.text()

    window.tracks[1].mute.click()                   # no vocals
    window.tracks[2].fader.setValue(12)             # drums at +6 dB
    export()
    data, sr = sf.read(str(dest), dtype="float32")
    assert sr == 48000 and sf.info(str(dest)).subtype == "FLOAT"
    expected = sum(stems[n] for n in ("bass", "guitar", "piano", "other")) + stems["drums"] * 10 ** (6 / 20)
    np.testing.assert_allclose(data, expected, atol=1e-5)
    assert "Clipped" not in window.notice.text()

    window.tracks[3].solo.click()                   # only the bass
    window.master.setValue(-12)
    dest, fmt = tmp_path / "bass.flac", "FLAC 24-bit"
    export()
    np.testing.assert_allclose(sf.read(str(dest))[0], stems["bass"] * 10 ** (-6 / 20), atol=1e-5)

    window.tracks[3].fader.setValue(-120)
    dest = tmp_path / "silent.flac"
    window.export_mix()
    assert "Nothing to export" in window.notice.text() and not dest.exists()

    window.tracks[3].solo.click()
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))
    dest, fmt = window.songs[0].result.stems["bass"], "WAV 32-bit float"
    before = dest.read_bytes()
    window.export_mix()                             # not over a stem that it reads
    assert warnings and dest.read_bytes() == before and not window._exporting


def test_export_mix_clips_only_fixed_point_and_leaves_nothing_half_written(tmp_path):
    from stemsplitter.player import export_mix
    stems = {}
    for name in ("a", "b"):
        stems[name] = tmp_path / f"{name}.wav"
        sf.write(str(stems[name]), np.full((100000, 2), 0.75, np.float32), 44100, subtype="FLOAT")
    dest = tmp_path / "out" / "mix.wav"
    dest.parent.mkdir()
    assert export_mix(stems, {}, 1.0, dest, "WAV 32-bit float") is False
    assert sf.read(str(dest))[0].max() == 1.5
    assert export_mix(stems, {}, 1.0, dest, "WAV 24-bit") is True
    x, sr = sf.read(str(dest))
    assert len(x) == 100000 and sr == 44100 and x.min() > 0.999
    assert export_mix(stems, {"b": 0.0}, 1.0, dest, "WAV 24-bit") is False

    before = dest.read_bytes()
    with pytest.raises(eng.Cancelled):
        export_mix(stems, {}, 1.0, dest, "WAV 24-bit", lambda: True)
    assert dest.read_bytes() == before and list(dest.parent.iterdir()) == [dest]


@pytest.mark.parametrize("rate, saved", [(44100, 44100), (48000, 48000), (96000, 48000), (88200, 44100), (22050, 44100)])
def test_mix_as_mp3_keeps_the_sound_and_length_at_any_rate(tmp_path, rate, saved):
    from stemsplitter.player import export_mix
    n = rate * 3 + 7
    tone = 0.4 * np.sin(2 * np.pi * 440 * np.arange(n) / rate).astype(np.float32)
    stems = {}
    for name, x in (("a", np.stack([tone, 0 * tone], 1)), ("b", np.stack([0 * tone, tone / 2], 1))):
        stems[name] = tmp_path / f"{name}.wav"
        sf.write(str(stems[name]), x, rate, subtype="FLOAT")
    dest = tmp_path / "mix.mp3"
    assert export_mix(stems, {}, 1.0, dest, eng.MP3) is False
    data, sr = sf.read(str(dest), dtype="float32")
    assert sr == saved and sf.info(str(dest)).format == "MP3"
    assert abs(len(data) - n * saved / rate) <= 1
    assert dest.stat().st_size * 8 / 3 > 300_000        # bits per second
    expected = 0.4 * np.sin(2 * np.pi * 440 * np.arange(len(data)) / saved)
    middle = slice(saved // 2, -saved // 2)             # in time with the stems, left and right in place
    np.testing.assert_allclose(data[middle], np.stack([expected, expected / 2], 1)[middle], atol=0.01)
    assert export_mix(stems, {"a": 4.0}, 1.0, dest, eng.MP3) is True


def test_save_a_stem_as_mp3(monkeypatch, window, tmp_path):
    from PySide6.QtWidgets import QFileDialog
    from stemsplitter.widgets import Track
    stem = tmp_path / "song - vocals.wav"
    sf.write(str(stem), np.full((48000, 1), 1.2, np.float32), 48000, subtype="FLOAT")
    offered = []

    def choose(parent, title, start, filters):
        offered.extend(filters.split(";;"))
        return str(tmp_path / "vocals.wav"), offered[-1]
    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    window.save_stem(Track(window.timeline, "vocals", stem))
    wait_for(lambda: window.notice.text().startswith("Saved vocals.mp3"))
    assert offered[-1] == f"{eng.MP3} (*.mp3)"
    assert "Clipped in the saved format: vocals" in window.notice.text()
    assert sf.info(str(tmp_path / "vocals.mp3")).frames == 48000
    assert eng.MP3 not in [window.format_cb.itemText(i) for i in range(window.format_cb.count())]


@pytest.fixture
def github(monkeypatch):
    """Answers the question for the newest version. `answer` is (status, body), `asked` the requests."""
    import http.server
    import threading
    from types import SimpleNamespace
    from stemsplitter import update
    state = SimpleNamespace(answer=(200, b'{"tag_name": "v99.0.0"}'), asked=[])

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            state.asked.append(dict(self.headers))
            self.send_response(state.answer[0])
            self.send_header("Content-Length", str(len(state.answer[1])))     # or Qt may ask twice
            self.end_headers()
            self.wfile.write(state.answer[1])

        def log_message(self, *a):
            pass
    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(update, "LATEST", f"http://127.0.0.1:{server.server_port}/latest")
    yield state
    server.shutdown()
    server.server_close()


def test_a_new_version_is_shown_and_asked_for_once_a_day(window, github):
    window.updates.start()
    wait_for(lambda: not window.update_label.isHidden())
    assert "Version 99.0.0 is out" in window.update_label.text()
    from PySide6.QtCore import Qt
    assert window.update_label.textFormat() == Qt.RichText      # a link, not its code
    assert "/hmcelik/stem-splitter/releases/latest" in window.update_label.text()
    assert github.asked[0]["User-Agent"] == "StemSplitter"
    assert github.asked[0]["Accept-Language"] == "en"           # not the user's

    window.update_label.hide()
    window.updates.start()                      # the same day: remembered, not asked again
    assert not window.update_label.isHidden() and len(github.asked) == 1

    window.update_act.trigger()                 # turned off
    window.settings.setValue("update_asked", 0)
    window.updates.start()
    until = time.monotonic() + 0.3
    wait_for(lambda: time.monotonic() > until)
    assert window.update_label.isHidden() and len(github.asked) == 1
    window.update_act.trigger()                 # and on again, a day later
    wait_for(lambda: len(github.asked) == 2)
    assert not window.update_label.isHidden()


@pytest.mark.parametrize("answer", [
    (200, b'{"tag_name": "v0.0.1"}'), (200, b'{"tag_name": "<b>new</b>"}'), (200, b'{"tag_name": 5}'),
    (200, b"[]"), (200, b"not json"), (403, b'{"tag_name": "v99.0.0"}'),
], ids=["older", "odd name", "number", "list", "no json", "refused"])
def test_no_note_without_a_newer_version(window, github, answer):
    github.answer = answer
    window.updates.start()
    wait_for(lambda: window.settings.value("update_asked"))
    assert window.update_label.isHidden()


def test_update_check_is_silent_offline_and_tries_again(monkeypatch, window, github):
    from stemsplitter import update
    online = update.LATEST
    monkeypatch.setattr(update, "LATEST", "http://127.0.0.1:1/latest")
    replies = []
    on_reply = window.updates._on_reply
    monkeypatch.setattr(window.updates, "_on_reply", lambda r: (on_reply(r), replies.append(r)))
    window.updates.start()
    wait_for(lambda: replies)
    assert window.update_label.isHidden() and not window.notice.text()
    monkeypatch.setattr(update, "LATEST", online)
    window.updates.start()
    wait_for(lambda: not window.update_label.isHidden())


def test_m4a_original_plays_as_a_decoded_copy(window, tmp_path):
    import subprocess
    from stemsplitter.widgets import Track
    x = np.random.default_rng(2).uniform(-0.5, 0.5, (48000, 2)).astype(np.float32)
    stem = tmp_path / "stem.wav"
    sf.write(str(stem), x, 48000, subtype="FLOAT")
    song = tmp_path / "song.m4a"       # libsndfile can't read this; ffmpeg encodes and decodes it
    subprocess.run([eng.ensure_ffmpeg(), "-nostdin", "-loglevel", "error", "-y", "-i", str(stem),
                    "-c:a", "aac", str(song)], check=True)
    window._add_track(Track(window.timeline, "original", song))
    window._add_track(Track(window.timeline, "vocals", stem))
    window._load_player()

    def original_open():
        m = window.player._feeder.mixer
        return m is not None and "original" in m.files
    wait_for(original_open)
    copy = Path(window.player._feeder.mixer.files["original"].name)
    assert copy.suffix == ".wav" and copy != song
    assert window.player._feeder.mixer.frames == pytest.approx(48000, rel=0.02)
    window.close()
    assert not copy.exists()           # the decoded copy is removed with the window


def test_play_pressed_during_decode_keeps_playing_with_the_copy(monkeypatch, window, tmp_path):
    import subprocess
    import threading
    from stemsplitter.widgets import Track
    x = np.random.default_rng(3).uniform(-0.5, 0.5, (48000, 2)).astype(np.float32)
    stem = tmp_path / "stem.wav"
    sf.write(str(stem), x, 48000, subtype="FLOAT")
    song = tmp_path / "song.m4a"
    subprocess.run([eng.ensure_ffmpeg(), "-nostdin", "-loglevel", "error", "-y", "-i", str(stem),
                    "-c:a", "aac", str(song)], check=True)

    class FakeSink:                       # no sound card in CI: record that playback started
        def reset(self):
            pass
    feeder = window.player._feeder
    monkeypatch.setattr(feeder, "_start_sink", lambda: setattr(feeder, "sink", FakeSink()) or True)

    gate = threading.Event()              # holds the decode until the test lets it finish
    real_load = eng.load_audio
    monkeypatch.setattr(eng, "load_audio", lambda path: (gate.wait(20), real_load(path))[1])
    window._add_track(Track(window.timeline, "original", song))
    window._add_track(Track(window.timeline, "vocals", stem))
    window._load_player()
    try:
        window.player.toggle()            # the play button, while the copy is still decoding
        wait_for(lambda: feeder.sink is not None)
        gate.set()

        def copy_loaded_and_playing():    # the reload starts playback only after the copy is open
            m = feeder.mixer
            return m is not None and "original" in m.files and feeder.sink is not None
        wait_for(copy_loaded_and_playing)
        wait_for(lambda: window.player.is_playing)
    finally:
        gate.set()
        window.close()


def test_playback_moves_to_the_new_default_output(monkeypatch, tmp_path):
    from PySide6.QtCore import QObject, Signal
    from stemsplitter import player
    x = np.random.default_rng(5).uniform(-0.5, 0.5, (48000, 2)).astype(np.float32)
    stem = tmp_path / "stem.wav"
    sf.write(str(stem), x, 48000, subtype="FLOAT")
    default = {"id": b"speakers"}
    opened, notices = [], []

    class FakeDevice:                       # a sound card: the same name is the same device
        def __init__(self, name):
            self.name = name

        def id(self):
            return self.name

        def isNull(self):
            return False

        def isFormatSupported(self, fmt):
            return True

    class FakeOutput:
        def write(self, data):
            return len(data)

    class FakeSink:
        def __init__(self, device, fmt):
            self.device = device
            opened.append(device.name)

        def setBufferSize(self, n):
            pass

        def start(self):
            return FakeOutput()

        def error(self):
            return SimpleNamespace(name="NoError")

        def bytesFree(self):
            return 1 << 16

        def bufferSize(self):
            return 1 << 16

        def reset(self):
            pass

    class FakeMediaDevices(QObject):
        audioOutputsChanged = Signal()

        def __init__(self, parent=None):
            super().__init__(parent)
            notices.append(self)

        @staticmethod
        def defaultAudioOutput():
            return FakeDevice(default["id"])

    monkeypatch.setattr(player, "QMediaDevices", FakeMediaDevices)
    monkeypatch.setattr(player, "QAudioSink", FakeSink)
    feeder = player._Feeder()
    try:
        feeder.load({"stem": stem})
        feeder.play()                       # plays on the speakers
        assert opened == [b"speakers"]

        default["id"] = b"headphones"       # the headphones are plugged in during playback
        for devices in notices:
            devices.audioOutputsChanged.emit()
        assert opened[-1] == b"headphones", f"playback stayed on {opened[-1]!r}"
        assert feeder.sink is not None      # and it goes on playing, without a press of play
    finally:
        feeder.shutdown()


def _fake_sound_cards(monkeypatch, player):
    """Two outputs, speakers and headphones. `state` says which is the default, which fail to open
    and which report a sound card error."""
    from PySide6.QtCore import QObject, Signal
    state = {"default": b"speakers", "broken": set(), "error": set()}
    opened, devices_made = [], []

    class FakeDevice:
        def __init__(self, name):
            self.name = name

        def id(self):
            return self.name

        def isNull(self):
            return False

        def isFormatSupported(self, fmt):
            return True

    class FakeOutput:
        def write(self, data):
            return len(data)

    class FakeSink:
        def __init__(self, device, fmt):
            self.device = device
            opened.append(device.name)

        def setBufferSize(self, n):
            pass

        def start(self):
            return None if self.device.name in state["broken"] else FakeOutput()

        def error(self):
            failed = self.device.name in state["error"]
            return SimpleNamespace(name="AudioIOError" if failed else "NoError")

        def bytesFree(self):
            return 1 << 16

        def bufferSize(self):
            return 1 << 16

        def reset(self):
            pass

    class FakeMediaDevices(QObject):
        audioOutputsChanged = Signal()

        def __init__(self, parent=None):
            super().__init__(parent)
            devices_made.append(self)

        @staticmethod
        def defaultAudioOutput():
            return FakeDevice(state["default"])

    monkeypatch.setattr(player, "QMediaDevices", FakeMediaDevices)
    monkeypatch.setattr(player, "QAudioSink", FakeSink)
    return state, opened, devices_made


def _stem_file(tmp_path):
    x = np.random.default_rng(6).uniform(-0.5, 0.5, (48000, 2)).astype(np.float32)
    stem = tmp_path / "stem.wav"
    sf.write(str(stem), x, 48000, subtype="FLOAT")
    return stem


def test_playback_moves_when_the_sound_card_fails_and_the_default_changed(monkeypatch, tmp_path):
    from stemsplitter import player
    state, opened, _ = _fake_sound_cards(monkeypatch, player)
    feeder = player._Feeder()
    try:
        feeder.load({"stem": _stem_file(tmp_path)})
        feeder.play()
        assert opened == [b"speakers"]
        state["error"].add(b"speakers")     # the speakers are unplugged: the card reports an error
        state["default"] = b"headphones"
        feeder._tick()
        assert opened[-1] == b"headphones", f"playback stayed on {opened[-1]!r}"
        assert feeder.sink is not None      # the rest of the song plays on the headphones
    finally:
        feeder.shutdown()


def test_failed_move_to_new_default_says_the_sound_output_stopped(monkeypatch, tmp_path):
    from stemsplitter import player
    state, _, devices_made = _fake_sound_cards(monkeypatch, player)
    feeder = player._Feeder()
    failures, playing = [], []
    feeder.failed.connect(failures.append)
    feeder.playing.connect(playing.append)
    try:
        feeder.load({"stem": _stem_file(tmp_path)})
        feeder.play()
        state["broken"].add(b"headphones")  # the headphones are there but will not open
        state["default"] = b"headphones"
        for devices in devices_made:
            devices.audioOutputsChanged.emit()
        assert feeder.sink is None
        assert playing[-1] is False
        assert failures == ["The sound output stopped. Press play to try again."], failures
    finally:
        feeder.shutdown()


def test_video_files_are_accepted_in_window_and_command_line(monkeypatch, window, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from PySide6.QtCore import QMimeData, QUrl
    from PySide6.QtWidgets import QFileDialog

    folder = tmp_path / "clips"
    folder.mkdir()
    videos = [folder / f"clip{ext}" for ext in (".mkv", ".mov", ".mp4", ".webm")]
    for path in videos:
        path.touch()
    (folder / "notes.txt").touch()
    solo = tmp_path / "solo.mp4"
    solo.touch()

    def drop(*paths):
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
        event = Mock()
        event.mimeData.return_value = mime
        window.dropEvent(event)

    drop(solo)
    drop(folder)
    assert [s.path for s in window.songs] == [solo, *videos]

    seen_filters = []

    def fake_open(*args):
        seen_filters.append(args[3])
        return [], ""

    monkeypatch.setattr(QFileDialog, "getOpenFileNames", fake_open)
    window.pick_files()
    assert all(f"*{ext}" in seen_filters[0] for ext in (".mp4", ".mov", ".mkv", ".webm"))

    cli_seen = []

    def record(self, job, progress):
        cli_seen.append(job.input_path)
        return SimpleNamespace(residual_db=0.0, stems={}, clipped=[])

    monkeypatch.setattr(eng.Engine, "run", record)
    assert eng.main([str(solo), str(folder)]) == 0
    assert cli_seen == [solo, *videos]


def test_video_audio_is_separated_and_plays_in_window(monkeypatch, window, tmp_path):
    import subprocess
    from unittest.mock import Mock
    from PySide6.QtCore import QMimeData, QUrl

    x = np.random.default_rng(4).uniform(-0.5, 0.5, (48000, 2)).astype(np.float32)
    stem = tmp_path / "stem.wav"
    sf.write(str(stem), x, 48000, subtype="FLOAT")
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [eng.ensure_ffmpeg(), "-nostdin", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1",
         "-i", str(stem), "-c:v", "libx264", "-c:a", "aac", "-shortest", str(clip)],
        check=True,
    )

    monkeypatch.setattr(eng.Engine, "_get_separator", lambda *a: FakeSeparator())
    out = tmp_path / "out"
    assert eng.main([str(clip), "-p", "vox2", "-o", str(out)]) == 0
    assert sf.info(str(out / "clip" / "clip - vocals.wav")).frames == pytest.approx(48000, rel=0.02)

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(clip))])
    event = Mock()
    event.mimeData.return_value = mime
    window.dropEvent(event)
    assert [s.path for s in window.songs] == [clip]

    def original_open():
        m = window.player._feeder.mixer
        return m is not None and "original" in m.files

    wait_for(original_open)
    wait_for(lambda: window.tracks[0].lane.overview is not None)
    copy = Path(window.player._feeder.mixer.files["original"].name)
    assert copy.suffix == ".wav" and copy != clip
    assert window.player._feeder.mixer.frames == pytest.approx(48000, rel=0.02)
    window.close()
    assert not copy.exists()


def test_video_without_sound_gives_a_clear_message(tmp_path):
    import subprocess

    silent = tmp_path / "silent.mp4"
    subprocess.run(
        [eng.ensure_ffmpeg(), "-nostdin", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.2",
         "-c:v", "libx264", str(silent)],
        check=True,
    )
    with pytest.raises(RuntimeError) as err:
        eng.load_audio(silent)
    assert str(err.value) == "silent.mp4 contains no audio"


def test_number_keys_mute_and_solo_tracks(window, song, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    stems = {}
    for name in ("vocals", "drums", "bass", "guitar", "piano", "other",
                 "lead vocals", "backing vocals", "kick", "snare"):
        stems[name] = tmp_path / f"{name}.wav"
        sf.write(str(stems[name]), np.zeros((4800, 2), np.float32), 48000)

    window.add_files([song])
    assert window.tracks[0].mute.toolTip() == "Mute original (1)"
    assert window.tracks[0].solo.toolTip() == "Solo original (Shift+1)"
    assert window.tracks[1].path is None

    QTest.keyClick(window, Qt.Key_2)
    QTest.keyClick(window, Qt.Key_2, Qt.ShiftModifier)
    assert not window.tracks[1].mute.isChecked() and not window.tracks[1].solo.isChecked()

    QTest.keyClick(window, Qt.Key_1)
    assert window.tracks[0].mute.isChecked()
    QTest.keyClick(window, Qt.Key_1)
    assert not window.tracks[0].mute.isChecked()

    window.running_indices = [0]
    window._on_done(0, eng.Result(stems=stems, sample_rate=48000, residual_db=-100.0))
    window.running_indices = []
    assert len(window.tracks) == 11

    for i, t in enumerate(window.tracks[:9], 1):
        stem = eng.stem_name(t.name)
        assert t.mute.toolTip() == f"Mute {stem} ({i})"
        assert t.solo.toolTip() == f"Solo {stem} (Shift+{i})"
    for t in window.tracks[9:]:
        stem = eng.stem_name(t.name)
        assert t.mute.toolTip() == f"Mute {stem}"
        assert t.solo.toolTip() == f"Solo {stem}"

    def heard():
        return [n for n, g in window._gains().items() if g]

    QTest.keyClick(window.queue, Qt.Key_2)
    assert window.tracks[1].mute.isChecked() and "vocals" not in heard()
    QTest.keyClick(window.queue, Qt.Key_2)
    assert not window.tracks[1].mute.isChecked() and "vocals" in heard()

    QTest.keyClick(window, Qt.Key_9)
    assert window.tracks[8].mute.isChecked() and "backing vocals" not in heard()
    QTest.keyClick(window, Qt.Key_9)

    QTest.keyClick(window.queue, Qt.Key_3, Qt.ShiftModifier)
    assert window.tracks[2].solo.isChecked() and heard() == ["drums"]
    QTest.keyClick(window, Qt.Key_Exclam, Qt.ShiftModifier)
    assert window.tracks[0].solo.isChecked() and heard() == ["original", "drums"]

    QTest.keyClick(window, Qt.Key_2, Qt.ControlModifier)
    QTest.keyClick(window, Qt.Key_2, Qt.AltModifier)
    assert not window.tracks[1].mute.isChecked()


def test_shift_number_works_across_keyboard_layouts(monkeypatch, window, song, tmp_path):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QGuiApplication, QKeyEvent

    stems = {}
    for name in ("vocals", "drums", "bass", "guitar", "piano", "other", "lead vocals", "backing vocals"):
        stems[name] = tmp_path / f"{name}.wav"
        sf.write(str(stems[name]), np.zeros((4800, 2), np.float32), 48000)

    window.add_files([song])
    window.running_indices = [0]
    window._on_done(0, eng.Result(stems=stems, sample_rate=48000, residual_db=-100.0))
    window.running_indices = []

    def send(key, mods, scan, vk, text):
        window.keyPressEvent(QKeyEvent(QEvent.KeyPress, key, mods, scan, vk, 0, text))

    # German Shift+6 gives '&' (which is Shift+7 on US), Turkish Shift+2 gives '\''
    mac_vk = {2: 0x13, 3: 0x14, 6: 0x16}
    cases = [
        ("win32", "windows", lambda n: (n + 1, 0x30 + n)),
        ("darwin", "cocoa", lambda n: (0, mac_vk[n])),
        ("linux", "xcb", lambda n: (n + 9, 0)),
        ("linux", "wayland", lambda n: (n + 9, 0)),
    ]
    for plat, qt_plat, native in cases:
        monkeypatch.setattr(sys, "platform", plat)
        monkeypatch.setattr(QGuiApplication, "platformName", lambda p=qt_plat: p)

        # German Shift+6 ('&') solos track 6 (index 5), not track 7
        scan, vk = native(6)
        send(Qt.Key_Ampersand, Qt.ShiftModifier, scan, vk, "&")
        assert window.tracks[5].solo.isChecked() and not window.tracks[6].solo.isChecked()
        send(Qt.Key_Ampersand, Qt.ShiftModifier, scan, vk, "&")

        # Turkish Shift+2 ('\'') solos track 2 (index 1)
        scan, vk = native(2)
        send(Qt.Key_Apostrophe, Qt.ShiftModifier, scan, vk, "'")
        assert window.tracks[1].solo.isChecked()
        send(Qt.Key_Apostrophe, Qt.ShiftModifier, scan, vk, "'")

        # French AZERTY unshifted 3 ('"') mutes track 3 (index 2)
        scan, vk = native(3)
        send(Qt.Key_QuoteDbl, Qt.NoModifier, scan, vk, '"')
        assert window.tracks[2].mute.isChecked()
        send(Qt.Key_QuoteDbl, Qt.NoModifier, scan, vk, '"')

        # Non-digit punctuation key (e.g. US '"' key next to Enter) must not toggle track 2
        send(Qt.Key_QuoteDbl, Qt.ShiftModifier, 40, 0xDE, '"')
        assert not window.tracks[1].solo.isChecked()
        assert not window.tracks[2].mute.isChecked()


def test_player_keys_also_work_from_the_song_list(monkeypatch, window, song):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    window.add_files([song])
    wait_for(lambda: window.timeline.length)
    sought = []
    monkeypatch.setattr(window.player, "seek", sought.append)
    for target in (window, window.queue):       # the list has the focus after a click on a song
        for key in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Home):
            sought.clear()
            QTest.keyClick(target, key)
            assert sought == [0.0], (type(target).__name__, key)
        for key in (Qt.Key_L, Qt.Key_C):
            before = window.loop_btn.isChecked()
            QTest.keyClick(target, key)
            assert window.loop_btn.isChecked() != before, (type(target).__name__, key)
            QTest.keyClick(target, key, Qt.ControlModifier)     # copying is not looping
            assert window.loop_btn.isChecked() != before


# -- languages ------------------------------------------------------------------------

@pytest.fixture
def language():
    """Shows the window in a language, and in English again after the test."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from stemsplitter import gui, i18n
    app = QApplication.instance() or QApplication([])
    before = set(app.findChildren(gui.QTranslator))
    yield lambda code: gui.set_language(app, code)
    for t in set(app.findChildren(gui.QTranslator)) - before:
        app.removeTranslator(t)
    i18n.use("en")
    app.setLayoutDirection(Qt.LeftToRight)


def translations():
    from stemsplitter import i18n
    return sorted(set(i18n.available()) - {"en"})


@pytest.mark.parametrize("code", translations())
def test_translations_fit_the_code(code):
    """Missing texts are shown in English, so they don't fail: `python -m stemsplitter.i18n` lists them."""
    import re
    from stemsplitter import i18n
    texts = i18n.read(code)
    assert texts.pop(i18n.NAME)
    for english, text in texts.items():
        assert text.strip(), english
        assert sorted(re.findall(r"{.*?}", text)) == sorted(re.findall(r"{.*?}", english)), english


@pytest.mark.parametrize("system, expected", [
    (["tr-TR", "en-US"], "tr"), (["pt-PT"], "pt_BR"), (["es-419", "en"], "es"), (["zh-Hans-CN"], "zh_CN"),
    (["zh-Hant-HK"], "zh_TW"), (["zh-TW"], "zh_TW"), (["zh"], "zh_CN"), (["en-GB", "tr-TR"], "en"),
    (["xx-XX", "de-AT"], "de"), (["xx"], "en"), ([], "en"),
])
def test_the_system_language_is_used(system, expected):
    from stemsplitter import i18n
    assert i18n.best(system, i18n.available()) == expected


@pytest.mark.parametrize("code", translations())
def test_the_window_works_in_every_language(window, language, song, code):
    from stemsplitter import gui, i18n
    language(code)
    w = gui.MainWindow()
    try:
        assert i18n.language == code and w.go_btn.text() == i18n.tr("Split stems")
        w.preset_cb.setCurrentIndex(w.preset_cb.findData("max6"))
        w.add_files([song])
        assert w._make_job(song, song.parent).quality in eng.QUALITY
        w.songs[0].set("running", "Pass 1/2 - Removing reverb from lead vocals - downloading 312 of 640 MB")
        w.current = w.songs[0]
        w._show_progress()
        assert "312" in w.status.text() and "Removing" not in w.status.text()
    finally:
        w.close()


def test_settings_survive_another_language(window, language):
    from stemsplitter import gui
    window.quality_cb.setCurrentIndex(window.quality_cb.findData("Extreme"))
    window._save_settings()
    language("tr")
    w = gui.MainWindow()
    assert w.quality_cb.currentData() == "Extreme" and w.quality_cb.currentText() != "Extreme"
    w.close()


def test_questions_have_translated_buttons(window, language):
    from PySide6.QtWidgets import QMessageBox
    for code, yes in (("tr", "Evet"), ("hi", "हाँ")):       # Qt has its own texts for the first only
        language(code)
        box = QMessageBox(QMessageBox.Question, "", "", QMessageBox.Yes | QMessageBox.No)
        assert box.button(QMessageBox.Yes).text().replace("&", "") == yes


def test_choosing_a_language_in_the_menu(window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from stemsplitter import gui, i18n
    said = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: said.append(a[2]))
    menu = window.menu_actions[-1].menu()
    next(a for a in menu.actions() if a.text() == "Türkçe").trigger()
    assert len(said) == 1 and "Yeni dil" in said[0]
    assert gui.choose_language(window.settings) == "tr" and i18n.language == "en"      # from the next start on
    window.settings.setValue("language", "gone")
    assert gui.choose_language(window.settings) in i18n.available()


def test_the_command_line_and_the_log_stay_english(language, tmp_path):
    language("tr")
    with pytest.raises(eng.UserError) as e:
        eng.load_audio(tmp_path / "a.wav")
    from stemsplitter import i18n
    assert str(e.value) == "a.wav can't be found. Was it moved or renamed?"
    assert i18n.explain(e.value).startswith("a.wav bulunamadı")


# --------------------------------------------------------------------------------------
# Tempo
# --------------------------------------------------------------------------------------

def chords(names: dict[str, tuple], order: str, seconds: float, bpm: float) -> np.ndarray:
    """A made-up song: a chord per bar of four beats, and a drum hit on every beat."""
    rate, beat = 22050, 60 / bpm
    t = np.arange(int(seconds * rate)) / rate
    bar = (t / (4 * beat)).astype(int) % len(order.split())
    x = np.zeros_like(t)
    for i, chord in enumerate(order.split()):
        for note in names[chord]:
            for overtone in (1, 2, 3):
                pitch = 440 * 2 ** ((note - 69) / 12) * overtone
                x += (bar == i) * np.sin(2 * np.pi * pitch * t) / overtone ** 2
    hit = np.random.default_rng(0).normal(size=len(t)) * np.exp(-(t % beat) * 40)
    return (0.05 * x + 0.3 * hit).astype(np.float32)


CHORDS = {"C": (48, 60, 64, 67), "F": (53, 60, 65, 69), "G": (55, 62, 67, 71), "Am": (57, 60, 64, 69),
          "Dm": (50, 62, 65, 69), "E": (52, 59, 64, 68)}


@pytest.mark.parametrize("order, bpm", [
    ("C F G C", 120), ("Am Dm E Am", 93), ("C F G C", 140),
])
def test_tempo_of_a_made_up_song(tmp_path, order, bpm):
    from stemsplitter import music
    song = tmp_path / "song.wav"
    x = chords(CHORDS, order, 30, bpm)
    sf.write(str(song), np.stack([x, x], axis=1), 22050)
    found = music.analyze(song)
    assert found.tempo == pytest.approx(bpm, rel=0.005)


def test_no_tempo_where_there_is_none(tmp_path):
    from stemsplitter import music
    noise = np.random.default_rng(0).normal(size=22050 * 20) * 0.1
    for name, x in (("noise", noise), ("silent", noise * 0), ("short", noise[:9000]), ("empty", noise[:0])):
        song = tmp_path / f"{name}.wav"
        sf.write(str(song), x, 22050)
        assert music.analyze(song) == music.Music(None), name


def test_of_a_long_file_the_middle_is_used(monkeypatch, tmp_path):
    from stemsplitter import music
    monkeypatch.setattr(music, "LONGEST", 10)
    song = tmp_path / "long.wav"
    sf.write(str(song), np.repeat([0.0, 0.5, 0.0], music.RATE * 10), music.RATE)
    x = music._load(song)
    assert len(x) == music.RATE * 10 and x.min() > 0.49


def test_window_shows_the_tempo(window, tmp_path):
    song, noise = tmp_path / "song.wav", tmp_path / "noise.wav"
    sf.write(str(song), chords(CHORDS, "Am Dm E Am", 20, 120), 22050)
    sf.write(str(noise), np.random.default_rng(0).normal(size=22050 * 10) * 0.1, 22050)
    window.add_files([song, noise])
    wait_for(lambda: not window.analyses.pending and window.songs[0].length)
    assert window.music.tempo == "120 BPM"
    assert window.songs[0].info() == "0:20   120 BPM"
    window.queue.setCurrentRow(1)
    assert window.music.tempo == "– BPM"


def test_the_selected_song_is_measured_before_the_others(window):
    import threading
    from stemsplitter.widgets import Loader
    go, order = threading.Event(), []

    def measure(path):
        go.wait(10)
        order.append(path)
        return path
    loader = Loader(measure, 1, window)
    for name in "abcd":
        loader.request(name)
    wait_for(lambda: len(loader._waiting) == 3)
    loader.request("d", first=True)
    go.set()
    wait_for(lambda: not loader.pending)
    assert order == ["a", "d", "b", "c"]


# -- earlier splits --------------------------------------------------------------------

def test_result_round_trips_through_json(tmp_path):
    stem = tmp_path / "vocals.wav"
    stem.write_bytes(b"x")
    result = eng.Result({"vocals": stem}, {"vocals"}, 44100)
    restored = eng.Result.from_dict(json.loads(json.dumps(result.to_dict())))
    assert restored.stems == {"vocals": stem}
    assert restored.full_stems == {"vocals"}
    assert restored.sample_rate == 44100
    assert np.isnan(restored.residual_db)       # NaN survives as JSON null
    assert not restored.missing
    result.residual_db = np.float32(-60)        # what a real split gives
    assert eng.Result.from_dict(json.loads(json.dumps(result.to_dict()))).residual_db == -60


def test_result_reports_missing_stems(tmp_path):
    result = eng.Result({"vocals": tmp_path / "gone.wav"}, set(), 44100)
    assert result.missing
    assert result.missing_stems == ["vocals"]


@pytest.fixture
def reopen(window):
    """Open the app again with the songs that were split earlier."""
    from stemsplitter.gui import MainWindow
    opened = []

    def reopen():
        w = MainWindow()
        opened.append(w)
        return w
    yield reopen
    for w in opened:
        w.worker = None
        w.close()


def remember(window, folder, *names):
    """Songs with two stems, as if they had been split earlier."""
    from stemsplitter.gui import SongEntry
    x = np.random.default_rng(0).uniform(-0.5, 0.5, (48000 * SECONDS, 2)).astype(np.float32)
    songs = []
    for name in names:
        stems = {s: folder / name / f"{s}.wav" for s in ("vocals", "instrumental")}
        (folder / name).mkdir(parents=True)
        for p in (folder / f"{name}.wav", *stems.values()):
            sf.write(str(p), x, 48000, subtype="FLOAT")
        songs.append(SongEntry(folder / f"{name}.wav", "done", result=eng.Result(stems, set(), 48000, -60.0),
                               folder=folder / name))
    window.songs = songs
    window._save_earlier_splits()
    window.songs = []
    return songs


def test_songs_split_earlier_are_back(monkeypatch, window, song, tmp_path, reopen):
    monkeypatch.setattr(window.engine, "_get_separator", lambda *a: FakeSeparator())
    window._set_out_dir(tmp_path / "stems")
    window.add_files([song])
    window.start()
    wait_for(lambda: window.songs[0].state == "done" and not window.running_indices)
    w = reopen()
    assert [(s.path, s.state, s.folder) for s in w.songs] == [(song, "done", window.songs[0].folder)]
    assert w.songs[0].result.stems == window.songs[0].result.stems
    assert w.shown is w.songs[0] and set(w._loaded) == {"original", *w.songs[0].result.stems}
    wait_for(lambda: w.timeline.length)

    w.remove_finished()
    assert not reopen().songs


def test_earlier_split_plays_without_the_original(window, tmp_path, reopen):
    s, = remember(window, tmp_path, "song")
    s.path.unlink()
    w = reopen()
    assert w.songs[0].state == "done" and set(w._loaded) == {"vocals", "instrumental"}
    wait_for(lambda: w.timeline.length)
    assert w.timeline.length == pytest.approx(SECONDS) and w.songs[0].length == "0:02"
    assert w.tracks[0].note.text() == "Not found" and w.tracks[0].mute.isHidden()


def test_earlier_split_with_missing_stems(monkeypatch, window, tmp_path, reopen):
    from PySide6.QtWidgets import QFileDialog
    s, = remember(window, tmp_path, "song")
    s.result.stems["vocals"].unlink()
    w = reopen()
    assert w.songs[0].state == "unavailable" and set(w._loaded) == {"original", "instrumental"}
    assert [t.note.text() for t in w.tracks if not t.present] == ["Not found"]

    # The stems that are left can still be saved.
    dest = tmp_path / "copies"
    dest.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(dest))
    w.export_all()
    wait_for(lambda: not w._exporting)
    assert [p.name for p in dest.iterdir()] == ["instrumental.wav"]

    # It can be split again, and other songs in the list are left alone.
    w.add_files([tmp_path / "copies" / "instrumental.wav"])
    w.queue.setCurrentRow(0)
    launched = []
    monkeypatch.setattr(w, "_launch", launched.append)
    assert w.go_btn.text() == "Split again"
    w.start()
    assert launched == [[0]]


def test_earlier_split_with_all_stems_missing(window, tmp_path, reopen):
    s, = remember(window, tmp_path, "song")
    for p in s.result.stems.values():
        p.rename(p.with_suffix(".moved"))
    w = reopen()
    assert w.songs[0].state == "unavailable"
    assert not w.export_btn.isEnabled() and not w.open_folder_btn.isEnabled() and w.go_btn.isEnabled()
    for p in s.result.stems.values():           # for example the drive is connected again
        p.with_suffix(".moved").rename(p)
    w.show_song(0)
    assert w.songs[0].state == "done" and w.export_btn.isEnabled()


def test_earlier_splits_keep_their_order_and_survive_a_cancelled_split(window, tmp_path, reopen):
    from PySide6.QtCore import QModelIndex
    remember(window, tmp_path, "a", "b", "c")
    w = reopen()
    w.queue.model().moveRow(QModelIndex(), 2, QModelIndex(), 0)
    assert [s.path.stem for s in reopen().songs] == ["c", "a", "b"]
    w.songs[0].set("waiting", "")               # is split again when the app closes
    w._save_earlier_splits()
    assert [(s.path.stem, s.state) for s in reopen().songs] == [(n, "done") for n in "cab"]


def test_only_the_shown_earlier_split_is_read_at_the_start(window, tmp_path, reopen):
    a, b = remember(window, tmp_path, "a", "b")
    w = reopen()
    wait_for(lambda: not w.overviews.pending)
    assert set(w.overviews.known) == {a.path, *a.result.stems.values()}


def test_new_song_is_selected_after_reopening(window, song, tmp_path, reopen):
    remember(window, tmp_path, "a")
    w = reopen()
    w.add_files([song])
    assert w.shown.path == song and w.go_btn.text() == "Split stems"


@pytest.mark.parametrize("saved", ["{", "3", "[3, {}]", '[{"path": "a.wav", "result": null}]',
                                   '[{"path": "a.wav", "result": {"stems": {}}}]'])
def test_damaged_list_of_earlier_splits(window, reopen, saved):
    window.settings.setValue("earlier_splits", saved)
    assert not reopen().songs


# -- downloaded models --------------------------------------------------------------------

@pytest.fixture
def models(monkeypatch, tmp_path):
    folder = tmp_path / "models"
    monkeypatch.setenv("STEMSPLITTER_MODELS", str(folder))

    def add(**sizes):
        folder.mkdir(exist_ok=True)
        for name, size in sizes.items():
            with open(folder / name, "wb") as f:
                f.truncate(size)            # takes no space on most disks
    add(**{eng.SW_6STEM: 3_000_000, "BS-Roformer-SW.yaml": 1000, "download_checks.json": 5000})
    return SimpleNamespace(folder=folder, add=lambda sizes: add(**sizes),
                           names=lambda: sorted(p.name for p in folder.iterdir()))


def test_downloaded_models_have_all_their_files(models):
    demucs = (eng.DEMUCS_FT, *eng.MODEL_FILES[eng.DEMUCS_FT])
    models.add({name: 1_000_000 for name in demucs})
    models.add({"custom.ckpt": 7, "notes.txt": 9})
    models.add({f"{eng.DRUMSEP_MODEL}.123.partial": 400})       # the app was killed during this download
    models.add({"config_mel_band_roformer_vocals_gabox.yaml": 50})      # its model isn't there
    found = {m.file: m for m in eng.downloaded_models()}
    assert list(found) == [eng.SW_6STEM, eng.DEMUCS_FT, eng.DRUMSEP_MODEL, "custom.ckpt"]
    assert [m.size for m in found.values()] == [3_001_000, 5_000_000, 400, 7]
    found[eng.DEMUCS_FT].delete()
    found[eng.DRUMSEP_MODEL].delete()
    assert models.names() == sorted([eng.SW_6STEM, "BS-Roformer-SW.yaml", "custom.ckpt", "notes.txt",
                                     "download_checks.json", "config_mel_band_roformer_vocals_gabox.yaml"])


def test_every_model_of_the_app_is_known(window):
    from stemsplitter import gui
    used = {eng.SW_6STEM, eng.DEMUCS_FT, *eng.VOCAL_MODELS, eng.KARAOKE_MODEL, eng.DEREVERB_MODEL, eng.DRUMSEP_MODEL}
    assert set(eng.MODEL_FILES) == used
    assert all(all(gui.model_name(file)) for file in used)


def test_model_files_match_the_library():
    """With the real library, where it is installed (not in requirements-dev.txt)."""
    from importlib import resources
    library = pytest.importorskip("audio_separator")
    lists = json.loads((resources.files(library) / "models.json").read_text(encoding="utf-8"))
    configs = {file: config for models in lists.values() for files in models.values() if isinstance(files, dict)
               for file, config in files.items()}
    checked = [file for file in eng.MODEL_FILES if file in configs]
    assert len(checked) >= 7            # the other two are in a list that is downloaded
    for file in checked:
        assert eng.MODEL_FILES[file] == (configs[file],)


def texts_in(widget):
    from PySide6.QtWidgets import QLabel
    return [w.text() for w in widget.findChildren(QLabel) if w.text()]


def test_models_window_lists_and_deletes(monkeypatch, window, models):
    from PySide6.QtWidgets import QMessageBox
    models.add({"custom.ckpt": 1_500_000_000})
    window.show_models()
    w = window.models_window
    assert w.isVisible() and {"BS-RoFormer SW", "3 MB", "custom.ckpt", "1.5 GB", "Total: 1.5 GB"} <= set(texts_in(w))

    asked, released, answer = [], [], QMessageBox.No
    monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(a[2]) or answer)
    monkeypatch.setattr(w, "release", lambda: released.append(models.names()))
    w.rows[0][1].click()
    assert "BS-RoFormer SW" in asked[0] and "3 MB" in asked[0]
    assert eng.SW_6STEM in models.names() and not released
    answer = QMessageBox.Yes
    w.rows[0][1].click()
    assert models.names() == ["custom.ckpt", "download_checks.json"]
    assert eng.SW_6STEM in released[0]          # the loaded model is dropped before its file is deleted
    assert [m.file for m, _ in w.rows] == ["custom.ckpt"]
    w.rows[0][1].click()
    assert not w.rows and any("No models yet" in t for t in texts_in(w))
    w.close()


def test_a_model_that_cannot_be_deleted_stays_listed(monkeypatch, window, models):
    from PySide6.QtWidgets import QMessageBox
    errors = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: errors.append(a[2]))

    def refuse(self, missing_ok=False):
        raise PermissionError(13, "Permission denied", str(self))
    window.show_models()
    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", refuse)
        window.models_window.rows[0][1].click()
    assert "Permission denied" in errors[0]
    assert [m.file for m, _ in window.models_window.rows] == [eng.SW_6STEM]


def test_models_cannot_be_deleted_during_a_split(monkeypatch, window, models, song, tmp_path):
    from PySide6.QtWidgets import QMessageBox
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(a) or QMessageBox.Yes)
    fake = FakeSeparator()
    fake.started = lambda: time.sleep(0.05)
    monkeypatch.setattr(eng.Engine, "_get_separator", lambda *a: fake)
    window._set_out_dir(tmp_path / "stems")
    window.preset_cb.setCurrentIndex(window.preset_cb.findData("sw6"))
    window.add_files([song])
    window.show_models()
    w = window.models_window
    assert w.rows[0][1].isEnabled()
    window.start()
    assert not w.rows[0][1].isEnabled() and "being split" in w.note.text()
    w.delete(w.rows[0][0])
    assert not asked and eng.SW_6STEM in models.names()
    models.add({"custom.ckpt": 7})              # downloaded for this split
    wait_for(lambda: not window.worker)
    assert [b.isEnabled() for _, b in w.rows] == [True, True]


def test_models_window_without_its_folder(monkeypatch, window, tmp_path):
    (tmp_path / "file").write_bytes(b"")
    monkeypatch.setenv("STEMSPLITTER_MODELS", str(tmp_path / "file" / "models"))
    window.show_models()
    assert any("can't be opened" in t for t in texts_in(window.models_window))
