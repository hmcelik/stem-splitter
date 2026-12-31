# Contributing

Thanks for helping out! Bug reports, timings, model suggestions and pull requests are all welcome.

New here? Pick a [good first issue](https://github.com/hmcelik/stem-splitter/labels/good%20first%20issue) and leave a comment so nobody else starts on the same one. For a bigger change, open an issue first so we can agree on the approach before you put time into it.

## Reporting a bug

Use the [bug report form](https://github.com/hmcelik/stem-splitter/issues/new?template=bug_report.yml). The most useful part is the end of the app log:

- Windows: `%LOCALAPPDATA%\StemSplitter\app.log`
- Mac: `~/Library/Application Support/StemSplitter/app.log`

The log starts over each time the app opens, and the previous session's log is kept as `app.previous.log` in the same folder.

## Quick setup

For work on the interface, the command line, audio handling or the docs. It needs Python 3.10 to 3.13 and skips PyTorch and the models. Everything works except separating a song.

Mac or Linux:

```sh
git clone https://github.com/hmcelik/stem-splitter.git
cd stem-splitter
python3 -m venv .venv-dev
source .venv-dev/bin/activate
pip install -r requirements-dev.txt
python -m pytest tests/test_app.py
python app.py
```

If Qt reports a missing library on Ubuntu or Debian, install these:

```sh
sudo apt-get install libegl1 libgl1 libxkbcommon0 libdbus-1-3 libpulse0 libva2 libva-drm2 libva-x11-2 libxrandr2 libxrender1
```

On X11, Qt also needs `libxcb-cursor0`.

On Windows, create the environment with `py -m venv .venv-dev` and activate it with `.venv-dev\Scripts\activate`. The other commands are the same.

The tests use a stand-in for the separation models and finish in seconds. The app shows `Device: unknown` in this setup, which is expected.

## Full setup

For work on the models or the separation itself. This installs PyTorch, which is a few GB on Windows with an NVIDIA GPU.

| | Windows | Mac or Linux |
|---|---|---|
| Install | `setup.bat` | `./setup.sh` |
| Activate | `.venv\Scripts\activate` | `source .venv/bin/activate` |
| Start the app | `python app.py` | `python app.py` |

On Linux, install the [packages listed in the README](README.md#linux) first.

Then try a real separation:

```sh
python tests/smoke_test.py demucs4      # short test clip, downloads a 0.3 GB model once
python -m stemsplitter.engine some_song.wav -p sw6 -q Standard --residual file
```

## How it works

```mermaid
flowchart LR
    A[Song] --> B[Load as 32-bit float<br>and resample to 44.1 kHz]
    B --> C[Main split<br>vocals, drums, bass...]
    C --> D[Extra splits<br>lead/backing, reverb, drum kit]
    D --> E[Back to the original<br>sample rate and level]
    E --> F[Write stems<br>and leftover]
```

The `Engine` class in `stemsplitter/engine.py` runs these steps. The models run through [audio-separator](https://github.com/nomadkaraoke/python-audio-separator), while Stem Splitter handles all reading and writing of audio itself, to keep it lossless.

```
app.py                    entry point (GUI, or the command line with --cli)
stemsplitter/engine.py    separation pipeline, lossless audio I/O, command line
stemsplitter/gui.py       main window (PySide6)
stemsplitter/widgets.py   drawn parts: song list, timeline, tracks, faders, meters
stemsplitter/music.py     estimates the tempo
stemsplitter/player.py    plays the stems in sync
stemsplitter/theme.py     colors, fonts, style sheet
stemsplitter/i18n.py      languages of the window
stemsplitter/languages/   one file with translations per language
setup.bat / run.bat       installer and launcher (Windows)
setup.sh / run.sh         the same for running from source on a Mac or Linux
packaging/                Mac app and .dmg build
tests/                    fast tests and end-to-end smoke test
.github/workflows/        checks and release packaging
```

## Translations

Every language of the window is one file in `stemsplitter/languages/`, with the English text on the left and the translation on the right. You can edit it right on GitHub.

- **Something sounds wrong?** Fix the text on the right and open a pull request. Native speakers are very welcome here.
- **A new language?** Copy one of the files, name it after the language's code (`nl.json`, `vi.json`) and put the language's own name at `_name`. It then shows up in the ••• menu by itself.
- Keep the parts in braces, such as `{n}` or `{file}`, as they are. The app fills them in.
- The names of tracks and settings have little room, so keep them about as short as the English ones.

In the code, put a new text for the window in `tr("...")`. You don't have to translate it: a missing text is shown in English, and `python -m stemsplitter.i18n` lists what is missing. The log, the command line and the names of saved files stay in English.

## Pull requests

1. Fork the repository and create a branch.
2. Make your change. Keep it to one feature or fix, and add a test when behavior changes.
3. Run `python -m pytest tests/test_app.py`.
4. Open the pull request and say what changed and how you tested it. Add a screenshot if it changes the interface.

The checks run the fast tests first, then separate a clip on Windows and with the packaged Mac app. The Mac build takes a while, and checks on a first pull request wait until a maintainer starts them. Changes that only touch Markdown files, `docs/` or the issue forms skip all of this.

A few rules keep the output trustworthy:

- **Audio stays lossless.** No normalisation, float32 internally, original sample rate on output.
- **Stems add up.** With `--residual file`, the final stems plus `residual` must sum back to the input. Stems that were split further, such as `vocals` next to `lead vocals`, are extra copies and don't count.
- **New models go through `audio-separator`,** by filename. Add them to `engine.py` (presets or extra splits) and document them in the README, and check that their license allows it.
- **`audio-separator` is pinned.** If you bump it, check that `_patch_audio_separator()` still works, since it relies on library internals.

By contributing, you agree that your work is released under the [MIT License](LICENSE). Please be kind and patient with each other in issues and reviews.

## Releases

Releases are automatic. Bump `__version__` in `stemsplitter/__init__.py` (e.g. `0.2.0`) in a pull request and merge it to `main`. `.github/workflows/release.yml` then packages `StemSplitter-v0.2.0-windows.zip`, builds and tests `StemSplitter-v0.2.0-macos-arm64.dmg`, and publishes the GitHub release with tag `v0.2.0`. Pushes that don't change the version don't create a release.
