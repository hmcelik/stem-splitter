# Contributing

Thanks for helping out! Bug reports, model suggestions and pull requests are all welcome.

## Reporting a bug

Open an issue and include:
- what you did, and what happened instead
- the end of `%LOCALAPPDATA%\StemSplitter\app.log`, (on a Mac: `~/Library/Application Support/StemSplitter/app.log`)
- your GPU and Windows version, or your Mac model and macOS version

## Development setup

```bat
git clone https://github.com/hmcelik/stem-splitter.git
cd stem-splitter
setup.bat
.venv\Scripts\activate
python app.py
```

On a Mac, use `./setup.sh`, `source .venv/bin/activate` and `python app.py`.

Run the tests before you open a pull request:

```sh
pip install pytest
python -m pytest tests/test_app.py      # fast, no downloads
python tests/smoke_test.py demucs4      # separates a clip, downloads a 0.3 GB model once
```

The engine can be tested without the GUI:

```bat
python -m stemsplitter.engine some_song.wav -p sw6 -q Standard --residual file
```

With `--residual file`, the leaf stems plus `residual` must sum back to the input exactly. Please keep that property when you change the pipeline.

## Guidelines

- Keep audio handling lossless: no normalisation, float32 internally, original sample rate on output.
- New models go through `audio-separator`, by filename. Add them to `engine.py` (presets or extra splits) and document them in the README.
- `audio-separator` is pinned. If you bump it, check that `_patch_audio_separator()` still works, since it relies on library internals.
- Keep pull requests focused, one feature or fix each.

## Releases

Releases are automatic. Bump `__version__` in `stemsplitter/__init__.py` (e.g. `0.2.0`) and push to `main`. `.github/workflows/release.yml` then packages `StemSplitter-v0.2.0-windows.zip`, builds and tests `StemSplitter-v0.2.0-macos-arm64.dmg`, and publishes the GitHub release with tag `v0.2.0`. Pushes that don't change the version don't create a release.
