<p align="center">
  <img src="packaging/icon.png" width="128" alt="Stem Splitter icon">
</p>

<h1 align="center">Stem Splitter</h1>

<p align="center">
  Split any song into vocals, drums, bass, guitar, piano and more.<br>
  Free, open source, and it runs on your own Mac or Windows PC.
</p>

<p align="center">
  <a href="https://github.com/hmcelik/stem-splitter/releases/latest"><img src="https://img.shields.io/github/v/release/hmcelik/stem-splitter?label=release" alt="Latest release"></a>
  <a href="https://github.com/hmcelik/stem-splitter/releases"><img src="https://img.shields.io/github/downloads/hmcelik/stem-splitter/total" alt="Downloads"></a>
  <a href="https://github.com/hmcelik/stem-splitter/actions/workflows/ci.yml"><img src="https://github.com/hmcelik/stem-splitter/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#download"><b>Download</b></a> ·
  <a href="#separation-modes">Modes</a> ·
  <a href="#speed-and-settings">Speed</a> ·
  <a href="#troubleshooting">Troubleshooting</a> ·
  <a href="#contributing">Contributing</a> ·
  <a href="https://github.com/hmcelik/stem-splitter/wiki">Wiki</a> ·
  <a href="https://github.com/hmcelik/stem-splitter/discussions">Discussions</a>
</p>

<p align="center">
  <img src="docs/demo.gif" width="900" alt="Stem Splitter in use: a song is dropped into the window and split into vocals, drums, bass, guitar, piano and other. Then the vocals are soloed, muted for an instrumental, and the drums are dragged out to a DAW.">
  <br>
  <sub>Song in the demo: "The Dreamers" by <a href="https://www.joshwoodward.com/">Josh Woodward</a>, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></sub>
</p>

<p align="center">
  If it's useful to you, a star at the top of this page helps other musicians find it.<br>
  Know someone who makes music? Send them the link.
</p>

- **Up to 13 stems.** Six main stems, plus optional splits into lead and backing vocals, dry vocal and reverb, and the separate drums of the kit.
- **Private.** Songs are processed on your computer and never uploaded. No account and no limits. Once a day the app asks GitHub whether a new version is out, and you can turn that off in the menu.
- **Made for production.** Stems are lossless 32-bit float at the song's own sample rate and level, so with the leftover kept they add back up to the mix being separated.
- **Strong open models.** BS-RoFormer, Mel-RoFormer, MDX23C and HTDemucs, with a choice of vocal model.
- **Listen before you export.** All stems play in sync, with mute, solo, levels, meters and a loop.
- **Reopen earlier splits.** Songs you split earlier are back in the list when you reopen the app, ready to play and export.
- **Into your DAW.** Drag a finished stem straight from the app into your project.

## Download

### Mac

1. Download **`StemSplitter-vX.Y.Z-macos-arm64.dmg`** from the [latest release](https://github.com/hmcelik/stem-splitter/releases/latest).
2. Open it and drag **Stem Splitter** into **Applications**.
3. Open the app.

Everything is included, so there's nothing else to install. Separation runs on the Mac's own GPU. Each separation model downloads the first time it's used (0.2–0.9 GB each).

**Requirements:** a Mac with Apple Silicon (M1 or later) and macOS 14 or later. Intel Macs aren't supported, because PyTorch no longer supports them.

### Windows

1. Download **`StemSplitter-vX.Y.Z-windows.zip`** from the [latest release](https://github.com/hmcelik/stem-splitter/releases/latest).
2. Extract it anywhere, for example `D:\StemSplitter`.
3. Double-click **`run.bat`**.

The first start installs everything automatically: Python if it's missing, then PyTorch (the GPU build if you have an NVIDIA card) and the other packages. That's about 3–4 GB and takes a while, but only happens once. Each separation model downloads the first time it's used (0.2–0.9 GB each).

**Requirements:** Windows 10/11 64-bit. An **NVIDIA GPU** is strongly recommended. It works on CPU, but slowly.

On Linux, [run it from source](#linux).

> Why not a single `.exe` on Windows? The GPU build of PyTorch alone is larger than GitHub's 2 GB limit per release file. The installer approach also keeps the download small and lets anyone edit the code.

## Features

- Drag songs (WAV, FLAC, MP3, M4A, AIFF, OGG…), videos (MP4, MOV, MKV, WebM) or whole folders, subfolders included, into a queue. The status bar reports skipped items and drops without audio.
- **Listen to all stems together**, in sync on a timeline: mute, solo, a level fader and a meter per track, zoom, loop, and the original song to compare with.
- **Tempo** of every song, estimated from its sound.
- **Drag a track's name straight into your DAW**, or right-click it for **Save as…** (WAV 32f / WAV 24 / FLAC 24 / MP3). **Export ▸ All stems as** saves all of them in another format at once, such as MP3 or 24-bit WAV. Copying or saving all stems asks once before replacing any files.
- **Export the mix** as one file (WAV, FLAC or MP3) with the current mute, solo and levels, for example a karaoke version or a drumless practice track.
- Batch processing in the background with live progress. **Drag waiting songs into another order** at any time, or move them with Alt+↑ and Alt+↓ (Option on a Mac).
- Settings are remembered between sessions.
- **In your language.** The window follows the language of your computer, and you can pick another one in the ••• menu: English, Español, Português, Français, Deutsch, Italiano, Polski, Türkçe, Русский, Українська, العربية, हिन्दी, Bahasa Indonesia, 日本語, 한국어, 简体中文 or 繁體中文. [Fixing or adding a translation](CONTRIBUTING.md#translations) needs no programming.
- Command-line mode for scripting.

## Separation modes

| Mode | Models | Stems |
|---|---|---|
| **6 stems, maximum** (default) | dedicated vocal RoFormer → BS-RoFormer SW on the instrumental | vocals, drums, bass, guitar, piano, other |
| 6 stems, faster | BS-RoFormer SW (one pass, about 2× faster) | same six |
| 4 stems, Demucs | Demucs v4 fine-tuned (lower VRAM) | vocals, drums, bass, other |
| Vocals / instrumental | vocal RoFormer | vocals, instrumental |

The vocal model is selectable: BS-RoFormer 1297, BS-RoFormer Resurrection, Mel-RoFormer becruily, or Mel-RoFormer FV4.

### Extra splits (optional, any mode)

| Option | Splits | Into |
|---|---|---|
| Lead / backing vocals | vocals | `lead vocals`, `backing vocals` |
| Dry vocal + reverb | lead vocals (or vocals) | `… dry`, `… reverb` |
| Drum kit | drums | `kick`, `snare`, `toms`, `hi-hat`, `ride`, `crash` |

With everything on you get up to 13 stems. **Also keep the full stems** writes the original `vocals` / `drums` too. Kick and snare separate cleanly; cymbals bleed into each other more. Strings, brass/wind and synths have no public models yet, so they stay in `other`.

## Output quality

- **No normalisation.** Stems keep their real level relative to the song: faders at 0 dB rebuild the mix.
- **Original sample rate.** The models run at 44.1 kHz; stems are resampled back with SoX VHQ.
- **32-bit float by default.** No clipping, no dither.
- **Leftover.** What the models don't assign to any stem can be discarded, saved as a `residual` stem, or added to `other`. With either of the last two, the stems null against the mix being separated (tested to −150 dBFS).
- **Surround input.** Four-, six- and eight-channel files are downmixed assuming the usual quad, 5.1 and 7.1 channel order. Center and surround channels are mixed at −3 dB; LFE is omitted. Other multichannel layouts are not detected. Stems and leftover reconstruct the stereo downmix, not the original multichannel file.

## Speed and settings

The window remembers its size, position and maximized state between sessions.

Speed depends mostly on the GPU, and especially on its **graphics memory (VRAM)**. When a model doesn't fit, Windows spills it into system RAM, which is many times slower. On a Mac the GPU shares the Mac's memory, so close other big apps if you have 8 or 16 GB.

| Setting | Options | Effect |
|---|---|---|
| **Precision** | Full (FP32) / Fast (FP16) | FP16 uses about half the VRAM and is usually faster on NVIDIA and Apple GPUs, with a difference that's very hard to hear. Default for NVIDIA cards with ≤ 8 GB and Macs with ≤ 16 GB. |
| **Quality** | Fast / Standard / High / Extreme | Overlap between processing windows: 2 / 4 / 8 / 16. Each step doubles the time. |
| **Mode** | *6 stems, maximum* or *6 stems, faster* | *Faster* skips the separate vocal pass. |
| **Extra splits** | on / off | Each one adds a pass. |

Closing the window during a batch asks for confirmation. Choose **No** to keep the current split and queued songs running.

Reference: an **RTX A1000 Laptop GPU (4 GB)** with an i7-13700H and 16 GB RAM processed a 4:35 song in *Maximum quality*, *Standard*, FP32, with all three extra splits, in about **24 minutes** (vocals 8:44, 6 stems 4:47, lead/backing 5:36, de-reverb 3:49, drum kit 1:12). On cards with 4–6 GB, use FP16. Measured numbers from other GPUs and Macs are welcome in a [speed report](https://github.com/hmcelik/stem-splitter/issues/new?template=speed_report.yml).

## Run from source

### Mac

```sh
git clone https://github.com/hmcelik/stem-splitter.git
cd stem-splitter
./setup.sh
./run.sh
```

`./packaging/build_macos.sh` builds the `.app` and `.dmg` into `dist/`.

### Linux

There's no ready-made download for Linux yet, but it runs from source. One of the packages is compiled during setup, which needs a C compiler and the Python headers.

Fedora:

```sh
sudo dnf install python3.12-devel gcc
```

Ubuntu 24.04:

```sh
sudo apt-get install python3.12-venv python3.12-dev gcc
```

Then the same as on a Mac:

```sh
git clone https://github.com/hmcelik/stem-splitter.git
cd stem-splitter
./setup.sh
./run.sh
```

If you use another Python version (3.10 to 3.13), install the packages for that one. If Qt reports a missing library, see [the list in CONTRIBUTING.md](CONTRIBUTING.md#quick-setup).

NVIDIA GPUs are used automatically. The bottom left corner of the window shows what the app runs on, for example `CUDA - NVIDIA GeForce RTX 3060 (12 GB)`, or `CPU` when it found no usable GPU. `./setup.sh` prints the same at the end. Messages and errors are printed in the terminal, and models are stored in `~/.local/share/StemSplitter/models`.

### Windows

```bat
git clone https://github.com/hmcelik/stem-splitter.git
cd stem-splitter
setup.bat
run.bat
```

`setup.bat` creates `.venv`, installs the requirements, and puts the CUDA build of PyTorch in last so nothing replaces it. Use `run_debug.bat` to see console output. The app also logs to `%LOCALAPPDATA%\StemSplitter\app.log` (on a Mac: `~/Library/Application Support/StemSplitter/app.log`).

### Command line

```bat
.venv\Scripts\activate
python -m stemsplitter.engine "C:\Music\song.flac" -p max6 -q High --residual file -o "D:\Stems"
python -m stemsplitter.engine "C:\Music\album\*.flac" -p sw6 --split-vocals --split-drums --dereverb
```

Passing a folder includes its subfolders, with songs in each folder picked by name before descending. Subfolders named `stems` and the specified `--output` folder are excluded from the search.

The precision is picked for your GPU, as in the window (see [Output quality](#output-quality)). `--fp16` or `--fp32` sets it yourself.

On a Mac, the installed app has the same command line:

```sh
"/Applications/Stem Splitter.app/Contents/MacOS/Stem Splitter" --cli ~/Music/song.flac -p max6 -o ~/Music/Stems
```

## Troubleshooting

The [wiki](https://github.com/hmcelik/stem-splitter/wiki) has a full guide and more answers. Still stuck? Ask in [Discussions](https://github.com/hmcelik/stem-splitter/discussions).

- **Mac: the split fails or gives odd results on the GPU:** start the app from Terminal with `STEMSPLITTER_DEVICE=cpu "/Applications/Stem Splitter.app/Contents/MacOS/Stem Splitter"` to use the CPU, and open an issue with your Mac model.
- **`Device: CPU` despite an NVIDIA GPU:** update the GPU driver and run `setup.bat` again.
- **`No module named …`:** run `setup.bat` again. It only installs what's missing.
- **GPU out of memory:** switch **Precision** to FP16 and close other GPU-heavy apps (browsers and games use VRAM too).
- **Very slow on an NVIDIA GPU:** the same helps here, and so does *Fast* or *Standard* quality.
- **AMD / Intel GPU on Windows:** these aren't used, and songs are split on the CPU. The models this app uses don't run on them through DirectML, so installing `torch-directml` doesn't help.
- **Model download fails:** check access to github.com and huggingface.co. Models are stored in `%LOCALAPPDATA%\StemSplitter\models` on Windows and `~/Library/Application Support/StemSplitter/models` on a Mac.
- **Models take up too much space:** **••• > Downloaded models…** shows their sizes and deletes the ones you don't need. A deleted model is downloaded again when it's needed.

## Contributing

Help is welcome, and you don't need a powerful GPU or a full install for most of it:

- **Ask or share.** Questions, ideas and things you made with your stems go in [Discussions](https://github.com/hmcelik/stem-splitter/discussions).
- **Share your timings.** [Tell us how fast it runs](https://github.com/hmcelik/stem-splitter/issues/new?template=speed_report.yml) on your GPU or Mac.
- **Report a bug or suggest a feature or model** in the [issues](https://github.com/hmcelik/stem-splitter/issues/new/choose).
- **Write code.** The [good first issues](https://github.com/hmcelik/stem-splitter/labels/good%20first%20issue) are small and self-contained. The interface and the tests run without PyTorch or any model download, so [setup](CONTRIBUTING.md#quick-setup) takes a few minutes.

## Credits and licenses

- Code: [MIT License](LICENSE).
- Separation runs on [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) (MIT) and the [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) model ecosystem.
- The Mac app includes FFmpeg (GPL) as a separate program and Qt (LGPL). Their licenses, and those of the Python packages it contains, are inside the app: right-click it, choose **Show Package Contents** and open `Contents/Resources/THIRD_PARTY_LICENSES.txt`.
- **Model weights are not included in this repository.** They're downloaded at runtime from their authors' releases, and each model has its own license, set by its authors (viperx, jarredou, aufr33, becruily, frazer, unwa, anvuew, Gabox, the Demucs authors, and others). Check a model's license before using its output commercially.
- Separating a song doesn't change who owns it. Only distribute stems of music you have the rights to.
