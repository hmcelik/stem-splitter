"""
Stem separation engine.

Wraps `audio-separator` (UVR model zoo) but takes over all audio I/O so that:
  * no peak normalisation is applied to the mix or the stems (stems keep their
    true level relative to the original song and can be summed back),
  * stems are written at the ORIGINAL sample rate of the song (models run at
    44.1 kHz internally; we resample back with SoX VHQ),
  * output can be 32-bit float WAV (no clipping, no dither), 24-bit WAV or 24-bit FLAC.
"""
from __future__ import annotations

import ctypes
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
import zlib
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable, Iterator

import numpy as np
import soundfile as sf
import soxr

from . import i18n
from .i18n import N_, UserError, tr

log = logging.getLogger("stemsplitter")

MODEL_SR = 44100

IS_MAC = sys.platform == "darwin"
IS_WINDOWS = os.name == "nt"

# Apple GPUs: let the rare operation Metal doesn't implement run on the CPU instead of failing.
# Has to be set before PyTorch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------

def app_data_dir() -> Path:
    if IS_MAC:
        base = Path.home() / "Library" / "Application Support"
    else:
        base = os.environ.get("LOCALAPPDATA") or os.path.join(Path.home(), ".local", "share")
    p = Path(base) / "StemSplitter"
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_dir() -> Path:
    p = Path(os.environ.get("STEMSPLITTER_MODELS", app_data_dir() / "models"))
    p.mkdir(parents=True, exist_ok=True)
    return p


_ffmpeg_lock = threading.Lock()


def ensure_ffmpeg() -> str:
    """audio-separator requires an `ffmpeg` executable on PATH. If none is installed,
    use the binary shipped with the imageio-ffmpeg wheel."""
    with _ffmpeg_lock:      # the window decodes previews while the engine runs
        return _find_ffmpeg()


def _find_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("ffmpeg not found. Install it or run "
                           "`pip install imageio-ffmpeg`.") from e
    src = Path(imageio_ffmpeg.get_ffmpeg_exe())
    bin_dir = app_data_dir() / "bin"
    bin_dir.mkdir(exist_ok=True)
    dst = bin_dir / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if not dst.exists():
        shutil.copy2(src, dst)
        if os.name != "nt":
            dst.chmod(0o755)
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
    return str(dst)


# --------------------------------------------------------------------------------------
# Models / presets
# --------------------------------------------------------------------------------------

SW_6STEM = "BS-Roformer-SW.ckpt"                # vocals, drums, bass, guitar, piano, other
DEMUCS_FT = "htdemucs_ft.yaml"                  # vocals, drums, bass, other

# Dedicated vocal models usable in "Maximum quality" mode (filename -> label)
VOCAL_MODELS: dict[str, str] = {
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt": N_("BS-RoFormer 1297 (viperx) - best SDR, clean"),
    "bs_roformer_vocals_resurrection_unwa.ckpt": "BS-RoFormer Resurrection (unwa)",
    "mel_band_roformer_vocals_becruily.ckpt": N_("Mel-RoFormer Vocals (becruily) - fuller sound"),
    "mel_band_roformer_vocals_fv4_gabox.ckpt": "Mel-RoFormer Vocals FV4 (Gabox)",
}
DEFAULT_VOCAL_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"

# Second-stage models that split an existing stem further
KARAOKE_MODEL = "bs_roformer_karaoke_frazer_becruily.ckpt"           # vocals -> lead / backing
DEREVERB_MODEL = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"  # vocal -> dry / reverb
DRUMSEP_MODEL = "MDX23C-DrumSep-aufr33-jarredou.ckpt"                 # drums -> kit pieces
DRUM_PIECES = {"kick": "kick", "snare": "snare", "toms": "toms", "hh": "hi-hat",
               "ride": "ride", "crash": "crash"}

# What each model's download consists of besides the file it is named after, as in audio-separator's lists.
MODEL_FILES: dict[str, tuple[str, ...]] = {
    SW_6STEM: ("BS-Roformer-SW.yaml",),
    DEMUCS_FT: ("f7e0c4bc-ba3fe64a.th", "d12395a8-e57c48e6.th", "92cfc3b6-ef3bcb9c.th", "04573f0d-f3cf25b2.th"),
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt": ("model_bs_roformer_ep_317_sdr_12.9755.yaml",),
    "bs_roformer_vocals_resurrection_unwa.ckpt": ("config_bs_roformer_vocals_resurrection_unwa.yaml",),
    "mel_band_roformer_vocals_becruily.ckpt": ("config_mel_band_roformer_vocals_becruily.yaml",),
    "mel_band_roformer_vocals_fv4_gabox.ckpt": ("config_mel_band_roformer_vocals_gabox.yaml",),
    KARAOKE_MODEL: ("config_bs_roformer_karaoke_frazer_becruily.yaml",),
    DEREVERB_MODEL: ("dereverb_mel_band_roformer_anvuew.yaml",),
    DRUMSEP_MODEL: ("config_drumsep_mdx23c.yaml",),
}
MODEL_EXTENSIONS = {".ckpt", ".pth", ".th", ".pt", ".onnx", ".safetensors"}


@dataclass(frozen=True)
class DownloadedModel:
    file: str                   # what the model is loaded by
    paths: tuple[Path, ...]     # all its files, also of a download that broke off
    size: int                   # bytes

    def delete(self):
        """The next split that needs the model downloads it again."""
        for p in self.paths:
            p.unlink(missing_ok=True)


def downloaded_models() -> list[DownloadedModel]:
    """The models on this computer: the app's own first, then others, such as from --vocal-model."""
    sizes = {p: p.stat().st_size for p in models_dir().iterdir() if p.is_file()}
    groups: dict[str, list[Path]] = {file: [] for file in MODEL_FILES}
    owner = {name: file for file, others in MODEL_FILES.items() for name in (file, *others)}
    for p in sorted(sizes):
        name = re.sub(r"\.\d+\.partial$", "", p.name)      # left behind when the app was killed
        if name in owner:
            groups[owner[name]].append(p)
        elif Path(name).suffix.lower() in MODEL_EXTENSIONS:
            groups.setdefault(name, []).append(p)
    # A small config file alone is no model.
    return [DownloadedModel(file, tuple(paths), sum(sizes[p] for p in paths)) for file, paths in groups.items()
            if any(not re.search(r"\.yaml(\.\d+\.partial)?$", p.name) for p in paths)]


# Names of the stems for the window. In the files' names they stay English.
STEM_NAMES = (
    N_("Vocals"), N_("Drums"), N_("Bass"), N_("Guitar"), N_("Piano"), N_("Other"), N_("Instrumental"),
    N_("Lead vocals"), N_("Backing vocals"), N_("Vocals dry"), N_("Vocals reverb"), N_("Lead vocals dry"),
    N_("Lead vocals reverb"), N_("Kick"), N_("Snare"), N_("Toms"), N_("Hi-hat"), N_("Ride"), N_("Crash"),
    N_("Residual"), N_("Original"), N_("Mix"),
)


def stem_name(name: str) -> str:
    """The name of a stem inside a sentence, in the window's language."""
    return name if i18n.language == "en" else tr(name[:1].upper() + name[1:])


@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    description: str
    stems: tuple[str, ...]


PRESETS: dict[str, Preset] = {p.key: p for p in [
    Preset("max6", "6 stems - Maximum quality",
           N_("Dedicated vocal model first, then BS-RoFormer SW on the instrumental. Slowest, best."),
           ("vocals", "drums", "bass", "guitar", "piano", "other")),
    Preset("sw6", "6 stems - BS-RoFormer SW",
           N_("Single pass, one model for all six stems. Great quality, ~2x faster than Maximum."),
           ("vocals", "drums", "bass", "guitar", "piano", "other")),
    Preset("demucs4", "4 stems - HTDemucs FT",
           N_("Classic Demucs fine-tuned. Lower VRAM, works OK on CPU."),
           ("vocals", "drums", "bass", "other")),
    Preset("vox2", "2 stems - Vocals / Instrumental",
           N_("Vocal model only; instrumental is the exact remainder (mix - vocals)."),
           ("vocals", "instrumental")),
]}

QUALITY = {
    # label: (roformer overlap, demucs shifts)
    N_("Fast"): (2, 1),
    N_("Standard"): (4, 1),
    N_("High"): (8, 2),
    N_("Extreme"): (16, 5),
}

PRECISIONS = {
    # label: key
    N_("Full (FP32)"): "fp32",
    N_("Fast (FP16)"): "fp16",
}

# Models that are not RoFormers: native FP16 is not supported for them in audio-separator,
# so in FP16 mode they run with mixed precision (autocast) on NVIDIA GPUs, and in FP32 on Apple GPUs.
NON_ROFORMER_MODELS = {DEMUCS_FT, DRUMSEP_MODEL}

OUTPUT_FORMATS = {
    "WAV 32-bit float": ("wav", "FLOAT"),
    "WAV 24-bit": ("wav", "PCM_24"),
    "FLAC 24-bit": ("flac", "PCM_24"),
    "WAV 16-bit": ("wav", "PCM_16"),
}

# Saved copies can be MP3 as well. Stems aren't split to it: they'd no longer add up to the song.
MP3 = "MP3 320 kbit/s"
SAVE_FORMATS = {**OUTPUT_FORMATS, MP3: ("mp3", "MPEG_LAYER_III")}
MP3_RATES = (32000, 44100, 48000)       # the ones that MP3 can use at 320 kbit/s

AUDIO_EXT = {
    ".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".aif", ".aiff", ".wma", ".alac",
    ".mp4", ".mov", ".mkv", ".webm",
}

_AUDIO_EXTENSIONS = {
    ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".aiff", ".aif", ".wma",
    *(f".{e}" for e, _ in SAVE_FORMATS.values()),
}


def _is_hidden(path: Path) -> bool:
    """A dot name, or the Hidden attribute on Windows."""
    attributes = getattr(path.lstat(), "st_file_attributes", 0)
    return path.name.startswith(".") or bool(attributes & stat.FILE_ATTRIBUTE_HIDDEN)


def folder_audio(folder: Path, seen: set[Path], *, skip_stems: bool = False) -> list[Path]:
    """The songs in a folder, then those in each of its subfolders, by name.
    The CLI skips default output folders in addition to the paths in seen."""
    real = folder.resolve()
    if real in seen:        # reached a second time through a link or junction
        return []
    seen.add(real)
    songs, subfolders = [], []
    for p in sorted(folder.iterdir()):
        try:
            if p.is_dir():
                # A link back to this folder or one above it would lead round in circles.
                target = p.resolve()
                if skip_stems and (p.name.lower() == "stems" or target.name.lower() == "stems"):
                    continue
                if not _is_hidden(p) and not real.is_relative_to(target):
                    subfolders.append(p)
            elif p.suffix.lower() in AUDIO_EXT and p.is_file():
                songs.append(p)
        except OSError:
            continue
    for sub in subfolders:
        try:
            songs += folder_audio(sub, seen, skip_stems=skip_stems)
        except OSError:     # one unreadable subfolder doesn't lose the rest
            continue
    return songs


@dataclass
class Job:
    input_path: Path
    output_dir: Path
    preset: str = "max6"
    vocal_model: str = DEFAULT_VOCAL_MODEL
    quality: str = "High"
    output_format: str = "WAV 32-bit float"
    residual: str = "none"          # "none" | "file" | "other"  (what to do with mix - sum(stems))
    precision: str = "fp32"         # "fp32" | "fp16" (fp16 only applies on NVIDIA and Apple GPUs)
    # extra splits
    split_vocals: bool = False      # vocals -> lead vocals + backing vocals
    dereverb: bool = False          # lead vocals (or vocals) -> dry + reverb
    split_drums: bool = False       # drums -> kick, snare, toms, hi-hat, ride, crash
    keep_full: bool = True          # also write the stems that were split further


@dataclass
class Result:
    stems: dict[str, Path] = field(default_factory=dict)
    full_stems: set[str] = field(default_factory=set)   # names in `stems` that were split further
    sample_rate: int = 0
    residual_db: float = float("nan")   # level of (mix - sum of stems) relative to mix, dB
    clipped: list[str] = field(default_factory=list)   # stems clipped by the chosen format

    @property
    def missing_stems(self) -> list[str]:
        return [name for name, path in self.stems.items() if not Path(path).is_file()]

    @property
    def missing(self) -> bool:
        return bool(self.missing_stems)

    def to_dict(self) -> dict:
        return {
            "stems": {name: str(path) for name, path in self.stems.items()},
            "full_stems": sorted(self.full_stems),
            "sample_rate": self.sample_rate,
            "residual_db": None if self.residual_db != self.residual_db else float(self.residual_db),
            "clipped": list(self.clipped),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Result":
        residual = data.get("residual_db")
        return cls(
            stems={name: Path(path) for name, path in data.get("stems", {}).items()},
            full_stems=set(data.get("full_stems", [])),
            sample_rate=int(data.get("sample_rate", 0)),
            residual_db=float("nan") if residual is None else float(residual),
            clipped=list(data.get("clipped", [])),
        )


class Cancelled(Exception):
    pass


def expected_stems(job: Job) -> tuple[list[str], set[str]]:
    """The stems `Engine.run` will write for this job, in order, and which of them are full
    stems that are also split into the ones after them."""
    names = list(PRESETS[job.preset].stems)
    full: set[str] = set()

    def split(key, children):
        i = names.index(key)
        names[i:i + 1] = ([key] if job.keep_full else []) + children
        if job.keep_full:
            full.add(key)

    if job.split_vocals and "vocals" in names:
        split("vocals", ["lead vocals", "backing vocals"])
    if job.dereverb:
        key = "lead vocals" if "lead vocals" in names else "vocals"
        split(key, [f"{key} dry", f"{key} reverb"])
    if job.split_drums and "drums" in names:
        split("drums", list(DRUM_PIECES.values()))
    if job.residual == "file":
        names.append("residual")
    return names, full


# Room in the names that contain the song's name: " - lead vocals reverb.flac" is the longest ending.
# The stems are first written to a folder inside theirs, see replacing_files().
_ENDING, _TEMP_FOLDERS, _NUMBER = 32, 14, 5
MAX_NAME = 255


def _max_path() -> int:
    """How long a whole path can be: 259 characters on Windows, unless long paths are turned on."""
    if IS_WINDOWS:
        with suppress(AttributeError, OSError):
            long_paths = ctypes.windll.ntdll.RtlAreLongPathsEnabled
            long_paths.restype = ctypes.c_ubyte
            return 32767 if long_paths() else 259
        return 259
    return 1023


def _length(text: str) -> int:
    """The length as the system counts it: UTF-16 units on Windows, bytes elsewhere."""
    return len(text.encode("utf-16-le", "surrogatepass")) // 2 if IS_WINDOWS else len(os.fsencode(text))


def _shorten(name: str, limit: int) -> str:
    """Cut a name that is too long. A code made from the whole name keeps two songs apart that
    start with the same words."""
    if _length(name) <= limit:
        return name
    code = f" {zlib.crc32(name.encode('utf-8', 'surrogatepass')):08x}"
    while name and _length(name) + len(code) > limit:
        name = name[:-1]
    return name.rstrip(" .") + code


def _name_in_stems(job: Job) -> str:
    """The song's name as the names of its stems start with it."""
    room = _max_path() - _length(os.path.abspath(job.output_dir)) - 1 - _TEMP_FOLDERS
    return _shorten(job.input_path.stem, min(MAX_NAME, room) - _ENDING)


def stem_path(job: Job, name: str) -> Path:
    return output_path(job.output_dir / f"{_name_in_stems(job)} - {name}", job.output_format)


def would_mix_stems(job: Job) -> bool:
    """True when the job's folder has stems of this song that the job wouldn't replace, because
    they were split with other options. They would stay there next to the new ones."""
    new = {stem_path(job, name).name.lower() for name in expected_stems(job)[0]}
    endings = tuple(f".{ext}" for ext, _ in OUTPUT_FORMATS.values())
    start = f"{_name_in_stems(job)} - ".lower()
    try:
        names = [p.name.lower() for p in job.output_dir.iterdir()]
    except OSError:                 # not there yet, or no folder: found out when writing
        return False
    return any(n.startswith(start) and n.endswith(endings) and n not in new for n in names)


def folder_name(song: Path, parent: Path, in_use: Callable[[str], bool]) -> str:
    """A name for the folder in `parent` with this song's stems, numbered when the plain one is in use."""
    # The song's name is in the path twice: in the folder's name, and in those of the stems in it.
    room = _max_path() - _length(os.path.abspath(parent)) - 2 - _TEMP_FOLDERS - _ENDING - _NUMBER
    plain = _shorten(song.stem, min(MAX_NAME - _ENDING, room // 2))
    name, n = plain, 2
    while in_use(name):
        name, n = f"{plain} ({n})", n + 1
    return name


# --------------------------------------------------------------------------------------
# Audio helpers
# --------------------------------------------------------------------------------------

def load_audio(path: Path) -> tuple[np.ndarray, int]:
    """Return float32 array [channels, samples] at native sample rate."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return np.ascontiguousarray(data.T), sr
    except Exception:
        pass
    if not path.is_file():
        raise UserError("{file} can't be found. Was it moved or renamed?", file=path.name)
    # Fallback: decode anything (mp3/m4a/aac/ogg/...) with ffmpeg to float WAV.
    ffmpeg = ensure_ffmpeg()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "decoded.wav"
        cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
               "-i", str(path), "-vn", "-c:a", "pcm_f32le", str(tmp)]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        # ffmpeg writes UTF-8. The Windows code page can't read some letters of file names in it.
        r = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", creationflags=flags)
        if r.returncode != 0:
            log.warning("ffmpeg could not decode %s: %s", path.name, r.stderr.strip())
            if "does not contain any stream" in r.stderr:
                raise UserError("{file} contains no audio", file=path.name)
            raise UserError("{file} can't be read. It may be damaged or not an audio file.", file=path.name)
        data, sr = sf.read(str(tmp), dtype="float32", always_2d=True)
    return np.ascontiguousarray(data.T), sr


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    y = soxr.resample(x.T, sr_in, sr_out, quality="VHQ")
    return np.ascontiguousarray(y.T.astype(np.float32))


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    if x.shape[1] == n:
        return x
    if x.shape[1] > n:
        return x[:, :n]
    return np.pad(x, ((0, 0), (0, n - x.shape[1])))


def output_path(path: Path, fmt: str) -> Path:
    """The path with the extension of the format: what write_audio() will write."""
    return with_audio_extension(path, "." + SAVE_FORMATS[fmt][0])


def save_rate(sr: int, fmt: str) -> int:
    """The sample rate to save in this format: the song's own, unless MP3 doesn't have it."""
    if fmt != MP3 or sr in MP3_RATES:
        return sr
    return 44100 if sr < 44100 or sr % 44100 == 0 else 48000


def with_audio_extension(path: Path, ext: str) -> Path:
    """Use a source or output extension without truncating a dotted title."""
    if not ext:
        return path
    # Append instead of Path.with_suffix() for dotted titles ("Pt.2", "feat."), which
    # with_suffix() would truncate; only replace a known audio extension that differs.
    suffix = path.suffix.lower()
    if suffix == ext.lower():
        return path
    if suffix in _AUDIO_EXTENSIONS:
        return path.with_suffix(ext)
    return path.parent / (path.name + ext)


def will_clip(x: np.ndarray, fmt: str) -> bool:
    """True when writing x in fmt would clip samples above full scale."""
    _, subtype = SAVE_FORMATS[fmt]
    return subtype != "FLOAT" and x.size > 0 and float(np.max(np.abs(x))) > 1.0


def clipping_warning(names: list[str]) -> str:
    return tr("Clipped in the saved format: {stems}. Use WAV 32-bit float to keep the full level.",
              stems=", ".join(map(stem_name, names)))


def write_audio(path: Path, x: np.ndarray, sr: int, fmt: str) -> Path:
    ext, subtype = OUTPUT_FORMATS[fmt]
    path = output_path(path, fmt)
    data = x.T
    if subtype != "FLOAT":
        peak = float(np.max(np.abs(data))) if data.size else 0.0
        if peak > 1.0:
            log.warning("%s peaks at %.2f dBFS - clipped in fixed-point output. "
                        "Use 32-bit float to keep it intact.", path.name, 20 * np.log10(peak))
        data = np.clip(data, -1.0, 1.0)
    sf.write(str(path), data, sr, subtype=subtype, format=ext.upper())
    return path


def write_blocks(path: Path, blocks: Iterable[np.ndarray], sr: int, channels: int, fmt: str) -> bool:
    """Write audio [samples, channels] piece by piece, so that long songs don't have to fit in memory.
    True when the format clipped it."""
    ext, subtype = SAVE_FORMATS[fmt]
    options = {"bitrate_mode": "CONSTANT", "compression_level": 0} if fmt == MP3 else {}
    rate = save_rate(sr, fmt)
    if rate != sr:
        blocks = _resampled(blocks, soxr.ResampleStream(sr, rate, channels, quality="VHQ"), channels)
    clipped = False
    with sf.SoundFile(str(path), "w", rate, channels, subtype, format=ext.upper(), **options) as out:
        for x in blocks:
            if will_clip(x, fmt):
                clipped = True
                x = np.clip(x, -1.0, 1.0)
            out.write(x)
    return clipped


def _resampled(blocks: Iterable[np.ndarray], stream: soxr.ResampleStream, channels: int) -> Iterator[np.ndarray]:
    for x in blocks:
        yield stream.resample_chunk(x)
    yield stream.resample_chunk(np.zeros((0, channels), np.float32), last=True)


def check_output(job: Job, frames: int, channels: int):
    """Raise an error when the stems can't be saved, before the time is spent on splitting."""
    folder = job.output_dir
    longest = max(_length(os.path.abspath(stem_path(job, name))) for name in expected_stems(job)[0])
    if longest + _TEMP_FOLDERS > _max_path():
        raise UserError("Can't save to the output folder {folder}: its path is too long. "
                        "Choose one with a shorter path.", folder=folder)
    is_new = not folder.exists()
    probe = folder / f".{uuid.uuid4().hex[:8]}"
    try:
        probe.mkdir(parents=True)
        probe.rmdir()
        free = shutil.disk_usage(folder).free
        if is_new:
            folder.rmdir()
    except OSError as e:
        raise UserError("Can't save to the output folder {folder}: {reason}",
                        folder=folder, reason=e.strerror or e) from e
    ext, subtype = OUTPUT_FORMATS[job.output_format]
    size = frames * channels * {"FLOAT": 4, "PCM_24": 3, "PCM_16": 2}[subtype] * len(expected_stems(job)[0])
    if ext == "flac":
        size //= 4      # depends on the music; rather too little than refusing what would fit
    if size > free:
        raise UserError("Not enough free space for the stems: they need about {size} MB "
                        "and {free} MB is left in {folder}",
                        size=f"{size / 1e6:,.0f}", free=f"{free / 1e6:,.0f}", folder=folder)


def _move(src: Path, dst: Path):
    """Rename a file. Virus scanners on Windows can hold a new one for a moment, so try again."""
    for wait in (0.1, 0.3, 1.0):
        try:
            return os.replace(src, dst)
        except PermissionError:
            if not IS_WINDOWS:
                raise
            time.sleep(wait)
    os.replace(src, dst)


@contextmanager
def replacing_files(folder: Path):
    """Gives a temporary folder. The files written there move to `folder` together at the end,
    in place of those with the same name. If anything goes wrong, `folder` stays as it was."""
    is_new = not folder.exists()
    # Inside the folder, so that it's on the same disk and moving takes no time or space. Not made
    # by tempfile: on Windows its folders are private, and moved files would stay private.
    tmp = folder / f".{uuid.uuid4().hex[:8]}"
    old = tmp / "old"
    tmp.mkdir(parents=True)
    moved: list[tuple[Path, Path]] = []
    try:
        yield tmp
        names = [p.name for p in tmp.iterdir()]
        old.mkdir()
        for name in names:
            steps = [(folder / name, old / name)] if (folder / name).exists() else []
            for src, dst in steps + [(tmp / name, folder / name)]:
                _move(src, dst)
                moved.append((src, dst))
    except BaseException:
        for src, dst in reversed(moved):
            with suppress(OSError):     # put back as many as possible
                _move(dst, src)
        shutil.rmtree(tmp, ignore_errors=True)
        if is_new:
            with suppress(OSError):     # something else was put there
                folder.rmdir()
        raise
    shutil.rmtree(tmp, ignore_errors=True)


def copy_files(files: list[Path], folder: Path, stopped: Callable[[], bool] = lambda: False):
    """Copy files to a folder: all of them, or none after an error or when `stopped` ends it early
    with Cancelled."""
    with replacing_files(folder) as tmp:
        for path in files:
            _copy(path, tmp / path.name, stopped)


def _copy(path: Path, dest: Path, stopped: Callable[[], bool]):
    with open(path, "rb") as src, open(dest, "wb") as dst:
        while chunk := src.read(1 << 22):
            if stopped():
                raise Cancelled()
            dst.write(chunk)
    shutil.copystat(path, dest)


def convert_files(files: list[Path], folder: Path, fmt: str, stopped: Callable[[], bool] = lambda: False,
                  started: Callable[[str], None] = lambda name: None) -> list[Path]:
    """Save files to a folder in another format: all of them, or none, like copy_files(). `started`
    gets the name of every new file. Returns the files that the format clipped."""
    ext, subtype = SAVE_FORMATS[fmt]
    failed = threading.Event()

    def blocks(src: sf.SoundFile) -> Iterator[np.ndarray]:
        while len(x := src.read(1 << 16, dtype="float32", always_2d=True)):
            if stopped() or failed.is_set():
                raise Cancelled()
            yield x

    def convert(path: Path) -> bool:
        dest = output_path(tmp / path.name, fmt)
        started(dest.name)
        try:
            with sf.SoundFile(str(path)) as src:
                if (src.format, src.subtype) != (ext.upper(), subtype):
                    return write_blocks(dest, blocks(src), src.samplerate, src.channels, fmt)
            _copy(path, dest, stopped)      # not written again: that can change the last bit
            return False
        except BaseException:
            failed.set()                    # the others needn't finish
            raise

    # Several at a time: MP3 takes a while.
    with replacing_files(folder) as tmp, ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        jobs = [pool.submit(convert, path) for path in files]
        wait(jobs, return_when=FIRST_EXCEPTION)
        for job in jobs:
            job.cancel()                    # does nothing to finished ones
        errors = [e for job in jobs if not job.cancelled() and (e := job.exception())]
        if errors:                          # the reason, not the files that stopped because of it
            raise next((e for e in errors if not isinstance(e, Cancelled)), errors[0])
        return [path for path, job in zip(files, jobs) if job.result()]


def db(x: float) -> float:
    return 20 * np.log10(max(x, 1e-12))


# --------------------------------------------------------------------------------------
# audio-separator integration
# --------------------------------------------------------------------------------------

_patch_lock = threading.Lock()
_patched = False
_capture: dict[str, np.ndarray] = {}
_on_chunk: Callable[[int, int], None] | None = None     # (chunks done, chunks in this loop)
_on_download: Callable[[int, int], None] | None = None  # (bytes done, bytes in this file or 0)


def _tracked(iterable, *_args, **_kwargs):
    """Stands in for tqdm in the models' inference loops: reports every chunk to the running
    engine, which updates the progress and can stop the model by raising Cancelled."""
    items = list(iterable)
    for i, item in enumerate(items):
        if _on_chunk:
            _on_chunk(i, len(items))
        yield item


class _DownloadBar:
    """Stands in for tqdm while a model file downloads: reports every block to the running
    engine, which shows it and can stop the download by raising Cancelled. The library
    then deletes the unfinished file."""

    def __init__(self, total: int = 0, **_kwargs):
        self.total = total
        self.done = 0

    def update(self, n: int):
        self.done += n
        if _on_download:
            _on_download(self.done, self.total)

    def close(self):
        pass


def _patch_audio_separator() -> None:
    """Disable the library's peak normalisation, capture stems in memory instead of letting it
    write (it writes 16-bit via pydub by default), and follow its downloads and inference loops."""
    global _patched
    with _patch_lock:
        if _patched:
            return
        try:
            from audio_separator.separator.uvr_lib_v5 import spec_utils
            from audio_separator.separator.uvr_lib_v5.demucs import apply as demucs_apply
            from audio_separator.separator import separator
            from audio_separator.separator.architectures import mdxc_separator
            from audio_separator.separator.common_separator import CommonSeparator
        except ModuleNotFoundError as e:
            setup = "setup.bat" if os.name == "nt" else "setup.sh"
            raise RuntimeError(f"Missing Python package '{e.name}'. Run {setup} again to "
                               "install the updated requirements.") from e

        def _no_normalize(wave, max_peak=1.0, min_peak=None):
            return np.asarray(wave)

        def _capture_final(self, stem_path, source, stem_name):
            _capture[str(stem_name).strip().lower()] = np.array(source, dtype=np.float32, copy=True)
            return {stem_name: source}

        spec_utils.normalize = _no_normalize
        CommonSeparator.final_process = _capture_final
        separator.tqdm = _DownloadBar
        mdxc_separator.tqdm = _tracked
        demucs_apply.tqdm = SimpleNamespace(tqdm=_tracked)
        _patched = True


def _mac_chip() -> str:
    try:
        return subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True, timeout=5).stdout.strip() or "Apple Silicon"
    except Exception:
        return "Apple Silicon"


class Engine:
    """Keeps one Separator around so a loaded model is reused between songs."""

    def __init__(self, log_callback: Callable[[str], None] | None = None):
        self._sep = None
        self._sep_key = None
        self._loaded_key = None
        self._log_cb = log_callback
        self._cancel = threading.Event()
        self._report: Callable[[float], None] | None = None   # progress within the current pass
        self._note: Callable[[str], None] | None = None       # a note next to the current pass

    # -- public ---------------------------------------------------------------------
    def cancel(self):
        self._cancel.set()

    def release(self):
        """Drop the loaded model and give its memory back. The next split loads it again.
        Not while a song is being split."""
        self._sep = self._loaded_key = None
        self._free_gpu()

    @staticmethod
    def gpu() -> tuple[str, float]:
        """(kind, memory in GB) of the GPU the models will run on. Kind is "cuda", "mps"
        (Apple Silicon; its memory is the Mac's shared memory) or "" when there is none.
        STEMSPLITTER_DEVICE=cpu turns the GPU off."""
        if os.environ.get("STEMSPLITTER_DEVICE", "").lower() == "cpu":
            return "", 0.0
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda", torch.cuda.get_device_properties(0).total_memory / 1024**3
            if IS_MAC and torch.backends.mps.is_available():
                return "mps", os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
        except Exception:
            pass
        return "", 0.0

    @classmethod
    def default_precision(cls) -> str:
        """FP16 where memory is tight: small NVIDIA cards and Macs with up to 16 GB."""
        kind, gb = cls.gpu()
        return "fp16" if (kind == "cuda" and gb <= 8.5) or (kind == "mps" and gb <= 16.5) else "fp32"

    @classmethod
    def device_info(cls) -> str:
        try:
            import torch
            kind, gb = cls.gpu()
            if kind == "cuda":
                return f"CUDA - {torch.cuda.get_device_name(0)} ({gb:.0f} GB)"
            if kind == "mps":
                return tr("Apple GPU - {chip} ({gb} GB shared memory)", chip=_mac_chip(), gb=round(gb))
            return tr("CPU (slow)") if IS_MAC else tr("CPU (slow - an NVIDIA GPU is strongly recommended)")
        except Exception as e:  # pragma: no cover
            return tr("unknown ({reason})", reason=e)

    def run(self, job: Job, progress: Callable[[float, str], None] | None = None) -> Result:
        try:
            return self._run(job, progress)
        finally:
            # These keep `progress` alive, and with it the window's Worker. The next run would then
            # destroy that Qt object in its own thread, which can lock up with the window's.
            self._report = self._note = None

    def _run(self, job: Job, progress: Callable[[float, str], None] | None) -> Result:
        self._cancel.clear()
        prog = progress or (lambda f, m: None)
        preset = PRESETS[job.preset]

        prog(0.02, N_("Loading audio"))
        mix, sr = load_audio(job.input_path)
        if mix.size == 0:
            raise UserError("{file} contains no audio", file=job.input_path.name)
        # A single NaN or infinity would spread through the level and the models to every stem.
        damaged = ~np.isfinite(mix)
        if damaged.any():
            log.warning("%s: %d damaged samples (not a number or infinite) - treating them as silence",
                        job.input_path.name, np.count_nonzero(damaged))
            mix[damaged] = 0
        n_orig = mix.shape[1]
        orig_channels = mix.shape[0]
        check_output(job, n_orig, min(orig_channels, 2))
        if orig_channels == 1:
            mix = np.vstack([mix, mix])
        elif orig_channels > 2:
            log.warning("%d-channel file - downmixing to stereo", orig_channels)
            # load_audio has no channel labels: assume the usual quad, 5.1 or 7.1
            # order (FL, FR, [FC, LFE,] BL, BR, [SL, SR]). Omit LFE in stereo.
            half_power = np.float32(np.sqrt(0.5))
            if orig_channels == 4:
                mix = mix[:2] + half_power * mix[2:4]
            elif orig_channels in (6, 8):
                stereo = mix[:2] + half_power * (mix[2] + mix[4:6])
                if orig_channels == 8:
                    stereo += half_power * mix[6:8]
                mix = stereo
            else:
                log.warning("Unknown channel layout - averaging alternating channels")
                mix = np.vstack([mix[0::2].mean(0), mix[1::2].mean(0)])

        # Models are trained on music around typical mastering levels. Scale the input to
        # a fixed peak (pure float gain, lossless) and undo it on the way out.
        peak = float(np.max(np.abs(mix))) or 1.0
        gain = 0.9 / peak
        mix44 = resample(mix, sr, MODEL_SR) * gain

        self._n_passes = self._count_passes(job, preset)
        self._pass = 0
        overlap, shifts = QUALITY[job.quality]
        stems44 = self._separate(job, preset, mix44, prog)

        # layout: ordered (name, kind) where kind is "leaf" (sums to the mix) or "full"
        # (a stem that was split further and is only written as a convenience copy).
        layout: list[tuple[str, str]] = [(k, "leaf") for k in stems44]
        arrays: dict[str, np.ndarray] = dict(stems44)

        if job.split_vocals and "vocals" in arrays:
            self._stage(prog, N_("Lead / backing vocals"))
            lead = self._target(KARAOKE_MODEL, arrays["vocals"], job, overlap, shifts, ("vocals", "lead"))
            self._replace(layout, arrays, "vocals",
                          {"lead vocals": lead, "backing vocals": arrays["vocals"] - lead}, job.keep_full)

        if job.dereverb:
            key = next((k for k in ("lead vocals", "vocals") if (k, "leaf") in layout), None)
            if key:
                self._stage(prog, f"Removing reverb from {key}")
                dry = self._target(DEREVERB_MODEL, arrays[key], job, overlap, shifts, ("noreverb", "dry"))
                self._replace(layout, arrays, key,
                              {f"{key} dry": dry, f"{key} reverb": arrays[key] - dry}, job.keep_full)

        if job.split_drums and "drums" in arrays:
            self._stage(prog, N_("Drum kit (kick, snare, toms, hi-hat, ride, crash)"))
            d = self._run_model(DRUMSEP_MODEL, arrays["drums"], job, overlap, shifts)
            pieces = {DRUM_PIECES[k]: d[k] for k in DRUM_PIECES if k in d}
            # What DrumSep leaves unassigned is still drums: give it to the stem it sounds
            # most like would be guesswork, so it goes to the global leftover.
            self._replace(layout, arrays, "drums", pieces, job.keep_full)

        prog(0.92, N_("Writing stems"))
        result = Result(sample_rate=sr)

        # Back to the original sample rate and level.
        native: dict[str, np.ndarray] = {}
        for name, _ in layout:
            self._check_cancel()
            native[name] = fit_length(resample(arrays[name], MODEL_SR, sr), n_orig) / gain

        # Leftover = original mix minus every leaf stem. Computed at the native rate, so it
        # also holds content above 22 kHz (hi-res sources); leaves + leftover null exactly.
        leaves = [n for n, k in layout if k == "leaf"]
        residual = mix - sum(native[n] for n in leaves)
        result.residual_db = db(np.sqrt(np.mean(residual**2))) - db(np.sqrt(np.mean(mix**2)))
        if job.residual == "other":
            key = next((k for k in ("other", "instrumental") if k in leaves), leaves[-1])
            native[key] = native[key] + residual
        elif job.residual == "file":
            native["residual"] = residual
            layout.append(("residual", "leaf"))

        with replacing_files(job.output_dir) as tmp:
            for name, kind in layout:
                self._check_cancel()
                s = native[name]
                if orig_channels == 1:
                    s = s.mean(axis=0, keepdims=True)
                if will_clip(s, job.output_format):
                    result.clipped.append(name)
                out = stem_path(job, name)
                write_audio(tmp / out.name, s, sr, job.output_format)
                result.stems[name] = out
                if kind == "full":
                    result.full_stems.add(name)
        prog(1.0, N_("Done"))
        return result

    # -- internals ------------------------------------------------------------------
    def _check_cancel(self):
        if self._cancel.is_set():
            raise Cancelled()

    def _count_passes(self, job: Job, preset: Preset) -> int:
        n = 2 if preset.key == "max6" else 1
        n += bool(job.split_vocals and "vocals" in preset.stems)
        n += bool(job.dereverb and "vocals" in preset.stems)
        n += bool(job.split_drums and "drums" in preset.stems)
        return n

    def _stage(self, prog, msg: str):
        self._check_cancel()
        self._pass += 1
        frac = 0.05 + 0.85 * (self._pass - 1) / max(self._n_passes, 1)
        text = f"Pass {self._pass}/{self._n_passes} - {msg}"
        self._report = lambda done: prog(frac + 0.85 * done / max(self._n_passes, 1),
                                         f"{text} - {done:.0%}")
        self._note = lambda note: prog(frac, f"{text} - {note}" if note else text)
        prog(frac, text)

    def _follow_download(self):
        """Download callback for one model, which can consist of several files."""
        shown = None

        def on_download(done: int, total: int):
            nonlocal shown
            self._check_cancel()
            mb, total_mb = done // 10**6, total // 10**6
            if max(mb, total_mb) < 1:       # a list or a config file
                return
            if done >= total > 0:
                note = ""                   # complete: checked and loaded next
            elif total_mb:
                step = max(total_mb // 100, 1)
                note = f"downloading {mb // step * step} of {total_mb} MB"
            else:
                note = f"downloading {mb} MB"
            if note != shown and self._note:
                self._note(note)
            shown = note
        return on_download

    def _follow(self, loops: int):
        """Chunk callback for one model run that consists of `loops` inference loops."""
        loop = -1

        def on_chunk(i: int, n: int):
            nonlocal loop
            self._check_cancel()
            if i == 0:
                loop += 1
            if self._report:
                self._report(min((loop + i / n) / loops, 1.0))
        return on_chunk

    @staticmethod
    def _replace(layout, arrays, key, children: dict[str, np.ndarray], keep_full: bool):
        """Replace leaf `key` by `children` (in place, same position)."""
        i = layout.index((key, "leaf"))
        layout[i:i + 1] = ([(key, "full")] if keep_full else []) + [(c, "leaf") for c in children]
        arrays.update(children)

    def _target(self, model_file, x, job, overlap, shifts, names) -> np.ndarray:
        """Run a two-stem model and return its target stem (the caller derives the
        complement as x - target, so the pair always sums back to x exactly)."""
        out = self._run_model(model_file, x, job, overlap, shifts, complement=False)
        for n in names:
            if n in out:
                return out[n]
        if "instrumental" in out:
            return x - out["instrumental"]
        raise RuntimeError(f"{model_file}: unexpected stems {sorted(out)}")

    def _separate(self, job: Job, preset: Preset, mix44: np.ndarray, prog) -> dict[str, np.ndarray]:
        overlap, shifts = QUALITY[job.quality]

        if preset.key == "sw6":
            self._stage(prog, "6 stems (BS-RoFormer SW)")
            s = self._run_model(SW_6STEM, mix44, job, overlap, shifts)
            return {k: s[k] for k in preset.stems}

        if preset.key == "max6":
            self._stage(prog, f"vocals ({VOCAL_MODELS.get(job.vocal_model, job.vocal_model)})")
            vocals = self._target(job.vocal_model, mix44, job, overlap, shifts, ("vocals",))
            instrumental = mix44 - vocals          # exact complement
            self._stage(prog, "instruments (BS-RoFormer SW)")
            s = self._run_model(SW_6STEM, instrumental, job, overlap, shifts)
            # Whatever SW still calls "vocals" inside the instrumental is bleed/FX - keep it in "other"
            return {"vocals": vocals, "drums": s["drums"], "bass": s["bass"],
                    "guitar": s["guitar"], "piano": s["piano"], "other": s["other"] + s["vocals"]}

        if preset.key == "demucs4":
            self._stage(prog, "4 stems (HTDemucs FT)")
            s = self._run_model(DEMUCS_FT, mix44, job, overlap, shifts)
            return {k: s[k] for k in preset.stems}

        if preset.key == "vox2":
            self._stage(prog, "vocals")
            vocals = self._target(job.vocal_model, mix44, job, overlap, shifts, ("vocals",))
            return {"vocals": vocals, "instrumental": mix44 - vocals}

        raise ValueError(preset.key)

    @classmethod
    def _precision_flags(cls, job: Job, model_file: str) -> tuple[bool, bool]:
        """(use_native_fp16, use_autocast) for this model."""
        kind = cls.gpu()[0]
        if job.precision != "fp16" or not kind:
            return False, False
        if model_file in NON_ROFORMER_MODELS:
            return False, kind == "cuda"     # mixed precision
        return True, False                   # RoFormer: whole model in FP16 (half the memory)

    def _get_separator(self, job: Job, overlap: int, shifts: int, model_file: str):
        ensure_ffmpeg()
        _patch_audio_separator()
        from audio_separator.separator import Separator

        native_fp16, autocast = self._precision_flags(job, model_file)
        key = (overlap, shifts, native_fp16, autocast)
        if self._sep is None or self._sep_key != key:
            if self._sep is not None:
                self._sep = None
                self._free_gpu()
            if native_fp16 or autocast:
                self._emit(f"Precision: {'native FP16' if native_fp16 else 'mixed FP16 (autocast)'}")
            handler_level = logging.INFO
            self._sep = Separator(
                log_level=handler_level,
                model_file_dir=str(models_dir()),
                output_dir=tempfile.gettempdir(),
                output_format="WAV",
                normalization_threshold=1.0,
                amplification_threshold=0.0,
                sample_rate=MODEL_SR,
                use_soundfile=True,
                use_autocast=autocast,
                use_native_fp16=native_fp16,
                mdxc_params={"segment_size": 256, "override_model_segment_size": False,
                             "batch_size": 1, "overlap": overlap, "pitch_shift": 0},
                demucs_params={"segment_size": "Default", "shifts": shifts,
                               "overlap": 0.25, "segments_enabled": True},
            )
            if not self.gpu()[0]:
                self._sep.torch_device = self._sep.torch_device_cpu     # STEMSPLITTER_DEVICE=cpu
            self._sep_key = key
            self._loaded_key = None
        return self._sep

    def _run_model(self, model_file: str, mix44: np.ndarray, job: Job,
                   overlap: int, shifts: int, complement: bool = True) -> dict[str, np.ndarray]:
        try:
            return self._load_and_run(model_file, mix44, job, overlap, shifts, complement)
        except (Exception, SystemExit) as e:    # audio-separator exits when it can't load a model
            problem = self._explain(e, model_file, job)
            if not problem:
                raise
            log.error("%s failed\n%s", model_file, traceback.format_exc())
        # Only here, after the except block, nothing holds on to what the model had in memory.
        # Without this, the next song would run out of memory too.
        self.release()
        raise problem

    @classmethod
    def _explain(cls, error: BaseException, model_file: str, job: Job) -> UserError | None:
        """What to do about an error from a model, in plain words. None when there's no better text."""
        e: BaseException | None = error
        while e is not None:
            if "out of memory" in str(e).lower():
                if job.precision != "fp16" and any(cls._precision_flags(replace(job, precision="fp16"), model_file)):
                    return UserError(
                        "The GPU ran out of memory. Set the precision to FP16, which takes about half, "
                        "and close other apps that use the GPU, such as games and browsers.")
                return UserError("The GPU ran out of memory. Close other apps that use it, such as games and browsers, "
                                 "and try again.")
            e = e.__cause__ or e.__context__
        if isinstance(error, SystemExit):
            return UserError("The model {file} couldn't be loaded. Its file may be damaged: delete it from "
                             "{folder} and try again to download it once more.", file=model_file, folder=models_dir())
        return None

    def _load_and_run(self, model_file: str, mix44: np.ndarray, job: Job,
                      overlap: int, shifts: int, complement: bool) -> dict[str, np.ndarray]:
        global _on_chunk, _on_download
        self._check_cancel()
        sep = self._get_separator(job, overlap, shifts, model_file)
        if self._loaded_key != model_file:
            self._free_gpu()
            self._emit(f"Loading model {model_file} (downloads on first use)...")
            self._loaded_key = None         # what is loaded after a failed or cancelled download is unknown
            _on_download = self._follow_download()
            try:
                sep.load_model(model_filename=model_file)
            finally:
                _on_download = None
            self._loaded_key = model_file

        with tempfile.TemporaryDirectory(prefix="stemsplit_") as td:
            tmp = Path(td) / "mix.wav"
            sf.write(str(tmp), mix44.T, MODEL_SR, subtype="FLOAT")
            _capture.clear()
            # HTDemucs FT is a bag of four models, each run once per shift.
            _on_chunk = self._follow(4 * max(shifts, 1) if model_file == DEMUCS_FT else 1)
            try:
                sep.separate(str(tmp))
            finally:
                _on_chunk = None
            out = {k: v.T.astype(np.float32) for k, v in _capture.items()}
            _capture.clear()

        n = mix44.shape[1]
        out = {k: fit_length(v, n) for k, v in out.items()}
        # normalise names that differ between models
        if "vocals" not in out:
            for alt in ("vocal", "voice"):
                if alt in out:
                    out["vocals"] = out.pop(alt)
        if complement and "vocals" not in out and "instrumental" in out:
            out["vocals"] = mix44 - out["instrumental"]
        self._emit(f"{model_file}: got stems {sorted(out)}")
        return out

    @staticmethod
    def _free_gpu():
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass

    def _emit(self, msg: str):
        log.info(msg)
        if self._log_cb:
            self._log_cb(msg)


# --------------------------------------------------------------------------------------
# CLI:  python -m stemsplitter.engine song.mp3 [-p max6] [-o outdir]
# --------------------------------------------------------------------------------------

def main(argv=None):
    import argparse
    from . import __version__

    ap = argparse.ArgumentParser(description="Split a song into stems")
    ap.add_argument("inputs", nargs="+", type=Path, help="audio files or folders of audio files")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("-o", "--output", type=Path, default=None)
    ap.add_argument("-p", "--preset", choices=list(PRESETS), default="max6")
    ap.add_argument("-q", "--quality", choices=list(QUALITY), default="High")
    ap.add_argument("-f", "--format", choices=list(OUTPUT_FORMATS), default="WAV 32-bit float")
    models = "; ".join(f"{name} ({description})" for name, description in VOCAL_MODELS.items())
    ap.add_argument("--vocal-model", default=DEFAULT_VOCAL_MODEL,
                    help=f"Model filename (default: %(default)s). Known models: {models}")
    ap.add_argument("--residual", choices=["none", "file", "other"], default="none")
    ap.add_argument("--split-vocals", action="store_true", help="lead / backing vocals")
    ap.add_argument("--dereverb", action="store_true", help="dry + reverb vocal stems")
    ap.add_argument("--split-drums", action="store_true", help="kick, snare, toms, hi-hat, ride, crash")
    ap.add_argument("--no-full", action="store_true", help="don't also write the stems that were split")
    precision = ap.add_mutually_exclusive_group()
    precision.add_argument("--fp16", dest="precision", action="store_const", const="fp16",
                           help="half precision on NVIDIA and Apple GPUs (faster, less memory); the default "
                                "for NVIDIA cards up to 8 GB and Macs up to 16 GB")
    precision.add_argument("--fp32", dest="precision", action="store_const", const="fp32",
                           help="full precision; the default everywhere else")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    import glob
    inputs: list[Path] = []
    for p in a.inputs:   # cmd.exe does not expand wildcards
        hits = [] if p.exists() else sorted(glob.glob(str(p)))
        for path in map(Path, hits or [p]):
            if not path.is_dir():
                inputs.append(path)
                continue
            try:
                real = path.resolve()
                excluded = {a.output.resolve()} if a.output is not None else set()
                if hits and (path.name.lower() == "stems" or real.name.lower() == "stems" or real in excluded):
                    continue
                songs = folder_audio(path, excluded - {real}, skip_stems=True)
            except OSError as exc:
                print(f"Skipping {path}: {exc.strerror or exc}", file=sys.stderr)
                continue
            if not songs:
                print(f"Skipping {path}: no audio files in it", file=sys.stderr)
            inputs.extend(songs)
    seen: set[Path] = set()
    unique: list[Path] = []
    for song in inputs:
        real = song.resolve()
        if real not in seen:
            seen.add(real)
            unique.append(song)
    inputs = unique
    if not inputs:
        ap.error("No audio files found")
    eng = Engine()
    print("Device:", eng.device_info())
    failed: list[tuple[Path, Exception]] = []
    finished = 0
    used: set[str] = set()
    try:
        for inp in inputs:
            parent = a.output or inp.parent / "stems"
            job = Job(inp, parent, a.preset, a.vocal_model, a.quality, a.format, a.residual,
                      split_vocals=a.split_vocals, dereverb=a.dereverb, split_drums=a.split_drums,
                      keep_full=not a.no_full, precision=a.precision or eng.default_precision())

            # Songs in one run may share a name. A later run of the same command overwrites,
            # one that gives other stems gets another folder.
            def in_use(name: str) -> bool:
                job.output_dir = parent / name
                return str(job.output_dir).lower() in used or would_mix_stems(job)
            job.output_dir = parent / folder_name(inp, parent, in_use)
            used.add(str(job.output_dir).lower())
            try:
                res = eng.run(job, lambda f, m: print(f"[{f*100:5.1f}%] {m}", flush=True))
            except Exception as e:      # one bad file shouldn't stop the songs after it
                log.exception("Could not split %s", inp)
                failed.append((inp, e))
                continue
            finished += 1
            print(f"Residual (unassigned) energy: {res.residual_db:.1f} dB")
            for k, p in res.stems.items():
                tag = " (full, also split)" if k in res.full_stems else ""
                print(f"  {k:22s} {p}{tag}")
            if res.clipped:
                print(clipping_warning(res.clipped))
    except KeyboardInterrupt:
        word = "song" if len(inputs) == 1 else "songs"
        print(f"\nStopped after {finished} of {len(inputs)} {word}.", file=sys.stderr)
        return 130
    if failed:
        print(f"{len(failed)} of {len(inputs)} songs failed:", file=sys.stderr)
        for inp, e in failed:
            print(f"  {inp}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
