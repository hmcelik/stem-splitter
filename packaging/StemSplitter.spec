# PyInstaller recipe for the Mac app. Run it through packaging/build_macos.sh.
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT))
from stemsplitter import __version__, i18n  # noqa: E402

APPLE = {"zh_CN": "zh-Hans", "zh_TW": "zh-Hant"}
LANGUAGES = [APPLE.get(code, code.replace("_", "-")) for code in i18n.available()]

datas = collect_data_files("audio_separator")          # model lists and checksums
datas += collect_data_files("imageio_ffmpeg")          # the ffmpeg binary
datas += copy_metadata("audio-separator") + copy_metadata("onnxruntime")
datas += copy_metadata("imageio-ffmpeg")
datas += [(str(ROOT / "stemsplitter" / "assets"), "stemsplitter/assets")]
datas += [(str(ROOT / "stemsplitter" / "languages"), "stemsplitter/languages")]
datas += [(str(ROOT / "LICENSE"), "."), (str(ROOT / "build" / "THIRD_PARTY_LICENSES.txt"), ".")]

# audio-separator imports its model architectures by name at runtime.
hiddenimports = collect_submodules("audio_separator.separator") + ["onnxruntime"]

a = Analysis(
    [str(ROOT / "app.py")],
    pathex=[str(ROOT)],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "tensorboard",
              "PySide6.QtWebEngineCore", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtPdf"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, exclude_binaries=True, name="Stem Splitter", console=False,
          target_arch="arm64" if sys.platform == "darwin" else None,
          # Signs every library in the app, as notarization requires. Ad hoc when not set.
          codesign_identity=os.environ.get("CODESIGN_IDENTITY") or None,
          entitlements_file=str(ROOT / "packaging" / "entitlements.plist"))
coll = COLLECT(exe, a.binaries, a.datas, name="Stem Splitter")
app = BUNDLE(
    coll,
    name="Stem Splitter.app",
    icon=str(ROOT / "packaging" / "icon.png"),
    bundle_identifier="io.github.hmcelik.stem-splitter",
    version=__version__,
    info_plist={
        "CFBundleName": "Stem Splitter",
        "CFBundleDisplayName": "Stem Splitter",
        "CFBundleDevelopmentRegion": "en",
        "CFBundleLocalizations": LANGUAGES,         # for the system's own dialogs
        "LSMinimumSystemVersion": "14.0",
        "LSApplicationCategoryType": "public.app-category.music",
        "NSHighResolutionCapable": True,
        "NSRequiresAquaSystemAppearance": False,
    },
)
