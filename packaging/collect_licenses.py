"""Writes the licenses of everything the Mac app includes to one file:

    python packaging/collect_licenses.py <output file>

Run it with the Python environment the app is built from.
"""
import sys
from importlib import metadata
from pathlib import Path

import imageio_ffmpeg
from PySide6.QtCore import qVersion

HERE = Path(__file__).parent
BUILD_TOOLS = {"pip", "setuptools", "wheel", "pyinstaller", "pyinstaller-hooks-contrib", "altgraph", "macholib",
               "dmgbuild", "ds-store", "ds_store", "mac-alias", "mac_alias"}
RULE = "\n" + "=" * 90 + "\n"

ffmpeg = imageio_ffmpeg.get_ffmpeg_version()
parts = [f"""Stem Splitter includes the third-party software listed below. Stem Splitter's own code is under
the MIT license (see LICENSE). The separation models are not included: they are downloaded from their
authors, and each has its own license.

FFmpeg {ffmpeg}
  A separate program that Stem Splitter runs to decode audio files. This build is licensed under the
  GNU General Public License, version 2 or later (text below).
  Source code: https://ffmpeg.org/releases/ and https://git.ffmpeg.org/ffmpeg.git
  Build used here: https://github.com/imageio/imageio-binaries

Qt {qVersion()} and PySide6
  Used under the GNU Lesser General Public License, version 3 (text below). The libraries are
  separate files inside the app (Contents/Frameworks/PySide6) and can be replaced.
  Source code: https://download.qt.io/official_releases/ and https://code.qt.io/cgit/pyside/pyside-setup.git
"""]

for dist in sorted(metadata.distributions(), key=lambda d: d.metadata["Name"].lower()):
    meta = dist.metadata
    if meta["Name"].lower() in BUILD_TOOLS:
        continue
    lic = meta["License-Expression"] or (meta["License"] or "").strip().split("\n")[0] or ", ".join(
        c.split(" :: ")[-1] for c in meta.get_all("Classifier") or [] if c.startswith("License"))
    urls = [meta["Home-page"]] + [u.split(",", 1)[-1].strip() for u in meta.get_all("Project-URL") or []]
    parts.append(f"{RULE}{meta['Name']} {dist.version}\n"
                 f"License: {lic or 'see project page'}\n{next(filter(None, urls), '')}\n")
    for f in dist.files or []:
        if ".dist-info" in str(f) and any(w in f.name.upper() for w in ("LICEN", "COPYING", "NOTICE")):
            p = Path(dist.locate_file(f))
            if p.is_file():
                parts.append(f"\n--- {f.name} ---\n" + p.read_text(encoding="utf-8", errors="replace"))

for name in ("GPL-2", "GPL-3", "LGPL-3"):
    parts.append(f"{RULE}{name}\n\n" + (HERE / "licenses" / f"{name}.txt").read_text(encoding="utf-8"))

Path(sys.argv[1]).write_text("\n".join(parts), encoding="utf-8")
