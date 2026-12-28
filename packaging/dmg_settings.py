"""Look of the .dmg window. Used by build_macos.sh:

    dmgbuild -s packaging/dmg_settings.py -D app="dist/Stem Splitter.app" "Stem Splitter" out.dmg
"""
import plistlib
from pathlib import Path

app = Path(defines["app"])      # noqa: F821 (dmgbuild provides `defines`)
info = plistlib.loads((app / "Contents" / "Info.plist").read_bytes())

format = "UDZO"
files = [str(app)]
symlinks = {"Applications": "/Applications"}
icon = str(app / "Contents" / "Resources" / info["CFBundleIconFile"])     # of the mounted disk
if not icon.endswith(".icns"):
    icon += ".icns"

# dmgbuild also picks up dmg_background@2x.png. The picture is a little taller than the window,
# because the height of the title bar depends on the macOS version.
background = "packaging/dmg_background.png"
window_rect = ((200, 300), (660, 428))
icon_size = 112
text_size = 13
# Centers of the icons. Finder writes the names in black on the two light labels of the picture.
icon_locations = {app.name: (150, 228), "Applications": (510, 228)}
