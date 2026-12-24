#!/bin/bash
# Builds "Stem Splitter.app" and its .dmg into dist/. Needs an Apple Silicon Mac and Python 3.10-3.13:
#
#     ./packaging/build_macos.sh
#
# By default the app is only signed ad hoc, so macOS asks the user to allow it once. With an Apple
# Developer ID, set CODESIGN_IDENTITY="Developer ID Application: ..." and NOTARY_PROFILE=<name of a
# `xcrun notarytool store-credentials` profile> to sign and notarize it instead.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    echo "The Mac app has to be built on an Apple Silicon Mac." >&2
    exit 1
fi

if [ -z "${PYTHON:-}" ]; then
    for v in 3.12 3.13 3.11 3.10; do
        if command -v "python$v" >/dev/null; then PYTHON="python$v"; break; fi
    done
fi
: "${PYTHON:?Python 3.10-3.13 not found. Install it from https://www.python.org/downloads/}"

VENV=build/venv
[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
"$VENV/bin/python" -m pip install --quiet --upgrade pip
"$VENV/bin/python" -m pip install --quiet -r requirements.txt "pyinstaller>=6.10,<7" pillow

VERSION=$("$VENV/bin/python" -c "import stemsplitter; print(stemsplitter.__version__)")
APP="dist/Stem Splitter.app"
DMG="dist/StemSplitter-v$VERSION-macos-arm64.dmg"

"$VENV/bin/python" -m PyInstaller --noconfirm --clean --distpath dist --workpath build/pyinstaller \
    packaging/StemSplitter.spec

if [ -n "${CODESIGN_IDENTITY:-}" ]; then
    codesign --force --deep --options runtime --timestamp \
        --entitlements packaging/entitlements.plist --sign "$CODESIGN_IDENTITY" "$APP"
else
    codesign --force --deep --sign - "$APP"
fi
codesign --verify --deep --strict "$APP"

STAGE=build/dmg
rm -rf "$STAGE" "$DMG"
mkdir -p "$STAGE"
ditto "$APP" "$STAGE/Stem Splitter.app"
ln -s /Applications "$STAGE/Applications"
# hdiutil sometimes reports "Resource busy" while the system indexes the new files.
for attempt in 1 2 3; do
    hdiutil create -volname "Stem Splitter" -srcfolder "$STAGE" -ov -format UDZO "$DMG" && break
    [ "$attempt" = 3 ] && exit 1
    sleep 10
done
rm -rf "$STAGE"

if [ -n "${CODESIGN_IDENTITY:-}" ] && [ -n "${NOTARY_PROFILE:-}" ]; then
    codesign --force --timestamp --sign "$CODESIGN_IDENTITY" "$DMG"
    xcrun notarytool submit "$DMG" --keychain-profile "$NOTARY_PROFILE" --wait
    xcrun stapler staple "$DMG"
fi

du -sh "$APP" "$DMG"
