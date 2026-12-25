#!/bin/bash
# Builds "Stem Splitter.app" and its .dmg into dist/. Needs an Apple Silicon Mac and Python 3.10-3.13:
#
#     ./packaging/build_macos.sh
#
# By default the app is only signed ad hoc, so macOS asks the user to allow it once. To sign and
# notarize it, set these first:
#     CODESIGN_IDENTITY="Developer ID Application: Name (TEAMID)"
#     NOTARY_PROFILE=<a profile saved with `xcrun notarytool store-credentials`>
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

"$VENV/bin/python" packaging/collect_licenses.py build/THIRD_PARTY_LICENSES.txt

"$VENV/bin/python" -m PyInstaller --noconfirm --clean --distpath dist --workpath build/pyinstaller \
    packaging/StemSplitter.spec

codesign --verify --deep --strict "$APP"

NOTARY=(--keychain-profile "${NOTARY_PROFILE:-}")
[ -z "${NOTARY_KEYCHAIN:-}" ] || NOTARY+=(--keychain "$NOTARY_KEYCHAIN")
notarize() {
    local out
    out=$(xcrun notarytool submit "$1" "${NOTARY[@]}" --wait 2>&1 | tee /dev/stderr)
    if ! grep -q "status: Accepted" <<<"$out"; then
        local id
        id=$(sed -n 's/^ *id: //p' <<<"$out" | head -1)
        [ -z "$id" ] || xcrun notarytool log "$id" "${NOTARY[@]}" >&2
        exit 1
    fi
}

if [ -n "${CODESIGN_IDENTITY:-}" ] && [ -n "${NOTARY_PROFILE:-}" ]; then
    # Staple the app itself too, so it opens offline after it is copied out of the .dmg.
    ditto -c -k --keepParent "$APP" build/notarize.zip
    notarize build/notarize.zip
    rm build/notarize.zip
    xcrun stapler staple "$APP"
fi

STAGE=build/dmg
rm -rf "$STAGE" "$DMG"
mkdir -p "$STAGE"
ditto "$APP" "$STAGE/Stem Splitter.app"
ln -s /Applications "$STAGE/Applications"
mkdir "$STAGE/Licenses"
cp LICENSE build/THIRD_PARTY_LICENSES.txt "$STAGE/Licenses/"
# hdiutil sometimes reports "Resource busy" while the system indexes the new files.
for attempt in 1 2 3; do
    hdiutil create -volname "Stem Splitter" -srcfolder "$STAGE" -ov -format UDZO "$DMG" && break
    [ "$attempt" = 3 ] && exit 1
    sleep 10
done
rm -rf "$STAGE"

if [ -n "${CODESIGN_IDENTITY:-}" ] && [ -n "${NOTARY_PROFILE:-}" ]; then
    codesign --force --timestamp --sign "$CODESIGN_IDENTITY" "$DMG"
    notarize "$DMG"
    xcrun stapler staple "$DMG"
    spctl --assess --type execute --verbose "$APP"
fi

du -sh "$APP" "$DMG"
