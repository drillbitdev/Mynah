#!/bin/bash
# Build dist/Mynah.app: a launcher for running Mynah from this checkout
# on macOS with the permissions it needs (microphone, and "System Audio
# Recording" for Discord's audio). Re-run after moving the checkout or
# recreating .venv; the app points at both by absolute path.
#
#   macos/build_app.sh            # uses ./.venv/bin/python
#   PYTHON=/path/to/python macos/build_app.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
APP="$ROOT/dist/Mynah.app"
VERSION="$("$PYTHON" -c 'import mynah; print(mynah.__version__)' 2>/dev/null || echo 0.0.0)"

[ -x "$PYTHON" ] || { echo "No Python at $PYTHON (create .venv first, or set PYTHON=)" >&2; exit 1; }
command -v clang >/dev/null || { echo "clang not found: run xcode-select --install" >&2; exit 1; }

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

clang -O2 -Wall \
  -DMYNAH_PYTHON="\"$PYTHON\"" \
  -DMYNAH_RUN_PY="\"$ROOT/run.py\"" \
  -DMYNAH_PROJECT_ROOT="\"$ROOT\"" \
  -o "$APP/Contents/MacOS/Mynah" "$ROOT/macos/launcher.c"

# App icon from the installer artwork (best effort).
ICONSET="$(mktemp -d)/Mynah.iconset"
mkdir -p "$ICONSET"
if for s in 16 32 128 256 512; do
     sips -z $s $s "$ROOT/installer/assets/mynah-logo.png" --out "$ICONSET/icon_${s}x${s}.png" >/dev/null &&
     sips -z $((s*2)) $((s*2)) "$ROOT/installer/assets/mynah-logo.png" --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
   done && iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/Mynah.icns"; then
  ICON_KEY="<key>CFBundleIconFile</key><string>Mynah</string>"
else
  ICON_KEY=""
fi

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>com.github.ba1lly.mynah</string>
  <key>CFBundleName</key><string>Mynah</string>
  <key>CFBundleDisplayName</key><string>Mynah</string>
  <key>CFBundleExecutable</key><string>Mynah</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
  $ICON_KEY
  <key>NSMicrophoneUsageDescription</key>
  <string>Mynah records your microphone during Discord calls you choose to record.</string>
  <key>NSAudioCaptureUsageDescription</key>
  <string>Mynah records Discord's audio (the other people in your call) to transcribe calls you choose to record.</string>
</dict></plist>
PLIST

# Ad-hoc signature: enough for macOS to remember the permissions you grant.
codesign --force --sign - "$APP" >/dev/null

echo "Built $APP"
echo "Open it from Finder, or: open \"$APP\""
