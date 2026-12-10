#!/bin/bash
set -euo pipefail

if [[ "$(uname -s)" != Darwin ]]; then
    echo "Run this installer on the Mac where you want to use QA Desk." >&2
    exit 1
fi

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
project="$(cd "$(dirname "$0")" && pwd)"
runtime="$HOME/Library/Application Support/QA Desk"
app="$HOME/Applications/QA Desk.app"

for dependency in python3.12 ffmpeg ffprobe; do
    if ! command -v "$dependency" >/dev/null; then
        echo "Missing $dependency. Run brew install python@3.12 ffmpeg exiftool, then retry." >&2
        exit 1
    fi
done

mkdir -p "$runtime" "$HOME/Applications"
python3.12 -m venv "$runtime/.venv"
"$runtime/.venv/bin/python" -m pip install -r "$project/requirements.txt"
"$runtime/.venv/bin/python" -c 'import cv2, c2pa, mediapipe'
for file in app.py analyze.py check.py duplicate.py ingest.py known_words.txt page.html; do
    cp "$project/$file" "$runtime/$file"
done

staging="$(mktemp -d)"
trap 'rm -rf "$staging"' EXIT
/usr/bin/osacompile -o "$staging/QA Desk.app" "$project/macos/QA-Desk.applescript"
resources="$staging/QA Desk.app/Contents/Resources"
cp "$project/macos/launch.sh" "$resources/launch.sh"
/usr/bin/ditto "$staging/QA Desk.app" "$app"
echo "Installed $app"
