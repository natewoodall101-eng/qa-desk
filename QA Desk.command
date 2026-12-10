#!/bin/zsh
# Double-click to open QA Desk in your browser.
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! curl -s -o /dev/null http://127.0.0.1:8878/; then
  (sleep 2; open http://127.0.0.1:8878) &
  exec .venv/bin/python app.py
else
  open http://127.0.0.1:8878
fi
