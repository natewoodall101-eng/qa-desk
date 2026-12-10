#!/bin/bash
set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
runtime="$HOME/Library/Application Support/QA Desk"
log="$HOME/Library/Logs/QA Desk.log"
url=http://127.0.0.1:8878

ready() {
    curl -fsS --max-time 1 "$url/health" 2>/dev/null | grep -qx 'qa-desk-ready'
}

if ! ready; then
    if [[ ! -x "$runtime/.venv/bin/python" || ! -f "$runtime/app.py" ]]; then
        echo "Run install-macos.sh once from the QA Desk project folder to install the local runtime." >&2
        exit 1
    fi
    if curl -sS --max-time 1 "$url/" >/dev/null 2>&1; then
        echo "Port 8878 is occupied. Close any older QA Desk Terminal session or other app using that port, then reopen QA Desk." >&2
        exit 1
    fi

    mkdir -p "$(dirname "$log")"
    cd "$runtime"
    PORT=8878 nohup "$runtime/.venv/bin/python" -u "$runtime/app.py" </dev/null >>"$log" 2>&1 &
    for attempt in {1..30}; do
        if ready; then
            break
        fi
        sleep 0.5
    done
fi

if ! ready; then
    echo "QA Desk did not start. See $log for the startup error." >&2
    exit 1
fi

open "$url/"
