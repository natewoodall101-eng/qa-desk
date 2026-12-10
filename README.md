# QA Desk

Local, read-only quality check for videos and images (macOS, Python 3.9+).
Drop a file on the page and it shows what to look at: flicker, shimmer,
sudden changes, camera jitter, soft and repeated frames, hands, faces,
on-screen text, size and compression, plus the AI labels the file carries.

Two rules are part of the design:

1. Provenance is read and saved, never removed or changed.
2. No AI detector is ever run or used as a target. Quality is measured with quality metrics only.

## Run

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/python app.py        # then open http://127.0.0.1:8878

Or double-click `QA Desk.command`.

Command line: `.venv/bin/python analyze.py FILE` and
`.venv/bin/python analyze.py --baseline FOLDER` (measures a library so reports can say what is normal).

## Files

- `ingest.py` – file fingerprint + provenance record (uses `check.py`, the AI marker reader)
- `analyze.py` – all the measurements and the flag rules (thresholds are near the top of each section)
- `app.py` – local server and job queue
- `page.html` – the page
- `known_words.txt` – brand names the text check should accept

Reports are written to `reports/<id>/` (report.json, provenance.json, flagged frames).
Hands note: the detector cannot count fingers; it flags hands it loses or cannot make sense of.

## Verified duplicate export

Choose **Scan source and create duplicate**, then select an MP4 or MOV.
Review the source scan, choose **Create duplicate**, and export the verified
file from the comparison. QA Desk removes recognized legacy QuickTime GPS
fields when the source scan permits it. It preserves track data and media bytes
and checks both file hashes. Sources with detected provenance markers or
ambiguous structure receive a byte-for-byte copy. The scan reports embedded C2PA validation, signer trust, and recorded actions.
Credential verification requires Python 3.10+ and uses local data, with remote
manifest fetching and online revocation checks disabled. If the validator is
unavailable, QA Desk exports a byte-for-byte copy.
Export files are stored locally under `reports/exports/`.
