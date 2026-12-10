# QA Desk

Local picture-quality checks and verified classroom video duplicates for macOS (Python 3.10+ for credential verification).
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

## Classroom duplicate experiment

Install FFmpeg and FFprobe before launching QA Desk. Install ExifTool for an
additional read-only metadata inventory and a current c2patool release with
`--settings` support for a second C2PA report. QA Desk uses its Python C2PA
validator for the export decision. Credential validation runs with remote
manifest fetching and online revocation checks disabled. The desktop launcher
includes the default Apple Silicon and Intel Homebrew binary locations.

Choose **Scan source and create duplicate**, select an MP4 or MOV, and click
**Process File**. After QA Desk checks the duplicate, choose **Export verified
duplicate**. The original and export hashes appear in the comparison.
Successful exports are stored under `reports/exports/`.

The processor edits selected metadata boxes in a separate file and keeps their
sizes and offsets fixed. This avoids a remux for the supported fields. FFprobe
compares stream properties and FFmpeg decodes the duplicate to check playback.
Files with detected origin disclosures receive an exact copy. The same fallback
applies when C2PA inspection is unavailable.

### Reproduce the experiment

```sh
.venv/bin/python -m unittest discover -s tests -v
```

The tests generate the reference, GPS, synthetic-marker, and alternate-encoder
videos locally. To keep the fixtures for use in the interface:

```sh
mkdir -p classroom-fixtures
PYTHONPATH=tests .venv/bin/python -c 'from pathlib import Path; from test_duplicate import build_fixtures; build_fixtures(Path("classroom-fixtures"))'
```

Set `QA_DESK_SIGNED_SAMPLE` to the path of a signed MP4 to also run the signed
fixture check. The [C2PA SDK's signed test video](https://github.com/contentauth/c2pa-rs/blob/main/sdk/tests/fixtures/video1.mp4)
uses a test signer and can be inspected locally after downloading it.

| Fixture | Observed result |
| --- | --- |
| Ordinary MOV | The legacy QuickTime GPS field was removed. |
| Synthetic MP4 | Both `org.qadesk.school` fields were removed. Their keys and fixed fixture values were absent from the resulting file bytes. |
| Reference and alternate encoder | Exact copies. FFprobe still identified the alternate MPEG-4 encoder. |
| MP4 with a third-party AIGC indicator | Exact copy, including the third-party indicator. |
| Signed C2PA MP4 | Exact copy. The Python validator reported a valid credential with an untrusted test signer. |

The automated comparisons found matching encoded stream and decoded frame
hashes on the generated fixtures. The supported privacy field is legacy
QuickTime GPS, and the supported test fields are the two namespaced keys with
their exact classroom values. A file with no detected source indicators has
unknown origin.

## Install the double-click launcher on macOS

Install [Homebrew](https://brew.sh/) if you do not already have it. Open
Terminal and run these commands from this project folder:

```sh
brew install python@3.12 ffmpeg exiftool
bash install-macos.sh
```

Open Finder, choose **Go → Go to Folder**, and enter
`~/Applications/QA Desk.app`. Double-click QA Desk to open its local interface
in your default browser. The installer builds the launcher with macOS's
AppleScript compiler. The local runtime and exports live under
`~/Library/Application Support/QA Desk`. Startup errors are recorded in
`~/Library/Logs/QA Desk.log`. After installation, normal use works offline.

To run a sample through the app, generate the classroom fixtures using the
installed runtime from this project folder:

```sh
mkdir -p classroom-fixtures
PYTHONPATH=tests "$HOME/Library/Application Support/QA Desk/.venv/bin/python" \
  -c 'from pathlib import Path; from test_duplicate import build_fixtures; build_fixtures(Path("classroom-fixtures"))'
```

Open `classroom-fixtures/synthetic.mp4` in QA Desk, click **Process File**,
and expand **Removed fields** to see both synthetic values. Export the
duplicate and open it from your downloads to confirm playback.
