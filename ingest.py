#!/usr/bin/env python3
"""QA Desk ingest: identify a media file and record its provenance.

Read-only. Reuses the AI Marker Check reader (~/Movies/ai-marker-check/check.py)
so there is one provenance parser, not two. The record written here is what a
later export step must be able to reproduce: every AI label, C2PA / AIGC record
and metadata tag the file carried when it came in.
"""
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MARKER_CHECK = os.environ.get("AI_MARKER_CHECK", os.path.join(os.path.dirname(HERE), "ai-marker-check"))
sys.path.insert(0, HERE if os.path.exists(os.path.join(HERE, "check.py")) else MARKER_CHECK)
import check  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".3gp"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".avif", ".tif", ".tiff", ".gif"}


def kind_of(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in VIDEO_EXT:
        return "video"
    if ext in IMAGE_EXT:
        return "image"
    return "other"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ingest(path, name=None):
    """Return the provenance record for one file. Never modifies the file."""
    rep = check.inspect(path)
    d = check.to_dict(rep)
    d["name"] = name or os.path.basename(path)
    return {
        "name": d["name"],
        "sha256": sha256(path),
        "size": os.path.getsize(path),
        "media_kind": kind_of(name or path),
        "read_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "markers": d,
    }


def save(record, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "provenance.json")
    with open(p, "w") as f:
        json.dump(record, f, indent=1)
    return p


if __name__ == "__main__":
    for a in sys.argv[1:]:
        r = ingest(a)
        print(r["name"], r["sha256"][:12], r["markers"]["verdict"], "-", r["markers"]["verdict_text"])
