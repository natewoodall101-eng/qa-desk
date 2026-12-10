"""Scan MP4/MOV sources and make verified, same-size metadata-only copies."""
import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timedelta, timezone
from collections import Counter

import check

EXTENSIONS = {".mp4", ".mov"}
LOCATION = {"©xyz", "com.apple.quicktime.location.ISO6709"}
COORDINATES = re.compile(rb"[+-]\d{2,6}(?:\.\d+)?[+-]\d{3,7}(?:\.\d+)?(?:[+-]\d+(?:\.\d+)?)?/?")
CHUNK = 1024 * 1024


def scan(path):
    with open(path, "rb") as source:
        size = os.fstat(source.fileno()).st_size
        boxes = []
        check.bmff_boxes(source, 0, size, 0, boxes, size)
    top = [box for box in boxes if box[0] == 0]
    if not {b"moov", b"mdat"}.issubset(box[1] for box in top):
        raise ValueError("Select a supported MP4 or MOV file.")
    report = check.to_dict(check.inspect(path))
    report["c2pa"] = credentials(path)
    with open(path, "rb") as source:
        for _, kind, offset, size, _, header, _ in boxes:
            if kind not in {b"mvhd", b"tkhd", b"mdhd"} or size < header + 12:
                continue
            source.seek(offset + header)
            version = source.read(4)[0]
            width = {0: 4, 1: 8}.get(version)
            if width is None or size < header + 4 + 2 * width:
                continue
            for key in ("creation time", "modification time"):
                value = int.from_bytes(source.read(width), "big")
                if 0 < value < 250_000_000_000:
                    date = datetime(1904, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=value)
                    report["tags"].append({"where": kind.decode("ascii"), "key": key,
                                           "value": date.isoformat()})
    report["sha256"] = digest(path)
    return report, boxes


def credentials(path):
    try:
        import c2pa
    except (ImportError, OSError):
        return {"status": "Validator unavailable", "protect": True}
    try:
        settings = {"verify": {"verify_after_reading": True, "remote_manifest_fetch": False,
                               "ocsp_fetch": False}}
        with c2pa.Reader(os.fspath(path), context=c2pa.Context.from_dict(settings)) as reader:
            store = json.loads(reader.json())
    except c2pa.C2paError.ManifestNotFound:
        return {"status": "No readable embedded manifest found", "protect": False}
    except (c2pa.C2paError, ValueError) as error:
        return {"status": f"Validation unavailable ({type(error).__name__})", "protect": True}

    active = store.get("active_manifest")
    manifest = store.get("manifests", {}).get(active, {})
    state = store.get("validation_state")
    status = {
        "Trusted": "Valid credential with a trusted signer",
        "Valid": "Valid credential with an untrusted signer",
        "Invalid": "Credential failed validation",
    }.get(state, "Credential validation status unavailable")
    return {
        "status": status,
        "protect": True,
        "manifest": active,
        "signature": manifest.get("signature_info"),
        "history": [a for a in manifest.get("assertions", [])
                    if a.get("label", "").startswith("c2pa.actions")],
        "validation": store.get("validation_results"),
    }


def digest(path):
    result = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(CHUNK), b""):
            result.update(chunk)
    return result.hexdigest()


def location_edits(source, boxes):
    """Return same-length replacements for structurally recognized GPS atoms."""
    parents = []
    edits = []
    for depth, kind, offset, size, _, header, _ in boxes:
        parents = parents[:depth]
        trail = tuple(box[0] for box in parents)
        if kind == b"\xa9xyz" and trail == (b"moov", b"udta") and 4 < size - header <= 256:
            source.seek(offset + header)
            body = source.read(size - header)
            length = int.from_bytes(body[:2], "big")
            if length == len(body) - 4 and COORDINATES.fullmatch(body[4:]):
                edits.append((offset + 4, b"free", offset + header, size - header))
        parents.append((kind, offset + size))
        if depth and offset + size > parents[-2][1]:
            raise ValueError("A media box extends beyond its parent.")
    return edits


def transfer(source, dest, count, expected, replacement=None):
    while count:
        data = source.read(min(count, CHUNK))
        if not data:
            raise ValueError("The source ended during verification.")
        output = data if replacement is None else replacement
        dest.write(output)
        expected.update(output)
        count -= len(data)


def create(path, destination, expected_source):
    before, boxes = scan(path)
    if before["sha256"] != expected_source:
        raise ValueError("The file differs from the scanned source. Scan it again.")
    top = [box for box in boxes if box[0] == 0]
    protected = before["c2pa"]["protect"] or before["verdict"] != "CLEAN" or any(
        box[1] in {b"uuid", b"XMP_", b"jumb", b"XMP "} for box in boxes
    ) or any(tag["where"].startswith("XMP") for tag in before["tags"])
    uncertain = bool(before["notes"]) or any(
        box[1] == b"!bad" or box[6] for box in boxes
    ) or sum(box[3] for box in top) != os.path.getsize(path)
    with open(path, "rb") as source, open(destination, "xb") as output:
        edits = [] if protected or uncertain else location_edits(source, boxes)
        source.seek(0)
        expected = hashlib.sha256()
        for offset, kind, payload, length in edits:
            transfer(source, output, offset - source.tell(), expected)
            transfer(source, output, 4, expected, kind)
            transfer(source, output, payload - source.tell(), expected)
            transfer(source, output, length, expected, bytes(length))
        transfer(source, output, os.path.getsize(path) - source.tell(), expected)
    after, _ = scan(destination)
    if after["sha256"] != expected.hexdigest() or digest(path) != expected_source:
        raise ValueError("Duplicate verification failed.")
    if edits and (before["c2pa"] != after["c2pa"] or before["labels"] != after["labels"] or
                  source_indicators(before) != source_indicators(after) or
                  ordinary_tags(before) != ordinary_tags(after)):
        shutil.copyfile(path, destination)
        after, _ = scan(destination)
        if after["sha256"] != expected_source:
            raise ValueError("Exact-copy verification failed.")
        edits = []
        uncertain = True
    return {
        "source": before,
        "duplicate": after,
        "status": ("Location metadata removed" if edits else
                   "Exact copy to preserve source indicators" if protected else
                   "Exact copy because metadata could not be safely changed" if uncertain else
                   "Exact copy. No supported location metadata found."),
        "removed": list((all_tags(before) - all_tags(after)).elements()),
        "retained": list((all_tags(before) & all_tags(after)).elements()),
        "exact_copy": before["sha256"] == after["sha256"],
    }


def all_tags(report):
    return Counter((tag["where"], tag["key"], tag["value"]) for tag in report["tags"])


def ordinary_tags(report):
    return Counter({tag: count for tag, count in all_tags(report).items() if tag[1] not in LOCATION})


def source_indicators(report):
    return [item for item in report["fingerprints"] if item["type"] != "location"]
