"""Scan MP4/MOV sources and make verified, same-size metadata-only copies."""
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from collections import Counter

import check

EXTENSIONS = {".mp4", ".mov"}
LOCATION = {"©xyz", "com.apple.quicktime.location.ISO6709"}
COORDINATES = re.compile(rb"[+-]\d{2,6}(?:\.\d+)?[+-]\d{3,7}(?:\.\d+)?(?:[+-]\d+(?:\.\d+)?)?/?")
SCHOOL_FIELDS = {
    "org.qadesk.school.synthetic_origin": b"classroom-simulated-origin-v1",
    "org.qadesk.school.synthetic_history": b"classroom-simulated-history-v1",
}
CHUNK = 1024 * 1024


def scan(path):
    with open(path, "rb") as source:
        size = os.fstat(source.fileno()).st_size
        boxes = []
        check.bmff_boxes(source, 0, size, 0, boxes, size)
    top = [box for box in boxes if box[0] == 0]
    if not {b"moov", b"mdat"}.issubset(box[1] for box in top):
        raise ValueError("Select a supported MP4 or MOV file.")
    if any(box[6] or box[1] == b"!bad" for box in boxes):
        raise ValueError("The video container is damaged or truncated.")
    report = check.to_dict(check.inspect(path))
    report["c2pa"] = credentials(path)
    if report["c2pa"]["protect"] and shutil.which("c2patool"):
        report["c2patool"] = inspect_with_c2patool(path)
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
    report["technical"] = probe(path)
    if shutil.which("exiftool"):
        report["exiftool"] = tool_json(["exiftool", "-j", "-G1", "-a", os.path.abspath(path)])[0]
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


def inspect_with_c2patool(path):
    with tempfile.TemporaryDirectory() as directory:
        settings = os.path.join(directory, "settings.toml")
        with open(settings, "w", encoding="utf-8") as file:
            file.write("[verify]\nremote_manifest_fetch = false\nocsp_fetch = false\n")
        try:
            return tool_json(["c2patool", os.path.abspath(path), "--settings", settings])
        except ValueError:
            return {"status": "c2patool could not validate the embedded credential"}


def verify_playback(path):
    command = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", os.path.abspath(path),
               "-map", "0:v", "-map", "0:a?", "-f", "null", "-"]
    try:
        subprocess.run(command, capture_output=True, check=True, timeout=600)
    except FileNotFoundError as error:
        raise ValueError("FFmpeg is required to verify playback.") from error
    except subprocess.TimeoutExpired as error:
        raise ValueError("FFmpeg did not finish verifying playback within 10 minutes.") from error
    except subprocess.CalledProcessError as error:
        raise ValueError("FFmpeg could not decode the duplicate for playback.") from error


def digest(path):
    result = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(CHUNK), b""):
            result.update(chunk)
    return result.hexdigest()


def tool_json(command):
    try:
        result = subprocess.run(command, capture_output=True, check=True, timeout=60)
        return json.loads(result.stdout)
    except FileNotFoundError as error:
        raise ValueError(f"{command[0]} is required. Install it and reopen QA Desk.") from error
    except (subprocess.SubprocessError, ValueError) as error:
        raise ValueError(f"{command[0]} could not inspect this video.") from error


def probe(path):
    result = tool_json(["ffprobe", "-v", "error", "-show_format", "-show_streams",
                        "-show_data_hash", "sha256", "-of", "json", os.path.abspath(path)])
    if not any(stream["codec_type"] == "video" for stream in result.get("streams", [])):
        raise ValueError("The container has no video stream.")
    return result


def metadata_edits(source, boxes):
    """Replace only supported fields, keeping all container and media offsets fixed."""
    parents = []
    edits = []
    metadata = {}
    for box in boxes:
        depth, kind, offset, size, _, header, _ = box
        parents = parents[:depth]
        trail = tuple(parent[1] for parent in parents)
        if depth != len(parents) or (parents and offset + size > parents[-1][2] + parents[-1][3]):
            raise ValueError("A media box extends beyond its parent.")
        if kind == b"\xa9xyz" and trail == (b"moov", b"udta") and 4 < size - header <= 256:
            source.seek(offset + header)
            body = source.read(size - header)
            length = int.from_bytes(body[:2], "big")
            if length == len(body) - 4 and COORDINATES.fullmatch(body[4:]):
                edits.extend(((offset + 4, b"free"), (offset + header, bytes(size - header))))
        if trail in ((b"moov", b"meta"), (b"moov", b"udta", b"meta")):
            metadata.setdefault(parents[-1][2], []).append(box)
        parents.append(box)

    for siblings in metadata.values():
        keys = [box for box in siblings if box[1] == b"keys"]
        items = [box for box in siblings if box[1] == b"ilst"]
        if len(keys) == len(items) == 1:
            edits.extend(classroom_edits(source, keys[0], items[0]))
    return sorted(edits)


def classroom_edits(source, key_box, list_box):
    _, _, offset, size, _, header, _ = key_box
    if not 8 <= size - header <= CHUNK:
        return []
    source.seek(offset + header)
    keys = source.read(size - header)
    if keys[:4] != bytes(4):
        return []
    count = int.from_bytes(keys[4:8], "big")
    cursor = 8
    candidates = {}
    for index in range(1, count + 1):
        if cursor + 8 > len(keys):
            return []
        length, namespace = struct.unpack_from(">I4s", keys, cursor)
        if length < 8 or cursor + length > len(keys):
            return []
        name = keys[cursor + 8:cursor + length].decode("ascii", "replace")
        if namespace == b"mdta" and name in SCHOOL_FIELDS:
            candidates[index] = (name, offset + header + cursor + 8, length - 8)
        cursor += length
    if cursor != len(keys) or not candidates:
        return []

    _, _, offset, size, _, header, _ = list_box
    cursor = offset + header
    end = offset + size
    found = {}
    while cursor + 8 <= end:
        source.seek(cursor)
        length, index = struct.unpack(">II", source.read(8))
        if length < 8 or cursor + length > end:
            return []
        if index in candidates:
            name, key_offset, key_length = candidates[index]
            value = SCHOOL_FIELDS[name]
            expected = struct.pack(">I4sII", 16 + len(value), b"data", 1, 0) + value
            if index in found or length != 8 + len(expected) or source.read(len(expected)) != expected:
                return []
            found[index] = [(key_offset, bytes(key_length)), (cursor + 4, b"free"),
                            (cursor + 8, bytes(len(expected)))]
        cursor += length
    if cursor != end:
        return []
    return [edit for edits in found.values() for edit in edits]


def transfer(source, dest, count, expected, replacement=None):
    while count:
        data = source.read(min(count, CHUNK))
        if not data:
            raise ValueError("The source ended during verification.")
        output = data if replacement is None else replacement
        dest.write(output)
        expected.update(output)
        count -= len(data)


def create(path, destination, expected_source, progress=None):
    with open(destination, "xb") as output:
        try:
            return create_verified(path, destination, output, expected_source, progress)
        except Exception:
            output.close()
            os.remove(destination)
            raise


def create_verified(path, destination, output, expected_source, progress):
    if progress:
        progress(0.1, "Scanning source metadata")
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
    if progress:
        progress(0.3, "Creating duplicate")
    with open(path, "rb") as source:
        edits = [] if protected or uncertain else metadata_edits(source, boxes)
        source.seek(0)
        expected = hashlib.sha256()
        for offset, replacement in edits:
            transfer(source, output, offset - source.tell(), expected)
            transfer(source, output, len(replacement), expected, replacement)
        transfer(source, output, os.path.getsize(path) - source.tell(), expected)
    output.flush()
    if progress:
        progress(0.55, "Comparing source and duplicate")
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
    if before["technical"]["streams"] != after["technical"]["streams"]:
        raise ValueError("FFprobe reported a change to the video or audio streams.")
    if before["technical"]["format"]["format_name"] != after["technical"]["format"]["format_name"]:
        raise ValueError("FFprobe reported a change to the container format.")
    if progress:
        progress(0.75, "Checking playback")
    verify_playback(destination)
    return {
        "source": before,
        "playback_verified": True,
        "container_changed": False,
        "duplicate": after,
        "status": ("Selected metadata removed" if edits else
                   "Exact copy to preserve source indicators" if protected else
                   "Exact copy because metadata could not be safely changed" if uncertain else
                   "Exact copy. No supported classroom or location fields found."),
        "removed": list((all_tags(before) - all_tags(after)).elements()),
        "retained": list((all_tags(before) & all_tags(after)).elements()),
        "exact_copy": before["sha256"] == after["sha256"],
    }


def all_tags(report):
    return Counter((tag["where"], tag["key"], tag["value"]) for tag in report["tags"])


def ordinary_tags(report):
    return Counter({tag: count for tag, count in all_tags(report).items() if tag[1] not in LOCATION and tag[1] not in SCHOOL_FIELDS})


def source_indicators(report):
    return [item for item in report["fingerprints"] if item["type"] != "location"]
