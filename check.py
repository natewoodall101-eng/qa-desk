#!/usr/bin/env python3
"""AI marker check v2: what a media file tells platforms about where it came from.

Reads the file's metadata (never the pixels) and reports every label a platform
can read automatically on upload:

  C2PA / Content Credentials   signed provenance record (OpenAI, Google, Adobe,
                               ElevenLabs, Meta...), incl. digitalSourceType
  IPTC / XMP DigitalSourceType trainedAlgorithmicMedia = "made by AI"
  China AIGC label (GB 45438)  {"Label":"1","ContentProducer":...} (Elyum, Chinese apps)
  TikTok aigc_info             {"aigc_label_type":N}, 0 = none, non-zero = AI label
  CapCut AI-usage record       is_use_ai_video_generation, is_use_voice_clone ...
  AI tool names / AI text      "AI-generated with ...", Midjourney, SD 'parameters'...
  plus fingerprints            encoder, editor, camera/phone, GPS location

Formats: MP4 / MOV / M4V / M4A / HEIC / AVIF (full parse), JPEG, PNG, WebP (full
parse), anything else (raw text scan, lower confidence).

It cannot see invisible pixel watermarks (SynthID, Video Seal, Stable Signature)
or what a platform's AI classifier thinks of the footage itself.

Usage:
  python3 check.py FILE_OR_FOLDER [...]     (folders are scanned recursively)
  python3 check.py                          (then drag files in and press Enter)
  -v   full detail for every file, even in folder mode
  -a   also print every metadata tag found
Exit code: 2 if any file carries an AI label, 0 if none, 1 on read errors only.
"""
import json
import os
import re
import shlex
import struct
import sys
import zlib

MEDIA_EXT = {".mp4", ".mov", ".m4v", ".m4a", ".3gp", ".heic", ".heif", ".avif",
             ".jpg", ".jpeg", ".png", ".webp", ".gif", ".webm", ".mkv", ".mp3",
             ".wav", ".tif", ".tiff"}

# ---------------------------------------------------------------- findings

class Report:
    def __init__(self, path):
        self.path = path
        self.kind = "?"
        self.labels = []      # (strength, source, detail)  strength: "AI" | "PROV" | "INFO"
        self.tools = []       # (category, detail)
        self.tags = []        # (where, key, value) raw metadata
        self.notes = []
        self.structure = ""
        self.ilst_items = set()

    def label(self, strength, source, detail):
        item = (strength, source, detail)
        if item not in self.labels:
            self.labels.append(item)

    def tool(self, cat, detail):
        item = (cat, detail.strip()[:160])
        if item not in self.tools:
            self.tools.append(item)

    def tag(self, where, key, value):
        if isinstance(value, bytes):
            value = value.decode("utf-8", "replace")
        value = value.replace("\x00", "").strip()
        if value:
            self.tags.append((where, key, value))

    @property
    def verdict(self):
        if any(s == "AI" for s, _, _ in self.labels):
            return "AI"
        if any(s == "PROV" for s, _, _ in self.labels):
            return "PROV"
        if any(c == "ai tool" for c, _ in self.tools):
            return "NAMED"
        return "CLEAN"

# ---------------------------------------------------------------- text analysis
# Run on every *metadata value* (never on compressed picture data).

TOOL_PATTERNS = [
    ("ai tool", r"(?i)\belyum\b"),
    ("ai tool", r"(?i)\b(wan ?[0-9.]+|wanx|tongyi|alibaba ?cloud|dashscope)\b"),
    ("ai tool", r"(?i)\b(kling|kuaishou)\b"),
    ("ai tool", r"(?i)\b(veo ?[0-9]?|imagen|gemini|synthid|google ?deepmind)\b"),
    ("ai tool", r"(?i)\b(sora|dall-?e|openai|chatgpt|gpt-?image)\b"),
    ("ai tool", r"(?i)\b(runway(ml)?|gen-?[34]|luma ?ai|dream ?machine|pika|hailuo|minimax|seedance|seedream|jimeng|doubao)\b"),
    ("ai tool", r"(?i)\b(midjourney|stable ?diffusion|sdxl|flux(\.1)?|black ?forest ?labs|comfyui|automatic1111|ideogram|leonardo\.ai|firefly|krea|higgsfield|hedra|heygen|synthesia|elevenlabs|eleven ?labs|recraft|nano ?banana)\b"),
    ("editor", r"(?i)\b(capcut|jianying|vicut)\b"),
    ("editor", r"(?i)made with remotion[ 0-9.]*"),
    ("editor", r"(?i)\b(adobe premiere|premiere pro|after effects|davinci resolve|final cut|imovie|obs studio|lightroom|photoshop|canva|inshot|vn video)\b[^\x00]{0,20}"),
    ("encoder", r"\bLav[fc][0-9.]+( \w+)?"),
    ("encoder", r"x26[45] - core [0-9]+"),
    ("encoder", r"NByteVC1[-\w.]*"),
    ("encoder", r"com\.apple\.videotoolbox[\w.]*|Core Media \w+"),
    ("device", r"(?i)\b(iphone ?[0-9a-z ]*|ipad|pixel ?[0-9]+|galaxy ?[a-z0-9]+|gopro|dji ?\w*|sony|canon|nikon|fujifilm)\b"),
]
AI_TEXT = re.compile(r"(?i)(ai[- ]generated|generated (by|with) ai|made with ai|ai[- ]created|created (with|by) ai|synthetic (media|content))")
SD_PARAMS = re.compile(r"Steps: \d+, Sampler: ")


def analyse_value(rep, where, key, value):
    """Look at one metadata key/value for labels and tool names."""
    k = (key or "").lower()
    v = value if isinstance(value, str) else value.decode("utf-8", "replace")

    # IPTC digital source type, wherever it shows up
    for m in re.finditer(r"(compositeWithTrainedAlgorithmicMedia|trainedAlgorithmicMedia|"
                         r"compositeSynthetic|algorithmicallyEnhanced|algorithmicMedia)", v):
        kind = m.group(1)
        strength = "AI" if kind in ("trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia",
                                    "compositeSynthetic") else "INFO"
        meaning = {"trainedAlgorithmicMedia": "fully AI-generated",
                   "compositeWithTrainedAlgorithmicMedia": "real footage edited / combined with AI",
                   "compositeSynthetic": "composite containing synthetic elements",
                   "algorithmicallyEnhanced": "algorithmically enhanced (not generative)",
                   "algorithmicMedia": "made by an algorithm, not trained AI"}[kind]
        rep.label(strength, f"IPTC DigitalSourceType ({where})", f"{kind}: {meaning}")

    # China AIGC implicit label (GB 45438-2025)
    if '"Label"' in v and ("ContentProducer" in v or "ProduceID" in v):
        try:
            j = json.loads(v[v.index("{"):v.rindex("}") + 1])
        except Exception:
            j = {}
        lab = str(j.get("Label", "?"))
        meaning = {"1": "AI-generated", "2": "possibly AI-generated", "3": "suspected AI-generated"}.get(lab, "label value " + lab)
        prod = j.get("ContentProducer", "?")
        signed = " (signed)" if j.get("ReservedCode1") else ""
        rep.label("AI", f"China AIGC label ({where})", f"Label={lab} ({meaning}), producer={prod}{signed}")
    elif k.endswith("aigc") or k == "aigc":
        rep.label("AI", f"AIGC key ({where})", v[:120])

    # TikTok
    m = re.search(r'"aigc_label_type"\s*:\s*(\d+)', v)
    if m:
        n = int(m.group(1))
        if n == 0:
            rep.label("INFO", f"TikTok aigc_info ({where})", "aigc_label_type=0: TikTok did NOT mark it as AI")
        else:
            rep.label("AI", f"TikTok aigc_info ({where})", f"aigc_label_type={n}: TikTok marked it as AI-generated")

    # CapCut AI usage record
    if '"is_use_ai' in v or '"is_ai_lyric"' in v or '"product":"vicut"' in v:
        try:
            j = json.loads(v[v.index("{"):v.rindex("}") + 1])
            d = j.get("data", j)
        except Exception:
            d = dict((a, b) for a, b in re.findall(r'"(is_[a-z_]+)"\s*:\s*"?(\d)', v))
        on = [a for a, b in d.items() if a.startswith("is_") and str(b) not in ("0", "", "False", "None")]
        ai_on = [a for a in on if re.search(r"ai|clone|lyric", a)]
        other = [a for a in on if a not in ai_on]
        rep.tool("editor", "CapCut (wrote its export record)")
        if ai_on:
            rep.label("AI", f"CapCut AI-usage record ({where})", "AI features flagged ON: " + ", ".join(ai_on))
        else:
            rep.label("INFO", f"CapCut AI-usage record ({where})", "present, all AI flags = 0")
        if other:
            rep.label("INFO", f"CapCut feature flags ({where})", "non-AI features used: " + ", ".join(other))

    # TikTok/CapCut video id
    if re.match(r"vid:v\w{10,}", v):
        rep.tool("platform", "TikTok / ByteDance video id (downloaded from TikTok)")

    if AI_TEXT.search(v):
        rep.label("AI", f"AI text ({where}{': ' + key if key else ''})", v[:140])
    if SD_PARAMS.search(v) or k in ("parameters", "prompt", "workflow", "sd-metadata", "invokeai_metadata", "dream"):
        if k in ("prompt", "workflow") and "{" in v:
            rep.label("AI", f"ComfyUI data ({where}: {key})", v[:100])
        elif SD_PARAMS.search(v) or k in ("parameters", "sd-metadata", "invokeai_metadata", "dream"):
            rep.label("AI", f"Stable Diffusion data ({where}: {key})", v[:100])

    # GPS location
    if re.fullmatch(r"[+-]\d+\.\d+[+-]\d+\.\d+([+-][\d.]+)?/?", v.strip()):
        rep.tool("location", f"GPS {v.strip()}")

    for cat, rx in TOOL_PATTERNS:
        m = re.search(rx, v)
        if m:
            rep.tool(cat, m.group(0))


# Strong signatures that are safe to look for in raw bytes (long, specific).
RAW_SIGNATURES = [
    (rb"c2pa\.(claim|assertions|signature|actions|hash)", "C2PA structures in raw data"),
    (rb"trainedAlgorithmicMedia", "IPTC trainedAlgorithmicMedia in raw data"),
    (rb'\{"Label":"\d","ContentProducer"', "China AIGC label in raw data"),
    (rb'"aigc_label_type":\s*[1-9]', "TikTok AI label in raw data"),
    (rb'"is_use_ai_[a-z_]+":"?1', "CapCut AI flag in raw data"),
    (rb"(?i)ai-generated with", "'AI-generated with' text in raw data"),
]


def raw_text_runs(data, minlen=6):
    return [m.decode("latin1") for m in re.findall(rb"[\x20-\x7e]{%d,}" % minlen, data)]

# ---------------------------------------------------------------- C2PA

def cbor_text_after(blob, key):
    """Pull short CBOR text strings that follow a CBOR text key (good enough for C2PA labels)."""
    out = []
    kb = key.encode()
    hdr = bytes([0x60 + len(kb)]) if len(kb) < 24 else bytes([0x78, len(kb)])
    for m in re.finditer(re.escape(hdr + kb), blob):
        p = m.end()
        if p >= len(blob):
            continue
        b = blob[p]
        if 0x60 <= b < 0x78:
            n, s = b - 0x60, p + 1
        elif b == 0x78 and p + 1 < len(blob):
            n, s = blob[p + 1], p + 2
        elif b == 0x79 and p + 2 < len(blob):
            n, s = struct.unpack(">H", blob[p + 1:p + 3])[0], p + 3
        else:
            continue
        out.append(blob[s:s + n].decode("utf-8", "replace"))
    return out


def analyse_c2pa(rep, blob, where):
    gens = set(cbor_text_after(blob, "claim_generator") + cbor_text_after(blob, "softwareAgent"))
    for g in cbor_text_after(blob, "name"):
        if len(g) < 60 and "jumbf" not in g.lower() and not g.lower().startswith("c2pa"):
            gens.add(g)
    actions = sorted(set(a.decode() for a in re.findall(rb"c2pa\.(?:created|edited|opened|placed|converted|"
                                                        rb"color_adjustments|cropped|drawing|filtered|"
                                                        rb"orientation|resized|transcoded|published|repackaged|removed)", blob)))
    custom = sorted(set(a.decode() for a in re.findall(rb"[a-z0-9]+\.[a-z_]+\.generation", blob)))
    signers = sorted(set(s.decode("latin1") for s in re.findall(rb"([A-Z][\w .,&-]{2,40}(?:Inc|LLC|Ltd|Corporation|Corp|GmbH|Limited)\.?)", blob)
                         if b"DigiCert" not in s and b"GlobalSign" not in s and b"Sectigo" not in s))
    detail = []
    if gens:
        detail.append("made by: " + ", ".join(sorted(gens))[:120])
    if actions or custom:
        detail.append("actions: " + ", ".join(actions + custom))
    if signers:
        detail.append("signed by: " + ", ".join(signers)[:120])
    rep.label("PROV", f"C2PA Content Credentials ({where})", "; ".join(detail) or "manifest present")
    for g in gens:
        analyse_value(rep, "C2PA", "generator", g)
    for m in re.finditer(rb"digitalsourcetype/([A-Za-z]+)", blob):
        analyse_value(rep, "C2PA", "digitalSourceType", m.group(1).decode())

# ---------------------------------------------------------------- XMP

def analyse_xmp(rep, text, where):
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    for m in re.finditer(r'([\w]+:[\w]+)\s*=\s*"([^"]{1,400})"', text):
        rep.tag(where, m.group(1), m.group(2))
        analyse_value(rep, where, m.group(1), m.group(2))
    for m in re.finditer(r"<([\w]+:[\w]+)>([^<]{1,400})</\1>", text):
        rep.tag(where, m.group(1), m.group(2))
        analyse_value(rep, where, m.group(1), m.group(2))
    for m in re.finditer(r'rdf:resource="([^"]+)"', text):
        analyse_value(rep, where, "resource", m.group(1))

# ---------------------------------------------------------------- Exif (TIFF)

EXIF_TAGS = {0x010E: "ImageDescription", 0x010F: "Make", 0x0110: "Model", 0x0131: "Software",
             0x013B: "Artist", 0x8298: "Copyright", 0x9286: "UserComment", 0x9C9C: "XPComment",
             0x9C9B: "XPTitle", 0xA433: "LensMake", 0xA434: "LensModel", 0x9003: "DateTimeOriginal"}


def analyse_exif(rep, data, where="Exif"):
    if data[:6] == b"Exif\x00\x00":
        data = data[6:]
    if len(data) < 8 or data[:2] not in (b"II", b"MM"):
        return
    e = "<" if data[:2] == b"II" else ">"

    def ifd(off, depth=0):
        if depth > 4 or off + 2 > len(data):
            return
        n = struct.unpack(e + "H", data[off:off + 2])[0]
        for i in range(min(n, 500)):
            p = off + 2 + i * 12
            if p + 12 > len(data):
                return
            tag, typ, cnt = struct.unpack(e + "HHI", data[p:p + 8])
            if tag in (0x8769,):  # Exif sub-IFD
                ifd(struct.unpack(e + "I", data[p + 8:p + 12])[0], depth + 1)
                continue
            if tag == 0x8825:
                rep.tool("location", "GPS coordinates in Exif")
                continue
            if tag not in EXIF_TAGS or typ not in (1, 2, 7):
                continue
            ln = cnt
            raw = data[p + 8:p + 8 + ln] if ln <= 4 else data[struct.unpack(e + "I", data[p + 8:p + 12])[0]:][:ln]
            if tag == 0x9286 and raw[:8] in (b"ASCII\x00\x00\x00", b"UNICODE\x00", b"\x00" * 8):
                raw = raw[8:].decode("utf-16-le" if raw[:7] == b"UNICODE" else "latin1", "replace").encode()
            if tag in (0x9C9C, 0x9C9B):
                raw = raw.decode("utf-16-le", "replace").encode()
            val = raw.decode("utf-8", "replace").strip("\x00 ")
            rep.tag(where, EXIF_TAGS[tag], val)
            analyse_value(rep, where, EXIF_TAGS[tag], val)

    try:
        ifd(struct.unpack(e + "I", data[4:8])[0])
    except Exception as ex:
        rep.notes.append(f"Exif partly unreadable ({ex})")

# ---------------------------------------------------------------- ISO BMFF (MP4/MOV/HEIC)

XMP_UUID = bytes.fromhex("BE7ACFCB97A942E89C71999491E3AFAC")
C2PA_UUID = bytes.fromhex("D8FEC3D61B0E483C92975828877EC481")
CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"udta", b"edts", b"dinf",
              b"meta", b"ilst", b"moof", b"traf", b"mvex", b"iprp", b"ipco", b"tref", b"sinf"}
SAMPLE_TABLES = {b"stts", b"stsz", b"stz2", b"stco", b"co64", b"stss", b"ctts", b"stsc", b"sdtp",
                 b"sgpd", b"sbgp", b"elst", b"tkhd", b"mvhd", b"mdhd", b"trun", b"tfhd", b"tfdt",
                 b"sidx", b"mfra", b"tfra", b"saiz", b"saio", b"iloc", b"vmhd", b"smhd", b"dref"}
TOP_LEVEL = {b"ftyp", b"moov", b"mdat", b"free", b"skip", b"wide", b"uuid", b"pnot", b"meta",
             b"moof", b"mfra", b"sidx", b"styp", b"pdin", b"junk", b"PICT"}
MDAT_SCAN = 3_000_000


def bmff_boxes(f, start, end, depth, out, fsize):
    pos = start
    while pos + 8 <= end and depth < 16:
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            return
        size, typ = struct.unpack(">I4s", hdr)
        hlen = 8
        if size == 1:
            ext = f.read(8)
            if len(ext) < 8:
                return
            size, hlen = struct.unpack(">Q", ext)[0], 16
        elif size == 0:
            size = end - pos
        if size < hlen:
            out.append((depth, b"!bad", pos, end - pos, b"", 8, False))
            return
        truncated = pos + size > fsize
        if depth == 0 and typ not in TOP_LEVEL and (truncated or not re.fullmatch(rb"[\x20-\x7e\xa9]{4}", typ)):
            return  # not a real box: junk glued after the media, scanned separately as trailing data
        size = min(size, end - pos)
        extra = f.read(16) if typ == b"uuid" else b""
        out.append((depth, typ, pos, size, extra, hlen, truncated))
        if typ in CONTAINERS:
            child = pos + hlen
            if typ == b"meta":
                f.seek(child + 4)
                if f.read(4) != b"hdlr":      # ISO full box: skip version/flags
                    child += 4
            bmff_boxes(f, child, pos + size, depth + 1, out, fsize)
        pos += size


def parse_ilst(rep, f, boxes, i, keys):
    """ilst children: either key-index (mdta) or 4cc (iTunes/QuickTime) items holding 'data' boxes."""
    depth = boxes[i][0]
    for b in boxes[i + 1:]:
        if b[0] <= depth:
            break
        if b[0] != depth + 1:
            continue
        _, typ, pos, size, _, hlen, _ = b
        rep.ilst_items.add(pos)
        f.seek(pos + hlen)
        body = f.read(min(size - hlen, 4_000_000))
        idx = struct.unpack(">I", typ)[0]
        name = keys.get(idx) or typ.decode("latin1")
        p = 0
        while p + 16 <= len(body):
            bs, bt = struct.unpack(">I4s", body[p:p + 8])
            if bs < 8:
                break
            if bt == b"data":
                dtype = struct.unpack(">I", body[p + 8:p + 12])[0] & 0xFFFFFF
                val = body[p + 16:p + bs]
                if dtype in (13, 14, 27):
                    val = f"<image, {len(val)} bytes>".encode()
                rep.tag("ilst", name, val)
                analyse_value(rep, "MP4 tag", name, val.decode("utf-8", "replace"))
            p += bs


def check_bmff(rep, f, fsize):
    boxes = []
    bmff_boxes(f, 0, fsize, 0, boxes, fsize)
    rep.structure = " ".join(b[1].decode("latin1") for b in boxes if b[0] == 0)
    if any(b[1] == b"!bad" for b in boxes):
        rep.notes.append("file has a damaged box; read what could be read")
    if any(len(b) > 6 and b[6] for b in boxes):
        rep.notes.append("file is truncated (a box runs past the end)")
    ftyp = [b for b in boxes if b[1] == b"ftyp"]
    if ftyp:
        f.seek(ftyp[0][2] + 8)
        brand = f.read(4).decode("latin1")
        rep.kind = {"qt  ": "QuickTime MOV", "heic": "HEIC image", "mif1": "HEIF image", "avif": "AVIF image",
                    "M4A ": "M4A audio"}.get(brand, f"MP4 ({brand.strip()})")
    else:
        rep.kind = "QuickTime MOV (no ftyp)"

    keys = {}
    mdat_read = 0
    covered_end = 0
    for i, b in enumerate(boxes):
        depth, typ, pos, size, extra, hlen, _ = b
        if depth == 0:
            covered_end = max(covered_end, pos + size)
        try:
            mdat_read = bmff_one(rep, f, boxes, i, keys, mdat_read)
        except Exception as ex:
            rep.notes.append(f"skipped unreadable '{typ.decode('latin1')}' box ({type(ex).__name__})")

    # anything glued after the last box
    if covered_end < fsize:
        f.seek(covered_end)
        tail = f.read(min(fsize - covered_end, 5_000_000))
        rep.notes.append(f"{fsize - covered_end} extra bytes after the last box")
        for s in raw_text_runs(tail):
            analyse_value(rep, "trailing data", "", s)


def bmff_one(rep, f, boxes, i, keys, mdat_read):
    depth, typ, pos, size, extra, hlen, _ = boxes[i]
    if True:
        if typ == b"keys":
            f.seek(pos + hlen + 4)
            n = struct.unpack(">I", f.read(4))[0]
            for k in range(1, min(n, 2000) + 1):
                ks = struct.unpack(">I", f.read(4))[0]
                kd = f.read(ks - 4)
                keys[k] = kd[4:].decode("utf-8", "replace")
        elif typ == b"ilst":
            parse_ilst(rep, f, boxes, i, keys)
        elif typ == b"uuid":
            f.seek(pos + hlen + 16)
            body = f.read(min(size - hlen - 16, 50_000_000))
            if extra == C2PA_UUID:
                analyse_c2pa(rep, body, "MP4 uuid box")
            elif extra == XMP_UUID:
                rep.tag("XMP", "packet", f"{len(body)} bytes")
                analyse_xmp(rep, body, "XMP")
            else:
                for s in raw_text_runs(body):
                    analyse_value(rep, "uuid box", "", s)
        elif typ == b"XMP_":
            f.seek(pos + hlen)
            analyse_xmp(rep, f.read(min(size - hlen, 20_000_000)), "XMP")
        elif typ == b"hdlr":
            f.seek(pos + hlen + 24)
            name = f.read(min(size - hlen - 24, 256)).lstrip(b"\x00").split(b"\x00")[0]
            if name and name[0] < 32 and len(name) > 1:
                name = name[1:]
            rep.tag("handler", "name", name)
            analyse_value(rep, "handler name", "", name.decode("latin1"))
        elif typ == b"stsd":
            f.seek(pos + hlen + 8)
            entry = f.read(min(size, 4096))
            fmt = entry[4:8].decode("latin1")
            rep.tag("codec", "format", fmt)
            if len(entry) >= 82 and fmt in ("avc1", "avc3", "hvc1", "hev1", "av01", "vp09", "mp4v", "apcn", "apch", "jpeg"):
                n = entry[50]
                cname = entry[51:51 + min(n, 31)].decode("latin1")
                if cname:
                    rep.tag("codec", "compressor", cname)
                    analyse_value(rep, "compressor name", "", cname)
        elif typ == b"mdat" and mdat_read < MDAT_SCAN:
            # picture data: only look for long encoder signatures (SEI), never tool names
            f.seek(pos + hlen)
            chunk = f.read(min(size - hlen, MDAT_SCAN - mdat_read))
            mdat_read += len(chunk)
            for m in re.finditer(rb"x26[45] - core \d+[^\x00]{0,40}|x265 \(build \d+\)[^\x00]{0,30}|NByteVC1[-\w.]*|"
                                 rb"Lavc\d+\.\d+\.\d+", chunk):
                rep.tool("encoder", m.group(0).decode("latin1").split(" - H.26")[0])
        elif typ in CONTAINERS or typ in SAMPLE_TABLES or typ in (b"mdat", b"ftyp", b"!bad") or pos in rep.ilst_items:
            pass
        elif depth >= 1 and typ[:1] == b"\xa9" and size < 1_000_000:
            # classic QuickTime user data: (©too ©swr ©cmt ©xyz ...)
            f.seek(pos + hlen)
            body = f.read(size - hlen)
            if body[4:8] == b"data":
                return mdat_read  # handled via ilst
            if len(body) >= 4:
                n = struct.unpack(">H", body[:2])[0]
                val = body[4:4 + n]
                key = "©" + typ[1:].decode("latin1")
                rep.tag("udta", key, val)
                analyse_value(rep, "QuickTime tag", key, val.decode("utf-8", "replace"))
        elif size < 20_000_000 and typ not in (b"avcC", b"hvcC", b"av1C", b"esds", b"colr", b"pasp", b"btrt"):
            # any other leaf box (free, skip, name, udta extras ...): scan readable text
            start = pos if depth == 0 and typ not in TOP_LEVEL else pos + hlen   # unknown top-level: keep its header bytes too
            f.seek(start)
            body = f.read(pos + size - start)
            for s in raw_text_runs(body):
                analyse_value(rep, f"'{typ.decode('latin1')}' box", "", s)
    return mdat_read

# ---------------------------------------------------------------- JPEG

def check_jpeg(rep, f, fsize):
    rep.kind = "JPEG image"
    data = f.read(min(fsize, 64_000_000))
    p, segs, jumbf = 2, [], b""
    while p + 4 <= len(data):
        if data[p] != 0xFF:
            p += 1
            continue
        marker = data[p + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            p += 2
            continue
        if marker == 0xDA or marker == 0xD9:  # start of scan: picture data follows
            break
        ln = struct.unpack(">H", data[p + 2:p + 4])[0]
        body = data[p + 4:p + 2 + ln]
        segs.append(f"APP{marker - 0xE0}" if 0xE0 <= marker <= 0xEF else f"{marker:02X}")
        if marker == 0xE1 and body.startswith(b"Exif\x00"):
            analyse_exif(rep, body)
        elif marker == 0xE1 and b"http://ns.adobe.com/xap/1.0/" in body[:40]:
            analyse_xmp(rep, body, "XMP")
        elif marker == 0xE1 and b"http://ns.adobe.com/xmp/extension/" in body[:40]:
            analyse_xmp(rep, body, "XMP (extended)")
        elif marker == 0xEB and body[:2] == b"JP":  # APP11 JUMBF = C2PA
            jumbf += body[8:]
        elif marker == 0xFE:
            rep.tag("JPEG", "comment", body)
            analyse_value(rep, "JPEG comment", "comment", body.decode("utf-8", "replace"))
        elif 0xE0 <= marker <= 0xEF:
            for s in raw_text_runs(body):
                analyse_value(rep, segs[-1], "", s)
        p += 2 + ln
    rep.structure = " ".join(segs)
    if jumbf:
        analyse_c2pa(rep, jumbf, "JPEG APP11")

# ---------------------------------------------------------------- PNG

def check_png(rep, f, fsize):
    rep.kind = "PNG image"
    f.seek(8)
    chunks = []
    while True:
        h = f.read(8)
        if len(h) < 8:
            break
        ln, typ = struct.unpack(">I4s", h)
        chunks.append(typ.decode("latin1"))
        if typ == b"IDAT" or ln > 100_000_000:
            f.seek(ln + 4, 1)
            continue
        body = f.read(ln)
        f.read(4)
        if typ == b"tEXt" and b"\x00" in body:
            k, v = body.split(b"\x00", 1)
            rep.tag("PNG", k.decode("latin1"), v)
            analyse_value(rep, "PNG text", k.decode("latin1"), v.decode("latin1"))
        elif typ == b"zTXt" and b"\x00" in body:
            k, v = body.split(b"\x00", 1)
            try:
                v = zlib.decompress(v[1:])
            except Exception:
                v = b""
            rep.tag("PNG", k.decode("latin1"), v)
            analyse_value(rep, "PNG text", k.decode("latin1"), v.decode("utf-8", "replace"))
        elif typ == b"iTXt" and b"\x00" in body:
            k, rest = body.split(b"\x00", 1)
            comp = rest[0] == 1
            rest = rest[2:].split(b"\x00", 2)
            v = rest[2] if len(rest) == 3 else b""
            if comp:
                try:
                    v = zlib.decompress(v)
                except Exception:
                    v = b""
            key = k.decode("latin1")
            if key == "XML:com.adobe.xmp":
                analyse_xmp(rep, v, "XMP")
            else:
                rep.tag("PNG", key, v)
                analyse_value(rep, "PNG text", key, v.decode("utf-8", "replace"))
        elif typ == b"eXIf":
            analyse_exif(rep, body)
        elif typ == b"caBX":
            analyse_c2pa(rep, body, "PNG caBX")
        if typ == b"IEND":
            break
    rep.structure = " ".join(dict.fromkeys(chunks))

# ---------------------------------------------------------------- WebP

def check_webp(rep, f, fsize):
    rep.kind = "WebP image"
    f.seek(12)
    chunks = []
    while True:
        h = f.read(8)
        if len(h) < 8:
            break
        typ, ln = h[:4], struct.unpack("<I", h[4:])[0]
        chunks.append(typ.decode("latin1"))
        if typ in (b"VP8 ", b"VP8L", b"ANMF") or ln > 100_000_000:
            f.seek(ln + (ln & 1), 1)
            continue
        body = f.read(ln)
        if ln & 1:
            f.read(1)
        if typ == b"EXIF":
            analyse_exif(rep, body)
        elif typ == b"XMP ":
            analyse_xmp(rep, body, "XMP")
        elif typ == b"C2PA":
            analyse_c2pa(rep, body, "WebP C2PA")
    rep.structure = " ".join(chunks)

# ---------------------------------------------------------------- fallback

def check_raw(rep, f, fsize):
    rep.kind = rep.kind if rep.kind != "?" else "unknown format (raw text scan only)"
    rep.notes.append("format not fully parsed: scanned readable text in the first and last 4 MB")
    head = f.read(4_000_000)
    f.seek(max(0, fsize - 4_000_000))
    tail = f.read()
    for s in raw_text_runs(head + b"\x00" + tail, 8):
        # long runs only, and only strong signals, to avoid noise from compressed data
        if AI_TEXT.search(s) or "Label" in s or "aigc" in s.lower() or "DigitalSourceType" in s or "Lav" in s or "ncoder" in s:
            analyse_value(rep, "raw text", "", s)
    blob = head + tail
    if re.search(rb"jumb|c2pa\.claim", blob):
        analyse_c2pa(rep, blob, "raw data")

# ---------------------------------------------------------------- driver

def inspect(path):
    rep = Report(path)
    fsize = os.path.getsize(path)
    if fsize == 0:
        rep.kind = "empty file"
        return rep
    with open(path, "rb") as f:
        head = f.read(16)
        f.seek(0)
        try:
            if head[:3] == b"\xff\xd8\xff":
                check_jpeg(rep, f, fsize)
            elif head[:8] == b"\x89PNG\r\n\x1a\n":
                check_png(rep, f, fsize)
            elif head[:4] == b"RIFF" and head[8:12] == b"WEBP":
                check_webp(rep, f, fsize)
            elif head[4:8] in TOP_LEVEL:
                check_bmff(rep, f, fsize)
            else:
                rep.kind = {b"\x1aE\xdf\xa3": "WebM/MKV video", b"ID3": "MP3 audio", b"GIF": "GIF image",
                            b"RIFF": "RIFF (WAV/AVI)"}.get(head[:4], None) or \
                           {b"ID3": "MP3 audio", b"GIF": "GIF image"}.get(head[:3], "?")
                check_raw(rep, f, fsize)
        except Exception as ex:
            rep.notes.append(f"parser stopped early: {type(ex).__name__}: {ex}")

        # safety net: strong signatures anywhere in the non-picture parts we may have missed
        if rep.verdict in ("CLEAN", "NAMED", "PROV"):
            f.seek(0)
            head = f.read(min(fsize, 8_000_000))
            f.seek(max(0, fsize - 8_000_000))
            tail = f.read()
            if not any(w.startswith("XMP") for w, _, _ in rep.tags):
                for blob in (head, tail):
                    for m in re.finditer(rb"<x:xmpmeta.{0,400000}?</x:xmpmeta>", blob, re.S):
                        rep.tag("XMP", "packet", f"{len(m.group(0))} bytes (found by scan)")
                        analyse_xmp(rep, m.group(0), "XMP")
            for rx, what in RAW_SIGNATURES:
                if re.search(rx, head) or re.search(rx, tail):
                    known = {"C2PA": "C2PA", "IPTC": "IPTC", "China": "China", "TikTok": "TikTok",
                             "CapCut": "CapCut", "'AI-generated": "AI text"}[what.split()[0]]
                    if not any(known in src for _, src, _ in rep.labels):
                        rep.label("AI" if "C2PA" not in what else "PROV", "raw scan", what + " (parser didn't place it, check manually)")
    return rep


EXPLAIN = [
    ("C2PA", "A signed 'Content Credentials' record. Meta, TikTok, YouTube and LinkedIn have said they read these to add AI labels."),
    ("IPTC", "A standard 'how was this made' tag. Meta has said it reads this to add its AI label."),
    ("China AIGC", "The hidden AI label Chinese law requires generators to write. Chinese platforms read it; whether Meta or TikTok do is not public."),
    ("AIGC key", "An AI-content tag in the file header, same family as the Chinese AIGC label."),
    ("TikTok", "TikTok's own record, written when the video was downloaded from TikTok. It shows how TikTok classified that post."),
    ("CapCut AI", "CapCut's own note of which of its AI features were used. TikTok is the same company; whether others read it is not public."),
    ("CapCut feature", "CapCut's note of non-AI features used. Not an AI label."),
    ("AI text", "Plain text in the file saying it is AI-made. No platform is confirmed to read it, but anyone who inspects the file sees it."),
    ("Stable Diffusion", "Generation settings saved in the image. Some sites read them, and anyone who inspects the file sees them."),
    ("ComfyUI", "The generation workflow saved in the image. Anyone who inspects the file sees it."),
    ("raw scan", "A known label was found in the raw bytes but not in a standard place. Worth a manual look."),
]
VERDICT_TEXT = {"AI": "AI label found", "PROV": "Provenance record, no AI flag in it",
                "NAMED": "No formal label, but an AI tool is named", "CLEAN": "No AI label in the metadata"}
LIMITS = "Not checked: invisible pixel watermarks (SynthID and similar) and what a platform's own AI classifier thinks of the footage."


def explain(source):
    for prefix, text in EXPLAIN:
        if source.startswith(prefix):
            return text
    return ""


def to_dict(rep):
    return {
        "name": os.path.basename(rep.path), "kind": rep.kind, "verdict": rep.verdict,
        "verdict_text": VERDICT_TEXT[rep.verdict], "structure": rep.structure,
        "labels": [{"strength": s, "source": src, "detail": d, "meaning": explain(src)} for s, src, d in rep.labels],
        "fingerprints": [{"type": c, "value": d} for c, d in rep.tools],
        "tags": [{"where": w, "key": k, "value": v[:2000]} for w, k, v in rep.tags],
        "notes": rep.notes, "limits": LIMITS,
    }


ICON = {"AI": "🔴 AI LABEL FOUND", "PROV": "🟠 PROVENANCE RECORD (no AI flag found in it)",
        "NAMED": "🟡 NO FORMAL LABEL, but an AI tool is named", "CLEAN": "🟢 NO AI LABEL in the metadata"}


def print_full(rep, show_tags):
    print("\n" + "=" * 72)
    print(rep.path)
    print("=" * 72)
    print(f"type: {rep.kind}   size: {os.path.getsize(rep.path):,} bytes")
    if rep.structure:
        print(f"structure: {rep.structure[:200]}")
    print(f"\n{ICON[rep.verdict]}")
    ai = [l for l in rep.labels if l[0] in ("AI", "PROV")]
    info = [l for l in rep.labels if l[0] == "INFO"]
    if ai:
        print("\nLabels a platform can read:")
        for s, src, d in ai:
            print(f"  {'●' if s == 'AI' else '○'} {src}\n      {d}")
            if explain(src):
                print(f"      → {explain(src)}")
    if info:
        print("\nOther provenance info:")
        for _, src, d in info:
            print(f"  · {src}: {d}")
    if rep.tools:
        print("\nFingerprints:")
        order = ["ai tool", "platform", "editor", "encoder", "device", "location"]
        for cat in order:
            vals = [d for c, d in rep.tools if c == cat]
            if vals:
                print(f"  {cat:9} {' | '.join(dict.fromkeys(vals))[:200]}")
    if show_tags and rep.tags:
        print("\nAll metadata tags:")
        for w, k, v in rep.tags:
            print(f"  [{w}] {k} = {v[:160]}")
    for n in rep.notes:
        print(f"\nnote: {n}")
    print("\nnot checked: invisible pixel watermarks, platform AI classifiers")


def clean_arg(a):
    a = a.strip()
    if len(a) > 1 and a[0] == a[-1] and a[0] in "'\"":
        a = a[1:-1]
    return os.path.expanduser(a.replace("\\ ", " "))


def gather(args):
    files, missing = [], []
    for a in args:
        p = clean_arg(a)
        if os.path.isdir(p):
            for root, dirs, names in os.walk(p):
                dirs[:] = [d for d in dirs if not d.startswith(".") and d != "node_modules"]
                for n in sorted(names):
                    if os.path.splitext(n)[1].lower() in MEDIA_EXT:
                        files.append(os.path.join(root, n))
        elif os.path.isfile(p):
            files.append(p)
        else:
            missing.append(p)
    return files, missing


def main(argv):
    verbose = "-v" in argv
    show_tags = "-a" in argv
    args = [a for a in argv if a not in ("-v", "-a")]
    if not args:
        print(__doc__.split("Usage:")[0].strip())
        try:
            line = input("\nDrag a video, image or folder here, then press Enter: ")
        except EOFError:
            return 1
        args = shlex.split(line) if line.strip() else []
        if not args:
            return 1
    files, missing = gather(args)
    for m in missing:
        print(f"not found: {m}")
    if not files:
        if not missing:
            print("no media files found there")
        return 1
    folder_mode = len(files) > 1 and not verbose
    counts = {"AI": 0, "PROV": 0, "NAMED": 0, "CLEAN": 0}
    errors = 0
    for p in files:
        try:
            rep = inspect(p)
        except Exception as ex:
            print(f"could not read {p}: {ex}")
            errors += 1
            continue
        counts[rep.verdict] += 1
        if folder_mode:
            why = "; ".join(src.split(" (")[0] for s, src, _ in rep.labels if s in ("AI", "PROV")) or \
                  ", ".join(d for c, d in rep.tools if c == "ai tool")
            print(f"{ICON[rep.verdict][:2]} {p}" + (f"   ← {why[:90]}" if why else ""))
        else:
            print_full(rep, show_tags)
    if len(files) > 1:
        print(f"\n{len(files)} files: 🔴 {counts['AI']} AI label   🟠 {counts['PROV']} provenance only   "
              f"🟡 {counts['NAMED']} tool named   🟢 {counts['CLEAN']} clean" + (f"   ⚠ {errors} unreadable" if errors else ""))
        if folder_mode:
            print("run with -v for full detail on every file")
    return 2 if counts["AI"] else (1 if errors and not sum(counts.values()) else 0)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        sys.exit(130)
