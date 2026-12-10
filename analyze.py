#!/usr/bin/env python3
"""QA Desk analyze: read-only quality report for a video or image.

It measures picture quality only: flicker, shimmer, sudden shape changes,
camera jitter, soft frames, repeated frames, hands, faces, on-screen text and
compression. It never runs or scores against an AI detector, and it never
changes the file. Everything it raises is a "look here", not a verdict.

Usage:
  python analyze.py FILE [...]            report per file into reports/<id>/
  python analyze.py --baseline FOLDER...  measure a library, save baseline.json
"""
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

import ingest

HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(HERE, "reports")
BASELINE = os.path.join(HERE, "baseline.json")
MAX_SECONDS = 180          # analyse at most the first 3 minutes
FLOW_SHORT = 360           # optical flow runs at this short-side size
DET_FPS = 6                # hands / faces sampled this often
MAX_FLAGS = 12             # flagged frames kept per area

cv2.setNumThreads(4)

RIGID_FACE = [33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 1, 10, 151, 9, 234, 454, 127, 356, 93, 323]


# ------------------------------------------------------------------ helpers

def medfilt(a, k):
    a = np.asarray(a, dtype=np.float64)
    if len(a) < 2:
        return a.copy()
    p = k // 2
    ap = np.pad(a, p, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(ap, k), axis=1)


def r(x, n=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), n)


def series(a, n=240):
    """Downsample a per-frame list for the timeline (max per bucket, so spikes survive)."""
    a = np.asarray(a, dtype=np.float64)
    a = np.where(np.isfinite(a), a, 0.0)
    if len(a) <= n:
        return [r(v, 3) for v in a]
    edges = np.linspace(0, len(a), n + 1).astype(int)
    return [r(a[edges[i]:max(edges[i] + 1, edges[i + 1])].max(), 3) for i in range(n)]


def spans(mask, gap=3):
    """Group flagged frame indexes that sit close together -> [(start, end)]."""
    idx = np.flatnonzero(mask)
    out = []
    for i in idx:
        if out and i - out[-1][1] <= gap:
            out[-1][1] = int(i)
        else:
            out.append([int(i), int(i)])
    return [(a, b) for a, b in out]


def top_flags(cands, limit=MAX_FLAGS):
    """Keep the strongest `limit` candidates, return them in time order."""
    cands = sorted(cands, key=lambda c: -c["sev"])
    more = max(0, len(cands) - limit)
    return sorted(cands[:limit], key=lambda c: c["frame"]), more


def percentile_in(baseline, key, value):
    vals = (baseline or {}).get(key) or []
    if len(vals) < 8 or value is None:
        return None
    return int(round(100.0 * sum(1 for v in vals if v <= value) / len(vals)))


def load_baseline():
    try:
        with open(BASELINE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


_WORDS = None


def words():
    global _WORDS
    if _WORDS is None:
        w = set()
        for p in ("/usr/share/dict/words", os.path.join(HERE, "known_words.txt")):
            try:
                with open(p, encoding="utf-8", errors="ignore") as f:
                    w.update(line.strip().lower() for line in f if line.strip())
            except OSError:
                pass
        _WORDS = w
    return _WORDS


def is_word(tok):
    w = words()
    t = tok.lower().strip("'")
    if t in w:
        return True
    for suf in ("'s", "s", "es", "ed", "d", "ing", "ly", "er", "est", "n't"):
        if t.endswith(suf) and t[: -len(suf)] in w:
            return True
    if t.endswith("ing") and t[:-3] + "e" in w:
        return True
    if t.endswith("ies") and t[:-3] + "y" in w:
        return True
    if len(t) > 4 and t[-1] == t[-2] and t[:-1] in w:
        return True
    return False


def text_problem(s, conf):
    """Why a piece of on-screen text may be garbled, or '' if it reads fine."""
    toks = re.findall(r"[A-Za-z][A-Za-z']{2,}", s)
    if conf < 0.45:
        return "hard to read"
    if toks:
        good = sum(1 for t in toks if is_word(t))
        if good / len(toks) < 0.5:
            return "not real words"
    elif len(re.sub(r"[\W\d_]", "", s)) == 0 and len(s.strip()) >= 4 and not re.search(r"\d", s):
        return "symbols only"
    if conf <= 0.5 and len(s.strip()) >= 3:
        return "hard to read"
    return ""


# ------------------------------------------------------------------ detectors

class Detectors:
    """MediaPipe hands + face mesh and Apple Vision text, loaded on demand."""

    def __init__(self):
        self.hands = self.faces = None
        self.vision = None

    def open(self):
        import mediapipe as mp
        self.hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=4,
                                              model_complexity=1, min_detection_confidence=0.5)
        self.faces = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=3,
                                                     min_detection_confidence=0.5)
        try:
            import Vision
            import Foundation
            self.vision = (Vision, Foundation)
        except Exception:
            self.vision = None
        return self

    def close(self):
        for m in (self.hands, self.faces):
            try:
                m.close()
            except Exception:
                pass

    @staticmethod
    def _small(bgr, side=960):
        h, w = bgr.shape[:2]
        s = side / max(h, w)
        if s < 1:
            bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def find_hands(self, bgr):
        rgb = self._small(bgr)
        res = self.hands.process(rgb)
        out = []
        if not res.multi_hand_landmarks:
            return out
        for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
            xs = np.array([p.x for p in lm.landmark])
            ys = np.array([p.y for p in lm.landmark])
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            out.append({"box": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                        "side": hd.classification[0].label, "score": float(hd.classification[0].score)})
        return out

    def find_faces(self, bgr):
        rgb = self._small(bgr)
        h, w = rgb.shape[:2]
        res = self.faces.process(rgb)
        out = []
        if not res.multi_face_landmarks:
            return out
        for lm in res.multi_face_landmarks:
            pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lm.landmark], dtype=np.float64)
            x0, y0 = pts[:, 0].min() / w, pts[:, 1].min() / h
            x1, y1 = pts[:, 0].max() / w, pts[:, 1].max() / h
            out.append({"box": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                        "rigid": pts[RIGID_FACE]})
        return out

    def read_text(self, bgr):
        if not self.vision:
            return []
        Vision, Foundation = self.vision
        h, w = bgr.shape[:2]
        s = 1600 / max(h, w)
        if s < 1:
            bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            return []
        raw = buf.tobytes()
        data = Foundation.NSData.dataWithBytes_length_(raw, len(raw))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        req.setUsesLanguageCorrection_(False)
        try:
            done = handler.performRequests_error_([req], None)
        except Exception:
            return []
        if not (done[0] if isinstance(done, tuple) else done):
            return []
        out = []
        for obs in req.results() or []:
            cand = obs.topCandidates_(1)
            if not cand:
                continue
            bb = obs.boundingBox()
            out.append({"text": str(cand[0].string()), "conf": float(cand[0].confidence()),
                        "box": [float(bb.origin.x), float(1 - bb.origin.y - bb.size.height),
                                float(bb.size.width), float(bb.size.height)]})
        return out


def shape_change(a, b):
    """How much a face's rigid landmarks changed shape between two frames, in %,
    after removing position, size and head rotation (3D similarity Procrustes)."""
    a0, b0 = a - a.mean(0), b - b.mean(0)
    na, nb = np.linalg.norm(a0), np.linalg.norm(b0)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    a0, b0 = a0 / na, b0 / nb
    u, _, vt = np.linalg.svd(a0.T @ b0)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1, 1, d]) @ vt
    return float(np.linalg.norm(a0 @ rot - b0) * 100)


def link_tracks(samples):
    """samples: per sampled frame, a list of detections with 'box'. Greedy link by
    box-centre distance. Returns tracks as {sample_index: detection}."""
    tracks = []
    for k, dets in enumerate(samples):
        used = set()
        for tr in tracks:
            last = max(tr)
            if k - last > 3:
                continue
            lb = tr[last]["box"]
            lc = (lb[0] + lb[2] / 2, lb[1] + lb[3] / 2)
            best, bd = None, 1e9
            for i, d in enumerate(dets):
                if i in used:
                    continue
                b = d["box"]
                dist = math.hypot(b[0] + b[2] / 2 - lc[0], b[1] + b[3] / 2 - lc[1])
                if dist < bd:
                    best, bd = i, dist
            if best is not None and bd < 0.9 * max(lb[2], lb[3], 0.06) * (k - last):
                tr[k] = dets[best]
                used.add(best)
        for i, d in enumerate(dets):
            if i not in used:
                tracks.append({k: d})
    return tracks


def dropouts(tracks, n_samples, cut_samples):
    """Samples where a tracked thing vanished for 1-2 samples then came back."""
    out = []
    for tr in tracks:
        ks = sorted(tr)
        if len(ks) < 3:
            continue
        for a, b in zip(ks, ks[1:]):
            if 1 < b - a <= 3 and not any(a < c <= b for c in cut_samples):
                ba, bb = tr[a]["box"], tr[b]["box"]
                for m in range(a + 1, b):
                    f = (m - a) / (b - a)
                    out.append((m, [ba[i] + (bb[i] - ba[i]) * f for i in range(4)]))
    return out


def pad_box(box, pad, aspect=None):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    w, h = w * (1 + pad), h * (1 + pad)
    x0, y0 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
    x1, y1 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
    return [x0, y0, x1 - x0, y1 - y0]


# ------------------------------------------------------------------ still-image metrics

def blockiness(gray):
    """Ratio of edge energy on the strongest 8-pixel grid line vs the rest.
    About 1.0 means no visible compression grid."""
    y = gray.astype(np.float32)
    best = 1.0
    for axis in (0, 1):
        d = np.abs(np.diff(y, axis=axis)).mean(axis=1 - axis)
        if len(d) < 64:
            continue
        m = np.array([d[i::8].mean() for i in range(8)])
        med = np.median(m)
        if med > 1e-3:
            best = max(best, float(m.max() / med))
    return best


def grain(gray):
    """Noise level estimate (Immerkaer), in 0-255 luma units."""
    h, w = gray.shape
    if h < 8 or w < 8:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    s = np.abs(cv2.filter2D(gray.astype(np.float32), -1, k)[1:-1, 1:-1]).sum()
    return float(s * math.sqrt(0.5 * math.pi) / (6.0 * (w - 2) * (h - 2)))


def sharpness(gray, short=540):
    h, w = gray.shape
    s = short / min(h, w)
    if s < 1:
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


# ------------------------------------------------------------------ video

def analyze_video(path, out_dir, progress):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError("could not open the video")
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (1 <= fps <= 240):
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fcc >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ")
    limit = int(MAX_SECONDS * fps)
    notes = []

    s = FLOW_SHORT / min(W, H)
    aw, ah = max(16, int(round(W * s))), max(16, int(round(H * s)))
    gx, gy = np.meshgrid(np.arange(aw, dtype=np.float32), np.arange(ah, dtype=np.float32))
    det_every = max(1, int(round(fps / DET_FPS)))
    full_every = max(1, int(round(fps)))

    det = Detectors().open()
    luma, mad, hist_d, warp, still, gmx, gmy, sharp = [], [], [], [], [], [], [], []
    hand_s, face_s, det_frames = [], [], []
    texts, block_v, grain_v = [], [], []
    prev = prev_hist = None
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i >= limit:
                notes.append(f"Only the first {MAX_SECONDS // 60} minutes were analysed.")
                break
            g = cv2.cvtColor(cv2.resize(frame, (aw, ah), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            gb = cv2.GaussianBlur(g, (3, 3), 0)
            hist = cv2.calcHist([g], [0], None, [32], [0, 256])
            cv2.normalize(hist, hist, 1.0, 0, cv2.NORM_L1)
            luma.append(float(g.mean()))
            sharp.append(float(cv2.Laplacian(g, cv2.CV_32F).var()))
            if prev is None:
                mad.append(0.0); hist_d.append(0.0); warp.append(np.nan); still.append(np.nan)
                gmx.append(0.0); gmy.append(0.0)
            else:
                mad.append(float(cv2.absdiff(g, prev[0]).mean()))
                hist_d.append(float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)))
                flow = cv2.calcOpticalFlowFarneback(prev[1], gb, None, 0.5, 4, 19, 3, 5, 1.1, 0)
                mx, my = gx + flow[..., 0], gy + flow[..., 1]
                back = cv2.remap(gb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                res = cv2.absdiff(prev[1], back).astype(np.float32)
                inside = (mx >= 0) & (mx <= aw - 1) & (my >= 0) & (my <= ah - 1)
                warp.append(float(np.minimum(res, 40)[inside].mean()) if inside.any() else np.nan)
                calm = inside & ((flow[..., 0] ** 2 + flow[..., 1] ** 2) < 0.25)
                still.append(float(res[calm].mean()) if calm.mean() > 0.08 else np.nan)
                gmx.append(float(np.median(flow[..., 0]))); gmy.append(float(np.median(flow[..., 1])))
            if i % det_every == 0:
                det_frames.append(i)
                hand_s.append(det.find_hands(frame))
                face_s.append(det.find_faces(frame))
            if i % full_every == 0:
                full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                block_v.append(blockiness(full)); grain_v.append(grain(full))
                if len(texts) < 40:
                    texts.append((i, det.read_text(frame)))
            prev, prev_hist = (g, gb), hist
            i += 1
            if progress and i % 15 == 0:
                progress(min(0.9, 0.9 * i / max(1, min(total, limit) or i + 60)), "Reading frames")
    finally:
        cap.release()
        det.close()
    n = i
    if n < 2:
        raise RuntimeError("the video has no readable frames")
    dur = n / fps
    A = lambda v: np.asarray(v, dtype=np.float64)  # noqa: E731
    luma, mad, hist_d, warp, still, sharp = A(luma), A(mad), A(hist_d), A(warp), A(still), A(sharp)

    # ---- shots: a cut = big change that motion cannot explain
    cut = np.zeros(n, bool)
    w0 = np.nan_to_num(warp, nan=0.0)
    cut[1:] = ((w0[1:] > 9) & (hist_d[1:] > 0.22)) | ((w0[1:] > 14) & (mad[1:] > 22)) | (hist_d[1:] > 0.55)
    cut_idx = [int(c) for c in np.flatnonzero(cut)]
    bounds = [0] + cut_idx + [n]
    shots = [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]
    near_cut = np.zeros(n, bool)
    for c in cut_idx:
        near_cut[max(0, c - 1):c + 2] = True
    near_cut[0] = True
    tsec = lambda f: r(f / fps, 2)  # noqa: E731
    areas = []
    want = {}          # frame index -> list of (filename, crop box or None)

    def shot(kind, f, box=None, pad=0.0):
        name = f"{kind}_{f:06d}" + (f"_{len(want.get(f, []))}" if box else "") + ".jpg"
        want.setdefault(int(f), []).append((name, pad_box(box, pad) if box else None))
        return "frames/" + name

    # ---- flicker: frame brightness jumping around its neighbours
    dev = np.zeros(n)
    for a, b in shots:
        if b - a >= 7:
            dev[a:b] = np.abs(luma[a:b] - medfilt(luma[a:b], 7))
    dev[near_cut] = 0
    base = np.zeros(n)
    for a, b in shots:
        base[a:b] = np.median(dev[a:b]) if b > a else 0
    fl_mask = (dev > 2.0) & (dev > 4 * base + 0.6)
    cands = [{"frame": int(a + np.argmax(dev[a:b + 1])), "sev": float(dev[a:b + 1].max()),
              "why": f"brightness jumps {dev[a:b + 1].max():.1f} levels"} for a, b in spans(fl_mask)]
    flags, more = top_flags(cands)
    fl_score = float(np.percentile(dev, 99))
    areas.append({"id": "flicker", "title": "Flicker", "score": r(fl_score), "unit": "levels",
                  "what": "Whole-frame brightness jumping between neighbouring frames.",
                  "series": series(dev), "cands": flags, "more": more})

    # ---- shimmer: texture crawling in areas that are not moving
    st = still.copy(); st[near_cut] = np.nan
    sh_score = float(np.nanmedian(st)) if np.isfinite(st).any() else None
    cands = []
    if sh_score is not None:
        for a, b in shots:
            seg = st[a:b]
            if np.isfinite(seg).sum() >= 6:
                k = int(a + np.nanargmax(seg))
                cands.append({"frame": k, "sev": float(st[k]), "why": f"shimmer {st[k]:.1f} in still areas"})
    flags, more = top_flags(cands, 6)
    areas.append({"id": "shimmer", "title": "Shimmer", "score": r(sh_score), "unit": "levels",
                  "what": "Texture crawling or “boiling” in parts of the picture that are not moving.",
                  "series": series(np.nan_to_num(st, nan=0.0)), "cands": flags, "more": 0, "rank_only": True})

    # ---- sudden changes: frames the motion between neighbours cannot explain
    wp = warp.copy(); wp[near_cut] = np.nan
    pop = np.zeros(n)
    for a, b in shots:
        seg = wp[a:b]
        if np.isfinite(seg).sum() >= 6:
            m = np.nanmedian(seg)
            pop[a:b] = np.nan_to_num(seg - m, nan=0.0) / (m + 1.0)
    pop_mask = (pop > 1.6) & (np.nan_to_num(wp, nan=0.0) > 5.0)
    cands = [{"frame": int(a + np.argmax(pop[a:b + 1])), "sev": float(pop[a:b + 1].max()),
              "why": f"picture changes {1 + pop[a:b + 1].max():.1f}× more than the frames around it"}
             for a, b in spans(pop_mask)]
    flags, more = top_flags(cands)
    areas.append({"id": "pops", "title": "Sudden changes", "score": r(float(np.nanmedian(wp)) if np.isfinite(wp).any() else None),
                  "unit": "levels", "what": "Single frames where shapes pop, morph or smear in a way motion does not explain.",
                  "series": series(np.nan_to_num(wp, nan=0.0)), "cands": flags, "more": more})

    # ---- jitter: sudden changes in camera movement
    gm = np.stack([A(gmx), A(gmy)], 1)
    acc = np.zeros(n)
    acc[2:] = np.linalg.norm(gm[2:] - gm[1:-1], axis=1) / aw * 100
    acc[near_cut] = 0
    acc[np.roll(near_cut, 1)] = 0
    ji_mask = acc > 0.7
    cands = [{"frame": int(a + np.argmax(acc[a:b + 1])), "sev": float(acc[a:b + 1].max()),
              "why": f"camera jolts {acc[a:b + 1].max():.1f}% of the frame width"} for a, b in spans(ji_mask, 6)]
    flags, more = top_flags(cands, 8)
    ji_score = float(np.sqrt(np.mean(acc ** 2)))
    areas.append({"id": "jitter", "title": "Camera jitter", "score": r(ji_score, 3), "unit": "% width",
                  "what": "Jolts in camera movement from one frame to the next.",
                  "series": series(acc), "cands": flags, "more": more})

    # ---- soft frames
    rel = np.ones(n)
    for a, b in shots:
        if b - a >= 9:
            rel[a:b] = sharp[a:b] / (medfilt(sharp[a:b], 25 if b - a >= 25 else 9) + 1e-6)
    rel[near_cut] = 1
    so_mask = rel < 0.45
    cands = [{"frame": int(a + np.argmin(rel[a:b + 1])), "sev": float(1 - rel[a:b + 1].min()),
              "why": f"{(1 - rel[a:b + 1].min()) * 100:.0f}% softer than the frames around it"}
             for a, b in spans(so_mask) if b - a >= 1]
    flags, more = top_flags(cands, 8)
    areas.append({"id": "soft", "title": "Soft frames", "score": r(float(np.median(sharp)), 0), "unit": "sharpness",
                  "what": "Frames that go soft or smeared compared with the frames around them.",
                  "series": series(1 - np.clip(rel, 0, 1)), "cands": flags, "more": more})

    # ---- repeated frames
    same = mad < 0.12
    same[0] = False
    runs = [(a, b) for a, b in spans(same, 1) if b - a + 1 >= 2]
    rep_n = int(sum(b - a + 1 for a, b in runs))
    cands = [{"frame": a, "sev": float(b - a + 1), "why": f"same picture for {b - a + 2} frames ({(b - a + 2) / fps:.2f} s)"}
             for a, b in runs]
    flags, more = top_flags(cands, 6)
    areas.append({"id": "repeat", "title": "Repeated frames", "score": r(100.0 * int(same.sum()) / n, 1), "unit": "% of frames",
                  "what": "The same picture held for several frames in a row (a freeze or stutter).",
                  "series": series(same.astype(float)), "cands": flags, "more": more, "count_runs": rep_n})

    # ---- hands
    cut_samples = {k for k, f in enumerate(det_frames) if k and any(det_frames[k - 1] < c <= f for c in cut_idx)}
    tracks = link_tracks(hand_s)
    h_items = []
    for m, box in dropouts(tracks, len(hand_s), cut_samples):
        h_items.append({"frame": det_frames[m], "sev": 3.0, "why": "hand not recognisable in this frame", "box": box})
    for tr in tracks:
        ks = sorted(tr)
        sides = [tr[k]["side"] for k in ks]
        for j in range(1, len(ks) - 1):
            if sides[j] != sides[j - 1] and sides[j - 1] == sides[j + 1]:
                h_items.append({"frame": det_frames[ks[j]], "sev": 2.0, "why": "reads as the other hand for one frame", "box": tr[ks[j]]["box"]})
        for k in ks:
            if tr[k]["score"] < 0.62:
                h_items.append({"frame": det_frames[k], "sev": 1.0 + (0.62 - tr[k]["score"]), "why": "hand shape unclear", "box": tr[k]["box"]})
    seen = set()
    h_items = [x for x in sorted(h_items, key=lambda x: -x["sev"]) if not (x["frame"] in seen or seen.add(x["frame"]))]
    h_flags, h_more = top_flags(h_items)
    hand_frames = [k for k, d in enumerate(hand_s) if d]
    sheet = []
    if hand_frames:
        flagged = {x["frame"] for x in h_flags}
        pick = [hand_frames[int(j)] for j in np.linspace(0, len(hand_frames) - 1, min(10, len(hand_frames)))]
        for k in dict.fromkeys(pick):
            f = det_frames[k]
            if f in flagged:
                continue
            big = max(hand_s[k], key=lambda d: d["box"][2] * d["box"][3])
            sheet.append({"frame": f, "t": tsec(f), "img": shot("hand", f, big["box"], 0.7), "why": ""})
    for x in h_flags:
        x["img"] = shot("hand", x["frame"], x["box"], 0.9)
    areas.append({"id": "hands", "title": "Hands", "score": len(hand_frames), "unit": "sampled frames",
                  "what": "Hands that the detector loses or cannot make sense of for a moment, plus a sheet of every hand so you can scan them quickly. It cannot count fingers.",
                  "cands": h_flags, "more": h_more, "sheet": sheet, "has_img": True})

    # ---- faces
    ftracks = link_tracks(face_s)
    f_items, f_change = [], []
    for m, box in dropouts(ftracks, len(face_s), cut_samples):
        f_items.append({"frame": det_frames[m], "sev": 3.0, "why": "face not recognisable in this frame", "box": box})
    for tr in ftracks:
        ks = sorted(tr)
        ch = [(ks[j], shape_change(tr[ks[j - 1]]["rigid"], tr[ks[j]]["rigid"])) for j in range(1, len(ks))
              if ks[j] - ks[j - 1] == 1 and ks[j] not in cut_samples]
        if len(ch) < 4:
            continue
        vals = np.array([c for _, c in ch])
        f_change.extend(vals.tolist())
        med = float(np.median(vals))
        for k, c in ch:
            if c > max(3.2 * med, med + 2.2):
                f_items.append({"frame": det_frames[k], "sev": float(c / (med + 0.5)),
                                "why": f"face shape shifts {c:.1f}% (usual {med:.1f}%)", "box": tr[k]["box"]})
    seen = set()
    f_items = [x for x in sorted(f_items, key=lambda x: -x["sev"]) if not (x["frame"] in seen or seen.add(x["frame"]))]
    f_flags, f_more = top_flags(f_items, 8)
    for x in f_flags:
        x["img"] = shot("face", x["frame"], x["box"], 0.6)
    face_frames = sum(1 for d in face_s if d)
    areas.append({"id": "faces", "title": "Faces", "score": r(float(np.median(f_change)), 2) if f_change else None,
                  "unit": "% shape change", "count": face_frames,
                  "what": "Frames where a face changes shape more than head movement explains, or drops out for a moment.",
                  "cands": f_flags, "more": f_more, "has_img": True})

    # ---- text
    areas.append(text_area(texts, shot, tsec))

    # ---- compression and detail
    areas.append(detail_area(W, H, fps, os.path.getsize(path), n, block_v, grain_v, float(np.median(sharp))))

    # ---- finish flags + save the frames they point at
    for a in areas:
        for c in a.get("cands", []):
            c["t"] = tsec(c["frame"])
            if "img" not in c:
                c["img"] = shot("f", c["frame"])
            c.pop("box", None)
            c["sev"] = r(c["sev"], 2)
    poster = shots[0][0] + min(int(fps), max(0, (shots[0][1] - shots[0][0]) // 2))
    want.setdefault(int(poster), []).append(("poster.jpg", None))
    if progress:
        progress(0.92, "Saving flagged frames")
    save_frames(path, want, os.path.join(out_dir, "frames"))

    scores = {a["id"]: a.get("score") for a in areas}
    return {
        "media": {"width": W, "height": H, "fps": r(fps, 2), "frames": n, "duration": r(dur, 2), "codec": codec,
                  "mbps": r(os.path.getsize(path) * 8 / dur / 1e6, 2)},
        "shots": [[tsec(a), tsec(b)] for a, b in shots],
        "areas": areas, "notes": notes, "poster": "frames/poster.jpg",
        "scores": {"flicker": scores["flicker"], "shimmer": scores["shimmer"], "pops": scores["pops"],
                   "jitter": scores["jitter"], "sharp": scores["soft"], "repeat": scores["repeat"],
                   "block": r(float(np.median(block_v)), 3) if block_v else None,
                   "grain": r(float(np.median(grain_v)), 2) if grain_v else None},
    }


def text_area(texts, shot, tsec):
    seen = {}
    for f, items in texts:
        for it in items:
            if it["box"][3] < 0.012 or len(it["text"].strip()) < 2:
                continue
            key = re.sub(r"\s+", " ", it["text"].strip().lower())
            if key not in seen or it["conf"] < seen[key]["conf"]:
                first = seen[key]["first"] if key in seen else f
                seen[key] = {"text": it["text"].strip(), "conf": it["conf"], "frame": f, "first": first, "box": it["box"]}
    cands, read = [], []
    for v in sorted(seen.values(), key=lambda v: v["first"]):
        why = text_problem(v["text"], v["conf"])
        if why:
            cands.append({"frame": v["frame"], "sev": 1.5 - v["conf"], "why": f"“{v['text'][:60]}” — {why}", "box": v["box"]})
        else:
            read.append({"t": tsec(v["first"]), "text": v["text"][:120]})
    flags, more = top_flags(cands)
    for x in flags:
        x["img"] = shot("text", x["frame"], x["box"], 0.5)
    return {"id": "text", "title": "Text in frame", "score": len(seen), "unit": "pieces of text",
            "what": "Text in the picture that is hard to read or is not real words. Checked about once a second.",
            "cands": flags, "more": more, "read": read[:60], "has_img": True}


def detail_area(W, H, fps, size, n, block_v, grain_v, sharp_med):
    rows, cands = [], []
    short = min(W, H)
    rows.append(["Size", f"{W} × {H}"])
    if fps:
        rows.append(["Frame rate", f"{fps:.2f} fps"])
    if n and fps:
        rows.append(["Bitrate", f"{size * 8 / (n / fps) / 1e6:.1f} Mbps"])
    if block_v:
        rows.append(["Compression grid", f"{np.median(block_v):.2f} (1.00 = none visible)"])
    if grain_v:
        rows.append(["Grain", f"{np.median(grain_v):.1f} levels"])
    rows.append(["Sharpness", f"{sharp_med:.0f}"])
    probs = []
    if short < 1080:
        probs.append(f"short side is {short} px, under 1080")
    if fps and fps < 23.5:
        probs.append(f"{fps:.1f} fps is under 24")
    if block_v and np.median(block_v) > 1.18:
        probs.append("compression blocks are visible")
    return {"id": "detail", "title": "Size and compression", "score": r(float(np.median(block_v)), 3) if block_v else None,
            "unit": "", "what": "Resolution, frame rate, bitrate, compression blocks and grain.",
            "rows": rows, "problems": probs, "cands": []}


def save_frames(path, want, frames_dir, image=None):
    os.makedirs(frames_dir, exist_ok=True)

    def write(frame, items):
        h, w = frame.shape[:2]
        for name, box in items:
            img = frame
            if box:
                x0, y0 = int(box[0] * w), int(box[1] * h)
                x1, y1 = int((box[0] + box[2]) * w), int((box[1] + box[3]) * h)
                if x1 - x0 < 8 or y1 - y0 < 8:
                    continue
                img = frame[y0:y1, x0:x1]
            side = 420 if box else 640
            sc = side / max(img.shape[:2])
            if sc < 1:
                img = cv2.resize(img, (max(1, int(img.shape[1] * sc)), max(1, int(img.shape[0] * sc))), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(frames_dir, name), img, [cv2.IMWRITE_JPEG_QUALITY, 84])

    if image is not None:
        for items in want.values():
            write(image, items)
        return
    cap = cv2.VideoCapture(path)
    last = max(want) if want else -1
    i = 0
    while i <= last:
        if not cap.grab():
            break
        if i in want:
            ok, frame = cap.retrieve()
            if ok:
                write(frame, want[i])
        i += 1
    cap.release()


# ------------------------------------------------------------------ image

def read_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    tmp = tempfile.mkdtemp(prefix="qad_")
    out = os.path.join(tmp, "x.png")
    try:
        subprocess.run(["/usr/bin/sips", "-s", "format", "png", path, "--out", out],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        return cv2.imread(out, cv2.IMREAD_COLOR)
    finally:
        try:
            os.remove(out)
        except OSError:
            pass
        try:
            os.rmdir(tmp)
        except OSError:
            pass


def analyze_image(path, out_dir, progress):
    img = read_image(path)
    if img is None:
        raise RuntimeError("could not open the image")
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    det = Detectors().open()
    try:
        hands, faces, text = det.find_hands(img), det.find_faces(img), det.read_text(img)
    finally:
        det.close()
    want = {}

    def shot(kind, f, box=None, pad=0.0):
        name = f"{kind}_{len(want.get(0, []))}.jpg"
        want.setdefault(0, []).append((name, pad_box(box, pad) if box else None))
        return "frames/" + name

    tsec = lambda f: None  # noqa: E731
    h_flags, sheet = [], []
    for d in hands:
        item = {"frame": 0, "t": None, "img": shot("hand", 0, d["box"], 0.8)}
        if d["score"] < 0.62:
            h_flags.append(dict(item, sev=1.0, why="hand shape unclear"))
        else:
            sheet.append(dict(item, why=""))
    areas = [
        {"id": "hands", "title": "Hands", "score": len(hands), "unit": "hands found",
         "what": "Every hand found in the picture, so you can check them quickly. It cannot count fingers.",
         "cands": h_flags, "more": 0, "sheet": sheet, "has_img": True},
        {"id": "faces", "title": "Faces", "score": None, "unit": "", "count": len(faces),
         "what": "Faces found in the picture. Shape checks need a video.", "cands": [], "more": 0, "has_img": True},
        text_area([(0, text)], shot, tsec),
        detail_area(W, H, 0, os.path.getsize(path), 0, [blockiness(gray)], [grain(gray)], sharpness(gray)),
    ]
    for a in areas:
        for c in a.get("cands", []):
            c["t"] = None
            c.pop("box", None)
    want.setdefault(0, []).append(("poster.jpg", None))
    save_frames(path, want, os.path.join(out_dir, "frames"), image=img)
    d = areas[-1]
    return {"media": {"width": W, "height": H}, "shots": [], "areas": areas, "notes": [], "poster": "frames/poster.jpg",
            "scores": {"block": d["score"], "grain": r(grain(gray), 2), "sharp": r(sharpness(gray), 0)}}


# ------------------------------------------------------------------ status + entry point

BASE_KEYS = {"flicker": "flicker", "shimmer": "shimmer", "pops": "pops", "jitter": "jitter", "repeat": "repeat"}


def grade(report, baseline):
    """Turn numbers into 'ok' / 'look'. A flag only ever means 'look at this'."""
    todo = 0
    for a in report["areas"]:
        flags = a.get("cands", [])
        a["flags"] = flags
        a.pop("cands", None)
        pct = percentile_in(baseline, BASE_KEYS.get(a["id"], ""), a.get("score"))
        a["pct"] = pct
        look = bool(flags) and not a.get("rank_only")
        if a["id"] == "detail":
            look = bool(a.get("problems"))
        if a["id"] in ("flicker", "shimmer", "pops", "jitter") and pct is not None and pct >= 92:
            look = True
        a["status"] = "look" if look else "ok"
        a["summary"] = summarise(a, pct)
        todo += 1 if look else 0
    report["to_look_at"] = todo


def summarise(a, pct):
    nf = len(a.get("flags", [])) + a.get("more", 0)
    cmp_ = ""
    if pct is not None and a["id"] in ("flicker", "shimmer", "pops", "jitter"):
        cmp_ = f" Higher than {pct}% of your recent videos." if pct >= 92 else f" In the normal range for your videos (higher than {pct}%)."
    i = a["id"]
    if i == "flicker":
        return (f"{nf} moment{'s' if nf != 1 else ''} where the brightness jumps." if nf else "No brightness jumps.") + cmp_
    if i == "shimmer":
        if a.get("score") is None:
            return "Not measured: nothing in the picture stays still long enough."
        return f"Level {a['score']}." + cmp_ + (" The frames below are the strongest in each shot." if a.get("flags") else "")
    if i == "pops":
        return (f"{nf} frame{'s' if nf != 1 else ''} where the picture changes abruptly." if nf else "No abrupt changes inside shots.") + cmp_
    if i == "jitter":
        return (f"{nf} camera jolt{'s' if nf != 1 else ''}." if nf else "Camera movement is smooth.") + cmp_
    if i == "soft":
        return f"{nf} stretch{'es' if nf != 1 else ''} that go soft." if nf else "No frames go soft."
    if i == "repeat":
        return f"{nf} freeze{'s' if nf != 1 else ''} ({a.get('count_runs', 0)} repeated frames)." if nf else "No frozen frames."
    if i == "hands":
        if not a.get("score"):
            return "No hands found."
        return (f"{nf} frame{'s' if nf != 1 else ''} to check." if nf else "Nothing stood out.") + f" Hands found in {a['score']} {a['unit']}."
    if i == "faces":
        if not a.get("count"):
            return "No faces found."
        return f"{nf} frame{'s' if nf != 1 else ''} to check." if nf else "Face shape stays steady."
    if i == "text":
        if not a.get("score"):
            return "No text found in the picture."
        ok = len(a.get("read", []))
        return (f"{nf} piece{'s' if nf != 1 else ''} of text to check. " if nf else "") + f"{ok} read fine."
    if i == "detail":
        return "; ".join(a["problems"]).capitalize() + "." if a.get("problems") else "Nothing to fix."
    return ""


def analyze(path, name=None, progress=None, baseline="auto"):
    """Full report for one file. Writes reports/<id>/report.json + provenance.json + frames."""
    t0 = time.time()
    name = name or os.path.basename(path)
    if progress:
        progress(0.01, "Reading provenance")
    prov = ingest.ingest(path, name)
    rid = prov["sha256"][:12]
    out_dir = os.path.join(REPORTS, rid)
    os.makedirs(out_dir, exist_ok=True)
    ingest.save(prov, out_dir)
    kind = prov["media_kind"]
    if kind == "video":
        rep = analyze_video(path, out_dir, progress)
    elif kind == "image":
        rep = analyze_image(path, out_dir, progress)
    else:
        raise RuntimeError("not a video or image")
    grade(rep, load_baseline() if baseline == "auto" else baseline)
    m = prov["markers"]
    rep.update({
        "id": rid, "name": name, "kind": kind, "size": prov["size"], "sha256": prov["sha256"],
        "provenance": {"verdict": m["verdict"], "verdict_text": m["verdict_text"],
                       "labels": [x for x in m["labels"] if x["strength"] != "INFO"],
                       "fingerprints": m["fingerprints"], "tag_count": len(m["tags"]), "record": "provenance.json"},
        "took": r(time.time() - t0, 1),
    })
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(rep, f)
    if progress:
        progress(1.0, "Done")
    return rep


def build_baseline(folders):
    files = []
    for fo in folders:
        if os.path.isfile(fo):
            files.append(fo)
            continue
        for root, _, names in os.walk(fo):
            files += [os.path.join(root, x) for x in sorted(names) if ingest.kind_of(x) == "video" and not x.startswith(".")]
    out = {}
    for k, p in enumerate(files):
        try:
            rep = analyze(p, baseline=None)
        except Exception as ex:
            print(f"  skip {os.path.basename(p)}: {ex}")
            continue
        for key, v in rep["scores"].items():
            if v is not None:
                out.setdefault(key, []).append(v)
        print(f"  {k + 1}/{len(files)} {os.path.basename(p)[:50]:50s} {rep['took']}s  " +
              " ".join(f"{a['id']}={a.get('score')}/{len(a['flags'])}" for a in rep["areas"][:6]))
    out["files"] = len(files)
    out["built"] = time.strftime("%Y-%m-%d")
    with open(BASELINE, "w") as f:
        json.dump(out, f)
    print(f"baseline saved from {len(files)} videos")


def main(argv):
    try:
        os.nice(10)
    except OSError:
        pass
    if argv and argv[0] == "--baseline":
        return build_baseline(argv[1:])
    for p in argv:
        rep = analyze(p, progress=None)
        print(f"\n{rep['name']}  ({rep['took']} s)  provenance: {rep['provenance']['verdict_text']}")
        for a in rep["areas"]:
            mark = "LOOK" if a["status"] == "look" else " ok "
            print(f"  [{mark}] {a['title']:20s} {a['summary']}")
            for fl in a["flags"]:
                print(f"           {fl['t'] if fl['t'] is not None else '':>6} s  {fl['why']}")
        print(f"  report: {os.path.join(REPORTS, rep['id'])}")


if __name__ == "__main__":
    main(sys.argv[1:])
