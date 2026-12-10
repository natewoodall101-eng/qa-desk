#!/usr/bin/env python3
"""QA Desk: local drag-and-drop quality check for videos and images.

.venv/bin/python app.py      then open http://127.0.0.1:8878
Files never leave this Mac. The page sends a file to this local server, which
reads its provenance, measures picture quality, saves a report under reports/
and deletes its temporary copy. The original file is never changed.
"""
import json
import mimetypes
import os
import queue
import sys
import tempfile
import threading
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze  # noqa: E402

PORT = int(os.environ.get("PORT", "8878"))
MAX_BYTES = 8 * 1024 ** 3
JOBS = {}
WORK = queue.Queue()


def worker():
    try:
        os.nice(10)
    except OSError:
        pass
    while True:
        jid, path, name = WORK.get()
        job = JOBS[jid]
        job["state"] = "running"

        def progress(p, msg, job=job):
            job["pct"], job["msg"] = round(p, 3), msg

        try:
            job["report"] = analyze.analyze(path, name=name, progress=progress)
            job["state"] = "done"
        except Exception as ex:
            job["state"], job["error"] = "error", f"{type(ex).__name__}: {ex}"
        finally:
            try:
                os.remove(path)
                os.rmdir(os.path.dirname(path))
            except OSError:
                pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urllib.parse.unquote(self.path.split("?")[0])
        if path in ("/", "/index.html"):
            with open(os.path.join(HERE, "page.html"), "rb") as f:
                return self.send(200, f.read(), "text/html; charset=utf-8")
        if path.startswith("/job/"):
            job = JOBS.get(path[5:])
            return self.send(200, job) if job else self.send(404, {"error": "no such job"})
        if path == "/baseline":
            b = analyze.load_baseline() or {}
            return self.send(200, {"files": b.get("files", 0), "built": b.get("built")})
        if path.startswith("/reports/"):
            full = os.path.realpath(os.path.join(analyze.REPORTS, path[9:]))
            if full.startswith(os.path.realpath(analyze.REPORTS) + os.sep) and os.path.isfile(full):
                with open(full, "rb") as f:
                    return self.send(200, f.read(), mimetypes.guess_type(full)[0] or "application/octet-stream")
        self.send(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.startswith("/analyze"):
            return self.send(404, {"error": "not found"})
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        name = os.path.basename(q.get("name", ["file"])[0]) or "file"
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length > MAX_BYTES:
            return self.send(413, {"error": "file is over 8 GB"})
        tmpdir = tempfile.mkdtemp(prefix="qad_up_")
        path = os.path.join(tmpdir, name)
        with open(path, "wb") as out:
            left = length
            while left > 0:
                chunk = self.rfile.read(min(left, 4 * 1024 * 1024))
                if not chunk:
                    break
                out.write(chunk)
                left -= len(chunk)
        if left:
            os.remove(path)
            os.rmdir(tmpdir)
            return self.send(400, {"error": "upload was cut off"})
        jid = uuid.uuid4().hex[:12]
        JOBS[jid] = {"state": "queued", "pct": 0, "msg": "Waiting", "name": name}
        WORK.put((jid, path, name))
        self.send(200, {"job": jid})


if __name__ == "__main__":
    threading.Thread(target=worker, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"QA Desk running at http://127.0.0.1:{PORT}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
