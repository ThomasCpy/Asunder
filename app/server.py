import json
import mimetypes
import os
import secrets
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import jobs, project

WEB = Path(__file__).resolve().parent / "web"
HOME = str(Path.home() / ".asunder")
SETTINGS = Path(HOME) / "settings.json"
TOKEN = secrets.token_urlsafe(24)
FILES = {"still": "still.png", "clip": "clip.mp4"}
PICKER = "import sys, tkinter as tk\nfrom tkinter import filedialog\nroot = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)\nsys.stdout.write(filedialog.askdirectory(initialdir=sys.argv[1] or None, title='Choose the folder with your photos') or '')"


# everything the app remembers while it runs
class State:
    def __init__(self):
        self.settings = json.loads(SETTINGS.read_text()) if SETTINGS.exists() else {}
        self.photos, self.thumbs, self.job = [], {}, None
        self.lock, self.last_ping = threading.Lock(), time.time()
        if os.path.isdir(self.settings.get("folder", "")):
            self.photos = project.list_photos(self.settings["folder"])

    def job_running(self):
        return self.job is not None and self.job.running

    def save(self, changes):
        self.settings.update(changes)
        SETTINGS.parent.mkdir(exist_ok=True)
        SETTINGS.write_text(json.dumps(self.settings, indent=2))

    def public(self):
        folder = self.settings.get("folder", "") if self.photos else ""
        return {
            "folder": folder, "photos": [p.name for p in self.photos], "look": self.settings.get("look"),
            "done": jobs.summary(folder) if folder else {}, "output": str(project.output_folder(folder)) if folder else "",
            "gpu": jobs.has_gpu(), "blender": jobs.find_blender(), "job": self.job.public() if self.job else None,
        }


STATE = State()


# opens the output folder in the file manager
def reveal(path):
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, body, kind="application/json", cache="no-store"):
        body = json.dumps(body).encode() if isinstance(body, (dict, list)) else body
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def answer(self, action):
        try:
            action()
        except (ValueError, FileNotFoundError) as error:
            self.reply(400, {"error": str(error)})
        except ConnectionError:
            pass
        except Exception as error:
            traceback.print_exc()
            self.reply(500, {"error": str(error)})

    def do_GET(self):
        self.answer(self.get)

    def do_POST(self):
        self.answer(self.post)

    def get(self):
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/":
            return self.reply(200, (WEB / "index.html").read_text("utf-8").replace("__TOKEN__", TOKEN).encode(), "text/html; charset=utf-8")
        if url.path.startswith("/static/"):
            path = (WEB / url.path[8:]).resolve()
            if WEB in path.parents and path.is_file():
                return self.reply(200, path.read_bytes(), mimetypes.guess_type(path)[0] or "application/octet-stream")
            return self.reply(404, {"error": "Not found"})
        if not secrets.compare_digest(self.headers.get("X-Token") or query.get("t", ""), TOKEN):
            return self.reply(403, {"error": "Forbidden"})
        STATE.last_ping = time.time()
        if url.path == "/api/state":
            return self.reply(200, STATE.public())
        out = project.output_folder(STATE.settings.get("folder", ""))
        if url.path == "/api/photo":
            path = STATE.photos[int(query["i"])]
            if path not in STATE.thumbs:
                STATE.thumbs[path] = project.thumbnail(path)
            return self.reply(200, STATE.thumbs[path][0], "image/jpeg", "max-age=3600")
        if url.path == "/api/sharpness":
            for path in STATE.photos:
                if path not in STATE.thumbs:
                    STATE.thumbs[path] = project.thumbnail(path)
            return self.reply(200, [STATE.thumbs[p][1] for p in STATE.photos])
        if url.path == "/api/cameras":
            return self.reply(200, project.view_cameras(out))
        if url.path == "/api/cloud":
            return self.reply(200, project.cloud(out, query["step"]), "application/octet-stream")
        if url.path == "/api/file":
            path = out / FILES[query["name"]]
            return self.reply(200, path.read_bytes(), mimetypes.guess_type(path)[0])
        return self.reply(404, {"error": "Not found"})

    def post(self):
        if not secrets.compare_digest(self.headers.get("X-Token") or "", TOKEN):
            return self.reply(403, {"error": "Forbidden"})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        route = urlparse(self.path).path
        if route == "/api/cancel":
            if STATE.job_running():
                STATE.job.cancel()
        elif route == "/api/look":
            STATE.save({"look": body})
        elif route == "/api/reveal":
            reveal(project.output_folder(STATE.settings["folder"]))
        elif route in ("/api/open", "/api/run") and STATE.job_running():
            raise ValueError("A step is still running")
        elif route == "/api/pick":
            result = subprocess.run([sys.executable, "-c", PICKER, STATE.settings.get("folder", "")], capture_output=True, text=True)
            return self.reply(200, {"path": result.stdout.strip()})
        elif route == "/api/open":
            photos = project.list_photos(body["path"])
            if not photos:
                raise ValueError("No JPEG, PNG or TIFF photos in this folder")
            STATE.photos, STATE.thumbs, STATE.job = photos, {}, None
            STATE.save({"folder": body["path"]})
        elif route == "/api/run":
            with STATE.lock:
                if body["step"] in ("still", "video") and not jobs.find_blender():
                    raise ValueError("Blender not found")
                STATE.job = jobs.Job(STATE.settings["folder"], body["step"], body.get("options", {}))
        else:
            return self.reply(404, {"error": "Not found"})
        self.reply(200, STATE.public())


# starts the local server on a free port
def make_server(port=0):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server
