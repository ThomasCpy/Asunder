from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser

from . import server

PROFILE = os.path.join(server.HOME, "window-profile")


def _browser_candidates():
    if sys.platform == "win32":
        roots = [os.environ.get(k, "") for k in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA")]
        rels = [r"Microsoft\Edge\Application\msedge.exe",
                r"Google\Chrome\Application\chrome.exe",
                r"BraveSoftware\Brave-Browser\Application\brave.exe"]
        return [os.path.join(r, rel) for rel in rels for r in roots if r]
    if sys.platform == "darwin":
        return ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
                "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
                "/Applications/Chromium.app/Contents/MacOS/Chromium"]
    return [shutil.which(n) or "" for n in ("google-chrome", "chromium", "chromium-browser",
                                             "microsoft-edge", "brave-browser")]


def open_window(url: str):
    os.makedirs(PROFILE, exist_ok=True)
    for exe in _browser_candidates():
        if exe and os.path.isfile(exe):
            try:
                return subprocess.Popen([
                    exe, f"--app={url}", f"--user-data-dir={PROFILE}",
                    "--window-size=1360,900", "--no-first-run",
                    "--no-default-browser-check", "--disable-features=Translate",
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError:
                continue
    return None


def main():
    srv = server.make_server(0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/"
    print(f"Asunder is running at {url}")
    print("Keep this window open while you work. Closing the app window quits.")

    proc = open_window(url)
    opened = time.time()
    if proc is not None:
        proc.wait()
        if time.time() - opened > 8:
            _shutdown(srv)
            return
    else:
        webbrowser.open(url)

    server.STATE.last_ping = time.time()
    try:
        while True:
            time.sleep(5)
            idle = time.time() - server.STATE.last_ping
            if idle > 180 and not server.STATE.job_running():
                break
    except KeyboardInterrupt:
        pass
    _shutdown(srv)


def _shutdown(srv):
    if server.STATE.job_running():
        server.STATE.job.cancel()
    srv.shutdown()


if __name__ == "__main__":
    main()
