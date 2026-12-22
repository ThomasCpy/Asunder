import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

from scene import Scene

from . import project

QUICK = {"gpu": "3000", "cpu": "320"}  # steps or image size of a quick splat
FULL = {"gpu": "30000", "cpu": "640"}
SLOWER = {"gpu": 10, "cpu": 4}  # how much longer a full splat takes


# finds Blender on this computer
def find_blender():
    places = [
        os.environ.get("ASUNDER_BLENDER", ""),
        shutil.which("blender") or "",
        *sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender *\blender.exe"), reverse=True),
        "/Applications/Blender.app/Contents/MacOS/Blender",
    ]
    return next((p for p in places if p and os.path.isfile(p)), "")


# tells whether train.py can run here
def has_gpu():
    return bool(shutil.which("nvidia-smi")) and importlib.util.find_spec("gsplat") is not None


# deletes the results that a new run makes out of date
def clear(out, *names):
    for name in names:
        (out / name).unlink(missing_ok=True)


# runs one step of the pipeline in the background, one script after the other
class Job:
    def __init__(self, folder, step, options):
        self.folder, self.step, self.options = folder, step, options
        self.out = project.output_folder(folder)
        self.running, self.error, self.stage, self.progress = True, "", "Starting", None
        self.started, self.process, self.cancelled, self.tail = time.time(), None, False, []
        self.stage_started = self.started
        threading.Thread(target=self.run, daemon=True).start()

    # lists the scripts of a step with a label for each
    def commands(self):
        python = [sys.executable, "-u"]
        if self.step == "cameras":
            return [("Finding cameras", [*python, "poses.py", str(self.folder)])]
        if self.step == "splat":
            engine, quality = self.options["engine"], self.options["quality"]
            clear(self.out, "splat.ply", "points.ply", "still.png", "clip.mp4")
            script = "train.py" if engine == "gpu" else "train_cpu.py"
            amount = (QUICK if quality == "quick" else FULL)[engine]
            return [("Building the splat", [*python, script, str(self.out / "dataset"), amount]), self.sampling()]
        if self.step == "particles":
            clear(self.out, "still.png", "clip.mp4")
            return [self.sampling()]
        blender = find_blender()
        still = self.step == "still"
        look = {**self.options["look"], "VIDEO": not still, "SCALE": 50 if still else 100}
        (self.out / "look.json").write_text(json.dumps(look))
        scene = str(self.out / "scene.blend")
        clear(self.out, "still.png" if still else "clip.mp4")
        build = ("Building the scene", [blender, "-b", "--python-exit-code", "1", "-P", "blender.py", "--", str(self.out)])
        if still:
            return [build, ("Rendering one frame", [blender, "-b", scene, "-o", str(self.out / "still_####"), "-f", str(self.options["frame"])])]
        return [build, ("Rendering the video", [blender, "-b", scene, "-a"])]

    # samples the particles inside the crop chosen in the app
    def sampling(self):
        if self.options.get("inside") is not None:
            (self.out / "scene.json").write_text(json.dumps({"inside": self.options["inside"]}))
        return ("Sampling particles", [sys.executable, "-u", "sample.py", str(self.out / "splat.ply"), str(self.options.get("crop", 0)), str(self.options.get("plain", 1))])

    def run(self):
        try:
            for self.stage, command in self.commands():
                self.progress, self.stage_started = None, time.time()
                self.process = subprocess.Popen(command, cwd=project.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
                for line in self.process.stdout:
                    self.read(line.strip())
                if self.cancelled:
                    break
                if self.process.wait():
                    raise RuntimeError(self.reason())
            self.finish()
        except Exception as error:
            self.error = "" if self.cancelled else str(error)
        self.running = False

    # follows the progress printed by the scripts
    def read(self, line):
        if line:
            self.tail = [*self.tail[-30:], line]
        if self.step == "cameras":
            self.read_cameras(line)
        elif match := re.search(r"(\d+)/(\d+)", line):
            self.progress = int(match[1]) / int(match[2])
        elif match := re.match(r"step (\d+)", line):
            self.progress = int(match[1]) / int(self.commands_amount())
        elif match := re.search(r"(?:append frame |^Fra:)(\d+)", line):
            self.progress = int(match[1]) / self.options["look"]["FRAMES"] if self.step == "video" else None

    # COLMAP restarts its counter in each phase, so each phase gets a share of the bar
    def read_cameras(self, line):
        match = re.search(r"(Processed file|Undistorting image) \[(\d+)/(\d+)\]", line)
        if match:
            part = int(match[2]) / int(match[3])
            self.progress = 0.3 * part if match[1] == "Processed file" else 0.9 + 0.1 * part
        elif re.search(r"matching|Matching", line):
            self.progress = max(self.progress or 0, 0.35)
        elif re.search(r"[Rr]otation averaging|[Gg]lobal positioning|[Bb]undle adjustment", line):
            self.progress = max(self.progress or 0, 0.7)

    def commands_amount(self):
        return (QUICK if self.options["quality"] == "quick" else FULL)["gpu"]

    # keeps the most useful line of a failed script
    def reason(self):
        useful = [line for line in self.tail if "rror" in line or line.startswith(("No ", "GLOMAP"))]
        return (useful or self.tail or ["The script stopped without a message"])[-1]

    # stores what the app needs to remember about a finished step
    def finish(self):
        if self.cancelled:
            return
        if self.step == "splat":
            info = {"engine": self.options["engine"], "quality": self.options["quality"], "seconds": time.time() - self.started, "crop": self.options.get("crop", 0), "plain": self.options.get("plain", 1)}
            (self.out / "splat.json").write_text(json.dumps(info))
        if self.step == "particles":
            saved = self.out / "splat.json"
            info = json.loads(saved.read_text()) if saved.exists() else {}
            saved.write_text(json.dumps({**info, "crop": self.options.get("crop", 0), "plain": self.options.get("plain", 1)}))
        if self.step == "still":
            newest = max(self.out.glob("still_*.png"), key=lambda p: p.stat().st_mtime)
            newest.replace(self.out / "still.png")

    def cancel(self):
        self.cancelled = True
        if self.process:
            self.process.terminate()

    def public(self):
        elapsed = time.time() - self.stage_started
        left = elapsed / self.progress - elapsed if self.progress and elapsed > 3 and self.step != "cameras" else None
        return {"step": self.step, "running": self.running, "stage": self.stage, "progress": self.progress, "left": left, "error": self.error, "cancelled": self.cancelled, "seconds": time.time() - self.started}


# describes what is already done for a photo folder
def summary(folder):
    out = project.output_folder(folder)
    done = {}
    if (out / "cameras.json").exists():
        done["cameras"] = len(json.loads((out / "cameras.json").read_text()))
        done["inside"] = Scene(out).inside
    if (out / "points.ply").exists():
        info = json.loads((out / "splat.json").read_text()) if (out / "splat.json").exists() else {}
        done["splat"] = {"count": project.count_ply(out / "splat.ply"), **info}
        if info.get("quality") == "quick":
            done["splat"]["full_seconds"] = info["seconds"] * SLOWER[info["engine"]]
        done["particles"] = project.count_ply(out / "points.ply")
    for name in ("still.png", "clip.mp4"):
        if (out / name).exists():
            done[name.split(".")[0]] = (out / name).stat().st_mtime
    return done
