from pathlib import Path

import cv2
import numpy as np

from scene import Scene, find_plain

ROOT = Path(__file__).resolve().parent.parent
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
MAX_POINTS = 300_000  # points sent to the 3D view
C0 = 0.28209479177387814


# lists the photos of a folder in shooting order
def list_photos(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_TYPES)


# returns the output folder that the scripts use for a photo folder
def output_folder(folder):
    return ROOT / "output" / Path(folder).resolve().name


# makes a small JPEG of a photo and measures how sharp it is
def thumbnail(path):
    photo = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
    scale = 360 / max(photo.shape[:2])
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sharpness = cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes(), float(sharpness)


# reads any binary .ply of plain vertices
def read_ply(path):
    types = {"float": "<f4", "double": "<f8", "uchar": "u1"}
    fields = []
    with open(path, "rb") as f:
        while (line := f.readline().split())[0] != b"end_header":
            if line[0] == b"element":
                count = int(line[2])
            if line[0] == b"property":
                fields.append((line[2].decode(), types[line[1].decode()]))
        return np.frombuffer(f.read(), fields, count)


# number of points in a .ply, or 0 when there is none
def count_ply(path):
    if not path.exists():
        return 0
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b"element vertex"):
                return int(line.split()[-1])


# cameras in the levelled scene, for the 3D view
def view_cameras(out):
    scene = Scene(out)
    return [{"position": p.tolist(), "up": u.tolist(), "forward": f.tolist(), "fov": scene.fov} for p, u, f in zip(scene.positions, scene.ups, scene.forwards)]


# points of a step as packed positions then colours, for the 3D view
def cloud(out, step):
    if step == "cameras":
        import pycolmap
        points = pycolmap.Reconstruction(out / "dataset" / "sparse" / "0").points3D.values()
        xyz, rgb = np.array([p.xyz for p in points]), np.array([p.color for p in points])
    else:
        data = read_ply(out / ("splat.ply" if step == "splat" else "points.ply"))
        data = data[np.random.default_rng(0).permutation(len(data))[:MAX_POINTS]]
        xyz = np.stack([data["x"], data["y"], data["z"]], 1)
        if step == "splat":
            data_rgb = np.stack([data[f"f_dc_{i}"] for i in range(3)], 1)
            rgb = np.clip(0.5 + C0 * data_rgb, 0, 1) * 255
        else:
            rgb = np.stack([data["red"], data["green"], data["blue"]], 1)
    rgba = np.zeros((len(xyz), 4), "u1")
    rgba[:, :3] = rgb
    scene = Scene(out)
    if step == "splat":  # the last value is the slider position from which a plain point shows, 0 for a detail
        scales = np.exp(np.stack([data[f"scale_{i}"] for i in range(3)], 1))
        plain = find_plain({name: data[name] for name in data.dtype.names}, scales, scene.distance(xyz))
        rgba[plain, 3] = np.random.default_rng(1).integers(1, 256, plain.sum())
    return scene.place(xyz).astype("<f4").tobytes() + rgba.tobytes()
