import json
from pathlib import Path

import numpy as np

UNIT = 5  # the subject, or the surroundings of a scene, are scaled to sit about 5 m from the camera
FAR = 200  # anything further is pulled back to this distance, it looks the same from where the photos were taken


# finds the point all cameras look at
def look_at_point(positions, forwards):
    planes = np.eye(3) - forwards[:, :, None] * forwards[:, None, :]
    return np.linalg.lstsq(planes.sum(0), (planes @ positions[:, :, None]).sum(0)[:, 0], rcond=None)[0]


# tells a scene filmed from inside from an object filmed all around
def filmed_from_inside(positions, forwards, center):
    toward = center - positions
    toward /= np.linalg.norm(toward, axis=1, keepdims=True) + 1e-9
    return bool(np.mean((toward * forwards).sum(1) > 0.8) < 0.7)


# shortest rotation that brings a direction to the vertical
def upright(up):
    x, y, z = up / np.linalg.norm(up)
    if z < -0.9999:
        return np.diag([1.0, -1.0, -1.0])
    cross = np.array([[0, 0, -x], [0, 0, -y], [x, y, 0]])
    return np.eye(3) + cross + cross @ cross / (1 + z)


# tells plain surfaces from details, either marked by train_cpu.py or made of Gaussians that look large
def find_plain(columns, scales, distance):
    if "plain" in columns:
        return np.asarray(columns["plain"]) > 0.5
    apparent = np.sort(scales, 1)[:, 1:].prod(1) / distance**2
    return apparent > 10 * np.median(apparent)


class Scene:
    # reads cameras.json and works out how to centre, level and scale the scene
    def __init__(self, folder):
        cameras = json.loads((Path(folder) / "cameras.json").read_text())
        positions, ups, forwards = [np.array([c[key] for c in cameras]) for key in ("position", "up", "forward")]
        center = look_at_point(positions, forwards)
        self.detected = filmed_from_inside(positions, forwards, center)
        choice = Path(folder) / "scene.json"
        self.inside = json.loads(choice.read_text())["inside"] if choice.exists() else self.detected
        distance = np.median(np.linalg.norm(positions - center, axis=1))
        if self.inside:
            center = np.median(positions, axis=0)
            spread = np.median(np.linalg.norm(positions - center, axis=1))
            distance = np.median([c.get("near", spread * 4) for c in cameras])
        self.center, self.rotation, self.scale = center, upright(ups.mean(0)), UNIT / distance
        self.fov = cameras[0]["fov"]
        self.positions, self.ups, self.forwards = self.place(positions), ups @ self.rotation.T, forwards @ self.rotation.T

    # moves COLMAP points into the levelled scene
    def place(self, points):
        return (points - self.center) @ self.rotation.T * self.scale

    # how far points are from the viewer of a scene, or 1 for an object
    def distance(self, points):
        if not self.inside:
            return np.ones(len(points))
        return np.maximum(np.linalg.norm(points - self.center, axis=1), 1 / self.scale)

    # keeps what is inside the crop, and in a scene also clears the way of the camera
    def keep(self, points, crop):
        points = self.place(points)
        kept = np.linalg.norm(points, axis=1) < (crop * UNIT if crop else np.inf)
        if self.inside:
            for position in self.positions[::max(1, len(self.positions) // 40)]:
                kept &= np.linalg.norm(points - position, axis=1) > 0.06 * UNIT
        return kept

    # brings very distant points closer without changing their direction
    def pull(self, points):
        if not self.inside:
            return points
        distance = np.linalg.norm(points - self.center, axis=1, keepdims=True) * self.scale
        return self.center + (points - self.center) * np.minimum(1, FAR / np.maximum(distance, 1e-9))
