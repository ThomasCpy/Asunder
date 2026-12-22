import sys
from pathlib import Path

import cv2
import numpy as np
import pycolmap

DATASET = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("output/photos/dataset")
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 640  # long edge used to compute depth, higher is sharper but slower
PLANES = 128  # number of depths tried for each pixel
MIN_MATCH = 0.55  # how well a pixel must match the other photos, from 0 to 1
MIN_VIEWS = 3  # how many other photos must agree on the depth
MAX_TEXTURE = 60  # contrast above this is detail, below it is a plain surface
C0 = 0.28209479177387814  # zeroth spherical harmonic, turns a colour into f_dc
COLUMNS = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3", "plain"]


# reads the photos, poses and nearest and farthest depths written by poses.py
def load_views(folder):
    model = pycolmap.Reconstruction(folder / "sparse" / "0")
    views = []
    for image in sorted(model.images.values(), key=lambda i: i.name):
        photo = cv2.imread(str(folder / "images" / image.name))
        scale = SIZE / max(photo.shape[:2])
        small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        K = model.cameras[image.camera_id].calibration_matrix()
        K[0] *= small.shape[1] / photo.shape[1]
        K[1] *= small.shape[0] / photo.shape[0]
        pose = image.cam_from_world().matrix()
        R, t = pose[:, :3], pose[:, 3]
        points = np.array([model.points3D[p.point3D_id].xyz for p in image.points2D if p.has_point3D()])
        near, far = np.quantile((points @ R.T + t)[:, 2], [0.01, 0.98])
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        views.append({"color": small[:, :, ::-1] / 255, "gray": gray, "K": K, "R": R, "t": t, "center": -R.T @ t, "near": near * 0.8, "far": far * 1.3})
    return views


# picks close cameras, skipping every other one so they are not too close
def neighbours(views, i, count):
    distance = [np.linalg.norm(v["center"] - views[i]["center"]) for v in views]
    apart = np.array([v["R"][2] @ views[i]["R"][2] < 0.7 for v in views])  # cameras looking elsewhere come last
    distance = np.array(distance) + apart * 1e6
    return [views[j] for j in np.argsort(distance)[2:2 * count + 2:2]]


# local mean and variance of an image
def stats(image):
    mean = cv2.blur(image, (7, 7))
    return mean, np.maximum(cv2.blur(image * image, (7, 7)) - mean * mean, 0)


# tries many depths for every pixel and keeps the one where the other photos match best
def depth_map(view, others):
    gray, K, height, width = view["gray"], view["K"], *view["gray"].shape
    mean, var = stats(gray)
    best, depth = np.zeros_like(gray), np.ones_like(gray)
    for inverse in np.linspace(1 / view["far"], 1 / view["near"], PLANES):
        scores = []
        for other in others:
            R = other["R"] @ view["R"].T
            t = other["t"] - R @ view["t"]
            homography = other["K"] @ (R + np.outer(t, [0, 0, inverse])) @ np.linalg.inv(K)
            warped = cv2.warpPerspective(other["gray"], homography, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            other_mean, other_var = stats(warped)
            scores.append((cv2.blur(gray * warped, (7, 7)) - mean * other_mean) / np.sqrt((var + 4) * (other_var + 4)))
        score = cv2.blur(np.sort(scores, 0)[len(scores) // 2:].mean(0), (5, 5))  # the best half ignores hidden views
        better = score > best
        best[better], depth[better] = score[better], 1 / inverse
    best[var < 6] = 0  # blank areas cannot be matched
    return depth, best


# turns the pixels of a depth map into 3D points
def unproject(view, mask, depth):
    y, x = np.nonzero(mask)
    rays = np.stack([x + 0.5, y + 0.5, np.ones(len(x))], 1) @ np.linalg.inv(view["K"]).T
    return (rays * depth[mask][:, None] - view["t"]) @ view["R"]


# counts how many other photos see each point at the same depth
def agreement(points, others):
    votes = np.zeros(len(points), int)
    for other in others:
        camera = points @ other["R"].T + other["t"]
        z = np.maximum(camera[:, 2], 1e-6)
        x, y = (camera @ other["K"].T)[:, :2].T / z
        height, width = other["depth"].shape
        inside = (camera[:, 2] > 0) & (x >= 0) & (y >= 0) & (x < width) & (y < height)
        column, row = np.where(inside, x, 0).astype(int), np.where(inside, y, 0).astype(int)
        votes += inside & (other["match"][row, column] > MIN_MATCH) & (abs(other["depth"][row, column] / z - 1) < 0.025)
    return votes


# fits a flat surface to the known points around a plain area, where 1 / depth is linear across the photo
def fit_plane(x, y, inverse, rng):
    points = np.stack([x, y, np.ones(len(x))], 1)
    picks = rng.integers(0, len(x), (300, 3))
    good = abs(np.linalg.det(points[picks])) > 200  # three points in a line define no plane
    planes = np.linalg.solve(points[picks[good]], inverse[picks[good]][..., None])[..., 0]
    if not len(planes):
        return None, None
    errors = planes @ points.T / inverse - 1
    inliers = abs(errors) < 0.02
    best = np.argmax(inliers.sum(1) - 0.5 * (errors > 0.05).sum(1))  # a surface cannot hide the points around it
    inside = inliers[best]
    if inside.sum() < 40:
        return None, None
    return np.linalg.lstsq(points[inside], inverse[inside], rcond=None)[0], inside


# guesses the depth of the plain areas that could not be matched
def fill_plain(view, rng):
    known, depth = view["known"], view["depth"]
    filled = np.zeros_like(depth)
    empty = (~known & (stats(view["gray"])[1] < MAX_TEXTURE)).astype(np.uint8)
    empty = cv2.morphologyEx(empty, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(empty, connectivity=4)
    for i in np.flatnonzero(boxes[:, cv2.CC_STAT_AREA] > 250):
        if i == 0:
            continue
        x0, y0, w, h = boxes[i, :4]
        window = np.s_[max(0, y0 - 14):y0 + h + 14, max(0, x0 - 14):x0 + w + 14]
        area = labels[window] == i
        y, x = np.nonzero((cv2.dilate(area.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & known[window])
        if len(x) < 60:
            continue
        chosen = rng.permutation(len(x))[:800]
        x, y = x[chosen], y[chosen]
        plane, inside = fit_plane(x, y, 1 / depth[window][y, x], rng)
        if plane is None or inside.mean() < 0.2:
            continue
        spread = np.sqrt(np.linalg.eigvalsh(np.cov(x[inside], y[inside]))[0])
        if spread < 0.12 * np.sqrt(area.sum()):  # an edge on one side only says nothing about the slope
            continue
        rows, columns = np.nonzero(area)
        inverse = plane[0] * columns + plane[1] * rows + plane[2]
        if inverse.min() < 0.5 / view["far"] or inverse.max() > 1.2 / view["near"]:
            continue
        filled[window][rows, columns] = 1 / inverse
    return filled


# keeps guessed points that other photos also guess, and that hide nothing already known
def check_plain(points, others):
    votes, hidden = np.zeros(len(points), int), np.zeros(len(points), int)
    for other in others:
        camera = points @ other["R"].T + other["t"]
        z = np.maximum(camera[:, 2], 1e-6)
        x, y = (camera @ other["K"].T)[:, :2].T / z
        height, width = other["depth"].shape
        inside = (camera[:, 2] > 0) & (x >= 0) & (y >= 0) & (x < width) & (y < height)
        column, row = np.where(inside, x, 0).astype(int), np.where(inside, y, 0).astype(int)
        known, guess = other["known"][row, column], other["filled"][row, column]
        surface = np.where(known, other["depth"][row, column], guess)
        votes += inside & (surface > 0) & (abs(surface / z - 1) < 0.04)
        hidden += inside & known & (z < surface * 0.94)
    return (votes >= 2) & (hidden <= 1)


# makes one small round Gaussian per point, as wide as its pixel
def make_splats(view, mask, points, depth, plain=0):
    rows = np.zeros((len(points), len(COLUMNS)), "<f4")
    rows[:, :3] = points
    rows[:, 3:6] = (view["color"][mask] - 0.5) / C0
    rows[:, 6] = 3  # about 95 % opaque
    rows[:, 7:10] = np.log(depth[mask] / view["K"][0, 0] / 2 * (2 if plain else 1))[:, None]  # one plain pixel in 4 is kept, twice as wide
    rows[:, 10] = 1
    rows[:, 14] = plain
    return rows


# writes the splats in the same format as train.py
def write_splat(path, rows):
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(rows)}\n"
    header += "".join(f"property float {name}\n" for name in COLUMNS) + "end_header\n"
    path.write_bytes(header.encode() + rows.tobytes())


def main():
    views = load_views(DATASET)
    for i, view in enumerate(views):
        view["depth"], view["match"] = depth_map(view, neighbours(views, i, 6))
        print(f"depth {i + 1}/{len(views)}")
    rows, rng = [], np.random.default_rng(0)
    for i, view in enumerate(views):
        view["known"] = view["match"] > MIN_MATCH
        points = unproject(view, view["known"], view["depth"])
        keep = agreement(points, neighbours(views, i, 8)) >= MIN_VIEWS
        view["known"][view["known"]] = keep
        rows.append(make_splats(view, view["known"], points[keep], view["depth"]))
    for view in views:
        view["filled"] = fill_plain(view, rng)
    for i, view in enumerate(views):
        mask = (view["filled"] > 0) & (rng.random(view["filled"].shape) < 0.25)
        points = unproject(view, mask, view["filled"])
        keep = check_plain(points, neighbours(views, i, 8))
        mask[mask] = keep
        rows.append(make_splats(view, mask, points[keep], view["filled"], plain=1))
    rows = np.concatenate(rows)
    out = DATASET.parent / "splat.ply"
    write_splat(out, rows)
    print(f"Done, {len(rows)} splats saved to {out}")


if __name__ == "__main__":
    main()
