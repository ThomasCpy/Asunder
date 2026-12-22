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
C0 = 0.28209479177387814  # zeroth spherical harmonic, turns a colour into f_dc
COLUMNS = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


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
def unproject(view, mask):
    y, x = np.nonzero(mask)
    rays = np.stack([x + 0.5, y + 0.5, np.ones(len(x))], 1) @ np.linalg.inv(view["K"]).T
    return (rays * view["depth"][mask][:, None] - view["t"]) @ view["R"]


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


# makes one small round Gaussian per point, as wide as its pixel
def make_splats(view, mask, points):
    rows = np.zeros((len(points), len(COLUMNS)), "<f4")
    rows[:, :3] = points
    rows[:, 3:6] = (view["color"][mask] - 0.5) / C0
    rows[:, 6] = 3  # about 95 % opaque
    rows[:, 7:10] = np.log(view["depth"][mask] / view["K"][0, 0] / 2)[:, None]
    rows[:, 10] = 1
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
    rows = []
    for i, view in enumerate(views):
        mask = view["match"] > MIN_MATCH
        points = unproject(view, mask)
        keep = agreement(points, neighbours(views, i, 8)) >= MIN_VIEWS
        mask[mask] = keep
        rows.append(make_splats(view, mask, points[keep]))
    rows = np.concatenate(rows)
    out = DATASET.parent / "splat.ply"
    write_splat(out, rows)
    print(f"Done, {len(rows)} splats saved to {out}")


if __name__ == "__main__":
    main()
