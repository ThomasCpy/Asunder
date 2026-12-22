import json
import sys
from pathlib import Path

import numpy as np

SPLAT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("output/photos/splat.ply")
CROP = float(sys.argv[2]) if len(sys.argv) > 2 else 0  # radius kept around the subject, 1 reaches the cameras and 0 keeps everything
N_POINTS = 2_000_000
MIN_OPACITY = 0.05  # nearly invisible Gaussians give no points
C0 = 0.28209479177387814  # zeroth spherical harmonic, turns f_dc into a colour
HEADER = "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"


# reads a float-only binary splat .ply into named columns
def read_ply(path):
    names = []
    with open(path, "rb") as f:
        while (line := f.readline().strip()) != b"end_header":
            if line.startswith(b"element vertex"):
                n = int(line.split()[-1])
            if line.startswith(b"property"):
                names.append(line.split()[-1].decode())
        data = np.frombuffer(f.read(), dtype="<f4").reshape(n, len(names))
    return {name: data[:, i] for i, name in enumerate(names)}


# turns the stored columns into positions, scales, rotations, opacities and colours
def load_splat(path):
    c = read_ply(path)
    means = np.stack([c["x"], c["y"], c["z"]], 1)
    scales = np.exp(np.stack([c[f"scale_{i}"] for i in range(3)], 1))
    quats = np.stack([c[f"rot_{i}"] for i in range(4)], 1)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    opacities = 1 / (1 + np.exp(-c["opacity"]))
    colors = np.clip(0.5 + C0 * np.stack([c[f"f_dc_{i}"] for i in range(3)], 1), 0, 1)
    return means, scales, quats, opacities, colors


# keeps the Gaussians near the point that all cameras look at
def crop(splat, radius):
    cameras = json.loads(SPLAT.with_name("cameras.json").read_text())
    positions, forwards = [np.array([c[key] for c in cameras]) for key in ("position", "forward")]
    planes = np.eye(3) - forwards[:, :, None] * forwards[:, None, :]
    center = np.linalg.lstsq(planes.sum(0), (planes @ positions[:, :, None]).sum(0)[:, 0], rcond=None)[0]
    orbit = np.median(np.linalg.norm(positions - center, axis=1))
    keep = np.linalg.norm(splat[0] - center, axis=1) < radius * orbit
    if not keep.any():
        sys.exit("No Gaussians inside the crop, use a larger radius")
    return [column[keep] for column in splat]


# rotation matrices from unit quaternions stored w first
def rotations(q):
    w, x, y, z = q.T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], 1).reshape(-1, 3, 3)


# draws points from each Gaussian, more of them for big opaque ones
def sample(means, scales, quats, opacities, colors, n_points, rng):
    keep = (opacities > MIN_OPACITY) & (scales.max(1) <= np.quantile(scales.max(1), 0.995))
    means, scales, quats, opacities, colors = means[keep], scales[keep], quats[keep], opacities[keep], colors[keep]
    weight = opacities * np.sort(scales, 1)[:, 1:].prod(1)  # opacity times the area of the two largest axes
    idx = np.repeat(np.arange(len(means)), rng.poisson(n_points * weight / weight.sum()))
    z = rng.standard_normal((len(idx), 3), dtype=np.float32)
    while (far := np.abs(z) > 2).any():
        z[far] = rng.standard_normal(far.sum(), dtype=np.float32)  # redraws anything past 2 sigma so no point strays
    points = means[idx] + np.einsum("nij,nj->ni", rotations(quats[idx]), scales[idx] * z)
    return points, colors[idx]


# writes points with colours as a binary .ply that Blender imports directly
def write_ply(path, points, colors):
    rows = np.zeros(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rows["x"], rows["y"], rows["z"] = points.T
    rows["red"], rows["green"], rows["blue"] = (colors * 255).round().astype(np.uint8).T
    with open(path, "wb") as f:
        f.write(HEADER.format(len(rows)).encode())
        f.write(rows.tobytes())


def main():
    splat = load_splat(SPLAT)
    print(f"{len(splat[0])} Gaussians in {SPLAT}")
    if CROP:
        splat = crop(splat, CROP)
        print(f"{len(splat[0])} Gaussians inside the crop")
    points, colors = sample(*splat, N_POINTS, np.random.default_rng(0))
    out = SPLAT.with_name("points.ply")
    write_ply(out, points, colors)
    print(f"Done, {len(points)} points saved to {out}")


if __name__ == "__main__":
    main()
