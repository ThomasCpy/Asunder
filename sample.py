import sys
from pathlib import Path

import numpy as np

from scene import Scene, find_plain

SPLAT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("output/photos/splat.ply")
CROP = float(sys.argv[2]) if len(sys.argv) > 2 else 0  # radius kept around the middle, 1 is the distance of the subject and 0 keeps everything
PLAIN = float(sys.argv[3]) if len(sys.argv) > 3 else 1  # share of the plain surfaces that is kept, 0 leaves only the details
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
def load_splat(c):
    means = np.stack([c["x"], c["y"], c["z"]], 1)
    scales = np.exp(np.stack([c[f"scale_{i}"] for i in range(3)], 1))
    quats = np.stack([c[f"rot_{i}"] for i in range(4)], 1)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    opacities = 1 / (1 + np.exp(-c["opacity"]))
    colors = np.clip(0.5 + C0 * np.stack([c[f"f_dc_{i}"] for i in range(3)], 1), 0, 1)
    return means, scales, quats, opacities, colors


# rotation matrices from unit quaternions stored w first
def rotations(q):
    w, x, y, z = q.T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], 1).reshape(-1, 3, 3)


# draws points from each Gaussian, more of them for big opaque ones
def sample(means, scales, quats, opacities, colors, n_points, rng, distance, share):
    apparent = scales.max(1) / distance
    keep = (opacities > MIN_OPACITY) & (apparent <= np.quantile(apparent, 0.995))
    distance, share = distance[keep], share[keep]
    means, scales, quats, opacities, colors = means[keep], scales[keep], quats[keep], opacities[keep], colors[keep]
    weight = opacities * np.sort(scales, 1)[:, 1:].prod(1) / distance**2 * share  # opacity times the area of the two largest axes, as seen from the camera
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
    columns = read_ply(SPLAT)
    splat = load_splat(columns)
    print(f"{len(splat[0])} Gaussians in {SPLAT}")
    scene = Scene(SPLAT.parent)
    kept = scene.keep(splat[0], CROP)
    if not kept.any():
        sys.exit("No Gaussians inside the crop, use a larger radius")
    distance = scene.distance(splat[0])
    share = np.where(find_plain(columns, splat[1], distance), PLAIN, 1)
    splat, distance, share = [column[kept] for column in splat], distance[kept], share[kept]
    print(f"{len(splat[0])} Gaussians kept, {'scene' if scene.inside else 'object'} mode")
    points, colors = sample(*splat, N_POINTS, np.random.default_rng(0), distance, share)
    out = SPLAT.with_name("points.ply")
    write_ply(out, scene.pull(points), colors)
    print(f"Done, {len(points)} points saved to {out}")


if __name__ == "__main__":
    main()
