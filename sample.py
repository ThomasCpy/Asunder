import sys
from pathlib import Path

import numpy as np

SPLAT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("output/photos/splat.ply")
C0 = 0.28209479177387814  # zeroth spherical harmonic, turns f_dc into a colour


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


def main():
    splat = load_splat(SPLAT)
    print(f"{len(splat[0])} Gaussians in {SPLAT}")


if __name__ == "__main__":
    main()
