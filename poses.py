import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pycolmap

PHOTOS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("photos")
OUT = Path("output") / PHOTOS.resolve().name
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
MAX_SIZE = 3000  # long edge of the images handed to the splat trainer


# stops early when the folder is missing or holds no photos
def check_photos(folder):
    photos = [p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES] if folder.is_dir() else []
    if not photos:
        sys.exit(f"No photos in {folder}, drop your JPEGs there and run again")
    print(f"{len(photos)} photos in {folder}")


# finds SIFT features in every photo and matches every pair, all photos sharing one lens
def extract_and_match(database):
    pycolmap.extract_features(database, PHOTOS, camera_mode=pycolmap.CameraMode.SINGLE)
    pycolmap.match_exhaustive(database)


# solves camera poses with GLOMAP and returns the folder of the biggest model
def solve_poses(database, sparse):
    models = pycolmap.global_mapping(database, PHOTOS, sparse)
    if not models:
        sys.exit("GLOMAP found no model, the photos probably overlap too little")
    best = max(models, key=lambda k: models[k].num_reg_images())
    print(models[best].summary())
    return sparse / str(best)


# writes undistorted photos and poses in the images + sparse/0 layout splat trainers expect
def export_dataset(model_dir, dataset):
    options = pycolmap.UndistortCameraOptions(max_image_size=MAX_SIZE)
    pycolmap.undistort_images(dataset, model_dir, PHOTOS, undistort_options=options)
    (dataset / "sparse" / "0").mkdir()
    for f in (dataset / "sparse").glob("*.bin"):
        f.rename(dataset / "sparse" / "0" / f.name)


# saves position, axes, field of view and typical distance of each photo in shooting order
def export_cameras(dataset):
    model = pycolmap.Reconstruction(dataset / "sparse" / "0")
    cameras = []
    for image in sorted(model.images.values(), key=lambda i: i.name):
        pose = image.cam_from_world().inverse().matrix()
        lens = model.cameras[image.camera_id]
        fov = 2 * np.arctan(lens.height / 2 / lens.calibration_matrix()[1, 1])
        points = np.array([model.points3D[p.point3D_id].xyz for p in image.points2D if p.has_point3D()])
        near = np.quantile((points - pose[:, 3]) @ pose[:, 2], 0.4) if len(points) else 0
        cameras.append({"near": float(near), "position": pose[:, 3].tolist(), "up": (-pose[:, 1]).tolist(), "forward": pose[:, 2].tolist(), "fov": float(fov)})
    (OUT / "cameras.json").write_text(json.dumps(cameras))


def main():
    check_photos(PHOTOS)
    shutil.rmtree(OUT, ignore_errors=True)  # every run starts clean
    OUT.mkdir(parents=True)
    database = OUT / "database.db"
    extract_and_match(database)
    model_dir = solve_poses(database, OUT / "sparse")
    export_dataset(model_dir, OUT / "dataset")
    export_cameras(OUT / "dataset")
    print(f"Done, dataset ready in {OUT / 'dataset'}")


if __name__ == "__main__":
    main()
