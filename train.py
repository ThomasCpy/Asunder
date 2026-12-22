import random
import sys
from pathlib import Path

import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from gsplat import DefaultStrategy, export_splats, rasterization
from PIL import Image

DATASET = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("output/photos/dataset")
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 30_000
DOWNSCALE = 2  # halves the 3000 px photos so training fits in the 3060 Ti's 8 GB
SH_DEGREE = 3
LRS = {"means": 1.6e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
DEVICE = "cuda"


# reads the photos, intrinsics, poses and sparse points written by poses.py
def load_dataset(folder):
    rec = pycolmap.Reconstruction(folder / "sparse" / "0")
    views = []
    for image in rec.images.values():
        photo = Image.open(folder / "images" / image.name).convert("RGB")
        small = photo.reduce(DOWNSCALE)
        K = rec.cameras[image.camera_id].calibration_matrix()
        K[0] *= small.width / photo.width
        K[1] *= small.height / photo.height
        viewmat = np.eye(4)
        viewmat[:3] = image.cam_from_world().matrix()
        views.append((torch.from_numpy(np.array(small)), torch.tensor(K).float(), torch.tensor(viewmat).float()))
    points = torch.tensor(np.array([p.xyz for p in rec.points3D.values()])).float()
    colors = torch.tensor(np.array([p.color for p in rec.points3D.values()]) / 255).float()
    return views, points, colors


# measures the size of the scene, which scales the learning rate of the positions and the densification
def scene_scale(views, points):
    centers = torch.stack([torch.linalg.inv(viewmat)[:3, 3] for _, _, viewmat in views])
    orbit = (centers - centers.mean(0)).norm(dim=1).max().item() * 1.1
    return max(orbit, (points - centers.mean(0)).norm(dim=1).median().item())


# starts one Gaussian per sparse point, sized by the distance to its 3 nearest neighbours
def init_splats(points, colors, scale):
    points, colors = points.to(DEVICE), colors.to(DEVICE)
    knn = torch.cat([torch.cdist(chunk, points).topk(4, largest=False).values[:, 1:] for chunk in points.split(1024)])
    n = len(points)
    sh = torch.zeros(n, (SH_DEGREE + 1) ** 2, 3, device=DEVICE)
    sh[:, 0] = (colors - 0.5) / 0.28209479177387814
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(points),
        "scales": torch.nn.Parameter(knn.pow(2).mean(1).sqrt().log().unsqueeze(1).repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.rand(n, 4, device=DEVICE)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((n,), 0.1, device=DEVICE))),
        "sh0": torch.nn.Parameter(sh[:, :1].clone()),
        "shN": torch.nn.Parameter(sh[:, 1:].clone()),
    })
    optimizers = {
        name: torch.optim.Adam([{"params": p, "lr": LRS[name] * (scale if name == "means" else 1), "name": name}], eps=1e-15)
        for name, p in params.items()
    }
    return params, optimizers


# structural similarity between two images on an 11 px Gaussian window
def ssim(a, b):
    g = torch.exp(-((torch.arange(11, device=a.device) - 5) ** 2) / 4.5)
    w = (g[:, None] * g[None] / g.sum() ** 2)[None, None].repeat(3, 1, 1, 1)
    mu_a, mu_b = F.conv2d(a, w, groups=3), F.conv2d(b, w, groups=3)
    var_a = F.conv2d(a * a, w, groups=3) - mu_a**2
    var_b = F.conv2d(b * b, w, groups=3) - mu_b**2
    cov = F.conv2d(a * b, w, groups=3) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))).mean()


# renders the splats from one camera
def render(params, K, viewmat, width, height, sh_degree):
    return rasterization(
        means=params["means"],
        quats=params["quats"],
        scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]),
        colors=torch.cat([params["sh0"], params["shN"]], 1),
        viewmats=viewmat[None],
        Ks=K[None],
        width=width,
        height=height,
        sh_degree=sh_degree,
        packed=False,
    )


def main():
    views, points, colors = load_dataset(DATASET)
    scale = scene_scale(views, points)
    params, optimizers = init_splats(points, colors, scale)
    strategy = DefaultStrategy()  # splits, clones and prunes Gaussians as training goes
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scale)
    means_decay = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1 / STEPS))
    print(f"{len(views)} photos, {len(points)} starting points, {STEPS} steps")

    for step in range(STEPS):
        pixels, K, viewmat = random.choice(views)
        pixels = pixels.to(DEVICE)[None].float() / 255
        image, _, info = render(params, K.to(DEVICE), viewmat.to(DEVICE), pixels.shape[2], pixels.shape[1], min(step // 1000, SH_DEGREE))
        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss = 0.8 * F.l1_loss(image, pixels) + 0.2 * (1 - ssim(image.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2)))
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        means_decay.step()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        if step % 1000 == 0:
            print(f"step {step}  loss {loss.item():.4f}  splats {len(params['means'])}")

    out = DATASET.parent / "splat.ply"
    export_splats(params["means"], params["scales"], params["quats"], params["opacities"], params["sh0"], params["shN"], save_to=str(out))
    print(f"Done, {len(params['means'])} splats saved to {out}")


if __name__ == "__main__":
    main()
