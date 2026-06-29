"""Render labeled gaussians back to 2D for comparison with original photos."""
import json, os, argparse
import numpy as np
from pathlib import Path
from PIL import Image as PILImage, ImageDraw, ImageFont

LABEL_COLORS_RGB = {0: (230, 100, 60), 1: (60, 180, 220)}
LABEL_NAMES = {0: "relief", 1: "sculpture"}


def build_viewmat_from_cam(cam_dict):
    pos = np.array(cam_dict["position"], dtype=np.float64)
    R = np.array(cam_dict["rotation"], dtype=np.float64)
    K = np.array([[cam_dict["fx"], 0, cam_dict["width"]/2],
                   [0, cam_dict["fy"], cam_dict["height"]/2],
                   [0, 0, 1]], dtype=np.float64)
    t = -R @ pos
    return K, R, t


def render_semantic(xyz_v, labels_v, K, R, t, W, H):
    pts_cam = (R @ xyz_v.T).T + t
    valid = pts_cam[:, 2] > 0
    pts_cam = pts_cam[valid]
    lbl_v = labels_v[valid]
    u = (K[0,0] * pts_cam[:,0] / pts_cam[:,2] + K[0,2]).astype(np.int32)
    v = (K[1,1] * pts_cam[:,1] / pts_cam[:,2] + K[1,2]).astype(np.int32)
    z = pts_cam[:, 2]
    in_frame = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z, lbl_v = u[in_frame], v[in_frame], z[in_frame], lbl_v[in_frame]
    order = np.argsort(-z)
    u, v, lbl_v = u[order], v[order], lbl_v[order]
    sem = np.zeros((H, W, 3), dtype=np.uint8)
    for lbl, color in LABEL_COLORS_RGB.items():
        m = lbl_v == lbl
        if m.sum():
            sem[v[m], u[m]] = color
    return sem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ply", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--cameras", required=True)
    parser.add_argument("--output", default="vis_compare")
    parser.add_argument("--views", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.5)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    from plyfile import PlyData
    ply = PlyData.read(args.ply)
    v = ply["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    labels = np.load(args.labels)
    valid = labels >= 0
    xyz_v, labels_v = xyz[valid], labels[valid]
    print(f"Gaussians: {valid.sum():,} labeled / {len(labels):,} total")

    with open(args.cameras) as f:
        cams = json.load(f)
    print(f"Cameras: {len(cams)}")

    img_dir = Path(args.images)
    img_map = {}
    for cam in cams:
        name = cam["img_name"]
        for ext in [".JPG", ".jpg", ".jpeg", ".png"]:
            p = img_dir / (name + ext)
            if p.exists():
                img_map[name] = (cam, str(p))
                break

    print(f"Matched images: {len(img_map)}")

    names = sorted(img_map.keys())
    step = max(1, len(names) // args.views)
    sel = names[::step][:args.views]

    for i, name in enumerate(sel):
        cam, img_path = img_map[name]
        K, R, t = build_viewmat_from_cam(cam)
        orig = np.array(PILImage.open(img_path).convert("RGB"))
        H, W = orig.shape[:2]
        sem = render_semantic(xyz_v, labels_v, K, R, t, W, H)

        sem_mask = sem.sum(axis=2) > 0
        overlay = orig.copy().astype(np.float32)
        overlay[sem_mask] = (1 - args.alpha) * orig[sem_mask].astype(np.float32) + args.alpha * sem[sem_mask].astype(np.float32)
        overlay = overlay.clip(0, 255).astype(np.uint8)

        gap = 4
        comp = np.full((H, W*3 + gap*2, 3), 40, dtype=np.uint8)
        comp[:, :W] = orig
        comp[:, W+gap:2*W+gap] = overlay
        comp[:, 2*W+gap*2:3*W+gap*2] = sem

        pil = PILImage.fromarray(comp)
        draw = ImageDraw.Draw(pil)
        try:
            font = ImageFont.truetype("arial.ttf", max(12, H//40))
        except:
            font = ImageFont.load_default()
        titles = ["Original", "Overlay", "Semantic"]
        for ti, title in enumerate(titles):
            x = ti * (W + gap) + W//2
            draw.text((x, 4), title, fill=(255, 255, 255), font=font, anchor="mt")

        ly = H - 10
        for lbl, cname in LABEL_NAMES.items():
            c = LABEL_COLORS_RGB[lbl]
            draw.rectangle([8, ly-14, 22, ly], fill=c)
            draw.text((26, ly-14), cname, fill=(255, 255, 255), font=font)
            ly -= 22

        out = os.path.join(args.output, f"{i+1:04d}_{name}.jpg")
        pil.save(out, quality=92)
        pct = 100 * (sem_mask.sum() / (H*W))
        print(f"  [{i+1:3d}/{len(sel)}] {name} coverage={pct:.1f}%")

    print(f"\nDone! {len(sel)} comparison images in {args.output}/")


if __name__ == "__main__":
    main()
