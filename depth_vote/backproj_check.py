"""
backproj_check.py — Back-projection consistency check

For each labeled gaussian, project its 3D center back into every voting camera
and verify that it falls inside the annotation polygon.
"""
import json, struct
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw

from utils.camera import SimpleCamera
from utils.annotation import labelme_to_masks

PLY_PATH     = "path/to/your_scene.ply"
CAMERAS_PATH = "path/to/cameras.json"
ANNOT_DIR    = "path/to/annotation_jsons"
LABELS_PATH  = "path/to/labels.npy"
CLASS_NAMES  = ["relief", "sculpture"]
SAMPLE       = 500

print("Loading data ...")
labels = np.load(LABELS_PATH)

with open(PLY_PATH, "rb") as f:
    props = []
    while True:
        line = f.readline().decode().strip()
        if line.startswith("element vertex"): N = int(line.split()[-1])
        elif line.startswith("property float"): props.append(line.split()[-1])
        elif line == "end_header": break
    bpp = 4 * len(props)
    fi = {p: i for i, p in enumerate(props)}
    xyz = np.zeros((N, 3), dtype=np.float32)
    for i in range(N):
        vals = struct.unpack(f"{len(props)}f", f.read(bpp))
        xyz[i] = [vals[fi["x"]], vals[fi["y"]], vals[fi["z"]]]

with open(CAMERAS_PATH) as f:
    cams_json = json.load(f)
cameras = [SimpleCamera(d) for d in cams_json]
cam_map = {c.name: c for c in cameras}

annot_dir = Path(ANNOT_DIR)
annot_map = {}
for jp in annot_dir.glob("*.json"):
    if jp.stem in cam_map:
        annot_map[jp.stem] = jp


def project_to_camera(pt3d, cam):
    R = cam.viewmat[:3, :3].numpy()
    t = cam.viewmat[:3, 3].numpy()
    K = cam.K.numpy()
    cam_xyz = R @ pt3d + t
    z = cam_xyz[2]
    if z <= 0:
        return None
    u = (cam_xyz[0] / z) * K[0, 0] + K[0, 2]
    v = (cam_xyz[1] / z) * K[1, 1] + K[1, 2]
    return int(round(u)), int(round(v))


def is_inside_polygon(u, v, mask):
    if u < 0 or v < 0 or u >= mask.shape[1] or v >= mask.shape[0]:
        return False
    return mask[v, u]


for cid, cname in enumerate(CLASS_NAMES):
    labeled_idx = np.where(labels == cid)[0]
    if len(labeled_idx) == 0:
        print(f"\n{cname}: no labeled gaussians")
        continue

    well_voted = labeled_idx
    sample_idx = np.random.choice(well_voted, min(SAMPLE, len(well_voted)), replace=False)

    inside_total = 0
    outside_total = 0
    out_of_view = 0

    print(f"\n=== {cname}: {len(labeled_idx):,} labeled, sampling {len(sample_idx)} ===")

    for gi, gid in enumerate(sample_idx):
        pt = xyz[gid]
        for stem, jpath in annot_map.items():
            cam = cam_map[stem]
            uv = project_to_camera(pt, cam)
            if uv is None:
                out_of_view += 1
                continue
            masks = labelme_to_masks(str(jpath), cam.image_width, cam.image_height, CLASS_NAMES)
            any_inside = any(is_inside_polygon(uv[0], uv[1], m) for m in masks if m.sum() > 0)
            if any_inside:
                inside_total += 1
            else:
                outside_total += 1

        if (gi + 1) % 50 == 0:
            tot = inside_total + outside_total
            rate = inside_total / max(tot, 1) * 100
            print(f"  [{gi+1:>4d}/{len(sample_idx)}] inside={inside_total}/{tot} ({rate:.1f}%)  outside={outside_total}  oov={out_of_view}")

    tot = inside_total + outside_total
    rate = inside_total / max(tot, 1) * 100
    print(f"  FINAL: inside={inside_total}/{tot} ({rate:.1f}%)  outside={outside_total}  oov={out_of_view}")

print("\nDone.")
