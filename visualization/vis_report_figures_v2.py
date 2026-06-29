"""
vis_report_figures_v2.py — Generate paper Figures 1/2/3

Figure 1: Annotation vs dense labels (8 views x 2-col, th=0.05)
Figure 2: Multi-threshold dense rendering (1 view x 2x3 grid)
Figure 3: Component-only rendering (8 views x 4-col)

Usage:
  Update path constants below, then: python vis_report_figures_v2.py
"""
import json, struct, os, shutil
import numpy as np
import torch
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt
from gsplat import rasterization

from utils.ply_io import load_gsplat_ply
from utils.camera import SimpleCamera
from utils.annotation import labelme_to_masks, erode_mask_dt
from utils.rendering import render_label_map, build_label_gpu

PLY_PATH     = "path/to/your_scene.ply"
CAMERAS_PATH = "path/to/cameras.json"
ANNOT_DIR    = "path/to/annotation_jsons"
LABEL_BASE   = "path/to/labels_th"
OUT_DIR      = "path/to/output_figures"
DEVICE       = "cuda"

THRESHOLDS = [0.01, 0.03, 0.05, 0.10, 0.20, 0.50]
LABEL_ALPHA = 0.55
EROSION = 8
CLASS_COLORS = {0: (255, 140, 60), 1: (60, 200, 230)}
LABEL_VALUE = {-1: 0.0, 0: 0.5, 1: 1.0}

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(f"{OUT_DIR}/ply", exist_ok=True)


def _font(s=14):
    try: return ImageFont.truetype("arial.ttf", s)
    except: return ImageFont.load_default()


# ═══════════════════════════════════════════════════════════════════════════
# Render helpers
# ═══════════════════════════════════════════════════════════════════════════

def render_rgb(gs, cam):
    with torch.no_grad():
        r, _, _ = rasterization(
            means=gs["means"], quats=gs["quats"], scales=gs["scales"],
            opacities=gs["opacities"], colors=gs["sh_coeffs"],
            viewmats=cam.viewmat.unsqueeze(0).to(DEVICE),
            Ks=cam.K.unsqueeze(0).to(DEVICE),
            width=cam.image_width, height=cam.image_height,
            sh_degree=gs["sh_degree"], render_mode="RGB", eps2d=0.1,
        )
    rgb = (r[0,:,:,:3].cpu().numpy().clip(0,1)*255).astype(np.uint8)
    pl, ph = np.percentile(rgb[rgb > 5], [2, 98])
    if ph > pl+10:
        rgb = np.clip((rgb.astype(np.float32)-pl)*255/(ph-pl), 0, 255).astype(np.uint8)
    return rgb


def render_rgb_masked(gs, cam, mask_keep):
    op_orig = gs["opacities"].clone()
    gs["opacities"] = op_orig * mask_keep.float()
    with torch.no_grad():
        r, _, _ = rasterization(
            means=gs["means"], quats=gs["quats"], scales=gs["scales"],
            opacities=gs["opacities"], colors=gs["sh_coeffs"],
            viewmats=cam.viewmat.unsqueeze(0).to(DEVICE),
            Ks=cam.K.unsqueeze(0).to(DEVICE),
            width=cam.image_width, height=cam.image_height,
            sh_degree=gs["sh_degree"], render_mode="RGB", eps2d=0.1,
        )
    rgb = (r[0,:,:,:3].cpu().numpy().clip(0,1)*255).astype(np.uint8)
    pl, ph = np.percentile(rgb[rgb > 5], [2, 98])
    if ph > pl+10:
        rgb = np.clip((rgb.astype(np.float32)-pl)*255/(ph-pl), 0, 255).astype(np.uint8)
    gs["opacities"] = op_orig
    return rgb


def annot_overlay(rgb, masks_e):
    out = rgb.copy().astype(np.float32)
    for cid, mask in enumerate(masks_e):
        if mask.sum() == 0: continue
        col = np.array(CLASS_COLORS[cid], dtype=np.float32)
        out[mask] = 0.45*out[mask] + 0.55*col
    out = out.clip(0, 255).astype(np.uint8)
    for cid, mask in enumerate(masks_e):
        if mask.sum() == 0: continue
        border = mask & ~(distance_transform_edt(mask) > 2)
        out[border] = CLASS_COLORS[cid]
    return out


def label_overlay(rgb, pixel_labels):
    out = rgb.copy().astype(np.float32)
    for cid, col in CLASS_COLORS.items():
        m = pixel_labels == cid
        if m.sum(): out[m] = 0.45*out[m] + 0.55*np.array(col, dtype=np.float32)
    return out.clip(0, 255).astype(np.uint8)


# ═══════════════════════════════════════════════════════════════════════════
# Composite
# ═══════════════════════════════════════════════════════════════════════════

def make_hstack(panels, titles=None, bar_h=28):
    n = len(panels); H, W = panels[0].shape[:2]; gap = 4
    canvas = np.full((H+bar_h, W*n+gap*(n-1), 3), 18, dtype=np.uint8)
    for i, p in enumerate(panels): canvas[:H, i*(W+gap):i*(W+gap)+W] = p
    if titles:
        pil = Image.fromarray(canvas); draw = ImageDraw.Draw(pil)
        f = _font(max(11, bar_h-8))
        for i, t in enumerate(titles):
            draw.text((i*(W+gap)+W//2, H+4), t, fill=(200,200,200), font=f, anchor="mt")
        canvas = np.array(pil)
    return canvas


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

print("Loading...")
gs = load_gsplat_ply(PLY_PATH, DEVICE); N = gs["N"]

with open(CAMERAS_PATH) as f: cams_json = json.load(f)
cam_map = {c["img_name"]: SimpleCamera(c) for c in cams_json}

annot_dir = Path(ANNOT_DIR)
valid_stems = sorted([j.stem for j in annot_dir.glob("*.json") if j.stem in cam_map])

HAND_PICKED = [
    "DJI_20251026152624_1951_V",
    "DJI_20251026150739_0013_V",
    "DJI_20251026150904_0157_V",
    "DJI_20251026151113_0379_V",
]
np.random.seed(42)
remaining = [s for s in valid_stems if s not in set(HAND_PICKED)]
step = max(1, len(remaining) // 4)
sampled = [remaining[i] for i in range(0, len(remaining), step)[:4]]
while len(sampled) < 4: sampled.append(remaining[len(sampled)])
VIEW_NAMES = HAND_PICKED + sampled
print(f"Views: V1-V4 hand-picked, V5-V8 sampled={sampled}")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 1
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== Figure 1: Dense labels vs Annotation ===")
labels_005 = np.load(f"{LABEL_BASE}0.05.npy")
lv_gpu_005 = build_label_gpu(labels_005, LABEL_VALUE)
lv_gpu_005 = lv_gpu_005.to(DEVICE)

for vi, stem in enumerate(VIEW_NAMES):
    cam = cam_map[stem]; W, H = cam.image_width, cam.image_height
    print(f"  [{vi+1}/{len(VIEW_NAMES)}] {stem}", end=" ", flush=True)
    masks = labelme_to_masks(f"{ANNOT_DIR}/{stem}.json", W, H)
    masks_e = [erode_mask_dt(m, EROSION) for m in masks]
    rgb = render_rgb(gs, cam)
    pixel_labels = render_label_map(gs, lv_gpu_005, cam)
    c1 = annot_overlay(rgb, masks_e)
    c2 = label_overlay(rgb, pixel_labels)
    img = make_hstack([c1, c2], ["Render+Annot", "Render+Dense Labels (th=0.05)"])
    Image.fromarray(img).save(f"{OUT_DIR}/fig1_V{vi+1}.jpg", quality=93)
    print("saved")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 2
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== Figure 2: Dense labels across thresholds ===")
stem_v1 = VIEW_NAMES[0]
cam_v1 = cam_map[stem_v1]; W, H = cam_v1.image_width, cam_v1.image_height
rgb_v1 = render_rgb(gs, cam_v1)

cell_W, cell_H = W//3, H//2
thumb = np.array(Image.fromarray(rgb_v1).resize((cell_W, cell_H), Image.LANCZOS))
label_h = 100; gap = 12; ncol, nrow = 3, 2
grid = np.full((nrow*(cell_H+label_h+gap)+gap, ncol*(cell_W+gap)+gap, 3), 18, dtype=np.uint8)

for ti, th in enumerate(THRESHOLDS):
    ri, ci = ti // ncol, ti % ncol
    labels_th = np.load(f"{LABEL_BASE}{th:.2f}.npy")
    lv_gpu_th = build_label_gpu(labels_th, LABEL_VALUE)
    lv_gpu_th = lv_gpu_th.to(DEVICE)
    pixel_labels = render_label_map(gs, lv_gpu_th, cam_v1)

    cell = thumb.copy().astype(np.float32)
    pl_small = np.array(Image.fromarray((pixel_labels.astype(np.int32)+1).astype(np.uint8)*100)
                        .resize((cell_W, cell_H), Image.NEAREST))
    pl_small = (pl_small // 100) - 1
    cell = cell.astype(np.float32)
    for cid, col in CLASS_COLORS.items():
        m = pl_small == cid
        if m.sum(): cell[m] = 0.55*cell[m] + 0.45*np.array(col, dtype=np.float32)
    cell = cell.clip(0, 255).astype(np.uint8)

    x0 = ci*(cell_W+gap)+gap; y0 = ri*(cell_H+label_h+gap)+gap
    grid[y0:y0+label_h, x0:x0+cell_W] = 240
    grid[y0+label_h:y0+label_h+cell_H, x0:x0+cell_W] = cell

    labels_abc = ['a','b','c','d','e','f']
    pil = Image.fromarray(grid); draw = ImageDraw.Draw(pil)
    f = _font(84)
    n_labeled = (labels_th>=0).sum()
    letter = labels_abc[ti]
    draw.text((x0+cell_W//2, y0+label_h//2), f"({letter}) th={th:.2f}, {n_labeled:,} pts",
              fill=(0,0,0), font=f, anchor="mm")
    grid = np.array(pil)
    print(f"  th={th:.2f} ({n_labeled:,} pts)")

Image.fromarray(grid).save(f"{OUT_DIR}/fig2_dense_sweep.jpg", quality=93)
print("  saved")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 3
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== Figure 3: Component-only rendering ===")
mask_relief = torch.from_numpy((labels_005 == 0).astype(np.float32)).to(DEVICE)
mask_sculpt = torch.from_numpy((labels_005 == 1).astype(np.float32)).to(DEVICE)

for vi, stem in enumerate(VIEW_NAMES):
    cam = cam_map[stem]; W, H = cam.image_width, cam.image_height
    print(f"  [{vi+1}/{len(VIEW_NAMES)}] {stem}", end=" ", flush=True)
    masks = labelme_to_masks(f"{ANNOT_DIR}/{stem}.json", W, H)
    masks_e = [erode_mask_dt(m, EROSION) for m in masks]
    rgb = render_rgb(gs, cam)
    relief_rgb = render_rgb_masked(gs, cam, mask_relief)
    sculpt_rgb = render_rgb_masked(gs, cam, mask_sculpt)
    c4 = annot_overlay(rgb, masks_e)
    img = make_hstack([rgb, relief_rgb, sculpt_rgb, c4],
                      ["Full Render", "Relief only", "Sculpture only", "Annot Mask"])
    Image.fromarray(img).save(f"{OUT_DIR}/fig3_V{vi+1}.jpg", quality=93)
    print("saved")


# ── Copy PLY files ───────────────────────────────────────────────────────
print("\n=== Copy PLY ===")
# Note: PLY files at LABEL_BASE's corresponding ply/ directory
for th in [0.01, 0.05, 0.10, 0.50]:
    src = str(Path(LABEL_BASE).parent / f"ply/th{th:.2f}.ply")
    dst = f"{OUT_DIR}/ply/labeled_th{th:.2f}.ply"
    if os.path.exists(src):
        shutil.copy2(src, dst)
        size_mb = os.path.getsize(dst) / 1e6
        print(f"  labeled_th{th:.2f}.ply ({size_mb:.1f} MB)")

print(f"\nDone. {len(VIEW_NAMES)*2+1+len(VIEW_NAMES)} images in {OUT_DIR}/")
