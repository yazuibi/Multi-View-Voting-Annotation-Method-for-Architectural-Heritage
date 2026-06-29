"""
depth_vote.py — GPU-accelerated multi-view depth-projection voting

Optimizations:
  (1) Batch projection: stack C cameras, one matmul per batch
  (2) Depth comparison on GPU: rel_diff with torch, no CPU round-trip
  (3) GPU voting: vote_matrix on GPU, torch.scatter_add_ accumulation

Usage:
  Update the path constants below (PLY_PATH, CAMERAS_PATH, ANNOT_DIR, etc.)
  then run: python depth_vote.py
"""
import json, time, logging
import numpy as np
import torch
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt
from gsplat import rasterization

from utils.ply_io import load_gsplat_ply, load_xyz_only
from utils.camera import SimpleCamera
from utils.annotation import labelme_to_masks, erode_mask_dt

# ── config (edit these for your data) ────────────────────────────────────
PLY_PATH     = "path/to/your_scene.ply"
CAMERAS_PATH = "path/to/cameras.json"
ANNOT_DIR    = "path/to/annotation_jsons"
IMAGE_DIR    = "path/to/input_images"
OUTPUT_PATH  = "path/to/output_labels.npy"
VIS_DIR      = "path/to/visualization_output"
DEVICE       = "cuda"

CLASS_LABELS   = ["relief", "sculpture"]
CLASS_COLORS   = {0: (255, 140, 60), 1: (60, 200, 230)}
DEPTH_THRESH   = 0.10
CONF_THRESH    = 0.35
EROSION_RADIUS = 8
BATCH_CAMERAS  = 8
VIS_MAX        = 30
VIS_ALPHA      = 0.55

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(str(Path(OUTPUT_PATH).parent / "depth_vote.log"), encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Camera bundle (batch wrapper)
# ═══════════════════════════════════════════════════════════════════════════

class CameraBundle:
    """Stack B cameras: viewmats [B,4,4], Ks [B,3,3], widths/heights [B]"""
    def __init__(self, cam_list):
        self.B = len(cam_list)
        self.names   = [c.name for c in cam_list]
        self.widths  = [c.image_width for c in cam_list]
        self.heights = [c.image_height for c in cam_list]
        self.viewmats = torch.stack([c.viewmat for c in cam_list], dim=0).to(DEVICE)
        self.Ks       = torch.stack([c.K for c in cam_list], dim=0).to(DEVICE)


# ═══════════════════════════════════════════════════════════════════════════
# ★ GPU: batch projection [B,N,3] → (u,v,depth_z,valid) all on GPU
# ═══════════════════════════════════════════════════════════════════════════

def project_batch(xyz, bundle):
    """
    xyz: [N,3] on GPU
    bundle: CameraBundle
    Returns: u [B,N] int64, v [B,N] int64, depth_z [B,N], valid [B,N] bool — all on GPU
    """
    N = xyz.shape[0]; B = bundle.B
    R3 = bundle.viewmats[:, :3, :3]
    t3 = bundle.viewmats[:, :3, 3]
    K  = bundle.Ks

    cam_xyz = xyz.unsqueeze(0) @ R3.transpose(1, 2) + t3.unsqueeze(1)
    depth_z = cam_xyz[:, :, 2]
    eps = 1e-6; Z = depth_z.clamp(min=eps)
    u_f = (cam_xyz[:, :, 0] / Z) * K[:, 0, 0].unsqueeze(1) + K[:, 0, 2].unsqueeze(1)
    v_f = (cam_xyz[:, :, 1] / Z) * K[:, 1, 1].unsqueeze(1) + K[:, 1, 2].unsqueeze(1)
    u, v = u_f.long(), v_f.long()

    valid = torch.ones(B, N, dtype=torch.bool, device=DEVICE)
    for bi, (W, H) in enumerate(zip(bundle.widths, bundle.heights)):
        valid[bi] &= (u[bi] >= 0) & (u[bi] < W) & (v[bi] >= 0) & (v[bi] < H)
    valid &= depth_z > 0
    return u, v, depth_z, valid


# ═══════════════════════════════════════════════════════════════════════════
# ★ GPU: batch render depth maps
# ═══════════════════════════════════════════════════════════════════════════

def render_depth_batch(gs, bundle):
    """Render ED (expected depth) for each camera. Returns list of [H,W] GPU tensors."""
    depths = []
    for bi in range(bundle.B):
        with torch.no_grad():
            rend, _, _ = rasterization(
                means=gs["means"], quats=gs["quats"], scales=gs["scales"],
                opacities=gs["opacities"], colors=gs["sh_coeffs"],
                viewmats=bundle.viewmats[bi].unsqueeze(0),
                Ks=bundle.Ks[bi].unsqueeze(0),
                width=bundle.widths[bi], height=bundle.heights[bi],
                sh_degree=gs["sh_degree"], render_mode="RGB+ED", eps2d=0.1,
            )
        depths.append(rend[0, :, :, 3])
    return depths


# ═══════════════════════════════════════════════════════════════════════════
# ★ GPU: depth comparison + voting
# ═══════════════════════════════════════════════════════════════════════════

def vote_batch(u_list, v_list, depth_z_list, valid_list, depth_list,
               masks_eroded_list, vote_matrix_gpu, depth_thresh):
    """
    Per-camera: compare projected Z vs rendered depth on GPU,
    then scatter_add to vote matrix.
    """
    N, C = vote_matrix_gpu.shape
    for bi in range(len(u_list)):
        u_g = u_list[bi]; v_g = v_list[bi]; z_g = depth_z_list[bi]; ok = valid_list[bi]
        d_map = depth_list[bi]
        masks = masks_eroded_list[bi]

        for c, mask in enumerate(masks):
            if mask.sum() == 0:
                continue
            valid_idx = ok.nonzero(as_tuple=False).squeeze(1)
            if len(valid_idx) == 0:
                continue
            u_cpu = u_g[valid_idx].cpu().numpy()
            v_cpu = v_g[valid_idx].cpu().numpy()
            in_mask = mask[v_cpu, u_cpu]
            if in_mask.sum() == 0:
                continue

            gids_pass = valid_idx[torch.from_numpy(in_mask).to(DEVICE)]
            z_pass = z_g[gids_pass]
            d_pass = d_map[v_g[gids_pass], u_g[gids_pass]]

            d_safe = d_pass.clamp(min=1e-6)
            rel_diff = (z_pass - d_pass) / d_safe

            visible   = rel_diff.abs() <= depth_thresh
            uncertain = rel_diff < -depth_thresh
            w = torch.where(visible, torch.tensor(1.0, device=DEVICE),
                   torch.where(uncertain, torch.tensor(0.3, device=DEVICE),
                   torch.tensor(0.0, device=DEVICE)))

            final_mask = visible | uncertain
            if final_mask.sum() == 0:
                continue

            gids_final = gids_pass[final_mask]
            weights_f  = w[final_mask]
            vote_matrix_gpu[:, c].scatter_add_(0, gids_final, weights_f)


# ═══════════════════════════════════════════════════════════════════════════
# Visualization helpers
# ═══════════════════════════════════════════════════════════════════════════

def _try_font(size=20):
    for name in ["arial.ttf", "Arial.ttf"]:
        try: return ImageFont.truetype(name, size)
        except: pass
    return ImageFont.load_default()


def save_comparison(stem, rgb, masks, pts_dict, out_path, alpha=0.55):
    H, W = rgb.shape[:2]; gap = 6
    left = rgb.astype(np.float32)
    for cid, mask in enumerate(masks):
        if mask.sum()==0: continue
        c = np.array(CLASS_COLORS[cid], dtype=np.float32)
        left[mask] = (1-alpha)*left[mask] + alpha*c
    left = left.clip(0,255).astype(np.uint8)
    for cid, mask in enumerate(masks):
        if mask.sum()==0: continue
        left[mask & ~(distance_transform_edt(mask)>2)] = CLASS_COLORS[cid]
    mid = rgb.copy()
    for cid, (uu,vv) in pts_dict.items():
        mid[np.clip(vv,0,H-1), np.clip(uu,0,W-1)] = CLASS_COLORS[cid]
    right = np.zeros_like(rgb)
    for cid, (uu,vv) in pts_dict.items():
        right[np.clip(vv,0,H-1), np.clip(uu,0,W-1)] = CLASS_COLORS[cid]
    canvas = np.full((H, W*3+gap*2, 3), 30, dtype=np.uint8)
    canvas[:,:W]=left; canvas[:,W+gap:W*2+gap]=mid; canvas[:,W*2+gap*2:]=right
    pil = Image.fromarray(canvas); draw = ImageDraw.Draw(pil)
    ft = _try_font(max(14,H//55)); fl = _try_font(max(12,H//70))
    for i,t in enumerate(["Mask (eroded)", "Depth-filtered", "Filtered(black)"]):
        draw.text((i*(W+gap)+W//2,5), t, fill=(255,255,255), font=ft, anchor="mt")
    ly = H-8
    for cid, cn in enumerate(CLASS_LABELS):
        n=len(pts_dict.get(cid,([],[]))[0])
        draw.rectangle([8,ly-14,22,ly], fill=CLASS_COLORS[cid])
        draw.text((26,ly-14), f"{cn} {n:,}px", fill=(255,255,255), font=fl)
        ly-=20
    pil.save(out_path, quality=92)


def save_colored_ply(xyz_np, labels, out_path):
    mask = labels>=0; pts=xyz_np[mask]; lbl=labels[mask]
    colors=np.zeros((len(pts),3),dtype=np.uint8)
    for cid,rgb in CLASS_COLORS.items(): colors[lbl==cid]=rgb
    with open(out_path,"w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for i in range(len(pts)):
            f.write(f"{pts[i,0]:.6f} {pts[i,1]:.6f} {pts[i,2]:.6f} {colors[i,0]} {colors[i,1]} {colors[i,2]}\n")
    log.info(f"Colored PLY -> {out_path}  ({len(pts):,} labeled points)")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    log.info("=== Depth-Vote Pipeline (GPU-accelerated) ===")
    log.info(f"  BATCH={BATCH_CAMERAS}  DEPTH_THRESH={DEPTH_THRESH}  "
             f"CONF_THRESH={CONF_THRESH}  EROSION={EROSION_RADIUS}")
    vis_dir = Path(VIS_DIR); vis_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    gs = load_gsplat_ply(PLY_PATH, DEVICE)
    N = gs["N"]
    xyz = gs["means"]

    with open(CAMERAS_PATH) as f:
        cam_dicts = json.load(f)
    cameras = [SimpleCamera(d) for d in cam_dicts]
    cam_map = {c.name: c for c in cameras}

    annot_dir = Path(ANNOT_DIR)
    annot_map = {p.stem: p for p in sorted(annot_dir.glob("*.json"))}
    valid_views = [(stem, jpath) for stem, jpath in annot_map.items() if stem in cam_map]
    log.info(f"Loaded in {time.time()-t0:.0f}s  |  {len(valid_views)} views  |  {N:,} gaussians")

    C = len(CLASS_LABELS)
    vote_matrix_gpu = torch.zeros(N, C, dtype=torch.float32, device=DEVICE)

    log.info("Pre-computing masks...")
    all_masks = {}
    for stem, jpath in valid_views:
        cam = cam_map[stem]
        masks = labelme_to_masks(str(jpath), cam.image_width, cam.image_height, CLASS_LABELS)
        masks_e = [erode_mask_dt(m, EROSION_RADIUS) for m in masks]
        all_masks[stem] = masks_e

    vis_limit = len(valid_views) if VIS_MAX < 0 else VIS_MAX
    step = max(1, len(valid_views)//vis_limit) if vis_limit < len(valid_views) else 1
    vis_set = set(range(0, len(valid_views), step)[:vis_limit])

    t_loop = time.time()
    total_ok = 0

    for batch_start in range(0, len(valid_views), BATCH_CAMERAS):
        batch_end = min(batch_start + BATCH_CAMERAS, len(valid_views))
        batch_views = valid_views[batch_start:batch_end]
        bundle = CameraBundle([cam_map[stem] for stem, _ in batch_views])

        u, v, depth_z, valid = project_batch(xyz, bundle)
        depth_maps = render_depth_batch(gs, bundle)

        masks_for_batch = [all_masks[stem] for stem, _ in batch_views]
        u_list = [u[bi] for bi in range(bundle.B)]
        v_list = [v[bi] for bi in range(bundle.B)]
        z_list = [depth_z[bi] for bi in range(bundle.B)]
        ok_list = [valid[bi] for bi in range(bundle.B)]

        vote_batch(u_list, v_list, z_list, ok_list, depth_maps,
                   masks_for_batch, vote_matrix_gpu, DEPTH_THRESH)

        for bi in range(bundle.B):
            vi = batch_start + bi
            stem = batch_views[bi][0]
            n_ok = int(ok_list[bi].sum())
            total_ok += n_ok
            elapsed = time.time() - t_loop
            eta = (len(valid_views)-vi-1)/((vi+1)/elapsed) if elapsed>0 else 0
            log.info(f"  [{vi+1:3d}/{len(valid_views)}] {stem[:32]:32s}  "
                     f"visible={n_ok:>7d}  ETA={eta:.0f}s")

        for bi in range(bundle.B):
            vi = batch_start + bi
            if vi not in vis_set:
                continue
            stem = batch_views[bi][0]
            cam = cam_map[stem]; W=cam.image_width; H=cam.image_height

            with torch.no_grad():
                rend, _, _ = rasterization(
                    means=gs["means"], quats=gs["quats"], scales=gs["scales"],
                    opacities=gs["opacities"], colors=gs["sh_coeffs"],
                    viewmats=bundle.viewmats[bi].unsqueeze(0), Ks=bundle.Ks[bi].unsqueeze(0),
                    width=W, height=H, sh_degree=gs["sh_degree"],
                    render_mode="RGB", eps2d=0.1,
                )
            rgb = (rend[0,:,:,:3].cpu().numpy().clip(0,1)*255).astype(np.uint8)
            p_lo,p_hi=np.percentile(rgb[rgb>5],[2,98])
            if p_hi>p_lo+10:
                rgb=np.clip((rgb.astype(np.float32)-p_lo)*255/(p_hi-p_lo),0,255).astype(np.uint8)

            ok_g = ok_list[bi]
            u_g = u_list[bi]; v_g = v_list[bi]
            masks_e = masks_for_batch[bi]

            pts_dict = {}
            for c, mask in enumerate(masks_e):
                if mask.sum()==0: continue
                v_idx = ok_g.nonzero(as_tuple=False).squeeze(1)
                if len(v_idx)==0: continue
                uu = u_g[v_idx].cpu().numpy(); vv = v_g[v_idx].cpu().numpy()
                in_m = mask[vv, uu]
                if in_m.sum()==0: continue
                pts_dict[c] = (uu[in_m], vv[in_m])

            save_comparison(stem, rgb, masks_e, pts_dict,
                          str(vis_dir / f"{vi+1:04d}_{stem}.jpg"), VIS_ALPHA)

        del u, v, depth_z, valid, depth_maps, u_list, v_list, z_list, ok_list
        torch.cuda.empty_cache()

    log.info(f"Voting done in {time.time()-t_loop:.0f}s")

    log.info("Aggregating...")
    vote_cpu = vote_matrix_gpu.cpu().numpy()
    del vote_matrix_gpu

    N = vote_cpu.shape[0]
    labels = np.full(N, -1, dtype=np.int32)
    total  = vote_cpu.sum(axis=1)
    observed = total > 1e-6
    if observed.any():
        prob = np.zeros_like(vote_cpu)
        prob[observed] = vote_cpu[observed] / total[observed, None]
        best_cls  = prob.argmax(axis=1)
        best_prob = prob.max(axis=1)
        decisive  = observed & (best_prob >= CONF_THRESH)
        labels[decisive] = best_cls[decisive]

    n_obs = observed.sum()
    n_unlbl = (labels==-1).sum()
    log.info(f"  Observed       : {n_obs:,} / {N:,} ({100*n_obs/N:.1f}%)")
    log.info(f"  Unlabeled (-1) : {n_unlbl:,} / {N:,} ({100*n_unlbl/N:.1f}%)")
    for cid, cname in enumerate(CLASS_LABELS):
        log.info(f"  {cname:12s}: {int((labels==cid).sum()):,} ({100*(labels==cid).sum()/N:.1f}%)")

    np.save(OUTPUT_PATH, labels)
    np.save(OUTPUT_PATH.replace(".npy", "_votes.npy"), vote_cpu)

    xyz_np = load_xyz_only(PLY_PATH)
    save_colored_ply(xyz_np, labels, OUTPUT_PATH.replace(".npy", "_colored.ply"))
    log.info(f"Vis -> {VIS_DIR}/")
    log.info("=== Done ===")


if __name__ == "__main__":
    main()
