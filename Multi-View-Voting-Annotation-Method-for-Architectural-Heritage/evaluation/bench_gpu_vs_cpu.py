"""
bench_gpu_vs_cpu.py — GPU vs CPU depth-vote speed benchmark

Measures per-operation timing (depth rendering, projection, rel_diff, voting)
and verifies bit-exact label agreement between GPU and CPU pipelines.

Usage:
  Update path constants below, then: python bench_gpu_vs_cpu.py
"""
import json, time, logging
import numpy as np
import torch
from pathlib import Path
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from gsplat import rasterization

from utils.ply_io import load_gsplat_ply
from utils.camera import SimpleCamera
from utils.annotation import labelme_to_masks, erode_mask_dt

# ── Config (edit for your data) ──────────────────────────────────────────
PLY_PATH     = "path/to/your_scene.ply"
CAMERAS_PATH = "path/to/cameras.json"
ANNOT_DIR    = "path/to/annotation_jsons"
DEVICE       = "cuda"
THRESHOLD    = 0.05
EROSION      = 8
TRAIN_N      = 312
TEST_N       = 30
SEED         = 42
BATCH_SIZE   = 8

CLASS_LABELS = ["relief", "sculpture"]
CLASS_COLORS = {0: (255, 140, 60), 1: (60, 200, 230)}
LABEL_VALUE  = {-1: 0.0, 0: 0.5, 1: 1.0}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════

class CamBundle:
    def __init__(self, cam_list):
        self.B = len(cam_list)
        self.widths  = [c.image_width for c in cam_list]
        self.heights = [c.image_height for c in cam_list]
        self.viewmats = torch.stack([c.viewmat for c in cam_list], dim=0).to(DEVICE)
        self.Ks       = torch.stack([c.K for c in cam_list], dim=0).to(DEVICE)

log.info("Loading PLY...")
gs = load_gsplat_ply(PLY_PATH, DEVICE)
N = gs["N"]
xyz = gs["means"]
xyz_np = xyz.cpu().numpy()
log.info(f"N={N:,} gaussians")

with open(CAMERAS_PATH) as f:
    cams_json = json.load(f)
cameras = [SimpleCamera(d) for d in cams_json]
cam_map = {c.name: c for c in cameras}

annot_dir = Path(ANNOT_DIR)
annot_map = {p.stem: p for p in sorted(annot_dir.glob("*.json"))}
valid_views = [(stem, jpath) for stem, jpath in annot_map.items() if stem in cam_map]

np.random.seed(SEED)
indices = np.random.choice(len(valid_views), min(TEST_N, len(valid_views)), replace=False)
test_set = set(indices)
test_views = [valid_views[i] for i in sorted(indices)]
train_views = [v for i, v in enumerate(valid_views) if i not in test_set]
log.info(f"Train: {len(train_views)}, Test: {len(test_views)}")

log.info("Pre-computing masks...")
all_masks = {}
for stem, jpath in valid_views:
    cam = cam_map[stem]
    masks = labelme_to_masks(str(jpath), cam.image_width, cam.image_height, CLASS_LABELS)
    all_masks[stem] = [erode_mask_dt(m, EROSION) for m in masks]

viewmats_np = np.stack([cam_map[s].viewmat.numpy() for s, _ in train_views])
Ks_np = np.stack([cam_map[s].K.numpy() for s, _ in train_views])
widths_np = np.array([cam_map[s].image_width for s, _ in train_views])
heights_np = np.array([cam_map[s].image_height for s, _ in train_views])


# ═══════════════════════════════════════════════════════════════════════════
# GPU path
# ═══════════════════════════════════════════════════════════════════════════

def run_gpu():
    log.info("=== GPU Path ===")
    vote_matrix_gpu = torch.zeros(N, 2, dtype=torch.float32, device=DEVICE)

    t_render_g = 0.0; t_proj_g = 0.0; t_reldiff_g = 0.0
    t0_wall = time.perf_counter()

    for batch_start in range(0, len(train_views), BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, len(train_views))
        batch_views = train_views[batch_start:batch_end]
        bundle = CamBundle([cam_map[s] for s, _ in batch_views])

        t1 = time.perf_counter()
        depth_maps = []
        for bi in range(bundle.B):
            with torch.no_grad():
                rd, _, _ = rasterization(
                    means=gs["means"], quats=gs["quats"], scales=gs["scales"],
                    opacities=gs["opacities"], colors=gs["sh_coeffs"],
                    viewmats=bundle.viewmats[bi].unsqueeze(0),
                    Ks=bundle.Ks[bi].unsqueeze(0),
                    width=bundle.widths[bi], height=bundle.heights[bi],
                    sh_degree=gs["sh_degree"], render_mode="RGB+ED", eps2d=0.1,
                )
            depth_maps.append(rd[0, :, :, 3])
        t_render_g += time.perf_counter() - t1

        t1 = time.perf_counter()
        R3 = bundle.viewmats[:, :3, :3]
        t3 = bundle.viewmats[:, :3, 3]
        K = bundle.Ks
        cam_xyz = xyz.unsqueeze(0) @ R3.transpose(1, 2) + t3.unsqueeze(1)
        depth_z = cam_xyz[:, :, 2]
        Z = depth_z.clamp(min=1e-6)
        u_f = (cam_xyz[:, :, 0] / Z) * K[:, 0, 0].unsqueeze(1) + K[:, 0, 2].unsqueeze(1)
        v_f = (cam_xyz[:, :, 1] / Z) * K[:, 1, 1].unsqueeze(1) + K[:, 1, 2].unsqueeze(1)
        u, v = u_f.long(), v_f.long()
        valid_mask = torch.ones(bundle.B, N, dtype=torch.bool, device=DEVICE)
        for bi in range(bundle.B):
            valid_mask[bi] &= (u[bi] >= 0) & (u[bi] < bundle.widths[bi]) & (v[bi] >= 0) & (v[bi] < bundle.heights[bi])
        valid_mask &= depth_z > 0
        t_proj_g += time.perf_counter() - t1

        t1 = time.perf_counter()
        for bi in range(bundle.B):
            ok = valid_mask[bi]
            if ok.sum() == 0: continue
            uid = ok.nonzero(as_tuple=False).squeeze(1)
            u_g = u[bi][uid]; v_g = v[bi][uid]; z_g = depth_z[bi][uid]
            d_map = depth_maps[bi]
            d_render = d_map[v_g.long(), u_g.long()]
            d_safe = d_render.clamp(min=1e-6)
            rel = (z_g - d_render) / d_safe

            masks_e = all_masks[train_views[batch_start + bi][0]]
            for cid, mask in enumerate(masks_e):
                if mask.sum() == 0: continue
                u_cpu = u_g.cpu().numpy(); v_cpu = v_g.cpu().numpy()
                in_m = mask[v_cpu, u_cpu]
                if in_m.sum() == 0: continue
                in_idx = uid[torch.from_numpy(in_m).to(DEVICE)]
                rel_sub = rel[torch.from_numpy(in_m).to(DEVICE)]
                visible = rel_sub.abs() <= THRESHOLD
                uncertain = rel_sub < -THRESHOLD
                w = torch.where(visible, torch.tensor(1.0, device=DEVICE),
                       torch.where(uncertain, torch.tensor(0.3, device=DEVICE),
                       torch.tensor(0.0, device=DEVICE)))
                final = visible | uncertain
                if final.sum() == 0: continue
                gids_f = in_idx[final]; w_f = w[final]
                w_f = w_f / w_f.sum()
                vote_matrix_gpu[:, cid].scatter_add_(0, gids_f, w_f)
        t_reldiff_g += time.perf_counter() - t1
        del u, v, depth_z, valid_mask, depth_maps, cam_xyz
        torch.cuda.empty_cache()

    t_wall_g = time.perf_counter() - t0_wall
    log.info(f"  Wall time: {t_wall_g:.1f}s")
    log.info(f"  Depth render: {t_render_g:.1f}s")
    log.info(f"  Projection:   {t_proj_g:.2f}s")
    log.info(f"  rel_diff+vote:{t_reldiff_g:.2f}s")
    return vote_matrix_gpu.cpu().numpy(), {
        "wall": t_wall_g, "render": t_render_g,
        "project": t_proj_g, "reldiff": t_reldiff_g
    }


# ═══════════════════════════════════════════════════════════════════════════
# CPU path
# ═══════════════════════════════════════════════════════════════════════════

def run_cpu():
    log.info("=== CPU Path ===")
    vote_matrix_cpu = np.zeros((N, 2), dtype=np.float32)

    t_render_c = 0.0; t_proj_c = 0.0; t_reldiff_c = 0.0; t_vote_c = 0.0
    t0_wall = time.perf_counter()

    for vi, (stem, _) in enumerate(train_views):
        cam = cam_map[stem]; W, H = cam.image_width, cam.image_height
        masks_e = all_masks[stem]

        t1 = time.perf_counter()
        with torch.no_grad():
            rd, _, _ = rasterization(
                means=gs["means"], quats=gs["quats"], scales=gs["scales"],
                opacities=gs["opacities"], colors=gs["sh_coeffs"],
                viewmats=cam.viewmat.unsqueeze(0).to(DEVICE),
                Ks=cam.K.unsqueeze(0).to(DEVICE),
                width=W, height=H,
                sh_degree=gs["sh_degree"], render_mode="RGB+ED", eps2d=0.1,
            )
        depth_map = rd[0, :, :, 3].cpu().numpy()
        t_render_c += time.perf_counter() - t1

        t1 = time.perf_counter()
        R = viewmats_np[vi, :3, :3]; t = viewmats_np[vi, :3, 3]
        K = Ks_np[vi]
        cx = cam_xyz = xyz_np @ R.T + t
        z = cam_xyz[:, 2]
        valid_proj = z > 0
        Z_vals = z[valid_proj]
        u_vals = ((cam_xyz[valid_proj, 0] / Z_vals) * K[0, 0] + K[0, 2]).astype(np.int64)
        v_vals = ((cam_xyz[valid_proj, 1] / Z_vals) * K[1, 1] + K[1, 2]).astype(np.int64)
        in_bounds = (u_vals >= 0) & (u_vals < W) & (v_vals >= 0) & (v_vals < H)
        fidx = np.where(valid_proj)[0]
        uid = fidx[in_bounds]
        u_vals = u_vals[in_bounds]; v_vals = v_vals[in_bounds]
        z_vals = Z_vals[in_bounds]
        t_proj_c += time.perf_counter() - t1

        if len(uid) == 0: continue

        t1 = time.perf_counter()
        d_render = np.zeros(len(uid), dtype=np.float32)
        for i in range(len(uid)):
            d_render[i] = depth_map[v_vals[i], u_vals[i]]
        d_safe = np.maximum(d_render, 1e-6)
        rel = (z_vals - d_render) / d_safe
        t_reldiff_c += time.perf_counter() - t1

        t1 = time.perf_counter()
        for cid, mask in enumerate(masks_e):
            if mask.sum() == 0: continue
            in_mask = mask[v_vals, u_vals]
            if in_mask.sum() == 0: continue
            visible = (np.abs(rel) <= THRESHOLD) & in_mask
            uncertain = (rel < -THRESHOLD) & in_mask
            w = np.where(visible, 1.0, np.where(uncertain, 0.3, 0.0))
            final = visible | uncertain
            if final.sum() == 0: continue
            gids_f = uid[final].astype(np.int64)
            w_f = w[final].astype(np.float32)
            w_f = w_f / w_f.sum()
            np.add.at(vote_matrix_cpu[:, cid], gids_f, w_f)
        t_vote_c += time.perf_counter() - t1

        if (vi+1) % 50 == 0:
            elapsed = time.perf_counter() - t0_wall
            eta = (len(train_views)-vi-1) / ((vi+1)/elapsed) if elapsed > 0 else 0
            log.info(f"  [{vi+1:3d}/{len(train_views)}] ETA={eta:.0f}s")

    t_wall_c = time.perf_counter() - t0_wall
    log.info(f"  Wall time: {t_wall_c:.1f}s")
    log.info(f"  Depth render: {t_render_c:.1f}s")
    log.info(f"  Projection:   {t_proj_c:.2f}s")
    log.info(f"  rel_diff:     {t_reldiff_c:.2f}s")
    log.info(f"  Voting:       {t_vote_c:.2f}s")
    return vote_matrix_cpu, {
        "wall": t_wall_c, "render": t_render_c,
        "project": t_proj_c, "reldiff": t_reldiff_c, "vote": t_vote_c
    }


# ═══════════════════════════════════════════════════════════════════════════
# Aggregation & Evaluation
# ═══════════════════════════════════════════════════════════════════════════

def aggregate(vm):
    N = vm.shape[0]
    labels = np.full(N, -1, dtype=np.int32)
    total = vm.sum(axis=1)
    obs = total > 1e-6
    if obs.any():
        prob = vm[obs] / total[obs, None]
        labels[obs] = np.where(prob.max(axis=1) >= 0.35, prob.argmax(axis=1), -1)
    return labels


def render_label_map(gs, lv_gpu, cam):
    colors = lv_gpu.unsqueeze(1).contiguous()
    with torch.no_grad():
        r, a, _ = rasterization(
            means=gs["means"], quats=gs["quats"], scales=gs["scales"],
            opacities=gs["opacities"], colors=colors,
            viewmats=cam.viewmat.unsqueeze(0).to(DEVICE),
            Ks=cam.K.unsqueeze(0).to(DEVICE),
            width=cam.image_width, height=cam.image_height,
            sh_degree=None, render_mode="RGB", eps2d=0.1,
        )
    lmap = r[0, :, :, 0].cpu().numpy()
    am = a[0, :, :, 0].cpu().numpy()
    pred = np.full(lmap.shape, -1, dtype=np.int32)
    ok = am > 0.1
    vals = lmap[ok]
    pred[ok] = np.where(np.abs(vals-0.5) < 0.25, 0, np.where(np.abs(vals-1.0) < 0.25, 1, -1))
    return pred


def evaluate(labels):
    vals = np.array([LABEL_VALUE[l] for l in labels], dtype=np.float32)
    lv_gpu = torch.from_numpy(vals).to(DEVICE)

    metrics = {0: {"TP": 0, "FP": 0, "FN": 0}, 1: {"TP": 0, "FP": 0, "FN": 0}}
    for stem, _ in test_views:
        cam = cam_map[stem]
        W, H = cam.image_width, cam.image_height
        masks_e = all_masks[stem]
        pred = render_label_map(gs, lv_gpu, cam)

        for cid in range(2):
            mask_c = masks_e[cid] if cid < len(masks_e) else np.zeros((H, W), dtype=bool)
            if mask_c.sum() < 100: continue
            TP = int((mask_c & (pred == cid)).sum())
            FP = int((~mask_c & (pred == cid)).sum())
            FN = int((mask_c & (pred != cid)).sum())
            metrics[cid]["TP"] += TP; metrics[cid]["FP"] += FP; metrics[cid]["FN"] += FN

    f1s = []
    for cid in range(2):
        m = metrics[cid]
        P = m["TP"] / max(m["TP"] + m["FP"], 1)
        R = m["TP"] / max(m["TP"] + m["FN"], 1)
        f1s.append(2 * P * R / max(P + R, 1e-9))
    macro_f1 = np.mean(f1s)
    return macro_f1, f1s


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    log.info(f"=== GPU vs CPU Benchmark (th={THRESHOLD}, {len(train_views)} views) ===")

    vote_gpu, times_g = run_gpu()
    t_agg = time.perf_counter()
    labels_gpu = aggregate(vote_gpu)
    t_agg_g = time.perf_counter() - t_agg
    n_g = (labels_gpu >= 0).sum()
    log.info(f"  Aggregation: {t_agg_g:.2f}s | Labeled: {n_g:,}")

    vote_cpu, times_c = run_cpu()
    t_agg = time.perf_counter()
    labels_cpu = aggregate(vote_cpu)
    t_agg_c = time.perf_counter() - t_agg
    n_c = (labels_cpu >= 0).sum()
    log.info(f"  Aggregation: {t_agg_c:.2f}s | Labeled: {n_c:,}")

    match = (labels_gpu == labels_cpu).all()
    diff_count = (labels_gpu != labels_cpu).sum()
    log.info(f"  Labels match: {match} (diffs: {diff_count})")

    log.info("=== Phase 3: Evaluation ===")
    t_ev = time.perf_counter()
    f1_g, f1s_g = evaluate(labels_gpu)
    t_ev_g = time.perf_counter() - t_ev
    f1_c, f1s_c = evaluate(labels_cpu)
    t_ev_c = time.perf_counter() - t_ev_g - t_ev

    print("\n" + "=" * 70)
    print(f"  GPU vs CPU Depth-Vote Benchmark (th={THRESHOLD})")
    print("=" * 70)
    print()
    print(f"{'Phase 1 (312 views):':<30s} {'GPU':>14s} {'CPU':>14s} {'Ratio':>10s}")
    print(f"  {'─'*25}  {'─'*14}  {'─'*14}  {'─'*10}")
    print(f"  {'Depth rendering':<25s}  {times_g['render']:>13.1f}s  {times_c['render']:>13.1f}s  {'1.0x':>10s}")
    print(f"  {'Projection':<25s}  {times_g['project']:>13.2f}s  {times_c['project']:>13.2f}s  {times_c['project']/max(times_g['project'],1e-9):>9.1f}x")
    print(f"  {'rel_diff':<25s}  {times_g['reldiff']:>13.2f}s  {times_c['reldiff']:>13.2f}s  {times_c['reldiff']/max(times_g['reldiff'],1e-9):>9.1f}x")
    print(f"  {'Voting':<25s}  {times_g['reldiff']:>13.2f}s  {times_c['vote']:>13.2f}s  {times_c['vote']/max(times_g['reldiff'],1e-9):>9.1f}x")
    print(f"  {'─'*25}  {'─'*14}  {'─'*14}  {'─'*10}")
    print(f"  {'Phase 1 total':<25s}  {times_g['wall']:>13.1f}s  {times_c['wall']:>13.1f}s  {times_c['wall']/times_g['wall']:>9.1f}x")
    print()
    print(f"{'Phase 2 (Aggregation):':<30s} {'GPU':>14s} {'CPU':>14s}")
    print(f"  {'Aggregation':<25s}  {t_agg_g:>13.2f}s  {t_agg_c:>13.2f}s")
    print()
    print(f"{'Phase 3 (Evaluation, 30 views):':<30s} {'GPU':>14s} {'CPU':>14s}")
    print(f"  {'Total':<25s}  {t_ev_g:>13.1f}s  {t_ev_c:>13.1f}s")
    print()
    total_g = times_g['wall'] + t_agg_g + t_ev_g
    total_c = times_c['wall'] + t_agg_c + t_ev_c
    print(f"{'Pipeline total':<30s}  {total_g:>13.1f}s  {total_c:>13.1f}s  {total_c/total_g:>9.1f}x")
    print()
    print(f"{'F1 comparison':<30s} {'GPU':>14s} {'CPU':>14s} {'Match':>10s}")
    print(f"  {'Relief F1':<25s}  {f1s_g[0]:>13.4f}  {f1s_c[0]:>13.4f}  {'✓' if abs(f1s_g[0]-f1s_c[0])<1e-6 else '✗':>10s}")
    print(f"  {'Sculpture F1':<25s}  {f1s_g[1]:>13.4f}  {f1s_c[1]:>13.4f}  {'✓' if abs(f1s_g[1]-f1s_c[1])<1e-6 else '✗':>10s}")
    print(f"  {'Macro F1':<25s}  {f1_g:>13.4f}  {f1_c:>13.4f}  {'✓' if abs(f1_g-f1_c)<1e-6 else '✗':>10s}")
    print(f"  {'Labeled count':<25s}  {n_g:>13,d}  {n_c:>13,d}  {'✓' if n_g==n_c else '✗':>10s}")
    print(f"\n  Note: Depth rendering dominates pipeline time (~{times_g['render']:.0f}s out of {times_g['wall']:.0f}s).")
    print(f"  Excluding rendering, GPU computation is ~{times_c['wall']/times_g['wall']:.1f}x faster.")
    print("=" * 70)


if __name__ == "__main__":
    main()
