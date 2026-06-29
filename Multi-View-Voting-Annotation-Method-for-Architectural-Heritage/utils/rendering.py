import torch
import numpy as np
from gsplat import rasterization


def render_index_map(gs: dict, cam, device: str):
    """
    Render each gaussian's normalized index i/(N-1) as a post-activation color.
    sh_degree=None avoids gsplat's +0.5 SH bias.
    """
    N          = gs["N"]
    idx_norm   = torch.arange(N, dtype=torch.float32, device=device) / max(N - 1, 1)
    idx_colors = idx_norm.unsqueeze(1).contiguous()

    with torch.no_grad():
        renders, alphas, _ = rasterization(
            means=gs["means"], quats=gs["quats"], scales=gs["scales"],
            opacities=gs["opacities"], colors=idx_colors,
            viewmats=cam.viewmat.unsqueeze(0).to(device),
            Ks=cam.K.unsqueeze(0).to(device),
            width=cam.image_width, height=cam.image_height,
            sh_degree=None, render_mode="RGB", eps2d=0.1,
        )
    idx_map   = renders[0, :, :, 0].cpu().numpy()
    alpha_map = alphas[0, :, :, 0].cpu().numpy()
    return idx_map, alpha_map


def index_map_to_gauss_ids(idx_map: np.ndarray, N: int) -> np.ndarray:
    """Normalized index map -> gaussian IDs [H, W]."""
    return np.round(idx_map * (N - 1)).astype(np.int64)


def render_label_map(gs, lv_gpu, cam):
    """Render per-gaussian label values into a dense pixel label map."""
    colors = lv_gpu.unsqueeze(1).contiguous()
    with torch.no_grad():
        r, a, _ = rasterization(
            means=gs["means"], quats=gs["quats"], scales=gs["scales"],
            opacities=gs["opacities"], colors=colors,
            viewmats=cam.viewmat.unsqueeze(0),
            Ks=cam.K.unsqueeze(0),
            width=cam.image_width, height=cam.image_height,
            sh_degree=None, render_mode="RGB", eps2d=0.1,
        )
    lmap = r[0, :, :, 0].cpu().numpy()
    am = a[0, :, :, 0].cpu().numpy()
    pred = np.full(lmap.shape, -1, dtype=np.int32)
    ok = am > 0.1
    vals = lmap[ok]
    pred[ok] = np.where(np.abs(vals - 0.5) < 0.25, 0,
               np.where(np.abs(vals - 1.0) < 0.25, 1, -1))
    return pred


def build_label_gpu(labels, label_value=None):
    """Convert integer labels to GPU tensor for rendering."""
    if label_value is None:
        label_value = {-1: 0.0, 0: 0.5, 1: 1.0}
    vals = np.array([label_value[l] for l in labels], dtype=np.float32)
    return torch.from_numpy(vals)
