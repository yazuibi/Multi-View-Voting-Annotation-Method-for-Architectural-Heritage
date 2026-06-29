import struct, logging
import numpy as np
import torch

log = logging.getLogger(__name__)


def load_gsplat_ply(ply_path: str, device: str) -> dict:
    """Load standard 3DGS .ply and return all tensors needed for rasterization."""
    log.info(f"Loading gaussians from {ply_path} ...")
    with open(ply_path, "rb") as f:
        props, N = [], 0
        while True:
            line = f.readline().decode("utf-8").strip()
            if line.startswith("element vertex"):
                N = int(line.split()[-1])
            elif line.startswith("property float"):
                props.append(line.split()[-1])
            elif line == "end_header":
                break
        bpp = 4 * len(props)
        raw = np.zeros((N, len(props)), dtype=np.float32)
        for i in range(N):
            raw[i] = struct.unpack(f"{len(props)}f", f.read(bpp))

    pm = {name: raw[:, i] for i, name in enumerate(props)}
    means = np.stack([pm["x"], pm["y"], pm["z"]], axis=1)

    sh_dc = np.stack([pm.get(f"f_dc_{i}", np.zeros(N)) for i in range(3)], axis=1)
    sh_rest_keys = sorted([k for k in pm if k.startswith("f_rest_")],
                          key=lambda s: int(s.split("_")[-1]))
    if sh_rest_keys:
        sh_rest = np.stack([pm[k] for k in sh_rest_keys], axis=1)
        n_rest_per_ch = sh_rest.shape[1] // 3
        sh_r = sh_rest[:, 0 * n_rest_per_ch:1 * n_rest_per_ch]
        sh_g = sh_rest[:, 1 * n_rest_per_ch:2 * n_rest_per_ch]
        sh_b = sh_rest[:, 2 * n_rest_per_ch:3 * n_rest_per_ch]
        sh_coeffs = np.concatenate([
            sh_dc,
            np.stack([sh_r, sh_g, sh_b], axis=2).reshape(N, -1)
        ], axis=1).reshape(N, 1 + n_rest_per_ch, 3)
        total_k = 1 + n_rest_per_ch
    else:
        sh_coeffs = sh_dc.reshape(N, 1, 3)
        total_k = 1

    sh_degree = {1: 0, 4: 1, 9: 2, 16: 3}.get(total_k, 0)

    scale_keys = sorted([k for k in pm if k.startswith("scale_")])
    scales = np.exp(np.stack([pm[k] for k in scale_keys], axis=1))

    rot_keys = sorted([k for k in pm if k.startswith("rot_")])
    quats = np.stack([pm[k] for k in rot_keys], axis=1)
    quats /= (np.linalg.norm(quats, axis=1, keepdims=True) + 1e-9)

    opacities = 1.0 / (1.0 + np.exp(-pm["opacity"]))

    gs = {
        "means":     torch.from_numpy(means).float().to(device),
        "quats":     torch.from_numpy(quats).float().to(device),
        "scales":    torch.from_numpy(scales).float().to(device),
        "opacities": torch.from_numpy(opacities).float().to(device),
        "sh_coeffs": torch.from_numpy(sh_coeffs).float().to(device),
        "sh_degree": sh_degree,
        "N":         N,
    }
    log.info(f"  Loaded {N:,} gaussians  sh_degree={sh_degree}")
    return gs


def load_xyz_only(ply_path: str) -> np.ndarray:
    """Read only xyz from a 3DGS .ply (fast, no tensor conversion)."""
    with open(ply_path, "rb") as f:
        props, N = [], 0
        while True:
            line = f.readline().decode("utf-8").strip()
            if line.startswith("element vertex"):
                N = int(line.split()[-1])
            elif line.startswith("property float"):
                props.append(line.split()[-1])
            elif line == "end_header":
                break
        bpp = 4 * len(props)
        xyz = np.zeros((N, 3), dtype=np.float32)
        for i in range(N):
            vals = struct.unpack(f"{len(props)}f", f.read(bpp))
            pm = dict(zip(props, vals))
            xyz[i] = [pm.get("x", 0), pm.get("y", 0), pm.get("z", 0)]
    return xyz
