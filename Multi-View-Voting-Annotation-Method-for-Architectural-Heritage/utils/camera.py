import numpy as np
import torch


class SimpleCamera:
    """
    Construct a camera from a cameras.json entry.

    Expected JSON fields:
        img_name, width, height, fx, fy, cx (optional), cy (optional),
        position[3] (world-space camera position),
        rotation[3x3] (camera-to-world rotation matrix = R_w2c^T).

    View matrix:  R_w2c = rotation.T, t = -R_w2c @ pos
    """
    def __init__(self, d: dict):
        self.image_width  = d["width"]
        self.image_height = d["height"]
        self.name         = d["img_name"]
        W, H = self.image_width, self.image_height
        pos    = np.array(d["position"], dtype=np.float64)
        R_c2w  = np.array(d["rotation"], dtype=np.float64)
        R_w2c  = R_c2w.T
        fx, fy = float(d["fx"]), float(d["fy"])
        cx = float(d.get("cx", W / 2.0))
        cy = float(d.get("cy", H / 2.0))
        t  = -R_w2c @ pos
        vm = np.eye(4, dtype=np.float64)
        vm[:3, :3] = R_w2c; vm[:3, 3] = t
        self.viewmat = torch.tensor(vm, dtype=torch.float32)
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        self.K = torch.tensor(K, dtype=torch.float32)
