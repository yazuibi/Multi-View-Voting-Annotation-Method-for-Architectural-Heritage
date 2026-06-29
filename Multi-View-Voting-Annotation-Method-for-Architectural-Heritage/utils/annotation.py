import json
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt


def labelme_to_masks(json_path: str, W: int, H: int, class_labels=None):
    """
    Load LabelMe polygon JSON and return a list of binary masks,
    one per class in class_labels.
    """
    if class_labels is None:
        class_labels = ["relief", "sculpture"]
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    masks = []
    for cname in class_labels:
        img  = Image.new("L", (W, H), 0)
        draw = ImageDraw.Draw(img)
        for shape in data.get("shapes", []):
            if shape["label"].lower() != cname.lower():
                continue
            pts = [(float(p[0]), float(p[1])) for p in shape["points"]]
            if len(pts) >= 3:
                draw.polygon(pts, fill=255)
        masks.append(np.array(img, dtype=bool))
    return masks


def erode_mask_dt(mask: np.ndarray, radius: int) -> np.ndarray:
    """
    Erode a binary mask using distance transform.
    Preserves thin structures better than binary_erosion.
    radius=0 returns the mask unchanged.
    """
    if radius <= 0:
        return mask
    return distance_transform_edt(mask) > radius
