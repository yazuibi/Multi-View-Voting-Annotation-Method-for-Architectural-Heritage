"""
debug_depth.py — Check depth map statistics and camera distances
"""
import json, argparse
import numpy as np
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth-dir", required=True, help="Directory containing *_depth.npy files")
    parser.add_argument("--cameras", required=True, help="cameras.json path")
    parser.add_argument("--annot-dir", default=None, help="LabelMe annotation directory (to match annotated cameras)")
    args = parser.parse_args()

    depth_dir = Path(args.depth_dir)
    samples = sorted(depth_dir.glob("*_depth.npy"))
    print(f"Checking {len(samples)} depth files...")

    for s in samples[:5]:
        d = np.load(s)
        print(f"\n{s.name}:")
        print(f"  shape: {d.shape}")
        print(f"  min: {d.min():.6f}  max: {d.max():.6f}")
        print(f"  mean: {d.mean():.4f}  std: {d.std():.4f}")
        print(f"  non-zero: {(d > 0).sum()} / {d.size}")
        print(f"  value distribution: 1%={np.percentile(d[d>0], 1):.4f}  50%={np.percentile(d[d>0], 50):.4f}  99%={np.percentile(d[d>0], 99):.4f}")

    with open(args.cameras) as f:
        cams = json.load(f)

    annot_dir = Path(args.annot_dir) if args.annot_dir else None
    annot_names = {f.stem for f in annot_dir.glob("*.json")} if annot_dir else set()

    for cam in cams[:20]:
        if cam["img_name"] in annot_names:
            cname = cam["img_name"]
            pos = np.array(cam["position"])
            print(f"\n=== Annotated camera: {cname} ===")
            print(f"  position: {pos}")
            print(f"  distance from origin: {np.linalg.norm(pos):.2f}")

            dp = depth_dir / f"{cname}_depth.npy"
            if dp.exists():
                d = np.load(dp)
                print(f"  depth map: min={d.min():.2f} max={d.max():.2f} mean={d[d>0].mean():.2f}")
            break


if __name__ == "__main__":
    main()
