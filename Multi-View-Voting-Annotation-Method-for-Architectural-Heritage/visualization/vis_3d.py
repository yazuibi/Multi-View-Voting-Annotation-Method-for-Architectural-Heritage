"""Export labeled gaussians to a colored PLY file for 3D inspection."""
import argparse, os
import numpy as np

LABEL_COLORS = {0: (230, 100, 60), 1: (60, 180, 220)}
LABEL_NAMES = {0: "relief", 1: "sculpture"}
UNCERTAIN_COLOR = (180, 180, 180)


def load_ply_xyz(ply_path):
    from plyfile import PlyData
    ply = PlyData.read(ply_path)
    v = ply["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    print(f"  Loaded {len(xyz)} gaussians from .ply")
    return xyz


def build_and_export_ply(xyz, labels, output_path, show_uncertain=False):
    valid = labels >= 0
    if show_uncertain:
        valid = np.ones(len(labels), dtype=bool)

    N = valid.sum()
    with open(output_path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {N}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")

        for i in range(len(labels)):
            if not valid[i]:
                continue
            lbl = labels[i]
            if lbl == 0:
                r, g, b = 230, 100, 60
            elif lbl == 1:
                r, g, b = 60, 180, 220
            elif lbl == -1 and show_uncertain:
                r, g, b = 180, 180, 180
            else:
                continue
            x, y, z = xyz[i]
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")

    size_mb = os.path.getsize(output_path) / 1e6
    print(f"  Exported: {output_path} ({size_mb:.0f}MB, {N} points)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ply", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--show-uncertain", action="store_true")
    args = parser.parse_args()

    xyz = load_ply_xyz(args.ply)
    labels = np.load(args.labels)

    print("\nLabel distribution:")
    for lbl, name in LABEL_NAMES.items():
        n = (labels == lbl).sum()
        print(f"  {name:12s}: {n:>8,} ({100*n/len(labels):.1f}%)")
    n_unc = (labels == -1).sum()
    print(f"  {'uncertain':12s}: {n_unc:>8,} ({100*n_unc/len(labels):.1f}%)")

    output_path = args.output or os.path.splitext(args.labels)[0] + "_colored.ply"
    build_and_export_ply(xyz, labels, output_path, args.show_uncertain)

    print("\nDone! Open the PLY in CloudCompare or MeshLab for 3D inspection.")
    print(f"  relief    = orange-red   ({LABEL_COLORS[0]})")
    print(f"  sculpture = cyan-blue    ({LABEL_COLORS[1]})")
    if args.show_uncertain:
        print(f"  uncertain = gray         ({UNCERTAIN_COLOR})")


if __name__ == "__main__":
    main()
