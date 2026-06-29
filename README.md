# Multi-View Voting Annotation Method for Architectural Heritage

A GPU-accelerated multi-view depth-projection voting pipeline for automatically propagating sparse 2D polygon annotations to 3D Gaussian Splatting (3DGS) point clouds, applied to architectural heritage relief and sculpture classification.

## Method Overview

Given a trained 3DGS scene with sparse 2D polygon annotations on a subset of views, this pipeline:

1. **K-matrix projection**: Projects each gaussian's 3D center into every annotated camera using the pinhole camera model.
2. **Depth consistency filtering**: Compares the projected depth (gaussian center Z) against the rendered expected depth (ED) from gsplat. Only gaussians whose relative depth difference `|z_center - ED| / ED < τ` are considered "visible" and receive votes.
3. **Multi-view aggregation**: Each annotated view casts weighted votes to the gaussians it observes. After all views are processed, each gaussian's label is determined by majority voting with a confidence threshold.
4. **Dense label rendering**: The per-gaussian labels are rendered into pixel-level label maps using gsplat rasterization (with `sh_degree=None` to avoid the SH +0.5 bias) for evaluation.

## Repository Structure

```
.
├── utils/                  # Shared utility modules
│   ├── ply_io.py           # Load 3DGS PLY files (load_gsplat_ply, load_xyz_only)
│   ├── camera.py           # Camera class (SimpleCamera from cameras.json)
│   ├── annotation.py       # LabelMe annotation loading and mask erosion
│   └── rendering.py        # Index/label map rendering helpers
├── depth_vote/             # Core depth-vote pipeline
│   ├── depth_vote.py       # GPU-accelerated multi-view depth voting
│   ├── backproj_check.py   # Back-projection consistency verification
│   └── debug_depth.py      # Depth map statistics and camera distance check
├── evaluation/             # Benchmark and evaluation
│   └── bench_gpu_vs_cpu.py # GPU vs CPU speed comparison with label correctness verification
├── visualization/          # Figure generation and PLY export
│   ├── vis_report_figures_v2.py  # Paper Figures 1/2/3 (dense labels, threshold sweep, component rendering)
│   ├── vis_3d.py                 # Colored PLY export for 3D inspection
│   └── vis_render.py             # 2D projection overlay with original photos
└── data/                   # Reference evaluation results
    ├── ablation_summary.json
    └── evaluation_methods_summary.md
```

## Requirements

- Python 3.8+
- PyTorch (with CUDA, tested on CUDA 11.8)
- [gsplat](https://github.com/nerfstudio-project/gsplat) >= 1.0
- numpy, Pillow, scipy
- plyfile (for vis_3d.py and vis_render.py)

```
pip install torch gsplat numpy pillow scipy plyfile
```

## Usage

### 1. Prepare data

You need:
- A trained 3DGS scene exported as `.ply` (INRIA format with `x, y, z, f_dc_*, f_rest_*, scale_*, rot_*, opacity` properties)
- `cameras.json` with per-view camera parameters (see `utils/camera.py` for expected fields)
- LabelMe-format `.json` polygon annotations for a subset of views

### 2. Run depth voting

Edit path constants at the top of `depth_vote/depth_vote.py`, then:

```bash
python depth_vote/depth_vote.py
```

Outputs: `labels.npy`, `labels_votes.npy`, `labels_colored.ply`, and per-view visualization images.

### 3. Run benchmark

```bash
python evaluation/bench_gpu_vs_cpu.py
```

Compares GPU vs CPU pipeline speed and verifies label agreement.

### 4. Generate figures

```bash
python visualization/vis_report_figures_v2.py
python visualization/vis_3d.py --ply scene.ply --labels labels.npy --output labeled.ply
python visualization/vis_render.py --ply scene.ply --labels labels.npy --images input/ --cameras cameras.json
```

## Key Technical Details

- **sh_degree=None for label rendering**: gsplat's default SH rendering adds a +0.5 bias to colors. For index maps and label values (which are not actual colors), we use `sh_degree=None` (post-activation mode) to bypass this.
- **Camera pose convention**: `cameras.json` stores rotation as camera-to-world (C2W). The pipeline transposes it to W2C (`rotation.T`) when constructing the view matrix.
- **BG treatment evaluation**: Unlabeled pixels are treated as background (negative class), matching standard semantic segmentation metrics.
- **Depth bias (ED bias)**: The expected depth from alpha-compositing is always shallower than the contributing gaussian centers. The median relative difference for surface gaussians is ~1.45 (relief) and ~0.78 (sculpture). Per-class median correction significantly improves recall.

## Benchmark Results (RTX 4060 Ti, 312 views, 2.4M gaussians)

| Operation | GPU | CPU | Speedup |
|-----------|-----|-----|:-------:|
| Projection | 0.14s | 39.4s | 276x |
| rel_diff + voting | 17.8s | 80.9s | 4.5x |
| Depth rendering | 20.1s | 28.4s | 1.3x |
| **Phase 1 total** | **38.8s** | **148.7s** | **3.8x** |

Labels are bit-identical between GPU and CPU pipelines.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{multi_view_voting_2025,
  author = {Yazuibi},
  title = {Multi-View Voting Annotation Method for Architectural Heritage},
  year = {2025},
  url = {https://github.com/yazuibi/Multi-View-Voting-Annotation-Method-for-Architectural-Heritage}
}
```

## License

MIT
