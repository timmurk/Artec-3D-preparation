# 3D reconstruction from scratch

From a set of photographs to camera poses, a point cloud, a surface and novel views. Every step is
implemented by hand in a small package and checked against a reference library or an analytic case.

## Contents

| Step | Own implementation | Checked against | Notebook |
|------|--------------------|-----------------|----------|
| Camera model, projection, back-projection | `models/camera.py` | hand-computed pixels, COLMAP reprojection | 01, 02 |
| Two-view geometry, DLT triangulation | `models/twoview.py` | OpenCV | 01 |
| Structure from Motion on all frames | COLMAP (pycolmap) | own projection | 02 |
| Rigid alignment (Kabsch), ICP, Chamfer, F-score | `models/registration.py`, `models/metrics.py` | Open3D | 03 |
| NeRF: rays, positional encoding, volume rendering | `models/nerf.py` | held-out views, SfM depth | 04 |
| 3D Gaussian Splatting: covariance, projection, blending | `models/gsplat.py` | analytic cases, sampling | 05 |
| Flow matching for novel views with plane-sweep conditioning | `models/flow.py` | closed-form velocity field | 05 |

`models/toyscenes.py` renders synthetic scenes (spheres on a floor) with exact images, depth and poses.

## Results on LLFF *fortress* (n/a frames, n/a)

| Notebook | Result |
|---|---|
| 01 · two views | n/a matches, n/a % inliers; median epipolar distance n/a px; median reprojection error n/a px; n/a points |
| 02 · SfM | 42 of 42 frames registered, 31533 points; reprojection error 0.966 px with the own projection, 0.774 px reported by COLMAP; focal length 1008.4 px after bundle adjustment against 933.3 px from EXIF |
| 03 · point clouds | outlier removal 31533 -> 31323 points; mesh with 31329 vertices and 62028 triangles; ICP from 10°: Chamfer 0.01908 → 3.81e-31; ICP from 120°: 0.70943 → 2.27e-02 (stuck in a local minimum) |
| 04 · Tiny NeRF | PSNR 23.78 dB on held-out frames; 58244 parameters; trained in 83 s on mps; median relative depth error against SfM points 10.0 % |

![Epipolar lines of ten matches](assets/epipolar.png)

![ICP convergence from 10 and 120 degrees](assets/icp.png)

![Held-out frames: ground truth, NeRF render, depth](assets/nerf.png)

## Three ways to a new view (notebook 05)

NeRF, 3D Gaussian Splatting and a flow-matching model on the same synthetic scenes. PSNR on held-out
views and mean absolute depth error, mean over the test scenes, one run, 32×32 images, device: cpu.

| Training views | NeRF, dB | 3DGS, dB | Flow matching, dB | NeRF depth error | 3DGS depth error |
|---|---|---|---|---|---|
| 2 | 12.54 | **17.35** | 8.50 | 2.552 | 0.529 |
| 4 | 12.43 | **19.74** | 8.55 | 2.498 | 0.431 |
| 8 | 22.24 | **22.78** | 8.67 | 1.498 | 0.349 |
| 16 | **25.48** | 24.01 | 8.84 | 0.873 | 0.297 |

![PSNR and depth error against the number of training views](assets/three_ways_psnr.png)

![The same held-out view rendered by the three methods](assets/three_ways_gallery.png)

NeRF and 3DGS are optimised per scene; the flow-matching model is trained once on other scenes and applied
without training, so it has no depth output and returns a different sample for every noise seed. This is a
toy-scale experiment (a few scenes, one seed, minutes of training): the ordering of the methods is the point,
not the absolute numbers.

## Limitations

- Intrinsics in notebook 01 come from EXIF; the two-view reconstruction has no metric scale.
- The SfM cloud is sparse, so the mesh in notebook 03 is coarse.
- The NeRF has no hierarchical sampling and no view-dependent colour.
- The Gaussian Splatting renderer evaluates every pixel–Gaussian pair (no tiles), uses plain RGB instead of
  spherical harmonics and a fixed number of Gaussians without density control.
- The flow-matching model is trained on synthetic scenes only.

## Run

```bash
pip install -r requirements.txt
pytest tests/ -v
```

Notebooks 01–04 expect the LLFF `fortress` images in `dataset/fortress/images/` (or set `DATA_DIR`) and run
in order: 02 writes `cache/sfm.npz`, which 03 and 04 read. Notebook 05 needs no data.
