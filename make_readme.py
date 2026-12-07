"""Build README.md from the outputs of the executed notebooks.

Run from the repository root after all five notebooks have been executed and saved:

    python make_readme.py

Numbers are read from what the notebooks printed; figures are linked if they exist in assets/.
A value that cannot be found is written as "n/a" and reported on the console.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB = ROOT / "notebooks"
missing = []


def printed(name):
    """All text a notebook printed to stdout, as one string."""
    path = NB / name
    if not path.exists():
        missing.append(f"{name}: file not found")
        return ""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    chunks = []
    for cell in cells:
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream" and out.get("name") == "stdout":
                text = out["text"]
                chunks.append(text if isinstance(text, str) else "".join(text))
    if not chunks:
        missing.append(f"{name}: no outputs (run the notebook and save it)")
    return "\n".join(chunks)


def find(text, pattern, label, group=1):
    m = re.search(pattern, text, flags=re.M)
    if not m:
        missing.append(label)
        return "n/a"
    return m.group(group)


def image(name, caption):
    return f"![{caption}](assets/{name})\n\n" if (ROOT / "assets" / name).exists() else ""


t1, t2, t3, t4, t5 = (printed(n) for n in (
    "01_camera_two_view.ipynb", "02_sfm_colmap.ipynb", "03_pointcloud_icp.ipynb",
    "04_tiny_nerf.ipynb", "05_three_ways_to_a_new_view.ipynb"))

r = {
    "frames": find(t1, r"^(\d+) frames,", "01: number of frames"),
    "size": find(t1, r"frames, (\d+ x \d+),", "01: image size"),
    "matches": find(t1, r"matches after the ratio test: (\d+)", "01: matches"),
    "inliers": find(t1, r"matches after the ratio test: \d+;\s+inliers: (\d+) %", "01: inlier ratio"),
    "epi": find(t1, r"median epipolar distance: ([\d.]+) px", "01: epipolar distance"),
    "reproj2": find(t1, r"reprojection error \(median\): ([\d.]+) px", "01: reprojection error"),
    "cloud2": find(t1, r"points in the cloud: (\d+)", "01: points in the cloud"),
    "reg": find(t2, r"registered frames: (\d+ of \d+)", "02: registered frames"),
    "points": find(t2, r"registered frames: \d+ of \d+;\s+points: (\d+)", "02: number of points"),
    "f_ba": find(t2, r"f after bundle adjustment: ([\d.]+) px", "02: focal length after BA"),
    "f_exif": find(t2, r"f from EXIF: ([\d.]+) px", "02: focal length from EXIF"),
    "own": find(t2, r"own projection: mean ([\d.]+) px", "02: own reprojection error"),
    "colmap": find(t2, r"COLMAP:\s+mean ([\d.]+) px", "02: COLMAP reprojection error"),
    "clean": find(t3, r"points: (\d+ -> \d+)", "03: outlier removal"),
    "mesh_v": find(t3, r"vertices: (\d+), triangles: \d+", "03: mesh vertices"),
    "mesh_t": find(t3, r"vertices: \d+, triangles: (\d+)", "03: mesh triangles"),
    "icp10_before": find(t3, r"^\s*10°: Chamfer before ([\d.e+-]+),", "03: ICP 10 deg, before"),
    "icp10_after": find(t3, r"^\s*10°: Chamfer before [\d.e+-]+, after ([\d.e+-]+),", "03: ICP 10 deg, after"),
    "icp120_before": find(t3, r"^\s*120°: Chamfer before ([\d.e+-]+),", "03: ICP 120 deg, before"),
    "icp120_after": find(t3, r"^\s*120°: Chamfer before [\d.e+-]+, after ([\d.e+-]+),", "03: ICP 120 deg, after"),
    "psnr": find(t4, r"PSNR on held-out frames: ([\d.]+) dB", "04: PSNR"),
    "train": find(t4, r"training time: (\d+ s on \w+)", "04: training time"),
    "params": find(t4, r"parameters: (\d+)", "04: parameters"),
    "depth": find(t4, r"median relative depth error: ([\d.]+) %", "04: depth error"),
}

try:
    stuck = " (stuck in a local minimum)" if float(r["icp120_after"]) > 1e-3 else ""
except ValueError:
    stuck = ""

rows = re.findall(r"^\s*(\d+) \|\s+([\d.]+) \|\s+([\d.]+) \|\s+([\d.]+) \|\s+([\d.]+) \|\s+([\d.]+)\s*$", t5, flags=re.M)
if not rows:
    missing.append("05: comparison table")
device5 = find(t5, r"device: (\w+);", "05: device")


def bold_best(values):
    best = max(range(len(values)), key=lambda i: float(values[i]))
    return [f"**{v}**" if i == best else v for i, v in enumerate(values)]


table5 = "\n".join(
    f"| {k} | " + " | ".join(bold_best([n, g, f])) + f" | {dn} | {dg} |" for k, n, g, f, dn, dg in rows
) or "| n/a | n/a | n/a | n/a | n/a | n/a |"

readme = f"""# 3D reconstruction from scratch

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

## Results on LLFF *fortress* ({r['frames']} frames, {r['size']})

| Notebook | Result |
|---|---|
| 01 · two views | {r['matches']} matches, {r['inliers']} % inliers; median epipolar distance {r['epi']} px; median reprojection error {r['reproj2']} px; {r['cloud2']} points |
| 02 · SfM | {r['reg']} frames registered, {r['points']} points; reprojection error {r['own']} px with the own projection, {r['colmap']} px reported by COLMAP; focal length {r['f_ba']} px after bundle adjustment against {r['f_exif']} px from EXIF |
| 03 · point clouds | outlier removal {r['clean']} points; mesh with {r['mesh_v']} vertices and {r['mesh_t']} triangles; ICP from 10°: Chamfer {r['icp10_before']} → {r['icp10_after']}; ICP from 120°: {r['icp120_before']} → {r['icp120_after']}{stuck} |
| 04 · Tiny NeRF | PSNR {r['psnr']} dB on held-out frames; {r['params']} parameters; trained in {r['train']}; median relative depth error against SfM points {r['depth']} % |

{image('epipolar.png', 'Epipolar lines of ten matches')}{image('icp.png', 'ICP convergence from 10 and 120 degrees')}{image('nerf.png', 'Held-out frames: ground truth, NeRF render, depth')}## Three ways to a new view (notebook 05)

NeRF, 3D Gaussian Splatting and a flow-matching model on the same synthetic scenes. PSNR on held-out
views and mean absolute depth error, mean over the test scenes, one run, 32×32 images, device: {device5}.

| Training views | NeRF, dB | 3DGS, dB | Flow matching, dB | NeRF depth error | 3DGS depth error |
|---|---|---|---|---|---|
{table5}

{image('three_ways_psnr.png', 'PSNR and depth error against the number of training views')}{image('three_ways_gallery.png', 'The same held-out view rendered by the three methods')}NeRF and 3DGS are optimised per scene; the flow-matching model is trained once on other scenes and applied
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
"""

(ROOT / "README.md").write_text(readme, encoding="utf-8")
print("README.md written")
if missing:
    print("not found, written as n/a:")
    for m in missing:
        print("  -", m)
