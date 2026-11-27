# 3D reconstruction from scratch


## What is inside

| Step | Own implementation | Checked against | Notebook |
|------|--------------------|-----------------|----------|
| Camera model, projection | `models/camera.py` | hand-computed pixels, COLMAP reprojection | 01, 02 |
| Two-view geometry, triangulation | `models/twoview.py` | OpenCV | 01 |
| Rigid alignment, ICP | `models/registration.py` | Open3D | 03 |
| NeRF: rays, encoding, volume rendering | `models/nerf.py` | held-out views, SfM depth | 04 |
| 3D Gaussian Splatting: covariance, projection, blending | `models/gsplat.py` | analytic cases, sampling | 05 |
| Flow matching for novel views, plane-sweep conditioning | `models/flow.py` | closed-form velocity field | 05 |

## Results (LLFF "fortress", 42 frames)

- Two views: … matches, … % inliers, reprojection error … px
- SfM: … / 42 frames registered, … points, reprojection error … px
- ICP: converges from 10°, fails from 120° (Chamfer … → …)
- Tiny NeRF: PSNR … dB on held-out views, … parameters

<!-- TODO: assets/epipolar.png и assets/nerf.png -->

## Three ways to a new view (notebook 05)

<!-- TODO: assets/three_ways_psnr.png и assets/three_ways_gallery.png, таблица PSNR по числу видов
     и три предложения: кто выигрывает при многих видах, кто при двух, чем платит генеративная модель. -->

## Mini-project

<!-- TODO: см. mini-project/README.md -->

## What did not work

<!-- TODO: честный список. Например: ICP при большом начальном угле; грубая сетка Poisson
     на разреженном облаке; размытые детали NeRF без иерархической выборки. -->

## Run

```bash
pip install -r requirements.txt
pytest tests/ -v
```

Data: LLFF `fortress` scene, images expected in `dataset/fortress/images/`.
