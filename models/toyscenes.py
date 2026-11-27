"""Synthetic scenes with exact ground truth: coloured spheres on a checkered floor.

Everything is analytic (ray-sphere and ray-plane intersection), so images, depth maps and
camera poses are known exactly. World frame: z is up, the floor is the plane z = 0.
Cameras use the same convention as camera.py:  X_c = R @ X_w + t,  x right, y down, z forward.
"""
import numpy as np

BG = np.array([0.92, 0.95, 1.0])            # sky colour
LIGHT = np.array([0.4, -0.3, 0.85]) / np.linalg.norm([0.4, -0.3, 0.85])
FLOOR_HALF = 1.6                            # the floor is the square |x|, |y| < FLOOR_HALF
NEAR, FAR = 2.0, 6.5                        # depth range that contains the whole scene


def intrinsics(size=32, fov_deg=44.0):
    f = 0.5 * size / np.tan(np.deg2rad(fov_deg) / 2)
    return np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1.0]])


def look_at(cam_pos, target=(0.0, 0.0, 0.3)):
    """World -> camera (R, t) for a camera at cam_pos looking at target, image 'up' = world +z."""
    cam_pos, target = np.asarray(cam_pos, float), np.asarray(target, float)
    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])        # rows are the camera axes written in world coordinates
    return R, -R @ cam_pos


def ring_camera(azimuth_deg, elevation_deg=32.0, radius=4.0):
    a, e = np.deg2rad(azimuth_deg), np.deg2rad(elevation_deg)
    pos = radius * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    return look_at(pos)


def random_scene(rng, n_spheres=None):
    """A scene is a dict with sphere centres (S, 3), radii (S,) and colours (S, 3)."""
    n = int(rng.integers(2, 4)) if n_spheres is None else n_spheres
    centres, radii = [], []
    while len(centres) < n:
        r = rng.uniform(0.28, 0.5)
        c = np.array([*rng.uniform(-0.9, 0.9, 2), r])                # resting on the floor
        if all(np.linalg.norm(c[:2] - o[:2]) > r + ro + 0.05 for o, ro in zip(centres, radii)):
            centres.append(c)
            radii.append(r)
    hue = rng.uniform(0, 1, n)
    colours = 0.5 + 0.45 * np.cos(2 * np.pi * (hue[:, None] + np.array([0.0, 1 / 3, 2 / 3])))
    return dict(centres=np.array(centres), radii=np.array(radii), colours=colours)


def render(scene, K, R, t, size=32):
    """Exact image (size, size, 3) in [0, 1] and depth map Z_c (size, size); depth = FAR for sky."""
    v, u = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    d = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3) @ np.linalg.inv(K).T @ R   # world dirs, z_c = 1
    o = -R.T @ t
    best = np.full(len(d), np.inf)
    rgb = np.tile(BG, (len(d), 1))

    with np.errstate(divide="ignore", invalid="ignore"):
        s = -o[2] / d[:, 2]                                         # floor
    p = o + s[:, None] * d
    hit = (s > 0) & (np.abs(p[:, 0]) < FLOOR_HALF) & (np.abs(p[:, 1]) < FLOOR_HALF)
    check = (np.floor(p[:, 0] / 0.4) + np.floor(p[:, 1] / 0.4)) % 2
    floor_rgb = (0.55 + 0.2 * check)[:, None] * np.ones(3) * (0.35 + 0.65 * LIGHT[2])
    best[hit], rgb[hit] = s[hit], floor_rgb[hit]

    for c, r, col in zip(scene["centres"], scene["radii"], scene["colours"]):
        oc = o - c                                                   # |o + s d - c|^2 = r^2
        a, b, cc = (d * d).sum(1), 2 * d @ oc, oc @ oc - r * r
        disc = b * b - 4 * a * cc
        s = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
        hit = (disc > 0) & (s > 0) & (s < best)
        n = (o + s[:, None] * d - c) / r
        shade = 0.35 + 0.65 * np.clip(n @ LIGHT, 0, None)
        best[hit], rgb[hit] = s[hit], (shade[:, None] * col)[hit]

    depth = np.where(np.isfinite(best), best, FAR)                   # d has z_c = 1, so s is the depth
    return rgb.reshape(size, size, 3), depth.reshape(size, size)


def make_views(scene, azimuths, K, size=32, elevation=32.0):
    """Render a scene from several azimuths. Returns images (V, size, size, 3), depths, R (V, 3, 3), t (V, 3)."""
    imgs, deps, Rs, ts = [], [], [], []
    for a in azimuths:
        R, t = ring_camera(a, elevation)
        im, dp = render(scene, K, R, t, size)
        imgs.append(im); deps.append(dp); Rs.append(R); ts.append(t)
    return np.array(imgs), np.array(deps), np.array(Rs), np.array(ts)


def make_dataset(n_scenes, n_views, size=32, seed=0):
    """Many random scenes, each seen from n_views random azimuths.

    Returns dict of float32 arrays: images (N, V, size, size, 3), R (N, V, 3, 3), t (N, V, 3), K (3, 3).
    """
    rng = np.random.default_rng(seed)
    K = intrinsics(size)
    out = dict(images=[], R=[], t=[])
    for _ in range(n_scenes):
        scene = random_scene(rng)
        az = rng.uniform(0, 360, n_views)
        el = rng.uniform(25, 40)
        im, _, R, t = make_views(scene, az, K, size, el)
        out["images"].append(im); out["R"].append(R); out["t"].append(t)
    return dict(images=np.array(out["images"], np.float32), R=np.array(out["R"], np.float32),
                t=np.array(out["t"], np.float32), K=K.astype(np.float32))
