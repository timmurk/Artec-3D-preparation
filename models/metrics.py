"""Metrics for point clouds and images."""

import numpy as np
from scipy.spatial import cKDTree


def chamfer(x, y):
    """Symmetric Chamfer distance between clouds x (N, 3) and y (M, 3), squared distances."""
    dxy, _ = cKDTree(y).query(x)
    dyx, _ = cKDTree(x).query(y)
    return float((dxy**2).mean() + (dyx**2).mean())


def f_score(pred, gt, tau):
    """F-score at threshold tau: harmonic mean of precision and recall."""
    d1, _ = cKDTree(gt).query(pred)
    d2, _ = cKDTree(pred).query(gt)
    p, r = ((d1 < tau).mean(), (d2 < tau).mean())
    return float(0.0 if p + r == 0 else 2 * p * r / (p + r))


def psnr(a, b, max_val=1.0):
    """Peak signal-to-noise ratio in dB between two images with values in [0, max_val]."""
    return float(10 * np.log10(max_val**2 / np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))
