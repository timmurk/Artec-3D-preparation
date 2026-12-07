"""Rigid registration of point clouds: closed-form alignment (Kabsch) and ICP."""

import numpy as np
from scipy.spatial import cKDTree


def best_rigid(P, Q):
    """Rotation R and translation t minimising sum |R p_i + t - q_i|^2 for paired points.

    P, Q : (N, 3), row i of P corresponds to row i of Q.   Returns R (3, 3), t (3,)."""
    cp, cq = (P.mean(0), Q.mean(0))
    U, _, Vt = np.linalg.svd((P - cp).T @ (Q - cq))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return (R, cq - R @ cp)


def icp(src, dst, iters=50, tol=1e-10):
    """Point-to-point ICP aligning src (N, 3) to dst (M, 3) without known correspondences.

    Returns R, t and `history` — list with RMS nearest-neighbour distance at every iteration."""
    tree = cKDTree(dst)
    R, t = (np.eye(3), np.zeros(3))
    hist = []
    for _ in range(iters):
        cur = src @ R.T + t
        dist, idx = tree.query(cur)
        hist.append(float(np.sqrt((dist**2).mean())))
        if len(hist) > 1 and abs(hist[-2] - hist[-1]) < tol:
            break
        R, t = best_rigid(src, dst[idx])
    return (R, t, hist)


def ransac_iterations(p, w, s):
    """Number of RANSAC iterations to draw at least one all-inlier sample with probability p.

    w : inlier ratio, s : sample size."""
    return int(np.ceil(np.log(1 - p) / np.log(1 - w**s)))
