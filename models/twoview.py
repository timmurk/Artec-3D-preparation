"""Two-view geometry: matching, relative pose, epipolar constraint, triangulation.

The first camera defines the world frame: P1 = K [I | 0], P2 = K [R | t].
"""

import cv2
import numpy as np

from .camera import project

def match_sift(img1, img2, ratio=0.75):
    """SIFT keypoints + Lowe ratio test.

    img1, img2 : uint8 arrays, grayscale (H, W) or RGB (H, W, 3)
    returns    : pts1, pts2 — float arrays (N, 2) of matched pixel coordinates (u, v)
    """
    g = lambda im: cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) if im.ndim == 3 else im
    sift = cv2.SIFT_create()
    k1, d1 = sift.detectAndCompute(g(img1), None)
    k2, d2 = sift.detectAndCompute(g(img2), None)
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    return (np.float64([k1[m.queryIdx].pt for m in good]).reshape(-1, 2),
            np.float64([k2[m.trainIdx].pt for m in good]).reshape(-1, 2))

def relative_pose(pts1, pts2, K, thresh=1.0):
    """Relative pose of camera 2 with respect to camera 1 from pixel matches.

    returns : R (3, 3), t (3,) with |t| = 1, inlier mask (N,) of dtype bool
    """
    print("was")
    E, m = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=thresh)
    _, R, t, m2 = cv2.recoverPose(E, pts1, pts2, K, mask=m.copy())
    return R, t.ravel(), m2.ravel() > 0

def skew(t):
    """Cross-product matrix [t]_x such that skew(t) @ b == np.cross(t, b)."""
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0.0]])

def projection_matrix(K, R, t):
    """P = K [R | t], shape (3, 4)."""
    # Приклеить t столбцом справа от R (np.hstack, t нужно привести к форме (3, 1)) и умножить на K.
    return K @ np.hstack((R, t.reshape(3, 1)))

def fundamental_from_pose(K, R, t):
    """Fundamental matrix F = K^-T [t]_x R K^-1 (same K for both cameras)."""
    E = skew(t) @ R
    F = np.linalg.inv(K).T @ E @ np.linalg.inv(K) 
    return F

def epipolar_distance(F, pts1, pts2):
    """Distance in pixels from each point of image 2 to the epipolar line of its match, (N,)."""
    h1 = np.hstack((pts1, np.ones((len(pts1), 1))))
    h2 = np.hstack((pts2, np.ones((len(pts2), 1))))
    l = h1 @ F.T
    return np.abs((l * h2).sum(1)) / np.hypot(l[:, 0], l[:, 1])

def triangulate(P1, P2, x1, x2):
    """Linear (DLT) triangulation of N matches. x1, x2 : (N, 2). Returns (N, 3)."""
    out = np.empty((len(x1), 3))
    for i, (a, b) in enumerate(zip(x1, x2)):
        A = np.stack([a[0]*P1[2]-P1[0], a[1]*P1[2]-P1[1], b[0]*P2[2]-P2[0], b[1]*P2[2]-P2[1]])
        X = np.linalg.svd(A)[2][-1]
        out[i] = X[:3] / X[3]
    return out

def reprojection_error(X, x, K, R, t):
    """Pixel distance between observed pixels x (N, 2) and projections of X (N, 3). Returns (N,)."""
    return np.linalg.norm(project(X, K, R, t) - x, axis=1)