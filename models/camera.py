"""Pinhole camera model: world point <-> pixel.

Conventions used in the whole repository
    points   : arrays of shape (N, 3), one point per row
    pixels   : arrays of shape (N, 2), columns are (u, v); u goes right, v goes down
    R, t     : world -> camera transform,  X_c = R @ X_w + t   (this is NOT the camera pose)
    camera   : OpenCV frame, x right, y down, z forward"""

import numpy as np


def focal_from_exif(f35, width):
    """Focal length in pixels from the 35-mm equivalent focal length in EXIF."""
    return f35 / 36.0 * width


def build_K(f, cx, cy):
    """Intrinsic matrix K (3, 3) with square pixels and no skew."""
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])


def world_to_camera(X, R, t):
    """World points (N, 3) -> the same points in the camera frame (N, 3)."""
    return X @ R.T + t


def project(X, K, R, t):
    """World points (N, 3) -> pixels (N, 2)."""
    x = world_to_camera(X, R, t) @ K.T
    return x[:, :2] / x[:, 2:3]


def backproject(uv, depth, K, R, t):
    """Pixels (N, 2) + depth Z_c (N,) -> world points (N, 3). Inverse of `project`."""
    rays = np.hstack((uv, np.ones((len(uv), 1)))) @ np.linalg.inv(K).T
    return (rays * depth[:, None] - t) @ R


def camera_center(R, t):
    """Position of the camera in the world frame, shape (3,)."""
    return -R.T @ t
