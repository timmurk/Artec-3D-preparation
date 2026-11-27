"""Pinhole camera model: world point <-> pixel.

Conventions used in the whole repository
    points   : arrays of shape (N, 3), one point per row
    pixels   : arrays of shape (N, 2), columns are (u, v); u goes right, v goes down
    R, t     : world -> camera transform,  X_c = R @ X_w + t   (this is NOT the camera pose)
    camera   : OpenCV frame, x right, y down, z forward
"""
# ДОМАШКА 1.  Проверка:  pytest tests/test_camera.py -v
#
# Общее правило для всех функций: точки лежат СТРОКАМИ. Формула для столбца y = A x
# для пачки строк записывается как  Y = X @ A.T
#
# Если camera.py у вас уже написан — не затирайте его этим файлом, а сверьте сигнатуры:
# тесты ждут, что project возвращает ТОЛЬКО пиксели, а глубина берётся из world_to_camera.

import numpy as np


def focal_from_exif(f35, width):
    """Focal length in pixels from the 35-mm equivalent focal length in EXIF."""
    return f35 / 36 * width

def build_K(f, cx, cy):
    """Intrinsic matrix K (3, 3) with square pixels and no skew."""
    # 2. Заполнить пять элементов: K[0,0] = K[1,1] = f, K[0,2] = cx, K[1,2] = cy, K[2,2] = 1.
    K = np.array([
        [f, 0, cx],
        [0, f, cy],
        [0, 0, 1]
    ])
    return K

def world_to_camera(X, R, t):
    """World points (N, 3) -> the same points in the camera frame (N, 3)."""
    X_c = X @ R.T + t
    assert np.all(X_c[:, 2] >= 0)
    return X_c


def project(X, K, R, t):
    """World points (N, 3) -> pixels (N, 2)."""
    X_c = world_to_camera(X, R, t)
    X_c = X_c @ K.T
    return X_c[:, :2] / X_c[:, 2:3]


def backproject(uv, depth, K, R, t):
    """Pixels (N, 2) + depth Z_c (N,) -> world points (N, 3). Inverse of `project`."""
    # 1. Приписать столбец единиц: (u, v) -> (u, v, 1). np.hstack принимает КОРТЕЖ массивов,
    #    столбец единиц должен иметь форму (N, 1).
    rays = np.hstack((uv, np.ones((len(uv), 1)))) @ np.linalg.inv(K).T
    return (rays * depth[:, None] - t) @ R

def camera_center(R, t):
    """Position of the camera in the world frame, shape (3,)."""
    return -R.T @ t
