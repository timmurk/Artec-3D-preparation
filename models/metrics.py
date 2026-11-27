"""Metrics for point clouds and images."""
# ДОМАШКА 3 (вторая часть).  Проверка:  pytest tests/test_registration.py -v

import numpy as np
from scipy.spatial import cKDTree


def chamfer(x, y):
    """Symmetric Chamfer distance between clouds x (N, 3) and y (M, 3), squared distances."""
    # TODO
    # 1. Для каждой точки x — расстояние до ближайшей точки y: cKDTree(y).query(x).
    # 2. То же в обратную сторону.
    # 3. Вернуть float: среднее КВАДРАТОВ расстояний x->y плюс среднее квадратов y->x.
    raise NotImplementedError


def f_score(pred, gt, tau):
    """F-score at threshold tau: harmonic mean of precision and recall."""
    # TODO
    # precision — доля точек pred, у которых ближайшая точка gt ближе tau.
    # recall    — доля точек gt, у которых ближайшая точка pred ближе tau.
    # F = 2 * P * R / (P + R); если P + R = 0, вернуть 0.0. Тип результата — float.
    raise NotImplementedError


def psnr(a, b, max_val=1.0):
    """Peak signal-to-noise ratio in dB between two images with values in [0, max_val]."""
    # TODO
    # MSE = средний квадрат разности;  PSNR = 10 * log10(max_val^2 / MSE).
    # Проверка в уме: разность 0.1 везде -> MSE = 0.01 -> 20 dB.
    raise NotImplementedError
