"""Rigid registration of point clouds: closed-form alignment (Kabsch) and ICP."""
# ДОМАШКА 3.  Проверка:  pytest tests/test_registration.py -v

import numpy as np
from scipy.spatial import cKDTree


def best_rigid(P, Q):
    """Rotation R and translation t minimising sum |R p_i + t - q_i|^2 for paired points.

    P, Q : (N, 3), row i of P corresponds to row i of Q.   Returns R (3, 3), t (3,).
    """
    # TODO (алгоритм Кабша)
    # 1. Центроиды cp, cq — средние по строкам.
    # 2. Ковариационная матрица H = (P - cp).T @ (Q - cq), форма (3, 3).
    # 3. U, S, Vt = np.linalg.svd(H).
    # 4. Поправка на отражение: d = sign(det(Vt.T @ U.T)).
    #    R = Vt.T @ diag(1, 1, d) @ U.T. Без неё для плоских/шумных данных получится det(R) = -1.
    # 5. t = cq - R @ cp.
    raise NotImplementedError


def icp(src, dst, iters=50, tol=1e-10):
    """Point-to-point ICP aligning src (N, 3) to dst (M, 3) without known correspondences.

    Returns R, t and `history` — list with RMS nearest-neighbour distance at every iteration.
    """
    # TODO
    # 1. Построить дерево по dst ОДИН раз: tree = cKDTree(dst). Начать с R = I, t = 0.
    # 2. В цикле:
    #    a) cur = src, преобразованные текущими R, t;
    #    b) dist, idx = tree.query(cur) — ближайшая точка dst для каждой точки;
    #    c) записать в history корень из среднего квадрата dist;
    #    d) если ошибка изменилась меньше чем на tol — выйти;
    #    e) R, t = best_rigid(src, dst[idx])  — именно от ИСХОДНЫХ src, тогда R, t сразу полные,
    #       и их не нужно накапливать перемножением.
    # Подумайте: почему при повороте на 120 градусов метод застревает (тест это проверяет).
    raise NotImplementedError


def ransac_iterations(p, w, s):
    """Number of RANSAC iterations to draw at least one all-inlier sample with probability p.

    w : inlier ratio, s : sample size.
    """
    # TODO
    # Вероятность, что выборка из s точек целиком из инлаеров: w^s.
    # Вероятность, что за N попыток такой не было ни разу: (1 - w^s)^N. Приравнять к 1 - p,
    # выразить N и округлить вверх до целого (вернуть int).
    raise NotImplementedError
