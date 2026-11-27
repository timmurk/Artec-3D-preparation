"""Minimal NeRF: rays, positional encoding, volume rendering, a small MLP.

Conventions
    c2w    : camera-to-world matrix (3, 4) or (4, 4):  c2w[:3, :3] = R^T,  c2w[:3, 3] = C
             where R, t is the world -> camera transform from camera.py and C = -R^T t
    rays   : x(s) = o + s * d;  d is NOT normalised, its z-component in the camera frame is 1,
             so s equals the depth Z_c
"""
# ДОМАШКА 4.  Проверка:  pytest tests/test_nerf.py -v
# Порядок: posenc -> get_rays -> sample_along_rays -> render_weights -> TinyNeRF -> render_rays

import torch
import torch.nn as nn


def posenc(x, L=10):
    """Positional encoding: (..., 3) -> (..., 3 + 3 * 2 * L). The input itself is kept in front."""
    # TODO
    # 1. Частоты: 2^k * pi для k = 0..L-1 (на том же device и dtype, что x).
    # 2. Углы: x[..., None] * freqs  -> форма (..., 3, L).
    # 3. Склеить sin и cos по последней оси -> (..., 3, 2L), развернуть две последние оси
    #    (.flatten(-2)) -> (..., 6L).
    # 4. Приклеить спереди сам x.
    # Запишите в тетрадке: зачем это нужно (спектральное смещение MLP к низким частотам).
    raise NotImplementedError


def get_rays(H, W, K, c2w):
    """Ray origins and directions for every pixel. Returns o, d of shape (H, W, 3).

    Pixel (u, v) with integer coordinates; d = R^T K^-1 (u, v, 1)^T, o = camera centre.
    """
    # TODO
    # 1. Сетка пикселей: v, u = torch.meshgrid(arange(H), arange(W), indexing="ij").
    # 2. Однородные пиксели (u, v, 1), форма (H, W, 3).
    # 3. Направления в системе камеры: умножить на inv(K) (правило для строк: @ inv(K).T).
    # 4. Повернуть в мир: матрица поворота камера->мир — это c2w[:3, :3]. Снова правило для строк.
    # 5. Начало всех лучей — c2w[:3, 3], растянуть до формы d (.expand_as).
    # Это backproject из camera.py, только для всех пикселей сразу и без глубины.
    raise NotImplementedError


def sample_along_rays(o, d, near, far, n, lindisp=False, perturb=False):
    """Sample n points on each of B rays. o, d : (B, 3). Returns pts (B, n, 3), z (B, n)."""
    # TODO
    # 1. s = linspace(0, 1, n), растянуть до (B, n).
    # 2. Если perturb: сдвинуть каждое s на случайную долю шага (rand / n) и ограничить сверху 1.
    #    Это стратифицированная выборка — нужна при обучении, чтобы сеть видела все глубины.
    # 3. Глубины:
    #      обычный режим : z = near * (1 - s) + far * s          (равномерно по глубине)
    #      lindisp       : 1/z = (1 - s)/near + s/far            (равномерно по 1/z — плотнее вблизи)
    # 4. Точки: o[:, None] + d[:, None] * z[..., None].
    raise NotImplementedError


def render_weights(sigma, delta):
    """Volume-rendering weights w_i = T_i * alpha_i. sigma, delta : (B, n). Returns (B, n)."""
    # TODO
    # 1. Непрозрачность отрезка: alpha = 1 - exp(-sigma * delta).
    # 2. Прозрачность ДО отрезка i: T_i = prod_{j < i} (1 - alpha_j).
    #    Это cumprod, сдвинутый на один шаг: приклеить столбец единиц спереди и отбросить
    #    последний столбец. К (1 - alpha) добавить 1e-10 для устойчивости.
    # 3. Вернуть T * alpha. Сумма весов по лучу <= 1; остаток — доля света, прошедшего насквозь.
    raise NotImplementedError


class TinyNeRF(nn.Module):
    """MLP: 3D point -> (rgb in [0, 1], density sigma >= 0). No view direction."""

    def __init__(self, L=10, width=128, depth=4):
        super().__init__()
        # TODO
        # 1. Сохранить L.
        # 2. Собрать nn.Sequential: depth раз (Linear -> ReLU), затем Linear(width, 4).
        #    Размер входа первого слоя — 3 + 6 * L (выход posenc).
        raise NotImplementedError

    def forward(self, x):
        """x : (..., 3). Returns rgb (..., 3) and sigma (...)."""
        # TODO
        # 1. Пропустить posenc(x, self.L) через сеть -> (..., 4).
        # 2. Первые три канала -> sigmoid (цвет в [0, 1]); четвёртый -> relu (плотность >= 0).
        raise NotImplementedError


def render_rays(model, o, d, near, far, n, lindisp=False, perturb=False):
    """Render B rays. Returns colour (B, 3), depth (B,), accumulated opacity (B,)."""
    # TODO
    # 1. pts, z = sample_along_rays(...).
    # 2. rgb, sigma = model(pts).
    # 3. Длины отрезков: delta_i = z_{i+1} - z_i; для последнего отсчёта взять 1e10
    #    (луч уходит в бесконечность). Умножить на |d|, потому что d не нормирован
    #    и шаг по z не равен шагу в единицах сцены.
    # 4. w = render_weights(sigma, delta).
    # 5. Цвет = сумма w * rgb по отсчётам; глубина = сумма w * z; непрозрачность = сумма w.
    raise NotImplementedError
