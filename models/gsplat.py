"""Minimal 3D Gaussian Splatting renderer in pure PyTorch (no tiles, no spherical harmonics).

A scene is N Gaussians, each with
    mu            (N, 3)  centre in the world frame
    log_scale     (N, 3)  logarithm of the three axis lengths
    quat          (N, 4)  rotation as a quaternion (w, x, y, z), not necessarily normalised
    opacity_logit (N,)    opacity before the sigmoid
    color_logit   (N, 3)  RGB before the sigmoid
Camera convention as in camera.py:  X_c = R @ X_w + t.
"""
# ДОМАШКА 5.  Проверка:  pytest tests/test_gsplat.py -v
# Порядок: quat_to_rotmat -> covariance_3d -> project_gaussians -> alpha_composite -> render_gaussians
#
# Все параметры хранятся в «сыром» виде (логарифм, логит), чтобы градиентный шаг не мог сделать
# их недопустимыми: exp даёт положительный масштаб, sigmoid — число в (0, 1).

import torch


def quat_to_rotmat(q):
    """Quaternions (..., 4) in (w, x, y, z) order -> rotation matrices (..., 3, 3)."""
    # TODO
    # 1. Нормировать: q / |q| (оптимизатор не обязан сохранять единичную норму).
    # 2. w, x, y, z = q.unbind(-1)
    # 3. Собрать матрицу по стандартной формуле:
    #      [1 - 2(y² + z²),   2(xy - wz),       2(xz + wy)    ]
    #      [2(xy + wz),       1 - 2(x² + z²),   2(yz - wx)    ]
    #      [2(xz - wy),       2(yz + wx),       1 - 2(x² + y²)]
    #    torch.stack девяти элементов по последней оси и reshape в (..., 3, 3).
    raise NotImplementedError


def covariance_3d(log_scale, quat):
    """Covariance matrices (N, 3, 3):  Sigma = R S S^T R^T  with  S = diag(exp(log_scale))."""
    # TODO
    # 1. M = R @ S. Умножение на диагональную матрицу справа — это масштабирование СТОЛБЦОВ R:
    #    R * scale[..., None, :].
    # 2. Вернуть M @ M^T.
    # Запишите в тетрадке: почему не хранить Sigma напрямую (шесть чисел симметричной матрицы)?
    raise NotImplementedError


def project_gaussians(mu, cov, K, R, t, blur=0.3):
    """Project 3D Gaussians to the image.

    Returns  uv (N, 2) pixel centres,  cov2 (N, 2, 2) covariances in pixels,  z (N,) depths Z_c.
    """
    # TODO
    # 1. Центры в системе камеры: Xc = mu @ R.T + t;  X, Y, Z = Xc.unbind(-1).
    # 2. Пиксели центров — та же проекция, что в camera.project:
    #    u = fx * X / Z + cx,  v = fy * Y / Z + cy.
    # 3. Якобиан проекции (u, v) по (X, Y, Z), форма (N, 2, 3):
    #        [fx / Z,   0,        -fx * X / Z²]
    #        [0,        fy / Z,   -fy * Y / Z²]
    #    Выведите его на бумаге дифференцированием шага 2.
    # 4. cov2 = (J W) cov (J W)^T, где W = R — поворот мир -> камера.
    #    Это правило «ковариация после линейного отображения A равна A Sigma A^T»,
    #    применённое к линеаризации проекции в центре гауссианы.
    # 5. Прибавить blur * I(2): гауссиана не должна стать меньше пикселя.
    raise NotImplementedError


def alpha_composite(alpha):
    """Front-to-back blending weights. alpha (P, N) sorted near to far -> w = T * alpha, (P, N)."""
    # TODO
    # T_i = prod_{j < i} (1 - alpha_j): cumprod со сдвигом на один (столбец единиц спереди,
    # последний столбец отбросить). Это та же формула, что render_weights в nerf.py,
    # только alpha приходит готовой, а не из плотности.
    raise NotImplementedError


def render_gaussians(mu, log_scale, quat, opacity_logit, color_logit, K, R, t, H, W, bg, near=0.2):
    """Render an image. Returns rgb (H, W, 3), depth (H, W), accumulated opacity (H, W).

    bg : background colour (3,), blended in where the Gaussians are transparent.
    """
    # TODO
    # 1. cov = covariance_3d(...);  uv, cov2, z = project_gaussians(...).
    # 2. Отсортировать гауссианы по глубине: order = argsort(z); переставить uv, cov2, z,
    #    а также sigmoid(opacity_logit) и sigmoid(color_logit).
    # 3. Сетка пикселей (P, 2) с P = H * W (meshgrid с indexing="ij", порядок координат (u, v)).
    # 4. Смещения d = пиксель - центр, форма (P, N, 2).
    # 5. Расстояние Махаланобиса: m = d^T cov2^{-1} d для каждой пары пиксель-гауссиана:
    #    torch.einsum("pni,nij,pnj->pn", d, torch.linalg.inv(cov2), d).
    # 6. alpha = opacity * exp(-m / 2); обнулить гауссианы с z <= near (за камерой);
    #    ограничить сверху 0.99 (как в статье — для устойчивости).
    # 7. w = alpha_composite(alpha);  acc = w.sum(1).
    # 8. rgb = w @ colors + (1 - acc) * bg;  depth = w @ z.  Привести к формам (H, W, ...).
    # Здесь нет плиток: считаются все пары пиксель-гауссиана. Это O(P * N) памяти — годится для
    # кадров 32x32 и сотен гауссиан, но не для реальных сцен. Запишите это в ограничениях.
    raise NotImplementedError
