"""Minimal 3D Gaussian Splatting renderer in pure PyTorch (no tiles, no spherical harmonics).

A scene is N Gaussians, each with
    mu            (N, 3)  centre in the world frame
    log_scale     (N, 3)  logarithm of the three axis lengths
    quat          (N, 4)  rotation as a quaternion (w, x, y, z), not necessarily normalised
    opacity_logit (N,)    opacity before the sigmoid
    color_logit   (N, 3)  RGB before the sigmoid
Camera convention as in camera.py:  X_c = R @ X_w + t."""

import torch


def quat_to_rotmat(q):
    """Quaternions (..., 4) in (w, x, y, z) order -> rotation matrices (..., 3, 3)."""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        -1,
    ).reshape(*q.shape[:-1], 3, 3)


def covariance_3d(log_scale, quat):
    """Covariance matrices (N, 3, 3):  Sigma = R S S^T R^T  with  S = diag(exp(log_scale))."""
    M = quat_to_rotmat(quat) * log_scale.exp()[..., None, :]
    return M @ M.transpose(-1, -2)


def project_gaussians(mu, cov, K, R, t, blur=0.3):
    """Project 3D Gaussians to the image.

    Returns  uv (N, 2) pixel centres,  cov2 (N, 2, 2) covariances in pixels,  z (N,) depths Z_c."""
    Xc = mu @ R.T + t
    X, Y, Z = Xc.unbind(-1)
    fx, fy = (K[0, 0], K[1, 1])
    uv = torch.stack([fx * X / Z + K[0, 2], fy * Y / Z + K[1, 2]], -1)
    zero = torch.zeros_like(Z)
    J = torch.stack([fx / Z, zero, -fx * X / Z**2, zero, fy / Z, -fy * Y / Z**2], -1).reshape(-1, 2, 3)
    JW = J @ R
    cov2 = JW @ cov @ JW.transpose(-1, -2) + blur * torch.eye(2, dtype=mu.dtype, device=mu.device)
    return (uv, cov2, Z)


def alpha_composite(alpha):
    """Front-to-back blending weights. alpha (P, N) sorted near to far -> w = T * alpha, (P, N)."""
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha[:, :-1]], 1), 1)
    return T * alpha


def render_gaussians(mu, log_scale, quat, opacity_logit, color_logit, K, R, t, H, W, bg, near=0.2):
    """Render an image. Returns rgb (H, W, 3), depth (H, W), accumulated opacity (H, W).

    bg : background colour (3,), blended in where the Gaussians are transparent."""
    uv, cov2, z = project_gaussians(mu, covariance_3d(log_scale, quat), K, R, t)
    order = torch.argsort(z)
    uv, cov2, z = (uv[order], cov2[order], z[order])
    op, col = (torch.sigmoid(opacity_logit[order]), torch.sigmoid(color_logit[order]))
    v, u = torch.meshgrid(
        torch.arange(H, dtype=mu.dtype, device=mu.device),
        torch.arange(W, dtype=mu.dtype, device=mu.device),
        indexing="ij",
    )
    d = torch.stack([u, v], -1).reshape(-1, 1, 2) - uv[None]
    maha = torch.einsum("pni,nij,pnj->pn", d, torch.linalg.inv(cov2), d)
    alpha = (op[None] * torch.exp(-0.5 * maha) * (z > near)[None]).clamp(max=0.99)
    w = alpha_composite(alpha)
    acc = w.sum(1)
    rgb = w @ col + (1 - acc)[:, None] * bg
    return (rgb.reshape(H, W, 3), (w @ z).reshape(H, W), acc.reshape(H, W))
