"""Minimal NeRF: rays, positional encoding, volume rendering, a small MLP.

Conventions
    c2w    : camera-to-world matrix (3, 4) or (4, 4):  c2w[:3, :3] = R^T,  c2w[:3, 3] = C
             where R, t is the world -> camera transform from camera.py and C = -R^T t
    rays   : x(s) = o + s * d;  d is NOT normalised, its z-component in the camera frame is 1,
             so s equals the depth Z_c"""

import torch, torch.nn as nn


def posenc(x, L=10):
    """Positional encoding: (..., 3) -> (..., 3 + 3 * 2 * L). The input itself is kept in front."""
    freqs = 2.0 ** torch.arange(L, device=x.device, dtype=x.dtype) * torch.pi
    ang = x[..., None] * freqs
    return torch.cat([x, torch.cat([ang.sin(), ang.cos()], -1).flatten(-2)], -1)


def get_rays(H, W, K, c2w):
    """Ray origins and directions for every pixel. Returns o, d of shape (H, W, 3).

    Pixel (u, v) with integer coordinates; d = R^T K^-1 (u, v, 1)^T, o = camera centre."""
    v, u = torch.meshgrid(torch.arange(H, dtype=K.dtype), torch.arange(W, dtype=K.dtype), indexing="ij")
    pix = torch.stack([u, v, torch.ones_like(u)], -1)
    d = pix @ torch.linalg.inv(K).T @ c2w[:3, :3].T
    return (c2w[:3, 3].expand_as(d), d)


def sample_along_rays(o, d, near, far, n, lindisp=False, perturb=False):
    """Sample n points on each of B rays. o, d : (B, 3). Returns pts (B, n, 3), z (B, n)."""
    s = torch.linspace(0, 1, n, device=o.device, dtype=o.dtype).expand(o.shape[0], n)
    if perturb:
        s = (s + torch.rand_like(s) / n).clamp(max=1.0)
    z = 1 / (1 / near * (1 - s) + 1 / far * s) if lindisp else near * (1 - s) + far * s
    return (o[:, None] + d[:, None] * z[..., None], z)


def render_weights(sigma, delta):
    """Volume-rendering weights w_i = T_i * alpha_i. sigma, delta : (B, n). Returns (B, n)."""
    alpha = 1 - torch.exp(-sigma * delta)
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha[:, :-1] + 1e-10], 1), 1)
    return T * alpha


class TinyNeRF(nn.Module):
    """MLP: 3D point -> (rgb in [0, 1], density sigma >= 0). No view direction."""

    def __init__(self, L=10, width=128, depth=4):
        super().__init__()
        self.L = L
        layers = []
        d = 3 + 6 * L
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        self.net = nn.Sequential(*layers, nn.Linear(width, 4))

    def forward(self, x):
        """x : (..., 3). Returns rgb (..., 3) and sigma (...)."""
        out = self.net(posenc(x, self.L))
        return (torch.sigmoid(out[..., :3]), torch.relu(out[..., 3]))


def render_rays(model, o, d, near, far, n, lindisp=False, perturb=False):
    """Render B rays. Returns colour (B, 3), depth (B,), accumulated opacity (B,)."""
    pts, z = sample_along_rays(o, d, near, far, n, lindisp, perturb)
    rgb, sigma = model(pts)
    delta = torch.cat([z[:, 1:] - z[:, :-1], torch.full_like(z[:, :1], 10000000000.0)], 1) * d.norm(
        dim=-1, keepdim=True
    )
    w = render_weights(sigma, delta)
    return ((w[..., None] * rgb).sum(1), (w * z).sum(1), w.sum(1))
