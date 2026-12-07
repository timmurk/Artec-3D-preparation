"""Flow matching for novel-view synthesis, guided by a plane-sweep volume.

Task: generate the target view of a scene given a few posed context views.
The generative model is trained on MANY scenes; at test time it is applied to a new one.

Geometry enters through a plane-sweep volume: for each of D depth hypotheses the context images are
warped into the target camera (using nothing but the camera model). Where the hypothesis is right,
the warped views agree; where it is wrong, they disagree. The network sees these warped images,
aligned pixel to pixel with the target view, and predicts the flow-matching velocity.

Images are tensors (B, 3, H, W) scaled to [-1, 1]. Camera convention as in camera.py."""

import math
import torch, torch.nn as nn, torch.nn.functional as F


def fm_path(x0, x1, t):
    """Straight path between noise x0 and data x1. t : (B,). Returns x_t and the target velocity."""
    tt = t.reshape(-1, *[1] * (x1.dim() - 1))
    return ((1 - tt) * x0 + tt * x1, x1 - x0)


def fm_loss(model, x1, **cond):
    """Conditional flow-matching loss:  E || v_theta(x_t, t, cond) - (x1 - x0) ||^2."""
    x0 = torch.randn_like(x1)
    t = torch.rand(x1.shape[0], device=x1.device, dtype=x1.dtype)
    xt, target = fm_path(x0, x1, t)
    return ((model(xt, t, **cond) - target) ** 2).mean()


@torch.no_grad()
def fm_sample(model, x0, steps=30, **cond):
    """Generate samples by Euler integration of dx/dt = v_theta(x, t) from t = 0 (noise x0) to t = 1."""
    x = x0.clone()
    for i in range(steps):
        t = torch.full((x.shape[0],), i / steps, dtype=x.dtype, device=x.device)
        x = x + model(x, t, **cond) / steps
    return x


def time_embedding(t, dim):
    """Sinusoidal embedding of t in [0, 1]: (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, dtype=t.dtype, device=t.device) / half)
    ang = t[:, None] * 1000.0 * freqs
    return torch.cat([ang.sin(), ang.cos()], -1)


def plane_sweep(ctx_img, ctx_R, ctx_t, tgt_R, tgt_t, K, depths):
    """Warp context images into the target camera for a set of depth hypotheses.

    ctx_img (B, V, C, H, W), ctx_R (B, V, 3, 3), ctx_t (B, V, 3), tgt_R (B, 3, 3), tgt_t (B, 3),
    K (3, 3) shared by all cameras, depths (D,).
    Returns
        warped (B, V, D, C, H, W) : colour seen by context view v at the 3D point that target pixel
                                     (u, v) would have if its depth were depths[d]
        valid  (B, V, D, 1, H, W) : 1 where that 3D point projects inside context view v, else 0"""
    B, V, C, H, W = ctx_img.shape
    D = depths.shape[0]
    v, u = torch.meshgrid(
        torch.arange(H, dtype=K.dtype, device=K.device),
        torch.arange(W, dtype=K.dtype, device=K.device),
        indexing="ij",
    )
    rays = torch.stack([u, v, torch.ones_like(u)], -1).reshape(-1, 3) @ torch.linalg.inv(K).T
    Xc = depths[:, None, None] * rays[None]
    Xw = (Xc[None] - tgt_t[:, None, None]) @ tgt_R[:, None]
    Xs = Xw[:, None] @ ctx_R[:, :, None].transpose(-1, -2) + ctx_t[:, :, None, None]
    z = Xs[..., 2]
    uv = (Xs @ K.T)[..., :2] / z.clamp(min=1e-06)[..., None]
    valid = (
        (z > 0.001)
        & (uv[..., 0] > -0.5)
        & (uv[..., 0] < W - 0.5)
        & (uv[..., 1] > -0.5)
        & (uv[..., 1] < H - 0.5)
    )
    u_s, v_s = uv[..., 0].clamp(0, W - 1), uv[..., 1].clamp(0, H - 1)
    grid = torch.stack([(u_s + 0.5) / W * 2 - 1, (v_s + 0.5) / H * 2 - 1], -1)
    out = F.grid_sample(
        ctx_img.reshape(B * V, C, H, W),
        grid.reshape(B * V, D, H * W, 2),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    out = out.reshape(B, V, C, D, H, W).permute(0, 1, 3, 2, 4, 5)
    valid = valid.reshape(B, V, D, 1, H, W).to(ctx_img.dtype)
    return (out * valid, valid)


def sweep_features(warped, valid):
    """Collapse the plane-sweep volume over context views into a per-pixel conditioning image.

    Returns (B, 5 * D, H, W):  3 * D channels of mean colour, D channels of colour disagreement
    (std over views, averaged over RGB), D channels of visibility (1 if any view sees the point)."""
    n = valid.sum(1)
    mean = (warped * valid).sum(1) / n.clamp(min=1)
    var = ((warped - mean[:, None]) ** 2 * valid).sum(1) / n.clamp(min=1)
    B, D, C, H, W = mean.shape
    return torch.cat([mean.reshape(B, D * C, H, W), var.mean(2).sqrt(), (n[:, :, 0] > 0).to(mean.dtype)], 1)


class ResBlock(nn.Module):
    """GroupNorm -> SiLU -> Conv -> (+ time) -> GroupNorm -> SiLU -> Conv, with a residual connection."""

    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.n1, self.c1 = (nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1))
        self.t = nn.Linear(tdim, cout)
        self.n2, self.c2 = (nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1))
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x))) + self.t(temb)[:, :, None, None]
        return self.c2(F.silu(self.n2(h))) + self.skip(x)


class SweepUNet(nn.Module):
    """Small U-Net: (noisy target x_t, time, plane-sweep features) -> velocity (B, 3, H, W)."""

    def __init__(self, n_depths, base=48, tdim=128):
        super().__init__()
        self.tdim = tdim
        self.time = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = nn.Conv2d(3 + 5 * n_depths, base, 3, padding=1)
        self.d1, self.d2, self.mid = (
            ResBlock(base, base, tdim),
            ResBlock(base, 2 * base, tdim),
            ResBlock(2 * base, 4 * base, tdim),
        )
        self.u2, self.u1 = (ResBlock(6 * base, 2 * base, tdim), ResBlock(3 * base, base, tdim))
        self.out = nn.Sequential(nn.GroupNorm(8, base), nn.SiLU(), nn.Conv2d(base, 3, 3, padding=1))

    def forward(self, x_t, t, cond):
        temb = self.time(time_embedding(t, self.tdim))
        h1 = self.d1(self.inp(torch.cat([x_t, cond], 1)), temb)
        h2 = self.d2(F.avg_pool2d(h1, 2), temb)
        h3 = self.mid(F.avg_pool2d(h2, 2), temb)
        h = self.u2(torch.cat([F.interpolate(h3, scale_factor=2.0, mode="nearest"), h2], 1), temb)
        h = self.u1(torch.cat([F.interpolate(h, scale_factor=2.0, mode="nearest"), h1], 1), temb)
        return self.out(h)