"""CUDA inputs and crown-only subdivision for the candidate and reference arms."""

import numpy as np
import torch


def T(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


def L(x):
    return torch.as_tensor(x, dtype=torch.long, device="cuda")


def npv(x):
    return x.detach().cpu().numpy()


class Fine:
    """Shared interpolating curved edge refinement. Bounded curvature, fixed connectivity."""

    def __init__(self, ck):
        ic = ck["is_crown"] == 1
        f = ck["f0"]
        f = f[ic[f].all(1)]
        use, inv = np.unique(f, return_inverse=True)
        self.use = L(use)
        f = inv.reshape(-1, 3)
        n = len(use)
        edges = np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1)
        q, idx = np.unique(
            np.sort(edges.reshape(-1, 2), 1), axis=0, return_inverse=True
        )
        idx = idx.ravel()
        opp = f[:, [2, 0, 1]].ravel()
        a = np.full(len(q), n)
        b = np.full(len(q), -1)
        np.minimum.at(a, idx, opp)
        np.maximum.at(b, idx, opp)
        self.i, self.j = L(q[:, 0]), L(q[:, 1])
        self.a, self.b = L(a), L(b)
        self.curve = T((a != b) * 0.035)[None, :, None]
        # Topology-defined one-ring smoothing, including the border. Same for every arm.
        src = np.r_[q[:, 0], q[:, 1]]
        dst = np.r_[q[:, 1], q[:, 0]]
        # CUDA scatter additions race when edges share a vertex. Sort once,
        # preserving the original order within each ring, and gather instead.
        degree = np.bincount(src, minlength=n)
        order = np.argsort(src, kind="stable")
        starts = np.cumsum(degree) - degree
        rank = np.arange(len(src)) - starts[src[order]]
        ring = np.full((degree.max(), n), n, dtype=np.int64)
        ring[rank, src[order]] = dst[order]
        self.ring = L(ring)
        self.deg = T(degree)[None, :, None]
        e, g, h = (idx.reshape(-1, 3) + n).T
        i, j, k = f.T
        self.f = np.vstack(
            [np.column_stack(t) for t in [(i, e, h), (j, g, e), (k, h, g), (e, g, h)]]
        ).astype(np.int32)
        self.n = n + len(q)

    def __call__(self, v):
        x = v[:, self.use]
        # Padding points to a zero vector. Every vertex follows the same
        # sequence of FP32 additions regardless of CUDA scheduling.
        padded = torch.cat((x, torch.zeros_like(x[:, :1])), dim=1)
        neighbors = padded[:, self.ring].unbind(dim=1)
        total = neighbors[0]
        for term in neighbors[1:]:
            total = total + term
        x = 0.70 * x + 0.30 * total / self.deg
        a, b = x[:, self.i], x[:, self.j]
        mid = (a + b) * 0.5
        offset = ((x[:, self.a] + x[:, self.b]) * 0.5 - mid) * self.curve
        factor = (
            0.035
            * (a - b).norm(dim=-1, keepdim=True)
            / offset.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        ).clamp_max(1)
        return torch.cat([x, mid + offset * factor], 1)
