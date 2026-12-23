"""Shared graph and batched Laplacian operators."""
import numpy as np
import torch


CLASS_PAIRS = {
    "U1": [11, 21], "U2": [12, 22], "U3": [13, 23], "U4": [14, 24],
    "U5": [15, 25], "U6": [16, 26], "U7": [17, 27], "U8": [18, 28],
    "L1": [41, 31], "L2": [42, 32], "L3": [43, 33], "L4": [44, 34],
    "L5": [45, 35], "L6": [46, 36], "L7": [47, 37], "L8": [48, 38],
}


def build_edges_and_laplacian(f: np.ndarray, n_verts: int):
    """Build undirected edge list and normalized uniform graph Laplacian sparse indices."""
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.sort(e, axis=1)
    e = np.unique(e, axis=0)
    # Build adjacency lists for fast batched PyTorch Laplacian (L @ x)
    src = np.concatenate([e[:, 0], e[:, 1]])
    dst = np.concatenate([e[:, 1], e[:, 0]])
    deg = np.bincount(src, minlength=n_verts).astype(np.float32)
    return e.astype(np.int64), src.astype(np.int64), dst.astype(np.int64), np.maximum(deg, 1.0)


def laplacian_smooth_torch(x, src, dst, deg):
    """Compute uniform graph Laplacian L(x) = x - avg_neighbors(x) for batched (B, V, 3)."""
    B, V, C = x.shape
    agg = torch.zeros_like(x)
    agg.index_add_(1, src, x[:, dst, :])
    return x - agg / deg.view(1, V, 1)
