"""Contact and measurement helpers. Meshes map FDI numbers to (vertices, faces)."""

import numpy as np
from prior.anatomy import measure_exact_np


def mesh(v, f):
    from meshlib import mrmeshnumpy as mn

    m = mn.meshFromFacesVerts(
        np.ascontiguousarray(f, np.int32), np.ascontiguousarray(v, np.float32)
    )
    if m.topology.numValidFaces() != len(f):
        raise ValueError("MeshLib discarded faces")
    return m


def pairs(m):
    from meshlib import mrmeshpy as mr

    return len(mr.findSelfCollidingTriangles(m))


def exact(v, fd, names):
    d = measure_exact_np(v, np.ones(len(v), np.uint8), fd)
    return [d[k] for k in names]


def front(obj):
    upper = np.vstack([obj[x][0] for x in [11, 21]])
    lower = np.vstack([obj[x][0] for x in [41, 31]])
    overbite = np.percentile(lower[:, 2], 97) - np.percentile(upper[:, 2], 3)
    overjet = np.percentile(lower[:, 1], 25) - np.percentile(upper[:, 1], 25)
    return overbite, overjet


def center(v):
    return v - v.mean(0)


def motion(x, y, b):
    x = x @ b.T
    y = y @ b.T
    shift = (y - x).mean(0)
    a, _, t = np.linalg.svd(center(x).T @ center(y))
    r = a @ t
    return shift, float(np.rad2deg(np.arctan2(r[0, 1], r[0, 0])))


def adjacent(q):
    return [(10 * q + k, 10 * q + k + 1) for k in range(1, 7)]


def translate(pair, w):
    return ((pair[0] + w).astype(np.float32), pair[1])


def separation(a, b, offset=(0.0, 0.0, 0.0)):
    from meshlib import mrmeshpy as mr

    r = mr.AffineXf3f.translation(mr.Vector3f(*map(float, offset)))
    return float(np.sqrt(mr.findDistance(a, b, r).distSq))


def adjustment(a, b, u, eps=0.050):
    lo = -np.linalg.norm(u) * 0.72
    hi = 5.0
    u = u / np.linalg.norm(u)
    if not separation(a, b, u * hi) >= eps:
        raise ValueError("No clearance within 5 mm")
    for h in range(13):
        t = 0.5 * (lo + hi)
        if separation(a, b, u * t) >= eps:
            hi = t
        else:
            lo = t
    return u * hi


def pack(x, arches=((1, 2), (4, 3)), eps=0.050):
    out = dict(x)
    for q1, q2 in arches:
        ms = {
            fd: mesh(*x[fd]) for q in (q1, q2) for fd in range(10 * q + 1, 10 * q + 8)
        }
        center = {fd: x[fd][0].mean(0, dtype="d") for fd in ms}

        def step(a, b):
            u = center[b] - center[a]
            # The Phase 2 arm always packs in the bite plane (mode 2).
            u[2] = 0
            return adjustment(ms[a], ms[b], u, eps)

        left, right = q1 * 10 + 1, q2 * 10 + 1
        u = center[right] - center[left]
        u[2] = 0
        shift = adjustment(ms[left], ms[right], u, eps)
        for q, off in [(q1, -0.5 * shift), (q2, 0.5 * shift)]:
            out[10 * q + 1] = translate(x[10 * q + 1], off)
            for a, b in adjacent(q):
                off = off + step(a, b)
                out[b] = translate(x[b], off)
    return out
