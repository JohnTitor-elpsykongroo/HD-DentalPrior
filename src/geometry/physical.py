"""Physical operators on batches of [vertices, 3] crown coordinates in millimetres.

The semantic columns follow the prior's five anterior or six posterior
measurements. Pass the original prior's standard deviations to execute.
"""

import torch


def hard(v, ic, k):
    # Vectorized equivalent of anatomy.measure_exact_np on crowns.
    x, y, z = v[:, ic].unbind(2)

    def lo(x, m):
        return x.masked_fill(~m, torch.inf).amin(1)

    def hi(x, m):
        return x.masked_fill(~m, -torch.inf).amax(1)

    h = (z.amax(1) - z.amin(1)).clamp_min(2)
    zn = (z - z.amin(1)[:, None]) / h[:, None]
    b = zn >= 0.15
    xl, xr, yl, yr = lo(x, b), hi(x, b), lo(y, b), hi(y, b)
    w = xr - xl
    t = yr - yl

    def span(a, c):
        m = (zn >= a) & (zn <= c)
        ok = m.sum(1) >= 10
        return torch.where(ok, hi(x, m) - lo(x, m), w), torch.where(ok, hi(y, m), yr)

    cw, cy = span(0.08, 0.30)
    mw, my = span(0.42, 0.78)
    _, oy = span(0.68, 1.0)
    out = [w, t, h, cw / mw.clamp_min(2), my - 0.5 * (cy + oy)]
    if k == 6:
        r2 = ((2 * x - (xl + xr)[:, None]) / w[:, None].clamp_min(2)) ** 2 + (
            (2 * y - (yl + yr)[:, None]) / t[:, None].clamp_min(2)
        ) ** 2
        f = (zn >= 0.50) & (r2 <= 0.42)
        c = (zn >= 0.50) & (r2 >= 0.20)
        peak = torch.where(c.sum(1) >= 10, hi(z, c), z.amax(1))
        out.append((peak - torch.where(f.sum(1) >= 10, lo(z, f), peak)).clamp_min(0))
    return torch.stack(out, 1)


def metric(v, k):
    return hard(v, slice(None), k)


def smooth(x):
    a = x.clamp(0, 1)
    return a * a * (3 - 2 * a)


def axis(v, dx, k, decouple=True):
    # Millimetres referred to the patient's own physical rest shape.
    x, y, z = v.unbind(-1)
    m = metric(v, k)
    w, t, h = m[:, :3].T
    lo = z.amin(1)
    zn = (z - lo[:, None]) / h[:, None]
    body = zn >= 0.15

    def center(a):
        return 0.5 * (
            a.masked_fill(~body, -torch.inf).amax(1)
            + a.masked_fill(~body, torch.inf).amin(1)
        )

    cx, cy = center(x)[:, None], center(y)[:, None]
    ax = (x - cx) / w[:, None]
    ay = (y - cy) / t[:, None]
    # Dental taper only changes the cervical horizontal support.
    x = (
        x
        + dx[:, 0:1] * ax
        + dx[:, 3:4] * (1 - smooth((zn - 0.29) / 0.16)) * ax * w[:, None]
    )
    y = y + dx[:, 1:2] * ay
    z = z + dx[:, 2:3] * zn
    if not decouple:
        return torch.stack(
            [
                x,
                y + dx[:, 4:5] * torch.exp(-20 * (zn - 0.61) ** 2),
                z
                - (
                    dx[:, 5:6]
                    * torch.exp(-14 * (ax**2 + ay**2))
                    * smooth((zn - 0.35) / 0.24)
                    if k == 6
                    else 0
                ),
            ],
            -1,
        )
    # Smooth buccal profile offset with a continuous band and independent thickness.
    bump = dx[:, 4:5] - m[:, 4:5] * dx[:, 1:2] / t[:, None]
    # Move overlapping upper/middle bands together relative to the neck.
    cerv = 1 - smooth((zn - 0.27) / 0.20)
    y = y + bump * (0.65 - 2.04 * cerv)
    top = y.masked_fill(~body, -torch.inf).amax(1)
    bot = y.masked_fill(~body, torch.inf).amin(1)
    y = y + ((t + dx[:, 1] - (top - bot))[:, None]) * smooth((-ay + 0.035) / 0.455) * (
        -1.0
    )
    if k == 6:
        # Move the basin relative to a smooth annular shoulder.
        rad = 4 * (ax**2 + ay**2)
        depth = m[:, 5:6].clamp_min(0.45)
        shoulder = smooth((1 - zn) * h[:, None] / (0.72 * depth))
        basin = (
            (1 - smooth((rad - 0.42) / 0.31)) * smooth((zn - 0.29) / 0.22) * shoulder
        )
        z = z - (dx[:, 5:6] - dx[:, 2:3] * depth / h[:, None]) * basin
    return torch.stack([x, y, z], -1)


def parts(c):
    n = int(c[1])
    return (
        ["incisal_edge"]
        if n <= 2
        else ["cusp_tip"]
        if n == 3
        else ["buccal_cusp", "lingual_cusp", "central_groove"]
        if n < 6
        else ["MB_cusp", "DB_cusp", "ML_cusp", "DL_cusp", "central_fossa"]
    )


def coord(v):
    u = (v - v.amin(1, keepdim=True)) / (
        v.amax(1, keepdim=True) - v.amin(1, keepdim=True)
    ).clamp_min(0.1)
    return 2 * u[:, :, 0] - 1, 2 * u[:, :, 1] - 1, u[:, :, 2]


def area(v, op):
    x, y, h = coord(v)
    if op == "incisal_edge":
        return h > 0.78
    if op == "cusp_tip":
        return (x.abs() < 0.6) & (h > 0.72)
    if op == "central_fossa":
        return (x * x + y * y < 0.36) & (h > 0.53)
    if op == "central_groove":
        return (y.abs() < 0.36) & (x.abs() < 0.8) & (h > 0.53)
    if op == "buccal_cusp":
        return (y > 0.05) & (h > 0.55)
    if op == "lingual_cusp":
        return (y < -0.05) & (h > 0.55)
    return (
        ((x < 0) if op[0] == "M" else (x > 0))
        & ((y > 0) if op[1] == "B" else (y < 0))
        & (h > 0.55)
    )


def point(v, op):
    roi = area(v, op)
    z = v[:, :, 2]
    return (
        z.masked_fill(~roi, torch.inf).argmin(1)
        if op.startswith("central")
        else z.masked_fill(~roi, -torch.inf).argmax(1)
    )


def field(v, op):
    x, y, h = coord(v)
    if op == "incisal_edge":
        return smooth((h - 0.695) / 0.165)
    if op == "cusp_tip":
        return smooth((h - 0.64) / 0.24) * (1 - smooth((x.abs() - 0.45) / 0.44))
    if op.startswith("central"):
        r = (x * x + y * y).sqrt() if op == "central_fossa" else y.abs()
        return (
            1 - smooth((r - (0.39 if op == "central_fossa" else 0.20)) / 0.305)
        ) * smooth((h - 0.35) / 0.22)
    # Plateau over each cusp, with eased shoulders towards its neighbours.
    b = y if op in ["buccal_cusp", "MB_cusp", "DB_cusp"] else -y
    w = smooth((b + 0.115) / 0.27) * smooth((h - 0.39) / 0.28)
    if op[0] in ["M", "D"]:
        u = -x if op[0] == "M" else x
        w = w * smooth((u + 0.105) / 0.245)
    return w


def residual_step(v, delta, k):
    # Anatomical alternative to broad occlusal movement. Preserve crests
    # while translating the basin and taper the field inside the crown.
    z = v[:, :, 2]
    zh = z.amax(1, keepdim=True) - z
    u = (z - z.amin(1, keepdim=True)) / (
        z.amax(1, keepdim=True) - z.amin(1, keepdim=True)
    ).clamp_min(2)
    body = u >= 0.15
    a = v[:, :, :2]
    low = a.masked_fill(~body[:, :, None], torch.inf).amin(1, keepdim=True)
    high = a.masked_fill(~body[:, :, None], -torch.inf).amax(1, keepdim=True)
    rad = ((2 * a - high - low) / (high - low).clamp_min(2)).square().sum(-1)
    no_depth = delta.clone()
    if k == 6:
        no_depth[:, 5] = 0.0
    out = axis(v, no_depth, k)
    if k == 6:
        d = metric(v, k)[:, 5:6].clamp_min(0.6)
        crown = smooth((u - 0.26) / 0.23) * smooth(zh / (0.75 * d))
        basin = (1 - smooth((rad - 0.40) / 0.36)) * crown
        out[:, :, 2] -= delta[:, 5:6] * basin
    return out


def alternative(v, delta, k):
    # Change depth with a monotone height warp below crests, using a wider
    # support than the previous local basin, and re-fit the buccal contour.
    m = metric(v, k)
    z = v[:, :, 2]
    h = m[:, 2:3]
    u = (z - z.amin(1, keepdim=True)) / h
    y = v[:, :, 1]
    top = y.masked_fill(u < 0.15, -torch.inf).amax(1, keepdim=True)
    buccal = smooth(1 - (top - y) / (0.58 * m[:, 1:2]))
    shift = delta[:, 4:5]
    # Opposing displacements on occlusal and central support bands.
    prof = 0.8 * smooth((u - 0.25) / 0.20) - 0.9 * smooth((u - 0.60) / 0.20) - 0.6
    y1 = y + 1.25 * shift * prof * buccal
    y1top = y1.masked_fill(u < 0.15, -torch.inf).amax(1, keepdim=True)
    y1bot = y1.masked_fill(u < 0.15, torch.inf).amin(1, keepdim=True)
    yd = 1 - (y1 - y1bot) / (y1top - y1bot).clamp_min(1.0)
    out = v.clone()
    out[:, :, 1] = y1 + (y1top - y1bot - m[:, 1:2] - delta[:, 1:2]) * smooth(yd)
    out[:, :, 2] = z + u * delta[:, 2:3]
    if k == 6:
        peak = (z.amax(1, keepdim=True) - z) / m[:, 5:6].clamp_min(0.6)
        out[:, :, 2] -= (
            (delta[:, 5:6] - delta[:, 2:3] * m[:, 5:6] / h)
            * smooth(peak)
            * smooth((u - 0.24) / 0.27)
        )
    return out


def execute(v, dx, k, scale):
    """One call, direct step followed by 3 safeguarded corrections."""
    scale = scale.to(v)
    target = metric(v, k) + dx
    best = axis(v, dx, k)

    def cost(res):
        # Weighted error across attributes; no evaluation flag in the loop.
        return (
            (res / scale).square() + torch.where(dx != 0, (res / 0.42).square(), 0.0)
        ).sum(1)

    res = target - metric(best, k)
    for step in range(3):
        upd = res.clamp(-0.34, 0.34)
        a = axis(best, 0.90 * upd, k)
        b = residual_step(best, 1.22 * upd, k)
        c = alternative(best, upd, k)
        if step == 0:
            d = alternative(v, dx, k)
            # Full width and thickness use the analytical transform.
            d = torch.where(
                ((dx[:, 0] != 0) | (dx[:, 1] != 0) | (dx[:, 3] != 0))[:, None, None],
                best,
                d,
            )
        else:
            d = axis(best, 0.42 * upd, k)
        for x in (a, b, c, d):
            r = target - metric(x, k)
            take = cost(r) < cost(res)
            best = torch.where(take[:, None, None], x, best)
            res = torch.where(take[:, None], r, res)
    return best


def kernel(v, op):
    x, y, h = coord(v)
    if op == "central_groove":
        weight = (
            (1 - smooth((y.abs() - 0.24) / 0.18))
            * (1 - smooth((x.abs() - 0.65) / 0.22))
            * smooth((h - 0.40) / 0.18)
        )
    elif op == "central_fossa":
        weight = (1 - smooth(((x * x + y * y).sqrt() - 0.43) / 0.24)) * smooth(
            (h - 0.39) / 0.19
        )
    elif op == "DL_cusp":
        weight = (
            smooth((x + 0.04) / 0.20)
            * smooth((-y + 0.04) / 0.20)
            * smooth((h - 0.445) / 0.20)
        )
    else:
        return field(v, op)
    # Retain local support at the detected trough or peak when off-centre.
    ids = torch.arange(len(v), device=v.device)
    j = point(v, op)
    center = v[ids, j][:, None, :]
    r = (v - center).square().sum(-1)
    pad = torch.exp(-r / (2 * 0.55**2))
    return torch.maximum(weight, pad) * area(v, op).any(1)[:, None]


def part_edit(v, op, amt):
    out = v.clone()
    out[:, :, 2] += amt * kernel(v, op)
    return out


def presence(v):
    """Anatomical screen from the unedited DL quadrant, not the result.
    Require a distinct high inside peak above mesial and buccal saddles.
    Independent scan landmark agreement reported separately."""
    x, y, h = coord(v)
    z = v[:, :, 2]

    def mx(m):
        return z.masked_fill(~m, -torch.inf).amax(1)

    mask = (x > 0.105) & (y < -0.105) & (h > 0.6)
    pk = mx(mask)
    i = z.masked_fill(~mask, -torch.inf).argmax(1)
    t = torch.arange(len(v), device=v.device)
    u = x[t, i]
    w = y[t, i]
    m = mx((x.abs() < 0.07) & ((y - w[:, None]).abs() < 0.22))
    b = mx((y.abs() < 0.07) & ((x - u[:, None]).abs() < 0.22))
    prom = pk - torch.maximum(m, b)
    present = (
        (prom > 0.12)
        & (h[t, i] > 0.74)
        & (u > 0.15)
        & (w < -0.15)
        & torch.isfinite(prom)
    )
    return present, prom
