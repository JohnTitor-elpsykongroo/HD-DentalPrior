"""Phase 2 geometric endpoints. Use a separate baseline cache per study."""

import itertools, collections, hashlib, time
import numpy as np
import torch
from meshlib import mrmeshpy as mr
from arch_model import fdi_to_class
from dentgraph.protocol import IDS, OPS
from geometry.mesh import mesh, pairs, exact, front, motion
from geometry.physical import area, point
from geometry.tensors import T


def reload_arrays(obj):
    loaded = {}
    for fd, (v, f) in obj.items():
        # Binary round-trip without retaining several hundred GB of repeated surfaces.
        x = np.frombuffer(v.astype("<f4").tobytes(), dtype="<f4").reshape(-1, 3)
        y = np.frombuffer(f.astype("<i4").tobytes(), dtype="<i4").reshape(-1, 3)
        assert np.isfinite(x).all() and y.min() >= 0 and y.max() < len(x)
        loaded[fd] = (x, y)
    return loaded


def digest_obj(obj):
    h = hashlib.sha256()
    for fd, (v, f) in sorted(obj.items()):
        h.update(bytes([fd]))
        h.update(v.tobytes())
        h.update(f.tobytes())
    return h.hexdigest()


def audit(obj, subset=None):
    boxes = {k: (a.min(0), a.max(0)) for k, (a, f) in obj.items()}
    trees = {}

    def get(k):
        if k not in trees:
            trees[k] = mesh(*obj[k])
        return trees[k]

    si = [i for i in obj if (subset is None or i in subset) and pairs(get(i))]
    adjacent = []
    opp = []
    for i, j in itertools.combinations(sorted(obj), 2):
        if subset is not None and i not in subset and j not in subset:
            continue
        if np.any(boxes[i][1] < boxes[j][0]) or np.any(boxes[j][1] < boxes[i][0]):
            continue
        if len(mr.findCollidingTriangles(get(i), get(j), None, True)):
            (adjacent if (i < 30) == (j < 30) else opp).append(str(i) + "-" + str(j))
    return [sorted(si), adjacent, opp]


def measure(eng, m, p):
    base, cur, hid, B = m["base"], m["out"], m["hidden"], m["frames"]
    details = []
    touched = set()
    spills = []
    spillmax = []

    def add(fd, key, value, target, tol, unit="mm", passed=None):
        err = abs(value - target) if target is not None else None
        good = bool(passed) if passed is not None else bool(err <= tol + 1.0e-6)
        details.append(
            dict(
                fdi=int(fd),
                op=key,
                actual=float(value),
                target=target,
                unit=unit,
                err=float(err) if err is not None else None,
                ok=int(good),
            )
        )

    def dims(obj, i):
        names = eng.old[fdi_to_class(i)]["names"]
        return np.array(exact(obj[i][0] @ B[i].T, i, names))

    k = p["condition"]
    fd = p["fdi"]
    val = p["value"]
    present = set(cur)
    expected = set(IDS)
    expected_hid = set()
    if k in ["missing", "unerupted", "extract"]:
        expected.discard(fd)
    if k == "unerupted":
        expected_hid.add(fd)
    topology = present == expected and set(hid) == expected_hid
    untouched = 0.0
    if k == "none":
        by = collections.defaultdict(list)
        for r in p["edits"]:
            by[r["fdi"]].append(r)
        for i, rs in by.items():
            touched.add(i)
            x, y = base[i][0], cur[i][0]
            d = eng.old[fdi_to_class(i)]
            names = list(d["names"])
            off = set(names)
            dx = dims(cur, i) - dims(base, i)
            has_l1 = False
            for r in rs:
                op = r["op"]
                t = r["value"]
                if op in names:
                    add(i, op, dx[names.index(op)], t, 0.1)
                    off.remove(op)
                    has_l1 = True
                elif op in OPS["pose"]:
                    tr, ang = motion(x, y, B[i])
                    if op == "rot_deg":
                        add(i, op, ang, t, 1.0, "deg")
                    else:
                        add(i, op, tr[["dx_mm", "dy_mm", "dz_mm"].index(op)], t, 0.10)
                else:
                    u = T((x @ B[i].T)[None])
                    roi = area(u, op)[0].cpu().numpy()
                    j = point(u, op).item()
                    vec = (y - x) @ B[i].T
                    en = np.sum(vec**2, axis=1)
                    outside = float(en[~roi].sum() / max(en.sum(), 1.0e-12))
                    add(
                        i,
                        op,
                        float(vec[j, 2]),
                        t,
                        0.10,
                        passed=roi.any() and abs(vec[j, 2] - t) <= 0.100001 and outside <= 0.120001,
                    )
                    details[-1]["outside"] = outside
                    if roi.any():
                        fn = min if op.startswith("central") else max
                        diff = fn((y @ B[i].T)[roi, 2]) - fn((x @ B[i].T)[roi, 2])
                        details[-1]["redetect_mae"] = float(abs(diff - t))
            if has_l1:
                std = d["m"].m_std.detach().cpu().numpy()
                u = [abs(float(dx[j])) / float(std[j]) for j, n in enumerate(names) if n in off]
                if u:
                    spills.extend(u)
                    spillmax.append(max(u))
        untouched = max(
            [
                float(np.linalg.norm(cur[i][0] - base[i][0], axis=1).mean())
                for i in base
                if i in cur and i not in touched
            ]
            or [0.0]
        )
    elif k == "missing":
        add(fd, k, len(cur), 27, 0, "state", topology)
    elif k == "unerupted":
        sign = 1 if fd < 30 else -1
        other = sorted(
            [n for n in base if n != fd and (n < 30) == (fd < 30)],
            key=lambda n: np.linalg.norm(base[n][0].mean(0) - base[fd][0].mean(0)),
        )[:2]
        edge = max(np.percentile(sign * cur[n][0][:, 2], 98) for n in other)
        clear = float((sign * hid[fd][0][:, 2]).min() - edge)
        add(fd, k, clear, None, 0, "mm", topology and clear > 0)
    elif k == "extract":
        a, b = cur[fd - 1][0], cur[fd + 1][0]
        u = b.mean(0) - a.mean(0)
        u /= np.linalg.norm(u)
        add(fd, k, (b @ u).min() - (a @ u).max(), val, 0.30)
    elif k == "crowding":
        fds = [13, 12, 11, 21, 22, 23]
        w = [dims(base, i)[0] for i in fds]
        centers = np.array([cur[i][0].mean(0) for i in fds])
        deficit = sum(w) - 0.5 * (w[0] + w[-1]) - np.linalg.norm(np.diff(centers, axis=0), axis=1).sum()
        stagger = np.ptp([float(((cur[i][0] - base[i][0]).mean(0) @ B[i].T)[1]) for i in fds[1:-1]])
        add(0, "stagger", stagger, None, 0, "mm", stagger >= 1.5)
        add(0, "space_deficit", deficit, None, 0, "mm", deficit > 0)
    elif k == "ectopic":
        shift, ang = motion(base[fd][0], cur[fd][0], B[fd])
        add(fd, k, shift[1], val, 0.15)
        add(fd, "rot_deg", ang, p["angle"], 1.0, "deg")
    elif k in ["open", "reverse", "deep"]:
        add(0, k, front(cur)[int(k == "reverse")], val, 0.25)
    mm = [a["err"] for a in details if a["err"] != None and a["unit"] == "mm"]
    deg = [a["err"] for a in details if a["err"] != None and a["unit"] == "deg"]
    leaks = [a["outside"] for a in details if "outside" in a]
    ok = (
        topology
        and bool(details)
        and all(r["ok"] for r in details)
        and max(spillmax or [0]) <= 0.200001
        and untouched <= 0.1
    )
    mean = lambda x: float(np.mean(x)) if x else None
    return dict(
        topology=int(topology),
        details=details,
        mae=mean(mm),
        angular=mean(deg),
        spill=mean(spills),
        max_spill=max(spillmax or [0]) if spills else None,
        outside=mean(leaks),
        untouched=untouched,
        geometric=int(ok),
    )


def materialize(eng, arm, seed, p):
    torch.cuda.synchronize()
    t = time.perf_counter()
    m = eng.run(arm, seed, p)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t) * 1000
    for k in ["base", "out", "hidden"]:
        m[k] = reload_arrays(m[k])
    return m, ms


def evaluate(eng, arm, seed, p, baseaudit):
    m, ms = materialize(eng, arm, seed, p)
    ret = measure(eng, m, p)
    base = m["base"]
    out = m["out"]
    digest = digest_obj(base)
    if digest not in baseaudit:
        baseaudit[digest] = audit(base)
    baseline = baseaudit[digest]
    changed = {fd for fd in out if fd not in base or not np.array_equal(base[fd][0], out[fd][0])}
    active = set(out) - changed
    after = audit(out, changed)
    for n in range(3):
        for item in baseline[n]:
            if item in active if not n else set(map(int, item.split("-"))) <= active:
                after[n].append(item)
    new = [sorted(set(after[i]) - set(baseline[i])) for i in range(3)]
    return dict(
        ret,
        executed=1,
        geom_ms=ms,
        base_hash=digest,
        mesh_hash=digest_obj(out),
        hidden_hash=digest_obj(m["hidden"]),
        teeth=len(out),
        vertices=sum(len(v) for v, f in out.values()),
        faces=sum(len(f) for v, f in out.values()),
        self_n=len(after[0]),
        same_n=len(after[1]),
        opp_n=len(after[2]),
        new_self=len(new[0]),
        new_same=len(new[1]),
        new_opp=len(new[2]),
        defects=after,
        introduced=new,
    )
