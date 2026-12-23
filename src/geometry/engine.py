"""Phase 2 geometry. Keep one Engine per sequential worker."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import json

import numpy as np
import torch

from arch_model import FullDentitionEngine, fdi_to_class, rot_x, rot_y, rot_z
from dentgraph import DentGraphCompiler, apply_dentpatch
from prior.model import compute_measurements_batch
from .mesh import front, pack, translate
from .physical import axis, execute, part_edit, parts
from .tensors import Fine, L, T, npv

FD = tuple(10 * q + j for q in range(1, 5) for j in range(1, 8))
C = tuple(sorted(set(fdi_to_class(x) for x in FD)))


def jaw(fd):
    return "upper" if fd < 30 else "lower"


def joint_ids(candidate, training_ids):
    ids = defaultdict(set)
    for c in C:
        with np.load(candidate / "data/correspondence" / f"{c}.npz") as z:
            ix = np.flatnonzero(z["splits"] == "train")
            for p, n in zip(z["pids"][ix], z["fdis"][ix]):
                ids[str(p)].add(int(n))
    if not ids.keys() <= training_ids:
        raise ValueError(
            "Candidate correspondences contain a non-training ID tagged as train"
        )
    return sorted(p for p, t in ids.items() if t == set(FD))


def pose(jaw, fd, st):
    po = st[jaw]["teeth"].get(str(fd), {}).get("pose", {})
    rot = (
        rot_z(po.get("rot_deg", 0.0))
        @ rot_y(po.get("ang_deg", 0.0))
        @ rot_x(po.get("torque_deg", 0.0))
    )
    t = np.array([po.get(k, 0) for k in ("dx_mm", "dy_mm", "dz_mm")])
    return rot, t


def seat(obj, s):
    ob, oj = front(obj)
    t = np.array([0, s["bite"]["overjet_mm"] - oj, s["bite"]["overbite_mm"] - ob])
    return {fd: translate(tup, t) if fd > 30 else tup for fd, tup in obj.items()}


def make_patch(edits, classes):
    patch = {}
    for e in edits:
        fd = int(e["fdi"])
        op = e["op"]
        val = float(e["value"])
        if fd not in FD or not np.isfinite(val):
            raise ValueError("unsupported tooth or value")
        c = fdi_to_class(fd)
        if op in classes[c]["names"]:
            group = "semantic_delta"
        elif op in parts(c):
            group = "part_deltas"
        elif op in ("dx_mm", "dy_mm", "dz_mm", "rot_deg"):
            group = "pose"
        else:
            raise ValueError(f"unsupported attribute {op} on {fd}")
        entry = (
            patch.setdefault(jaw(fd), {"teeth": {}})["teeth"]
            .setdefault(str(fd), {})
            .setdefault(group, {})
        )
        if op in entry:
            raise ValueError("duplicate edit")
        entry[op] = val
    return patch


def prep(e, c, folder, ids, fine, *, include_pca, training_ids):
    # Each arm reads the same complete individuals and only training codes.
    m = e.priors[c].requires_grad_(False)
    ck = e.ckpts[c]
    k = len(ck["measure_names"])
    with np.load(folder / "data/correspondence" / f"{c}.npz") as z:
        idx = np.where(z["splits"] == "train")[0]
        keys = {
            (str(p), int(f)): i
            for i, (p, f) in enumerate(zip(z["pids"][idx], z["fdis"][idx]))
        }
        if any(p not in training_ids for p, fd in keys):
            raise ValueError(
                f"{c} correspondences contain a non-training ID tagged as train"
            )
        train = T(z["V"][idx])
    ic = T(ck["is_crown"])
    b = m.res_basis_3d().flatten(1)
    A = b @ b.T + 1e-4 * torch.eye(len(b), device=b.device)

    def hdcode(v):
        s = compute_measurements_batch(v, ic, ck["fdi"], ck["measure_names"]) - m.m_mean
        r = torch.linalg.solve(A, b @ (v - m(s)).flatten(1).T).T
        return torch.cat([s, r], 1)

    hd = torch.cat([hdcode(v) for v in train.split(96)])

    def fit(codes):
        subset = {}
        for fd in sorted(set(fd for _, fd in keys)):
            x = codes[L([keys[p, fd] for p in ids])]
            mu = x.mean(0, keepdim=True)
            subset[fd] = (mu, (x - mu) / np.sqrt(len(x) - 1))
        return subset

    data = dict(
        m=m,
        k=k,
        names=list(ck["measure_names"]),
        part_names=list(ck["part_names"]),
        fine=fine,
        hd=fit(hd),
    )
    if include_pca:
        pc = T(ck["pca_Vt20"][:18])
        Z = (train - m.v_mean).flatten(1) @ pc.T
        X = (hd[:, :k] / m.m_std).double()
        z = Z.double()
        J = torch.linalg.lstsq(z, X).solution
        cov = z.T @ z
        response = torch.linalg.solve(J.T @ cov @ J, J.T @ cov)
        if not (response @ J - torch.eye(k, device=X.device)).abs().max() < 1e-5:
            raise ValueError(f"Invalid PCA response for {c}")
        data.update(
            pc=pc,
            delta=response.float(),
            pca=fit(Z),
            proj=m.part_fields.flatten(1) @ pc.T,
        )
    return data


class Cached:
    """A private single-stream replay buffer for a locked 3-step executor."""

    def __init__(self, example, scale):
        self.x = example.contiguous().clone()
        self.scale = scale.to(self.x).contiguous().clone()
        self.k = self.scale.numel()
        self.delta = self.x.new_zeros(len(self.x), self.k)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(2):
                self.y = execute(self.x, self.delta, self.k, self.scale)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph), torch.no_grad():
            self.y = execute(self.x, self.delta, self.k, self.scale)

    @torch.no_grad()
    def __call__(self, x, delta):
        self.x.copy_(x)
        self.delta.copy_(delta)
        self.graph.replay()
        return self.y.clone()


class Engine:
    """28-tooth geometry with independent original, PCA-18, direct and candidate arms.

    root is the research workspace containing splits, models/hd_prior,
    data/correspondence and the matching retrained model directory. Construction
    needs CUDA. Only rows labelled train are used to derive the shape codes.
    """

    @torch.no_grad()
    def __init__(self, root: str | Path | None = None):
        from prior.assets import asset_root, manifest, retrained_folder, verify_candidate

        root = asset_root() if root is None else Path(root)
        verify_candidate(root)
        candidate = root / retrained_folder()
        raw = (root / "splits/patients_v1.json").read_bytes()
        training_ids = set(map(str, json.loads(raw)["splits"]["train"]))
        ids = joint_ids(candidate, training_ids)
        expected = manifest()["validation"]["complete_training_count"]
        if type(expected) is not int or expected <= 1 or len(ids) != expected:
            raise ValueError(
                f"Expected {expected} complete training patients, found {len(ids)}"
            )
        self.n = len(ids)
        self.graphs = {}
        self.old = {}
        self.new = {}
        x = FullDentitionEngine(root / "models/hd_prior", device="cuda")
        y = FullDentitionEngine(candidate / "models/hd_prior", device="cuda")
        for c in C:
            fine = Fine(y.ckpts[c])
            for field in ("f0", "is_crown"):
                if not np.array_equal(x.ckpts[c][field], y.ckpts[c][field]):
                    raise ValueError(f"Mismatched topology for {c}: {field}")
            self.old[c] = prep(
                x, c, root, ids, fine, include_pca=False, training_ids=training_ids
            )
            self.new[c] = prep(
                y, c, candidate, ids, fine, include_pca=True, training_ids=training_ids
            )
        self.g = DentGraphCompiler(
            device="cpu", model_dir=candidate / "models/hd_prior"
        )
        self.frames = {
            fd: np.asarray(
                self.g.atlas["jaws"][jaw(fd)]["teeth"][str(fd)]["B"], dtype=np.float64
            )
            for fd in FD
        }
        # Remove 5-decimal atlas rounding from rigid motion and its inverse.
        for fd, b in self.frames.items():
            u, _, v = np.linalg.svd(b)
            self.frames[fd] = u @ v
        self.faces = {
            fd: np.ascontiguousarray(
                self.new[fdi_to_class(fd)]["fine"].f
                if np.linalg.det(b) > 0
                else self.new[fdi_to_class(fd)]["fine"].f[:, [0, 2, 1]],
                np.int32,
            )
            for fd, b in self.frames.items()
        }

    @torch.no_grad()
    def warmup(self):
        """Optional. Call once per sequential worker before timing; no question inputs."""
        try:
            for c in C:
                if c in self.graphs:
                    continue
                if torch.cuda.mem_get_info()[0] < 768 * 1024**2:
                    break
                d = self.new[c]
                example = d["fine"](d["m"].v_mean[None])
                self.graphs[c] = Cached(example, self.old[c]["m"].m_std)
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            self.graphs.clear()
            torch.cuda.empty_cache()
        return len(self.graphs)

    def _apply(self, state, patch):
        result, _, errors = apply_dentpatch(state, patch, self.g.atlas)
        if errors:
            raise ValueError(str(errors))
        return result

    @lru_cache(maxsize=6)
    def context(self, seed):
        g = np.random.default_rng(seed)
        s = self.g.new_state()
        z = g.uniform(-1.3, 1.3, 3)
        patch = {
            j: dict(
                arch_width_66_delta_mm=float(4 * z[0]),
                arch_depth_delta_mm=float(2.1 * z[1]),
                arch_form=str(g.choice(["square", "ovoid", "tapered"])),
            )
            for j in ("upper", "lower")
        }
        s = self._apply(s, patch)
        return s, T(g.normal(size=(1, self.n)))

    @lru_cache(maxsize=8)
    def origins(self, seed, crowd):
        s, _ = self.context(seed)
        if crowd:
            s = self._apply(s, {"upper": {"arch_width_66_delta_mm": -4.0}})
        r = {}
        for j in ["upper"] if crowd else ["upper", "lower"]:
            spec = {**s[j], "stage": s["stage"]}
            r.update(
                {
                    fd: t["origin"].astype("d")
                    for fd, t in self.g.engine.synthesize_arch(j, spec).items()
                }
            )
        return r

    def decode(self, arm, fd, code, data):
        m = data["m"]
        k = data["k"]
        if arm == "pca18":
            return m.v_mean + (code @ data["pc"]).reshape(1, -1, 3)
        return m(code[:, :k], code[:, k:])

    @lru_cache(maxsize=5)
    def start(self, arm, seed):
        s, w = self.context(seed)
        origin = self.origins(seed, False)
        codes = {}
        rest = {}
        obj = {}
        source = self.old if arm == "original" else self.new
        for fd in FD:
            data = source[fdi_to_class(fd)]
            mu, centered = data["pca" if arm == "pca18" else "hd"][fd]
            code = codes[fd] = mu + w @ centered
            v = self.decode(arm, fd, code, data)
            a = rest[fd] = npv(data["fine"](v)[0])
            obj[fd] = ((a @ self.frames[fd] + origin[fd]).astype("f"), self.faces[fd])
        if arm == "candidate":
            obj = pack(obj)
        return seat(obj, s), rest, codes

    def apply_tooth(self, arm, fd, base, rest, codes, s):
        c = fdi_to_class(fd)
        b = self.frames[fd]
        data = (self.old if arm == "original" else self.new)[c]
        k = data["k"]
        m = data["m"]
        info = s[jaw(fd)]["teeth"].get(str(fd), {})
        q = info.get("semantic_delta", {})
        loc = info.get("part_deltas", {})
        dx = T([[q.get(key, 0.0) for key in data["names"]]])
        a = T(rest[fd][None])
        if arm in ("candidate", "direct"):
            if q:
                if arm == "direct":
                    a = axis(a, dx, k)
                elif c in self.graphs:
                    try:
                        a = self.graphs[c](a, dx)
                    except torch.cuda.OutOfMemoryError:
                        self.graphs.clear()
                        torch.cuda.empty_cache()
                        a = execute(a, dx, k, self.old[c]["m"].m_std)
                else:
                    a = execute(a, dx, k, self.old[c]["m"].m_std)
            for op, amt in sorted(loc.items()):
                a = part_edit(a, op, amt)
        elif q or loc:
            z = codes[fd]
            if arm == "original":
                y = m(z[:, :k] + dx, z[:, k:])
                for op, amt in sorted(loc.items()):
                    y += amt * m.part_fields[data["part_names"].index(op)]
            else:
                code = z + (dx / m.m_std) @ data["delta"]
                for op, amt in sorted(loc.items()):
                    code = code + amt * data["proj"][data["part_names"].index(op)]
                y = self.decode(arm, fd, code, data)
            a = data["fine"](y)
        po = info.get("pose", {})
        r = rot_z(po.get("rot_deg", 0.0))
        delta = np.array([po.get(key, 0.0) for key in ["dx_mm", "dy_mm", "dz_mm"]])
        target = npv(a[0]).astype("d")
        # Rotate around the initial centroid so pure rotation has no translation.
        center = rest[fd].mean(0, dtype="d")
        shift = (target - center) @ r.T + center - rest[fd] + delta
        return ((base[fd][0] + shift @ b).astype("f"), base[fd][1])

    @torch.no_grad()
    def run(self, arm, seed, patch):
        """Apply a canonical patch and return detached base, out and hidden meshes.

        The dictionary also includes per-tooth coordinate frames and condition
        metadata. The same seed selects a shared synthetic starting dentition.
        """
        seed = int(seed)
        if arm not in ("candidate", "direct", "original", "pca18"):
            raise ValueError(arm)
        base, rest, codes = self.start("candidate" if arm == "direct" else arm, seed)
        out = dict(base)
        hidden = {}
        extra = {}
        s, _ = self.context(seed)
        k = patch.get("condition", "none")
        fd = int(patch.get("fdi") or 0)
        v = float(patch.get("value") or 0)
        ang = float(patch.get("angle") or 0)
        if k != "none" and patch.get("edits"):
            raise ValueError("mixed condition and edits")
        if k == "none":
            p = make_patch(patch.get("edits", []), self.new)
            st = self._apply(s, p)
            for j in p:
                for i in p[j]["teeth"]:
                    i = int(i)
                    out[i] = self.apply_tooth(arm, i, base, rest, codes, st)
        elif k in ("missing", "unerupted", "extract"):
            if fd not in base or k == "extract" and fd not in (14, 24):
                raise ValueError("unsupported FDI")
            j = jaw(fd)
            st = self._apply(
                s, {j: {"present_teeth": [i for i in s[j]["present_teeth"] if i != fd]}}
            )
            out = {n: r for n, r in out.items() if n in st[jaw(n)]["present_teeth"]}
            if k == "unerupted":
                group = sorted(
                    s[j]["present_teeth"],
                    key=lambda n: np.linalg.norm(
                        base[n][0].mean(0) - base[fd][0].mean(0)
                    ),
                )
                neighbors = group[1:3]
                sign = 1 if fd < 30 else -1
                edge = max(np.percentile(sign * out[n][0][:, 2], 98) for n in neighbors)
                dz = sign * (edge + 1 - (sign * base[fd][0][:, 2]).min())
                hidden[fd] = translate(base[fd], [0, 0, dz])
                extra.update(neighbors=neighbors, clearance=1.0)
            if k == "extract":
                a, b = (out[n][0] for n in [fd - 1, fd + 1])
                u = b.mean(0) - a.mean(0)
                u /= np.linalg.norm(u)
                curr = float((b @ u).min() - (a @ u).max())
                if arm in ("candidate", "direct"):
                    for i in [fd + 1, fd + 2, fd + 3]:
                        out[i] = translate(out[i], (v - curr) * u)
                else:
                    for n in range(fd - 3, fd):
                        out[n] = translate(out[n], -0.5 * (v - curr) * u)
                    for n in range(fd + 1, fd + 4):
                        out[n] = translate(out[n], 0.5 * (v - curr) * u)
        elif k == "crowding":
            st = self._apply(
                s,
                {
                    "upper": dict(
                        arch_width_66_delta_mm=-4,
                        teeth={
                            str(i): dict(pose=dict(dy_mm=1.4 * sign, rot_deg=12 * sign))
                            for i, sign in [(12, -1), (11, 1), (21, -1), (22, 1)]
                        },
                    )
                },
            )
            origins = self.origins(seed, True)
            for i, o in origins.items():
                r, t = pose("upper", i, st)
                out[i] = (
                    ((rest[i] @ r.T + t) @ self.frames[i] + o).astype("f"),
                    self.faces[i],
                )
            if arm in ("candidate", "direct"):
                out = pack(out, ((1, 2),))
        elif k == "ectopic":
            if fd not in (13, 23):
                raise ValueError("unsupported ectopic FDI")
            st = self._apply(
                s,
                {"upper": {"teeth": {str(fd): {"pose": {"dy_mm": v, "rot_deg": ang}}}}},
            )
            out[fd] = self.apply_tooth(arm, fd, base, rest, codes, st)
        elif k in ("open", "reverse", "deep"):
            st = self._apply(
                s, {"bite": {"overjet_mm" if k == "reverse" else "overbite_mm": v}}
            )
            out = seat(out, st)
        else:
            raise ValueError(k)

        def detached(obj):
            return {n: (a.copy(), b.copy()) for n, (a, b) in obj.items()}

        return dict(
            base=detached(base),
            out=detached(out),
            hidden=detached(hidden),
            frames={n: a.copy() for n, a in self.frames.items()},
            extra=extra,
        )
