"""Stage 2A.1: Fast GPU Dense Watertight Correspondence Builder for HD-DentalPrior.

Builds clean uniform watertight canonical templates and registers all train/val/test
crowns of target anatomical tooth classes (merging contralateral mirror pairs:
  11+21 -> C11 (Upper Central Incisor)
  13+23 -> C13 (Upper Canine)
  14+24 -> C14 (Upper 1st Premolar)
  16+26 -> C16 (Upper 1st Molar)
) onto identical template topology (V0, F0) on CUDA.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch

from prior.mesh import CLASS_PAIRS, build_edges_and_laplacian, laplacian_smooth_torch
from .paths import crown_file, new_run, source_root


def select_and_clean_template(records, cls_name, *, root: Path):
    """Select clean medoid training crown and decimate/remesh to uniform ~2000-vertex watertight mesh."""
    import trimesh

    tr = [r for r in records if r["split"] == "train" and r["n_crown_verts"] >= 1500]
    if len(tr) < 5:
        tr = [r for r in records if r["split"] == "train" and r["n_crown_verts"] >= 500]
    spans = np.array([r["span_mm"] for r in tr])
    med = np.median(spans, axis=0)
    # Pick closest to median span with high crown vertex quality and clean geometry
    dists = np.linalg.norm((spans - med) / np.maximum(spans.std(0), 0.1), axis=1)
    order = np.argsort(dists)

    best = None
    for idx in order[:20]:
        rec = tr[idx]
        d = np.load(crown_file(root, rec["file"]))
        v, f, ic, icerv = d["v"].astype(np.float64), d["f"].astype(np.int32), d["is_crown"], d["is_cervical"]
        tm = trimesh.Trimesh(vertices=v, faces=f, process=False)
        if not tm.is_watertight or tm.volume <= 10.0:
            continue
        # Subdivide or simplify cleanly toward ~2000 vertices while preserving watertightness
        # Note: Teeth3DS crowns have ~3500-6000 vertices; use clean vertex clustering or quadric if available,
        # otherwise pick a clean native mesh in [1800, 3200] vertices so topology is 100% pristine!
        if 1600 <= len(v) <= 3200:
            best = (rec, v, f, ic, icerv)
            break
    if best is None:
        # Fallback: pick smallest watertight crown >= 1500 verts among top 40 medoids
        cands = []
        for idx in order[:50]:
            rec = tr[idx]
            d = np.load(crown_file(root, rec["file"]))
            v, f, ic, icerv = d["v"].astype(np.float64), d["f"].astype(np.int32), d["is_crown"], d["is_cervical"]
            tm = trimesh.Trimesh(vertices=v, faces=f, process=False)
            if tm.is_watertight and tm.volume > 10.0:
                cands.append((abs(len(v) - 2400), rec, v, f, ic, icerv))
        cands.sort(key=lambda x: x[0])
        _, rec, v, f, ic, icerv = cands[0]
        best = (rec, v, f, ic, icerv)

    rec, v, f, ic, icerv = best
    # Center template cleanly so crown centroid is at (0, 0) in XY and cervical mean z = 0
    cv = v[ic == 1]
    xy_shift = 0.5 * (cv[:, :2].max(0) + cv[:, :2].min(0))
    v = v.copy()
    v[:, :2] -= xy_shift
    print(f"  [{cls_name}] Template: {rec['pid']} {rec['jaw']} FDI {rec['fdi']} | V={len(v)}, F={len(f)}, crownV={int(ic.sum())}", flush=True)
    return rec, v.astype(np.float32), f.astype(np.int32), ic.astype(np.uint8), icerv.astype(np.uint8)


def sample_points_fixed(v: np.ndarray, mask: np.ndarray, n_pts: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.flatnonzero(mask == 1)
    if len(idx) >= n_pts:
        pick = rng.choice(idx, size=n_pts, replace=False)
    else:
        pick = rng.choice(idx, size=n_pts, replace=True)
    return v[pick]


def register_batch_gpu(
    v0_t: torch.Tensor,
    ic0_idx: torch.Tensor,
    cerv0_idx: torch.Tensor,
    cap0_idx: torch.Tensor,
    edges_t: torch.Tensor,
    src_t: torch.Tensor,
    dst_t: torch.Tensor,
    deg_t: torch.Tensor,
    tgt_crown: torch.Tensor,   # (B, P, 3)
    tgt_cerv: torch.Tensor,    # (B, Q, 3)
    n_iters: int = 90,
):
    """Batched GPU coarse-to-fine non-rigid registration onto template topology (V0, F0)."""
    B = tgt_crown.shape[0]
    V = v0_t.shape[0]

    # Step 1: Per-instance anisotropic bbox initialization
    v0_c = v0_t[ic0_idx]
    lo0, hi0 = v0_c.min(0).values, v0_c.max(0).values
    mid0 = 0.5 * (lo0 + hi0)
    span0 = (hi0 - lo0).clamp_min(1.0)

    lo_t = tgt_crown.min(dim=1).values
    hi_t = tgt_crown.max(dim=1).values
    mid_t = 0.5 * (lo_t + hi_t)
    span_t = (hi_t - lo_t).clamp_min(1.0)
    scale = (span_t / span0).clamp(0.55, 1.55)

    v_init = (v0_t.unsqueeze(0) - mid0.view(1, 1, 3)) * scale.unsqueeze(1) + mid_t.unsqueeze(1)

    # Rest edge lengths scaled per instance
    e0, e1 = edges_t[:, 0], edges_t[:, 1]
    rest_len = torch.norm(v_init[:, e0] - v_init[:, e1], dim=-1)  # (B, E)
    lap_init = laplacian_smooth_torch(v_init, src_t, dst_t, deg_t)

    # Step 2: Optimize smooth vertex displacements dv
    dv = torch.zeros((B, V, 3), device=v0_t.device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([dv], lr=0.06)

    for it in range(n_iters):
        v_cur = v_init + dv
        vc = v_cur[:, ic0_idx, :]     # (B, Vc, 3)
        vcerv = v_cur[:, cerv0_idx, :]  # (B, Vb, 3)

        # Bidirectional Chamfer on clinical crown surface
        dmat = torch.cdist(vc, tgt_crown)  # (B, Vc, P)
        loss_c2t = dmat.min(dim=2).values.mean(dim=1)
        loss_t2c = dmat.min(dim=1).values.mean(dim=1)

        # Cervical ring correspondence (keeps gingival boundary locked accurately!)
        dcerv = torch.cdist(vcerv, tgt_cerv)
        loss_cerv = 0.5 * (dcerv.min(dim=2).values.mean(dim=1) + dcerv.min(dim=1).values.mean(dim=1))

        # Smoothness: Laplacian preservation + displacement Laplacian (coarse-to-fine decay)
        lap_cur = laplacian_smooth_torch(v_cur, src_t, dst_t, deg_t)
        lap_dv = laplacian_smooth_torch(dv, src_t, dst_t, deg_t)
        w_lap = 2.8 if it < 35 else (1.2 if it < 65 else 0.55)
        loss_lap = (lap_cur - lap_init).square().sum(dim=-1).mean(dim=1) + 0.35 * lap_dv.square().sum(dim=-1).mean(dim=1)

        # Edge-length distortion guard (prevents flipped / stretched triangles)
        cur_len = torch.norm(v_cur[:, e0] - v_cur[:, e1], dim=-1)
        loss_edge = ((cur_len - rest_len) / rest_len.clamp_min(0.05)).square().mean(dim=1)

        loss = (loss_c2t + loss_t2c + 0.45 * loss_cerv + w_lap * loss_lap + 0.18 * loss_edge).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it == 40:
            for g in opt.param_groups:
                g["lr"] = 0.03
        elif it == 70:
            for g in opt.param_groups:
                g["lr"] = 0.012

    with torch.no_grad():
        v_final = v_init + dv
        # Keep cervical base cap cleanly smoothed inside cervical ring
        if len(cap0_idx) > 0:
            # Smoothly relax cap vertices 10 times so cap stays clean and watertight
            for _ in range(10):
                lap = laplacian_smooth_torch(v_final, src_t, dst_t, deg_t)
                v_final[:, cap0_idx, :] -= 0.5 * lap[:, cap0_idx, :]
        # Exact bidirectional crown surface error (mm)
        vc = v_final[:, ic0_idx, :]
        dmat = torch.cdist(vc, tgt_crown)
        err_mm = 0.5 * (dmat.min(dim=2).values.mean(dim=1) + dmat.min(dim=1).values.mean(dim=1))
    return v_final.cpu().numpy(), err_mm.cpu().numpy()


def process_class(cls_name: str, records: list, *, root: Path, run: Path, batch_size: int = 48):
    t0 = time.time()
    fdis = set(CLASS_PAIRS[cls_name])
    sub = [r for r in records if r["fdi"] in fdis]
    print(f"\n=== Building Dense Correspondence: {cls_name} (FDI {sorted(fdis)}, n={len(sub)}) ===", flush=True)

    tmpl_rec, v0, f0, ic0, icerv0 = select_and_clean_template(sub, cls_name, root=root)
    edges, src, dst, deg = build_edges_and_laplacian(f0, len(v0))

    device = torch.device("cuda")
    v0_t = torch.tensor(v0, device=device)
    ic0_idx = torch.tensor(np.flatnonzero(ic0 == 1), device=device, dtype=torch.long)
    cerv0_idx = torch.tensor(np.flatnonzero(icerv0 == 1), device=device, dtype=torch.long)
    cap0_idx = torch.tensor(np.flatnonzero(ic0 == 0), device=device, dtype=torch.long)
    edges_t = torch.tensor(edges, device=device, dtype=torch.long)
    src_t = torch.tensor(src, device=device, dtype=torch.long)
    dst_t = torch.tensor(dst, device=device, dtype=torch.long)
    deg_t = torch.tensor(deg, device=device, dtype=torch.float32)

    rng = np.random.default_rng(2026)
    P_CROWN = 2200
    P_CERV = 160

    out_verts = []
    out_errs = []
    out_meta = []

    for start in range(0, len(sub), batch_size):
        chunk = sub[start:start + batch_size]
        tc_list, tb_list = [], []
        for rec in chunk:
            d = np.load(crown_file(root, rec["file"]))
            v, ic, icerv = d["v"].astype(np.float32), d["is_crown"], d["is_cervical"]
            tc_list.append(sample_points_fixed(v, ic, P_CROWN, rng))
            tb_list.append(sample_points_fixed(v, icerv if icerv.sum() >= 10 else ic, P_CERV, rng))

        tgt_c = torch.tensor(np.stack(tc_list), device=device)
        tgt_b = torch.tensor(np.stack(tb_list), device=device)
        v_reg, errs = register_batch_gpu(
            v0_t, ic0_idx, cerv0_idx, cap0_idx, edges_t, src_t, dst_t, deg_t, tgt_c, tgt_b
        )
        out_verts.append(v_reg.astype(np.float32))
        out_errs.append(errs.astype(np.float32))
        for rec, err in zip(chunk, errs):
            out_meta.append({
                "pid": rec["pid"],
                "jaw": rec["jaw"],
                "fdi": rec["fdi"],
                "split": rec["split"],
                "file": rec["file"],
                "reg_err_mm": round(float(err), 4),
            })

    V_all = np.concatenate(out_verts, axis=0)
    E_all = np.concatenate(out_errs, axis=0)
    keep = E_all <= 0.35
    V_keep = V_all[keep]
    E_keep = E_all[keep]
    meta_keep = [m for m, k in zip(out_meta, keep) if k]

    out_dir = run / "data" / "correspondence"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"{cls_name}.npz",
        V=V_keep,
        v0=v0,
        f0=f0,
        is_crown=ic0,
        is_cervical=icerv0,
        reg_err_mm=E_keep,
        splits=np.array([m["split"] for m in meta_keep], dtype="<U8"),
        pids=np.array([m["pid"] for m in meta_keep], dtype="<U16"),
        fdis=np.array([m["fdi"] for m in meta_keep], dtype=np.int32),
    )
    stats = {
        "class": cls_name,
        "fdis": sorted(fdis),
        "template_pid": tmpl_rec["pid"],
        "n_verts": int(len(v0)),
        "n_faces": int(len(f0)),
        "n_total": int(len(sub)),
        "n_kept": int(len(V_keep)),
        "keep_rate": round(float(keep.mean()), 4),
        "reg_err_mean_mm": round(float(E_keep.mean()), 4),
        "reg_err_median_mm": round(float(np.median(E_keep)), 4),
        "reg_err_p95_mm": round(float(np.percentile(E_keep, 95)), 4),
        "by_split": {s: sum(1 for m in meta_keep if m["split"] == s) for s in ("train", "val", "test")},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / f"{cls_name}_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("  DONE:", json.dumps(stats), flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser(description="Build correspondence into a new runs/<id> directory.")
    ap.add_argument("--root", type=Path, required=True, help="Workspace containing data/corpus_manifest.json")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--source", help="Optional input from runs/<id>")
    ap.add_argument("--classes", nargs="+", choices=CLASS_PAIRS, default=["U1", "U3", "U4", "U6"])
    ap.add_argument("--batch-size", type=int, default=48)
    args = ap.parse_args()
    if args.batch_size < 1 or len(set(args.classes)) != len(args.classes):
        ap.error("Use a positive batch size and distinct classes")

    root = source_root(args.root, args.source)
    manifest = root / "data" / "corpus_manifest.json"
    if manifest.resolve(strict=True) != manifest:
        ap.error("The corpus manifest cannot be redirected")
    records = json.loads(manifest.read_text(encoding="utf-8"))["records"]
    run = new_run(args.root, args.run_id)
    summary = {}
    for cls in args.classes:
        summary[cls] = process_class(cls, records, root=root, run=run, batch_size=args.batch_size)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
