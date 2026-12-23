"""Stage 1.2: Extract canonical, watertight anatomical tooth crowns & arch metrics from Teeth3DS.

Every tooth is aligned into the universal, sign-unambiguous AnatFrame:
  +X = Distal (mesial -> distal along arch)
  +Y = Buccal / Labial (outward from arch interior toward cheek/lip)
  +Z = Occlusal / Incisal (toward biting surface; cervical margin plane z = 0)
  Origin = Centroid of the 3D cervical margin ring (z = 0).

Left-side teeth (Q2, Q3) or negative-determinant frames are reflected so that
+X/+Y/+Z preserve identical anatomical polarity across all 4 quadrants while
maintaining strictly outward triangle winding (positive signed volume).

Each extracted tooth mesh is closed at its cervical margin ring with a tagged
smooth base cap (is_crown=0 vs real clinical crown is_crown=1), guaranteeing
100% watertight, manifold geometry without corrupting the clinical crown surface.
"""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict, deque
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np

import argparse
from prior.assets import manifest as asset_manifest
from train.paths import new_run

FDI_VALID = {10 * q + i for q in (1, 2, 3, 4) for i in range(1, 9)}


def parse_obj_fast(path: Path):
    """Fast OBJ reader returning float32 vertices and int32 triangle faces."""
    vs = []
    fs = []
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                p = line.split()
                vs.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                p = line.split()[1:]
                idx = [int(tok.split("/")[0]) - 1 for tok in p[:3]]
                fs.append(idx)
    return np.asarray(vs, dtype=np.float64), np.asarray(fs, dtype=np.int32)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.zeros_like(v)


def compute_arch_frame(v, lbl, jaw):
    """Compute intrinsic arch frame: +X=patient right, +Y=posterior, +Z=occlusal."""
    gum_mask = lbl == 0
    teeth_mask = lbl > 0
    if teeth_mask.sum() < 500:
        return None, None, {}

    centroids = {}
    for fdi in np.unique(lbl):
        if int(fdi) in FDI_VALID:
            m = lbl == fdi
            if m.sum() >= 80:
                centroids[int(fdi)] = v[m].mean(0)
    if len(centroids) < 6:
        return None, None, {}

    pts = np.array(list(centroids.values()))
    center = pts.mean(0)

    # +Z_arch: normal to tooth-centroid plane, oriented from gingiva -> crown
    _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
    z_axis = unit(vt[2])
    if gum_mask.sum() >= 100:
        gum_vec = v[teeth_mask].mean(0) - v[gum_mask].mean(0)
        if np.dot(z_axis, gum_vec) < 0:
            z_axis = -z_axis
    elif z_axis[2] < 0:
        z_axis = -z_axis

    # +X_arch: patient right (Q1/Q4 minus Q2/Q3)
    right_q = 1 if jaw == "upper" else 4
    left_q = 2 if jaw == "upper" else 3
    r_pts = [c for k, c in centroids.items() if k // 10 == right_q]
    l_pts = [c for k, c in centroids.items() if k // 10 == left_q]
    if not r_pts or not l_pts:
        return None, None, {}
    x_raw = np.mean(r_pts, axis=0) - np.mean(l_pts, axis=0)
    x_axis = unit(x_raw - np.dot(x_raw, z_axis) * z_axis)
    if np.linalg.norm(x_axis) < 0.5:
        return None, None, {}

    # +Y_arch: posterior (molars minus incisors)
    ant_pts = [c for k, c in centroids.items() if k % 10 in (1, 2)]
    post_pts = [c for k, c in centroids.items() if k % 10 in (5, 6, 7)]
    y_axis = unit(np.cross(z_axis, x_axis))
    if ant_pts and post_pts:
        ap_vec = np.mean(post_pts, axis=0) - np.mean(ant_pts, axis=0)
        if np.dot(y_axis, ap_vec) < 0:
            y_axis = -y_axis
            # Re-check right-handedness with x_axis
            x_axis = unit(np.cross(y_axis, z_axis))

    R_arch = np.vstack([x_axis, y_axis, z_axis])  # world -> arch: (p - center) @ R_arch.T

    # Arch-level clinical metrics in arch frame
    arch_c = {k: (c - center) @ R_arch.T for k, c in centroids.items()}
    metrics = {"n_teeth": len(arch_c), "present_fdi": sorted(arch_c.keys())}

    c3_r, c3_l = right_q * 10 + 3, left_q * 10 + 3
    if c3_r in arch_c and c3_l in arch_c:
        metrics["intercanine_width_mm"] = float(np.linalg.norm(arch_c[c3_r][:2] - arch_c[c3_l][:2]))

    c6_r, c6_l = right_q * 10 + 6, left_q * 10 + 6
    if c6_r in arch_c and c6_l in arch_c:
        metrics["intermolar_width_mm"] = float(np.linalg.norm(arch_c[c6_r][:2] - arch_c[c6_l][:2]))
        c1_r, c1_l = right_q * 10 + 1, left_q * 10 + 1
        inc = [arch_c[k][:2] for k in (c1_r, c1_l) if k in arch_c]
        if inc:
            inc_mid = np.mean(inc, axis=0)
            p_r, p_l = arch_c[c6_r][:2], arch_c[c6_l][:2]
            chord = p_l - p_r
            clen = np.linalg.norm(chord)
            if clen > 10.0:
                metrics["arch_depth_mm"] = float(abs(np.cross(chord, inc_mid - p_r)) / clen)

    # Curve of Spee proxy: max vertical concavity from incisor-molar line in YZ plane
    spee_vals = []
    for q in (right_q, left_q):
        seq = [q * 10 + i for i in range(1, 8) if q * 10 + i in arch_c]
        if len(seq) >= 5 and (q * 10 + 1 in arch_c or q * 10 + 2 in arch_c) and (q * 10 + 6 in arch_c or q * 10 + 7 in arch_c):
            a_pt = arch_c[seq[0]]
            b_pt = arch_c[seq[-1]]
            dy = b_pt[1] - a_pt[1]
            if abs(dy) > 15.0:
                diffs = []
                for k in seq[1:-1]:
                    p = arch_c[k]
                    t = (p[1] - a_pt[1]) / dy
                    z_line = a_pt[2] + t * (b_pt[2] - a_pt[2])
                    diffs.append(z_line - p[2])
                if diffs:
                    spee_vals.append(float(max(diffs)))
    if spee_vals:
        metrics["curve_of_spee_mm"] = float(np.mean(spee_vals))

    return R_arch, center, (centroids, arch_c, metrics)


def extract_largest_component(v_all, f_sub):
    """Extract compact (v, f) of largest face-connected component."""
    if len(f_sub) < 50:
        return None, None, None
    uniq, inv = np.unique(f_sub.ravel(), return_inverse=True)
    v = v_all[uniq]
    f = inv.reshape(-1, 3).astype(np.int32)

    # Connected components via vertex adjacency
    adj = defaultdict(list)
    for fi, (a, b, c) in enumerate(f):
        adj[a].append(b); adj[a].append(c)
        adj[b].append(a); adj[b].append(c)
        adj[c].append(a); adj[c].append(b)

    visited = np.zeros(len(v), dtype=bool)
    best_comp = []
    for s in range(len(v)):
        if visited[s]:
            continue
        comp = []
        q = deque([s])
        visited[s] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for nb in adj[u]:
                if not visited[nb]:
                    visited[nb] = True
                    q.append(nb)
        if len(comp) > len(best_comp):
            best_comp = comp

    keep = np.zeros(len(v), dtype=bool)
    keep[best_comp] = True
    f_keep = f[keep[f].all(axis=1)]
    if len(f_keep) < 80:
        return None, None, None
    u2, inv2 = np.unique(f_keep.ravel(), return_inverse=True)
    return v[u2], inv2.reshape(-1, 3).astype(np.int32), uniq[u2]


def find_boundary_loops(f):
    """Return ordered boundary vertex loops (directed along half-edges of single-face edges)."""
    edge_count = defaultdict(int)
    directed = {}
    for a, b, c in f:
        for u, w in ((a, b), (b, c), (c, a)):
            key = (u, w) if u < w else (w, u)
            edge_count[key] += 1
            directed[key] = (u, w)

    nxt = defaultdict(list)
    for key, cnt in edge_count.items():
        if cnt == 1:
            u, w = directed[key]
            nxt[u].append(w)

    visited_edges = set()
    loops = []
    for start, outs in nxt.items():
        for w0 in outs:
            if (start, w0) in visited_edges:
                continue
            loop = [start]
            cur, nx = start, w0
            while True:
                visited_edges.add((cur, nx))
                if nx == start:
                    break
                loop.append(nx)
                cands = [t for t in nxt.get(nx, []) if (nx, t) not in visited_edges]
                if not cands:
                    break
                cur, nx = nx, cands[0]
            if len(loop) >= 3 and nx == start:
                loops.append(loop)
    loops.sort(key=len, reverse=True)
    return loops


def close_mesh_watertight(v, f, main_loop):
    """Close ALL boundary loops cleanly; tag real crown vertices vs cervical cap vertices.

    The largest boundary loop (cervical margin) gets a 2-ring smooth anatomical base
    sloping gently to -0.35 mm at the cervical centroid. Any tiny pinholes elsewhere
    on the scan are fan-closed so the resulting mesh is 100% watertight.
    """
    loops = find_boundary_loops(f)
    if not loops:
        # Already closed
        is_crown = np.ones(len(v), dtype=np.uint8)
        is_cerv = np.zeros(len(v), dtype=np.uint8)
        return v, f, is_crown, is_cerv

    v_list = [v]
    f_list = [f]
    n_orig = len(v)
    is_cerv_idx = set(main_loop)
    offset = n_orig

    for li, loop in enumerate(loops):
        L = len(loop)
        pts = v[loop]
        cen = pts.mean(0)
        if li == 0 and L >= 12:
            # Smooth 2-ring cervical base cap (opposite winding to boundary half-edge (u->w) -> (w, u, inner))
            mid_ring = 0.55 * pts + 0.45 * cen
            mid_ring[:, 2] -= 0.18
            apex = cen.copy()
            apex[2] = min(float(pts[:, 2].min()) - 0.15, float(cen[2]) - 0.35)
            v_list.append(mid_ring)
            v_list.append(apex[None, :])
            mid_start = offset
            apex_idx = offset + L
            offset += L + 1

            cap_f = []
            for i in range(L):
                u = loop[i]
                w = loop[(i + 1) % L]
                mu = mid_start + i
                mw = mid_start + (i + 1) % L
                # Boundary half-edge on existing face is (u -> w), so closing face uses (w -> u)
                cap_f.append([w, u, mu])
                cap_f.append([w, mu, mw])
                cap_f.append([mw, mu, apex_idx])
            f_list.append(np.asarray(cap_f, dtype=np.int32))
        else:
            # Tiny scan pinhole: simple centroid fan
            v_list.append(cen[None, :])
            c_idx = offset
            offset += 1
            fan_f = [[loop[(i + 1) % L], loop[i], c_idx] for i in range(L)]
            f_list.append(np.asarray(fan_f, dtype=np.int32))

    v_out = np.vstack(v_list)
    f_out = np.vstack(f_list)
    is_crown = np.zeros(len(v_out), dtype=np.uint8)
    is_crown[:n_orig] = 1
    is_cerv = np.zeros(len(v_out), dtype=np.uint8)
    if is_cerv_idx:
        is_cerv[list(is_cerv_idx)] = 1

    # Verify outward orientation via signed volume
    t = v_out[f_out]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2]))) / 6.0)
    if signed_vol < 0:
        f_out = f_out[:, [0, 2, 1]]
    return v_out, f_out, is_crown, is_cerv


def compute_tooth_anat_frame(v_tooth, main_loop, fdi, arch_c, R_arch, arch_center):
    """Build universal AnatFrame (+X=Distal, +Y=Buccal, +Z=Occlusal, origin=cervical centroid)."""
    v_arch = (v_tooth - arch_center) @ R_arch.T
    loop_arch = v_arch[main_loop]
    cerv_origin = loop_arch.mean(0)

    # +Z_tooth: blend cervical plane normal (0.65) + arch +Z (0.35) for robust clinical long axis
    _, _, vt = np.linalg.svd(loop_arch - cerv_origin, full_matrices=False)
    n_cerv = unit(vt[2])
    if n_cerv[2] < 0:
        n_cerv = -n_cerv
    z_tooth = unit(0.65 * n_cerv + 0.35 * np.array([0.0, 0.0, 1.0]))

    # +X_tooth (Distal): from mesial neighbor -> distal neighbor along arch
    q, pos = fdi // 10, fdi % 10
    # Also include contralateral central incisor as mesial neighbor for pos==1
    mirror_q = {1: 2, 2: 1, 3: 4, 4: 3}[q]
    mesial_k = (mirror_q * 10 + 1) if pos == 1 else (q * 10 + pos - 1)
    distal_k = q * 10 + pos + 1

    p_self = arch_c[fdi]
    if mesial_k in arch_c and distal_k in arch_c:
        d_raw = arch_c[distal_k] - arch_c[mesial_k]
    elif distal_k in arch_c:
        d_raw = arch_c[distal_k] - p_self
    elif mesial_k in arch_c:
        d_raw = p_self - arch_c[mesial_k]
    else:
        # Fallback to arch tangent
        d_raw = np.array([0.0, 1.0, 0.0]) if pos >= 4 else np.array([1.0 if q in (1, 4) else -1.0, 0.0, 0.0])

    x_tooth = unit(d_raw - np.dot(d_raw, z_tooth) * z_tooth)
    if np.linalg.norm(x_tooth) < 0.5:
        return None

    # +Y_tooth (Buccal/Labial): outward from arch interior center (0, +10, 0) in arch frame
    interior_ref = np.array([0.0, 12.0, p_self[2]])
    out_raw = p_self - interior_ref
    y_cand = unit(np.cross(z_tooth, x_tooth))
    if np.dot(y_cand, out_raw) < 0:
        y_cand = -y_cand
    y_tooth = y_cand

    # Build 3x3 basis [x_tooth; y_tooth; z_tooth] (arch -> AnatFrame)
    B = np.vstack([x_tooth, y_tooth, z_tooth])
    det = float(np.linalg.det(B))
    # Map world -> AnatFrame: (p_arch - cerv_origin) @ B.T
    v_canon = (v_arch - cerv_origin) @ B.T
    return v_canon, B, cerv_origin, det


def process_arch(job):
    import trimesh
    pid, jaw, split_name, has_lm, dataset, output = job
    base = dataset / jaw / pid / f"{pid}_{jaw}"
    obj_path = base.with_suffix(".obj")
    json_path = base.with_suffix(".json")
    if not obj_path.is_file() or not json_path.is_file():
        return {"pid": pid, "jaw": jaw, "error": "missing_file"}

    v_all, f_all = parse_obj_fast(obj_path)
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    lbl = np.asarray(meta["labels"], dtype=np.int32)
    if len(lbl) != len(v_all):
        return {"pid": pid, "jaw": jaw, "error": "label_len_mismatch"}

    R_arch, arch_center, arch_pack = compute_arch_frame(v_all, lbl, jaw)
    if R_arch is None:
        return {"pid": pid, "jaw": jaw, "error": "arch_frame_failed"}
    centroids, arch_c, arch_metrics = arch_pack

    # Load 3DTeethLand expert landmarks with exclusive single-owner assignment
    lm_by_fdi = {}
    if has_lm:
        lm_path = dataset / "3DTeethLand_landmarks_train" / jaw / pid / f"{pid}_{jaw}__kpt.json"
        if lm_path.is_file():
            from scipy.spatial import cKDTree
            lm_objects = json.loads(lm_path.read_text(encoding="utf-8")).get("objects", [])
            t_mask = lbl > 0
            tree = cKDTree(v_all[t_mask])
            tl = lbl[t_mask]
            for obj in lm_objects:
                pt = np.asarray(obj["coord"], dtype=np.float64)
                dist, idx = tree.query(pt)
                if dist <= 1.5:
                    lm_by_fdi.setdefault(int(tl[idx]), []).append((obj["class"], pt))

    # Pre-group faces by FDI (only faces where all 3 vertices share same non-zero FDI)
    fl = lbl[f_all]
    pure = (fl[:, 0] > 0) & (fl[:, 0] == fl[:, 1]) & (fl[:, 1] == fl[:, 2])
    pure_f = f_all[pure]
    pure_l = fl[pure, 0]

    out_dir = output / "data" / "crowns" / split_name / pid
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    rejected = []
    for fdi in sorted(centroids.keys()):
        f_sub = pure_f[pure_l == fdi]
        v_t, f_t, orig_vidx = extract_largest_component(v_all, f_sub)
        if v_t is None or len(v_t) < 150:
            rejected.append((fdi, "too_small"))
            continue

        loops = find_boundary_loops(f_t)
        if not loops or len(loops[0]) < 12:
            rejected.append((fdi, "no_cervical_loop"))
            continue
        main_loop = loops[0]

        res = compute_tooth_anat_frame(v_t, main_loop, fdi, arch_c, R_arch, arch_center)
        if res is None:
            rejected.append((fdi, "frame_failed"))
            continue
        v_canon, B, cerv_origin, det = res

        # Flip triangle winding if B is a reflection (det < 0) before closing
        f_canon = f_t[:, [0, 2, 1]].copy() if det < 0 else f_t.copy()
        v_closed, f_closed, is_crown, is_cerv = close_mesh_watertight(v_canon, f_canon, main_loop)

        # Sanity bounds on clinical crown dimensions
        crown_v = v_closed[is_crown == 1]
        spans = np.ptp(crown_v, axis=0)
        if np.min(spans) < 2.5 or np.max(spans) > 18.5 or crown_v[:, 2].max() < 2.2:
            rejected.append((fdi, f"bad_span_{spans.round(1).tolist()}"))
            continue

        # Watertightness & volume check
        tm = trimesh.Trimesh(vertices=v_closed, faces=f_closed, process=False)
        watertight = bool(tm.is_watertight)
        vol = float(tm.volume)
        if not watertight or vol <= 5.0:
            rejected.append((fdi, f"non_watertight_or_vol_{vol:.1f}"))
            continue

        # Attach exclusive expert landmarks belonging to this tooth
        tooth_lms = []
        for lcls, pt in lm_by_fdi.get(fdi, []):
            pt_canon = ((pt - arch_center) @ R_arch.T - cerv_origin) @ B.T
            tooth_lms.append((lcls, pt_canon.astype(np.float32).tolist()))

        # Save compact float32 npz
        save_path = out_dir / f"{jaw}_{fdi}.npz"
        np.savez_compressed(
            save_path,
            v=v_closed.astype(np.float32),
            f=f_closed.astype(np.int32),
            is_crown=is_crown,
            is_cervical=is_cerv,
            B=B.astype(np.float32),
            cerv_origin=cerv_origin.astype(np.float32),
            R_arch=R_arch.astype(np.float32),
            arch_center=arch_center.astype(np.float32),
            det=np.float32(det),
            fdi=np.int32(fdi),
            lm_classes=np.array([x[0] for x in tooth_lms], dtype="<U16"),
            lm_coords=np.array([x[1] for x in tooth_lms], dtype=np.float32).reshape(-1, 3),
        )
        records.append({
            "pid": pid,
            "jaw": jaw,
            "split": split_name,
            "fdi": int(fdi),
            "file": str(save_path.relative_to(output)),
            "n_verts": int(len(v_closed)),
            "n_crown_verts": int(is_crown.sum()),
            "n_faces": int(len(f_closed)),
            "watertight": watertight,
            "volume_mm3": round(vol, 2),
            "span_mm": [round(float(x), 3) for x in spans],
            "z_max_mm": round(float(crown_v[:, 2].max()), 3),
            "n_landmarks": len(tooth_lms),
            "reflected": det < 0,
        })

    return {
        "pid": pid,
        "jaw": jaw,
        "split": split_name,
        "arch_metrics": arch_metrics,
        "records": records,
        "rejected": rejected,
    }


def main():
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Extract and relink into a fresh run")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    dataset = args.dataset.resolve(strict=True)
    split = "splits/patients_v1.json"
    raw = (args.root / split).read_bytes()
    if hashlib.sha256(raw).hexdigest() != asset_manifest()["sha256"]["default"][split]:
        raise ValueError("Patient split does not match the frozen cohort")
    sp_data = json.loads(raw)
    output = new_run(args.root, args.run_id)
    (output / "splits").mkdir()
    (output / split).write_bytes(raw)
    (output / "data").mkdir()
    lm_jaws = sp_data["landmark_jaws"]

    jobs = []
    for split_name, pids in sp_data["splits"].items():
        for pid in pids:
            for jaw in ("upper", "lower"):
                has_lm = jaw in lm_jaws.get(pid, [])
                jobs.append((pid, jaw, split_name, has_lm, dataset, output))

    print(f"Starting Teeth3DS canonical watertight extraction: {len(jobs)} arches...", flush=True)
    all_records = []
    arch_summaries = []
    errors = []
    rejected_total = 0

    workers = min(14, max(4, (os.cpu_count() or 8) - 2))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(process_arch, jobs, chunksize=4), 1):
            if "error" in res:
                errors.append(res)
            else:
                all_records.extend(res["records"])
                rejected_total += len(res["rejected"])
                arch_summaries.append({
                    "pid": res["pid"],
                    "jaw": res["jaw"],
                    "split": res["split"],
                    "n_extracted": len(res["records"]),
                    "n_rejected": len(res["rejected"]),
                    **res["arch_metrics"],
                })
            if i % 150 == 0 or i == len(jobs):
                print(
                    f"  [{i}/{len(jobs)}] extracted={len(all_records)} crowns, "
                    f"rejected={rejected_total}, errors={len(errors)}, elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    corpus_meta = {
        "version": "stage1-corpus-v1",
        "total_arches_attempted": len(jobs),
        "total_arches_ok": len(arch_summaries),
        "total_errors": len(errors),
        "total_crowns": len(all_records),
        "total_rejected": rejected_total,
        "watertight_rate": sum(1 for r in all_records if r["watertight"]) / max(1, len(all_records)),
        "by_split": {
            s: sum(1 for r in all_records if r["split"] == s) for s in ("train", "val", "test")
        },
        "with_landmarks": sum(1 for r in all_records if r["n_landmarks"] > 0),
        "elapsed_sec": round(time.time() - t0, 1),
    }

    (output / "data" / "corpus_manifest.json").write_text(
        json.dumps({"summary": corpus_meta, "records": all_records}, separators=(",", ":")),
        encoding="utf-8",
    )
    (output / "data" / "arch_stats.json").write_text(
        json.dumps({"summary": corpus_meta, "arches": arch_summaries, "errors": errors}, indent=1),
        encoding="utf-8",
    )
    if errors:
        raise RuntimeError(f"{len(errors)} extraction failures. Review arch_stats.json before reuse.")
    from train.relink_landmarks import relink
    relink(output, dataset)
    print(f"Corpus written to {output}", flush=True)


if __name__ == "__main__":
    main()
