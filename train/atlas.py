"""Fit a new L0 atlas from a prepared corpus. Existing atlases are never replaced."""

import argparse
import math
import time
import json
import numpy as np
from pathlib import Path
from arch_model import R_Y180, rot_z
from train.paths import source_root, new_run, crown_file


def fit_l0_arch_atlas(source: Path, output: Path):
    """Fit canonical upper/lower L0 arch & per-tooth pose atlas strictly on TRAIN split."""
    t0 = time.time()
    manifest = json.loads((source / "data" / "corpus_manifest.json").read_text(encoding="utf-8"))
    # Group train crowns by (jaw, pid)
    by_arch = {"upper": {}, "lower": {}}
    for rec in manifest["records"]:
        if rec["split"] != "train":
            continue
        by_arch[rec["jaw"]].setdefault(rec["pid"], []).append(rec)

    atlas = {"version": "L0-arch-atlas-v1", "jaws": {}}
    for jaw in ("upper", "lower"):
        # Collect per-FDI normalized positions & orientations across training arches
        pos_by_fdi = {}
        B_by_fdi = {}
        w66_list, w33_list, depth_list = [], [], []
        arch_samples = 0

        for pid, recs in by_arch[jaw].items():
            # Load lightweight headers for each tooth in arch
            origins = {}
            frames = {}
            for rec in recs:
                d = np.load(crown_file(source, rec["file"]))
                fdi = int(rec["fdi"])
                orig = d["cerv_origin"].astype(np.float64)
                B = d["B"].astype(np.float64)
                if jaw == "upper":
                    orig = orig @ R_Y180
                    B = B @ R_Y180
                origins[fdi] = orig
                frames[fdi] = B

            # Require bilateral incisors & first molars to anchor canonical arch coordinates cleanly
            q_r, q_l = (1, 2) if jaw == "upper" else (4, 3)
            c1r, c1l = q_r * 10 + 1, q_l * 10 + 1
            c3r, c3l = q_r * 10 + 3, q_l * 10 + 3
            c6r, c6l = q_r * 10 + 6, q_l * 10 + 6
            if not all(k in origins for k in (c1r, c1l, c6r, c6l)):
                continue

            # Re-center arch so midline anterior incisor midpoint is at (x=0, y=0) and molar z-plane is z=0!
            inc_mid = 0.5 * (origins[c1r] + origins[c1l])
            m6_mid = 0.5 * (origins[c6r] + origins[c6l])
            # Slight Yaw alignment so 6-6 line is perfectly parallel to X-axis
            vec_66 = origins[c6l][:2] - origins[c6r][:2]
            yaw = math.atan2(vec_66[1], vec_66[0])
            Rz_align = rot_z(-math.degrees(yaw))

            ref = np.array([inc_mid[0], inc_mid[1], 0.5 * (inc_mid[2] + m6_mid[2])], dtype=np.float64)
            w66 = float(np.linalg.norm(origins[c6l][:2] - origins[c6r][:2]))
            depth = float(((m6_mid - ref) @ Rz_align.T)[1])
            if not (34.0 <= w66 <= 65.0 and 18.0 <= depth <= 45.0):
                continue

            w66_list.append(w66)
            depth_list.append(depth)
            if c3r in origins and c3l in origins:
                w33_list.append(float(np.linalg.norm(origins[c3l][:2] - origins[c3r][:2])))

            for fdi, orig in origins.items():
                p = (orig - ref) @ Rz_align.T
                Bf = frames[fdi] @ Rz_align.T
                # Normalize XY by arch scale (w66/2, depth) so arch shape is cleanly decoupled from arch size!
                pos_by_fdi.setdefault(fdi, []).append([p[0] / (0.5 * w66), p[1] / depth, p[2]])
                B_by_fdi.setdefault(fdi, []).append(Bf)
            arch_samples += 1

        # Compute symmetric median normalized anchor & orthogonalized mean frame per FDI
        w66_med = float(np.median(w66_list))
        w33_med = float(np.median(w33_list)) if w33_list else 0.65 * w66_med
        depth_med = float(np.median(depth_list))

        fdi_atlas = {}
        q_r, q_l = (1, 2) if jaw == "upper" else (4, 3)

        # Symmetrize contralateral pairs (e.g., 11 & 21) so canonical default arch is clinically symmetric!
        for pos in range(1, 9):
            fr, fl = q_r * 10 + pos, q_l * 10 + pos
            pts_r = np.array(pos_by_fdi.get(fr, []), dtype=np.float64)
            pts_l = np.array(pos_by_fdi.get(fl, []), dtype=np.float64)
            # Mirror left side x -> -x to pool with right side (where right side has x < 0 in Bite World!)
            pooled = []
            if len(pts_r):
                pooled.append(pts_r)
            if len(pts_l):
                pl = pts_l.copy()
                pl[:, 0] = -pl[:, 0]
                pooled.append(pl)
            if not pooled:
                continue
            med_r = np.median(np.vstack(pooled), axis=0)  # right side (x < 0)
            med_l = med_r.copy()
            med_l[0] = -med_r[0]  # left side (x > 0)

            # Compute clean orthonormal mean frame for right side via SVD polar decomposition
            def mean_frame(B_list, mirror_x=False):
                if not B_list:
                    return np.eye(3)
                Bm = np.mean(B_list, axis=0)
                U, _, Vt = np.linalg.svd(Bm)
                R = U @ Vt
                return R

            B_r_list = B_by_fdi.get(fr, [])
            B_l_list = B_by_fdi.get(fl, [])
            # Mirror left frames across X=0 (multiply right by diag(-1,1,1)) to pool orientation cleanly
            Mx = np.diag([-1.0, 1.0, 1.0])
            B_pool = list(B_r_list) + [b @ Mx for b in B_l_list]
            Br = mean_frame(B_pool)
            Bl = Br @ Mx

            fdi_atlas[str(fr)] = {
                "norm_pos": np.round(med_r, 5).tolist(),
                "B": np.round(Br, 5).tolist(),
                "n_train": int(len(pts_r)),
            }
            fdi_atlas[str(fl)] = {
                "norm_pos": np.round(med_l, 5).tolist(),
                "B": np.round(Bl, 5).tolist(),
                "n_train": int(len(pts_l)),
            }

        atlas["jaws"][jaw] = {
            "n_train_arches": arch_samples,
            "default_w66_mm": round(w66_med, 3),
            "std_w66_mm": round(float(np.std(w66_list)), 3),
            "default_w33_mm": round(w33_med, 3),
            "default_depth_mm": round(depth_med, 3),
            "std_depth_mm": round(float(np.std(depth_list)), 3),
            "teeth": fdi_atlas,
        }
        print(
            f"  [{jaw}] L0 Atlas fitted on {arch_samples} train arches | W66={w66_med:.2f}±{np.std(w66_list):.2f} mm, W33={w33_med:.2f} mm, Depth={depth_med:.2f}±{np.std(depth_list):.2f} mm",
            flush=True,
        )

    out_path = output / "models" / "hd_prior" / "l0_arch_atlas.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf8") as stream:
        json.dump(atlas, stream, indent=2)
    print(f"Saved L0 Arch Atlas to {out_path} in {time.time() - t0:.1f}s", flush=True)
    return atlas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source", help="Optional input from runs/<id>")
    args = parser.parse_args()
    fit_l0_arch_atlas(source_root(args.root, args.source), new_run(args.root, args.run_id))
