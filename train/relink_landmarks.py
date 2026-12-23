"""Fast exclusive-owner relinking of 3DTeethLand landmarks across the 240 annotated arches.

Fixes cross-tooth neighbor contamination: each expert landmark is assigned EXCLUSIVELY
to its single true owner tooth (the FDI of the nearest tooth vertex in the full arch,
using SciPy cKDTree on all labeled tooth vertices within 1.5 mm).
"""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree

from train.extract_corpus import parse_obj_fast
from train.paths import crown_file


def relink_arch(job):
    pid, jaw, split_name, dataset, output = job
    base = dataset / jaw / pid / f"{pid}_{jaw}"
    lm_path = dataset / "3DTeethLand_landmarks_train" / jaw / pid / f"{pid}_{jaw}__kpt.json"
    if not lm_path.is_file():
        return 0
    v_all, _ = parse_obj_fast(base.with_suffix(".obj"))
    lbl = np.asarray(json.loads(base.with_suffix(".json").read_text("utf-8"))["labels"], dtype=np.int32)
    t_mask = lbl > 0
    tv = v_all[t_mask]
    tl = lbl[t_mask]
    tree = cKDTree(tv)

    objs = json.loads(lm_path.read_text("utf-8")).get("objects", [])
    by_fdi = {}
    for o in objs:
        pt = np.asarray(o["coord"], dtype=np.float64)
        dist, idx = tree.query(pt)
        if dist <= 1.5:
            owner = int(tl[idx])
            by_fdi.setdefault(owner, []).append((o["class"], pt))

    crown_dir = output / "data" / "crowns" / split_name / pid
    updated = 0
    for npz_p in crown_dir.glob(f"{jaw}_*.npz"):
        d = dict(np.load(npz_p))
        fdi = int(d["fdi"])
        B = d["B"].astype(np.float64)
        cerv_origin = d["cerv_origin"].astype(np.float64)
        R_arch = d["R_arch"].astype(np.float64)
        arch_center = d["arch_center"].astype(np.float64)
        lms = []
        for cls_name, pt in by_fdi.get(fdi, []):
            pt_canon = ((pt - arch_center) @ R_arch.T - cerv_origin) @ B.T
            lms.append((cls_name, pt_canon.astype(np.float32).tolist()))
        d["lm_classes"] = np.array([x[0] for x in lms], dtype="<U16")
        d["lm_coords"] = np.array([x[1] for x in lms], dtype=np.float32).reshape(-1, 3)
        np.savez_compressed(npz_p, **d)
        updated += 1
    return updated


def relink(output: Path, dataset: Path):
    t0 = time.time()
    sp = json.loads((output / "splits" / "patients_v1.json").read_text("utf-8"))
    pid_to_split = {p: s for s, ps in sp["splits"].items() for p in ps}
    jobs = [(pid, jaw, pid_to_split[pid], dataset, output) for pid, jaws in sp["landmark_jaws"].items() for jaw in jaws]
    print(f"Relinking exclusive 3DTeethLand landmark ownership on {len(jobs)} arches...", flush=True)
    total = 0
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 8)) as ex:
        for cnt in ex.map(relink_arch, jobs):
            total += cnt
    # Update n_landmarks in manifest
    mp = output / "data" / "corpus_manifest.json"
    m = json.loads(mp.read_text("utf-8"))
    with_lm = 0
    for r in m["records"]:
        if r["pid"] in sp["landmark_jaws"] and r["jaw"] in sp["landmark_jaws"][r["pid"]]:
            d = np.load(crown_file(output, r["file"]))
            r["n_landmarks"] = int(len(d["lm_classes"]))
        if r["n_landmarks"] > 0:
            with_lm += 1
    m["summary"]["with_landmarks"] = with_lm
    mp.write_text(json.dumps(m, separators=(",", ":")), encoding="utf-8")
    print(f"Updated {total} crowns; with_landmarks={with_lm} in {time.time()-t0:.1f}s", flush=True)
