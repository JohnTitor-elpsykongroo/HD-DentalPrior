"""Stage 2A.2 (v3): Train & Benchmark HD-DentalPrior (L1+L2+L3) vs Traditional Linear PCA.

Anatomically Sound Semantic Axes:
  - Posterior teeth (premolars & molars: U4..U8, L4..L8): 6 macro axes
      [md_width_mm, bl_thick_mm, crown_height_mm, cervical_taper, buccal_prominence_mm, occlusal_relief_mm]
  - Anterior teeth (incisors & canines: U1..U3, L1..L3): 5 macro axes
      [md_width_mm, bl_thick_mm, crown_height_mm, cervical_taper, buccal_prominence_mm]
    (Anterior teeth have an incisal edge rather than an occlusal fossa, avoiding artificial collinearity
    between occlusal_relief_mm and crown_height_mm; incisal wear & tip shape are handled cleanly by L2 + wear op.)

Mathematical Core:
  1. Orthonormal Smooth Biological Subspace Phi (M=52): top-44 Teeth3DS PCA modes + 8 clinical polynomials.
  2. Exact First-Order Measurement Jacobian A = dM_active/dc|_{c=0} (K x M).
  3. Maximum-Likelihood Biological Right-Inverse:
       W_sem_phys = (A Sigma_c A^T + eps I)^{-1} A Sigma_c  =>  W_sem_phys A^T = I_K
  4. Exact Measurement Nullspace Residual Basis:
       P_null = I - W_sem_phys^T A  =>  A P_null = 0
       W_res = top-(18 - K) SVD(C_train P_null^T)
  5. First-Order Nonlinear Tracking Polish nl_sem(s) across +-2.8 sigma edits to eliminate 2nd-order drift
     while preserving zero triangle flips and real-tooth reconstruction fidelity.
"""
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import torch

from prior.anatomy import extract_anatomical_zones_and_landmarks
from prior.mesh import build_edges_and_laplacian, laplacian_smooth_torch
from prior.model import (
    CLASS_TO_REP_FDI,
    HDDentalPrior,
    active_measure_names,
    compute_measurements_batch,
)
from .paths import new_run, source_root


def build_smooth_shape_basis(V_train: np.ndarray, ic: np.ndarray, n_pca: int = 44):
    """Build orthonormalized smooth biological subspace Phi (M, V, 3) on TRAIN ONLY."""
    v_mean = V_train.mean(axis=0)
    X = (V_train - v_mean[None]).reshape(len(V_train), -1)
    _, S, Vt = np.linalg.svd(X, full_matrices=False)
    k = min(n_pca, len(S))
    pca_modes = Vt[:k].reshape(k, len(v_mean), 3)

    cv = v_mean[ic == 1]
    z_bot, z_top = float(cv[:, 2].min()), float(cv[:, 2].max())
    h = max(z_top - z_bot, 2.0)
    zn = np.clip((v_mean[:, 2] - z_bot) / h, 0.0, 1.0)
    xc = 0.5 * (cv[:, 0].max() + cv[:, 0].min())
    yc = 0.5 * (cv[:, 1].max() + cv[:, 1].min())
    xn = (v_mean[:, 0] - xc) / max(0.5 * np.ptp(cv[:, 0]), 1.0)
    yn = (v_mean[:, 1] - yc) / max(0.5 * np.ptp(cv[:, 1]), 1.0)
    r2 = np.clip(xn * xn + yn * yn, 0.0, 2.0)

    polys = []
    for ax, coord in [(0, xn), (1, yn), (2, zn - 0.5)]:
        g = np.zeros_like(v_mean); g[:, ax] = coord; polys.append(g)
    g = np.zeros_like(v_mean); g[:, 0] = xn * (1.0 - zn); polys.append(g)
    g = np.zeros_like(v_mean); g[:, 1] = np.clip(yn, 0.0, 2.0) * np.sin(math.pi * zn); polys.append(g)
    occ_w = np.clip((zn - 0.45) / 0.55, 0.0, 1.0)
    g = np.zeros_like(v_mean); g[:, 2] = occ_w * (r2 - 0.35); polys.append(g)
    g = np.zeros_like(v_mean); g[:, 2] = np.clip(-yn, 0.0, 2.0) * np.sin(math.pi * zn); polys.append(g)
    g = np.zeros_like(v_mean); g[:, 2] = occ_w; polys.append(g)

    raw_flat = np.vstack([pca_modes.reshape(k, -1), np.stack(polys).reshape(len(polys), -1)]).astype(np.float64)
    Q, _ = np.linalg.qr(raw_flat.T)
    Phi = Q.T.reshape(-1, len(v_mean), 3).astype(np.float32)
    return v_mean.astype(np.float32), Phi, Vt[:20].astype(np.float32), S[:20].astype(np.float32)


def build_biharmonic_part_cage(v_mean: np.ndarray, f0: np.ndarray, ic: np.ndarray, fdi: int):
    names, W_raw, _ = extract_anatomical_zones_and_landmarks(v_mean, ic, fdi)
    _, src, dst, deg = build_edges_and_laplacian(f0, len(v_mean))

    W = W_raw.copy().astype(np.float64)
    for _ in range(18):
        agg = np.zeros_like(W)
        np.add.at(agg, src, W[dst])
        W = 0.55 * W + 0.45 * (agg / deg[:, None])
        W[ic == 0] = 0.0
    W = W / np.maximum(W.max(axis=0, keepdims=True), 1e-6)

    t = v_mean[f0]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    vn = np.zeros_like(v_mean, dtype=np.float64)
    for j in range(3):
        np.add.at(vn, f0[:, j], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)

    part_fields = np.zeros((len(names), len(v_mean), 3), dtype=np.float32)
    for zi, zname in enumerate(names):
        w = W[:, zi:zi + 1]
        if any(k in zname for k in ("cusp", "fossa", "groove", "ridge", "incisal", "slope")):
            part_fields[zi] = w * np.array([[0.0, 0.0, 1.0]])
        elif "cervical" in zname:
            part_fields[zi] = w * np.array([[0.0, 0.0, -1.0]])
        else:
            n_xy = vn.copy()
            n_xy[:, 2] *= 0.25
            n_xy /= np.maximum(np.linalg.norm(n_xy, axis=1, keepdims=True), 1e-6)
            part_fields[zi] = w * n_xy
    return names, W.astype(np.float32), part_fields


def check_flip_rate(v_base: np.ndarray, v_edit: np.ndarray, f0: np.ndarray) -> float:
    n0 = np.cross(v_base[f0[:, 1]] - v_base[f0[:, 0]], v_base[f0[:, 2]] - v_base[f0[:, 0]])
    n1 = np.cross(v_edit[f0[:, 1]] - v_edit[f0[:, 0]], v_edit[f0[:, 2]] - v_edit[f0[:, 0]])
    return float(np.mean(np.sum(n0 * n1, axis=1) <= 0))


def train_and_evaluate_class(cls_name: str, *, source: Path, run: Path, epochs: int = 380):
    t0 = time.time()
    fdi = CLASS_TO_REP_FDI[cls_name]
    m_names = active_measure_names(cls_name)
    K = len(m_names)

    data = np.load(source / "data" / "correspondence" / f"{cls_name}.npz")
    V_all = data["V"].astype(np.float32)
    f0 = data["f0"].astype(np.int32)
    ic_np = data["is_crown"].astype(np.uint8)
    splits = data["splits"]

    V_tr, V_va, V_te = V_all[splits == "train"], V_all[splits == "val"], V_all[splits == "test"]
    print(f"\n=== Training HD-DentalPrior [{cls_name}] (FDI {fdi}, K={K} sem axes) | train={len(V_tr)}, val={len(V_va)}, test={len(V_te)} ===", flush=True)

    device = torch.device("cuda")
    ic_t = torch.tensor(ic_np, device=device, dtype=torch.float32)
    ic_idx = np.flatnonzero(ic_np == 1)

    n_pca_use = min(44, max(16, len(V_tr) - 12))
    v_mean, Phi, pca_Vt20, _ = build_smooth_shape_basis(V_tr, ic_np, n_pca=n_pca_use)
    M = len(Phi)
    part_names, W_part, part_fields = build_biharmonic_part_cage(v_mean, f0, ic_np, fdi)
    _, src, dst, deg = build_edges_and_laplacian(f0, len(v_mean))
    src_t = torch.tensor(src, device=device, dtype=torch.long)
    dst_t = torch.tensor(dst, device=device, dtype=torch.long)
    deg_t = torch.tensor(deg, device=device, dtype=torch.float32)

    with torch.no_grad():
        def get_m(V_arr):
            out = []
            for i in range(0, len(V_arr), 128):
                vb = torch.tensor(V_arr[i:i + 128], device=device)
                out.append(compute_measurements_batch(vb, ic_t, fdi, m_names).cpu().numpy())
            return np.concatenate(out, axis=0)
        M_tr = get_m(V_tr)
        M_te = get_m(V_te)
        m_mean = compute_measurements_batch(torch.tensor(v_mean[None], device=device), ic_t, fdi, m_names)[0].cpu().numpy()
        min_stds = np.array([0.2, 0.2, 0.2, 0.04, 0.15, 0.15], dtype=np.float32)[:K]
        m_std = np.maximum(M_tr.std(axis=0), min_stds)

    # Exact First-Order Jacobian A (K x M)
    Phi_t = torch.tensor(Phi, device=device)
    c0 = torch.zeros((1, M), device=device, requires_grad=True)
    v0_c = torch.tensor(v_mean, device=device).unsqueeze(0) + torch.einsum("bm,mvc->bvc", c0, Phi_t)
    m0_c = compute_measurements_batch(v0_c, ic_t, fdi, m_names)[0]
    A_rows = []
    for k in range(K):
        g = torch.autograd.grad(m0_c[k], c0, retain_graph=(k < K - 1))[0][0]
        A_rows.append(g.detach().cpu().numpy())
    A = np.stack(A_rows, axis=0).astype(np.float64)

    # Covariance-weighted biological right-inverse with conditioning guard
    Phi_flat = Phi.reshape(M, -1).astype(np.float64)
    X_tr = (V_tr - v_mean[None]).reshape(len(V_tr), -1).astype(np.float64)
    C_tr = X_tr @ Phi_flat.T
    Sigma_c = (C_tr.T @ C_tr) / len(C_tr) + 0.02 * np.eye(M)

    # Adaptive tiny ridge if any row is near-singular (guarantees max||W_norm|| stays well-conditioned!)
    ridge = 1e-6
    for _ in range(8):
        ASAt = A @ Sigma_c @ A.T + ridge * np.eye(K)
        W_sem_phys = np.linalg.solve(ASAt, A @ Sigma_c)
        W_sem_norm = (m_std[:, None].astype(np.float64) * W_sem_phys).astype(np.float32)
        if float(np.max(np.linalg.norm(W_sem_norm, axis=1))) <= 55.0:
            break
        ridge *= 5.0

    # Exact nullspace residual basis (n_res = 18 - K so total L1 dim == 18 for fair apples-to-apples vs PCA-18!)
    n_res = 18 - K
    P_null = np.eye(M) - W_sem_phys.T @ A
    C_null = C_tr @ P_null.T
    _, S_null, Vt_null = np.linalg.svd(C_null, full_matrices=False)
    res_std = S_null[:n_res] / math.sqrt(len(C_tr))
    W_res_exact = (Vt_null[:n_res] * res_std[:, None]).astype(np.float32)

    check_I = W_sem_phys @ A.T
    check_zero = W_res_exact.astype(np.float64) @ A.T
    max_w = float(np.max(np.linalg.norm(W_sem_norm, axis=1)))
    print(f"  Closed-form check: ||W_sem A^T - I||_max={np.max(np.abs(check_I - np.eye(K))):.2e} | ||W_res A^T||_max={np.max(np.abs(check_zero)):.2e} | max||W_norm||={max_w:.1f}", flush=True)

    # Baseline Traditional PCA naive semantic slider
    S_tr_norm = ((M_tr - m_mean[None]) / m_std[None]).astype(np.float32)
    Z_pca10_tr = (X_tr @ pca_Vt20[:10].T).astype(np.float32)
    W_pca_sem = np.linalg.solve(S_tr_norm.T @ S_tr_norm + 5.0 * np.eye(K), S_tr_norm.T @ Z_pca10_tr).astype(np.float32)

    # Build Model & First-Order Nonlinear Tracking Polish
    model = HDDentalPrior(v_mean, Phi, m_mean, m_std, part_fields, n_res=n_res).to(device)
    with torch.no_grad():
        model.W_sem.copy_(torch.tensor(W_sem_norm, device=device))
        model.W_res.copy_(torch.tensor(W_res_exact, device=device))
    model.W_sem.requires_grad_(False)
    model.W_res.requires_grad_(False)

    lap_mean = laplacian_smooth_torch(model.v_mean.unsqueeze(0), src_t, dst_t, deg_t)
    opt = torch.optim.Adam(model.nl_sem.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    m_std_t = model.m_std.unsqueeze(0)
    m_mean_t = model.m_mean.unsqueeze(0)

    R_tr_np = (C_null @ Vt_null[:n_res].T / np.maximum(res_std[None], 1e-6)).astype(np.float32)
    R_tr_t = torch.tensor(R_tr_np, device=device)
    V_tr_t = torch.tensor(V_tr, device=device)
    S_tr_delta_t = torch.tensor((M_tr - m_mean[None]).astype(np.float32), device=device)

    B_syn = 108
    for ep in range(epochs):
        s_norm = torch.zeros((B_syn, K), device=device)
        n1 = 72
        ax = torch.arange(n1, device=device) % K
        # Cover wide +-2.8 sigma single-axis edits so even bold clinical edits stay crisp & orthogonal!
        s_norm[torch.arange(n1, device=device), ax] = torch.rand(n1, device=device) * 5.6 - 2.8
        s_norm[n1:] = torch.randn((B_syn - n1, K), device=device).clamp(-2.2, 2.2)

        r_syn = torch.zeros((B_syn, n_res), device=device)
        r_syn[B_syn // 2:] = torch.randn((B_syn - B_syn // 2, n_res), device=device) * 0.65

        s_delta = s_norm * m_std_t
        v_syn = model(s_delta, r_syn)
        m_syn = compute_measurements_batch(v_syn, ic_t, fdi, m_names)
        loss_track = ((m_syn - (m_mean_t + s_delta)) / m_std_t).square().mean()

        idx = torch.randint(0, len(V_tr), (64,), device=device)
        v_real = model(S_tr_delta_t[idx], R_tr_t[idx])
        loss_rec = (v_real[:, ic_idx] - V_tr_t[idx][:, ic_idx]).square().sum(-1).mean()

        lap_syn = laplacian_smooth_torch(v_syn[:24], src_t, dst_t, deg_t)
        loss_smooth = (lap_syn - lap_mean).square().sum(-1).mean()
        nl_reg = (model.nl_sem(3.0 * torch.tanh(s_norm / 3.0))).square().mean()

        loss = 12.0 * loss_track + 1.5 * loss_rec + 0.8 * loss_smooth + 0.01 * nl_reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.nl_sem.parameters(), 1.0)
        opt.step()
        sched.step()
        if ep in (0, 120, 260, epochs - 1):
            print(f"  ep {ep:3d}: track={loss_track.item():.5f} rec={loss_rec.item():.4f} smooth={loss_smooth.item():.5f}", flush=True)

    # Held-Out TEST Evaluation
    model.eval()
    X_te = (V_te - v_mean[None]).reshape(len(V_te), -1)

    def mean_crown_err(V_pred, V_gt):
        return float(np.linalg.norm(V_pred[:, ic_idx] - V_gt[:, ic_idx], axis=-1).mean())

    def p95_crown_err(V_pred, V_gt):
        return float(np.percentile(np.linalg.norm(V_pred[:, ic_idx] - V_gt[:, ic_idx], axis=-1), 95))

    pca_metrics = {}
    for k in (6, 10, 18):
        Vt_k = pca_Vt20[:k]
        V_pca = (v_mean.ravel()[None] + (X_te @ Vt_k.T) @ Vt_k).reshape(len(V_te), len(v_mean), 3)
        pca_metrics[f"pca_{k}"] = {"mean_mm": round(mean_crown_err(V_pca, V_te), 4), "p95_mm": round(p95_crown_err(V_pca, V_te), 4)}

    with torch.no_grad():
        S_te_delta = torch.tensor((M_te - m_mean[None]).astype(np.float32), device=device)
        V_l1_sem = model(S_te_delta, None).cpu().numpy()

        B_res_np = model.res_basis_3d().cpu().numpy().reshape(n_res, -1)
        rem_te = (V_te - V_l1_sem).reshape(len(V_te), -1)
        G_r = B_res_np @ B_res_np.T + 1e-4 * np.eye(n_res, dtype=np.float32)
        R_te_opt = np.linalg.solve(G_r, B_res_np @ rem_te.T).T.astype(np.float32)
        V_l1_full = model(S_te_delta, torch.tensor(R_te_opt, device=device)).cpu().numpy()

        P_flat = part_fields.reshape(len(part_names), -1)
        rem2 = (V_te - V_l1_full).reshape(len(V_te), -1)
        G_p = P_flat @ P_flat.T + 0.5 * np.eye(len(part_names), dtype=np.float32)
        part_opt = np.clip(np.linalg.solve(G_p, P_flat @ rem2.T).T, -1.2, 1.2).astype(np.float32)
        V_l12 = model(S_te_delta, torch.tensor(R_te_opt, device=device), torch.tensor(part_opt, device=device)).cpu().numpy()

        rem3 = torch.tensor(V_te - V_l12, device=device)
        for _ in range(8):
            lap = laplacian_smooth_torch(rem3, src_t, dst_t, deg_t)
            rem3 = rem3 - 0.5 * lap
        V_l123 = (torch.tensor(V_l12, device=device) + 0.85 * rem3).cpu().numpy()

    hd_metrics = {
        f"L1_sem_{K}d": {"mean_mm": round(mean_crown_err(V_l1_sem, V_te), 4), "p95_mm": round(p95_crown_err(V_l1_sem, V_te), 4)},
        "L1_full_18d": {"mean_mm": round(mean_crown_err(V_l1_full, V_te), 4), "p95_mm": round(p95_crown_err(V_l1_full, V_te), 4)},
        "L1_L2_cage": {"mean_mm": round(mean_crown_err(V_l12, V_te), 4), "p95_mm": round(p95_crown_err(V_l12, V_te), 4)},
        "L1_L2_L3": {"mean_mm": round(mean_crown_err(V_l123, V_te), 4), "p95_mm": round(p95_crown_err(V_l123, V_te), 4)},
    }

    # KxK Semantic Orthogonality Matrix (SOM) at +1.0 sigma single-axis commands
    def eval_som(gen_fn):
        som = np.zeros((K, K), dtype=np.float32)
        flips = []
        with torch.no_grad():
            for i in range(K):
                e = np.zeros((1, K), dtype=np.float32)
                e[0, i] = 1.0
                v_ed = gen_fn(e)
                m_ed = compute_measurements_batch(v_ed, ic_t, fdi, m_names)[0].cpu().numpy()
                som[i] = (m_ed - m_mean) / m_std
                flips.append(check_flip_rate(v_mean, v_ed[0].cpu().numpy(), f0))
        diag = np.diag(som)
        off = som - np.diag(diag)
        return {
            "matrix": np.round(som, 3).tolist(),
            "diag_accuracy_mean": round(float(np.mean(np.abs(diag))), 4),
            "diag_error_pct": round(float(np.mean(np.abs(diag - 1.0)) * 100), 2),
            "off_diag_drift_pct": round(float(np.mean(np.abs(off[np.eye(K) == 0])) * 100), 2),
            "max_off_diag_drift_pct": round(float(np.max(np.abs(off[np.eye(K) == 0])) * 100), 2),
            "max_flip_rate": round(float(max(flips)), 5),
        }

    W_pca_sem_t = torch.tensor(W_pca_sem, device=device)
    pca_Vt10_t = torch.tensor(pca_Vt20[:10].reshape(10, len(v_mean), 3), device=device)
    v_mean_t = model.v_mean.unsqueeze(0)

    som_pca = eval_som(lambda e_norm: v_mean_t + torch.einsum("bk,kvc->bvc", torch.tensor(e_norm, device=device) @ W_pca_sem_t, pca_Vt10_t))
    som_hd = eval_som(lambda e_norm: model(torch.tensor(e_norm * m_std[None], device=device), None))

    r_drifts = []
    with torch.no_grad():
        for k in range(n_res):
            rv = torch.zeros((1, n_res), device=device); rv[0, k] = 1.0
            v_r = model(torch.zeros((1, K), device=device), rv)
            m_r = compute_measurements_batch(v_r, ic_t, fdi, m_names)[0].cpu().numpy()
            r_drifts.append(np.abs((m_r - m_mean) / m_std))
    res_nullspace_drift_pct = round(float(np.mean(r_drifts) * 100), 2)

    els_scores = {}
    for zi, zname in enumerate(part_names):
        disp = np.linalg.norm(part_fields[zi], axis=-1)
        in_zone = W_part[:, zi] >= 0.20
        els_scores[zname] = round(float(np.sum(disp[in_zone] ** 2) / max(np.sum(disp ** 2), 1e-12)) * 100, 1)

    save_dir = run / "models" / "hd_prior"
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "cls_name": cls_name, "fdi": fdi, "state_dict": model.state_dict(),
        "f0": f0, "is_crown": ic_np, "part_names": part_names, "W_part": W_part,
        "pca_Vt20": pca_Vt20, "W_pca_sem": W_pca_sem, "measure_names": m_names,
    }, save_dir / f"{cls_name}_hd_prior.pt")

    res = {
        "class": cls_name, "fdi": fdi, "active_measures": m_names,
        "counts": {"train": len(V_tr), "val": len(V_va), "test": len(V_te)},
        "reconstruction_test_mm": {**pca_metrics, **hd_metrics},
        "orthogonality_PCA_slider": som_pca,
        "orthogonality_HD_Prior": som_hd,
        "residual_nullspace_drift_pct": res_nullspace_drift_pct,
        "L2_edit_locality_pct": els_scores,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (save_dir / f"{cls_name}_benchmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"  [{cls_name}] TEST REC (mm): PCA-10={pca_metrics['pca_10']['mean_mm']} | PCA-18={pca_metrics['pca_18']['mean_mm']} | HD-L1(18d)={hd_metrics['L1_full_18d']['mean_mm']} | HD-L1+L2={hd_metrics['L1_L2_cage']['mean_mm']} | HD-L1+L2+L3={hd_metrics['L1_L2_L3']['mean_mm']}", flush=True)
    print(f"  [{cls_name}] ORTHO DRIFT: PCA={som_pca['off_diag_drift_pct']}% (diag_err={som_pca['diag_error_pct']}%)  --->  HD-Prior={som_hd['off_diag_drift_pct']}% (diag_err={som_hd['diag_error_pct']}%, flip={som_hd['max_flip_rate']})", flush=True)
    print(f"  [{cls_name}] RES NULLSPACE DRIFT: {res_nullspace_drift_pct}% | L2 Locality mean: {np.mean(list(els_scores.values())):.1f}%", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description="Train into a new runs/<id> directory.")
    ap.add_argument("--root", type=Path, required=True, help="Workspace containing input assets and runs/")
    ap.add_argument("--source", help="Read from retrained or runs/<id> under root (default: root)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--classes", nargs="+", choices=CLASS_TO_REP_FDI, default=list(CLASS_TO_REP_FDI))
    ap.add_argument("--epochs", type=int, default=380)
    args = ap.parse_args()
    if args.epochs < 1 or len(set(args.classes)) != len(args.classes):
        ap.error("Use positive epochs and distinct classes")
    source = source_root(args.root, args.source)
    for cls in args.classes:
        path = source / "data" / "correspondence" / f"{cls}.npz"
        if not path.is_file() or path.resolve() != path:
            ap.error(f"Missing or redirected input: {path}")

    atlas = source / "models/hd_prior/l0_arch_atlas.json"
    run = new_run(args.root, args.run_id)
    run_info = dict(source=args.source or ".", classes=args.classes, epochs=args.epochs)
    (run / "run.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    if atlas.is_file() and atlas.resolve() == atlas:
        dest = run / "models/hd_prior"
        dest.mkdir(parents=True)
        (dest / atlas.name).write_bytes(atlas.read_bytes())
    all_res = {}
    for cls in args.classes:
        all_res[cls] = train_and_evaluate_class(cls, source=source, run=run, epochs=args.epochs)
    reports = run / "reports"
    reports.mkdir()
    report = reports / "stage2b_full16_benchmark.json"
    report.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"Training complete: {report}", flush=True)


if __name__ == "__main__":
    main()
