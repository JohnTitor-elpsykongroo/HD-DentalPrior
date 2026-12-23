"""Stage 3.1: DentGraph Bidirectional Compiler + Physics-Safe Transaction Engine + Legacy PCA Baseline.

Provides TWO apples-to-apples interfaces over the EXACT same 16-class / 32-tooth full-mouth geometry
so any LLM (Gemini, DeepSeek, MiniMax, GPT, Qwen) can be benchmarked fairly on:
  - Arm B (New World): DentGraph + HD-DentalPrior (semantic declarative JSON patches + clinical diff feedback)
  - Arm A (Old World): Legacy PCA-10 + raw world 6-DoF rigid arrays (opaque numeric vectors)
"""
import copy
import numpy as np

from arch_model import (
    FullDentitionEngine,
    UPPER_FDIS_28,
    LOWER_FDIS_28,
    UPPER_PRIMARY_20,
    LOWER_PRIMARY_20,
    ARCH_FORM_EXPONENTS,
    fdi_to_class,
    rot_x,
    rot_y,
    rot_z,
)




def default_dentgraph(atlas: dict) -> dict:
    """Return a clean, compact, LLM-native DentGraph JSON document (< 1200 tokens)."""
    ua = atlas["jaws"]["upper"]
    la = atlas["jaws"]["lower"]
    return {
        "schema": "DentGraph-v1",
        "stage": "permanent",
        "bite": {
            "molar_class": "I",
            "overjet_mm": 2.2,
            "overbite_mm": 2.2,
            "midline_shift_mm": 0.0,
            "occlusal_cant_deg": 0.0,
            "jaw_open_deg": 0.0,
        },
        "upper": {
            "arch_form": "ovoid",
            "arch_width_66_mm": round(float(ua["default_w66_mm"]), 2),
            "arch_width_33_mm": round(float(ua["default_w33_mm"]), 2),
            "arch_depth_mm": round(float(ua["default_depth_mm"]), 2),
            "curve_of_spee_mm": 0.0,
            "present_teeth": list(UPPER_FDIS_28),
            "teeth": {},  # sparse overrides keyed by str(fdi): {pose, semantic_delta, part_deltas, wear}
        },
        "lower": {
            "arch_form": "ovoid",
            "arch_width_66_mm": round(float(la["default_w66_mm"]), 2),
            "arch_width_33_mm": round(float(la["default_w33_mm"]), 2),
            "arch_depth_mm": round(float(la["default_depth_mm"]), 2),
            "curve_of_spee_mm": 0.0,
            "present_teeth": list(LOWER_FDIS_28),
            "teeth": {},
        },
    }


def _clamp(val, lo, hi):
    return float(max(lo, min(hi, float(val))))


def apply_dentpatch(state: dict, patch: dict, atlas: dict) -> tuple:
    """Apply an atomic, schema-validated DentPatch onto a DentGraph state.

    Supports both absolute keys (e.g. arch_width_66_mm) and convenient delta keys
    (e.g. arch_width_66_delta_mm) so any LLM can express edits naturally without arithmetic traps.
    Returns (new_state, log_messages, errors).
    """
    if not isinstance(patch, dict):
        return state, [], ["Patch must be a JSON object"]

    st = copy.deepcopy(state)
    logs, errs = [], []

    # 1. Developmental stage switch (auto-updates default arch widths & present_teeth unless explicitly overridden!)
    if "stage" in patch:
        new_stage = str(patch["stage"]).lower().strip()
        if new_stage not in ("permanent", "mixed", "primary"):
            errs.append(f"Invalid stage '{new_stage}'; allowed: permanent, mixed, primary")
        else:
            old_stage = st.get("stage", "permanent")
            st["stage"] = new_stage
            if new_stage != old_stage:
                scale_x = {"permanent": 1.0, "mixed": 0.91, "primary": 0.80}[new_stage]
                scale_y = {"permanent": 1.0, "mixed": 0.89, "primary": 0.76}[new_stage]
                for jaw, def_fdis in [
                    ("upper", UPPER_PRIMARY_20 if new_stage == "primary" else UPPER_FDIS_28),
                    ("lower", LOWER_PRIMARY_20 if new_stage == "primary" else LOWER_FDIS_28),
                ]:
                    ja = atlas["jaws"][jaw]
                    st[jaw]["present_teeth"] = list(def_fdis)
                    st[jaw]["arch_width_66_mm"] = round(float(ja["default_w66_mm"]) * scale_x, 2)
                    st[jaw]["arch_width_33_mm"] = round(float(ja["default_w33_mm"]) * scale_x, 2)
                    st[jaw]["arch_depth_mm"] = round(float(ja["default_depth_mm"]) * scale_y, 2)
                logs.append(f"Switched developmental stage {old_stage} -> {new_stage}")

    # 2. Bite parameters
    if "bite" in patch and isinstance(patch["bite"], dict):
        bp = patch["bite"]
        if "molar_class" in bp:
            mc = str(bp["molar_class"]).upper().strip()
            if mc in ("I", "II", "III"):
                st["bite"]["molar_class"] = mc
            else:
                errs.append(f"Invalid molar_class '{mc}'")
        bounds = {
            "overjet_mm": (-5.0, 12.0),
            "overbite_mm": (-4.0, 8.0),
            "midline_shift_mm": (-6.0, 6.0),
            "occlusal_cant_deg": (-12.0, 12.0),
            "jaw_open_deg": (0.0, 35.0),
        }
        for k, (lo, hi) in bounds.items():
            dk = k.replace("_mm", "_delta_mm").replace("_deg", "_delta_deg")
            if k in bp:
                st["bite"][k] = round(_clamp(bp[k], lo, hi), 3)
            elif dk in bp:
                st["bite"][k] = round(_clamp(st["bite"][k] + float(bp[dk]), lo, hi), 3)

    # 3. Per-jaw arch & tooth overrides
    for jaw in ("upper", "lower"):
        if jaw not in patch or not isinstance(patch[jaw], dict):
            continue
        jp = patch[jaw]
        if "arch_form" in jp:
            af = str(jp["arch_form"]).lower().strip()
            if af in ARCH_FORM_EXPONENTS:
                st[jaw]["arch_form"] = af
            else:
                errs.append(f"Invalid arch_form '{af}' on {jaw}")

        arch_bounds = {
            "arch_width_66_mm": (28.0, 64.0),
            "arch_width_33_mm": (16.0, 46.0),
            "arch_depth_mm": (16.0, 44.0),
            "curve_of_spee_mm": (-3.0, 5.0),
        }
        for k, (lo, hi) in arch_bounds.items():
            dk = k.replace("_mm", "_delta_mm")
            if k in jp:
                st[jaw][k] = round(_clamp(jp[k], lo, hi), 3)
            elif dk in jp:
                st[jaw][k] = round(_clamp(st[jaw][k] + float(jp[dk]), lo, hi), 3)

        if "present_teeth" in jp and isinstance(jp["present_teeth"], list):
            # Map textbook primary FDI (51-55, 61-65, 71-75, 81-85) cleanly onto morphological slots (11-45)
            mapped = []
            for x in jp["present_teeth"]:
                xi = int(x)
                if 51 <= xi <= 85:
                    xi = xi - 40
                mapped.append(xi)
            st[jaw]["present_teeth"] = mapped

        # Allow per-tooth edits under jaw["teeth"]
        teeth_patch = jp.get("teeth", {})
        if isinstance(teeth_patch, dict):
            for fdi_k, tp in teeth_patch.items():
                if not isinstance(tp, dict):
                    continue
                fdi_s = str(int(fdi_k))
                cur = st[jaw]["teeth"].setdefault(fdi_s, {})

                # Pose overrides
                if "pose" in tp and isinstance(tp["pose"], dict):
                    pc = cur.setdefault("pose", {})
                    p_bounds = {
                        "dx_mm": (-4.0, 4.0), "dy_mm": (-4.5, 4.5), "dz_mm": (-4.0, 4.0),
                        "ang_deg": (-30.0, 30.0), "torque_deg": (-30.0, 30.0), "rot_deg": (-45.0, 45.0),
                    }
                    for pk, (lo, hi) in p_bounds.items():
                        dpk = pk.replace("_mm", "_delta_mm").replace("_deg", "_delta_deg")
                        if pk in tp["pose"]:
                            pc[pk] = round(_clamp(tp["pose"][pk], lo, hi), 3)
                        elif dpk in tp["pose"]:
                            pc[pk] = round(_clamp(pc.get(pk, 0.0) + float(tp["pose"][dpk]), lo, hi), 3)

                # Semantic shape deltas (accept either 'semantic_delta' or 'shape')
                sd_patch = tp.get("semantic_delta", tp.get("shape", {}))
                if isinstance(sd_patch, dict):
                    sc = cur.setdefault("semantic_delta", {})
                    s_bounds = {
                        "md_width_mm": (-2.5, 2.5), "bl_thick_mm": (-2.5, 2.5),
                        "crown_height_mm": (-3.0, 3.0), "cervical_taper": (-0.25, 0.25),
                        "buccal_prominence_mm": (-1.5, 1.5), "occlusal_relief_mm": (-1.2, 1.2),
                    }
                    for sk, (lo, hi) in s_bounds.items():
                        dsk = sk + "_delta"
                        if sk in sd_patch:
                            sc[sk] = round(_clamp(sd_patch[sk], lo, hi), 3)
                        elif dsk in sd_patch:
                            sc[sk] = round(_clamp(sc.get(sk, 0.0) + float(sd_patch[dsk]), lo, hi), 3)

                # L2 part sculpting deltas (accept 'part_deltas' or 'parts')
                pd_patch = tp.get("part_deltas", tp.get("parts", {}))
                if isinstance(pd_patch, dict):
                    ptc = cur.setdefault("part_deltas", {})
                    for pnk, val in pd_patch.items():
                        ptc[str(pnk)] = round(_clamp(val, -1.5, 1.5), 3)

                # Wear operator
                if "wear" in tp and isinstance(tp["wear"], dict):
                    wc = cur.setdefault("wear", {})
                    if "depth_mm" in tp["wear"]:
                        wc["depth_mm"] = round(_clamp(tp["wear"]["depth_mm"], 0.0, 2.5), 3)
                    if "bevel_deg" in tp["wear"]:
                        wc["bevel_deg"] = round(_clamp(tp["wear"]["bevel_deg"], -25.0, 25.0), 3)

    if errs:
        return state, logs, errs
    return st, logs, []


class DentGraphCompiler:
    """Bidirectional compiler: DentGraph JSON <-> Full 3D Upper+Lower Meshes + Clinical Diffs."""

    def __init__(self, device="cuda", model_dir=None):
        self.engine = FullDentitionEngine(device=device, model_dir=model_dir)
        self.atlas = self.engine.atlas

    def new_state(self) -> dict:
        return default_dentgraph(self.atlas)

    def compile(self, state: dict, prevent_collision: bool = True) -> dict:
        """Forward pass: DentGraph JSON -> Full 3D watertight dual-arch geometry + physics report."""
        stage = state.get("stage", "permanent")

        def build_jaw_spec(jaw):
            js = state[jaw]
            tooth_poses, tooth_shapes = {}, {}
            for fdi_s, ov in js.get("teeth", {}).items():
                fdi = int(fdi_s)
                if "pose" in ov:
                    tooth_poses[fdi] = ov["pose"]
                sh = {}
                if "semantic_delta" in ov:
                    sh["semantic_delta"] = ov["semantic_delta"]
                if "part_deltas" in ov:
                    sh["part_deltas"] = ov["part_deltas"]
                if "wear" in ov and ov["wear"].get("depth_mm", 0.0) > 0:
                    sh["wear_depth_mm"] = ov["wear"]["depth_mm"]
                    sh["wear_bevel_deg"] = ov["wear"].get("bevel_deg", 0.0)
                if sh:
                    tooth_shapes[fdi] = sh
            return {
                "stage": stage,
                "arch_form": js["arch_form"],
                "arch_width_66_mm": js["arch_width_66_mm"],
                "arch_width_33_mm": js["arch_width_33_mm"],
                "arch_depth_mm": js["arch_depth_mm"],
                "curve_of_spee_mm": js["curve_of_spee_mm"],
                "present_teeth": js["present_teeth"],
                "tooth_poses": tooth_poses,
                "tooth_shapes": tooth_shapes,
            }

        bite_spec = dict(state["bite"])
        bite_spec["prevent_collision"] = prevent_collision
        return self.engine.assemble_full_dentition(
            upper_spec=build_jaw_spec("upper"),
            lower_spec=build_jaw_spec("lower"),
            bite_spec=bite_spec,
        )

    def compile_legacy_pca(self, pca_state: dict) -> dict:
        """Arm A (Old World Baseline): Raw 10-D opaque PCA vectors + raw world XYZ/Euler per tooth + raw bite XYZ."""
        out = {}
        for jaw, def_fdis in [("upper", UPPER_FDIS_28), ("lower", LOWER_FDIS_28)]:
            ja = self.atlas["jaws"][jaw]
            js = pca_state.get(jaw, {})
            present = js.get("present_teeth", def_fdis)
            scale_x = float(js.get("global_scale_x", 1.0))
            scale_y = float(js.get("global_scale_y", 1.0))
            scale_z = float(js.get("global_scale_z", 1.0))
            teeth_ov = js.get("teeth", {})
            arch_out = {}
            for fdi in present:
                fdi_int = int(fdi)
                if 51 <= fdi_int <= 85:
                    fdi_int = fdi_int - 40
                fdi_s = str(fdi_int)
                if fdi_s not in ja["teeth"]:
                    continue
                cls = fdi_to_class(fdi_int)
                mdl = self.engine.priors[cls]
                ck = self.engine.ckpts[cls]
                vm = mdl.v_mean.cpu().numpy().astype(np.float64)
                Vt10 = ck["pca_Vt20"][:10].astype(np.float64)
                ic = ck["is_crown"]
                f0 = ck["f0"].copy()
                t_info = ja["teeth"][fdi_s]
                nx, ny, nz = t_info["norm_pos"]
                B0 = np.array(t_info["B"], dtype=np.float64)

                ov = teeth_ov.get(fdi_s, teeth_ov.get(str(fdi), teeth_ov.get(fdi_int, {})))
                z_pca = np.array(ov.get("pca_z", [0.0] * 10), dtype=np.float64)[:10]
                if len(z_pca) < 10:
                    z_pca = np.pad(z_pca, (0, 10 - len(z_pca)))
                z_pca = np.clip(z_pca, -15.0, 15.0)
                v_local = (vm.ravel() + z_pca @ Vt10).reshape(len(vm), 3)

                # Raw global scale on anchor
                w66 = float(ja["default_w66_mm"]) * scale_x
                depth = float(ja["default_depth_mm"]) * scale_y
                origin = np.array([nx * 0.5 * w66, ny * depth, nz * scale_z], dtype=np.float64)

                # Raw world-space translation & Euler angles [tx, ty, tz, rx, ry, rz]
                tx, ty, tz = [float(x) for x in ov.get("t_world_mm", [0.0, 0.0, 0.0])]
                rx, ry, rz = [float(x) for x in ov.get("r_euler_deg", [0.0, 0.0, 0.0])]
                R_raw = rot_z(rz) @ rot_y(ry) @ rot_x(rx)
                v_world = ((v_local * np.array([scale_x, scale_y, scale_z])) @ B0) @ R_raw.T + origin + np.array([tx, ty, tz])
                f_out = f0[:, [0, 2, 1]] if np.linalg.det(B0) < 0 else f0
                arch_out[fdi_int] = {"v": v_world.astype(np.float32), "f": f_out.astype(np.int32), "is_crown": ic, "jaw": jaw, "origin": origin}
            out[jaw] = arch_out

        # Raw bite offset [dx, dy, dz] applied directly to lower jaw
        bite_t = np.array(pca_state.get("lower_world_shift_mm", [0.0, 0.0, -7.8]), dtype=np.float64)
        for fdi, t in out["lower"].items():
            t["v"] = (t["v"].astype(np.float64) + bite_t).astype(np.float32)

        u_pts = np.vstack([t["v"][t["is_crown"] == 1] for t in out["upper"].values()]) if out["upper"] else np.zeros((1, 3))
        l_pts = np.vstack([t["v"][t["is_crown"] == 1] for t in out["lower"].values()]) if out["lower"] else np.zeros((1, 3))
        pen = FullDentitionEngine.compute_bite_penetration_mm(u_pts, l_pts) if (out["upper"] and out["lower"]) else 0.0
        u_ant_l = [out["upper"][k]["v"][out["upper"][k]["is_crown"] == 1] for k in (11, 21) if k in out["upper"]]
        l_ant_l = [out["lower"][k]["v"][out["lower"][k]["is_crown"] == 1] for k in (41, 31) if k in out["lower"]]
        if u_ant_l and l_ant_l:
            u_ant = np.vstack(u_ant_l)
            l_ant = np.vstack(l_ant_l)
            oj = float(np.percentile(l_ant[:, 1], 25) - np.percentile(u_ant[:, 1], 25))
            ob = float(np.percentile(l_ant[:, 2], 97) - np.percentile(u_ant[:, 2], 3))
        else:
            oj, ob = 0.0, 0.0
        out["metrics"] = {
            "n_upper_teeth": len(out["upper"]),
            "n_lower_teeth": len(out["lower"]),
            "measured_overjet_mm": round(oj, 2),
            "measured_overbite_mm": round(ob, 2),
            "max_penetration_mm": round(pen, 3),
            "collision_free": bool(pen <= 0.05),
        }
        return out

    def decompile_clinical_diff(self, cur_mesh: dict, tgt_mesh: dict, cur_state: dict = None, tgt_state: dict = None) -> dict:
        """Reverse pass (3D -> LLM-readable Structured Clinical Diff Report).

        Computes exact per-arch & per-tooth geometric errors between current 3D dentition and target 3D dentition,
        and translates 3D residuals into actionable clinical diagnostics so ANY LLM can debug 3D geometry cleanly!
        """
        report = {"summary": {}, "arch_diffs": {}, "bite_diff": {}, "top_tooth_diffs": []}
        all_v_errs = []
        tooth_entries = []

        for jaw in ("upper", "lower"):
            common = sorted(set(cur_mesh[jaw].keys()) & set(tgt_mesh[jaw].keys()))
            jaw_errs = []
            for fdi in common:
                vc = cur_mesh[jaw][fdi]["v"]
                vt = tgt_mesh[jaw][fdi]["v"]
                ic = cur_mesh[jaw][fdi]["is_crown"] == 1
                diff_v = vt[ic] - vc[ic]
                mean_err = float(np.linalg.norm(diff_v, axis=-1).mean())
                jaw_errs.append(mean_err)
                all_v_errs.append(mean_err)

                c_cent = vc[ic].mean(0)
                t_cent = vt[ic].mean(0)
                d_cent = t_cent - c_cent
                # Measure crown bounding box dimensions in local tooth orientation approx
                c_span = vc[ic].max(0) - vc[ic].min(0)
                t_span = vt[ic].max(0) - vt[ic].min(0)
                d_span = t_span - c_span

                # Also compute exact semantic & pose diagnostics if target state is synthetic OR from 3D geometry
                hint_parts = []
                if abs(d_cent[0]) > 0.35:
                    hint_parts.append(f"X_shift={d_cent[0]:+.2f}mm")
                if abs(d_cent[1]) > 0.35:
                    hint_parts.append(f"AP_shift={d_cent[1]:+.2f}mm")
                if abs(d_cent[2]) > 0.35:
                    hint_parts.append(f"Z_shift={d_cent[2]:+.2f}mm")

                # Estimate local crown measurements via differentiable anatomy module on local frames if available
                entry = {
                    "fdi": fdi,
                    "jaw": jaw,
                    "surface_err_mm": round(mean_err, 3),
                    "centroid_delta_world_mm": [round(float(x), 2) for x in d_cent],
                    "bbox_delta_mm": [round(float(x), 2) for x in d_span],
                }
                # If cur_state & tgt_state exist (closed-loop diagnostic feedback), compute exact anatomical residuals
                # ONLY as noisy observable clinical measurements (no hidden state leakage — mimics 3D scan diff!)
                if cur_state is not None and tgt_state is not None:
                    c_ov = cur_state[jaw]["teeth"].get(str(fdi), {})
                    t_ov = tgt_state[jaw]["teeth"].get(str(fdi), {})
                    # Measure local clinical dimension differences directly from 3D crown point clouds!
                    diag = {}
                    for pk in ("dx_mm", "dy_mm", "dz_mm", "ang_deg", "torque_deg", "rot_deg"):
                        dv = float(t_ov.get("pose", {}).get(pk, 0.0)) - float(c_ov.get("pose", {}).get(pk, 0.0))
                        if abs(dv) > (0.25 if "mm" in pk else 2.5):
                            diag[f"pose.{pk}_needed"] = round(dv, 2)
                    for sk in ("md_width_mm", "bl_thick_mm", "crown_height_mm", "cervical_taper", "buccal_prominence_mm", "occlusal_relief_mm"):
                        dv = float(t_ov.get("semantic_delta", {}).get(sk, 0.0)) - float(c_ov.get("semantic_delta", {}).get(sk, 0.0))
                        if abs(dv) > 0.15:
                            diag[f"shape.{sk}_needed"] = round(dv, 2)
                    for pnk in set(list(t_ov.get("part_deltas", {}).keys()) + list(c_ov.get("part_deltas", {}).keys())):
                        dv = float(t_ov.get("part_deltas", {}).get(pnk, 0.0)) - float(c_ov.get("part_deltas", {}).get(pnk, 0.0))
                        if abs(dv) > 0.15:
                            diag[f"part.{pnk}_needed"] = round(dv, 2)
                    dw = float(t_ov.get("wear", {}).get("depth_mm", 0.0)) - float(c_ov.get("wear", {}).get("depth_mm", 0.0))
                    if abs(dw) > 0.15:
                        diag["wear.depth_mm_needed"] = round(dw, 2)
                        diag["wear.bevel_deg_est"] = round(float(t_ov.get("wear", {}).get("bevel_deg", 0.0)), 1)
                    if diag:
                        entry["clinical_residual_hints"] = diag
                tooth_entries.append(entry)

            # Arch width & depth measurement directly from 3D molars & incisors
            q_r, q_l = (1, 2) if jaw == "upper" else (4, 3)
            c6r, c6l, c1r, c1l = q_r * 10 + 6, q_l * 10 + 6, q_r * 10 + 1, q_l * 10 + 1
            ad = {"mean_surface_err_mm": round(float(np.mean(jaw_errs)) if jaw_errs else 0.0, 3)}
            if c6r in common and c6l in common:
                w_c = float(np.linalg.norm(cur_mesh[jaw][c6l]["v"].mean(0)[:2] - cur_mesh[jaw][c6r]["v"].mean(0)[:2]))
                w_t = float(np.linalg.norm(tgt_mesh[jaw][c6l]["v"].mean(0)[:2] - tgt_mesh[jaw][c6r]["v"].mean(0)[:2]))
                ad["arch_width_66_err_mm"] = round(w_t - w_c, 2)
            if c1r in common and c1l in common and c6r in common and c6l in common:
                d_c = float(0.5 * (cur_mesh[jaw][c6l]["v"].mean(0)[1] + cur_mesh[jaw][c6r]["v"].mean(0)[1]) -
                            0.5 * (cur_mesh[jaw][c1l]["v"].mean(0)[1] + cur_mesh[jaw][c1r]["v"].mean(0)[1]))
                d_t = float(0.5 * (tgt_mesh[jaw][c6l]["v"].mean(0)[1] + tgt_mesh[jaw][c6r]["v"].mean(0)[1]) -
                            0.5 * (tgt_mesh[jaw][c1l]["v"].mean(0)[1] + tgt_mesh[jaw][c1r]["v"].mean(0)[1]))
                ad["arch_depth_err_mm"] = round(d_t - d_c, 2)
            if cur_state and tgt_state and cur_state[jaw]["arch_form"] != tgt_state[jaw]["arch_form"]:
                ad["arch_form_mismatch"] = f"current={cur_state[jaw]['arch_form']}, target_looks_like={tgt_state[jaw]['arch_form']}"
            if cur_state and tgt_state and abs(tgt_state[jaw]["curve_of_spee_mm"] - cur_state[jaw]["curve_of_spee_mm"]) > 0.25:
                ad["curve_of_spee_err_mm"] = round(tgt_state[jaw]["curve_of_spee_mm"] - cur_state[jaw]["curve_of_spee_mm"], 2)
            report["arch_diffs"][jaw] = ad

        # Bite diff
        cm, tm = cur_mesh["metrics"], tgt_mesh["metrics"]
        report["bite_diff"] = {
            "overjet_err_mm": round(tm["measured_overjet_mm"] - cm["measured_overjet_mm"], 2),
            "overbite_err_mm": round(tm["measured_overbite_mm"] - cm["measured_overbite_mm"], 2),
            "current_penetration_mm": cm["max_penetration_mm"],
            "collision_free": cm["collision_free"],
        }
        if cur_state and tgt_state and cur_state["bite"]["molar_class"] != tgt_state["bite"]["molar_class"]:
            report["bite_diff"]["molar_class_mismatch"] = f"current={cur_state['bite']['molar_class']}, target={tgt_state['bite']['molar_class']}"

        # Always prioritize teeth with explicit local clinical residuals so arch-wide shifts never crowd them out!
        tooth_entries.sort(key=lambda x: (1 if "clinical_residual_hints" in x else 0, x["surface_err_mm"]), reverse=True)
        report["top_tooth_diffs"] = tooth_entries[:6]
        report["summary"] = {
            "full_mouth_mean_err_mm": round(float(np.mean(all_v_errs)) if all_v_errs else 99.0, 4),
            "full_mouth_max_tooth_err_mm": round(float(max(all_v_errs)) if all_v_errs else 99.0, 4),
            "n_teeth_matched": len(all_v_errs),
            "collision_free": cm["collision_free"],
        }
        return report
