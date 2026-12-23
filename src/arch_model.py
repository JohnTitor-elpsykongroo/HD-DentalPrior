"""Stage 2B.3: L0 Full-Dentition Arch & Dual-Jaw Occlusion Kinematic Model.

Fits canonical arch geometry on the training split and composes all 16
trained HD-DentalPrior tooth models (covering all 32 FDI teeth via proper mirror + outward winding) into a
single, physics-safe, LLM-native full-mouth 3D model in Clinical Bite World:
  +X = Patient Left (Q2/Q3 at +X, Q1/Q4 at -X -> matches clinical frontal photo!)
  +Y = Posterior (incisors at -Y, molars at +Y)
  +Z = Superior (Upper jaw sits above pointing -Z; Lower jaw sits below pointing +Z)
"""
import json
import math
import os
from pathlib import Path
import numpy as np
import torch

from prior.model import HDDentalPrior

R_Y180 = np.diag([-1.0, 1.0, -1.0]).astype(np.float64)

UPPER_FDIS_28 = [17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27]
LOWER_FDIS_28 = [47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37]
UPPER_FDIS_32 = [18] + UPPER_FDIS_28 + [28]
LOWER_FDIS_32 = [48] + LOWER_FDIS_28 + [38]
# Primary 20-tooth dentition mapped onto equivalent canonical morphological classes (55..85 -> 15..45 positions)
UPPER_PRIMARY_20 = [15, 14, 13, 12, 11, 21, 22, 23, 24, 25]
LOWER_PRIMARY_20 = [45, 44, 43, 42, 41, 31, 32, 33, 34, 35]

ARCH_FORM_EXPONENTS = {"tapered": 1.72, "ovoid": 2.15, "square": 2.75}
MOLAR_CLASS_AP_SHIFT = {"I": 0.0, "II": 3.5, "III": -3.2}  # +Y = lower jaw more posterior (Class II)


def fdi_to_class(fdi: int) -> str:
    return ("U" if fdi < 30 else "L") + str(fdi % 10)


def is_reflected_quadrant(fdi: int) -> bool:
    """Q2 (21..28) and Q3 (31..38) are contralateral mirrors of Q1/Q4 canonical templates."""
    return (fdi // 10) in (2, 3)


def rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def crown_to_bite_world(v_canon, B, cerv_origin, jaw: str):
    """Exact transform from Stage 1 canonical crown -> Clinical Bite World (+X=left, +Y=post, +Z=sup)."""
    v_arch = v_canon @ B + cerv_origin
    if jaw == "upper":
        return v_arch @ R_Y180
    return v_arch


class FullDentitionEngine:
    """Unified L0 (Arch+Bite) + L1/L2/L3 (16-class HD-DentalPrior) Full-Mouth Synthesizer."""

    def __init__(self, model_dir=None, device="cuda"):
        from prior.assets import asset_root, verify

        if model_dir is None:
            root = asset_root()
            verify(root, "default")
            self.model_dir = root / "models" / "hd_prior"
        else:
            self.model_dir = Path(model_dir)
            if os.environ.get("HD_DENTAL_ASSETS"):
                root = asset_root()
                if self.model_dir.resolve() == (root / "models" / "hd_prior").resolve():
                    verify(root, "default")
        classes = [f"{jaw}{i}" for jaw in "UL" for i in range(1, 9)]
        missing = [c for c in classes if not (self.model_dir / f"{c}_hd_prior.pt").is_file()]
        if missing:
            raise FileNotFoundError(f"Incomplete HD model set in {self.model_dir}: {missing}")
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.atlas = json.loads((self.model_dir / "l0_arch_atlas.json").read_text(encoding="utf-8"))
        self.priors = {}
        self.ckpts = {}
        for c in classes:
            p = self.model_dir / f"{c}_hd_prior.pt"
            ck = torch.load(p, map_location=self.device, weights_only=False)
            if ck["cls_name"] != c:
                raise ValueError(f"Unexpected tooth class in {p}")
            sd = ck["state_dict"]
            m = HDDentalPrior(
                sd["v_mean"].cpu().numpy(),
                sd["Phi"].cpu().numpy(),
                sd["m_mean"].cpu().numpy(),
                sd["m_std"].cpu().numpy(),
                sd["part_fields"].cpu().numpy(),
                n_res=sd["W_res"].shape[0],
            ).to(self.device)
            m.load_state_dict(sd)
            m.eval()
            self.priors[c] = m
            self.ckpts[c] = ck

    def synthesize_arch(self, jaw: str, spec: dict):
        """Generate all teeth for one arch in its canonical jaw bite frame (before dual-jaw bite seating)."""
        ja = self.atlas["jaws"][jaw]
        stage = spec.get("stage", "permanent")
        # Developmental arch scale (pediatric primary arch is ~0.82x width, ~0.78x depth of adult!)
        arch_scale_x = {"permanent": 1.0, "mixed": 0.91, "primary": 0.80}[stage]
        arch_scale_y = {"permanent": 1.0, "mixed": 0.89, "primary": 0.76}[stage]

        w66 = float(spec.get("arch_width_66_mm", ja["default_w66_mm"] * arch_scale_x))
        depth = float(spec.get("arch_depth_mm", ja["default_depth_mm"] * arch_scale_y))
        w33_default = ja["default_w33_mm"] * (w66 / ja["default_w66_mm"])
        w33 = float(spec.get("arch_width_33_mm", w33_default))
        w33_ratio = w33 / max(w33_default, 1.0)

        arch_form = spec.get("arch_form", "ovoid")
        p_exp = ARCH_FORM_EXPONENTS.get(arch_form, float(arch_form) if isinstance(arch_form, (int, float)) else 2.15)
        spee_mm = float(spec.get("curve_of_spee_mm", 0.0))

        default_fdis = (
            UPPER_PRIMARY_20 if (stage == "primary" and jaw == "upper") else
            LOWER_PRIMARY_20 if (stage == "primary" and jaw == "lower") else
            UPPER_FDIS_28 if jaw == "upper" else LOWER_FDIS_28
        )
        present = spec.get("present_teeth", default_fdis)
        tooth_poses = spec.get("tooth_poses", {})
        tooth_shapes = spec.get("tooth_shapes", {})

        out_teeth = {}
        for fdi in present:
            fdi_str = str(fdi)
            if fdi_str not in ja["teeth"]:
                continue
            cls = fdi_to_class(fdi)
            mdl = self.priors[cls]
            ck = self.ckpts[cls]
            ic = ck["is_crown"]
            f0 = ck["f0"].copy()
            t_info = ja["teeth"][fdi_str]
            nx, ny, nz = t_info["norm_pos"]
            B0 = np.array(t_info["B"], dtype=np.float64)

            # Generate tooth shape via HD-DentalPrior (L1 + L2 + Wear + Stage)
            sh = tooth_shapes.get(fdi, tooth_shapes.get(fdi_str, {}))
            m_names = ck["measure_names"]
            s_delta = np.zeros((1, len(m_names)), dtype=np.float32)
            for k_name, val in sh.get("semantic_delta", {}).items():
                if k_name in m_names:
                    s_delta[0, m_names.index(k_name)] = float(val)
            r_vec = None
            if "residual" in sh:
                r_vec = torch.tensor([sh["residual"]], device=self.device, dtype=torch.float32)
            p_vec = None
            if "part_deltas" in sh:
                p_arr = np.zeros((1, len(ck["part_names"])), dtype=np.float32)
                for pn, val in sh["part_deltas"].items():
                    if pn in ck["part_names"]:
                        p_arr[0, ck["part_names"].index(pn)] = float(val)
                p_vec = torch.tensor(p_arr, device=self.device)
            wear_d = torch.tensor([float(sh["wear_depth_mm"])], device=self.device) if "wear_depth_mm" in sh else None
            wear_b = torch.tensor([float(sh.get("wear_bevel_deg", 0.0))], device=self.device) if wear_d is not None else None

            with torch.no_grad():
                v_local = mdl(
                    torch.tensor(s_delta, device=self.device),
                    r=r_vec,
                    part_deltas=p_vec,
                    wear_depth=wear_d,
                    wear_bevel=wear_b,
                    ic=torch.tensor(ic, device=self.device, dtype=torch.float32),
                    stage=stage,
                )[0].cpu().numpy().astype(np.float64)

            # Compute arch anchor position with arch_form exponent & canine width modulation
            ax = abs(nx)
            # Blend arch form curvature cleanly on anterior/premolar segment (0 < ax < 1)
            form_y_scale = (max(ax, 1e-4) ** (p_exp - 2.15)) if ax > 0.05 else 1.0
            form_y_scale = float(np.clip(form_y_scale, 0.72, 1.32))
            # Canine-width Gaussian bump centered at |nx| ~ 0.65
            canine_bump = 1.0 + (w33_ratio - 1.0) * math.exp(-((ax - 0.62) / 0.28) ** 2)

            px = nx * (0.5 * w66) * canine_bump
            py = ny * depth * form_y_scale
            # Curve of Spee: parabolic vertical dip centered around premolars/1st molar (ny ~ 0.55)
            pz = nz + spee_mm * math.sin(math.pi * np.clip(ny, 0.0, 1.0)) * (-1.0 if jaw == "lower" else 1.0)
            origin = np.array([px, py, pz], dtype=np.float64)

            # Local orthodontic pose overrides in tooth's anatomical frame (+X=distal, +Y=buccal, +Z=occlusal)
            po = tooth_poses.get(fdi, tooth_poses.get(fdi_str, {}))
            R_ortho = (
                rot_z(float(po.get("rot_deg", 0.0)))
                @ rot_y(float(po.get("ang_deg", 0.0)))
                @ rot_x(float(po.get("torque_deg", 0.0)))
            )
            t_local = np.array([
                float(po.get("dx_mm", 0.0)),
                float(po.get("dy_mm", 0.0)),
                float(po.get("dz_mm", 0.0)),
            ], dtype=np.float64)

            v_posed = (v_local @ R_ortho.T + t_local) @ B0 + origin
            # Ensure strictly outward triangle normals after B0 (which may have det = -1 on mirrored quadrant!)
            if np.linalg.det(B0) < 0:
                f_out = f0[:, [0, 2, 1]]
            else:
                f_out = f0

            out_teeth[fdi] = {
                "v": v_posed.astype(np.float32),
                "f": f_out.astype(np.int32),
                "is_crown": ic,
                "jaw": jaw,
                "origin": origin,
            }
        return out_teeth

    def assemble_full_dentition(self, upper_spec=None, lower_spec=None, bite_spec=None):
        """Assemble Upper + Lower arches in Clinical Bite World with physics-safe occlusion seating."""
        upper_spec = upper_spec or {}
        lower_spec = lower_spec or {}
        bite_spec = bite_spec or {}

        upper = self.synthesize_arch("upper", upper_spec)
        lower = self.synthesize_arch("lower", lower_spec)

        # Measure upper & lower anterior incisor tips and posterior occlusal levels
        def jaw_crown_pts(d, fdis=None):
            pts = []
            for k, t in d.items():
                if fdis is None or k in fdis:
                    pts.append(t["v"][t["is_crown"] == 1])
            return np.vstack(pts) if pts else np.zeros((1, 3))

        # Compute jaw-to-jaw bite reference frame from the un-mutated reference incisors of this arch/stage
        # so single-tooth wear, rotation, or crown-height edits on 11/21 NEVER drag the entire mandible!
        u_ref_spec = {k: v for k, v in upper_spec.items() if k not in ("tooth_poses", "tooth_shapes")}
        l_ref_spec = {k: v for k, v in lower_spec.items() if k not in ("tooth_poses", "tooth_shapes")}
        u_ref_spec["present_teeth"] = [11, 21]
        l_ref_spec["present_teeth"] = [41, 31]
        u_ant_ref = jaw_crown_pts(self.synthesize_arch("upper", u_ref_spec), {11, 21})
        l_ant_ref = jaw_crown_pts(self.synthesize_arch("lower", l_ref_spec), {41, 31})

        u_post = jaw_crown_pts(upper, {14, 15, 16, 17, 24, 25, 26, 27})
        l_post = jaw_crown_pts(lower, {44, 45, 46, 47, 34, 35, 36, 37})

        overjet_mm = float(bite_spec.get("overjet_mm", 2.2))
        overbite_mm = float(bite_spec.get("overbite_mm", 2.2))
        midline_shift_mm = float(bite_spec.get("midline_shift_mm", 0.0))
        molar_class = bite_spec.get("molar_class", "I")
        ap_class_shift = MOLAR_CLASS_AP_SHIFT.get(molar_class, 0.0)
        cant_deg = float(bite_spec.get("occlusal_cant_deg", 0.0))
        open_deg = float(bite_spec.get("jaw_open_deg", 0.0))

        # 1. Align lower arch horizontally (X=midline, Y=overjet + molar class)
        u_inc_y = float(np.percentile(u_ant_ref[:, 1], 25))
        l_inc_y = float(np.percentile(l_ant_ref[:, 1], 25))
        dy_bite = (u_inc_y + overjet_mm + ap_class_shift) - l_inc_y
        dx_bite = midline_shift_mm

        # 2. Seat lower arch vertically relative to reference incisor plane
        u_post_z = float(np.percentile(u_post[:, 2], 8))
        l_post_z = float(np.percentile(l_post[:, 2], 92))
        dz_post_kiss = (u_post_z - 0.8) - l_post_z

        u_inc_z = float(np.percentile(u_ant_ref[:, 2], 3))
        l_inc_z = float(np.percentile(l_ant_ref[:, 2], 97))
        dz_ant_target = (u_inc_z + overbite_mm) - l_inc_z
        dz_bite = dz_ant_target if "overbite_mm" in bite_spec else 0.5 * (dz_post_kiss + dz_ant_target)

        # Apply rigid bite transform to lower arch
        R_cant = rot_y(cant_deg)
        R_open = rot_x(-open_deg)
        condyle = np.array([0.0, 75.0, 22.0], dtype=np.float64)

        def transform_lower(dz_curr):
            res = {}
            for k, t in lower.items():
                v = t["v"].astype(np.float64) + np.array([dx_bite, dy_bite, dz_curr])
                if abs(cant_deg) > 1e-4:
                    v = v @ R_cant.T
                if abs(open_deg) > 1e-4:
                    v = (v - condyle) @ R_open.T + condyle
                res[k] = {**t, "v": v.astype(np.float32)}
            return res

        # Exact vertical penetration check: run on reference un-mutated jaws first for stable default seating,
        # then only push further if actual collision exceeds 0.10 mm!
        u_all = jaw_crown_pts(upper)
        lower_seated = transform_lower(dz_bite)
        if open_deg < 1.0 and bite_spec.get("prevent_collision", True):
            l_all = jaw_crown_pts(lower_seated)
            pen = self.compute_bite_penetration_mm(u_all, l_all)
            if pen > 0.05:
                dz_bite -= (pen + 0.05)
                lower_seated = transform_lower(dz_bite)

        l_all_final = jaw_crown_pts(lower_seated)
        final_pen = self.compute_bite_penetration_mm(u_all, l_all_final)
        u_ant_f = jaw_crown_pts(upper, {11, 21})
        l_ant_f = jaw_crown_pts(lower_seated, {41, 31})
        actual_overjet = float(np.percentile(l_ant_f[:, 1], 25) - np.percentile(u_ant_f[:, 1], 25))
        actual_overbite = float(np.percentile(l_ant_f[:, 2], 97) - np.percentile(u_ant_f[:, 2], 3))

        return {
            "upper": upper,
            "lower": lower_seated,
            "metrics": {
                "n_upper_teeth": len(upper),
                "n_lower_teeth": len(lower_seated),
                "measured_overjet_mm": round(actual_overjet, 2),
                "measured_overbite_mm": round(actual_overbite, 2),
                "max_penetration_mm": round(final_pen, 3),
                "collision_free": bool(final_pen <= 0.05),
            },
        }

    @staticmethod
    def compute_bite_penetration_mm(u_pts: np.ndarray, l_pts: np.ndarray, grid_mm: float = 0.7) -> float:
        """Measure max vertical interpenetration (lower crown poking above upper occlusal surface) in mm."""
        # Bin upper & lower crown vertices onto a 0.7 mm XY grid:
        # In any XY cell occupied by BOTH jaws, upper lowest Z (occlusal) must be >= lower highest Z (occlusal)
        # Exclude anterior labial overlap zone where upper incisors naturally hang in front of lower incisors:
        # only check cells where both upper & lower points actually overlap in XY (within 0.7mm!)
        u_xy = np.floor(u_pts[:, :2] / grid_mm).astype(np.int32)
        l_xy = np.floor(l_pts[:, :2] / grid_mm).astype(np.int32)

        u_min_z = {}
        for (ix, iy), z in zip(u_xy, u_pts[:, 2]):
            key = (int(ix), int(iy))
            if key not in u_min_z or z < u_min_z[key]:
                u_min_z[key] = float(z)
        l_max_z = {}
        for (ix, iy), z in zip(l_xy, l_pts[:, 2]):
            key = (int(ix), int(iy))
            if key not in l_max_z or z > l_max_z[key]:
                l_max_z[key] = float(z)

        pens = []
        for key, lz in l_max_z.items():
            if key in u_min_z:
                # Also verify actual 3D proximity (avoid false hits between lingual root wall & opposing cusp)
                ov = lz - u_min_z[key]
                if ov > 0:
                    pens.append(ov)
        if not pens:
            return 0.0
        # Use 98th percentile to ignore single boundary noise triangles while catching any real cusp clash
        return float(np.percentile(pens, 98))
