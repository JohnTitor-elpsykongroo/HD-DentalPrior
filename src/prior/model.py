"""Single-tooth decoder. Checkpoints have K semantic and 18 - K residual axes."""
import torch
import torch.nn as nn

from .anatomy import DEVELOPMENTAL_STAGE_PRIORS, apply_incisal_wear, measure_differentiable


ALL_MEASURE_NAMES = [
    "md_width_mm",
    "bl_thick_mm",
    "crown_height_mm",
    "cervical_taper",
    "buccal_prominence_mm",
    "occlusal_relief_mm",
]
ANTERIOR_CLASSES = {"U1", "U2", "U3", "L1", "L2", "L3"}
CLASS_TO_REP_FDI = {
    "U1": 11, "U2": 12, "U3": 13, "U4": 14, "U5": 15, "U6": 16, "U7": 17, "U8": 18,
    "L1": 41, "L2": 42, "L3": 43, "L4": 44, "L5": 45, "L6": 46, "L7": 47, "L8": 48,
}


def active_measure_names(cls_name: str):
    if cls_name in ANTERIOR_CLASSES:
        return ALL_MEASURE_NAMES[:5]
    return ALL_MEASURE_NAMES[:6]


def compute_measurements_batch(V: torch.Tensor, ic: torch.Tensor, fdi: int, names) -> torch.Tensor:
    m = measure_differentiable(V, ic.unsqueeze(0).expand(len(V), -1), fdi)
    return torch.stack([m[k] for k in names], dim=-1)


class HDDentalPrior(nn.Module):
    """L1 Covariance-Orthogonal Macro Basis + Nonlinear Polish + L2 Part Cage + Wear + Stage."""
    def __init__(self, v_mean, Phi, m_mean, m_std, part_fields, n_res=12):
        super().__init__()
        M, V, _ = Phi.shape
        K = len(m_mean)
        self.n_sem = K
        self.register_buffer("v_mean", torch.tensor(v_mean, dtype=torch.float32))
        self.register_buffer("Phi", torch.tensor(Phi, dtype=torch.float32))
        self.register_buffer("m_mean", torch.tensor(m_mean, dtype=torch.float32))
        self.register_buffer("m_std", torch.tensor(m_std, dtype=torch.float32))
        self.register_buffer("part_fields", torch.tensor(part_fields, dtype=torch.float32))
        self.W_sem = nn.Parameter(torch.zeros(K, M))
        self.W_res = nn.Parameter(torch.zeros(n_res, M))
        self.nl_sem = nn.Sequential(nn.Linear(K, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, M))
        nn.init.zeros_(self.nl_sem[-1].weight)
        nn.init.zeros_(self.nl_sem[-1].bias)

    def res_basis_3d(self):
        return torch.einsum("rm,mvc->rvc", self.W_res, self.Phi)

    def forward(self, s_delta, r=None, part_deltas=None, wear_depth=None, wear_bevel=None, ic=None, stage="permanent"):
        s_norm = s_delta / self.m_std.unsqueeze(0)
        # Smooth saturation on MLP input prevents extrapolation spikes outside +-3 sigma
        s_mlp = 3.0 * torch.tanh(s_norm / 3.0)
        nl = self.nl_sem(s_mlp) - self.nl_sem(torch.zeros_like(s_mlp))
        coeff = s_norm @ self.W_sem + nl
        if r is not None:
            coeff = coeff + r @ self.W_res
        v = self.v_mean.unsqueeze(0) + torch.einsum("bm,mvc->bvc", coeff, self.Phi)

        if stage != "permanent":
            sp = DEVELOPMENTAL_STAGE_PRIORS[stage]
            scales = torch.tensor([sp["scale_md"], sp["scale_bl"], sp["scale_h"]], device=v.device, dtype=v.dtype)
            v = v * scales.view(1, 1, 3)

        if part_deltas is not None:
            v = v + torch.einsum("bz,zvc->bvc", part_deltas, self.part_fields)

        if wear_depth is not None and ic is not None:
            if wear_bevel is None:
                wear_bevel = torch.zeros_like(wear_depth)
            v = apply_incisal_wear(v, ic.unsqueeze(0).expand(len(v), -1), wear_depth, wear_bevel)
        return v
