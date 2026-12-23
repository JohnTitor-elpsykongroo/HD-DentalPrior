"""Legacy imports. New code should use prior.anatomy."""

from prior.anatomy import (
    DEVELOPMENTAL_STAGE_PRIORS,
    apply_incisal_wear,
    extract_anatomical_zones_and_landmarks,
    measure_differentiable,
    measure_exact_np,
    soft_max,
    soft_min,
    tooth_class,
)

__all__ = [
    "DEVELOPMENTAL_STAGE_PRIORS",
    "apply_incisal_wear",
    "extract_anatomical_zones_and_landmarks",
    "measure_differentiable",
    "measure_exact_np",
    "soft_max",
    "soft_min",
    "tooth_class",
]
