"""Legacy model imports. Training is available via python -m train.train_prior."""

if __name__ == "__main__":
    raise SystemExit("Use python -m train.train_prior --help with PYTHONPATH=src")

from prior.model import (
    ALL_MEASURE_NAMES,
    ANTERIOR_CLASSES,
    CLASS_TO_REP_FDI,
    HDDentalPrior,
    active_measure_names,
    compute_measurements_batch,
)

__all__ = [
    "ALL_MEASURE_NAMES",
    "ANTERIOR_CLASSES",
    "CLASS_TO_REP_FDI",
    "HDDentalPrior",
    "active_measure_names",
    "compute_measurements_batch",
]
