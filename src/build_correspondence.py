"""Legacy mesh imports. Registration is available via python -m train.build_correspondence."""

if __name__ == "__main__":
    raise SystemExit("Use python -m train.build_correspondence --help with PYTHONPATH=src")

from prior.mesh import CLASS_PAIRS, build_edges_and_laplacian, laplacian_smooth_torch

__all__ = ["CLASS_PAIRS", "build_edges_and_laplacian", "laplacian_smooth_torch"]
