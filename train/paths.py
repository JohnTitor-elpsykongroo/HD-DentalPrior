"""Read existing inputs and create outputs in an exclusively owned run directory."""
import os
from pathlib import Path
import re


def _validate_id(name: str) -> None:
    reserved = re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[1-9]", name, re.I)
    if reserved or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError(f"Invalid run ID: {name!r}")


def _runs(root: Path) -> Path:
    value = os.environ.get("HD_DENTAL_RUNS")
    runs = Path(value) if value else root.resolve(strict=True) / "runs"
    if not runs.is_absolute() or runs.resolve() != runs:
        raise ValueError("Use an absolute, non-redirected run directory")
    if runs.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Runs must be outside the source tree")
    return runs


def source_root(root: Path, source: str | None) -> Path:
    root = root.resolve(strict=True)
    if source is None:
        return root
    if source.startswith("runs/"):
        _validate_id(source[5:])
        path = _runs(root) / source[5:]
    else:
        from prior.assets import retrained_folder
        folder = retrained_folder()
        if source not in ("retrained", folder):
            raise ValueError("Expected retrained or runs/<id>")
        path = root / folder
    if path.resolve(strict=True) != path:
        raise ValueError("The source cannot be redirected")
    return path


def new_run(root: Path, run_id: str) -> Path:
    _validate_id(run_id)
    runs = _runs(root)
    runs.mkdir(exist_ok=True)
    run = runs / run_id
    run.mkdir()
    return run


def crown_file(root: Path, name: str) -> Path:
    path = root / name
    if ".." in Path(name).parts or Path(name).anchor or path.suffix != ".npz":
        raise ValueError("Expected a relative crown NPZ path")
    if not path.is_relative_to(root / "data" / "crowns") or path.resolve(strict=True) != path:
        raise ValueError("Crown path outside data/crowns")
    return path
