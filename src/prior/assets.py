"""Byte-exact identities for the published model sets and their derived inputs."""
import hashlib
import json
import os
from pathlib import Path


def asset_root():
    """Locate a private workspace on demand. Importing the package needs no data."""
    value = os.environ.get("HD_DENTAL_ASSETS")
    if not value or not Path(value).is_absolute():
        raise ValueError("Set HD_DENTAL_ASSETS to the absolute path of a private asset directory")
    root = Path(value).resolve(strict=True)
    if not root.is_dir() or root.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Use an asset directory outside the source tree")
    return root


def manifest():
    """Read the trusted local digest list, never a file from an incoming model."""
    override = os.environ.get("HD_DENTAL_MANIFEST")
    path = Path(override) if override else asset_root() / "manifests" / "assets.json"
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise ValueError("Use an absolute, non-redirected manifest path")
    return json.loads(path.read_bytes())


def retrained_folder():
    """Resolve the single trusted subdirectory used for the retrained model set."""
    name = manifest()["workspace"]["repair"]
    if not isinstance(name, str) or name in ("", ".", "..") or any(c in name for c in "/\\:"):
        raise ValueError("Expected a single relative directory name")
    return name


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def verify(root, *groups):
    root = Path(root).resolve(strict=True)
    groups_by_name = manifest()["sha256"]
    count = 0
    for group in groups:
        entries = groups_by_name[group]
        if not entries:
            raise ValueError(f"Empty asset group: {group}")
        if group == "default":
            required = {f"models/hd_prior/{jaw}{n}_hd_prior.pt" for jaw in "UL" for n in range(1, 9)}
            required.update(("models/hd_prior/l0_arch_atlas.json", "splits/patients_v1.json"))
            if not required <= entries.keys():
                raise ValueError("Incomplete default model manifest")
        for name, expected in entries.items():
            path = root / name
            if Path(name).anchor or not path.is_relative_to(root) or ".." in path.parts or path.resolve(strict=True) != path:
                raise ValueError(f"Invalid asset path: {name}")
            if sha256(path) != expected:
                raise ValueError(f"SHA-256 mismatch: {name}")
            count += 1
    return count


def verify_candidate(root):
    """Check both model sets, shared split, atlases and frozen correspondence inputs."""
    return verify(root, "default", "retrained", "correspondence")
