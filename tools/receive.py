"""SSH receiver for sync.py. Only write new releases and their local selector."""

import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import uuid
import zipfile


def source_path(name):
    """Keep assets, machine settings and unrelated files out of every release."""
    return name in {".gitattributes", ".gitignore", "README.md", "ARCHITECTURE.md", "requirements.txt"} or bool(
        re.fullmatch(r"(?:(?:src|train|eval|tests|tools)/(?:\w+/)*\w+\.py|docs/[\w-]+\.md)", name)
    )


def verify_blob(data, oid):
    digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if digest != oid:
        raise ValueError(f"Git blob mismatch: {oid}")


def main():
    stream = sys.stdin.buffer
    req = json.loads(stream.readline())
    head = req["head"]
    tree = req["tree"]
    base = Path.cwd() / "releases"
    if not re.fullmatch("[a-f0-9]{40}", head) or base.resolve() != base:
        raise ValueError("Invalid release path")
    base.mkdir(exist_ok=True)
    folder = base / head
    for path in (folder, base / "CURRENT"):
        if path.resolve() != path:
            raise ValueError("Redirected release path")
    for k in tree:
        p = Path(k)
        if not source_path(k) or p.anchor or ".." in p.parts or ":" in k or "\\" in k or p.as_posix() != k:
            raise ValueError("Invalid file name")
    if not req["activate"]:
        data = stream.read()
        if hashlib.sha256(data).hexdigest() != req["sha256"]:
            raise ValueError("Transfer mismatch")
        if not folder.exists():
            stage = base / (".staging-" + uuid.uuid4().hex)
            stage.mkdir()
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for k, oid in tree.items():
                    content = z.read(k)
                    verify_blob(content, oid)
                    dest = stage / k
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open("xb") as f:
                        f.write(content)
            stage.rename(folder)
    for k, oid in tree.items():
        p = folder / k
        if p.resolve(strict=True) != p:
            raise ValueError("Redirected file")
        verify_blob(p.read_bytes(), oid)
    if {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()} != set(tree):
        raise ValueError("Untracked files in release")
    if req["activate"]:
        expected = req["expected"]
        if expected and (base / "CURRENT").read_text().strip() != expected:
            raise RuntimeError("CURRENT changed since staging")
        selector = base / (".current-" + uuid.uuid4().hex)
        selector.write_bytes((head + "\n").encode())
        os.replace(selector, base / "CURRENT")
    print(json.dumps(dict(head=head, files=len(tree), active=req["activate"])))


if __name__ == "__main__":
    main()
