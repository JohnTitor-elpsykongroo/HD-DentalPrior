"""Publish a byte-checked Git release over SSH. No Git installation needed on the worker."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import zipfile

from receive import source_path

REPO = Path(__file__).resolve().parents[1]
SECRET = re.compile(
    rb"\bsk-[a-z0-9_-]{20,}|gh[pousr]_[a-z0-9]{20,}|github_pat_[a-z0-9_]{25,}|-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
    rb"|\b(?:api[_-]?key|authorization|access[_-]?token|password)\s*[\"']?\s*[:=]\s*[\"'](?:Bearer )?[a-z0-9._+/=-]{18,}",
    re.I,
)


INTERNAL = re.compile(
    rb"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"
    rb"|[a-z]:[\\/](?:users|workspace)[\\/]|/(?:users|home)/[\w.-]+/", re.I,
)


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=REPO)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD", help="Committed version or baseline tag")
    parser.add_argument("--activate", action="store_true", help="Select a previously staged revision")
    parser.add_argument("--check", action="store_true", help="Check the release locally without connecting")
    parser.add_argument("--expected", help="Only activate if CURRENT matches this previous commit")
    args = parser.parse_args()
    if args.expected and not re.fullmatch("[0-9a-f]{40}", args.expected):
        parser.error("Expected a full previous commit ID")
    ref = git("rev-parse", "--symbolic-full-name", "--verify", "--end-of-options", args.ref).decode().strip()
    if not ref.startswith(("refs/heads/", "refs/tags/")):
        parser.error("Use a branch or tag")
    head = git("rev-parse", ref + "^{commit}").decode().strip()
    if args.ref == "HEAD" and git("status", "--porcelain"):
        parser.error("Commit changes first. Untracked files are never synced.")
    tree = {}
    for record in git("ls-tree", "-rz", head).decode().split("\0")[:-1]:
        info, path = record.split("\t", 1)
        mode, kind, oid = info.split()
        if mode not in ("100644", "100755") or kind != "blob":
            raise ValueError("Only regular files supported")
        if not source_path(path):
            raise ValueError(f"Not a release path: {path}")
        tree[path] = oid
    archive = git("archive", "--format=zip", head)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        for path in tree:
            data = z.read(path)
            data.decode("utf-8")
            if SECRET.search(data) or INTERNAL.search(data) or b"\0" in data:
                raise ValueError(f"Sensitive or non-source content in {path}")
    if args.check:
        print(f"{head} {len(tree)} files checked")
        return
    host = os.environ.get("HD_DENTAL_SSH", "")
    workspace = os.environ.get("HD_DENTAL_REMOTE", "")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", host):
        parser.error("Set HD_DENTAL_SSH to an SSH host alias")
    if not re.fullmatch(r"[A-Za-z]:[\\/][A-Za-z0-9_ .\\/-]+", workspace) or ".." in workspace:
        parser.error("Set HD_DENTAL_REMOTE to an absolute Windows workspace path")
    payload = b"" if args.activate else archive
    request = dict(
        head=head,
        tree=tree,
        activate=args.activate,
        expected=args.expected,
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    worker = git("show", head + ":tools/receive.py")
    data = str(len(worker)).encode() + b"\n" + worker + json.dumps(request).encode() + b"\n" + payload
    cmd = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "UpdateHostKeys=no",
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        "ForwardAgent=no",
        *(["-F", os.environ["HD_DENTAL_SSH_CONFIG"]] if os.environ.get("HD_DENTAL_SSH_CONFIG") else []),
        host,
        f'cd /d "{workspace}" && .venv\\Scripts\\python.exe -IBS -c "import sys; b=sys.stdin.buffer; exec(b.read(int(b.readline())))"',
    ]
    result = json.loads(subprocess.check_output(cmd, input=data))
    if result["head"] != head or result["files"] != len(tree):
        raise RuntimeError("Incomplete receipt")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
