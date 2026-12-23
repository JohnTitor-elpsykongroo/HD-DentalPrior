"""Validate frozen deliverables offline. Does not run models or create outputs."""

import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
from prior.assets import asset_root, manifest, retrained_folder, verify, verify_candidate


def verify_reports(root):
    profile = manifest()
    digests = profile["sha256"]
    expected = profile["validation"]
    statuses = expected["response_status_counts"]
    per_model = expected["responses_per_model"]
    if not statuses or any(type(v) is not int or v < 0 for v in statuses.values()):
        raise ValueError("Invalid expected status counts")
    total = sum(statuses.values())
    if total <= 0 or type(per_model) is not int or per_model <= 0 or total % per_model:
        raise ValueError("Invalid expected response counts")
    prefix = retrained_folder() + "/"
    count = verify(root, "tables", "archives")
    with ZipFile(root / "reports/repair/HD-retrained.zip") as archive:
        for path, digest in digests["retrained"].items():
            if hashlib.sha256(archive.read(path.removeprefix(prefix))).hexdigest() != digest:
                raise ValueError(f"Bad retrained archive member: {path}")
    base = root / "reports/protocol_ablation"
    with (base / "publication/reconciliation.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = {(r["model"], r["id"] + r["arm"]) for r in rows}
    if (
        len(rows) != total
        or len(ids) != total
        or Counter(r["status"] for r in rows) != statuses
    ):
        raise ValueError("Protocol accounting mismatch")
    with ZipFile(base / "evidence.zip") as archive:
        if (
            hashlib.sha256(archive.read("study.lock")).hexdigest()
            != digests["locks"][profile["workspace"]["protocol_ablation"] + "/study.lock"]
        ):
            raise ValueError("Protocol study lock changed")
        for model in {r["model"] for r in rows}:
            records = json.loads(archive.read(model + ".lock"))
            if len(records) != per_model:
                raise ValueError("Missing answer")
            for key, digest in records.items():
                if (model, key) not in ids or hashlib.sha256(
                    archive.read(f"responses/{model}/{key}.json")
                ).hexdigest() != digest:
                    raise ValueError(f"Unmatched response: {model}/{key}")
    print(f"{count} archives and tables, {len(digests['retrained'])} retrained assets, {len(ids)} protocol answers verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, help="Additional check of the frozen server workspace")
    parser.add_argument("--reports", action="store_true", help="Verify local evidence under reports/")
    parser.add_argument("--evidence-root", type=Path, help="Parent directory of reports/")
    args = parser.parse_args()
    print(verify(asset_root(), "default"), "default assets verified")
    if args.workspace:
        print(
            verify_candidate(args.workspace) + verify(args.workspace, "native", "locks"),
            "server assets verified",
        )
    if args.reports:
        verify_reports(args.evidence_root or asset_root())


if __name__ == "__main__":
    main()
