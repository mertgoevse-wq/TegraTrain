"""Collect a native training run and its evidence into a local report folder."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--benchmarks", type=Path)
    args = parser.parse_args()
    try:
        inspected = subprocess.check_output(
            [args.cli.resolve(), "inspect", args.checkpoint], text=True
        )
        record = {
            "schema": 1,
            "model": json.loads(inspected),
            "dataset": {"name": args.dataset.name, "sha256": sha256(args.dataset)},
            "checkpoint": {
                "name": args.checkpoint.name,
                "sha256": sha256(args.checkpoint),
            },
            "attachments": {},
        }
        reports = {
            name: path
            for name, path in {
                "training.csv": args.history,
                "benchmarks.csv": args.benchmarks,
            }.items()
            if path is not None
        }
        for name, path in reports.items():
            record["attachments"][name] = {"sha256": sha256(path)}
        args.destination.mkdir()
        for name, path in reports.items():
            shutil.copyfile(path, args.destination / name)
        metadata = args.destination / "run.json"
        metadata.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        files = sorted(args.destination.iterdir())
        manifest = args.destination / "SHA256SUMS.txt"
        manifest.write_text(
            "".join(f"{sha256(path)}  {path.name}\n" for path in files),
            encoding="ascii",
        )
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Unable to collect experiment report: {error}\n")


if __name__ == "__main__":
    main()
