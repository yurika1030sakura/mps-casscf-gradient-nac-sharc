#!/usr/bin/env python3
"""Verify source digests or assemble a standalone copy of an archived runtime."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = [ROOT / "src/engine.json", *sorted((ROOT / "src/versions").glob("*.json"))]


def entries(manifest):
    if "runtime" in manifest:
        for name, item in manifest["runtime"].items():
            yield name, item["path"], item["sha256"]
    else:
        for path, digest in manifest["files"].items():
            original = Path(path)
            if path.startswith("src/versions/"):
                original = Path("src/dmrg_analytic_dev") / original.name
            yield str(original), path, digest


def verify(version=None, destination=None):
    for path in MANIFESTS:
        manifest = json.loads(path.read_text())
        commit = manifest["commit"]
        if version and version != commit[:7]:
            continue
        files = {}
        for name, source, expected in entries(manifest):
            data = (ROOT / source).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch in {source}")
            if Path(name).is_absolute() or ".." in Path(name).parts or name in files:
                raise ValueError(f"Invalid path {name}")
            files[name] = data
        if destination:
            destination.mkdir(parents=True, exist_ok=False)
            for name, data in files.items():
                dest = destination / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
            for name in ("LICENSE", "sharc_interface/COPYING"):
                (destination / name).write_bytes((ROOT / name).read_bytes())
        print(commit[:7], len(files), "modules verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    revisions = [json.loads(p.read_text())["commit"][:7] for p in MANIFESTS]
    parser.add_argument("--version", choices=revisions)
    parser.add_argument("--out", type=Path, help="new directory for the selected version")
    args = parser.parse_args()
    if args.out and not args.version:
        parser.error("--out requires --version")
    verify(args.version, args.out)
