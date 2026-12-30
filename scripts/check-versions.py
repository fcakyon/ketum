#!/usr/bin/env python3
"""Verify workspace, internal dependency, Python, and npm versions stay aligned."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")


def main() -> None:
    """Check all manifest versions and optional release tag."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="", help="Optional release tag formatted as vX.Y.Z")
    args = parser.parse_args()

    cargo_root = tomllib.load((ROOT / "Cargo.toml").open("rb"))
    ws_version = cargo_root["workspace"]["package"]["version"]
    ws_deps = cargo_root["workspace"]["dependencies"]
    cargo_py = tomllib.load((ROOT / "bindings/python/Cargo.toml").open("rb"))["package"]["version"]
    pkg_npm = json.loads((ROOT / "packages/npm/package.json").read_text())["version"]

    versions = {
        "Cargo.toml workspace.package.version": ws_version,
        "Cargo.toml workspace.dependencies.ketum-core": ws_deps["ketum-core"]["version"],
        "Cargo.toml workspace.dependencies.ketum-ort": ws_deps["ketum-ort"]["version"],
        "bindings/python/Cargo.toml": cargo_py,
        "packages/npm/package.json": pkg_npm,
    }

    expected = ws_version
    if args.tag:
        if not args.tag.startswith("v") or not SEMVER_RE.match(args.tag[1:]):
            raise SystemExit(f"Tag must match vX.Y.Z (got {args.tag})")
        expected = args.tag[1:]

    if not SEMVER_RE.match(expected):
        raise SystemExit(f"Expected version must match X.Y.Z (got {expected})")

    mismatches = {k: v for k, v in versions.items() if v != expected}
    if mismatches:
        raise SystemExit(f"Version mismatch against {expected}: {mismatches}")

    print(f"All manifest versions match {expected}")


if __name__ == "__main__":
    main()
