#!/usr/bin/env python3
"""Build a core-dev-bench release in a new private directory. Never publishes or runs tasks."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from eip_bench import config as C


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory outside the checkout")
    parser.add_argument("--source", type=Path, help="authoring copy containing tasks/ and spec-patches/ (default: installed release)")
    parser.add_argument("--harness-version", help="full harness commit id for the data card (default: pinned release)")
    parser.add_argument("--vendor", type=Path, help="one-time migration from an old scoring checkout's vendor/ directory")
    parser.add_argument("--fixtures-from", type=Path, help="also hash the scoring host's generated fixtures and vectors")
    args = parser.parse_args()
    out = args.output.expanduser().resolve()
    if out.is_relative_to(C.REPO) or out.exists() or out.is_relative_to((args.source or C.DATASET).resolve()):
        parser.error("choose a new directory outside the checkout and source for private data")
    if args.source:
        C.authoring_source(args.source.expanduser().resolve())
    else:
        C.require_dataset()
    from eip_bench.dataset import export_dataset
    from eip_bench.workspace.specs import export_patches
    version = args.harness_version or json.loads(C.PIN.read_bytes())["harness_version"]
    os.umask(0o077)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "dataset"
        patches = C.SPEC_PATCHES
        if args.vendor:
            patches = Path(tmp) / "spec-patches"
            export_patches(args.vendor.resolve(), patches)
        count = export_dataset(stage, patches, version, args.fixtures_from)
        stage.rename(out)
    print(f"Exported {count} tasks to {out}. Keep private/ access-controlled.")


if __name__ == "__main__":
    main()
