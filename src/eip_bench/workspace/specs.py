"""Reconstruct private scoring references without access to a fork.

The task pins the *result* by its Git tree id. The input is a public upstream commit, one shared
BenchFork patch and, when different, a task patch. Only the one-time exporter needs the old objects.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path

from .. import config as C
from ..config import DEFAULT_EEST, REPO, SPEC_CACHE, SPEC_PATCHES, task_index
from ..errors import HarnessError
from .cache_dir import build_once

EL = "execution-specs"
CL = "consensus-specs"
# Upstream commit (also the submodule pin), then the shared BenchFork tree.
BASES = {
    EL: ("7341820b5b394b1934dfe7bb6f621fcdab7baf7f", "e2a40d34c80d62802f303302f61074b1d6db33d6"),
    CL: ("ff73f4dd90a8717b13ed5a52afa5c1af358259b5", "4085f4b705c6d73230776c901ff3c209c51a914c"),
}


def check_tree(tree: str) -> str:
    if not isinstance(tree, str) or not re.fullmatch("[0-9a-f]{40}", tree):
        raise HarnessError(f"expected a pinned spec tree id, got {tree!r}")
    return tree


def references(tasks: Path | None = None) -> dict[str, set[str]]:
    """All trees needed by the scoring host, including the drivers and JSON-only EELS references."""
    import json

    import yaml
    trees = {repo: {shared} for repo, (_, shared) in BASES.items()}
    trees[EL].add(DEFAULT_EEST)
    directories = task_index(tasks).values() if tasks is not None else (C.task_dir(t) for t in C.all_tasks())
    for directory in directories:
        cfg = yaml.safe_load((directory / "task.yaml").read_bytes())
        for name, key in ((EL, "eest_tree"), (CL, "pyspec_tree")):
            if key in cfg:
                trees[name].add(check_tree(cfg[key]))
        for path in directory.glob("*.json"):
            data = json.loads(path.read_bytes())
            if isinstance(data, dict) and data.get("eels_tree") is not None:
                trees[EL].add(check_tree(data["eels_tree"]))
    return trees


def _git(repo: Path, *args: str) -> bytes:
    result = subprocess.run(["git", "-C", repo, *args], capture_output=True)
    if result.returncode:
        raise HarnessError(f"git {args[0]} in {repo}: {result.stderr.decode(errors='replace')[-500:]}")
    return result.stdout


def export_patches(vendor: Path, out: Path) -> None:
    """One-time migration. Look up objects by id even if the old refs moved since the snapshot."""
    if out.resolve().is_relative_to(REPO):
        raise ValueError("private spec patches belong outside the harness checkout")
    out.mkdir(parents=True, mode=0o700)
    for repo, trees in references().items():
        base, common = BASES[repo]
        (out / repo).mkdir()
        for tree in sorted(trees):
            patch = _git(vendor / repo, "diff", "--binary", "--full-index", "--no-renames", "--no-ext-diff",
                         "--no-textconv", "--no-color", "--src-prefix=a/", "--dst-prefix=b/",
                         base if tree == common else common, tree, "--")
            (out / repo / f"{tree}.patch").write_bytes(patch)


def reconstruct(repo: str, tree: str, dest: Path | None = None, *, vendor: Path = REPO / "vendor",
                patches: Path = SPEC_PATCHES) -> None:
    """Apply in an isolated index and verify the exact tree, including executable bits, before exporting."""
    base, common = BASES[repo]
    check_tree(tree)
    try:
        objects = _git(vendor / repo, "rev-parse", "--path-format=absolute", "--git-path", "objects").strip()
        with tempfile.TemporaryDirectory(prefix="spec-index-") as tmp:
            index = Path(tmp)
            _git(index, "init", "--bare", "-q")
            (index / "objects/info/alternates").write_bytes(objects + b"\n")
            _git(index, "read-tree", base)
            for target in dict.fromkeys((common, tree)):
                patch = patches / repo / f"{target}.patch"
                if not patch.is_file():
                    raise HarnessError(f"missing private spec patch {patch}")
                if patch.stat().st_size:
                    _git(index, "apply", "--cached", "--whitespace=nowarn", str(patch.resolve()))
                actual = _git(index, "write-tree").decode().strip()
                if actual != target:
                    raise HarnessError(f"{repo} tree mismatch: expected {target}, got {actual}")
            if dest is not None:
                with subprocess.Popen(["git", "-C", index, "archive", tree], stdout=subprocess.PIPE) as arc:
                    subprocess.run(["tar", "-x", "-C", dest], stdin=arc.stdout, check=True)
                    if arc.wait():
                        raise HarnessError(f"git archive failed for {repo} {tree}")
    except (OSError, subprocess.SubprocessError) as exc:
        raise HarnessError(f"cannot reconstruct {repo} {tree}: {exc}") from exc


def spec_tree(repo: str, tree: str) -> Path:
    """Only a verified, atomically installed tree can satisfy this cache key."""
    dest = SPEC_CACHE / repo / check_tree(tree)

    def build(tmp: Path) -> None:
        tmp.chmod(0o700)
        reconstruct(repo, tree, tmp)
        (tmp / ".exported").write_text(tree + "\n")

    return build_once(dest, lambda d: (d / ".exported").is_file() and (d / ".exported").read_text().strip() == tree, build)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify", help="rebuild and verify all trees in temporary indexes, ignoring caches")
    sub.add_parser("prepare", help="install the driver's Python environment on its original patched tree")
    args = parser.parse_args()
    C.require_dataset()
    if args.cmd == "prepare":
        subprocess.run(["uv", "sync", "--frozen", "--python", "3.12"], cwd=spec_tree(EL, DEFAULT_EEST),
                       env={k: v for k, v in os.environ.items() if k not in ("UV_PROJECT_ENVIRONMENT", "VIRTUAL_ENV")},
                       check=True)
        return
    for repo, trees in references().items():
        for tree in sorted(trees):
            reconstruct(repo, tree)
        print(f"{repo}: verified {len(trees)} trees")


if __name__ == "__main__":
    main()
