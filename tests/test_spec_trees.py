"""Spec reconstruction must work with no old refs, no fork objects and no network."""
import json
import subprocess
from pathlib import Path

import pytest
import yaml
from conftest import git_init_repo, git_run

from eip_bench import config
from eip_bench.errors import HarnessError
from eip_bench.workspace import specs


def test_all_references_are_pinned():
    for repo, (pin, _) in specs.BASES.items():
        assert git_run("rev-parse", f"HEAD:vendor/{repo}", cwd=config.REPO) == pin
    assert "ethereum/eip-bench-" not in (config.REPO / ".gitmodules").read_text()
    for t in config.all_tasks():
        cfg = yaml.safe_load((config.task_dir(t) / "task.yaml").read_text())
        assert not {"eest_branch", "pyspec_branch"}.intersection(cfg)
        oracles = set()
        for p in config.task_dir(t).glob("*.json"):
            data = json.loads(p.read_bytes())
            if isinstance(data, dict):
                assert "eels_branch" not in data
                if data.get("eels_tree"):
                    oracles.add(data["eels_tree"])
        if cfg.get("eest_tree"):
            oracles.add(cfg["eest_tree"])
        assert len(oracles) <= 1, t
    for trees in specs.references().values():
        assert trees and all(specs.check_tree(t) for t in trees)


def test_private_binary_patches_reconstruct_exact_tree(tmp_path, monkeypatch):
    name = specs.EL
    old = git_init_repo(tmp_path / "old" / name, {"file": "base\n", "removed": "gone"})
    pin = git_run("rev-parse", "HEAD", cwd=old)
    vendor = tmp_path / "upstream"
    vendor.mkdir()
    git_run("clone", "-q", "--no-local", str(old), name, cwd=vendor)
    git_run("remote", "remove", "origin", cwd=vendor / name)

    def tree():
        git_run("add", "-A", cwd=old)
        return git_run("write-tree", cwd=old)

    (old / "file").write_text("common\n")
    common = tree()
    (old / "file").chmod(0o755)
    (old / "removed").unlink()
    (old / "fixture").write_bytes(b"\0\xfe\xff")
    target = tree()
    monkeypatch.setitem(specs.BASES, name, (pin, common))
    monkeypatch.setattr(specs, "references", lambda: {name: {common, target}})
    patches = tmp_path / "private"
    specs.export_patches(old.parent, patches)
    assert subprocess.run(["git", "cat-file", "-e", target], cwd=vendor / name).returncode != 0

    out = tmp_path / "out"
    out.mkdir()
    specs.reconstruct(name, target, out, vendor=vendor, patches=patches)
    assert (out / "fixture").read_bytes() == b"\0\xfe\xff"
    assert (out / "file").read_text() == "common\n" and (out / "file").stat().st_mode & 0o111
    assert not (out / "removed").exists()
    assert git_run("status", "--porcelain", cwd=vendor / name) == ""

    patch = patches / name / f"{target}.patch"
    patch.write_bytes(b"")
    with pytest.raises(HarnessError, match="tree mismatch"):
        specs.reconstruct(name, target, vendor=vendor, patches=patches)
    patch.unlink()
    with pytest.raises(HarnessError, match="missing private"):
        specs.reconstruct(name, target, vendor=vendor, patches=patches)
    with pytest.raises(HarnessError, match="pinned spec tree"):
        specs.reconstruct(name, "origin/main", vendor=vendor, patches=patches)


def test_spec_cache_isolated_by_tree(tmp_path, monkeypatch):
    def rebuild(repo: str, tree: str, dest: Path):
        (dest / "example").write_text(tree)

    monkeypatch.setattr(specs, "SPEC_CACHE", tmp_path)
    monkeypatch.setattr(specs, "reconstruct", rebuild)
    first = specs.spec_tree(specs.CL, "1" * 40)
    second = specs.spec_tree(specs.CL, "2" * 40)
    assert (first / "example").read_text() != (second / "example").read_text()
    assert specs.spec_tree(specs.CL, "1" * 40) == first
