"""The hive binary is keyed by the Hive base tree (audit L4, #339): sandbox/build-hive.sh writes
$EIPBENCH_WORK/bin/<hive_tree().name> (the pin and the patch hash) and the Hive scorer runs the binary of its own
checkout's tree. With one shared bin/hive, a second checkout on the host (a rescore checkout next to a deploy) silently
replaced the first one's binary. Offline: fake `uv` and `go` on PATH, no Docker."""
import os
import subprocess
from pathlib import Path

import pytest

from eip_bench.errors import HarnessError
from eip_bench.hive import runner
from eip_bench.runtime import preflight
from eip_bench.workspace import base_trees as bases

REPO = Path(__file__).resolve().parents[1]
BUILD_HIVE = REPO / "sandbox" / "build-hive.sh"
TREE_NAME = "hive-e1ad81006c63+73cc16259abc"   # hive_tree().name at the current pin and patches/hive/eip-bench.patch


def _build_hive(tmp_path: Path, tree: Path, work: Path) -> subprocess.CompletedProcess:
    """sandbox/build-hive.sh with a fake `uv` that prints `tree` (as hive_tree() does) and a fake `go` that writes the
    name of the directory it builds in to its -o file."""
    fake = tmp_path / "fakebin"
    fake.mkdir(exist_ok=True)
    (fake / "uv").write_text(f"#!/bin/sh\nprintf '%s\\n' '{tree}'\n")
    (fake / "go").write_text('#!/bin/sh\n[ "$1" = build ] && [ "$2" = -o ] || exit 2\nbasename "$PWD" > "$3"\n')
    for f in ("uv", "go"):
        (fake / f).chmod(0o755)
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "EIPBENCH_WORK": str(work)}
    return subprocess.run(["bash", str(BUILD_HIVE)], env=env, capture_output=True, text=True, timeout=60)


def test_build_hive_names_the_binary_after_its_base_tree(tmp_path, monkeypatch):
    work, tree = tmp_path / "work", tmp_path / "bases" / TREE_NAME
    tree.mkdir(parents=True)
    r = _build_hive(tmp_path, tree, work)
    assert r.returncode == 0, r.stdout + r.stderr
    binary = work / "bin" / TREE_NAME
    assert binary.read_text().strip() == TREE_NAME                        # built in that tree
    assert [p.name for p in (work / "bin").iterdir()] == [TREE_NAME]      # no bin/hive, no temp file left
    assert r.stdout.strip() == f"hive: {tree} -> {binary}"
    monkeypatch.setattr(runner, "WORK", work)
    monkeypatch.setattr(bases, "hive_tree", lambda: tree)
    assert runner.hive_bin() == binary                                     # the one the scorer runs


def test_checkouts_with_other_hive_bases_keep_their_own_binary(tmp_path, monkeypatch):
    work = tmp_path / "work"
    trees = [tmp_path / "bases" / name for name in (TREE_NAME, "hive-e1ad81006c63+0123456789ab")]
    for t in trees:
        t.mkdir(parents=True)
        r = _build_hive(tmp_path, t, work)
        assert r.returncode == 0, r.stdout + r.stderr
    monkeypatch.setattr(runner, "WORK", work)
    for t in trees:   # the second build left the first checkout's binary alone
        monkeypatch.setattr(bases, "hive_tree", lambda t=t: t)
        assert runner.hive_bin().read_text().strip() == t.name


def test_missing_binary_is_an_infra_error_that_names_the_build_command(tmp_path, monkeypatch):
    """No binary for this checkout's base tree: a HarnessError before any Hive starts, even when the old shared
    bin/hive or another base tree's binary is there."""
    work, tree = tmp_path / "work", tmp_path / TREE_NAME
    (tree / "clients" / "go-ethereum").mkdir(parents=True)
    (work / "bin").mkdir(parents=True)
    for other in ("hive", "hive-e1ad81006c63+0123456789ab"):
        (work / "bin" / other).write_text("")
    monkeypatch.setattr(runner, "WORK", work)
    monkeypatch.setattr(bases, "hive_tree", lambda: tree)
    monkeypatch.setattr(runner, "ensure_image", lambda kind, src: ("eipbench/cand-geth:x", None, None))
    monkeypatch.setattr(preflight, "pin_docker_host", lambda: None)
    monkeypatch.setattr(runner, "register", lambda *a: None)
    monkeypatch.setattr(runner, "_quiet", lambda *a, **k: "")
    started = []
    monkeypatch.setattr(runner, "popen_group", lambda cmd, **k: started.append(cmd))
    with pytest.raises(HarnessError, match=r"sandbox/build-hive\.sh") as e:
        runner.build_candidate(tmp_path / "src", "att-1", memory_bytes=1 << 30)
    assert str(work / "bin" / TREE_NAME) in str(e.value) and str(runner.REPO) in str(e.value)
    assert started == []


def test_tree_name_is_the_current_hive_base_tree():
    """TREE_NAME is the name hive_tree() gives the current pin and patches: a change of patches/hive/eip-bench.patch
    renames the binary, which every scoring host builds again with sandbox/build-hive.sh."""
    from eip_bench.config import HIVE_PATCHES, HIVE_PIN, PATCHES
    sha, patch_hash = bases.export_id(HIVE_PIN, [PATCHES / "hive" / f"{p}.patch" for p in HIVE_PATCHES]).split("+")
    assert TREE_NAME == f"hive-{sha[:12]}+{patch_hash}"
