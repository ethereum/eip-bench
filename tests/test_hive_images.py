"""The one candidate-image builder (pair.build.ensure_image): content-addressed tag, cache reuse, one failure classifier.
Offline: rsync runs for real, `docker` is faked."""
import re
import subprocess
from pathlib import Path

import pytest

from eip_bench.devnet import image_build as B
from eip_bench.errors import HarnessError

REPO = Path(__file__).resolve().parents[1]


def _tree(root: Path) -> Path:
    (root / "core").mkdir(parents=True)
    (root / "go.mod").write_text("module x\n")
    (root / "core/a.go").write_text("package core\n")
    (root / "build").mkdir()
    (root / "build/ci.go").write_text("package main\n")    # in the image: `make geth` runs build/ci.go
    return root


@pytest.fixture
def docker(monkeypatch, tmp_path):
    """Fake docker: `images` is the set of existing tags; `build` decides a `docker build` outcome."""
    state = {"images": set(), "built": [], "ctx_files": [], "build": lambda: subprocess.CompletedProcess([], 0, "", "")}
    real = subprocess.run
    monkeypatch.setattr(B, "WORK", tmp_path / "work")

    def run(cmd, **kw):
        if cmd[0] != "docker":
            return real(cmd, **kw)
        if cmd[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0 if cmd[3] in state["images"] else 1, "", "")
        assert cmd[1] == "build"
        tag, ctx = cmd[cmd.index("-t") + 1], Path(cmd[-1])
        state["ctx_files"] = sorted(p.relative_to(ctx).as_posix() for p in ctx.rglob("*") if p.is_file())
        r = state["build"]()
        if not r.returncode:
            state["images"].add(tag)
            state["built"].append(tag)
        return r
    monkeypatch.setattr(B.subprocess, "run", run)
    return state


def test_tag_is_content_addressed_and_cached(docker, tmp_path):
    src = _tree(tmp_path / "geth")
    tag, _, hit = B.ensure_image("geth", src)
    assert re.fullmatch(r"eipbench/cand-geth:[0-9a-f]{16}", tag) and not hit
    assert docker["ctx_files"] == ["build/ci.go", "core/a.go", "go.mod"]
    # what the excludes drop never reaches the image, so it does not change the tag either
    for junk in (".git/HEAD", "build/bin/geth", "core/__pycache__/x.pyc"):
        (src / junk).parent.mkdir(parents=True, exist_ok=True)
        (src / junk).write_text("x")
    assert B.ensure_image("geth", src)[1:] == (0.0, True) and B.ensure_image("geth", src)[0] == tag
    assert docker["built"] == [tag]                       # built once
    (src / "core/a.go").write_text("package core // changed\n")
    assert B.ensure_image("geth", src)[0] != tag


def test_built_and_reused_images_are_recorded_for_the_rows_provenance(docker, tmp_path, monkeypatch):
    """L5 (#363): the image ensure_image hands out, built or reused, is recorded (lifecycle.image_used)."""
    seen = []
    monkeypatch.setattr(B, "image_used", seen.append)
    src = _tree(tmp_path / "geth")
    tag = B.ensure_image("geth", src)[0]
    assert B.ensure_image("geth", src)[0] == tag and docker["built"] == [tag] and seen == [tag, tag]


def test_tag_follows_the_dockerfile(docker, tmp_path, monkeypatch):
    src = _tree(tmp_path / "geth")
    tag = B.ensure_image("geth", src)[0]
    df = tmp_path / "Dockerfile"
    df.write_text(B.DOCKERFILES["geth"].read_text() + "# changed\n")
    monkeypatch.setitem(B.DOCKERFILES, "geth", df)
    assert B.ensure_image("geth", src)[0] != tag


def test_symlink_target_is_part_of_the_hash(tmp_path):
    src = _tree(tmp_path / "t")
    (src / "l").symlink_to("go.mod")
    h = B.tree_hash(src)
    (src / "l").unlink()
    (src / "l").symlink_to("core/a.go")
    assert B.tree_hash(src) != h


@pytest.mark.parametrize("log,exc", [
    ("ERROR: failed to solve: process \"/bin/sh -c make geth\" did not complete successfully: exit code: 2\n"
     "core/vm/x.go:12:2: undefined: foo", B.CandidateBuildError),
    ("ERROR: failed to do request: dial tcp: lookup registry-1.docker.io: no such host", HarnessError),
    ("go: downloading x: Get https://proxy.golang.org/...: dial tcp 1.2.3.4:443: i/o timeout", HarnessError),
    ("Cannot connect to the Docker daemon at unix:///var/run/docker.sock", HarnessError),
])
def test_build_failures_classified(docker, tmp_path, log, exc):
    docker["build"] = lambda: subprocess.CompletedProcess([], 1, "", log)
    with pytest.raises(exc) as ei:
        B.ensure_image("geth", _tree(tmp_path / "geth"))
    assert exc is HarnessError or not isinstance(ei.value, HarnessError)
    assert not docker["images"]


def test_build_timeout_and_missing_tree_are_harness(docker, tmp_path):
    def slow():
        raise subprocess.TimeoutExpired("docker build", 1)
    docker["build"] = slow
    with pytest.raises(HarnessError, match="exceeded"):
        B.ensure_image("geth", _tree(tmp_path / "geth"), timeout=1)
    with pytest.raises(HarnessError, match="rsync"):
        B.ensure_image("geth", tmp_path / "missing")


def test_base_images_pinned_by_digest():
    """The scored geth binary and the Hive client image must not change with a registry's `latest`."""
    for df in (B.DOCKERFILES["geth"], REPO / "src/eip_bench/hive/Dockerfile.local"):
        froms = [ln.split()[1] for ln in df.read_text().splitlines() if ln.startswith("FROM ")]
        external = [f for f in froms if f != "__CAND_IMAGE__"]
        assert external and all(re.search(r"@sha256:[0-9a-f]{64}$", f) for f in external), (df, froms)
