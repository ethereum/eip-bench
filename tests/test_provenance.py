"""Where a scored row comes from (eip_bench.runtime.provenance): the harness checkout (commit, dirty flag, tree hash,
deploy stamp), the task's scoring inputs (tests.json, hidden data manifest), the Docker images the row's scoring used
(the clients' scoring images and every image a component of the pass recorded as it used it), the `provenance`
plugin's row field and strict mode (on unless EIPBENCH_REQUIRE_CLEAN turns it off)."""
import asyncio
import hashlib
import json
import os
import subprocess
from types import SimpleNamespace

import pytest
from conftest import make_raising
from inspect_ai.util import Store

from eip_bench.runtime import provenance as prov

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]


def _tree(root):
    for rel, text in {"src/a.py": "x = 1\n", "tasks/t/tests.json": "{}", "patches/p.patch": "", "sandbox/s.sh": "echo\n",
                      "tests/test_a.py": "", "docs/d.md": "doc"}.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def _git_init(root):
    (root / ".gitignore").write_text(".eipbench-deploy.json\n__pycache__/\n")
    for cmd in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "base"]):
        subprocess.run([*GIT, *cmd], cwd=root, check=True, capture_output=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def test_tree_hash_is_the_content_of_the_deployed_dirs(tmp_path):
    root = _tree(tmp_path)
    h = prov.tree_hash(root)
    assert h == prov.tree_hash(root) and len(h) == 64
    for junk in ("src/__pycache__/a.cpython-312.pyc", "tasks/t/.venv/x.py", "tasks/.DS_Store", "docs/other.md", ".venv/y"):
        (root / junk).parent.mkdir(parents=True, exist_ok=True)
        (root / junk).write_text("junk")
    os.utime(root / "src/a.py", (1, 1))
    assert prov.tree_hash(root) == h      # caches, venvs, Finder files, times and what lies outside TREE_DIRS
    (root / "src/a.py").write_text("x = 2\n")
    assert prov.tree_hash(root) != h
    (root / "src/a.py").write_text("x = 1\n")
    assert prov.tree_hash(root) == h
    (root / "src/a.py").rename(root / "src/b.py")
    assert prov.tree_hash(root) != h      # a file's path is part of it


def test_harness_commit_dirty_flag_and_deploy_stamp(tmp_path):
    root = _tree(tmp_path)
    assert prov.git_state(root) == (None, None)
    h = prov.harness(root)
    assert (h["commit"], h["dirty"], h["tree_commit"]) == (None, None, None) and "deploy" not in h
    head = _git_init(root)
    h = prov.harness(root)
    assert (h["commit"], h["dirty"], h["tree_commit"], h["tree"]) == (head, False, head, prov.tree_hash(root))
    # an rsync deploy of another commit: HEAD stays where it was, and the stamp (gitignored) names what was deployed
    (root / "src/a.py").write_text("x = 2\n")
    stamp = {"commit": "c" * 40, "tree": prov.tree_hash(root), "deployed_at": "2026-12-14T20:00:00+00:00"}
    (root / prov.STAMP).write_text(json.dumps(stamp))
    h = prov.harness(root)
    assert (h["commit"], h["dirty"], h["deploy"], h["tree_commit"]) == (head, True, stamp, "c" * 40)
    (root / "src/a.py").write_text("x = 3\n")           # edited after the deploy: the stamp no longer describes the tree
    h = prov.harness(root)
    assert h["dirty"] and h["deploy"] == stamp and h["tree_commit"] is None
    (root / prov.STAMP).write_text("{not json")
    h = prov.harness(root)
    assert "error" in h["deploy"] and h["tree_commit"] is None
    (root / prov.STAMP).unlink()
    (root / "src/a.py").write_text("x = 1\n")
    (root / "tasks/new.json").write_text("{}")           # an untracked file is a change too
    assert prov.git_state(root) == (head, True)


def test_task_inputs_hash_tests_json_and_the_hidden_data_manifest(tmp_path, monkeypatch):
    from eip_bench import config as cfg
    monkeypatch.setattr(cfg, "WORK", tmp_path)
    task = "multi-proposer-braid"
    got = prov.task_inputs(task)
    assert got["tests_json"] == hashlib.sha256((cfg.task_dir(task) / "tests.json").read_bytes()).hexdigest()
    assert got["task_files"] == prov.task_files(task) and len(got["task_files"]) == 64
    assert got["hidden"] == {"dirs": [], "files": 0, "manifest": hashlib.sha256(b"").hexdigest()}
    vec = cfg.task_data(task, "cl-vectors") / "minimal" / "case" / "pre.ssz_snappy"
    vec.parent.mkdir(parents=True)
    vec.write_bytes(b"abc")
    one = prov.task_inputs(task)["hidden"]
    assert one["files"] == 1 and one["dirs"] == [cfg.task_data(task, "cl-vectors").relative_to(tmp_path).as_posix()]
    assert prov.task_inputs(task, tmp_path / "elsewhere")["hidden"] == got["hidden"]   # another work dir: none there
    os.utime(vec, (1, 1))
    assert prov.task_inputs(task)["hidden"] == one       # names and sizes, not times
    vec.write_bytes(b"abcd")
    assert prov.task_inputs(task)["hidden"]["manifest"] != one["manifest"]


def test_the_suite_runs_with_strict_mode_off():
    """tests/conftest.py: CI checks out a pull request's merge commit, which no remote branch contains."""
    assert os.environ[prov.STRICT_ENV] == "0" and not prov.strict()


@pytest.mark.strict_mode
@pytest.mark.parametrize("value,on", [(None, True), ("", True), ("1", True), ("yes", True), ("anything", True),
                                      ("0", False), ("false", False), ("No", False), (" off ", False)])
def test_strict_mode_is_on_unless_turned_off(value, on, monkeypatch):
    """L5 (#363): strict mode is the default. Only 0, false, no or off (any case) turns it off, for development."""
    if value is None:
        monkeypatch.delenv(prov.STRICT_ENV, raising=False)
    else:
        monkeypatch.setenv(prov.STRICT_ENV, value)
    assert prov.strict() is on


@pytest.mark.strict_mode
def test_strict_mode_refuses_a_tree_of_no_known_commit(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    _git_init(root)
    real = prov.tree_hash
    monkeypatch.setenv(prov.STRICT_ENV, "off")
    monkeypatch.setattr(prov, "tree_hash", lambda root: pytest.fail("strict mode is off: nothing is computed"))
    (root / "src/a.py").write_text("x = 2\n")
    prov.require_clean(root)
    monkeypatch.setattr(prov, "tree_hash", real)
    monkeypatch.setattr(prov, "remote_branches", lambda root, commit: ["origin/main"])   # pushed (see the next test)
    monkeypatch.delenv(prov.STRICT_ENV)                   # unset: strict
    with pytest.raises(RuntimeError, match=r"strict mode: refusing .* no deploy stamp .*EIPBENCH_REQUIRE_CLEAN=0 turns"):
        prov.require_clean(root)
    (root / prov.STAMP).write_text(json.dumps({"commit": "c" * 40, "tree": prov.tree_hash(root)}))
    prov.require_clean(root)                              # dirty, but its deploy stamp matches the tree
    (root / prov.STAMP).unlink()
    (root / "src/a.py").write_text("x = 1\n")
    prov.require_clean(root)                              # a clean checkout


@pytest.mark.strict_mode
def test_strict_mode_refuses_a_commit_no_remote_tracking_branch_contains(tmp_path, monkeypatch):
    """C2 (#311): the scored tree's commit must be pushed, so that a remote-tracking branch of the checkout contains it
    (`git branch -r --contains`). A commit only this checkout has, or one it does not have at all, is refused."""
    root = _tree(tmp_path / "checkout")
    head = _git_init(root)
    monkeypatch.delenv(prov.STRICT_ENV, raising=False)   # strict by default
    assert prov.remote_branches(root, head) == []
    with pytest.raises(RuntimeError, match=f"refusing to score .* commit {head[:12]} is on no remote-tracking branch"):
        prov.require_clean(root)
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True, capture_output=True)
    for cmd in (["remote", "add", "origin", str(remote)], ["push", "-q", "origin", "HEAD:refs/heads/main"],
                ["fetch", "-q", "origin"]):
        subprocess.run([*GIT, *cmd], cwd=root, check=True, capture_output=True)
    assert prov.remote_branches(root, head) == ["origin/main"]
    prov.require_clean(root)
    (root / "src/a.py").write_text("x = 2\n")            # deployed by a stamp that names a commit this checkout lacks
    (root / prov.STAMP).write_text(json.dumps({"commit": "c" * 40, "tree": prov.tree_hash(root)}))
    assert prov.harness(root)["tree_commit"] == "c" * 40 and prov.remote_branches(root, "c" * 40) is None
    with pytest.raises(RuntimeError, match="cannot be checked against the remote-tracking branches"):
        prov.require_clean(root)


@pytest.mark.strict_mode
def test_run_replay_and_rescore_refuse_in_strict_mode(tmp_path, monkeypatch):
    import eip_bench.__main__ as cli
    from eip_bench.runtime import benchmark
    monkeypatch.delenv(prov.STRICT_ENV, raising=False)   # strict by default
    monkeypatch.setattr(prov, "harness", lambda root=None: {"commit": "a" * 40, "dirty": True, "tree": "f" * 64,
                                                             "tree_commit": None})
    with pytest.raises(RuntimeError, match="refusing to score"):
        cli._rescore([str(tmp_path / "run.eval")])
    with pytest.raises(RuntimeError, match=r"preflight failed \(nothing started\)(.|\n)*refusing to score"):
        benchmark._prepare_host(["direct"], None)


def test_every_scoring_pass_runs_provenance():
    from eip_bench.runtime.benchmark import _plugin_names
    assert _plugin_names("cl,pair", False) == ["cl", "pair", "provenance"]
    assert _plugin_names("provenance,cl", False) == ["cl", "provenance"]   # last: after the images of the pass
    assert _plugin_names("", True)[-1] == "provenance" and _plugin_names("", False).count("provenance") == 1


def test_provenance_plugin_fills_the_rows_provenance(tmp_path, monkeypatch):
    from eip_bench import config as cfg
    from eip_bench.config import GETH_IMAGE
    from eip_bench.hive.runner import CONSUME_IMAGE, HIVEPROXY_IMAGE
    from eip_bench.plugins import protocol as P
    from eip_bench.reporting.headline import row_from_sample
    monkeypatch.setattr(cfg, "WORK", tmp_path)
    task = "access-list-cap"
    fx = cfg.fixtures_dir(task) / "state_tests" / "a.json"
    fx.parent.mkdir(parents=True)
    fx.write_text("{}")
    state = SimpleNamespace(store=Store(), metadata={"task": task})
    P.store_set(state, "row", {"task": task, "layers": ["el"], "run": str(tmp_path)})
    P.set_active_plugins(["direct", "hive", "provenance"])
    try:
        s = asyncio.run(P.load_plugins()["provenance"].factory()(state, None))
    finally:
        P.set_active_plugins(None)
    row = row_from_sample(SimpleNamespace(store=dict(state.store.items()), scores={"provenance": s}))
    p = row["provenance"]
    assert set(p) == {"at", "harness", "task", "images", "plugins", "dataset"}
    assert p["dataset"] == json.loads(cfg.PIN.read_bytes())["revision"]
    assert p["plugins"] == ["direct", "hive", "provenance"]
    assert list(p["images"]) == [GETH_IMAGE, HIVEPROXY_IMAGE, CONSUME_IMAGE]     # Docker is not asked (conftest)
    assert all("not asked in offline tests" in i["error"] for i in p["images"].values())
    assert p["harness"]["tree"] == prov.tree_hash() and s.value == int(p["harness"]["tree_commit"] is not None)
    assert p["task"]["hidden"] == {**p["task"]["hidden"], "dirs": [f"fixtures/{task}"], "files": 1}
    assert "provenance" not in (row.get("plugins") or {})
    assert row["testset"] == prov.testset(task, p["task"]) and row["testset"]["version"] == prov.read_lock()["version"]


def _fake_docker(missing=()):
    """A fake `docker image inspect`: every image is there (its id made from its tag) except `missing`."""
    calls = []

    def run(*args):
        assert args[:2] == ("image", "inspect")
        tag = args[2]
        calls.append(tag)
        if tag in missing:
            return subprocess.CompletedProcess(["docker", *args], 1, "[]\n", f"Error: No such image: {tag}")
        repo = tag.rsplit(":", 1)[0]
        d = {"Id": "sha256:" + hashlib.sha256(tag.encode()).hexdigest(),
             "RepoDigests": [f"{repo}@sha256:{'e' * 64}", f"{repo}@sha256:{'d' * 64}"]}
        return subprocess.CompletedProcess(["docker", *args], 0, json.dumps([d]), "")
    return run, calls


def test_images_are_the_scoring_images_of_the_rows_clients_and_hives(monkeypatch):
    """C2 (#311): a row records the id and repo digests of each Docker image it is scored with: the scoring images of
    the clients its task uses, and Hive's proxy and consume images when the task has Hive. Docker is faked."""
    from eip_bench.clients import lighthouse, nethermind, reth, select
    from eip_bench.config import GETH_IMAGE, PRYSM_CL_IMAGE, PRYSM_IMAGE
    from eip_bench.hive.runner import CONSUME_IMAGE, HIVEPROXY_IMAGE
    run, calls = _fake_docker(missing={CONSUME_IMAGE})
    monkeypatch.setattr(prov, "_docker", run)
    el, cl = "access-list-cap", "activation-queue-cap"       # an EL task with Hive, a CL-only task
    got = prov.images(el)
    assert list(got) == [GETH_IMAGE, HIVEPROXY_IMAGE, CONSUME_IMAGE] and calls == list(got)
    assert got[GETH_IMAGE] == {"id": "sha256:" + hashlib.sha256(GETH_IMAGE.encode()).hexdigest(),
                               "repo_digests": [f"eipbench/geth@sha256:{'d' * 64}", f"eipbench/geth@sha256:{'e' * 64}"]}
    assert got[CONSUME_IMAGE] == {"error": f"Error: No such image: {CONSUME_IMAGE}"}
    assert list(prov.images(cl)) == [GETH_IMAGE, PRYSM_IMAGE, PRYSM_CL_IMAGE]
    assert list(prov.images(el, select("reth", "prysm"))) == [reth.IMAGE, reth.RUNTIME_IMAGE, HIVEPROXY_IMAGE,
                                                               CONSUME_IMAGE]
    assert list(prov.images(cl, select("nethermind", "lighthouse"))) == [nethermind.SCORE_IMAGE, lighthouse.IMAGE,
                                                                       lighthouse.TOOLCHAIN_IMAGE]
    monkeypatch.setattr(prov, "_docker", lambda *a: subprocess.CompletedProcess(["docker", *a], 0, "not json", ""))
    assert prov.image(GETH_IMAGE) == {"error": "docker image inspect: unreadable output"}
    monkeypatch.setattr(prov, "_docker", make_raising(subprocess.TimeoutExpired(["docker"], 120)))
    assert "TimeoutExpired" in prov.image(GETH_IMAGE)["error"]


def test_provenance_plugin_records_the_images_of_the_runs_clients(tmp_path, monkeypatch):
    from eip_bench.clients import reth
    from eip_bench.hive.runner import CONSUME_IMAGE, HIVEPROXY_IMAGE
    from eip_bench.plugins import protocol as P
    monkeypatch.setattr(prov, "_docker", _fake_docker()[0])
    (tmp_path / "result.json").write_text(json.dumps({"clients": {"el": "reth", "cl": "prysm"}}))
    state = SimpleNamespace(store=Store(), metadata={"task": "access-list-cap"})
    P.store_set(state, "run", str(tmp_path))
    s = asyncio.run(P.load_plugins()["provenance"].factory()(state, None))
    imgs = s.metadata["data"]["provenance"]["images"]
    assert list(imgs) == [reth.IMAGE, reth.RUNTIME_IMAGE, HIVEPROXY_IMAGE, CONSUME_IMAGE]
    assert f"{reth.IMAGE} {imgs[reth.IMAGE]['id'][:19]}" in s.explanation


def test_provenance_cli_prints_the_tree_hash_a_deploy_stamps(tmp_path, capsys):
    root = _tree(tmp_path)
    prov.main(["--root", str(root)])
    out = json.loads(capsys.readouterr().out)
    assert out["harness"]["tree"] == prov.tree_hash(root) and out["harness"]["commit"] is None


def test_provenance_plugin_lists_every_image_the_pass_used(monkeypatch):
    """L5 (#363): the images the components of the pass recorded as they used them (a candidate image, the proxy image
    a Hive dev server built, ...) are in the row with the id they had then, after the clients' scoring images, which
    are inspected when the pass reaches the plugin. An error never replaces an id."""
    from eip_bench.config import GETH_IMAGE
    from eip_bench.hive.runner import CONSUME_IMAGE, HIVEPROXY_IMAGE
    from eip_bench.plugins import protocol as P
    monkeypatch.setattr(prov, "_docker", _fake_docker(missing={CONSUME_IMAGE})[0])
    state = SimpleNamespace(store=Store(), metadata={"task": "access-list-cap"})
    cand = "eipbench/cand-geth:0123456789abcdef"
    P.note_images(state, {cand: {"id": "sha256:" + "1" * 64, "repo_digests": []},
                          HIVEPROXY_IMAGE: {"id": "sha256:" + "2" * 64, "repo_digests": []},
                          GETH_IMAGE: {"error": "Error: a transient inspect failure"}})
    s = asyncio.run(P.load_plugins()["provenance"].factory()(state, None))
    imgs = s.metadata["data"]["provenance"]["images"]
    assert list(imgs) == [GETH_IMAGE, HIVEPROXY_IMAGE, CONSUME_IMAGE, cand]
    assert imgs[cand]["id"] == "sha256:" + "1" * 64 and imgs[HIVEPROXY_IMAGE]["id"] == "sha256:" + "2" * 64
    assert imgs[GETH_IMAGE]["id"] == "sha256:" + hashlib.sha256(GETH_IMAGE.encode()).hexdigest()
    assert f"{cand} sha256:111111111111" in s.explanation


@pytest.fixture
def used(monkeypatch):
    """The images the scorers hand out, as lifecycle.image_used records them (the builders import it when called)."""
    from eip_bench.devnet import image_build
    from eip_bench.runtime import lifecycle
    seen: list[str] = []
    monkeypatch.setattr(lifecycle, "image_used", seen.append)
    monkeypatch.setattr(image_build, "image_used", seen.append)
    return seen


@pytest.mark.parametrize("kind", ["geth", "prysm"])
def test_the_geth_and_prysm_candidate_images_are_recorded(kind, used, tmp_path, monkeypatch):
    """L5 (#363): devnet.image_build.ensure_image records the image it hands out, a cached one too (a build is
    tests/test_hive_images.py's). Docker is faked."""
    from eip_bench.devnet import image_build as ib
    monkeypatch.setattr(ib, "WORK", tmp_path / "work")
    monkeypatch.setattr(ib, "image_exists", lambda tag: True)
    src = tmp_path / "src"
    src.mkdir()
    (src / "go.mod").write_text("module x\n")
    tag, _, hit = ib.ensure_image(kind, src)
    assert hit and tag.startswith(f"eipbench/cand-{kind}:") and used == [tag]


def test_the_nethermind_reth_and_lighthouse_candidate_images_are_recorded(used, tmp_path, monkeypatch):
    """L5 (#363): Nethermind's candidate image, Reth's and Lighthouse's devnet image are recorded when handed out (here
    from the cache), and so is the image every Lighthouse scoring container starts from: the warmed one, built per
    host, which the clients' scoring images do not name. Docker is faked."""
    from eip_bench import config as cfg
    from eip_bench.clients import lighthouse as LH
    from eip_bench.clients import nethermind as N
    from eip_bench.clients import reth as R
    from eip_bench.devnet import image_build as ib
    from eip_bench.scorers import cargo_cache as GC
    for m in (cfg, N, R):
        monkeypatch.setattr(m, "WORK", tmp_path / "work")
    monkeypatch.setattr(ib, "image_exists", lambda tag: True)
    monkeypatch.setattr(N, "image_id", lambda: "sha256:img")
    real = subprocess.run
    monkeypatch.setattr(R.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", "")
                        if cmd[:3] == ["docker", "image", "inspect"] else real(cmd, **kw))
    src = tmp_path / "src"
    src.mkdir()
    (src / "A.cs").write_text("class A {}\n")
    (src / "reth").write_bytes(b"ELF")
    neth = N.ensure_image(src)
    reth = R.cand_image(src)
    monkeypatch.setattr(GC, "lighthouse_image", lambda: "eipbench/lighthouse-warm:k")
    lh, _, hit = LH.devnet_image(src)
    assert hit and used == [neth, reth, "eipbench/lighthouse-warm:k", lh]
    assert neth.startswith("eipbench/cand-nethermind:") and reth.startswith("eipbench/cand-reth:")
    assert lh.startswith("eipbench/cand-lighthouse:")


def test_the_images_a_tasks_verifiers_start_by_name_are_recorded_on_every_client_pair(monkeypatch):
    """L5 (#363): the CL Large verifiers start Prysm's scoring images by name on every client pair, so a row lists them
    on a Lighthouse row too, though its clients' scoring images do not name them. They are read from the task's
    verifiers/, helper modules included (provenance.verifier_images), files the test-set lock pins and no recording
    call has to change. Docker is faked."""
    from eip_bench.clients import lighthouse, select
    from eip_bench.config import GETH_IMAGE, PRYSM_CL_IMAGE, PRYSM_IMAGE, all_tasks
    run, _ = _fake_docker()
    monkeypatch.setattr(prov, "_docker", run)
    assert prov.verifier_images("three-slot-finality") == [PRYSM_IMAGE, PRYSM_CL_IMAGE]   # either, by what the host has
    assert prov.verifier_images("orbit-ssf-committees") == [PRYSM_CL_IMAGE]                # named in a helper module
    assert prov.verifier_images("access-list-cap") == []
    assert list(prov.images("three-slot-finality", select("geth", "lighthouse"))) == [
        GETH_IMAGE, lighthouse.IMAGE, lighthouse.TOOLCHAIN_IMAGE, PRYSM_IMAGE, PRYSM_CL_IMAGE]
    assert list(prov.images("three-slot-finality")) == [GETH_IMAGE, PRYSM_IMAGE, PRYSM_CL_IMAGE]
    named = [t for t in all_tasks() if prov.verifier_images(t)]
    assert len(named) >= 14 and {i for t in named for i in prov.verifier_images(t)} == {PRYSM_IMAGE, PRYSM_CL_IMAGE}
